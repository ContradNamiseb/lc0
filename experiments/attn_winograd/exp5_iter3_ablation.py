#!/usr/bin/env python3
"""Experiment 5 — Iter 3a: Fast Controlled Ablation of Zero-FLOP Error-Crushing Upgrades.

Tests each upgrade cleanly on real T1 (enc0, enc4, enc9 individually, plus 10-block K=4):
  U0: Iter 2 baseline (Wino3x3 + GAP -> Y_rep_teacher, old FFN2 -> teacher ffn2)
  U1: Joint Kept-Head W_dense + Wino3x3 (kept K MHA heads absorb long-range correlations of replaced heads! 0 extra FLOPs!)
  U2: Drop GAP/Tile branch (kept K heads already do global mixing -> deletes 60 ONNX ops!)
  U3: Error-Canceling FFN2 target: Y_ffn2* = (ffn_skip_teacher - ln1_curr) / alpha_ffn (0 extra FLOPs!)
  U4: Sequential Residual Target (Y_total_teacher - Y_kept_curr) + N_CAL=1024 + Head Alignment (policy+value)
"""
from __future__ import annotations

import copy
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from exp4_t1_surgery_probe import (
    CACHE,
    D_MODEL,
    N_BLOCKS,
    eval_t1_outputs,
    make_ort_sess,
    run_ort_batched,
    solve_ridge,
)
from exp5_iter1_recipes import OUT5, im2col_c, pca_basis, refit_ffn2_in_place
from exp5_iter2_hybrid_heads_and_nl import (
    bench_interleaved_ort,
    factorize_conv3x3_bottleneck,
    splice_hybrid_head_block,
)


def probe_tensors(model: onnx.ModelProto, names: List[str], X: np.ndarray, batch_size: int = 32) -> List[np.ndarray]:
    pm = copy.deepcopy(model)
    have = {o.name for o in pm.graph.output}
    for nm in names:
        if nm not in have:
            pm.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
            have.add(nm)
    return run_ort_batched(make_ort_sess(pm), names, X, batch_size=batch_size)


def solve_joint_kept_and_wino(
    Ctx_kept_c: np.ndarray,  # [N*64, K*32]
    Ctx_kept_v: np.ndarray,
    Fw_c: np.ndarray,        # [N*64, F_w]
    Fw_v: np.ndarray,
    Rc: np.ndarray,          # [N*64, 256] target residual = Y_total_teacher - Y_kept_curr
    Rv: np.ndarray,
    lambdas: Tuple[float, ...] = (1.0, 10.0, 50.0, 200.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve joint damped ridge for [dW_kept_alpha (K*32, 256); W_wino (F_w, 256)] + b_up!
    Because Rc is ALREADY Y_total_teacher - Y_kept_curr, solving for dW_kept_alpha around 0
    means ridge regularization automatically shrinks dW_kept toward the pretrained weights!
    """
    Dk = Ctx_kept_c.shape[1]
    if Dk > 0:
        Jc = np.concatenate([Ctx_kept_c, Fw_c], axis=1)
        Jv = np.concatenate([Ctx_kept_v, Fw_v], axis=1)
    else:
        Jc, Jv = Fw_c, Fw_v
    W_joint, b_up, r2, _ = solve_ridge(Jc, Rc, Jv, Rv, lambdas=lambdas)
    if Dk > 0:
        dW_kept_alpha = W_joint[:Dk].copy()
        W_wino = W_joint[Dk:].copy()
    else:
        dW_kept_alpha = np.zeros((0, D_MODEL), dtype=np.float32)
        W_wino = W_joint.copy()
    return dW_kept_alpha, W_wino, b_up, r2


def splice_hybrid_head_v2(
    model: onnx.ModelProto,
    block_idx: int,
    keep_heads: List[int],
    dW_kept_alpha: np.ndarray,   # [K*32, 256] additive delta to alpha * W_dense[keep]
    W_down: np.ndarray,          # [256, C_in]
    b_down: np.ndarray,          # [C_in]
    W_c3: np.ndarray,            # [C_out, C_in, 3, 3]
    W_up: np.ndarray,            # [C_out, 256]
    b_up: np.ndarray,            # [256] folded directly into mha/out/dense/b/w!
    W_glob: Optional[np.ndarray] = None,
) -> onnx.ModelProto:
    """Upgraded Hybrid-Head ONNX splicer:
      - Applies `dW_kept_alpha / alpha` directly to `mha/out/dense/w/w` (0 extra FLOPs!)
      - Folds `b_up / alpha` directly into `mha/out/dense/b/w` (saves 10 Add ops!)
      - Supports asymmetric bottleneck `C_in -> C_out` (so SVD rank `C_out` can be larger than `C_in`!)
      - Optional `W_glob=None` deletes 60 GAP/Tile ops!
    """
    m = copy.deepcopy(model)
    K = len(keep_heads)
    d = 32
    D_keep = K * d
    pfx = f"/encoder{block_idx}"
    inits = {init.name: init for init in m.graph.initializer}

    def set_arr(name: str, arr: np.ndarray):
        inits[name].CopyFrom(numpy_helper.from_array(arr.astype(np.float32) if arr.dtype == np.float64 else arr, name=name))

    def get_arr(name: str) -> np.ndarray:
        return numpy_helper.to_array(inits[name])

    alpha = float(get_arr(f"{pfx}/alpha*input/w").reshape(-1)[0])
    C_out, C_in = W_c3.shape[0], W_c3.shape[1]
    tag = f"/hh_b{block_idx}"
    x_in_name = "/attn_body/rehape" if block_idx == 0 else f"/encoder{block_idx - 1}/ln2"
    alpha_out = f"{pfx}/alpha*input"
    skip_name = f"{pfx}/mha/out/skip"

    if K == 0:
        # FULL Winograd block: delete all MHA + Smolgen + alpha*input nodes!
        b_dense = get_arr(f"{pfx}/mha/out/dense/b/w")
        b_total = (alpha * b_dense + b_up).astype(np.float32)
        keep_nodes = []
        insert_pos = None
        for n in m.graph.node:
            if n.name == skip_name:
                insert_pos = len(keep_nodes)
                keep_nodes.append(n)
                continue
            if (n.name.startswith(f"{pfx}/mha/")
                    or n.name.startswith(f"{pfx}/smolgen")
                    or n.name == alpha_out):
                continue
            keep_nodes.append(n)
        assert insert_pos is not None
        m.graph.initializer.extend([
            numpy_helper.from_array(np.array([-1, 8, 8, C_in], dtype=np.int64), name=f"{tag}/s_hwc"),
            numpy_helper.from_array(np.array([-1, C_out], dtype=np.int64), name=f"{tag}/s_flat_m"),
            numpy_helper.from_array(W_down.astype(np.float32), name=f"{tag}/wd"),
            numpy_helper.from_array(b_down.astype(np.float32), name=f"{tag}/bd"),
            numpy_helper.from_array(W_c3.astype(np.float32), name=f"{tag}/wc3"),
            numpy_helper.from_array(W_up.astype(np.float32), name=f"{tag}/wu"),
            numpy_helper.from_array(b_total, name=f"{tag}/bu"),
        ])
        conv_nodes = [
            helper.make_node("MatMul", [x_in_name, f"{tag}/wd"], [f"{tag}/zm"], name=f"{tag}/mm_d"),
            helper.make_node("Add", [f"{tag}/zm", f"{tag}/bd"], [f"{tag}/zb"], name=f"{tag}/add_d"),
            helper.make_node("Reshape", [f"{tag}/zb", f"{tag}/s_hwc"], [f"{tag}/z_hwc"], name=f"{tag}/r1"),
            helper.make_node("Transpose", [f"{tag}/z_hwc"], [f"{tag}/z_nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
            helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wc3"], [f"{tag}/y_nchw"],
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c3"),
            helper.make_node("Transpose", [f"{tag}/y_nchw"], [f"{tag}/y_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
            helper.make_node("Reshape", [f"{tag}/y_hwc", f"{tag}/s_flat_m"], [f"{tag}/y_flat_m"], name=f"{tag}/r2"),
            helper.make_node("MatMul", [f"{tag}/y_flat_m", f"{tag}/wu"], [f"{tag}/y_up"], name=f"{tag}/mm_u"),
            helper.make_node("Add", [f"{tag}/y_up", f"{tag}/bu"], [alpha_out if W_glob is None else f"{tag}/y_loc"], name=f"{tag}/add_u"),
        ]
        if W_glob is not None:
            m.graph.initializer.extend([
                numpy_helper.from_array(W_glob.T.reshape(D_MODEL, C_in, 1, 1).astype(np.float32), name=f"{tag}/wg"),
                numpy_helper.from_array(np.array([-1, 1, D_MODEL], dtype=np.int64), name=f"{tag}/s_b1d"),
                numpy_helper.from_array(np.array([1, 64, 1], dtype=np.int64), name=f"{tag}/rep64"),
                numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=f"{tag}/s_flat_d"),
            ])
            conv_nodes.extend([
                helper.make_node("GlobalAveragePool", [f"{tag}/z_nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
                helper.make_node("Conv", [f"{tag}/gap", f"{tag}/wg"], [f"{tag}/gproj"], kernel_shape=[1, 1], name=f"{tag}/cg"),
                helper.make_node("Reshape", [f"{tag}/gproj", f"{tag}/s_b1d"], [f"{tag}/gb1d"], name=f"{tag}/rg1"),
                helper.make_node("Tile", [f"{tag}/gb1d", f"{tag}/rep64"], [f"{tag}/gb64d"], name=f"{tag}/tile_g"),
                helper.make_node("Reshape", [f"{tag}/gb64d", f"{tag}/s_flat_d"], [f"{tag}/gflat"], name=f"{tag}/rg2"),
                helper.make_node("Add", [f"{tag}/y_loc", f"{tag}/gflat"], [alpha_out], name=f"{tag}/add_g"),
            ])
        del m.graph.node[:]
        m.graph.node.extend(keep_nodes[:insert_pos] + conv_nodes + keep_nodes[insert_pos:])
        return m

    ch_idx = np.concatenate([np.arange(h * d, (h + 1) * d) for h in keep_heads])
    for qkv in ("Q", "K", "V"):
        W = get_arr(f"{pfx}/mha/{qkv}/w/w")
        b = get_arr(f"{pfx}/mha/{qkv}/b/w")
        set_arr(f"{pfx}/mha/{qkv}/w/w", W[:, ch_idx].copy())
        set_arr(f"{pfx}/mha/{qkv}/b/w", b[ch_idx].copy())

    # Update kept dense/w with dW_kept_alpha / alpha AND fold b_up / alpha into dense/b!
    Wd = get_arr(f"{pfx}/mha/out/dense/w/w")[ch_idx, :].copy()
    if dW_kept_alpha.size > 0:
        Wd = (Wd + dW_kept_alpha / alpha).astype(np.float32)
    set_arr(f"{pfx}/mha/out/dense/w/w", Wd)
    bd_mha = get_arr(f"{pfx}/mha/out/dense/b/w").copy()
    set_arr(f"{pfx}/mha/out/dense/b/w", (bd_mha + b_up / alpha).astype(np.float32))

    sh_qkv = get_arr(f"/const{pfx}/mha/shape").copy()
    sh_qkv[-2] = K
    set_arr(f"/const{pfx}/mha/shape", sh_qkv)
    sh_out = get_arr(f"/const{pfx}/mha/out/shape").copy()
    sh_out[-1] = D_keep
    set_arr(f"/const{pfx}/mha/out/shape", sh_out)

    sh_out_sg = get_arr(f"/const{pfx}/smolgen/out/shape").copy()
    sh_out_sg[1] = K
    set_arr(f"/const{pfx}/smolgen/out/shape", sh_out_sg)

    kh_name = f"{tag}/keep_heads"
    m.graph.initializer.append(numpy_helper.from_array(np.array(keep_heads, dtype=np.int64), name=kh_name))
    gen_out = f"{pfx}/smolgen/gen_from/reshape"
    gen_sliced = f"{tag}/sg_kept"
    new_nodes = []
    for n in m.graph.node:
        if n.name == f"{pfx}/smolgen/smol_weight_gen":
            new_nodes.append(helper.make_node("Gather", [gen_out, kh_name], [gen_sliced], axis=1, name=f"{tag}/sg_gather"))
            n2 = copy.deepcopy(n)
            n2.input[0] = gen_sliced
            new_nodes.append(n2)
        else:
            new_nodes.append(n)

    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, C_in], dtype=np.int64), name=f"{tag}/s_hwc"),
        numpy_helper.from_array(np.array([-1, C_out], dtype=np.int64), name=f"{tag}/s_flat_m"),
        numpy_helper.from_array(W_down.astype(np.float32), name=f"{tag}/wd"),
        numpy_helper.from_array(b_down.astype(np.float32), name=f"{tag}/bd"),
        numpy_helper.from_array(W_c3.astype(np.float32), name=f"{tag}/wc3"),
        numpy_helper.from_array(W_up.astype(np.float32), name=f"{tag}/wu"),
    ])
    conv_nodes = [
        helper.make_node("MatMul", [x_in_name, f"{tag}/wd"], [f"{tag}/zm"], name=f"{tag}/mm_d"),
        helper.make_node("Add", [f"{tag}/zm", f"{tag}/bd"], [f"{tag}/zb"], name=f"{tag}/add_d"),
        helper.make_node("Reshape", [f"{tag}/zb", f"{tag}/s_hwc"], [f"{tag}/z_hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/z_hwc"], [f"{tag}/z_nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wc3"], [f"{tag}/y_nchw"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c3"),
        helper.make_node("Transpose", [f"{tag}/y_nchw"], [f"{tag}/y_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/y_hwc", f"{tag}/s_flat_m"], [f"{tag}/y_flat_m"], name=f"{tag}/r2"),
        helper.make_node("MatMul", [f"{tag}/y_flat_m", f"{tag}/wu"], [f"{tag}/y_loc"], name=f"{tag}/mm_u"),
    ]
    loc_out = f"{tag}/y_loc"
    if W_glob is not None:
        m.graph.initializer.extend([
            numpy_helper.from_array(W_glob.T.reshape(D_MODEL, C_in, 1, 1).astype(np.float32), name=f"{tag}/wg"),
            numpy_helper.from_array(np.array([-1, 1, D_MODEL], dtype=np.int64), name=f"{tag}/s_b1d"),
            numpy_helper.from_array(np.array([1, 64, 1], dtype=np.int64), name=f"{tag}/rep64"),
            numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=f"{tag}/s_flat_d"),
        ])
        conv_nodes.extend([
            helper.make_node("GlobalAveragePool", [f"{tag}/z_nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
            helper.make_node("Conv", [f"{tag}/gap", f"{tag}/wg"], [f"{tag}/gproj"], kernel_shape=[1, 1], name=f"{tag}/cg"),
            helper.make_node("Reshape", [f"{tag}/gproj", f"{tag}/s_b1d"], [f"{tag}/gb1d"], name=f"{tag}/rg1"),
            helper.make_node("Tile", [f"{tag}/gb1d", f"{tag}/rep64"], [f"{tag}/gb64d"], name=f"{tag}/tile_g"),
            helper.make_node("Reshape", [f"{tag}/gb64d", f"{tag}/s_flat_d"], [f"{tag}/gflat"], name=f"{tag}/rg2"),
            helper.make_node("Add", [loc_out, f"{tag}/gflat"], [f"{tag}/y_loc_g"], name=f"{tag}/add_g"),
        ])
        loc_out = f"{tag}/y_loc_g"

    final_nodes = []
    for n in new_nodes:
        if n.name == skip_name:
            final_nodes.extend(conv_nodes)
            final_nodes.append(helper.make_node("Add", [alpha_out, loc_out], [f"{tag}/comb"], name=f"{tag}/comb_add"))
            n2 = copy.deepcopy(n)
            for idx_in, inp in enumerate(n2.input):
                if inp == alpha_out:
                    n2.input[idx_in] = f"{tag}/comb"
            final_nodes.append(n2)
        else:
            final_nodes.append(n)
    del m.graph.node[:]
    m.graph.node.extend(final_nodes)
    return m


def factorize_conv3x3_asym(W_9cd: np.ndarray, C_in: int, C_out: int) -> Tuple[np.ndarray, np.ndarray]:
    """Asymmetric SVD factorization of [9*C_in, 256] into:
       W_c3 [C_out, C_in, 3, 3]  and  W_up [C_out, 256]
    Allows C_out > C_in (e.g. C_in=64, C_out=96) to keep ~99% SVD energy cheaply!
    """
    U, S, Vt = np.linalg.svd(W_9cd.astype(np.float64), full_matrices=False)
    r = min(C_out, len(S))
    W_left = (U[:, :r] * np.sqrt(S[:r])[None, :]).astype(np.float32)
    W_up = (np.sqrt(S[:r])[:, None] * Vt[:r, :]).astype(np.float32)
    if r < C_out:
        W_left = np.pad(W_left, ((0, 0), (0, C_out - r)))
        W_up = np.pad(W_up, ((0, C_out - r), (0, 0)))
    W_c3 = W_left.reshape(3, 3, C_in, C_out).transpose(3, 2, 0, 1).copy()
    return W_c3, W_up


def refit_ffn2_error_canceling(
    curr_model: onnx.ModelProto,
    teacher_ffn_skip_c: np.ndarray,
    teacher_ffn_skip_v: np.ndarray,
    block_idx: int,
    X_cal: np.ndarray,
    X_val_r2: np.ndarray,
) -> Tuple[onnx.ModelProto, float, float]:
    """Error-Canceling FFN2 refit (ZERO extra runtime FLOPs!).
    Fits ffn/dense2 so that:
      ln1_curr + alpha_ffn * ffn2_new(A_curr) ≈ ffn_skip_teacher
    i.e. target_ffn2 = (ffn_skip_teacher - ln1_curr) / alpha_ffn!
    The 1024-wide nonlinear sqrrelu FFN directly cancels MHA->Wino residual error!
    """
    pfx = f"/encoder{block_idx}"
    act_name = f"{pfx}/ffn/dense1/sqrrelu/sqr"
    ln1_name = f"{pfx}/ln1"
    w_init_name = f"{pfx}/ffn/dense2/w/w"
    b_init_name = f"{pfx}/ffn/dense2/b/w"

    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in curr_model.graph.initializer}
    W0, b0 = inits[w_init_name], inits[b_init_name]
    alpha_ffn = float(inits[f"{pfx}/ffn/alpha/w"].reshape(-1)[0])

    Ac, ln1_c = probe_tensors(curr_model, [act_name, ln1_name], X_cal, batch_size=32)
    Av, ln1_v = probe_tensors(curr_model, [act_name, ln1_name], X_val_r2, batch_size=32)

    Yc = (teacher_ffn_skip_c - ln1_c) / alpha_ffn
    Yv = (teacher_ffn_skip_v - ln1_v) / alpha_ffn

    yvar = float(np.sum((teacher_ffn_skip_v.astype(np.float64) - np.mean(teacher_ffn_skip_v, axis=0, dtype=np.float64)) ** 2))
    skip_before = ln1_v + alpha_ffn * (Av @ W0 + b0)
    r2_before = 1.0 - float(np.sum((skip_before - teacher_ffn_skip_v).astype(np.float64) ** 2)) / max(yvar, 1e-12)

    R_cal = Yc - (Ac @ W0 + b0)
    R_val = Yv - (Av @ W0 + b0)
    dW, db, _, _ = solve_ridge(Ac, R_cal, Av, R_val, lambdas=(1.0, 10.0, 50.0, 200.0, 1000.0))
    W_new = (W0 + dW).astype(np.float32)
    b_new = (b0 + db).astype(np.float32)
    skip_after = ln1_v + alpha_ffn * (Av @ W_new + b_new)
    r2_after = 1.0 - float(np.sum((skip_after - teacher_ffn_skip_v).astype(np.float64) ** 2)) / max(yvar, 1e-12)

    m_out = copy.deepcopy(curr_model)
    for init in m_out.graph.initializer:
        if init.name == w_init_name:
            init.CopyFrom(numpy_helper.from_array(W_new, name=w_init_name))
        elif init.name == b_init_name:
            init.CopyFrom(numpy_helper.from_array(b_new, name=b_init_name))
    return m_out, r2_before, r2_after


def align_heads_in_place(
    curr_model: onnx.ModelProto,
    teacher_model: onnx.ModelProto,
    X_cal: np.ndarray,
    X_val_r2: np.ndarray,
) -> onnx.ModelProto:
    """Zero-overhead damped delta ridge alignment of Policy & Value head linear layers!
    Sequentially refits:
      1. /policy/dense1, /policy/Q, /policy/K (against teacher pre-activations)
      2. /value/embed, /value/dense1, /value/dense2 (against teacher pre-activations & WDL logits)
    """
    m = copy.deepcopy(curr_model)
    pairs = [
        # (input_tensor, output_tensor, w_init, b_init, lambdas)
        ("/encoder9/ln2", "/policy/dense1/add", "/policy/dense1/matmul/w", "/policy/dense1/add/w", (10.0, 100.0, 1000.0)),
        ("/policy/dense1/mish", "/policy/Q/add", "/policy/Q/matmul/w", "/policy/Q/add/w", (10.0, 100.0, 1000.0)),
        ("/policy/dense1/mish", "/policy/K/add", "/policy/K/matmul/w", "/policy/K/add/w", (10.0, 100.0, 1000.0)),
        ("/encoder9/ln2", "/value/embed/add", "/value/embed/matmul/w", "/value/embed/add/w", (10.0, 100.0, 1000.0)),
        ("/value/reshape", "/value/dense1/add", "/value/dense1/matmul/w", "/value/dense1/add/w", (10.0, 100.0, 1000.0)),
        ("/value/dense1/mish", "/value/dense2/add", "/value/dense2/matmul/w", "/value/dense2/add/w", (1.0, 10.0, 100.0, 1000.0)),
    ]
    # Check /value/reshape exact name
    node_outs = {o for n in teacher_model.graph.node for o in n.output}
    val_d1_in = [n.input[0] for n in teacher_model.graph.node if n.name == "/value/dense1/matmul"][0]
    pairs[4] = (val_d1_in, "/value/dense1/add", "/value/dense1/matmul/w", "/value/dense1/add/w", (10.0, 100.0, 1000.0))

    tgt_names = [p[1] for p in pairs]
    tc_list = probe_tensors(teacher_model, tgt_names, X_cal, batch_size=32)
    tv_list = probe_tensors(teacher_model, tgt_names, X_val_r2, batch_size=32)

    for idx, (inp_nm, out_nm, w_nm, b_nm, lams) in enumerate(pairs):
        inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
        W0, b0 = inits[w_nm], inits[b_nm]
        Ac = probe_tensors(m, [inp_nm], X_cal, batch_size=32)[0]
        Av = probe_tensors(m, [inp_nm], X_val_r2, batch_size=32)[0]
        Yc, Yv = tc_list[idx], tv_list[idx]
        Rc = Yc - (Ac @ W0 + b0)
        Rv = Yv - (Av @ W0 + b0)
        dW, db, _, _ = solve_ridge(Ac, Rc, Av, Rv, lambdas=lams)
        W_new = (W0 + dW).astype(np.float32)
        b_new = (b0 + db).astype(np.float32)
        for init in m.graph.initializer:
            if init.name == w_nm:
                init.CopyFrom(numpy_helper.from_array(W_new, name=w_nm))
            elif init.name == b_nm:
                init.CopyFrom(numpy_helper.from_array(b_new, name=b_nm))
    return m


def main() -> None:
    t0 = time.perf_counter()
    base = onnx.load(str(CACHE / "t1_fp32.onnx"))
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in base.graph.initializer}
    with open(CACHE / "calib_only.pkl", "rb") as f:
        X_cal_all = pickle.load(f)["X_cal"].astype(np.float32)
    with open(CACHE / "eval_splits.pkl", "rb") as f:
        ev = pickle.load(f)
    X_val, M_val = ev["X_val"].astype(np.float32), ev["M_val"]
    refs = np.load(CACHE / "refs.npz")
    it2 = json.loads((OUT5 / "iter2_results.json").read_text())
    ranks = {int(k): v for k, v in it2["head_rankings"].items()}

    # Part 1: Fast single-block ablation on enc0, enc4, enc9 (K=4, N_CAL=512)
    print("=== PART 1: Single-Block Upgrade Ablation (K=4, C_in=64, N_CAL=512) ===", flush=True)
    Xc = X_cal_all[:512]
    Xv_r2 = X_val[:128]
    Xv_ev, Mv_ev = X_val[:256], M_val[:256]
    rp, rw = refs["pol_val"][:256], refs["wdl_val"][:256]

    for blk in (0, 4, 9):
        pfx = f"/encoder{blk}"
        xn = "/attn_body/rehape" if blk == 0 else f"/encoder{blk - 1}/ln2"
        names = [xn, f"{pfx}/mha/out/reshape", f"{pfx}/alpha*input", f"{pfx}/ffn/skip"]
        xc, ctxc, yt_c, fskip_c = probe_tensors(base, names, Xc)
        xv, ctxv, yt_v, fskip_v = probe_tensors(base, names, Xv_r2)

        Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
        alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])
        rep = sorted([d["h"] for d in ranks[blk][:4]])
        keep = sorted([d["h"] for d in ranks[blk][4:]])
        ch_k = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in keep])
        Ck_c, Ck_v = ctxc[:, ch_k], ctxv[:, ch_k]
        # Exact target = sum of replaced heads (identical to Y_total_teacher - Y_kept_teacher on single block)
        Yc = sum(alpha * (ctxc[:, h * 32:(h + 1) * 32] @ Wd_mha[h * 32:(h + 1) * 32, :]) for h in rep)
        Yv = sum(alpha * (ctxv[:, h * 32:(h + 1) * 32] @ Wd_mha[h * 32:(h + 1) * 32, :]) for h in rep)

        Wd, xm = pca_basis(xc, 64)
        bd = -(xm @ Wd).astype(np.float32)
        zc, zv = xc @ Wd + bd, xv @ Wd + bd
        im_c, im_v = im2col_c(zc, 64), im2col_c(zv, 64)
        gm_c = np.repeat(np.mean(zc.reshape(-1, 64, 64), 1), 64, 0)
        gm_v = np.repeat(np.mean(zv.reshape(-1, 64, 64), 1), 64, 0)

        def eval_m(m_cand):
            p, w = run_ort_batched(make_ort_sess(m_cand), ["/output/policy", "/output/wdl"], Xv_ev)
            return eval_t1_outputs(p, w, rp, rw, Mv_ev)

        # U0: Iter 2 baseline (Wino3x3+GAP, old FFN2)
        W0, b0, r2_0, _ = solve_ridge(np.concatenate([im_c, gm_c], 1), Yc, np.concatenate([im_v, gm_v], 1), Yv, (0.5, 5.0, 50.0))
        Wc3_0, Wu_0 = factorize_conv3x3_asym(W0[:9 * 64], 64, 64)
        m_u0 = splice_hybrid_head_v2(base, blk, keep, np.zeros((0, 256), np.float32), Wd, bd, Wc3_0, Wu_0, b0, W_glob=W0[9 * 64:])
        e_u0_nf = eval_m(m_u0)
        m_u0_f, _, _ = refit_ffn2_in_place(m_u0, base, blk, Xc, Xv_r2)
        e_u0 = eval_m(m_u0_f)

        # U1: +Joint Kept-Head W_dense + Wino3x3 (NO GAP! C_out=96!)
        dWk, Ww1, b1, r2_1 = solve_joint_kept_and_wino(Ck_c, Ck_v, im_c, im_v, Yc, Yv)
        Wc3_1, Wu_1 = factorize_conv3x3_asym(Ww1, 64, 96)
        m_u1 = splice_hybrid_head_v2(base, blk, keep, dWk, Wd, bd, Wc3_1, Wu_1, b1, W_glob=None)
        e_u1_nf = eval_m(m_u1)

        # U2: +Joint Kept-Head + Wino3x3 + GAP (check if GAP still helps at all)
        dWk_g, Ww1_g, b1_g, r2_1g = solve_joint_kept_and_wino(Ck_c, Ck_v, np.concatenate([im_c, gm_c], 1), np.concatenate([im_v, gm_v], 1), Yc, Yv)
        Wc3_1g, Wu_1g = factorize_conv3x3_asym(Ww1_g[:9 * 64], 64, 96)
        m_u1g = splice_hybrid_head_v2(base, blk, keep, dWk_g, Wd, bd, Wc3_1g, Wu_1g, b1_g, W_glob=Ww1_g[9 * 64:])
        e_u1g_nf = eval_m(m_u1g)

        # U3: U1 + Error-Canceling FFN2!
        m_u3, r2fb, r2fa = refit_ffn2_error_canceling(m_u1, fskip_c, fskip_v, blk, Xc, Xv_r2)
        e_u3 = eval_m(m_u3)

        print(f"  enc{blk}:", flush=True)
        print(f"    U0 (Iter2 Wino3x3+GAP, noFFN2/oldFFN2): R2={r2_0:.4f} | loss={e_u0_nf['loss']:.4f} -> {e_u0['loss']:.4f} (top1={e_u0['top1_pct']:5.1f}%)", flush=True)
        print(f"    U1 (JointKept+Wino3x3 NO_GAP C64->96) : R2={r2_1:.4f} | loss={e_u1_nf['loss']:.4f} (top1={e_u1_nf['top1_pct']:5.1f}%)", flush=True)
        print(f"    U2 (JointKept+Wino3x3 +GAP   C64->96) : R2={r2_1g:.4f} | loss={e_u1g_nf['loss']:.4f} (top1={e_u1g_nf['top1_pct']:5.1f}%)", flush=True)
        print(f"    U3 (U1 + Error-Canceling FFN2)        : FFN2_skip R2 {r2fb:.4f}->{r2fa:.4f} | loss={e_u3['loss']:.4f} (top1={e_u3['top1_pct']:5.1f}%)", flush=True)

    # Part 2: Full 10-block K=4 comparison (ALL 40/80 heads replaced!) using U1+U3+SeqResidual+HeadAlign!
    print("\n=== PART 2: Full 10-Block K=4 (40/80 heads replaced) with ALL Iter 3 Upgrades (N_CAL=1024) ===", flush=True)
    Xc10 = X_cal_all[:1024]
    t_names = [f"/encoder{i}/alpha*input" for i in range(N_BLOCKS)] + [f"/encoder{i}/ffn/skip" for i in range(N_BLOCKS)]
    t_cal = probe_tensors(base, t_names, Xc10)
    t_val = probe_tensors(base, t_names, Xv_r2)
    T_alpha_c, T_fskip_c = t_cal[:N_BLOCKS], t_cal[N_BLOCKS:]
    T_alpha_v, T_fskip_v = t_val[:N_BLOCKS], t_val[N_BLOCKS:]

    curr = copy.deepcopy(base)
    t1 = time.perf_counter()
    for i in range(N_BLOCKS):
        pfx = f"/encoder{i}"
        xn = "/attn_body/rehape" if i == 0 else f"/encoder{i - 1}/ln2"
        keep = sorted([d["h"] for d in ranks[i][4:]])
        ch_k = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in keep])
        Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
        bd_mha = inits[f"{pfx}/mha/out/dense/b/w"]
        alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])

        # Probe current input & current MHA context (exact for the kept K heads!)
        xc, ctxc = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], Xc10)
        xv, ctxv = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], Xv_r2)
        Ck_c, Ck_v = ctxc[:, ch_k], ctxv[:, ch_k]
        # Exact current kept-head contribution to alpha*input (including bias alpha*bd_mha)
        Y_kept_c = alpha * (Ck_c @ Wd_mha[ch_k, :] + bd_mha)
        Y_kept_v = alpha * (Ck_v @ Wd_mha[ch_k, :] + bd_mha)
        # Sequential residual-compensating target!
        Rc = T_alpha_c[i] - Y_kept_c
        Rv = T_alpha_v[i] - Y_kept_v

        Wd, xm = pca_basis(xc, 64)
        bd = -(xm @ Wd).astype(np.float32)
        zc, zv = xc @ Wd + bd, xv @ Wd + bd
        im_c, im_v = im2col_c(zc, 64), im2col_c(zv, 64)

        dWk, Ww, b_up, r2_blk = solve_joint_kept_and_wino(Ck_c, Ck_v, im_c, im_v, Rc, Rv)
        Wc3, Wu = factorize_conv3x3_asym(Ww, 64, 96)
        curr = splice_hybrid_head_v2(curr, i, keep, dWk, Wd, bd, Wc3, Wu, b_up, W_glob=None)
        curr, r2fb, r2fa = refit_ffn2_error_canceling(curr, T_fskip_c[i], T_fskip_v[i], i, Xc10, Xv_r2)
        print(f"  blk {i}: Joint+Wino R2={r2_blk:.4f}, FFN2_skip R2 {r2fb:.4f}->{r2fa:.4f}", flush=True)

    # Eval before and after head alignment on full X_val & locked X_test!
    X_test, M_test = ev["X_test"].astype(np.float32), ev["M_test"]
    pv0, wv0 = run_ort_batched(make_ort_sess(curr), ["/output/policy", "/output/wdl"], X_val)
    ev0 = eval_t1_outputs(pv0, wv0, refs["pol_val"], refs["wdl_val"], M_val)
    print(f"  Before head-align: VAL loss={ev0['loss']:.4f} (q={ev0['q_mae']:.4f} kl={ev0['kl_mean']:.4f} top1={ev0['top1_pct']:5.1f}% qmax={ev0['q_max']:.3f})", flush=True)

    curr_ha = align_heads_in_place(curr, base, Xc10, Xv_r2)
    pv1, wv1 = run_ort_batched(make_ort_sess(curr_ha), ["/output/policy", "/output/wdl"], X_val)
    ev1 = eval_t1_outputs(pv1, wv1, refs["pol_val"], refs["wdl_val"], M_val)
    pt1, wt1 = run_ort_batched(make_ort_sess(curr_ha), ["/output/policy", "/output/wdl"], X_test)
    et1 = eval_t1_outputs(pt1, wt1, refs["pol_test"], refs["wdl_test"], M_test)
    spd = bench_interleaved_ort(base, curr_ha, X_val[:256], repeats=4)
    onnx.save(curr_ha, str(OUT5 / "t1_hybrid_iter3_K4_C64_96.onnx"))
    print(f"  After  head-align: VAL  loss={ev1['loss']:.4f} (q={ev1['q_mae']:.4f} kl={ev1['kl_mean']:.4f} top1={ev1['top1_pct']:5.1f}% qmax={ev1['q_max']:.3f})", flush=True)
    print(f"                     TEST loss={et1['loss']:.4f} (q={et1['q_mae']:.4f} kl={et1['kl_mean']:.4f} top1={et1['top1_pct']:5.1f}% qmax={et1['q_max']:.3f})", flush=True)
    print(f"                     ORT={spd['cand_nps']} vs {spd['base_nps']} NPS ({spd['speedup']:.3f}x, drift={spd['drift_pct']}%) | elapsed={time.perf_counter()-t1:.1f}s", flush=True)
    (OUT5 / "iter3a_ablation.json").write_text(json.dumps({
        "k4_before_ha_val": ev0, "k4_after_ha_val": ev1, "k4_after_ha_test": et1,
        "k4_ort_speed": spd, "elapsed_sec": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
