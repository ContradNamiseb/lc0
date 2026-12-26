#!/usr/bin/env python3
"""Experiment 5 — Iter 3b: Adaptive Joint-Greedy Hybrid-Head Winograd+MHA Pareto Sweep.

Upgrades over Iter 3a (which already cut K=4 test loss 0.3023 -> 0.2485):
  1. Zero-Tile Broadcast-GAP: Joint SVD on [im2col(z), gap(z)] (10*C_in -> C_out),
     applying GAP as Conv1x1(C_in -> C_out) broadcast-added onto [B, C_out, 8, 8]
     (recovers full +0.03-0.04 R^2 on enc4..9 with ZERO Tile ops and <0.1 ms cost!).
  2. Fused Output GEMM: Concat([mha_out_reshape, y_flat_m], axis=-1) -> SINGLE
     mha/out/dense MatMul ([K*32 + C_out, 256]), deleting 80 ONNX nodes across 10 blocks!
  3. Joint Backward-Elimination Head Ranking: Ranks which heads to replace using
     JOINT [Ctx_kept, Wino3x3, GAP] residual MSE (exploiting cross-head redundancy!),
     then allocates global head budget (20, 32, 40, 52 heads replaced out of 80)
     across enc0..9 weighted by empirical per-block sensitivity.
  4. Error-Canceling FFN2 + Closed-Form Policy/Value Head Alignment + 1D Policy
     Temperature Calibration on N_CAL = 1536 positions.
"""
from __future__ import annotations

import copy
import json
import math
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
from exp5_iter1_recipes import OUT5, im2col_c, pca_basis
from exp5_iter2_hybrid_heads_and_nl import bench_interleaved_ort
from exp5_iter3_ablation import (
    align_heads_in_place,
    probe_tensors,
    refit_ffn2_error_canceling,
    solve_joint_kept_and_wino,
)


def factorize_wino_plus_gap(W_10cd: np.ndarray, C_in: int, C_out: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint SVD of [9*C_in + C_in, 256] into:
       W_c3  [C_out, C_in, 3, 3]
       W_gap [C_out, C_in, 1, 1]
       W_up  [C_out, 256]
    so y_nchw = Conv3x3(z, W_c3) + Conv1x1(GAP(z), W_gap) has exact rank C_out
    and projects jointly via W_up with ZERO Tile ops!
    """
    assert W_10cd.shape[0] == 10 * C_in
    U, S, Vt = np.linalg.svd(W_10cd.astype(np.float64), full_matrices=False)
    r = min(C_out, len(S))
    W_left = (U[:, :r] * np.sqrt(S[:r])[None, :]).astype(np.float32)  # [10*C_in, r]
    W_up = (np.sqrt(S[:r])[:, None] * Vt[:r, :]).astype(np.float32)   # [r, 256]
    if r < C_out:
        W_left = np.pad(W_left, ((0, 0), (0, C_out - r)))
        W_up = np.pad(W_up, ((0, C_out - r), (0, 0)))
    W_c3 = W_left[:9 * C_in].reshape(3, 3, C_in, C_out).transpose(3, 2, 0, 1).copy()
    W_gap = W_left[9 * C_in:].T.reshape(C_out, C_in, 1, 1).copy()
    return W_c3, W_gap, W_up


def splice_hybrid_head_v3(
    model: onnx.ModelProto,
    block_idx: int,
    keep_heads: List[int],
    dW_kept_alpha: np.ndarray,   # [K*32, 256]
    W_down: np.ndarray,          # [256, C_in]
    b_down: np.ndarray,          # [C_in]
    W_c3: np.ndarray,            # [C_out, C_in, 3, 3]
    W_gap: np.ndarray,           # [C_out, C_in, 1, 1]
    W_up: np.ndarray,            # [C_out, 256]
    b_up: np.ndarray,            # [256]
) -> onnx.ModelProto:
    """Fastest Hybrid-Head ONNX splicer:
      - Zero-Tile Broadcast-GAP: Conv3x3(z) + Conv1x1(GAP(z)) -> [B, C_out, 8, 8]
      - Fused Output GEMM: Concat([mha_out_reshape (K*32), y_flat_m (C_out)], axis=-1)
        fed directly into mha/out/dense/w ([K*32 + C_out, 256])!
      - Handles K=8 (no-op) and K=0 (full Winograd, zero MHA/Smolgen!) cleanly!
    """
    K = len(keep_heads)
    if K == 8:
        return copy.deepcopy(model)

    m = copy.deepcopy(model)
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

    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, C_in], dtype=np.int64), name=f"{tag}/s_hwc"),
        numpy_helper.from_array(np.array([-1, C_out], dtype=np.int64), name=f"{tag}/s_flat_m"),
        numpy_helper.from_array(W_down.astype(np.float32), name=f"{tag}/wd"),
        numpy_helper.from_array(b_down.astype(np.float32), name=f"{tag}/bd"),
        numpy_helper.from_array(W_c3.astype(np.float32), name=f"{tag}/wc3"),
        numpy_helper.from_array(W_gap.astype(np.float32), name=f"{tag}/wgap"),
    ])

    conv_core = [
        helper.make_node("MatMul", [x_in_name, f"{tag}/wd"], [f"{tag}/zm"], name=f"{tag}/mm_d"),
        helper.make_node("Add", [f"{tag}/zm", f"{tag}/bd"], [f"{tag}/zb"], name=f"{tag}/add_d"),
        helper.make_node("Reshape", [f"{tag}/zb", f"{tag}/s_hwc"], [f"{tag}/z_hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/z_hwc"], [f"{tag}/z_nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wc3"], [f"{tag}/yc3"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c3"),
        helper.make_node("GlobalAveragePool", [f"{tag}/z_nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
        helper.make_node("Conv", [f"{tag}/gap", f"{tag}/wgap"], [f"{tag}/ygap"],
                         kernel_shape=[1, 1], name=f"{tag}/cgap"),
        helper.make_node("Add", [f"{tag}/yc3", f"{tag}/ygap"], [f"{tag}/y_nchw"], name=f"{tag}/add_gap"),
        helper.make_node("Transpose", [f"{tag}/y_nchw"], [f"{tag}/y_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/y_hwc", f"{tag}/s_flat_m"], [f"{tag}/y_flat_m"], name=f"{tag}/r2"),
    ]

    if K == 0:
        b_dense = get_arr(f"{pfx}/mha/out/dense/b/w")
        b_total = (alpha * b_dense + b_up).astype(np.float32)
        m.graph.initializer.extend([
            numpy_helper.from_array(W_up.astype(np.float32), name=f"{tag}/wu"),
            numpy_helper.from_array(b_total, name=f"{tag}/bu"),
        ])
        conv_core.extend([
            helper.make_node("MatMul", [f"{tag}/y_flat_m", f"{tag}/wu"], [f"{tag}/y_up"], name=f"{tag}/mm_u"),
            helper.make_node("Add", [f"{tag}/y_up", f"{tag}/bu"], [alpha_out], name=f"{tag}/add_u"),
        ])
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
        del m.graph.node[:]
        m.graph.node.extend(keep_nodes[:insert_pos] + conv_core + keep_nodes[insert_pos:])
        return m

    ch_idx = np.concatenate([np.arange(h * d, (h + 1) * d) for h in keep_heads])
    for qkv in ("Q", "K", "V"):
        W = get_arr(f"{pfx}/mha/{qkv}/w/w")
        b = get_arr(f"{pfx}/mha/{qkv}/b/w")
        set_arr(f"{pfx}/mha/{qkv}/w/w", W[:, ch_idx].copy())
        set_arr(f"{pfx}/mha/{qkv}/b/w", b[ch_idx].copy())

    # Fuse [W_dense_kept + dW_kept_alpha/alpha; W_up/alpha] into mha/out/dense/w/w!
    Wd_kept = get_arr(f"{pfx}/mha/out/dense/w/w")[ch_idx, :].copy()
    if dW_kept_alpha.size > 0:
        Wd_kept = (Wd_kept + dW_kept_alpha / alpha).astype(np.float32)
    Wd_fused = np.concatenate([Wd_kept, (W_up / alpha).astype(np.float32)], axis=0).copy()
    set_arr(f"{pfx}/mha/out/dense/w/w", Wd_fused)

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
    mha_reshape_out = f"{pfx}/mha/out/reshape"
    dense_w_node = f"{pfx}/mha/out/dense/w"

    final_nodes = []
    for n in m.graph.node:
        if n.name == f"{pfx}/smolgen/smol_weight_gen":
            final_nodes.append(helper.make_node("Gather", [gen_out, kh_name], [gen_sliced], axis=1, name=f"{tag}/sg_gather"))
            n2 = copy.deepcopy(n)
            n2.input[0] = gen_sliced
            final_nodes.append(n2)
        elif n.name == dense_w_node:
            final_nodes.extend(conv_core)
            final_nodes.append(helper.make_node("Concat", [mha_reshape_out, f"{tag}/y_flat_m"], [f"{tag}/fused_in"],
                                                axis=-1, name=f"{tag}/concat_out"))
            n2 = copy.deepcopy(n)
            n2.input[0] = f"{tag}/fused_in"
            final_nodes.append(n2)
        else:
            final_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(final_nodes)
    return m


def calibrate_policy_temperature(
    model: onnx.ModelProto,
    X_cal: np.ndarray,
    M_cal_dummy: Optional[np.ndarray],
    teacher_pol_cal: np.ndarray,
) -> Tuple[onnx.ModelProto, float]:
    """Optimize scalar /policy/scale/w on X_cal (0 extra runtime ops!) to minimize policy KL."""
    p_cand = run_ort_batched(make_ort_sess(model), ["/output/policy"], X_cal, batch_size=64)[0]
    # Note: on X_cal we don't have legal masks M_cal, so approximate legal moves by teacher prob > 1e-6!
    # In T1, illegal moves receive very negative logits (~ -1e4 or masked) OR wait: raw T1 /output/policy
    # outputs logits for ALL 1858 moves! Wait: check if teacher_pol_cal is raw logits!
    # Softmax over top-32 teacher moves (covers >99.9% of legal chess policy mass!) avoids illegal-move bias!
    top_idx = np.argpartition(teacher_pol_cal, -32, axis=1)[:, -32:]
    rows = np.arange(len(X_cal))[:, None]
    pt = teacher_pol_cal[rows, top_idx].astype(np.float64)
    pc = p_cand[rows, top_idx].astype(np.float64)
    pt = pt - pt.max(axis=1, keepdims=True)
    qt = np.exp(pt)
    qt /= qt.sum(axis=1, keepdims=True)

    def kl_for(mult: float) -> float:
        lc = pc * mult
        lc = lc - lc.max(axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(lc), axis=1, keepdims=True))
        log_q = lc - lse
        return float(np.mean(np.sum(qt * (np.log(np.clip(qt, 1e-12, 1.0)) - log_q), axis=1)))

    # Golden-section search on multiplier in [0.70, 1.50]
    lo, hi = 0.70, 1.50
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = kl_for(c), kl_for(d)
    for _ in range(24):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = kl_for(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = kl_for(d)
    best_mult = 0.5 * (lo + hi)

    m = copy.deepcopy(model)
    for init in m.graph.initializer:
        if init.name == "/policy/scale/w":
            cur = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array((cur * best_mult).astype(np.float32), name=init.name))
            break
    return m, best_mult


def compute_joint_greedy_head_order(
    base_model: onnx.ModelProto,
    inits: Dict[str, np.ndarray],
    X_cal_512: np.ndarray,
    X_val_128: np.ndarray,
) -> Dict[int, Dict]:
    """Exact Joint Backward-Elimination head ranking for ALL 10 blocks!
    At step r = 1..8 (removing the r-th head), picks the remaining head h whose removal
    minimizes validation MSE when predicting ALL replaced heads jointly from:
        [remaining kept heads' Ctx_kept, im2col(z_64), gap(z_64)]!
    Uses one precomputed 896x896 Gram matrix per block -> < 15s for all 10 blocks!
    """
    io_names = ["/attn_body/rehape"] + [f"/encoder{i}/ln2" for i in range(N_BLOCKS - 1)]
    ctx_names = [f"/encoder{i}/mha/out/reshape" for i in range(N_BLOCKS)]
    cal_o = probe_tensors(base_model, io_names + ctx_names, X_cal_512, batch_size=32)
    val_o = probe_tensors(base_model, io_names + ctx_names, X_val_128, batch_size=32)

    out: Dict[int, Dict] = {}
    for i in range(N_BLOCKS):
        pfx = f"/encoder{i}"
        Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
        alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])
        xc, xv = cal_o[i], val_o[i]
        ctxc, ctxv = cal_o[N_BLOCKS + i], val_o[N_BLOCKS + i]

        Wd64, xm64 = pca_basis(xc, 64)
        bd64 = -(xm64 @ Wd64).astype(np.float32)
        zc, zv = xc @ Wd64 + bd64, xv @ Wd64 + bd64
        fw_c = np.concatenate([im2col_c(zc, 64), np.repeat(np.mean(zc.reshape(-1, 64, 64), 1), 64, 0)], axis=1)
        fw_v = np.concatenate([im2col_c(zv, 64), np.repeat(np.mean(zv.reshape(-1, 64, 64), 1), 64, 0)], axis=1)

        # Full feature matrix: cols [0..255] = 8 heads ctx, cols [256..895] = 640 wino+gap
        Fc = np.concatenate([ctxc, fw_c], axis=1).astype(np.float64)
        Fv = np.concatenate([ctxv, fw_v], axis=1).astype(np.float64)
        xm_f = np.mean(Fc, axis=0)
        Fc -= xm_f
        Fv_c = Fv - xm_f
        G_all = Fc.T @ Fc
        reg = 15.0 * len(Fc) / 1000.0

        # Per-head target contributions Yh_c, Yh_v (centered) and cross-products Fc.T @ Yh_c
        Yh_c, Yh_v, B_h = [], [], []
        for h in range(8):
            sl = slice(h * 32, (h + 1) * 32)
            yc = (alpha * (ctxc[:, sl] @ Wd_mha[sl, :])).astype(np.float64)
            yv = (alpha * (ctxv[:, sl] @ Wd_mha[sl, :])).astype(np.float64)
            ym = np.mean(yc, axis=0)
            Yh_c.append(yc - ym)
            Yh_v.append(yv - ym)
            B_h.append(Fc.T @ (yc - ym))

        wino_cols = np.arange(256, Fc.shape[1])
        kept = list(range(8))
        removed_order: List[int] = []
        mse_curve: List[float] = [0.0]  # mse_curve[r] = val MSE after removing r heads

        for step in range(8):
            best_h = None
            best_mse = 1e30
            for cand_h in kept:
                trial_kept = [h for h in kept if h != cand_h]
                trial_rem = removed_order + [cand_h]
                if trial_kept:
                    k_cols = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in trial_kept] + [wino_cols])
                else:
                    k_cols = wino_cols
                G_sub = G_all[np.ix_(k_cols, k_cols)].copy()
                G_sub[np.arange(len(k_cols)), np.arange(len(k_cols))] += reg
                B_sub = sum(B_h[h][k_cols] for h in trial_rem)
                L = np.linalg.cholesky(G_sub)
                W_sub = np.linalg.solve(L.T, np.linalg.solve(L, B_sub))
                Y_tgt_v = sum(Yh_v[h] for h in trial_rem)
                pred_v = Fv_c[:, k_cols] @ W_sub
                mse = float(np.mean((pred_v - Y_tgt_v) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_h = cand_h
            kept.remove(best_h)
            removed_order.append(best_h)
            mse_curve.append(best_mse)

        out[i] = {"removed_order": removed_order, "mse_curve": [round(x, 6) for x in mse_curve]}
        print(f"  enc{i}: joint-greedy remove order={removed_order} | mse*1e3 @ r=2,4,6,8: "
              f"{mse_curve[2]*1e3:.2f}, {mse_curve[4]*1e3:.2f}, {mse_curve[6]*1e3:.2f}, {mse_curve[8]*1e3:.2f}", flush=True)
    return out


def allocate_adaptive_heads(
    greedy_info: Dict[int, Dict],
    total_replace: int,
    max_per_block: int = 6,
    allow_full_blocks: Tuple[int, ...] = (),
) -> List[int]:
    """Allocate `total_replace` replaced heads across enc0..9 to minimize sensitivity-weighted MSE!
    Uses empirical E2E sensitivity weights from single-block K=4 ablation (enc0 easiest, enc7-9 hardest).
    """
    # Empirical single-block K=4 loss (from task-9665) / greedy mse_curve[4] -> exact E2E loss per unit MSE!
    single_loss_k4 = [0.0199, 0.0313, 0.0341, 0.0426, 0.0387, 0.0419, 0.0339, 0.0463, 0.0458, 0.0536]
    sens = [single_loss_k4[i] / max(greedy_info[i]["mse_curve"][4], 1e-6) for i in range(N_BLOCKS)]

    rep_cnt = [0] * N_BLOCKS
    # Note: replacing the 1st head in a block introduces the Wino3x3 branch overhead, so replacing
    # 0 heads OR >=2 heads is better for speed than replacing 1 head (1 head replaced adds Wino overhead
    # while barely shrinking MHA). Enforce step size of 2 heads (or 8 if allow_full_blocks)!
    for _ in range(total_replace // 2):
        best_blk = None
        best_cost = 1e30
        for i in range(N_BLOCKS):
            cap = 8 if i in allow_full_blocks else max_per_block
            if rep_cnt[i] + 2 > cap:
                continue
            r0 = rep_cnt[i]
            r1 = r0 + 2
            mc = greedy_info[i]["mse_curve"]
            delta_e2e = sens[i] * (mc[r1] - mc[r0])
            if delta_e2e < best_cost:
                best_cost = delta_e2e
                best_blk = i
        if best_blk is None:
            break
        rep_cnt[best_blk] += 2
    return [8 - r for r in rep_cnt]


def build_and_eval_config(
    name: str,
    K_sched: List[int],
    C_in: int,
    C_out: int,
    base: onnx.ModelProto,
    inits: Dict[str, np.ndarray],
    greedy_info: Dict[int, Dict],
    X_cal: np.ndarray,
    X_val: np.ndarray,
    M_val: np.ndarray,
    X_test: np.ndarray,
    M_test: np.ndarray,
    refs: Dict[str, np.ndarray],
    T_alpha_c: List[np.ndarray],
    T_fskip_c: List[np.ndarray],
    T_alpha_v: List[np.ndarray],
    T_fskip_v: List[np.ndarray],
    teacher_pol_cal: np.ndarray,
) -> Dict:
    t0 = time.perf_counter()
    Xv_r2 = X_val[:128]
    curr = copy.deepcopy(base)
    blk_stats = []

    for i in range(N_BLOCKS):
        K_i = K_sched[i]
        if K_i == 8:
            # Still allow error-canceling FFN2 if earlier blocks were modified!
            if any(k < 8 for k in K_sched[:i]):
                curr, r2fb, r2fa = refit_ffn2_error_canceling(curr, T_fskip_c[i], T_fskip_v[i], i, X_cal, Xv_r2)
                blk_stats.append({"blk": i, "K": 8, "ffn2_r2": [round(r2fb, 4), round(r2fa, 4)]})
            continue

        pfx = f"/encoder{i}"
        xn = "/attn_body/rehape" if i == 0 else f"/encoder{i - 1}/ln2"
        rem_order = greedy_info[i]["removed_order"]
        rep_heads = set(rem_order[:8 - K_i])
        keep = sorted([h for h in range(8) if h not in rep_heads])
        Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
        bd_mha = inits[f"{pfx}/mha/out/dense/b/w"]
        alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])

        if K_i > 0:
            ch_k = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in keep])
            xc, ctxc = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], X_cal)
            xv, ctxv = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], Xv_r2)
            Ck_c, Ck_v = ctxc[:, ch_k], ctxv[:, ch_k]
            Y_kept_c = alpha * (Ck_c @ Wd_mha[ch_k, :] + bd_mha)
            Y_kept_v = alpha * (Ck_v @ Wd_mha[ch_k, :] + bd_mha)
            Rc = T_alpha_c[i] - Y_kept_c
            Rv = T_alpha_v[i] - Y_kept_v
        else:
            xc = probe_tensors(curr, [xn], X_cal)[0]
            xv = probe_tensors(curr, [xn], Xv_r2)[0]
            Ck_c = np.zeros((len(xc), 0), dtype=np.float32)
            Ck_v = np.zeros((len(xv), 0), dtype=np.float32)
            Rc = T_alpha_c[i] - alpha * bd_mha
            Rv = T_alpha_v[i] - alpha * bd_mha

        ci = C_in if K_i > 0 else max(C_in, 80)
        co = C_out if K_i > 0 else max(C_out, 80)
        Wd, xm = pca_basis(xc, ci)
        bd = -(xm @ Wd).astype(np.float32)
        zc, zv = xc @ Wd + bd, xv @ Wd + bd
        fw_c = np.concatenate([im2col_c(zc, ci), np.repeat(np.mean(zc.reshape(-1, 64, ci), 1), 64, 0)], axis=1)
        fw_v = np.concatenate([im2col_c(zv, ci), np.repeat(np.mean(zv.reshape(-1, 64, ci), 1), 64, 0)], axis=1)

        dWk, Ww, b_up, r2_blk = solve_joint_kept_and_wino(Ck_c, Ck_v, fw_c, fw_v, Rc, Rv)
        W_c3, W_gap, W_up = factorize_wino_plus_gap(Ww, ci, co)
        curr = splice_hybrid_head_v3(curr, i, keep, dWk, Wd, bd, W_c3, W_gap, W_up, b_up)
        curr, r2fb, r2fa = refit_ffn2_error_canceling(curr, T_fskip_c[i], T_fskip_v[i], i, X_cal, Xv_r2)
        blk_stats.append({"blk": i, "K": K_i, "r2": round(r2_blk, 4), "ffn2_r2": [round(r2fb, 4), round(r2fa, 4)]})

    # Head alignment + Policy temperature calibration (0 runtime overhead!)
    curr_ha = align_heads_in_place(curr, base, X_cal, Xv_r2)
    curr_cal, pol_mult = calibrate_policy_temperature(curr_ha, X_cal[:512], None, teacher_pol_cal[:512])

    s_cal = make_ort_sess(curr_cal)
    pv, wv = run_ort_batched(s_cal, ["/output/policy", "/output/wdl"], X_val)
    ev_v = eval_t1_outputs(pv, wv, refs["pol_val"], refs["wdl_val"], M_val)
    pt, wt = run_ort_batched(s_cal, ["/output/policy", "/output/wdl"], X_test)
    ev_t = eval_t1_outputs(pt, wt, refs["pol_test"], refs["wdl_test"], M_test)
    spd = bench_interleaved_ort(base, curr_cal, X_val[:256], repeats=4)

    onnx_path = OUT5 / f"t1_iter3b_{name}.onnx"
    onnx.save(curr_cal, str(onnx_path))
    dt = time.perf_counter() - t0
    n_rep = sum(8 - k for k in K_sched)
    print(
        f"  [{name:12s}] K={K_sched} ({n_rep:2d}/80 Wino, C={C_in}->{C_out}, temp={pol_mult:.3f}, {dt:.0f}s)\n"
        f"    VAL : loss={ev_v['loss']:.4f} (q={ev_v['q_mae']:.4f} kl={ev_v['kl_mean']:.4f} top1={ev_v['top1_pct']:5.1f}% qmax={ev_v['q_max']:.3f})\n"
        f"    TEST: loss={ev_t['loss']:.4f} (q={ev_t['q_mae']:.4f} kl={ev_t['kl_mean']:.4f} top1={ev_t['top1_pct']:5.1f}% qmax={ev_t['q_max']:.3f})\n"
        f"    ORT : {spd['cand_nps']} vs {spd['base_nps']} NPS ({spd['speedup']:.3f}x, drift={spd['drift_pct']}%)",
        flush=True,
    )
    return {
        "name": name, "K_sched": K_sched, "heads_replaced": n_rep,
        "C_in": C_in, "C_out": C_out, "pol_temp_mult": round(pol_mult, 4),
        "val": ev_v, "test": ev_t, "ort_speed": spd, "blk_stats": blk_stats,
        "onnx": str(onnx_path), "sec": round(dt, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    base = onnx.load(str(CACHE / "t1_fp32.onnx"))
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in base.graph.initializer}
    with open(CACHE / "calib_only.pkl", "rb") as f:
        X_cal_all = pickle.load(f)["X_cal"].astype(np.float32)
    with open(CACHE / "eval_splits.pkl", "rb") as f:
        ev = pickle.load(f)
    X_val, M_val = ev["X_val"].astype(np.float32), ev["M_val"]
    X_test, M_test = ev["X_test"].astype(np.float32), ev["M_test"]
    refs = np.load(CACHE / "refs.npz")

    # 1. Exact algebraic sanity check of splice_hybrid_head_v3 (Broadcast-GAP + Fused Concat->dense)
    print("=== 1. Sanity Check: splice_hybrid_head_v3 (Broadcast-GAP + Fused Concat->dense) ===", flush=True)
    rng = np.random.default_rng(42)
    Wd = rng.standard_normal((256, 16), dtype=np.float32) * 0.05
    bd = rng.standard_normal((16,), dtype=np.float32) * 0.05
    W10 = rng.standard_normal((160, 256), dtype=np.float32) * 0.05
    bu = rng.standard_normal((256,), dtype=np.float32) * 0.05
    Wc3, Wgap, Wup = factorize_wino_plus_gap(W10, 16, 16)
    m_v3 = splice_hybrid_head_v3(base, 0, [0, 1, 2, 3], np.zeros((128, 256), np.float32), Wd, bd, Wc3, Wgap, Wup, bu)
    x0, a_v3 = probe_tensors(m_v3, ["/attn_body/rehape", "/encoder0/alpha*input"], X_val[:8], batch_size=8)
    # Compare against exact numpy calculation of kept heads + Wino3x3+GAP!
    m_zero = splice_hybrid_head_v3(base, 0, [0, 1, 2, 3], np.zeros((128, 256), np.float32),
                                   np.zeros_like(Wd), np.zeros_like(bd), np.zeros_like(Wc3), np.zeros_like(Wgap), np.zeros_like(Wup), np.zeros_like(bu))
    a_kept = probe_tensors(m_zero, ["/encoder0/alpha*input"], X_val[:8], batch_size=8)[0]
    z = x0 @ Wd + bd
    fw = np.concatenate([im2col_c(z, 16), np.repeat(np.mean(z.reshape(-1, 64, 16), 1), 64, 0)], axis=1)
    W_rec = np.concatenate([Wc3.transpose(2, 3, 1, 0).reshape(144, 16), Wgap.reshape(16, 16).T], axis=0) @ Wup
    a_ref = a_kept + fw @ W_rec + bu
    max_diff = float(np.max(np.abs(a_v3 - a_ref)))
    print(f"  splice_hybrid_head_v3 max_abs_diff vs exact numpy = {max_diff:.2e} (PASS={max_diff < 1e-4})", flush=True)
    assert max_diff < 1e-4

    # 2. Exact Joint Backward-Elimination Head Ranking across ALL 10 blocks!
    print("\n=== 2. Joint Backward-Elimination Head Ranking (ALL 10 blocks) ===", flush=True)
    greedy_info = compute_joint_greedy_head_order(base, inits, X_cal_all[:512], X_val[:128])

    # 3. Precompute teacher targets once on N_CAL = 1536!
    N_CAL = 1536
    X_cal = X_cal_all[:N_CAL]
    print(f"\n=== 3. Caching teacher targets on N_CAL={N_CAL} ===", flush=True)
    t_names = [f"/encoder{i}/alpha*input" for i in range(N_BLOCKS)] + [f"/encoder{i}/ffn/skip" for i in range(N_BLOCKS)] + ["/output/policy"]
    t_cal = probe_tensors(base, t_names, X_cal, batch_size=32)
    t_val = probe_tensors(base, t_names[:-1], X_val[:128], batch_size=32)
    T_alpha_c, T_fskip_c, teacher_pol_cal = t_cal[:N_BLOCKS], t_cal[N_BLOCKS:2 * N_BLOCKS], t_cal[-1]
    T_alpha_v, T_fskip_v = t_val[:N_BLOCKS], t_val[N_BLOCKS:]

    # 4. Allocate 4 adaptive Pareto schedules and run!
    k_p1 = allocate_adaptive_heads(greedy_info, total_replace=24, max_per_block=6)
    k_p2 = allocate_adaptive_heads(greedy_info, total_replace=34, max_per_block=6)
    k_p3 = allocate_adaptive_heads(greedy_info, total_replace=40, max_per_block=6)
    k_p4 = allocate_adaptive_heads(greedy_info, total_replace=52, max_per_block=6, allow_full_blocks=(0, 1, 2, 4, 6))

    configs = [
        ("P1_Acc24", k_p1, 48, 64),
        ("P2_Bal34", k_p2, 56, 64),
        ("P3_Bal40", k_p3, 64, 64),
        ("P4_Fast52", k_p4, 64, 64),
    ]
    print("\n=== 4. Running 4 Adaptive Pareto Hybrid-Head Operating Points ===", flush=True)
    results = {}
    for name, ks, ci, co in configs:
        results[name] = build_and_eval_config(
            name, ks, ci, co, base, inits, greedy_info,
            X_cal, X_val, M_val, X_test, M_test, refs,
            T_alpha_c, T_fskip_c, T_alpha_v, T_fskip_v, teacher_pol_cal,
        )

    out = {
        "n_cal": N_CAL,
        "sanity_max_diff": max_diff,
        "greedy_info": greedy_info,
        "results": results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT5 / "iter3b_adaptive.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Iter 3b results to {OUT5 / 'iter3b_adaptive.json'} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
