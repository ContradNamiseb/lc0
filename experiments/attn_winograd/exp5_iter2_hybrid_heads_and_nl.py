#!/usr/bin/env python3
"""Experiment 5 — Iter 2: Two Breakthrough Weight-Programming Upgrades on Real T1.

Track A (Fixed Nonlinear Whole-Block Distillation on enc0 & enc4):
  Fixes the 0.01 vanishing-gradient init bug from Exp 4: uses standard Xavier
  init + SwiGLU Gated 2-hop Bottleneck Winograd 3x3 (5x5 receptive field!) on
  top of R2 (Bottle96 3x3 + Axial + GlobalMean), with gradient-norm diagnostics.

Track B (Hybrid-Head Winograd+MHA Surgery across ALL 10 blocks of T1!):
  Inside each encoder block i (8 heads, d=32):
    - Keep the K most global heads (exact unmodified Q/K/V/Smolgen/Dense slices ->
      ZERO error on long-range queen/rook/bishop/knight rays!).
    - Replace the (8 - K) most local heads (chosen by highest closed-form 3x3 R^2
      per head!) with a compact Bottleneck Winograd 3x3 conv:
        256 -> C_mid -> Conv3x3(C_mid -> C_mid) -> 1x1(C_mid -> 256)
      (true low-MAC bottleneck, NOT C_mid->256 inside Conv3x3!).
    - Run sequentially across ALL 10 blocks of T1 (e.g. K=4 -> 40/80 heads
      replaced by Winograd 3x3, cutting QKV + Smolgen + MHA by 50%!) with
      closed-form FFN2 absorption and thermal-interleaved ORT benchmarking.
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
from exp5_iter1_recipes import (
    OUT5,
    extract_axial_1x7_7x1,
    im2col_c,
    pca_basis,
    refit_ffn2_in_place,
)


def col2im_c(dcol: np.ndarray, C: int) -> np.ndarray:
    B = dcol.shape[0] // 64
    dpad = np.zeros((B, 10, 10, C), dtype=np.float32)
    dcol4 = dcol.reshape(B, 8, 8, 9, C)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            dpad[:, dy:dy + 8, dx:dx + 8, :] += dcol4[:, :, :, idx, :]
            idx += 1
    return dpad[:, 1:9, 1:9, :].reshape(B * 64, C)


def silu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xc = np.clip(x, -20.0, 20.0)
    s = 1.0 / (1.0 + np.exp(-xc))
    return x * s, s


def bench_interleaved_ort(m_base: onnx.ModelProto, m_cand: onnx.ModelProto,
                          X: np.ndarray, repeats: int = 4) -> Dict[str, float]:
    sb = make_ort_sess(m_base, threads=4)
    sc = make_ort_sess(m_cand, threads=4)
    _ = run_ort_batched(sb, ["/output/policy", "/output/wdl"], X[:64], batch_size=64)
    _ = run_ort_batched(sc, ["/output/policy", "/output/wdl"], X[:64], batch_size=64)
    tb1, tc, tb2 = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_ort_batched(sb, ["/output/policy", "/output/wdl"], X, batch_size=64)
        tb1.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        run_ort_batched(sc, ["/output/policy", "/output/wdl"], X, batch_size=64)
        tc.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        run_ort_batched(sb, ["/output/policy", "/output/wdl"], X, batch_size=64)
        tb2.append(time.perf_counter() - t0)
    b_med = float(np.median(tb1 + tb2))
    c_med = float(np.median(tc))
    return {
        "base_nps": round(len(X) / b_med, 1),
        "cand_nps": round(len(X) / c_med, 1),
        "speedup": round(b_med / max(c_med, 1e-9), 3),
        "drift_pct": round(100.0 * abs(np.median(tb2) - np.median(tb1)) / max(b_med, 1e-9), 1),
    }


# ---------------------------------------------------------------------------
# Track A: Properly initialized SwiGLU Gated 2-hop Winograd 3x3 Distillation
# ---------------------------------------------------------------------------

def distill_swiglu_wino(
    X_cal: np.ndarray,   # [N*64, 256]
    R_cal: np.ndarray,   # [N*64, 256] residual Y_ref - Y_lin
    X_val: np.ndarray,
    R_val: np.ndarray,
    Y_val_var: float,
    C_g: int = 96,
    steps: int = 350,
    batch_pos: int = 32,
    lr_max: float = 3e-3,
    seed: int = 20261226,
) -> Tuple[Dict[str, np.ndarray], float, float]:
    """2-hop gated Winograd 3x3 residual (5x5 receptive field + input gating).
       z  = Conv3x3_a(X @ W_d + b_d)        [C_g]
       g  = silu(X @ W_g + b_g)             [C_g]
       u  = Conv3x3_b(z * g)                [C_g]  (2nd 3x3 hop -> 5x5 RF!)
       y  = u @ W_u + b_u                   [256]
    Proper Xavier init (W_u at 0.25/sqrt(C_g) — NO 0.01 vanishing-grad bug!).
    """
    rng = np.random.default_rng(seed)
    N_pos = X_cal.shape[0] // 64
    Wd_pca, _ = pca_basis(X_cal, C_g)
    params = {
        "W_d": Wd_pca.copy(),
        "b_d": np.zeros((C_g,), dtype=np.float32),
        "W_g": (rng.standard_normal((D_MODEL, C_g), dtype=np.float32) / math.sqrt(D_MODEL)),
        "b_g": np.zeros((C_g,), dtype=np.float32),
        "W_c1": (rng.standard_normal((9 * C_g, C_g), dtype=np.float32) / math.sqrt(9 * C_g)),
        "b_c1": np.zeros((C_g,), dtype=np.float32),
        "W_c2": (rng.standard_normal((9 * C_g, C_g), dtype=np.float32) / math.sqrt(9 * C_g)),
        "b_c2": np.zeros((C_g,), dtype=np.float32),
        "W_u": (rng.standard_normal((C_g, D_MODEL), dtype=np.float32) * (0.25 / math.sqrt(C_g))),
        "b_u": np.zeros((D_MODEL,), dtype=np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    def fwd(Xb):
        d0 = Xb @ params["W_d"] + params["b_d"]
        col1 = im2col_c(d0, C_g)
        c1 = col1 @ params["W_c1"] + params["b_c1"]
        ga = Xb @ params["W_g"] + params["b_g"]
        g, sig = silu(ga)
        h = c1 * g
        col2 = im2col_c(h, C_g)
        c2 = col2 @ params["W_c2"] + params["b_c2"]
        y = c2 @ params["W_u"] + params["b_u"]
        return y, (d0, col1, c1, ga, g, sig, h, col2, c2)

    r2_init = 1.0 - float(np.sum(R_val.astype(np.float64) ** 2)) / max(Y_val_var, 1e-12)
    best_r2 = r2_init
    best_p = {k: val.copy() for k, val in params.items()}
    step1_gnorm = 0.0

    for st in range(1, steps + 1):
        idx_pos = rng.integers(0, N_pos, size=batch_pos)
        rows = (idx_pos[:, None] * 64 + np.arange(64)[None, :]).reshape(-1)
        Xb, Rb = X_cal[rows], R_cal[rows]
        M_tok = float(Xb.shape[0])

        pred, (d0, col1, c1, ga, g, sig, h, col2, c2) = fwd(Xb)
        diff = (pred - Rb) * (2.0 / M_tok)
        g_Wu = c2.T @ diff
        g_bu = np.sum(diff, axis=0)
        dc2 = diff @ params["W_u"].T
        g_Wc2 = col2.T @ dc2
        g_bc2 = np.sum(dc2, axis=0)
        dh = col2im_c(dc2 @ params["W_c2"].T, C_g)

        dc1 = dh * g
        dg = dh * c1
        # d(x * sig(x))/dx = sig * (1 + x * (1 - sig))
        dga = dg * (sig * (1.0 + ga * (1.0 - sig)))
        g_Wg = Xb.T @ dga
        g_bg = np.sum(dga, axis=0)
        g_Wc1 = col1.T @ dc1
        g_bc1 = np.sum(dc1, axis=0)
        dd0 = col2im_c(dc1 @ params["W_c1"].T, C_g)
        g_Wd = Xb.T @ dd0
        g_bd = np.sum(dd0, axis=0)

        grads = {
            "W_d": g_Wd, "b_d": g_bd, "W_g": g_Wg, "b_g": g_bg,
            "W_c1": g_Wc1, "b_c1": g_bc1, "W_c2": g_Wc2, "b_c2": g_bc2,
            "W_u": g_Wu, "b_u": g_bu,
        }
        gn = math.sqrt(sum(float(np.sum(gv * gv)) for gv in grads.values()))
        if st == 1:
            step1_gnorm = gn
        gscale = 1.0 / max(1.0, gn / 10.0)
        lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        bc1 = 1.0 - 0.9 ** st
        bc2 = 1.0 - 0.999 ** st
        for k, p in params.items():
            gk = grads[k] * gscale
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * (gk * gk)
            if p.ndim == 2:
                p *= (1.0 - lr * 1e-4)
            p -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

        if st % 50 == 0 or st == steps:
            pv, _ = fwd(X_val)
            sse = float(np.sum((pv.astype(np.float64) - R_val.astype(np.float64)) ** 2))
            r2 = 1.0 - sse / max(Y_val_var, 1e-12)
            if r2 > best_r2:
                best_r2 = r2
                best_p = {k: val.copy() for k, val in params.items()}

    return best_p, best_r2, step1_gnorm


# ---------------------------------------------------------------------------
# Track B: Hybrid-Head Winograd+MHA Surgery in ONNX (works on ALL 10 blocks!)
# ---------------------------------------------------------------------------

def splice_hybrid_head_block(
    model: onnx.ModelProto,
    block_idx: int,
    keep_heads: List[int],     # sorted list of K global heads kept in MHA (out of 0..7)
    W_down: np.ndarray,        # [256, C_mid]
    b_down: np.ndarray,        # [C_mid]
    W_c3: np.ndarray,          # [C_mid, C_mid, 3, 3]  <-- TRUE low-MAC bottleneck!
    b_c3: np.ndarray,          # [C_mid]
    W_up: np.ndarray,          # [C_mid, 256]
    b_up: np.ndarray,          # [256]
    W_glob: Optional[np.ndarray] = None,  # [C_mid, 256]
) -> onnx.ModelProto:
    """Slice block `block_idx` MHA+Smolgen down to `K = len(keep_heads)` global heads,
    and add a compact Bottleneck Winograd 3x3 conv (C_mid -> C_mid -> 256) for the
    replaced (8 - K) local heads!

    Slices:
      - Q/K/V weights [256, 256] -> [256, K*32] and biases [256] -> [K*32]
      - /const/encoder{i}/mha/shape: [-1, 64, 8, 32] -> [-1, 64, K, 32]
      - /const/encoder{i}/mha/out/shape: [-1, 256] -> [-1, K*32]
      - mha/out/dense/w [256, 256] -> [K*32, 256]
      - smolgen/dense2/w & b & ln2 -> sliced to K*32? Wait: smolgen dense2 outputs
        [8 * 32 = 256] -> reshape [-1, 8, 32] -> MatMul global smolgen_w [32, 4096]
        -> reshape [-1, 8, 64, 64]! So slicing dense2/w, dense2/b, ln2/scale, ln2/bias
        to `keep_heads` (each 32 channels) AND updating smolgen/gen_from/shape +
        smolgen/out/shape from 8 -> K cuts Smolgen compute proportionally too!!
    """
    m = copy.deepcopy(model)
    K = len(keep_heads)
    d = 32
    D_keep = K * d
    ch_idx = np.concatenate([np.arange(h * d, (h + 1) * d) for h in keep_heads])

    pfx = f"/encoder{block_idx}"
    inits = {init.name: init for init in m.graph.initializer}

    def set_arr(name: str, arr: np.ndarray):
        inits[name].CopyFrom(numpy_helper.from_array(arr, name=name))

    def get_arr(name: str) -> np.ndarray:
        return numpy_helper.to_array(inits[name])

    # 1. Slice Q, K, V projections [256, 256] -> [256, K*32] and biases [256] -> [K*32]
    for qkv in ("Q", "K", "V"):
        W = get_arr(f"{pfx}/mha/{qkv}/w/w")
        b = get_arr(f"{pfx}/mha/{qkv}/b/w")
        set_arr(f"{pfx}/mha/{qkv}/w/w", W[:, ch_idx].copy())
        set_arr(f"{pfx}/mha/{qkv}/b/w", b[ch_idx].copy())

    # 2. Slice output dense projection [256, 256] -> [K*32, 256] (keep dense/b unchanged!)
    Wd = get_arr(f"{pfx}/mha/out/dense/w/w")
    set_arr(f"{pfx}/mha/out/dense/w/w", Wd[ch_idx, :].copy())

    # 3. Update MHA reshape constants
    sh_qkv = get_arr(f"/const{pfx}/mha/shape").copy()
    sh_qkv[-2] = K
    set_arr(f"/const{pfx}/mha/shape", sh_qkv)

    sh_out = get_arr(f"/const{pfx}/mha/out/shape").copy()
    sh_out[-1] = D_keep
    set_arr(f"/const{pfx}/mha/out/shape", sh_out)

    # 4. Slice Smolgen dense2 (and ln2 if per-head) from 8 -> K heads!
    # Check smolgen/gen_from/shape and smolgen/dense2/w/w shape first
    sh_gen = get_arr(f"/const{pfx}/smolgen/gen_from/shape").copy()  # [-1, 8, gen_sz]
    gen_sz = int(sh_gen[-1])
    sg_idx = np.concatenate([np.arange(h * gen_sz, (h + 1) * gen_sz) for h in keep_heads])

    # Wait: smolgen/ln2 normalizes across ALL 8*gen_sz channels jointly!
    # To preserve 100% EXACT Smolgen values for the kept K heads, keep dense2+ln2
    # intact and simply Gather the K kept heads along axis 1 after reshape!
    # That still cuts smol_weight_gen [K, 256] @ [256, 4096] (the BIGGEST Smolgen matmul!)
    # by (8-K)/8 = 50% with ZERO Smolgen numerical error!
    sh_out_sg = get_arr(f"/const{pfx}/smolgen/out/shape").copy()
    sh_out_sg[1] = K
    set_arr(f"/const{pfx}/smolgen/out/shape", sh_out_sg)

    tag = f"/hh_b{block_idx}"
    kh_name = f"{tag}/keep_heads"
    m.graph.initializer.append(numpy_helper.from_array(np.array(keep_heads, dtype=np.int64), name=kh_name))

    # Rewire smolgen/gen_from/reshape -> Gather(axis=1, keep_heads) -> smol_weight_gen
    gen_out = f"{pfx}/smolgen/gen_from/reshape"
    gen_sliced = f"{tag}/sg_kept"
    nodes = list(m.graph.node)
    new_nodes = []
    for n in nodes:
        if n.name == f"{pfx}/smolgen/smol_weight_gen":
            new_nodes.append(helper.make_node("Gather", [gen_out, kh_name], [gen_sliced],
                                              axis=1, name=f"{tag}/sg_gather"))
            n2 = copy.deepcopy(n)
            n2.input[0] = gen_sliced
            new_nodes.append(n2)
        else:
            new_nodes.append(n)

    # 5. Add parallel Bottleneck Winograd 3x3 conv branch for the replaced (8 - K) local heads,
    #    feeding into `/encoder{i}/mha/out/skip` via an Add with `/encoder{i}/alpha*input`!
    x_in_name = "/attn_body/rehape" if block_idx == 0 else f"/encoder{block_idx - 1}/ln2"
    alpha_out = f"{pfx}/alpha*input"
    skip_name = f"{pfx}/mha/out/skip"
    C_mid = W_down.shape[1]

    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, C_mid], dtype=np.int64), name=f"{tag}/s_hwc"),
        numpy_helper.from_array(np.array([-1, C_mid], dtype=np.int64), name=f"{tag}/s_flat_m"),
        numpy_helper.from_array(W_down.astype(np.float32), name=f"{tag}/wd"),
        numpy_helper.from_array(b_down.astype(np.float32), name=f"{tag}/bd"),
        numpy_helper.from_array(W_c3.astype(np.float32), name=f"{tag}/wc3"),
        numpy_helper.from_array(b_c3.astype(np.float32), name=f"{tag}/bc3"),
        numpy_helper.from_array(W_up.astype(np.float32), name=f"{tag}/wu"),
        numpy_helper.from_array(b_up.astype(np.float32), name=f"{tag}/bu"),
    ])

    conv_nodes = [
        helper.make_node("MatMul", [x_in_name, f"{tag}/wd"], [f"{tag}/zm"], name=f"{tag}/mm_d"),
        helper.make_node("Add", [f"{tag}/zm", f"{tag}/bd"], [f"{tag}/zb"], name=f"{tag}/add_d"),
        helper.make_node("Reshape", [f"{tag}/zb", f"{tag}/s_hwc"], [f"{tag}/z_hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/z_hwc"], [f"{tag}/z_nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wc3", f"{tag}/bc3"], [f"{tag}/y_nchw"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c3"),
        helper.make_node("Transpose", [f"{tag}/y_nchw"], [f"{tag}/y_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/y_hwc", f"{tag}/s_flat_m"], [f"{tag}/y_flat_m"], name=f"{tag}/r2"),
        helper.make_node("MatMul", [f"{tag}/y_flat_m", f"{tag}/wu"], [f"{tag}/y_up"], name=f"{tag}/mm_u"),
        helper.make_node("Add", [f"{tag}/y_up", f"{tag}/bu"], [f"{tag}/y_loc"], name=f"{tag}/add_u"),
    ]
    loc_out = f"{tag}/y_loc"
    if W_glob is not None:
        m.graph.initializer.extend([
            numpy_helper.from_array(W_glob.T.reshape(D_MODEL, C_mid, 1, 1).astype(np.float32), name=f"{tag}/wg"),
            numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=f"{tag}/s_flat_d"),
            numpy_helper.from_array(np.array([1, 64, 1], dtype=np.int64), name=f"{tag}/rep64"),
        ])
        # GAP [B, C_mid, 1, 1] -> Conv1x1 [B, 256, 1, 1] -> Reshape [B, 1, 256] -> Tile [B, 64, 256] -> Reshape [-1, 256]
        m.graph.initializer.append(numpy_helper.from_array(np.array([-1, 1, D_MODEL], dtype=np.int64), name=f"{tag}/s_b1d"))
        conv_nodes.extend([
            helper.make_node("GlobalAveragePool", [f"{tag}/z_nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
            helper.make_node("Conv", [f"{tag}/gap", f"{tag}/wg"], [f"{tag}/gproj"], kernel_shape=[1, 1], name=f"{tag}/cg"),
            helper.make_node("Reshape", [f"{tag}/gproj", f"{tag}/s_b1d"], [f"{tag}/gb1d"], name=f"{tag}/rg1"),
            helper.make_node("Tile", [f"{tag}/gb1d", f"{tag}/rep64"], [f"{tag}/gb64d"], name=f"{tag}/tile_g"),
            helper.make_node("Reshape", [f"{tag}/gb64d", f"{tag}/s_flat_d"], [f"{tag}/gflat"], name=f"{tag}/rg2"),
            helper.make_node("Add", [loc_out, f"{tag}/gflat"], [f"{tag}/y_loc_g"], name=f"{tag}/add_g"),
        ])
        loc_out = f"{tag}/y_loc_g"

    # Combine kept-head MHA output (alpha_out) + local-head Winograd output (loc_out) before skip!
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


def factorize_conv3x3_bottleneck(W_9cd: np.ndarray, C_mid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact SVD factorization of [9*C_mid, 256] into:
       W_c3 [C_mid, C_mid, 3, 3] (ONNX)  and  W_up [C_mid, 256]
    so Conv3x3 operates strictly at C_mid -> C_mid (true low-MAC Winograd!).
    """
    # W_9cd: [9*C_mid, 256]. SVD: U[:, :C_mid] * S[:C_mid] @ Vt[:C_mid, :]
    U, S, Vt = np.linalg.svd(W_9cd.astype(np.float64), full_matrices=False)
    r = min(C_mid, len(S))
    W_left = (U[:, :r] * np.sqrt(S[:r])[None, :]).astype(np.float32)  # [9*C_mid, r]
    W_up = (np.sqrt(S[:r])[:, None] * Vt[:r, :]).astype(np.float32)   # [r, 256]
    if r < C_mid:
        W_left = np.pad(W_left, ((0, 0), (0, C_mid - r)))
        W_up = np.pad(W_up, ((0, C_mid - r), (0, 0)))
    W_c3 = W_left.reshape(3, 3, C_mid, C_mid).transpose(3, 2, 0, 1).copy()
    return W_c3, W_up


def main() -> None:
    t0 = time.perf_counter()
    base_model = onnx.load(str(CACHE / "t1_fp32.onnx"))
    with open(CACHE / "calib_only.pkl", "rb") as f:
        X_cal = pickle.load(f)["X_cal"].astype(np.float32)
    with open(CACHE / "eval_splits.pkl", "rb") as f:
        ev = pickle.load(f)
    X_val, M_val = ev["X_val"].astype(np.float32), ev["M_val"]
    X_test, M_test = ev["X_test"].astype(np.float32), ev["M_test"]
    refs = np.load(CACHE / "refs.npz")
    inits_base = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in base_model.graph.initializer}

    # =======================================================================
    # TRACK A: Fixed-Init SwiGLU 2-Hop Winograd 3x3 (5x5 RF) on enc0 & enc4
    # =======================================================================
    print("=== TRACK A: Fixed-Init SwiGLU 2-Hop Winograd (5x5 RF) Residual Distillation ===", flush=True)
    N_CAL_A = 512
    track_a = {}
    for blk in (0, 4):
        xn = "/attn_body/rehape" if blk == 0 else f"/encoder{blk - 1}/ln2"
        yn = f"/encoder{blk}/alpha*input"
        pm = copy.deepcopy(base_model)
        for nm in (xn, yn):
            if nm not in {o.name for o in pm.graph.output}:
                pm.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
        ps = make_ort_sess(pm)
        xc, yc = run_ort_batched(ps, [xn, yn], X_cal[:N_CAL_A], batch_size=32)
        xv, yv = run_ort_batched(ps, [xn, yn], X_val[:128], batch_size=32)

        Wd96, xm96 = pca_basis(xc, 96)
        bd96 = -(xm96 @ Wd96).astype(np.float32)
        zc, zv = xc @ Wd96 + bd96, xv @ Wd96 + bd96
        Fc = np.concatenate([im2col_c(zc, 96), extract_axial_1x7_7x1(zc, 96),
                             np.repeat(np.mean(zc.reshape(-1, 64, 96), 1), 64, 0)], axis=1)
        Fv = np.concatenate([im2col_c(zv, 96), extract_axial_1x7_7x1(zv, 96),
                             np.repeat(np.mean(zv.reshape(-1, 64, 96), 1), 64, 0)], axis=1)
        W_all, b_lin, r2_lin, _ = solve_ridge(Fc, yc, Fv, yv)
        Rc = (yc - (Fc @ W_all + b_lin)).astype(np.float32)
        Rv = (yv - (Fv @ W_all + b_lin)).astype(np.float32)
        yvar = float(np.sum((yv.astype(np.float64) - np.mean(yv, axis=0, dtype=np.float64)) ** 2))
        td = time.perf_counter()
        _, r2_nl, g1 = distill_swiglu_wino(xc, Rc, xv, Rv, yvar, C_g=96, steps=300, batch_pos=32, lr_max=3e-3, seed=2026 + blk)
        dt = time.perf_counter() - td
        track_a[f"enc{blk}"] = {"r2_lin": round(r2_lin, 4), "r2_swiglu_5x5": round(r2_nl, 4),
                                "delta_r2": round(r2_nl - r2_lin, 4), "step1_gnorm": round(g1, 3), "sec": round(dt, 1)}
        print(f"  enc{blk}: R2 linear(3x3+Axial)={r2_lin:.4f} -> +SwiGLU_2hop_5x5={r2_nl:.4f} "
              f"(+{r2_nl - r2_lin:.4f}, gnorm1={g1:.2f}, {dt:.1f}s)", flush=True)

    # =======================================================================
    # TRACK B: Hybrid-Head Winograd+MHA Surgery across ALL 10 blocks of T1!
    # =======================================================================
    print("\n=== TRACK B: Hybrid-Head Winograd+MHA Surgery Across ALL 10 Blocks of T1 ===", flush=True)
    # Probe per-head replaceability across all 10 blocks using teacher's /encoder{i}/mha/out/reshape
    # Notice: alpha * (out_reshape @ dense_w + dense_b) = alpha*dense_b + sum_{h=0..7} alpha * (ctx_h @ dense_w[h])!
    # So each head h's exact additive contribution to alpha*input is:
    #   Y_h = alpha * (out_reshape[:, 32*h : 32*(h+1)] @ dense_w[32*h : 32*(h+1), :]) !
    N_CAL_B = 512
    io_names = ["/attn_body/rehape"] + [f"/encoder{i}/ln2" for i in range(N_BLOCKS - 1)]
    ctx_names = [f"/encoder{i}/mha/out/reshape" for i in range(N_BLOCKS)]
    pm_b = copy.deepcopy(base_model)
    have = {o.name for o in pm_b.graph.output}
    for nm in io_names + ctx_names:
        if nm not in have:
            pm_b.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    bsess = make_ort_sess(pm_b)
    cal_b = run_ort_batched(bsess, io_names + ctx_names, X_cal[:N_CAL_B], batch_size=32)
    val_b = run_ort_batched(bsess, io_names + ctx_names, X_val[:128], batch_size=32)

    X_cal_blk = cal_b[:N_BLOCKS]
    Ctx_cal_blk = cal_b[N_BLOCKS:]
    X_val_blk = val_b[:N_BLOCKS]
    Ctx_val_blk = val_b[N_BLOCKS:]

    # Rank all 8 heads in each block by how accurately a 3x3 Winograd conv fits each head's output!
    # Use a fast shared Gram matrix per block (C_mid=64 -> 576 features -> 0.05s per block for ALL 8 heads at once!)
    head_rankings = {}
    print("  Per-block head replaceability (fitting each head's exact residual delta with 3x3 Winograd, C_mid=64):", flush=True)
    for i in range(N_BLOCKS):
        pfx = f"/encoder{i}"
        W_dense = inits_base[f"{pfx}/mha/out/dense/w/w"]  # [256, 256]
        alpha = float(inits_base[f"{pfx}/alpha*input/w"].reshape(-1)[0])
        Wd64, xm64 = pca_basis(X_cal_blk[i], 64)
        bd64 = -(xm64 @ Wd64).astype(np.float32)
        zc = X_cal_blk[i] @ Wd64 + bd64
        zv = X_val_blk[i] @ Wd64 + bd64
        Fc = np.concatenate([im2col_c(zc, 64), np.repeat(np.mean(zc.reshape(-1, 64, 64), 1), 64, 0)], axis=1)
        Fv = np.concatenate([im2col_c(zv, 64), np.repeat(np.mean(zv.reshape(-1, 64, 64), 1), 64, 0)], axis=1)

        # Precompute shared ridge inverse once for all 8 heads!
        xm_f = np.mean(Fc, axis=0, dtype=np.float64)
        Fc_c = (Fc - xm_f).astype(np.float64)
        G = Fc_c.T @ Fc_c
        G[np.arange(G.shape[0]), np.arange(G.shape[0])] += 10.0 * len(Fc) / 1000.0
        L = np.linalg.cholesky(G)

        head_info = []
        for h in range(8):
            sl = slice(h * 32, (h + 1) * 32)
            Yhc = (alpha * (Ctx_cal_blk[i][:, sl] @ W_dense[sl, :])).astype(np.float64)
            Yhv = (alpha * (Ctx_val_blk[i][:, sl] @ W_dense[sl, :])).astype(np.float64)
            ym = np.mean(Yhc, axis=0)
            B_rhs = Fc_c.T @ (Yhc - ym)
            W_h = np.linalg.solve(L.T, np.linalg.solve(L, B_rhs))
            b_h = ym - xm_f @ W_h
            pred = Fv.astype(np.float64) @ W_h + b_h
            mse = float(np.mean((pred - Yhv) ** 2))
            var = float(np.mean((Yhv - np.mean(Yhv, axis=0)) ** 2))
            r2 = 1.0 - mse / max(var, 1e-12)
            # Importance-weighted error: actual SSE = mse! Lower MSE = less damage to replace!
            head_info.append({"h": h, "r2": round(r2, 3), "mse": round(mse, 6), "var": round(var, 6)})
        # Sort by lowest residual MSE (least total error added to the residual stream!)
        head_info.sort(key=lambda d: d["mse"])
        head_rankings[i] = head_info
        top4 = [(d["h"], d["r2"], round(d["mse"] * 1e3, 2)) for d in head_info[:4]]
        print(f"    enc{i}: easiest 4 heads (h, R2, mse*1e3) = {top4}", flush=True)

    # Test ALL-10-BLOCK Hybrid-Head Surgery for K_keep in {6 (20/80 heads Wino), 4 (40/80 heads Wino), 2 (60/80 heads Wino)}
    track_b_results = {}
    for K_keep, C_mid in ((6, 48), (4, 64), (2, 80)):
        print(f"\n  --- Track B: ALL 10 blocks K_keep={K_keep}/8 MHA + Bottleneck Wino3x3 (C_mid={C_mid}, {10*(8-K_keep)}/80 heads replaced!) ---", flush=True)
        curr = copy.deepcopy(base_model)
        tb_all = time.perf_counter()
        for i in range(N_BLOCKS):
            pfx = f"/encoder{i}"
            W_dense = inits_base[f"{pfx}/mha/out/dense/w/w"]
            alpha = float(inits_base[f"{pfx}/alpha*input/w"].reshape(-1)[0])
            # Lowest-MSE (8 - K_keep) heads are replaced by Winograd 3x3; highest-MSE K_keep heads stay exact MHA!
            replace_heads = sorted([d["h"] for d in head_rankings[i][:8 - K_keep]])
            keep_heads = sorted([d["h"] for d in head_rankings[i][8 - K_keep:]])

            # Sequential probe of current input X_in[i]
            x_in_name = "/attn_body/rehape" if i == 0 else f"/encoder{i - 1}/ln2"
            pm_x = copy.deepcopy(curr)
            if x_in_name not in {o.name for o in pm_x.graph.output}:
                pm_x.graph.output.append(helper.make_tensor_value_info(x_in_name, TensorProto.FLOAT, None))
            xs = make_ort_sess(pm_x)
            xc = run_ort_batched(xs, [x_in_name], X_cal[:N_CAL_B], batch_size=32)[0]
            xv = run_ort_batched(xs, [x_in_name], X_val[:128], batch_size=32)[0]

            # Exact teacher target = sum of the replaced heads' contributions!
            Yc = np.zeros((len(xc), D_MODEL), dtype=np.float32)
            Yv = np.zeros((len(xv), D_MODEL), dtype=np.float32)
            for h in replace_heads:
                sl = slice(h * 32, (h + 1) * 32)
                Yc += alpha * (Ctx_cal_blk[i][:, sl] @ W_dense[sl, :])
                Yv += alpha * (Ctx_val_blk[i][:, sl] @ W_dense[sl, :])

            Wd, xm = pca_basis(xc, C_mid)
            bd = -(xm @ Wd).astype(np.float32)
            zc, zv = xc @ Wd + bd, xv @ Wd + bd
            Fc = np.concatenate([im2col_c(zc, C_mid), np.repeat(np.mean(zc.reshape(-1, 64, C_mid), 1), 64, 0)], axis=1)
            Fv = np.concatenate([im2col_c(zv, C_mid), np.repeat(np.mean(zv.reshape(-1, 64, C_mid), 1), 64, 0)], axis=1)
            W_all, b_up, r2_blk, _ = solve_ridge(Fc, Yc, Fv, Yv, lambdas=(0.5, 5.0, 50.0))
            W_c3, W_up = factorize_conv3x3_bottleneck(W_all[:9 * C_mid], C_mid)
            W_glob = W_all[9 * C_mid:].copy()
            b_c3 = np.zeros((C_mid,), dtype=np.float32)

            curr = splice_hybrid_head_block(curr, i, keep_heads, Wd, bd, W_c3, b_c3, W_up, b_up, W_glob=W_glob)
            # Apply closed-form FFN2 absorption on this block!
            curr, _, _ = refit_ffn2_in_place(curr, base_model, i, X_cal[:N_CAL_B], X_val[:128])

        # Evaluate full 10-block hybrid-head model on X_val and locked X_test + thermal-interleaved ORT speed!
        s_curr = make_ort_sess(curr)
        pv, wv = run_ort_batched(s_curr, ["/output/policy", "/output/wdl"], X_val)
        m_val = eval_t1_outputs(pv, wv, refs["pol_val"], refs["wdl_val"], M_val)
        pt, wt = run_ort_batched(s_curr, ["/output/policy", "/output/wdl"], X_test)
        m_test = eval_t1_outputs(pt, wt, refs["pol_test"], refs["wdl_test"], M_test)
        spd = bench_interleaved_ort(base_model, curr, X_val[:256], repeats=4)
        onnx_out = OUT5 / f"t1_hybrid_heads_K{K_keep}_C{C_mid}.onnx"
        onnx.save(curr, str(onnx_out))
        dt = time.perf_counter() - tb_all
        print(
            f"    K={K_keep}/8 (C_mid={C_mid}, {dt:.1f}s) | "
            f"VAL loss={m_val['loss']:.4f} (q={m_val['q_mae']:.4f} kl={m_val['kl_mean']:.4f} top1={m_val['top1_pct']:5.1f}% qmax={m_val['q_max']:.3f}) | "
            f"TEST loss={m_test['loss']:.4f} (top1={m_test['top1_pct']:5.1f}% qmax={m_test['q_max']:.3f}) | "
            f"ORT={spd['cand_nps']} vs {spd['base_nps']} NPS ({spd['speedup']:.3f}x, drift={spd['drift_pct']}%)",
            flush=True,
        )
        track_b_results[f"K{K_keep}_C{C_mid}"] = {
            "K_keep": K_keep, "C_mid": C_mid, "heads_replaced": 10 * (8 - K_keep),
            "val": m_val, "test": m_test, "ort_speed": spd, "onnx": str(onnx_out), "sec": round(dt, 1),
        }

    out = {
        "track_a_swiglu_5x5": track_a,
        "head_rankings": head_rankings,
        "track_b_hybrid_heads": track_b_results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT5 / "iter2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Iter 2 results to {OUT5 / 'iter2_results.json'} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
