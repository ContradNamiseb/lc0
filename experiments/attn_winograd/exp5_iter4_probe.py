#!/usr/bin/env python3
"""Experiment 5 — Iter 4a: Fast Probe of Two Zero-FLOP / Low-FLOP Nonlinear Breakthroughs.

Test 1 (ZERO extra runtime FLOPs — Value Head Nonlinear Adam Distillation):
  On frozen /encoder9/ln2 features of saved P1_Acc24 & P3_Bal40 (with temp restored to 1.0),
  jointly fine-tune ALL 3 Value head layers (value/embed -> Mish -> value/dense1 -> Mish ->
  value/dense2 -> Softmax) on X_cal[:2048] minimizing exact WDL KL + Q L1 loss!

Test 2 (ZERO extra runtime FLOPs vs Low-FLOP Gated Wino3x3 on enc4 K=4):
  Compare on enc4 (K=4, C_in=64, C_out=64):
    A. Iter 3b baseline (Linear Joint+Wino3x3+BroadcastGAP + Error-Canceling FFN2)
    B. + Zero-FLOP Joint-Block Nonlinear Distillation: fine-tune (W_c3, W_gap, W_up,
         W_dense_kept, ffn/dense1, ffn/dense2) jointly through LayerNorm(ln1) + SqrReLU
         to match teacher /encoder4/ln2 directly!
    C. + Gated Winograd 3x3 (WinoGate: y = Conv3x3(z) + GAP(z) + Conv3x3_g(z * silu(X @ W_g)))
         jointly distilled through ln1 + FFN to match teacher /encoder4/ln2!
"""
from __future__ import annotations

import copy
import json
import math
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from exp4_t1_surgery_probe import (
    CACHE,
    D_MODEL,
    eval_t1_outputs,
    make_ort_sess,
    run_ort_batched,
)
from exp5_iter1_recipes import OUT5, im2col_c, pca_basis
from exp5_iter2_hybrid_heads_and_nl import col2im_c, silu
from exp5_iter3_ablation import (
    probe_tensors,
    refit_ffn2_error_canceling,
    solve_joint_kept_and_wino,
)
from exp5_iter3b_adaptive import (
    factorize_wino_plus_gap,
    splice_hybrid_head_v3,
)


def mish_fwd_bwd(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Mish(x) = x * tanh(softplus(x)) and dMish/dx."""
    xc = np.clip(x, -20.0, 20.0)
    sp = np.log1p(np.exp(xc))
    th = np.tanh(sp)
    sig = 1.0 / (1.0 + np.exp(-xc))
    y = x * th
    # d/dx [x * tanh(sp)] = th + x * (1 - th^2) * sig
    dy = th + x * (1.0 - th * th) * sig
    return y.astype(np.float32), dy.astype(np.float32)


def ln_fwd_bwd(x: np.ndarray, scale: np.ndarray, bias: np.ndarray, eps: float = 1e-5):
    """Exact LayerNorm forward + backward over last axis."""
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xn = xc * inv_std
    y = xn * scale + bias
    return y, (xn, inv_std, scale)


def ln_bwd(dy: np.ndarray, cache) -> np.ndarray:
    xn, inv_std, scale = cache
    D = dy.shape[-1]
    dxn = dy * scale
    dmean = np.mean(dxn, axis=-1, keepdims=True)
    dmean_xn = np.mean(dxn * xn, axis=-1, keepdims=True)
    return (dxn - dmean - xn * dmean_xn) * inv_std


def distill_value_head_adam(
    model: onnx.ModelProto,
    X_cal: np.ndarray,        # [N, 112, 8, 8]
    wdl_t_cal: np.ndarray,    # [N, 3]
    X_val_h: np.ndarray,      # [Nv, 112, 8, 8]
    wdl_t_val: np.ndarray,    # [Nv, 3]
    steps: int = 450,
    batch_pos: int = 128,
    lr_max: float = 1.5e-3,
    reg_w0: float = 2e-4,
    seed: int = 2026,
) -> Tuple[onnx.ModelProto, float, float]:
    """Zero-FLOP nonlinear Adam distillation of ALL 3 Value head layers:
      /value/embed (256->32) -> Mish -> Reshape(2048) -> /value/dense1 (2048->128) -> Mish -> /value/dense2 (128->3) -> Softmax
    Minimizes exact WDL_KL + 1.5 * smooth_L1(Q) + reg_w0 * ||W - W0||^2!
    """
    Hc = probe_tensors(model, ["/encoder9/ln2"], X_cal, batch_size=64)[0].reshape(len(X_cal), 64, 256)
    Hv = probe_tensors(model, ["/encoder9/ln2"], X_val_h, batch_size=64)[0].reshape(len(X_val_h), 64, 256)

    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in model.graph.initializer}
    keys = [
        ("We", "/value/embed/matmul/w"), ("be", "/value/embed/add/w"),
        ("W1", "/value/dense1/matmul/w"), ("b1", "/value/dense1/add/w"),
        ("W2", "/value/dense2/matmul/w"), ("b2", "/value/dense2/add/w"),
    ]
    p0 = {k: inits[nm].copy() for k, nm in keys}
    params = {k: v.copy() for k, v in p0.items()}
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}

    q_vec = np.array([1.0, 0.0, -1.0], dtype=np.float32)
    qt_cal = wdl_t_cal @ q_vec
    qt_val = wdl_t_val @ q_vec

    def fwd_val(H):
        B = H.shape[0]
        h2d = H.reshape(B * 64, 256)
        e_pre = h2d @ params["We"] + params["be"]
        e_act, e_d = mish_fwd_bwd(e_pre)
        flat = e_act.reshape(B, 2048)
        d1_pre = flat @ params["W1"] + params["b1"]
        d1_act, d1_d = mish_fwd_bwd(d1_pre)
        logits = d1_act @ params["W2"] + params["b2"]
        lm = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(lm)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        return probs, (h2d, e_d, flat, d1_d, d1_act)

    pv0, _ = fwd_val(Hv)
    qmae0 = float(np.mean(np.abs(pv0 @ q_vec - qt_val)))
    best_qmae = qmae0
    best_p = {k: v.copy() for k, v in params.items()}
    rng = np.random.default_rng(seed)
    N = len(X_cal)

    for st in range(1, steps + 1):
        idx = rng.integers(0, N, size=batch_pos)
        Hb, wt, qt = Hc[idx], wdl_t_cal[idx], qt_cal[idx]
        probs, (h2d, e_d, flat, d1_d, d1_act) = fwd_val(Hb)

        # Gradient of KL(wt || probs) wrt logits = (probs - wt) / B
        dlog_kl = (probs - wt) / batch_pos
        # Gradient of 1.5 * huber(q - qt, delta=0.02) wrt logits:
        q_pred = probs @ q_vec
        dq = q_pred - qt
        delta = 0.02
        # dL/dq
        dL_dq = np.where(np.abs(dq) <= delta, dq / delta, np.sign(dq)) * (1.5 / batch_pos)
        # dq/dlogits_k = probs_k * (q_vec_k - q_pred)
        dlog_q = (dL_dq[:, None]) * probs * (q_vec[None, :] - q_pred[:, None])
        dlog = dlog_kl + dlog_q

        g_W2 = d1_act.T @ dlog
        g_b2 = np.sum(dlog, axis=0)
        dd1_act = dlog @ params["W2"].T
        dd1_pre = dd1_act * d1_d
        g_W1 = flat.T @ dd1_pre
        g_b1 = np.sum(dd1_pre, axis=0)
        dflat = dd1_pre @ params["W1"].T
        de_pre = dflat.reshape(batch_pos * 64, 32) * e_d
        g_We = h2d.T @ de_pre
        g_be = np.sum(de_pre, axis=0)

        grads = {"We": g_We, "be": g_be, "W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}
        # L2 anchor toward pretrained weights p0 (prevents overfitting!)
        for k in grads:
            grads[k] = grads[k] + reg_w0 * (params[k] - p0[k])

        lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        bc1, bc2 = 1.0 - 0.9 ** st, 1.0 - 0.999 ** st
        for k, p in params.items():
            gk = grads[k]
            m_opt[k] = 0.9 * m_opt[k] + 0.1 * gk
            v_opt[k] = 0.999 * v_opt[k] + 0.001 * (gk * gk)
            p -= lr * (m_opt[k] / bc1) / (np.sqrt(v_opt[k] / bc2) + 1e-8)

        if st % 30 == 0 or st == steps:
            pv, _ = fwd_val(Hv)
            qm = float(np.mean(np.abs(pv @ q_vec - qt_val)))
            if qm < best_qmae:
                best_qmae = qm
                best_p = {k: v.copy() for k, v in params.items()}

    m_out = copy.deepcopy(model)
    nm_map = {nm: best_p[k] for k, nm in keys}
    for init in m_out.graph.initializer:
        if init.name in nm_map:
            init.CopyFrom(numpy_helper.from_array(nm_map[init.name].astype(np.float32), name=init.name))
    return m_out, qmae0, best_qmae


def distill_block_joint_ln2(
    model: onnx.ModelProto,
    block_idx: int,
    keep_heads: List[int],
    X_in_c: np.ndarray,          # [N*64, 256]
    Ctx_k_c: np.ndarray,         # [N*64, K*32]
    T_ln2_c: np.ndarray,         # [N*64, 256] teacher /encoder{i}/ln2
    X_in_v: np.ndarray,
    Ctx_k_v: np.ndarray,
    T_ln2_v: np.ndarray,
    steps: int = 220,
    batch_pos: int = 32,
    lr_max: float = 1.5e-3,
    seed: int = 2026,
) -> Tuple[onnx.ModelProto, float, float]:
    """ZERO-FLOP Joint-Block Nonlinear Distillation!
    Fine-tunes the ALREADY-EXISTING weights of spliced block `block_idx`:
      - Wino branch: W_c3, W_gap, W_up (inside fused dense/w)
      - Kept MHA output projection: W_dense_kept (inside fused dense/w), dense/b
      - FFN: ffn/dense1/w, b AND ffn/dense2/w, b
    jointly through LayerNorm(ln1), SqrReLU, and LayerNorm(ln2) to minimize
    MSE(ln2_curr, teacher_ln2)! Adds ZERO extra ops or FLOPs!
    """
    pfx = f"/encoder{block_idx}"
    tag = f"/hh_b{block_idx}"
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in model.graph.initializer}

    K = len(keep_heads)
    Dk = K * 32
    alpha_mha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])
    alpha_ffn = float(inits[f"{pfx}/ffn/alpha/w"].reshape(-1)[0])
    ln1_s, ln1_b = inits[f"{pfx}/ln1/w/scale"], inits[f"{pfx}/ln1/w/bias"]
    ln2_s, ln2_b = inits[f"{pfx}/ln2/w/scale"], inits[f"{pfx}/ln2/w/bias"]

    Wd = inits[f"{tag}/wd"]
    bd = inits[f"{tag}/bd"]
    C_in = Wd.shape[1]
    Wc3_onnx = inits[f"{tag}/wc3"]       # [C_out, C_in, 3, 3]
    Wgap_onnx = inits[f"{tag}/wgap"]     # [C_out, C_in, 1, 1]
    C_out = Wc3_onnx.shape[0]
    # Flatten [9*C_in, C_out] and [C_in, C_out] for fast matmul
    Wc3_mat = Wc3_onnx.transpose(2, 3, 1, 0).reshape(9 * C_in, C_out).copy()
    Wgap_mat = Wgap_onnx.reshape(C_out, C_in).T.copy()

    # Precompute frozen PCA features z = X_in @ Wd + bd (saves 30% step time!)
    zc = (X_in_c @ Wd + bd).astype(np.float32)
    zv = (X_in_v @ Wd + bd).astype(np.float32)
    im_c, im_v = im2col_c(zc, C_in), im2col_c(zv, C_in)
    gm_c = np.repeat(np.mean(zc.reshape(-1, 64, C_in), 1), 64, 0)
    gm_v = np.repeat(np.mean(zv.reshape(-1, 64, C_in), 1), 64, 0)

    params = {
        "Wc3": Wc3_mat,
        "Wgap": Wgap_mat,
        "Wd_fused": inits[f"{pfx}/mha/out/dense/w/w"].copy(),  # [Dk + C_out, 256]
        "bd_mha": inits[f"{pfx}/mha/out/dense/b/w"].copy(),
        "Wf1": inits[f"{pfx}/ffn/dense1/w/w"].copy(),
        "bf1": inits[f"{pfx}/ffn/dense1/b/w"].copy(),
        "Wf2": inits[f"{pfx}/ffn/dense2/w/w"].copy(),
        "bf2": inits[f"{pfx}/ffn/dense2/b/w"].copy(),
    }
    p0 = {k: v.copy() for k, v in params.items()}
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}

    def fwd_blk(Xb, Ckb, imb, gmb):
        y_m = imb @ params["Wc3"] + gmb @ params["Wgap"]  # [M, C_out]
        fused = np.concatenate([Ckb, y_m], axis=-1)       # [M, Dk + C_out]
        mha_out = alpha_mha * (fused @ params["Wd_fused"] + params["bd_mha"])
        skip1 = Xb + mha_out
        ln1, ln1_c = ln_fwd_bwd(skip1, ln1_s, ln1_b)
        f1_pre = ln1 @ params["Wf1"] + params["bf1"]
        f1_relu = np.maximum(f1_pre, 0.0)
        f1_act = f1_relu * f1_relu
        f2_out = f1_act @ params["Wf2"] + params["bf2"]
        skip2 = ln1 + alpha_ffn * f2_out
        ln2, ln2_c = ln_fwd_bwd(skip2, ln2_s, ln2_b)
        return ln2, (fused, ln1, ln1_c, f1_relu, f1_act, ln2_c)

    yvar = float(np.sum((T_ln2_v.astype(np.float64) - np.mean(T_ln2_v, axis=0, dtype=np.float64)) ** 2))
    lv0, _ = fwd_blk(X_in_v, Ctx_k_v, im_v, gm_v)
    r2_init = 1.0 - float(np.sum((lv0.astype(np.float64) - T_ln2_v.astype(np.float64)) ** 2)) / max(yvar, 1e-12)
    best_r2 = r2_init
    best_p = {k: v.copy() for k, v in params.items()}

    rng = np.random.default_rng(seed)
    N_pos = X_in_c.shape[0] // 64
    for st in range(1, steps + 1):
        idx_pos = rng.integers(0, N_pos, size=batch_pos)
        rows = (idx_pos[:, None] * 64 + np.arange(64)[None, :]).reshape(-1)
        Xb, Ckb, imb, gmb, Tb = X_in_c[rows], Ctx_k_c[rows], im_c[rows], gm_c[rows], T_ln2_c[rows]
        M_tok = float(len(rows))

        ln2, (fused, ln1, ln1_c, f1_relu, f1_act, ln2_c) = fwd_blk(Xb, Ckb, imb, gmb)
        dln2 = (ln2 - Tb) * (2.0 / M_tok)
        dskip2 = ln_bwd(dln2, ln2_c)
        df2 = dskip2 * alpha_ffn
        g_Wf2 = f1_act.T @ df2
        g_bf2 = np.sum(df2, axis=0)
        df1_act = df2 @ params["Wf2"].T
        df1_pre = df1_act * (2.0 * f1_relu)
        g_Wf1 = ln1.T @ df1_pre
        g_bf1 = np.sum(df1_pre, axis=0)
        dln1 = dskip2 + df1_pre @ params["Wf1"].T
        dskip1 = ln_bwd(dln1, ln1_c)
        dmha = dskip1 * alpha_mha
        g_Wd_fused = fused.T @ dmha
        g_bd_mha = np.sum(dmha, axis=0)
        dfused = dmha @ params["Wd_fused"].T
        dy_m = dfused[:, Dk:]
        g_Wc3 = imb.T @ dy_m
        g_Wgap = gmb.T @ dy_m

        grads = {
            "Wc3": g_Wc3, "Wgap": g_Wgap, "Wd_fused": g_Wd_fused, "bd_mha": g_bd_mha,
            "Wf1": g_Wf1, "bf1": g_bf1, "Wf2": g_Wf2, "bf2": g_bf2,
        }
        # Mild anchor toward init to avoid overfitting on calibration set
        for k in grads:
            grads[k] = grads[k] + 5e-4 * (params[k] - p0[k])

        gn = math.sqrt(sum(float(np.sum(gv * gv)) for gv in grads.values()))
        gscale = 1.0 / max(1.0, gn / 10.0)
        lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        bc1, bc2 = 1.0 - 0.9 ** st, 1.0 - 0.999 ** st
        for k, p in params.items():
            gk = grads[k] * gscale
            m_opt[k] = 0.9 * m_opt[k] + 0.1 * gk
            v_opt[k] = 0.999 * v_opt[k] + 0.001 * (gk * gk)
            p -= lr * (m_opt[k] / bc1) / (np.sqrt(v_opt[k] / bc2) + 1e-8)

        if st % 40 == 0 or st == steps:
            lv, _ = fwd_blk(X_in_v, Ctx_k_v, im_v, gm_v)
            r2 = 1.0 - float(np.sum((lv.astype(np.float64) - T_ln2_v.astype(np.float64)) ** 2)) / max(yvar, 1e-12)
            if r2 > best_r2:
                best_r2 = r2
                best_p = {k: v.copy() for k, v in params.items()}

    m_out = copy.deepcopy(model)
    updates = {
        f"{tag}/wc3": best_p["Wc3"].reshape(3, 3, C_in, C_out).transpose(3, 2, 0, 1).copy(),
        f"{tag}/wgap": best_p["Wgap"].T.reshape(C_out, C_in, 1, 1).copy(),
        f"{pfx}/mha/out/dense/w/w": best_p["Wd_fused"],
        f"{pfx}/mha/out/dense/b/w": best_p["bd_mha"],
        f"{pfx}/ffn/dense1/w/w": best_p["Wf1"],
        f"{pfx}/ffn/dense1/b/w": best_p["bf1"],
        f"{pfx}/ffn/dense2/w/w": best_p["Wf2"],
        f"{pfx}/ffn/dense2/b/w": best_p["bf2"],
    }
    for init in m_out.graph.initializer:
        if init.name in updates:
            init.CopyFrom(numpy_helper.from_array(updates[init.name].astype(np.float32), name=init.name))
    return m_out, r2_init, best_r2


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
    d3b = json.loads((OUT5 / "iter3b_adaptive.json").read_text())

    # =======================================================================
    # TEST 1: Zero-FLOP Value-Head Nonlinear Adam Distillation on P1 & P3!
    # =======================================================================
    print("=== TEST 1: Zero-FLOP Value-Head Nonlinear Adam Distillation (N_CAL=2048) ===", flush=True)
    wdl_t_cal = run_ort_batched(make_ort_sess(base), ["/output/wdl"], X_cal_all, batch_size=64)[0]
    test1_res = {}
    for nm in ("P1_Acc24", "P2_Bal34", "P3_Bal40", "P4_Fast52"):
        info = d3b["results"][nm]
        m = onnx.load(info["onnx"])
        # Restore temp=1.0 first!
        mult = info["pol_temp_mult"]
        for init in m.graph.initializer:
            if init.name == "/policy/scale/w":
                cur = numpy_helper.to_array(init).astype(np.float32)
                init.CopyFrom(numpy_helper.from_array((cur / mult).astype(np.float32), name=init.name))
        pt0, wt0 = run_ort_batched(make_ort_sess(m), ["/output/policy", "/output/wdl"], X_test)
        et0 = eval_t1_outputs(pt0, wt0, refs["pol_test"], refs["wdl_test"], M_test)

        # Distill Value head on X_cal_all (2048 pos) using X_val[:128] for early-stop selection
        t_v = time.perf_counter()
        m_v, qv0, qv1 = distill_value_head_adam(m, X_cal_all, wdl_t_cal, X_val[:128], refs["wdl_val"][:128], steps=450)
        pv1, wv1 = run_ort_batched(make_ort_sess(m_v), ["/output/policy", "/output/wdl"], X_val)
        ev1 = eval_t1_outputs(pv1, wv1, refs["pol_val"], refs["wdl_val"], M_val)
        pt1, wt1 = run_ort_batched(make_ort_sess(m_v), ["/output/policy", "/output/wdl"], X_test)
        et1 = eval_t1_outputs(pt1, wt1, refs["pol_test"], refs["wdl_test"], M_test)
        out_p = OUT5 / f"t1_iter4a_valdist_{nm}.onnx"
        onnx.save(m_v, str(out_p))
        print(
            f"  {nm:10s} ({time.perf_counter()-t_v:4.1f}s) | "
            f"TEST before: loss={et0['loss']:.4f} (q={et0['q_mae']:.4f} kl={et0['kl_mean']:.4f} qmax={et0['q_max']:.3f}) -> "
            f"after: loss={et1['loss']:.4f} (q={et1['q_mae']:.4f} kl={et1['kl_mean']:.4f} top1={et1['top1_pct']:5.1f}% qmax={et1['q_max']:.3f}) "
            f"[{et1['loss']-et0['loss']:+.4f}]",
            flush=True,
        )
        test1_res[nm] = {"before_test": et0, "after_val": ev1, "after_test": et1, "onnx": str(out_p)}

    # =======================================================================
    # TEST 2: Zero-FLOP Joint-Block Nonlinear Distillation on enc4 (K=4, C=64)!
    # =======================================================================
    print("\n=== TEST 2: Zero-FLOP Joint-Block Nonlinear Distillation on enc4 (K=4, C=64->64) ===", flush=True)
    blk = 4
    pfx = f"/encoder{blk}"
    xn = f"/encoder{blk - 1}/ln2"
    rem_order = d3b["greedy_info"][str(blk)]["removed_order"]
    rep = set(rem_order[:4])
    keep = sorted([h for h in range(8) if h not in rep])
    ch_k = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in keep])
    Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
    bd_mha = inits[f"{pfx}/mha/out/dense/b/w"]
    alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])

    Xc = X_cal_all[:1536]
    Xv_r2 = X_val[:128]
    names = [xn, f"{pfx}/mha/out/reshape", f"{pfx}/alpha*input", f"{pfx}/ffn/skip", f"{pfx}/ln2"]
    xc, ctxc, yt_c, fskip_c, ln2_c = probe_tensors(base, names, Xc)
    xv, ctxv, yt_v, fskip_v, ln2_v = probe_tensors(base, names, Xv_r2)
    Ck_c, Ck_v = ctxc[:, ch_k], ctxv[:, ch_k]
    Rc = yt_c - alpha * (Ck_c @ Wd_mha[ch_k, :] + bd_mha)
    Rv = yt_v - alpha * (Ck_v @ Wd_mha[ch_k, :] + bd_mha)

    Wd, xm = pca_basis(xc, 64)
    bd = -(xm @ Wd).astype(np.float32)
    zc, zv = xc @ Wd + bd, xv @ Wd + bd
    fw_c = np.concatenate([im2col_c(zc, 64), np.repeat(np.mean(zc.reshape(-1, 64, 64), 1), 64, 0)], axis=1)
    fw_v = np.concatenate([im2col_c(zv, 64), np.repeat(np.mean(zv.reshape(-1, 64, 64), 1), 64, 0)], axis=1)
    dWk, Ww, b_up, _ = solve_joint_kept_and_wino(Ck_c, Ck_v, fw_c, fw_v, Rc, Rv)
    Wc3, Wgap, Wup = factorize_wino_plus_gap(Ww, 64, 64)

    m_lin = splice_hybrid_head_v3(base, blk, keep, dWk, Wd, bd, Wc3, Wgap, Wup, b_up)
    m_lin_ffn, _, _ = refit_ffn2_error_canceling(m_lin, fskip_c, fskip_v, blk, Xc, Xv_r2)
    pA, wA = run_ort_batched(make_ort_sess(m_lin_ffn), ["/output/policy", "/output/wdl"], X_test)
    eA = eval_t1_outputs(pA, wA, refs["pol_test"], refs["wdl_test"], M_test)

    td = time.perf_counter()
    m_nl, r2_0, r2_1 = distill_block_joint_ln2(m_lin_ffn, blk, keep, xc, Ck_c, ln2_c, xv, Ck_v, ln2_v, steps=260, lr_max=1.5e-3)
    dt_nl = time.perf_counter() - td
    pB, wB = run_ort_batched(make_ort_sess(m_nl), ["/output/policy", "/output/wdl"], X_test)
    eB = eval_t1_outputs(pB, wB, refs["pol_test"], refs["wdl_test"], M_test)

    print(f"  enc4 A (Iter3b Linear+ErrCancelFFN2)   : TEST loss={eA['loss']:.4f} (q={eA['q_mae']:.4f} kl={eA['kl_mean']:.4f} top1={eA['top1_pct']:5.1f}%)", flush=True)
    print(f"  enc4 B (+Joint-Block NL->ln2, {dt_nl:4.1f}s) : ln2 R2 {r2_0:.4f}->{r2_1:.4f} | "
          f"TEST loss={eB['loss']:.4f} (q={eB['q_mae']:.4f} kl={eB['kl_mean']:.4f} top1={eB['top1_pct']:5.1f}%) [{eB['loss']-eA['loss']:+.4f}]", flush=True)

    (OUT5 / "iter4a_probe.json").write_text(json.dumps({
        "test1_value_head_distill": test1_res,
        "test2_enc4_linear_test": eA,
        "test2_enc4_nl_ln2_test": eB,
        "test2_ln2_r2": [round(r2_0, 5), round(r2_1, 5)],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
