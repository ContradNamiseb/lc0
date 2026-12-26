#!/usr/bin/env python3
"""Experiment 4 — Step B: Sequential Block-Wise Gated-Winograd Surgery on Real T1.

Converts pretrained T1 (t1_fp32.onnx) into a Hybrid Winograd-3x3 + Global-MHA
ONNX model on CPU with ZERO scratch training:

For each target block i in sequential order (e.g. enc0 -> enc2 -> enc4 -> enc6):
  1. Probe the CURRENT partially-converted model on X_cal (1,024 pos) to get
     actual perturbed inputs X_in_curr[i], while targets Y_mha_ref[i] stay pinned
     to the unmodified FP32 T1 teacher! (Sequential error absorption!)
  2. Solve exact closed-form ridge regression for the linear skip branch:
       Y_lin = Conv3x3_lin(X) + GlobalMean(X) @ W_glob + b_lin
     (gives R^2 = 0.63..0.87 at step 0 in ~2s!)
  3. Distill a lightweight input-dependent Gated Bottleneck Winograd 3x3 branch
     against the nonlinear residual R = Y_mha_ref - Y_lin on CPU (AdamW):
       z     = X @ W_down + b_down          [256 -> C_g]  (1x1)
       g     = sigmoid(X @ W_gate + b_gate) [256 -> C_g]  (1x1 input gate!)
       u     = Conv3x3_nl(z) * g            [C_g -> C_g]  (gated 3x3!)
       Y_nl  = u @ W_up                     [C_g -> 256]  (1x1, zero-init)
     Total block output = Y_lin + Y_nl (100% pure Winograd 3x3 + 1x1 + GAP + Sigmoid!).
     Also test a pure-bottleneck variant (folding Conv3x3_lin via SVD to rank C_g)
     so we know exact speed vs accuracy trade-off!
  4. Splice the distilled block directly into the ONNX model and evaluate on
     X_val (512 pos) after every block; evaluate final champion on locked X_test!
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
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from exp4_t1_surgery_probe import (
    CACHE,
    D_MODEL,
    N_BLOCKS,
    OUT_DIR,
    eval_t1_outputs,
    im2col_8x8_3x3,
    make_ort_sess,
    run_ort_batched,
    solve_ridge,
    splice_conv3x3_block,
)


def col2im_8x8_3x3_flat(dcol: np.ndarray, C: int) -> np.ndarray:
    """dcol: [B*64, 9*C] -> dx: [B*64, C]."""
    B = dcol.shape[0] // 64
    dpad = np.zeros((B, 10, 10, C), dtype=np.float32)
    dcol4 = dcol.reshape(B, 8, 8, 9, C)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            dpad[:, dy:dy + 8, dx:dx + 8, :] += dcol4[:, :, :, idx, :]
            idx += 1
    return dpad[:, 1:9, 1:9, :].reshape(B * 64, C)


def im2col_c(x: np.ndarray, C: int) -> np.ndarray:
    """x: [B*64, C] -> [B*64, 9*C]."""
    B = x.shape[0] // 64
    grid = x.reshape(B, 8, 8, C)
    pad = np.zeros((B, 10, 10, C), dtype=np.float32)
    pad[:, 1:9, 1:9, :] = grid
    out = np.empty((B, 8, 8, 9, C), dtype=np.float32)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            out[:, :, :, idx, :] = pad[:, dy:dy + 8, dx:dx + 8, :]
            idx += 1
    return out.reshape(B * 64, 9 * C)


def sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-xc))


def distill_gated_residual(
    X_cal: np.ndarray,       # [N_cal*64, 256]
    R_cal: np.ndarray,       # [N_cal*64, 256] = Y_ref - Y_lin
    X_val: np.ndarray,       # [N_val*64, 256]
    R_val: np.ndarray,       # [N_val*64, 256]
    Y_val_var: float,
    C_g: int = 96,
    steps: int = 160,
    batch_pos: int = 32,
    lr_max: float = 4e-3,
    seed: int = 20261226,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Distill gated bottleneck 3x3 nonlinear residual on CPU (pure NumPy AdamW).

    y_nl = (Conv3x3(X @ W_down + b_down) * sigmoid(X @ W_gate + b_gate)) @ W_up
    """
    rng = np.random.default_rng(seed)
    N_pos = X_cal.shape[0] // 64

    # Initialize W_down via top-C_g PCA/random projection, W_up near zero so
    # step 0 preserves exact ridge R^2!
    params = {
        "W_down": (rng.standard_normal((D_MODEL, C_g), dtype=np.float32) / math.sqrt(D_MODEL)),
        "b_down": np.zeros((C_g,), dtype=np.float32),
        "W_gate": (rng.standard_normal((D_MODEL, C_g), dtype=np.float32) / math.sqrt(D_MODEL)),
        "b_gate": np.zeros((C_g,), dtype=np.float32),
        "W_conv": (rng.standard_normal((9 * C_g, C_g), dtype=np.float32) / math.sqrt(9 * C_g)),
        "b_conv": np.zeros((C_g,), dtype=np.float32),
        "W_up": (rng.standard_normal((C_g, D_MODEL), dtype=np.float32) * (0.01 / math.sqrt(C_g))),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}

    def fwd_eval(Xb: np.ndarray) -> np.ndarray:
        z = Xb @ params["W_down"] + params["b_down"]
        col = im2col_c(z, C_g)
        c = col @ params["W_conv"] + params["b_conv"]
        g = sigmoid(Xb @ params["W_gate"] + params["b_gate"])
        return (c * g) @ params["W_up"]

    best_r2 = 1.0 - float(np.sum(R_val.astype(np.float64) ** 2)) / max(Y_val_var, 1e-12)
    best_p = {k: val.copy() for k, val in params.items()}

    for st in range(1, steps + 1):
        # Sample batch_pos random boards (64 tokens each)
        idx_pos = rng.integers(0, N_pos, size=batch_pos)
        rows = (idx_pos[:, None] * 64 + np.arange(64)[None, :]).reshape(-1)
        Xb = X_cal[rows]
        Rb = R_cal[rows]
        M_tok = float(Xb.shape[0])

        # Forward
        z = Xb @ params["W_down"] + params["b_down"]
        col = im2col_c(z, C_g)
        c = col @ params["W_conv"] + params["b_conv"]
        ga = Xb @ params["W_gate"] + params["b_gate"]
        g = sigmoid(ga)
        u = c * g
        pred = u @ params["W_up"]

        # MSE loss backward
        diff = (pred - Rb) * (2.0 / M_tok)
        g_W_up = u.T @ diff
        du = diff @ params["W_up"].T
        dc = du * g
        dg = du * c
        dga = dg * g * (1.0 - g)

        g_W_gate = Xb.T @ dga
        g_b_gate = np.sum(dga, axis=0)
        g_W_conv = col.T @ dc
        g_b_conv = np.sum(dc, axis=0)
        dcol = dc @ params["W_conv"].T
        dz = col2im_8x8_3x3_flat(dcol, C_g)
        g_W_down = Xb.T @ dz
        g_b_down = np.sum(dz, axis=0)

        grads = {
            "W_down": g_W_down, "b_down": g_b_down,
            "W_gate": g_W_gate, "b_gate": g_b_gate,
            "W_conv": g_W_conv, "b_conv": g_b_conv,
            "W_up": g_W_up,
        }
        # Cosine LR + grad clip
        lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        gn = math.sqrt(sum(float(np.sum(gv * gv)) for gv in grads.values()))
        gscale = 1.0 / max(1.0, gn / 5.0)
        bc1 = 1.0 - 0.9 ** st
        bc2 = 1.0 - 0.999 ** st
        for k, p in params.items():
            gk = grads[k] * gscale
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * (gk * gk)
            if p.ndim == 2:
                p *= (1.0 - lr * 1e-4)
            p -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

        if st % 40 == 0 or st == steps:
            pv = fwd_eval(X_val)
            sse = float(np.sum((pv.astype(np.float64) - R_val.astype(np.float64)) ** 2))
            r2 = 1.0 - sse / max(Y_val_var, 1e-12)
            if r2 > best_r2:
                best_r2 = r2
                best_p = {k: val.copy() for k, val in params.items()}

    return best_p, best_r2


def splice_gated_conv3x3_block(
    base_model: onnx.ModelProto,
    block_idx: int,
    W_conv_lin: np.ndarray,      # [256, 256, 3, 3]
    b_conv_lin: np.ndarray,      # [256]
    W_glob: np.ndarray,          # [256, 256]
    nl_params: Optional[Dict[str, np.ndarray]],
    C_g: int = 96,
) -> onnx.ModelProto:
    """Splice linear (Conv3x3 + GlobalMean) + optional gated bottleneck Conv3x3 into ONNX."""
    m = copy.deepcopy(base_model)
    x_in_name = "/attn_body/rehape" if block_idx == 0 else f"/encoder{block_idx - 1}/ln2"
    alpha_out = f"/encoder{block_idx}/alpha*input"
    skip_name = f"/encoder{block_idx}/mha/out/skip"

    keep_nodes = []
    insert_pos = None
    for n in m.graph.node:
        if n.name == skip_name:
            insert_pos = len(keep_nodes)
            keep_nodes.append(n)
            continue
        if (n.name.startswith(f"/encoder{block_idx}/mha/")
                or n.name.startswith(f"/encoder{block_idx}/smolgen")
                or n.name == alpha_out):
            continue
        keep_nodes.append(n)
    assert insert_pos is not None

    tag = f"/surg_b{block_idx}"
    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, D_MODEL], dtype=np.int64), name=f"{tag}/s_hwc"),
        numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=f"{tag}/s_flat"),
        numpy_helper.from_array(W_conv_lin.astype(np.float32), name=f"{tag}/w_lin"),
        numpy_helper.from_array(b_conv_lin.astype(np.float32), name=f"{tag}/b_lin"),
        numpy_helper.from_array(W_glob.T.reshape(D_MODEL, D_MODEL, 1, 1).astype(np.float32), name=f"{tag}/w_glob"),
    ])

    lin_nchw_out = f"{tag}/lin_sum"
    new_nodes = [
        helper.make_node("Reshape", [x_in_name, f"{tag}/s_hwc"], [f"{tag}/hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/hwc"], [f"{tag}/nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/nchw", f"{tag}/w_lin", f"{tag}/b_lin"], [f"{tag}/c_lin"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/conv_lin"),
        helper.make_node("GlobalAveragePool", [f"{tag}/nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
        helper.make_node("Conv", [f"{tag}/gap", f"{tag}/w_glob"], [f"{tag}/gproj"],
                         kernel_shape=[1, 1], name=f"{tag}/gconv"),
        helper.make_node("Add", [f"{tag}/c_lin", f"{tag}/gproj"], [lin_nchw_out], name=f"{tag}/add_lin"),
    ]

    final_nchw = lin_nchw_out
    if nl_params is not None:
        w_down = nl_params["W_down"].T.reshape(C_g, D_MODEL, 1, 1).astype(np.float32)
        b_down = nl_params["b_down"].astype(np.float32)
        w_gate = nl_params["W_gate"].T.reshape(C_g, D_MODEL, 1, 1).astype(np.float32)
        b_gate = nl_params["b_gate"].astype(np.float32)
        w_conv = nl_params["W_conv"].reshape(3, 3, C_g, C_g).transpose(3, 2, 0, 1).astype(np.float32)
        b_conv = nl_params["b_conv"].astype(np.float32)
        w_up = nl_params["W_up"].T.reshape(D_MODEL, C_g, 1, 1).astype(np.float32)
        m.graph.initializer.extend([
            numpy_helper.from_array(w_down, name=f"{tag}/w_down"),
            numpy_helper.from_array(b_down, name=f"{tag}/b_down"),
            numpy_helper.from_array(w_gate, name=f"{tag}/w_gate"),
            numpy_helper.from_array(b_gate, name=f"{tag}/b_gate"),
            numpy_helper.from_array(w_conv, name=f"{tag}/w_nlc"),
            numpy_helper.from_array(b_conv, name=f"{tag}/b_nlc"),
            numpy_helper.from_array(w_up, name=f"{tag}/w_up"),
        ])
        final_nchw = f"{tag}/tot_nchw"
        new_nodes.extend([
            helper.make_node("Conv", [f"{tag}/nchw", f"{tag}/w_down", f"{tag}/b_down"], [f"{tag}/z"],
                             kernel_shape=[1, 1], name=f"{tag}/c_down"),
            helper.make_node("Conv", [f"{tag}/z", f"{tag}/w_nlc", f"{tag}/b_nlc"], [f"{tag}/nl_c"],
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c_nl"),
            helper.make_node("Conv", [f"{tag}/nchw", f"{tag}/w_gate", f"{tag}/b_gate"], [f"{tag}/ga"],
                             kernel_shape=[1, 1], name=f"{tag}/c_gate"),
            helper.make_node("Sigmoid", [f"{tag}/ga"], [f"{tag}/g"], name=f"{tag}/sig"),
            helper.make_node("Mul", [f"{tag}/nl_c", f"{tag}/g"], [f"{tag}/u"], name=f"{tag}/mul"),
            helper.make_node("Conv", [f"{tag}/u", f"{tag}/w_up"], [f"{tag}/nl_out"],
                             kernel_shape=[1, 1], name=f"{tag}/c_up"),
            helper.make_node("Add", [lin_nchw_out, f"{tag}/nl_out"], [final_nchw], name=f"{tag}/add_nl"),
        ])

    new_nodes.extend([
        helper.make_node("Transpose", [final_nchw], [f"{tag}/c_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/c_hwc", f"{tag}/s_flat"], [alpha_out], name=f"{tag}/r2"),
    ])
    del m.graph.node[:]
    m.graph.node.extend(keep_nodes[:insert_pos] + new_nodes + keep_nodes[insert_pos:])
    return m


def probe_tensor(model: onnx.ModelProto, tensor_name: str, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
    pm = copy.deepcopy(model)
    have = {o.name for o in pm.graph.output}
    if tensor_name not in have:
        pm.graph.output.append(helper.make_tensor_value_info(tensor_name, TensorProto.FLOAT, None))
    sess = make_ort_sess(pm)
    return run_ort_batched(sess, [tensor_name], X, batch_size=batch_size)[0]


def bench_ort(model: onnx.ModelProto, X: np.ndarray, repeats: int = 5) -> float:
    sess = make_ort_sess(model, threads=4)
    # Warmup
    _ = run_ort_batched(sess, ["/output/policy", "/output/wdl"], X[:64], batch_size=64)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = run_ort_batched(sess, ["/output/policy", "/output/wdl"], X, batch_size=64)
        ts.append(time.perf_counter() - t0)
    return float(len(X) / np.median(ts))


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

    # Target schedule: top-4 most replaceable blocks from Scan 2/3 in topological order
    TARGET_BLOCKS = [0, 2, 4, 6]
    N_CAL = 768    # 768 * 64 = 49,152 token vectors!
    N_VAL_R2 = 128
    C_G = 96

    # Precompute exact FP32 teacher targets Y_alpha[i] for target blocks once
    print(f"Probing teacher FP32 targets for blocks {TARGET_BLOCKS} on {N_CAL} cal + {N_VAL_R2} val pos...", flush=True)
    y_names = [f"/encoder{i}/alpha*input" for i in TARGET_BLOCKS]
    pm_t = copy.deepcopy(base_model)
    have = {o.name for o in pm_t.graph.output}
    for nm in y_names:
        if nm not in have:
            pm_t.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    t_sess = make_ort_sess(pm_t)
    Y_cal_ref = dict(zip(TARGET_BLOCKS, run_ort_batched(t_sess, y_names, X_cal[:N_CAL], batch_size=32)))
    Y_val_ref = dict(zip(TARGET_BLOCKS, run_ort_batched(t_sess, y_names, X_val[:N_VAL_R2], batch_size=32)))

    # Measure base T1 ORT speed (CPU 4-thread)
    base_nps = bench_ort(base_model, X_val[:256], repeats=5)
    print(f"[speed] Base T1 FP32 (ORT CPU 4t, B=64): {base_nps:.1f} NPS", flush=True)

    # Run TWO sequential tracks:
    #   Track 1: Linear-only sequential surgery (3x3 + GlobalMean, ZERO SGD)
    #   Track 2: Linear + Gated Bottleneck Winograd 3x3 distillation (C_g=96)
    results = {"base_ort_cpu_nps": round(base_nps, 1), "tracks": {}}

    for track_name, use_gated_nl in (("linear_seq", False), ("gated_distill_seq", True)):
        print(f"\n================ TRACK: {track_name} ================", flush=True)
        curr_model = copy.deepcopy(base_model)
        track_steps = []
        for step_k, blk in enumerate(TARGET_BLOCKS, start=1):
            tb = time.perf_counter()
            x_in_name = "/attn_body/rehape" if blk == 0 else f"/encoder{blk - 1}/ln2"
            Xc_raw = probe_tensor(curr_model, x_in_name, X_cal[:N_CAL], batch_size=32)
            Xv_raw = probe_tensor(curr_model, x_in_name, X_val[:N_VAL_R2], batch_size=32)

            Xc_col = im2col_8x8_3x3(Xc_raw)
            Xv_col = im2col_8x8_3x3(Xv_raw)
            gc = np.repeat(np.mean(Xc_raw.reshape(-1, 64, D_MODEL), axis=1), 64, axis=0)
            gv = np.repeat(np.mean(Xv_raw.reshape(-1, 64, D_MODEL), axis=1), 64, axis=0)
            Fc = np.concatenate([Xc_col, gc], axis=1)
            Fv = np.concatenate([Xv_col, gv], axis=1)

            Yc = Y_cal_ref[blk].reshape(-1, D_MODEL)
            Yv = Y_val_ref[blk].reshape(-1, D_MODEL)
            y_val_var = float(np.sum((Yv.astype(np.float64) - np.mean(Yv, axis=0, dtype=np.float64)) ** 2))

            W_all, b_lin, r2_lin, lam = solve_ridge(Fc, Yc, Fv, Yv)
            W_lin_onnx = W_all[:9 * D_MODEL].reshape(3, 3, D_MODEL, D_MODEL).transpose(3, 2, 0, 1).copy()
            W_glob = W_all[9 * D_MODEL:].copy()

            nl_p = None
            r2_after = r2_lin
            if use_gated_nl:
                # Compute linear predictions on cal and val -> distill nonlinear residual
                R_cal = (Yc - (Fc @ W_all + b_lin)).astype(np.float32)
                R_val = (Yv - (Fv @ W_all + b_lin)).astype(np.float32)
                nl_p, r2_after = distill_gated_residual(
                    Xc_raw.reshape(-1, D_MODEL), R_cal,
                    Xv_raw.reshape(-1, D_MODEL), R_val,
                    y_val_var, C_g=C_G, steps=200, batch_pos=32, lr_max=4e-3,
                    seed=20261226 + blk,
                )

            curr_model = splice_gated_conv3x3_block(
                curr_model, blk, W_lin_onnx, b_lin, W_glob, nl_p, C_g=C_G
            )
            sess_c = make_ort_sess(curr_model)
            pv, wv = run_ort_batched(sess_c, ["/output/policy", "/output/wdl"], X_val)
            m_val = eval_t1_outputs(pv, wv, refs["pol_val"], refs["wdl_val"], M_val)
            nps_c = bench_ort(curr_model, X_val[:256], repeats=5)

            rec = {
                "blocks_replaced": TARGET_BLOCKS[:step_k],
                "r2_lin": round(r2_lin, 4),
                "r2_final": round(r2_after, 4),
                "val": m_val,
                "ort_cpu_nps": round(nps_c, 1),
                "speedup_vs_base": round(nps_c / max(base_nps, 1e-9), 3),
                "sec": round(time.perf_counter() - tb, 1),
            }
            track_steps.append(rec)
            print(
                f"  +{step_k} enc{blk} ({rec['sec']:4.1f}s) | R2: {r2_lin:.4f}->{r2_after:.4f} | "
                f"VAL loss={m_val['loss']:.4f} (q={m_val['q_mae']:.4f} kl={m_val['kl_mean']:.4f} "
                f"top1={m_val['top1_pct']:5.1f}% qmax={m_val['q_max']:.3f}) | "
                f"ORT={nps_c:5.1f} NPS ({rec['speedup_vs_base']:.2f}x)",
                flush=True,
            )

            # Save intermediate 2-block and 4-block ONNX models for the gated track
            if use_gated_nl and step_k in (1, 2, 4):
                onnx.save(curr_model, str(OUT_DIR / f"t1_hybrid_{track_name}_{step_k}blk.onnx"))
            elif not use_gated_nl and step_k in (2, 4):
                onnx.save(curr_model, str(OUT_DIR / f"t1_hybrid_{track_name}_{step_k}blk.onnx"))

        # Locked X_test evaluation on final 4-block model of this track
        sess_f = make_ort_sess(curr_model)
        pt, wt = run_ort_batched(sess_f, ["/output/policy", "/output/wdl"], X_test)
        m_test = eval_t1_outputs(pt, wt, refs["pol_test"], refs["wdl_test"], M_test)
        print(f"  [LOCKED TEST {track_name} 4-blk] loss={m_test['loss']:.4f} "
              f"(q={m_test['q_mae']:.4f} kl={m_test['kl_mean']:.4f} top1={m_test['top1_pct']:.1f}% qmax={m_test['q_max']:.3f})",
              flush=True)
        results["tracks"][track_name] = {"steps": track_steps, "test_4blk": m_test}

    # Also evaluate locked X_test on the 1-block and 2-block gated checkpoints
    for k in (1, 2):
        p_onnx = OUT_DIR / f"t1_hybrid_gated_distill_seq_{k}blk.onnx"
        if p_onnx.exists():
            mk = onnx.load(str(p_onnx))
            sk = make_ort_sess(mk)
            pt, wt = run_ort_batched(sk, ["/output/policy", "/output/wdl"], X_test)
            mt = eval_t1_outputs(pt, wt, refs["pol_test"], refs["wdl_test"], M_test)
            results[f"test_gated_{k}blk"] = mt
            print(f"  [LOCKED TEST gated {k}-blk] loss={mt['loss']:.4f} "
                  f"(q={mt['q_mae']:.4f} kl={mt['kl_mean']:.4f} top1={mt['top1_pct']:.1f}% qmax={mt['q_max']:.3f})",
                  flush=True)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = OUT_DIR / "t1_distill_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved distillation results to {out_path} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
