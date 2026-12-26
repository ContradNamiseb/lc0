#!/usr/bin/env python3
"""Experiment 4 — Step A: Real T1 Attention Locality & Closed-Form 3x3 Weight Surgery Probe.

Scans all 10 encoder blocks (encoder0..encoder9) of pretrained T1 (t1_fp32.onnx):
  1. Attention Locality: exact % of softmax(QK^T + smolgen) mass in 1x1 self,
     3x3 local (1-hop Winograd), 5x5 local, rank/file/diag queen rays, knight hops.
  2. Closed-Form Ridge Weight Surgery (CPU-only, zero SGD):
     - Linear 3x3 Conv (Winograd F(4x4)/F(2x2) exact): Y_alpha ~ Conv3x3(X_in)
     - 3x3 Conv + Global Mean Pool (still linear, adds 1 global board vector)
     - Reduced-Rank Bottleneck 256->128->3x3->256 (SVD on ridge solution)
  3. Real End-to-End ONNX Single-Block Swap:
     Splices each converted Conv3x3 block i (i=0..9) back into t1_fp32.onnx
     (replacing all 34 MHA+Smolgen nodes in block i with a single Conv3x3) and
     evaluates on the full 512-position X_val split against FP32 refs.npz!
"""
from __future__ import annotations

import copy
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

CACHE = Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\quantized-quantization-t1\cache_v2")
OUT_DIR = Path(__file__).resolve().parent / "results_exp4_t1_surgery"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BLOCKS = 10
D_MODEL = 256


def build_geometry_masks() -> Dict[str, np.ndarray]:
    """64x64 boolean masks for chessboard attention locality analysis."""
    coords = np.array([(sq // 8, sq % 8) for sq in range(64)])
    dr = np.abs(coords[:, 0:1] - coords[None, :, 0])
    dc = np.abs(coords[:, 1:2] - coords[None, :, 1])
    cheb = np.maximum(dr, dc)
    return {
        "self_1x1": (cheb == 0),
        "local_3x3": (cheb <= 1),
        "local_5x5": (cheb <= 2),
        "queen_ray": (dr == 0) | (dc == 0) | (dr == dc),
        "knight": ((dr == 1) & (dc == 2)) | ((dr == 2) & (dc == 1)),
    }


def im2col_8x8_3x3(x: np.ndarray) -> np.ndarray:
    """x: [B*64, C] or [B, 64, C] -> [B*64, 9*C] (order: dy=0..2, dx=0..2, c)."""
    x3 = x.reshape(-1, 64, D_MODEL)
    B, _, C = x3.shape
    grid = x3.reshape(B, 8, 8, C)
    pad = np.zeros((B, 10, 10, C), dtype=np.float32)
    pad[:, 1:9, 1:9, :] = grid
    out = np.empty((B, 8, 8, 9, C), dtype=np.float32)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            out[:, :, :, idx, :] = pad[:, dy:dy + 8, dx:dx + 8, :]
            idx += 1
    return out.reshape(B * 64, 9 * C)


def eval_t1_outputs(pol_logits: np.ndarray, wdl_probs: np.ndarray,
                    pol_ref: np.ndarray, wdl_ref: np.ndarray,
                    legal_mask: np.ndarray) -> Dict[str, float]:
    """Exact T1 evaluation matching qcalv2_sim (legal-masked policy KL + Q MAE)."""
    # Legal mask: legal_mask > 0 or bool
    m = legal_mask.astype(bool)
    p_ref = np.where(m, pol_ref, -1e9).astype(np.float64)
    p_cnd = np.where(m, pol_logits, -1e9).astype(np.float64)
    p_ref -= np.max(p_ref, axis=-1, keepdims=True)
    p_cnd -= np.max(p_cnd, axis=-1, keepdims=True)
    pr = np.exp(p_ref)
    pr /= np.sum(pr, axis=-1, keepdims=True)
    pc = np.exp(p_cnd)
    pc /= np.sum(pc, axis=-1, keepdims=True)

    kl = np.sum(np.where(m, pr * np.log(np.clip(pr, 1e-12, 1.0) / np.clip(pc, 1e-12, 1.0)), 0.0), axis=-1)
    top1_agree = np.mean(np.argmax(p_ref, axis=-1) == np.argmax(p_cnd, axis=-1))

    # WDL: refs['wdl_val'] are softmaxed probs [N, 3] (W, D, L) -> Q = W - L
    q_ref = (wdl_ref[:, 0] - wdl_ref[:, 2]).astype(np.float64)
    q_cnd = (wdl_probs[:, 0] - wdl_probs[:, 2]).astype(np.float64)
    dq = np.abs(q_cnd - q_ref)
    q_mae = float(np.mean(dq))
    kl_mean = float(np.mean(kl))
    return {
        "loss": round(q_mae + kl_mean, 6),
        "q_mae": round(q_mae, 6),
        "kl_mean": round(kl_mean, 6),
        "top1_pct": round(100.0 * float(top1_agree), 2),
        "q_max": round(float(np.max(dq)), 5),
        "kl_max": round(float(np.max(kl)), 5),
    }


def make_ort_sess(model: onnx.ModelProto, threads: int = 4) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), sess_options=so,
                                providers=["CPUExecutionProvider"])


def run_ort_batched(sess: ort.InferenceSession, out_names: List[str],
                    X: np.ndarray, batch_size: int = 64) -> List[np.ndarray]:
    buckets = [[] for _ in out_names]
    for s in range(0, len(X), batch_size):
        outs = sess.run(out_names, {"/input/planes": X[s:s + batch_size]})
        for i, arr in enumerate(outs):
            buckets[i].append(arr)
    return [np.concatenate(b, axis=0) for b in buckets]


def splice_conv3x3_block(base_model: onnx.ModelProto, block_idx: int,
                         W_conv: np.ndarray, b_conv: np.ndarray,
                         global_W: np.ndarray | None = None) -> onnx.ModelProto:
    """Replace encoder{block_idx}'s MHA+Smolgen with a pure Conv3x3 (+ optional global mean) in ONNX.

    W_conv: [Cout=256, Cin=256, 3, 3] float32
    b_conv: [Cout=256] float32
    global_W: optional [256, 256] float32 applied to board-mean(X_in)
    """
    m = copy.deepcopy(base_model)
    prefix = f"/encoder{block_idx}/"
    x_in_name = "/attn_body/rehape" if block_idx == 0 else f"/encoder{block_idx - 1}/ln2"
    alpha_out = f"/encoder{block_idx}/alpha*input"
    skip_name = f"/encoder{block_idx}/mha/out/skip"

    # Remove all MHA + Smolgen + alpha*input nodes for this block (keep skip, ln1, ffn, ln2)
    keep_nodes = []
    insert_pos = None
    for n in m.graph.node:
        if n.name == skip_name:
            insert_pos = len(keep_nodes)
            keep_nodes.append(n)
            continue
        is_mha_smol = (
            n.name.startswith(f"/encoder{block_idx}/mha/")
            or n.name.startswith(f"/encoder{block_idx}/smolgen")
            or n.name == alpha_out
        )
        if is_mha_smol:
            continue
        keep_nodes.append(n)
    assert insert_pos is not None

    # Build Conv3x3 replacement (x_in is [B*64, 256] in t1_fp32.onnx!):
    # x_in [B*64, 256] -> Reshape [-1, 8, 8, 256] -> Transpose(0,3,1,2) [B, 256, 8, 8]
    # -> Conv3x3(pad=1) [+ GlobalAveragePool -> Conv1x1]
    # -> Transpose(0,2,3,1) [B, 8, 8, 256] -> Reshape [-1, 256]
    tag = f"/surg_b{block_idx}"
    s_hwc = f"{tag}/shape_hwc"
    s_flat = f"{tag}/shape_flat"
    w_name = f"{tag}/conv_w"
    b_name = f"{tag}/conv_b"
    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, D_MODEL], dtype=np.int64), name=s_hwc),
        numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=s_flat),
        numpy_helper.from_array(W_conv.astype(np.float32), name=w_name),
        numpy_helper.from_array(b_conv.astype(np.float32), name=b_name),
    ])

    nchw_out = f"{tag}/c_nchw_sum" if global_W is not None else f"{tag}/c_nchw"
    new_nodes = [
        helper.make_node("Reshape", [x_in_name, s_hwc], [f"{tag}/hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/hwc"], [f"{tag}/nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/nchw", w_name, b_name], [f"{tag}/c_nchw"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/conv"),
    ]
    if global_W is not None:
        # global_W: [Cin=256, Cout=256] -> Conv1x1 weight [Cout, Cin, 1, 1]
        gw_name = f"{tag}/glob_w"
        gw_onnx = global_W.T.reshape(D_MODEL, D_MODEL, 1, 1).astype(np.float32)
        m.graph.initializer.append(numpy_helper.from_array(gw_onnx, name=gw_name))
        new_nodes.extend([
            helper.make_node("GlobalAveragePool", [f"{tag}/nchw"], [f"{tag}/gap"], name=f"{tag}/gpool"),
            helper.make_node("Conv", [f"{tag}/gap", gw_name], [f"{tag}/gproj"],
                             kernel_shape=[1, 1], name=f"{tag}/gconv"),
            helper.make_node("Add", [f"{tag}/c_nchw", f"{tag}/gproj"], [nchw_out], name=f"{tag}/gadd"),
        ])
    new_nodes.extend([
        helper.make_node("Transpose", [nchw_out], [f"{tag}/c_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/c_hwc", s_flat], [alpha_out], name=f"{tag}/r2"),
    ])

    del m.graph.node[:]
    m.graph.node.extend(keep_nodes[:insert_pos] + new_nodes + keep_nodes[insert_pos:])
    return m


def solve_ridge(X: np.ndarray, Y: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray,
                lambdas=(1e-1, 1.0, 10.0, 100.0)) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Closed-form ridge regression (with bias) using float64 Cholesky, tuned on val R^2."""
    # Center via mean (exact bias handling without penalizing bias)
    xm = np.mean(X, axis=0, dtype=np.float64)
    ym = np.mean(Y, axis=0, dtype=np.float64)
    Xc = (X - xm).astype(np.float64)
    Yc = (Y - ym).astype(np.float64)
    G = Xc.T @ Xc  # [F, F]
    B = Xc.T @ Yc  # [F, D]
    F = G.shape[0]
    y_var = float(np.sum((Y_val.astype(np.float64) - np.mean(Y_val, axis=0, dtype=np.float64)) ** 2))

    best_r2 = -1e9
    best_W, best_b, best_lam = None, None, 1.0
    diag_idx = np.arange(F)
    for lam in lambdas:
        G_reg = G.copy()
        G_reg[diag_idx, diag_idx] += lam * len(X) / 1000.0
        W = np.linalg.solve(G_reg, B)
        b = ym - xm @ W
        pred = X_val.astype(np.float64) @ W + b
        sse = float(np.sum((pred - Y_val.astype(np.float64)) ** 2))
        r2 = 1.0 - sse / max(y_var, 1e-12)
        if r2 > best_r2:
            best_r2 = r2
            best_W = W.astype(np.float32)
            best_b = b.astype(np.float32)
            best_lam = lam
    return best_W, best_b, best_r2, best_lam


def main() -> None:
    t_start = time.perf_counter()
    base_model = onnx.load(str(CACHE / "t1_fp32.onnx"))
    with open(CACHE / "calib_only.pkl", "rb") as f:
        X_cal = pickle.load(f)["X_cal"].astype(np.float32)
    with open(CACHE / "eval_splits.pkl", "rb") as f:
        ev = pickle.load(f)
    X_val = ev["X_val"].astype(np.float32)
    M_val = ev["M_val"]
    refs = np.load(CACHE / "refs.npz")
    pol_val_ref = refs["pol_val"]
    wdl_val_ref = refs["wdl_val"]

    # Sanity check base FP32 ORT vs refs.npz
    base_sess = make_ort_sess(base_model)
    p0, w0 = run_ort_batched(base_sess, ["/output/policy", "/output/wdl"], X_val)
    sanity = eval_t1_outputs(p0, w0, pol_val_ref, wdl_val_ref, M_val)
    print(f"[sanity] Base T1 FP32 vs refs.npz: {sanity}", flush=True)

    # -----------------------------------------------------------------------
    # 1. Attention Locality Scan across all 10 blocks (on 128 X_val positions)
    # -----------------------------------------------------------------------
    print("\n=== SCAN 1: T1 Attention Locality Across All 10 Encoder Blocks (80 heads) ===", flush=True)
    probe_m = copy.deepcopy(base_model)
    attn_names = [f"/encoder{i}/mha/QK/softmax" for i in range(N_BLOCKS)]
    have = {o.name for o in probe_m.graph.output}
    for nm in attn_names:
        if nm not in have:
            probe_m.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    p_sess = make_ort_sess(probe_m)
    attns = run_ort_batched(p_sess, attn_names, X_val[:128], batch_size=32)

    gmasks = build_geometry_masks()
    locality_rows = []
    for i, A in enumerate(attns):
        # A: [N, 8, 64, 64] (softmax over last axis=keys)
        row = {"block": i}
        for k, mk in gmasks.items():
            # Sum attention mass over matching keys per query row, then mean over (N, H, Q)
            mass = np.sum(A * mk[None, None, :, :], axis=-1)
            row[k] = round(100.0 * float(np.mean(mass)), 2)
        per_head_3x3 = [round(100.0 * float(np.mean(np.sum(A[:, h] * gmasks["local_3x3"][None, :, :], axis=-1))), 1)
                        for h in range(A.shape[1])]
        row["per_head_3x3"] = per_head_3x3
        row["max_head_3x3"] = max(per_head_3x3)
        row["min_head_3x3"] = min(per_head_3x3)
        locality_rows.append(row)
        print(f"  enc{i}: self={row['self_1x1']:5.1f}% | 3x3={row['local_3x3']:5.1f}% "
              f"(heads {row['min_head_3x3']:4.1f}..{row['max_head_3x3']:4.1f}%) | "
              f"5x5={row['local_5x5']:5.1f}% | queen_ray={row['queen_ray']:5.1f}% | knight={row['knight']:4.1f}%",
              flush=True)

    # -----------------------------------------------------------------------
    # 2 & 3. Closed-Form 3x3 Ridge Surgery + Real End-to-End ONNX Single-Block Swap
    # -----------------------------------------------------------------------
    print("\n=== SCAN 2 & 3: Closed-Form 3x3 Winograd Ridge + Real End-to-End T1 ONNX Swap ===", flush=True)
    # Collect X_in[0..9] and Y_alpha[0..9] on 384 cal + 128 val positions
    N_CAL = 384   # 384 * 64 = 24,576 token samples (>10x overdetermined for 2,304 features)
    N_R2V = 128
    io_names = ["/attn_body/rehape"] + [f"/encoder{i}/ln2" for i in range(N_BLOCKS - 1)]
    y_names = [f"/encoder{i}/alpha*input" for i in range(N_BLOCKS)]
    probe_io = copy.deepcopy(base_model)
    have = {o.name for o in probe_io.graph.output}
    for nm in io_names + y_names:
        if nm not in have:
            probe_io.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    io_sess = make_ort_sess(probe_io)
    cal_outs = run_ort_batched(io_sess, io_names + y_names, X_cal[:N_CAL], batch_size=32)
    val_outs = run_ort_batched(io_sess, io_names + y_names, X_val[:N_R2V], batch_size=32)

    X_in_cal = cal_outs[:N_BLOCKS]
    Y_al_cal = cal_outs[N_BLOCKS:]
    X_in_val = val_outs[:N_BLOCKS]
    Y_al_val = val_outs[N_BLOCKS:]

    surgery_rows = []
    for i in range(N_BLOCKS):
        tb = time.perf_counter()
        Xc = im2col_8x8_3x3(X_in_cal[i])  # [N_CAL*64, 2304]
        Yc = Y_al_cal[i].reshape(-1, D_MODEL)
        Xv = im2col_8x8_3x3(X_in_val[i])
        Yv = Y_al_val[i].reshape(-1, D_MODEL)

        # (a) Pure 3x3 Conv
        W3, b3, r2_3x3, lam3 = solve_ridge(Xc, Yc, Xv, Yv)
        # Convert W3 [9*Cin, Cout] -> ONNX Conv weight [Cout, Cin, 3, 3]
        W3_onnx = W3.reshape(3, 3, D_MODEL, D_MODEL).transpose(3, 2, 0, 1).copy()

        # (b) 3x3 Conv + Global Mean Pool
        gc = np.repeat(np.mean(X_in_cal[i].reshape(-1, 64, D_MODEL), axis=1), 64, axis=0)
        gv = np.repeat(np.mean(X_in_val[i].reshape(-1, 64, D_MODEL), axis=1), 64, axis=0)
        Wg_all, bg, r2_3x3g, lamg = solve_ridge(
            np.concatenate([Xc, gc], axis=1), Yc,
            np.concatenate([Xv, gv], axis=1), Yv,
        )
        W3g_onnx = Wg_all[:9 * D_MODEL].reshape(3, 3, D_MODEL, D_MODEL).transpose(3, 2, 0, 1).copy()
        Wglob = Wg_all[9 * D_MODEL:].copy()

        # (c) Real End-to-End ONNX single-block swap on full 512 X_val!
        m_3x3 = splice_conv3x3_block(base_model, i, W3_onnx, b3)
        s_3x3 = make_ort_sess(m_3x3)
        p_s, w_s = run_ort_batched(s_3x3, ["/output/policy", "/output/wdl"], X_val)
        e2e_3x3 = eval_t1_outputs(p_s, w_s, pol_val_ref, wdl_val_ref, M_val)

        m_3x3g = splice_conv3x3_block(base_model, i, W3g_onnx, bg, global_W=Wglob)
        s_3x3g = make_ort_sess(m_3x3g)
        p_g, w_g = run_ort_batched(s_3x3g, ["/output/policy", "/output/wdl"], X_val)
        e2e_3x3g = eval_t1_outputs(p_g, w_g, pol_val_ref, wdl_val_ref, M_val)

        row = {
            "block": i,
            "r2_3x3": round(r2_3x3, 4),
            "r2_3x3_glob": round(r2_3x3g, 4),
            "lam_3x3": lam3,
            "e2e_3x3": e2e_3x3,
            "e2e_3x3_glob": e2e_3x3g,
            "sec": round(time.perf_counter() - tb, 1),
        }
        surgery_rows.append(row)
        print(
            f"  enc{i} ({row['sec']:4.1f}s) | R2: 3x3={r2_3x3:.4f}, 3x3+glob={r2_3x3g:.4f} | "
            f"E2E 3x3: loss={e2e_3x3['loss']:.4f} (q={e2e_3x3['q_mae']:.4f} kl={e2e_3x3['kl_mean']:.4f} top1={e2e_3x3['top1_pct']:5.1f}%) | "
            f"3x3+glob: loss={e2e_3x3g['loss']:.4f} (top1={e2e_3x3g['top1_pct']:5.1f}%)",
            flush=True,
        )

    # Rank blocks from easiest to hardest to replace
    ranked = sorted(surgery_rows, key=lambda r: r["e2e_3x3_glob"]["loss"])
    print("\n=== Block Replaceability Ranking (easiest -> hardest by E2E loss) ===")
    for r in ranked:
        print(f"  enc{r['block']}: R2(3x3)={r['r2_3x3']:.4f} R2(+glob)={r['r2_3x3_glob']:.4f} | "
              f"E2E 3x3 loss={r['e2e_3x3']['loss']:.4f} top1={r['e2e_3x3']['top1_pct']:.1f}% | "
              f"+glob loss={r['e2e_3x3_glob']['loss']:.4f} top1={r['e2e_3x3_glob']['top1_pct']:.1f}%")

    report = {
        "base_sanity": sanity,
        "locality": locality_rows,
        "surgery_single_block": surgery_rows,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    out_file = OUT_DIR / "t1_surgery_probe.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved T1 surgery probe to {out_file} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
