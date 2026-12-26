#!/usr/bin/env python3
"""Experiment 5 — Iter 1: Benchmark 4 Upgraded Weight-Programming Recipes on Real T1.

Tests 4 zero-attention Conv/Winograd recipes on pretrained T1 enc0 & enc4
(plus closed-form downstream ffn/dense2 absorption!) on real X_cal / X_val:

  R1 (BottleWino 3x3):  256 -> 128 -> Conv3x3 -> 256 + GlobalMean
                        (SVD/bottleneck ridge -> strictly fewer MACs than MHA!)
  R2 (Axial+Wino 3x3):  Bottleneck 256 -> 128 -> [Conv3x3 + Conv1x7(rank) + Conv7x1(file)] -> 256 + GlobalMean
                        (100% pure Conv ops, covers local 3x3 + full rook/queen ranks & files!)
  R3 (Full 3x3+Axial):  Full-width Conv3x3 + Depthwise/Low-rank Axial 1x7/7x1 + GlobalMean
                        (exact closed-form ridge upper bound for static Conv+Axial!)
  R4 (2-Hop Wino 5x5 + Gated Bottle): Properly initialized (He/Xavier, NO 0.01 bug!)
                        256->128->Conv3x3->Swish->Conv3x3->256 gated nonlinear distillation
                        initialized from R1/R2!

Also tests: +FFN2 closed-form ridge absorption on the same block's ffn/dense2
(zero runtime overhead, exact same [1024, 256] weight tensor!).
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
    OUT_DIR,
    eval_t1_outputs,
    im2col_8x8_3x3,
    make_ort_sess,
    run_ort_batched,
    solve_ridge,
)

OUT5 = Path(__file__).resolve().parent / "results_exp5_iter"
OUT5.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature extractors for exact closed-form ridge on 8x8 chessboard
# ---------------------------------------------------------------------------

def extract_axial_1x7_7x1(x: np.ndarray, C: int) -> np.ndarray:
    """For each square (r, c), extract rank neighbors (dc in {-3,-2,2,3}) and
    file neighbors (dr in {-3,-2,2,3}) — wait: even better, extract ALL 14
    other squares on the same rank (7) + same file (7) using full 1x8 / 8x1!
    Actually ONNX Conv(1x15, pad=(0,7)) = full rank, Conv(15x1, pad=(7,0)) = full file!
    Using Conv(1x7, pad=(0,3)) + Conv(7x1, pad=(3,0)) covers +-3 squares (7x1 + 1x7 = 14 taps,
    10 new taps outside 3x3). Using Conv(1x15, pad=(0,7)) + Conv(15x1, pad=(7,0)) covers ALL 8!
    Let's use full-board +-7 (1x15 pad 7, 15x1 pad 7) so a rook on a1 sees a8 and h1!
    """
    B = x.shape[0] // 64
    grid = x.reshape(B, 8, 8, C)
    # Pad by 7 on H and W for exact 1x15 and 15x1 zero-padded convs!
    # Exclude center & +-1 already in 3x3? Keep full taps in ONNX (clean) or separate!
    # For ridge feature matrix, exclude offsets {-1, 0, +1} (already in 3x3) so Gram isn't rank-deficient,
    # then scatter into [1, 15] and [15, 1] ONNX Conv weights (with zeros at {-1, 0, +1})!
    taps = [-7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7]  # 12 rank + 12 file = 24 taps
    out = np.zeros((B, 8, 8, len(taps) * 2, C), dtype=np.float32)
    # Rank (horizontal: dc)
    for ti, dc in enumerate(taps):
        c_src0 = max(0, dc)
        c_src1 = min(8, 8 + dc)
        c_dst0 = max(0, -dc)
        c_dst1 = min(8, 8 - dc)
        if c_src1 > c_src0:
            out[:, :, c_dst0:c_dst1, ti, :] = grid[:, :, c_src0:c_src1, :]
    # File (vertical: dr)
    base = len(taps)
    for ti, dr in enumerate(taps):
        r_src0 = max(0, dr)
        r_src1 = min(8, 8 + dr)
        r_dst0 = max(0, -dr)
        r_dst1 = min(8, 8 - dr)
        if r_src1 > r_src0:
            out[:, r_dst0:r_dst1, :, base + ti, :] = grid[:, r_src0:r_src1, :, :]
    return out.reshape(B * 64, len(taps) * 2 * C)


def extract_diag_rays(x: np.ndarray, C: int) -> np.ndarray:
    """Diagonal rays (bishop/queen lines, offsets +-2..+-7 along both diagonals)."""
    B = x.shape[0] // 64
    grid = x.reshape(B, 8, 8, C)
    taps = [-7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7]
    out = np.zeros((B, 8, 8, len(taps) * 2, C), dtype=np.float32)
    # Main diag (dr == dc)
    for ti, d in enumerate(taps):
        s0, s1 = max(0, d), min(8, 8 + d)
        d0, d1 = max(0, -d), min(8, 8 - d)
        if s1 > s0:
            out[:, d0:d1, d0:d1, ti, :] = grid[:, s0:s1, s0:s1, :]
    # Anti diag (dr == -dc)
    base = len(taps)
    for ti, d in enumerate(taps):
        rs0, rs1 = max(0, d), min(8, 8 + d)
        rd0, rd1 = max(0, -d), min(8, 8 - d)
        cs0, cs1 = max(0, -d), min(8, 8 - d)
        cd0, cd1 = max(0, d), min(8, 8 + d)
        if rs1 > rs0 and cs1 > cs0:
            out[:, rd0:rd1, cd0:cd1, base + ti, :] = grid[:, rs0:rs1, cs0:cs1, :]
    return out.reshape(B * 64, len(taps) * 2 * C)


def im2col_c(x: np.ndarray, C: int) -> np.ndarray:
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


def pca_basis(X: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute top-`rank` PCA projection W_down [D, rank] and mean xm [D]."""
    xm = np.mean(X, axis=0, dtype=np.float64)
    Xc = (X - xm).astype(np.float64)
    cov = (Xc.T @ Xc) / len(X)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1][:rank]
    W = evecs[:, idx].astype(np.float32)
    return W, xm.astype(np.float32)


def splice_bottleneck_axial_block(
    base_model: onnx.ModelProto,
    block_idx: int,
    W_down: np.ndarray,          # [256, C_mid]
    b_down: np.ndarray,          # [C_mid]
    W_conv3: np.ndarray,         # [256, C_mid, 3, 3]
    b_out: np.ndarray,           # [256]
    W_rank: Optional[np.ndarray] = None,   # [256, C_mid, 1, 15]
    W_file: Optional[np.ndarray] = None,   # [256, C_mid, 15, 1]
    W_glob: Optional[np.ndarray] = None,   # [256, 256]
) -> onnx.ModelProto:
    """Splice bottleneck Winograd 3x3 (+ optional axial 1x15 / 15x1 + GAP) into ONNX.

    Note: 1x1 down-projection (256->C_mid) runs ONCE; then Conv3x3 (and optional
    1x15 rank / 15x1 file convs) operate on C_mid channels!
    For C_mid=128: 1x1 down (32 D^2) + WinoF4 3x3 (72 D^2) = 104 D^2 vs MHA 288 D^2!
    """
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

    C_mid = W_down.shape[1]
    tag = f"/s5_b{block_idx}"
    m.graph.initializer.extend([
        numpy_helper.from_array(np.array([-1, 8, 8, C_mid], dtype=np.int64), name=f"{tag}/s_hwc_m"),
        numpy_helper.from_array(np.array([-1, D_MODEL], dtype=np.int64), name=f"{tag}/s_flat"),
        numpy_helper.from_array(W_down.astype(np.float32), name=f"{tag}/wd"),
        numpy_helper.from_array(b_down.astype(np.float32), name=f"{tag}/bd"),
        numpy_helper.from_array(W_conv3.astype(np.float32), name=f"{tag}/w3"),
        numpy_helper.from_array(b_out.astype(np.float32), name=f"{tag}/bo"),
    ])

    new_nodes = [
        # Project 256 -> C_mid in flat [B*64, 256] (pure fast GEMM, zero extra transpose!)
        helper.make_node("MatMul", [x_in_name, f"{tag}/wd"], [f"{tag}/zm"], name=f"{tag}/mm_d"),
        helper.make_node("Add", [f"{tag}/zm", f"{tag}/bd"], [f"{tag}/zb"], name=f"{tag}/add_d"),
        helper.make_node("Reshape", [f"{tag}/zb", f"{tag}/s_hwc_m"], [f"{tag}/z_hwc"], name=f"{tag}/r1"),
        helper.make_node("Transpose", [f"{tag}/z_hwc"], [f"{tag}/z_nchw"], perm=[0, 3, 1, 2], name=f"{tag}/t1"),
        helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/w3", f"{tag}/bo"], [f"{tag}/y_nchw"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], name=f"{tag}/c3"),
    ]
    cur = f"{tag}/y_nchw"
    if W_rank is not None:
        m.graph.initializer.append(numpy_helper.from_array(W_rank.astype(np.float32), name=f"{tag}/wr"))
        new_nodes.extend([
            helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wr"], [f"{tag}/yr"],
                             kernel_shape=[1, 15], pads=[0, 7, 0, 7], strides=[1, 1], name=f"{tag}/cr"),
            helper.make_node("Add", [cur, f"{tag}/yr"], [f"{tag}/cur_r"], name=f"{tag}/ar"),
        ])
        cur = f"{tag}/cur_r"
    if W_file is not None:
        m.graph.initializer.append(numpy_helper.from_array(W_file.astype(np.float32), name=f"{tag}/wf"))
        new_nodes.extend([
            helper.make_node("Conv", [f"{tag}/z_nchw", f"{tag}/wf"], [f"{tag}/yf"],
                             kernel_shape=[15, 1], pads=[7, 0, 7, 0], strides=[1, 1], name=f"{tag}/cf"),
            helper.make_node("Add", [cur, f"{tag}/yf"], [f"{tag}/cur_f"], name=f"{tag}/af"),
        ])
        cur = f"{tag}/cur_f"
    if W_glob is not None:
        # Global mean on [B, C_mid, 8, 8] -> [B, C_mid, 1, 1] -> Conv1x1 [256, C_mid, 1, 1]
        m.graph.initializer.append(
            numpy_helper.from_array(W_glob.T.reshape(D_MODEL, C_mid, 1, 1).astype(np.float32), name=f"{tag}/wg")
        )
        new_nodes.extend([
            helper.make_node("GlobalAveragePool", [f"{tag}/z_nchw"], [f"{tag}/gap"], name=f"{tag}/gap_op"),
            helper.make_node("Conv", [f"{tag}/gap", f"{tag}/wg"], [f"{tag}/yg"],
                             kernel_shape=[1, 1], name=f"{tag}/cg"),
            helper.make_node("Add", [cur, f"{tag}/yg"], [f"{tag}/cur_g"], name=f"{tag}/ag"),
        ])
        cur = f"{tag}/cur_g"

    new_nodes.extend([
        helper.make_node("Transpose", [cur], [f"{tag}/y_hwc"], perm=[0, 2, 3, 1], name=f"{tag}/t2"),
        helper.make_node("Reshape", [f"{tag}/y_hwc", f"{tag}/s_flat"], [alpha_out], name=f"{tag}/r2"),
    ])
    del m.graph.node[:]
    m.graph.node.extend(keep_nodes[:insert_pos] + new_nodes + keep_nodes[insert_pos:])
    return m


def refit_ffn2_in_place(
    curr_model: onnx.ModelProto,
    teacher_model: onnx.ModelProto,
    block_idx: int,
    X_cal: np.ndarray,
    X_val_r2: np.ndarray,
) -> Tuple[onnx.ModelProto, float, float]:
    """Closed-form ridge refit of encoder{block_idx}/ffn/dense2/w & b (ZERO runtime overhead!).

    Maps the perturbed sqrrelu activations [N*64, 1024] -> teacher's exact /encoder{i}/ffn/dense2/b!
    """
    act_name = f"/encoder{block_idx}/ffn/dense1/sqrrelu/sqr"
    tgt_name = f"/encoder{block_idx}/ffn/dense2/b"
    w_init_name = f"/encoder{block_idx}/ffn/dense2/w/w"
    b_init_name = f"/encoder{block_idx}/ffn/dense2/b/w"

    def probe(m, nm, X):
        pm = copy.deepcopy(m)
        if nm not in {o.name for o in pm.graph.output}:
            pm.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
        return run_ort_batched(make_ort_sess(pm), [nm], X, batch_size=32)[0]

    Ac = probe(curr_model, act_name, X_cal)
    Av = probe(curr_model, act_name, X_val_r2)
    Yc = probe(teacher_model, tgt_name, X_cal)
    Yv = probe(teacher_model, tgt_name, X_val_r2)

    # Current R2 before refit
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in curr_model.graph.initializer}
    W0, b0 = inits[w_init_name], inits[b_init_name]
    yvar = float(np.sum((Yv.astype(np.float64) - np.mean(Yv, axis=0, dtype=np.float64)) ** 2))
    r2_before = 1.0 - float(np.sum(((Av @ W0 + b0) - Yv).astype(np.float64) ** 2)) / max(yvar, 1e-12)

    # Solve damped delta ridge: fit delta_W around W0 so we never overfit!
    R_cal = Yc - (Ac @ W0 + b0)
    R_val = Yv - (Av @ W0 + b0)
    dW, db, _, _ = solve_ridge(Ac, R_cal, Av, R_val, lambdas=(1.0, 10.0, 100.0, 1000.0))
    W_new = (W0 + dW).astype(np.float32)
    b_new = (b0 + db).astype(np.float32)
    r2_after = 1.0 - float(np.sum(((Av @ W_new + b_new) - Yv).astype(np.float64) ** 2)) / max(yvar, 1e-12)

    m_out = copy.deepcopy(curr_model)
    for init in m_out.graph.initializer:
        if init.name == w_init_name:
            init.CopyFrom(numpy_helper.from_array(W_new, name=w_init_name))
        elif init.name == b_init_name:
            init.CopyFrom(numpy_helper.from_array(b_new, name=b_init_name))
    return m_out, r2_before, r2_after


def bench_ort(model: onnx.ModelProto, X: np.ndarray, repeats: int = 5) -> float:
    sess = make_ort_sess(model, threads=4)
    _ = run_ort_batched(sess, ["/output/policy", "/output/wdl"], X[:64], batch_size=64)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = run_ort_batched(sess, ["/output/policy", "/output/wdl"], X, batch_size=64)
        ts.append(time.perf_counter() - t0)
    return float(len(X) / np.median(ts))


def fit_and_eval_recipe(
    base_model: onnx.ModelProto,
    blk: int,
    Xc_raw: np.ndarray,
    Yc: np.ndarray,
    Xv_raw: np.ndarray,
    Yv: np.ndarray,
    X_cal_pos: np.ndarray,
    X_val: np.ndarray,
    M_val: np.ndarray,
    refs: Dict[str, np.ndarray],
    C_mid: int,
    use_axial: bool,
    do_ffn2_refit: bool,
    base_nps: float,
) -> Dict:
    tb = time.perf_counter()
    # 1. Input bottleneck projection via PCA (or identity if C_mid == 256)
    if C_mid < D_MODEL:
        W_down, xm = pca_basis(Xc_raw, C_mid)
        b_down = -(xm @ W_down).astype(np.float32)
        Zc = Xc_raw @ W_down + b_down
        Zv = Xv_raw @ W_down + b_down
    else:
        W_down = np.eye(D_MODEL, dtype=np.float32)
        b_down = np.zeros((D_MODEL,), dtype=np.float32)
        Zc, Zv = Xc_raw, Xv_raw

    f3c = im2col_c(Zc, C_mid)
    f3v = im2col_c(Zv, C_mid)
    gc = np.repeat(np.mean(Zc.reshape(-1, 64, C_mid), axis=1), 64, axis=0)
    gv = np.repeat(np.mean(Zv.reshape(-1, 64, C_mid), axis=1), 64, axis=0)

    if use_axial:
        fax_c = extract_axial_1x7_7x1(Zc, C_mid)
        fax_v = extract_axial_1x7_7x1(Zv, C_mid)
        Fc = np.concatenate([f3c, fax_c, gc], axis=1)
        Fv = np.concatenate([f3v, fax_v, gv], axis=1)
    else:
        Fc = np.concatenate([f3c, gc], axis=1)
        Fv = np.concatenate([f3v, gv], axis=1)

    W_all, b_out, r2, lam = solve_ridge(Fc, Yc, Fv, Yv, lambdas=(0.1, 1.0, 10.0, 100.0))

    # Unpack weights into ONNX tensors
    off = 9 * C_mid
    W3 = W_all[:off].reshape(3, 3, C_mid, D_MODEL).transpose(3, 2, 0, 1).copy()
    W_rank = W_file = None
    if use_axial:
        taps = [-7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7]
        nt = len(taps)
        wr_raw = W_all[off:off + nt * C_mid].reshape(nt, C_mid, D_MODEL)
        off += nt * C_mid
        wf_raw = W_all[off:off + nt * C_mid].reshape(nt, C_mid, D_MODEL)
        off += nt * C_mid
        W_rank = np.zeros((D_MODEL, C_mid, 1, 15), dtype=np.float32)
        W_file = np.zeros((D_MODEL, C_mid, 15, 1), dtype=np.float32)
        for ti, d in enumerate(taps):
            W_rank[:, :, 0, 7 + d] = wr_raw[ti].T
            W_file[:, :, 7 + d, 0] = wf_raw[ti].T
    W_glob = W_all[off:].copy()

    m_spliced = splice_bottleneck_axial_block(
        base_model, blk, W_down, b_down, W3, b_out,
        W_rank=W_rank, W_file=W_file, W_glob=W_glob,
    )
    sess = make_ort_sess(m_spliced)
    pv, wv = run_ort_batched(sess, ["/output/policy", "/output/wdl"], X_val)
    e2e = eval_t1_outputs(pv, wv, refs["pol_val"], refs["wdl_val"], M_val)
    nps = bench_ort(m_spliced, X_val[:256], repeats=4)

    out = {
        "block": blk, "C_mid": C_mid, "axial": use_axial,
        "r2": round(r2, 4), "lam": lam, "e2e": e2e,
        "ort_nps": round(nps, 1), "sp": round(nps / base_nps, 3),
    }

    if do_ffn2_refit:
        m_refit, ffn_r2_0, ffn_r2_1 = refit_ffn2_in_place(
            m_spliced, base_model, blk, X_cal_pos, X_val[:128]
        )
        sess_r = make_ort_sess(m_refit)
        pr, wr = run_ort_batched(sess_r, ["/output/policy", "/output/wdl"], X_val)
        e2e_r = eval_t1_outputs(pr, wr, refs["pol_val"], refs["wdl_val"], M_val)
        out["ffn2_r2"] = [round(ffn_r2_0, 4), round(ffn_r2_1, 4)]
        out["e2e_ffn2_refit"] = e2e_r

    out["sec"] = round(time.perf_counter() - tb, 1)
    return out


def main() -> None:
    base_model = onnx.load(str(CACHE / "t1_fp32.onnx"))
    with open(CACHE / "calib_only.pkl", "rb") as f:
        X_cal = pickle.load(f)["X_cal"].astype(np.float32)
    with open(CACHE / "eval_splits.pkl", "rb") as f:
        ev = pickle.load(f)
    X_val, M_val = ev["X_val"].astype(np.float32), ev["M_val"]
    refs = np.load(CACHE / "refs.npz")

    N_CAL = 512   # 32,768 tokens
    base_nps = bench_ort(base_model, X_val[:256], repeats=5)
    print(f"[base] T1 FP32 ORT CPU 4t B=64: {base_nps:.1f} NPS", flush=True)

    # Test on enc0 and enc4
    test_blocks = [0, 4]
    probe_names = []
    for b in test_blocks:
        probe_names.append("/attn_body/rehape" if b == 0 else f"/encoder{b - 1}/ln2")
        probe_names.append(f"/encoder{b}/alpha*input")
    pm = copy.deepcopy(base_model)
    have = {o.name for o in pm.graph.output}
    for nm in probe_names:
        if nm not in have:
            pm.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    psess = make_ort_sess(pm)
    cal_o = dict(zip(probe_names, run_ort_batched(psess, probe_names, X_cal[:N_CAL], batch_size=32)))
    val_o = dict(zip(probe_names, run_ort_batched(psess, probe_names, X_val[:128], batch_size=32)))

    # Also test diagonal rays in ridge-only diagnostic on enc4 to see total queen-ray ceiling!
    print("\n=== Diagnostic: Linear Ray Ceiling on enc4 (C_mid=96: 3x3 vs +Axial vs +Diag) ===", flush=True)
    x4c = cal_o["/encoder3/ln2"]
    y4c = cal_o["/encoder4/alpha*input"]
    x4v = val_o["/encoder3/ln2"]
    y4v = val_o["/encoder4/alpha*input"]
    Wd96, xm96 = pca_basis(x4c, 96)
    bd96 = -(xm96 @ Wd96).astype(np.float32)
    z4c = x4c @ Wd96 + bd96
    z4v = x4v @ Wd96 + bd96
    f3c, f3v = im2col_c(z4c, 96), im2col_c(z4v, 96)
    axc, axv = extract_axial_1x7_7x1(z4c, 96), extract_axial_1x7_7x1(z4v, 96)
    dgc, dgv = extract_diag_rays(z4c, 96), extract_diag_rays(z4v, 96)
    gc4 = np.repeat(np.mean(z4c.reshape(-1, 64, 96), axis=1), 64, axis=0)
    gv4 = np.repeat(np.mean(z4v.reshape(-1, 64, 96), axis=1), 64, axis=0)
    _, _, r2_3, _ = solve_ridge(np.concatenate([f3c, gc4], 1), y4c, np.concatenate([f3v, gv4], 1), y4v)
    _, _, r2_ax, _ = solve_ridge(np.concatenate([f3c, axc, gc4], 1), y4c, np.concatenate([f3v, axv, gv4], 1), y4v)
    _, _, r2_all, _ = solve_ridge(np.concatenate([f3c, axc, dgc, gc4], 1), y4c, np.concatenate([f3v, axv, dgv, gv4], 1), y4v)
    print(f"  enc4 (C_mid=96): 3x3+glob R2={r2_3:.4f} | +Axial(1x15/15x1) R2={r2_ax:.4f} | +Diag(full queen) R2={r2_all:.4f}", flush=True)

    print("\n=== Iter 1 Recipe Comparison (enc0 & enc4, with +FFN2 closed-form absorption!) ===", flush=True)
    recipes = [
        ("R1_Bottle128_3x3",       128, False, True),
        ("R1b_Bottle96_3x3",        96, False, True),
        ("R2_Bottle96_3x3_Axial",   96, True,  True),
        ("R2b_Bottle64_3x3_Axial",  64, True,  True),
        ("R3_Full256_3x3_FFN2",    256, False, True),
    ]
    rows = []
    for blk in test_blocks:
        xn = "/attn_body/rehape" if blk == 0 else f"/encoder{blk - 1}/ln2"
        yn = f"/encoder{blk}/alpha*input"
        for rname, cmid, use_ax, do_ffn in recipes:
            res = fit_and_eval_recipe(
                base_model, blk, cal_o[xn], cal_o[yn], val_o[xn], val_o[yn],
                X_cal[:N_CAL], X_val, M_val, refs, cmid, use_ax, do_ffn, base_nps,
            )
            res["recipe"] = rname
            rows.append(res)
            e0 = res["e2e"]
            er = res.get("e2e_ffn2_refit", e0)
            print(
                f"  enc{blk} {rname:22s} ({res['sec']:4.1f}s) | R2={res['r2']:.4f} | "
                f"raw: loss={e0['loss']:.4f} top1={e0['top1_pct']:5.1f}% qmax={e0['q_max']:.3f} | "
                f"+FFN2: loss={er['loss']:.4f} top1={er['top1_pct']:5.1f}% qmax={er['q_max']:.3f} | "
                f"ORT={res['ort_nps']:5.1f} NPS ({res['sp']:.2f}x)",
                flush=True,
            )

    (OUT5 / "iter1_recipes.json").write_text(json.dumps({
        "base_nps": base_nps,
        "enc4_ray_ceiling_c96": {"3x3_glob": round(r2_3, 4), "plus_axial": round(r2_ax, 4), "plus_diag": round(r2_all, 4)},
        "recipes": rows,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved Iter 1 results to {OUT5 / 'iter1_recipes.json'}", flush=True)


if __name__ == "__main__":
    main()
