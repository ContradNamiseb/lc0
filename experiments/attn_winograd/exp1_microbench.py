#!/usr/bin/env python3
"""Experiment 1 (T-01 through T-04): Winograd-Strassen vs Standard GEMM & Attention.

Tests algebraic correctness, numerical drift (FP32 / FP16 / INT8), full softmax
attention KL stability, wall time, scratch bytes, and full T1 encoder-block
attribution across real lc0 T1 (L=64, D=256, H=8, d=32, DFF=1024) and T78
policy-encoder (L=64, D=512, H=2, d=256) shapes.

Also probes real T1 activations & weights from quantized-quantization-t1/cache_v2
if available, so heavy-tailed LayerNorm/QKV outliers are tested alongside
controlled Gaussian tensors.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "results_exp1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Winograd-Strassen (7 multiplies, 15 additions per 2x2 block recursion)
# ---------------------------------------------------------------------------

def _pad_even(x: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Pad last two dims to even sizes (minimal tail-only peeling)."""
    m, n = x.shape[-2], x.shape[-1]
    pm, pn = m & 1, n & 1
    if pm == 0 and pn == 0:
        return x, 0, 0
    pad_spec = [(0, 0)] * (x.ndim - 2) + [(0, pm), (0, pn)]
    return np.pad(x, pad_spec, mode="constant"), pm, pn


def _round_cast(x: np.ndarray, mode: str) -> np.ndarray:
    """Emulate storage/intermediate arithmetic precision."""
    if mode == "fp64":
        return x.astype(np.float64, copy=False)
    if mode == "fp32":
        return x.astype(np.float32, copy=False)
    if mode == "fp16_acc32":
        # Store inputs/intermediates in FP16, accumulate dot products in FP32
        return x.astype(np.float16, copy=False)
    if mode == "fp16_pure":
        return x.astype(np.float16, copy=False)
    raise ValueError(mode)


def _base_matmul(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    if mode == "fp64":
        return a.astype(np.float64) @ b.astype(np.float64)
    if mode == "fp32":
        return a.astype(np.float32) @ b.astype(np.float32)
    if mode == "fp16_acc32":
        return (a.astype(np.float16).astype(np.float32)
                @ b.astype(np.float16).astype(np.float32)).astype(np.float16)
    if mode == "fp16_pure":
        # True FP16 accumulation (numpy float16 matmul accumulates in float16/32
        # depending on BLAS; emulate FP16 chunked reduction along K in chunks of 16)
        a16 = a.astype(np.float16)
        b16 = b.astype(np.float16)
        k = a16.shape[-1]
        acc = np.zeros(a16.shape[:-1] + (b16.shape[-1],), dtype=np.float16)
        step = 16
        for kk in range(0, k, step):
            part = (a16[..., kk:kk + step].astype(np.float32)
                    @ b16[..., kk:kk + step, :].astype(np.float32)).astype(np.float16)
            acc = (acc + part).astype(np.float16)
        return acc
    if mode == "int8_dyn":
        return _int8_dyn_matmul(a, b)
    raise ValueError(mode)


def _quant_sym_row(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row dynamic symmetric INT8 quantization: q in [-127, 127]."""
    x32 = x.astype(np.float32, copy=False)
    amax = np.max(np.abs(x32), axis=-1, keepdims=True)
    scale = np.maximum(amax, 1e-6) / 127.0
    q = np.clip(np.rint(x32 / scale), -127, 127).astype(np.int32)
    return q, scale


def _quant_sym_col(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-column dynamic symmetric INT8 quantization for B [..., K, N]."""
    w32 = w.astype(np.float32, copy=False)
    amax = np.max(np.abs(w32), axis=-2, keepdims=True)
    scale = np.maximum(amax, 1e-6) / 127.0
    q = np.clip(np.rint(w32 / scale), -127, 127).astype(np.int32)
    return q, scale


def _int8_dyn_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa, sa = _quant_sym_row(a)
    qb, sb = _quant_sym_col(b)
    # Use float64 matmul on exact integer values (exact up to 2^53) for speed
    acc = (qa.astype(np.float64) @ qb.astype(np.float64)).astype(np.float32)
    return acc * (sa * sb)


def winograd_strassen(
    a: np.ndarray,
    b: np.ndarray,
    depth: int = 1,
    mode: str = "fp32",
    scratch_tracker: Optional[List[int]] = None,
) -> np.ndarray:
    """Winograd's 7-mult / 15-add variant of Strassen supporting batched 2D/3D."""
    if depth <= 0 or min(a.shape[-2], a.shape[-1], b.shape[-1]) < 2:
        return _base_matmul(a, b, mode)

    a_pad, pm, pk_a = _pad_even(a)
    b_pad, pk_b, pn = _pad_even(b)
    assert pk_a == pk_b

    m2 = a_pad.shape[-2] // 2
    k2 = a_pad.shape[-1] // 2
    n2 = b_pad.shape[-1] // 2

    A11 = a_pad[..., :m2, :k2]
    A12 = a_pad[..., :m2, k2:]
    A21 = a_pad[..., m2:, :k2]
    A22 = a_pad[..., m2:, k2:]

    B11 = b_pad[..., :k2, :n2]
    B12 = b_pad[..., :k2, n2:]
    B21 = b_pad[..., k2:, :n2]
    B22 = b_pad[..., k2:, n2:]

    add_dtype = (
        np.float64 if mode == "fp64"
        else np.float16 if mode in ("fp16_acc32", "fp16_pure")
        else np.float32
    )

    def _add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x.astype(add_dtype, copy=False) + y.astype(add_dtype, copy=False)).astype(add_dtype, copy=False)

    def _sub(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x.astype(add_dtype, copy=False) - y.astype(add_dtype, copy=False)).astype(add_dtype, copy=False)

    # 8 input additions/subtractions (Winograd schedule)
    S1 = _add(A21, A22)
    S2 = _sub(S1, A11)
    S3 = _sub(A11, A21)
    S4 = _sub(A12, S2)

    T1 = _sub(B12, B11)
    T2 = _sub(B22, T1)
    T3 = _sub(B22, B12)
    T4 = _sub(T2, B21)

    if scratch_tracker is not None:
        item = 2 if mode in ("fp16_acc32", "fp16_pure") else 4
        batch = int(np.prod(a_pad.shape[:-2])) if a_pad.ndim > 2 else 1
        # Peak live scratch for 1 level: S1..S4 (4*m2*k2), T1..T4 (4*k2*n2), M1..M7 + U1..U7 (~5*m2*n2)
        scratch_tracker[0] += batch * item * (4 * m2 * k2 + 4 * k2 * n2 + 5 * m2 * n2)

    # 7 recursive multiplies
    M1 = winograd_strassen(A11, B11, depth - 1, mode, scratch_tracker)
    M2 = winograd_strassen(A12, B21, depth - 1, mode, scratch_tracker)
    M3 = winograd_strassen(S4, B22, depth - 1, mode, scratch_tracker)
    M4 = winograd_strassen(A22, T4, depth - 1, mode, scratch_tracker)
    M5 = winograd_strassen(S1, T1, depth - 1, mode, scratch_tracker)
    M6 = winograd_strassen(S2, T2, depth - 1, mode, scratch_tracker)
    M7 = winograd_strassen(S3, T3, depth - 1, mode, scratch_tracker)

    # 7 output additions/subtractions
    U1 = _add(M1, M2)       # C11
    U2 = _add(M1, M6)
    U3 = _add(U2, M7)
    U4 = _add(U2, M5)
    U5 = _add(U4, M3)       # C12
    U6 = _sub(U3, M4)       # C21
    U7 = _add(U3, M5)       # C22

    top = np.concatenate([U1, U5], axis=-1)
    bot = np.concatenate([U6, U7], axis=-1)
    C = np.concatenate([top, bot], axis=-2)
    if pm or pn:
        C = C[..., :a.shape[-2], :b.shape[-1]]
    return C


def count_winograd_strassen_ops(m: int, k: int, n: int, depth: int, batch: int = 1) -> Dict[str, int]:
    """Exact mult and add counts for depth levels of Winograd-Strassen."""
    if depth <= 0:
        return {"mults": batch * m * k * n, "adds": batch * m * n * max(k - 1, 0)}
    mp = m + (m & 1)
    kp = k + (k & 1)
    np_ = n + (n & 1)
    m2, k2, n2 = mp // 2, kp // 2, np_ // 2
    sub = count_winograd_strassen_ops(m2, k2, n2, depth - 1, batch)
    extra_adds = batch * (4 * m2 * k2 + 4 * k2 * n2 + 7 * m2 * n2)
    return {
        "mults": 7 * sub["mults"],
        "adds": 7 * sub["adds"] + extra_adds,
    }


# ---------------------------------------------------------------------------
# Softmax & Attention helpers
# ---------------------------------------------------------------------------

def softmax_last(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    mx = np.max(x64, axis=-1, keepdims=True)
    e = np.exp(x64 - mx)
    return e / np.sum(e, axis=-1, keepdims=True)


def kl_div(p_ref: np.ndarray, p_cand: np.ndarray) -> Tuple[float, float]:
    eps = 1e-12
    pr = np.clip(p_ref.astype(np.float64), eps, 1.0)
    pc = np.clip(p_cand.astype(np.float64), eps, 1.0)
    kl = np.sum(pr * np.log(pr / pc), axis=-1)
    return float(np.mean(kl)), float(np.max(kl))


def tiled_flash_attention_ref(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                              bias: Optional[np.ndarray], scale: float,
                              br: int = 16, bc: int = 16) -> np.ndarray:
    """Reference online-softmax tiled FlashAttention over L=64 (shows zero 64x64 DRAM)."""
    # q, k, v: [BH, 64, d]
    bh, l, d = q.shape
    out = np.zeros((bh, l, d), dtype=np.float32)
    q32, k32, v32 = q.astype(np.float32), k.astype(np.float32), v.astype(np.float32)
    b32 = bias.astype(np.float32) if bias is not None else None
    for i in range(0, l, br):
        qi = q32[:, i:i + br, :]
        m_i = np.full((bh, br, 1), -1e30, dtype=np.float32)
        l_i = np.zeros((bh, br, 1), dtype=np.float32)
        acc = np.zeros((bh, br, d), dtype=np.float32)
        for j in range(0, l, bc):
            kj = k32[:, j:j + bc, :]
            vj = v32[:, j:j + bc, :]
            s = (qi @ np.swapaxes(kj, -1, -2)) * scale
            if b32 is not None:
                s = s + b32[:, i:i + br, j:j + bc]
            m_new = np.maximum(m_i, np.max(s, axis=-1, keepdims=True))
            p = np.exp(s - m_new)
            alpha = np.exp(m_i - m_new)
            l_i = l_i * alpha + np.sum(p, axis=-1, keepdims=True)
            acc = acc * alpha + (p @ vj)
            m_i = m_new
        out[:, i:i + br, :] = acc / l_i
    return out


# ---------------------------------------------------------------------------
# Benchmark timing helper (interleaved BASE / CAND / BASE)
# ---------------------------------------------------------------------------

def bench_interleaved(fn_base, fn_cand, warmup: int = 5, repeats: int = 25) -> Dict[str, float]:
    for _ in range(warmup):
        fn_base()
        fn_cand()
    t_b1, t_c, t_b2 = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn_base()
        t_b1.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        fn_cand()
        t_c.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        fn_base()
        t_b2.append((time.perf_counter() - t0) * 1e3)
    base_med = float(np.median(t_b1 + t_b2))
    cand_med = float(np.median(t_c))
    return {
        "base_ms": round(base_med, 4),
        "cand_ms": round(cand_med, 4),
        "speedup": round(base_med / max(cand_med, 1e-9), 4),
        "base_drift_pct": round(100.0 * abs(np.median(t_b2) - np.median(t_b1)) / max(base_med, 1e-9), 2),
    }


# ---------------------------------------------------------------------------
# Real T1 activation/weight sampler (optional, falls back gracefully)
# ---------------------------------------------------------------------------

def try_load_real_t1_tensors() -> Optional[Dict[str, np.ndarray]]:
    cache = Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\quantized-quantization-t1\cache_v2")
    onnx_path = cache / "t1_fp32.onnx"
    splits_path = cache / "eval_splits.pkl"
    if not onnx_path.exists() or not splits_path.exists():
        return None
    try:
        import onnx
        import onnxruntime as ort
        import pickle
        from onnx import TensorProto, helper, numpy_helper

        with open(splits_path, "rb") as f:
            X = pickle.load(f)["X_val"][:8].astype(np.float32)
        m = onnx.load(str(onnx_path))
        inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
        # Find block 0 MatMul / QKV / FFN inputs & weights
        targets = {}
        for node in m.graph.node:
            if node.op_type == "MatMul":
                nm = node.name.lower()
                if "encoder0" in nm:
                    if "qkv" in nm or "mha/q" in nm or "mha/k" in nm or "mha/v" in nm or "ffn/dense1" in nm:
                        targets[node.name] = (node.input[0], node.input[1])
        if not targets:
            return None
        probe_names = list({inp[0] for inp in targets.values() if inp[0] not in inits})[:4]
        have = {o.name for o in m.graph.output}
        for pn in probe_names:
            if pn not in have:
                m.graph.output.append(helper.make_tensor_value_info(pn, TensorProto.FLOAT, None))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        outs = sess.run(probe_names, {"/input/planes": X})
        acts = dict(zip(probe_names, outs))
        sample = {}
        for k, (a_nm, b_nm) in targets.items():
            if a_nm in acts and b_nm in inits:
                a_arr = acts[a_nm]
                w_arr = inits[b_nm]
                if a_arr.ndim == 3:
                    a_arr = a_arr.reshape(-1, a_arr.shape[-1])
                sample[k] = (a_arr, w_arr)
        return sample if sample else None
    except Exception as exc:
        print(f"[info] real T1 probe skipped: {exc}")
        return None


# ---------------------------------------------------------------------------
# Run T-01, T-02, T-03, T-04
# ---------------------------------------------------------------------------

def run_t01_correctness(rng: np.random.Generator) -> List[Dict]:
    print("\n=== T-01: Algebraic Correctness & Precision Drift ===")
    shapes = [
        ("T1_QKT_B8",  (8 * 8, 64, 32),  (8 * 8, 32, 64)),
        ("T1_QKV_B8",  (8 * 64, 256),    (256, 768)),
        ("T1_FFN1_B8", (8 * 64, 256),    (256, 1024)),
        ("T78_QKT_B8", (8 * 2, 64, 256), (8 * 2, 256, 64)),
    ]
    modes = ["fp32", "fp16_acc32", "fp16_pure", "int8_dyn"]
    rows = []
    for name, sa, sb in shapes:
        # Scale like normalized Transformer activations (std=1.0, heavy outlier 5%) & Xavier weights
        A = rng.standard_normal(sa, dtype=np.float32)
        mask = rng.random(sa) < 0.02
        A[mask] *= 6.0  # emulate LN heavy tails
        B = (rng.standard_normal(sb, dtype=np.float32) / math.sqrt(sa[-1])).astype(np.float32)
        ref = A.astype(np.float64) @ B.astype(np.float64)
        ref_norm = float(np.max(np.abs(ref))) + 1e-12

        for mode in modes:
            for depth in (0, 1, 2):
                C = winograd_strassen(A, B, depth=depth, mode=mode)
                C64 = C.astype(np.float64)
                has_bad = bool(np.any(~np.isfinite(C64)))
                diff = np.abs(C64 - ref)
                max_abs = float(np.max(diff))
                mean_abs = float(np.mean(diff))
                max_rel = max_abs / ref_norm
                row = {
                    "shape": name, "mode": mode, "depth": depth,
                    "max_abs": round(max_abs, 6), "mean_abs": round(mean_abs, 6),
                    "max_rel": round(max_rel, 6), "nan_inf": has_bad,
                }
                rows.append(row)
                if depth in (0, 1, 2):
                    print(f"  {name:11s} {mode:10s} d={depth} | max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} max_rel={max_rel:.3e} bad={has_bad}")
    return rows


def run_t01_real_t1(real_tensors: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> List[Dict]:
    print("\n=== T-01 (Real T1 Encoder0 Weights + Activations, B=8) ===")
    rows = []
    for name, (A, W) in list(real_tensors.items())[:4]:
        ref = A.astype(np.float64) @ W.astype(np.float64)
        ref_norm = float(np.max(np.abs(ref))) + 1e-12
        kurt = float(np.mean(((A - A.mean()) / (A.std() + 1e-12)) ** 4))
        for mode in ("fp32", "fp16_acc32", "int8_dyn"):
            for depth in (0, 1, 2):
                C = winograd_strassen(A, W, depth=depth, mode=mode).astype(np.float64)
                diff = np.abs(C - ref)
                max_abs = float(np.max(diff))
                max_rel = max_abs / ref_norm
                rows.append({
                    "layer": name, "A_shape": list(A.shape), "W_shape": list(W.shape),
                    "act_kurtosis": round(kurt, 1), "mode": mode, "depth": depth,
                    "max_abs": round(max_abs, 6), "max_rel": round(max_rel, 6),
                })
                print(f"  {name[-28:]:28s} kurt={kurt:5.1f} {mode:10s} d={depth} | max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
    return rows


def run_t02_attention_stability(rng: np.random.Generator) -> List[Dict]:
    print("\n=== T-02: End-to-End Attention Stability (softmax(QK^T/sqrt(d)+bias) @ V) ===")
    configs = [
        ("T1_H8_d32",  8 * 8, 64, 32),
        ("T78_H2_d256", 8 * 2, 64, 256),
    ]
    rows = []
    for name, bh, l, d in configs:
        scale = 1.0 / math.sqrt(d)
        Q = rng.standard_normal((bh, l, d), dtype=np.float32)
        K = rng.standard_normal((bh, l, d), dtype=np.float32)
        V = rng.standard_normal((bh, l, d), dtype=np.float32)
        # Add realistic 2% outlier channels
        Q[:, :, 0] *= 5.0
        K[:, :, 0] *= 5.0
        bias = (rng.standard_normal((bh, l, l), dtype=np.float32) * 0.5).astype(np.float32)

        scores_ref = (Q.astype(np.float64) @ np.swapaxes(K.astype(np.float64), -1, -2)) * scale + bias.astype(np.float64)
        P_ref = softmax_last(scores_ref)
        O_ref = P_ref @ V.astype(np.float64)

        # Verify FlashAttention online softmax identity
        O_flash = tiled_flash_attention_ref(Q, K, V, bias, scale)
        flash_err = float(np.max(np.abs(O_flash.astype(np.float64) - O_ref)))
        print(f"  {name:11s} FlashTiled(fp32)    | out_max_abs={flash_err:.3e}")

        for mode in ("fp32", "fp16_acc32", "fp16_pure", "int8_dyn"):
            for depth in (0, 1, 2):
                KT = np.swapaxes(K, -1, -2)
                qk = winograd_strassen(Q, KT, depth=depth, mode=mode).astype(np.float64) * scale + bias.astype(np.float64)
                P = softmax_last(qk)
                kl_mean, kl_max = kl_div(P_ref, P)
                O = winograd_strassen(P.astype(np.float32), V, depth=depth, mode=mode).astype(np.float64)
                out_max = float(np.max(np.abs(O - O_ref)))
                out_mae = float(np.mean(np.abs(O - O_ref)))
                row = {
                    "config": name, "mode": mode, "depth": depth,
                    "kl_mean": round(kl_mean, 8), "kl_max": round(kl_max, 8),
                    "out_max_abs": round(out_max, 6), "out_mae": round(out_mae, 6),
                    "pass_kl_1e3": kl_mean <= 1e-3,
                }
                rows.append(row)
                print(f"  {name:11s} {mode:10s} d={depth} | kl_mean={kl_mean:.3e} kl_max={kl_max:.3e} out_max={out_max:.3e} pass={kl_mean<=1e-3}")
    return rows


def run_t03_t04_perf(rng: np.random.Generator) -> Dict:
    print("\n=== T-03 & T-04: Arithmetic, Scratch Bytes, Wall-Time & T1 Block Attribution ===")
    batches = [1, 8, 32, 64, 128]
    perf_rows = []
    block_rows = []

    for B in batches:
        # Prepare tensors in FP32 (NumPy OpenBLAS SGEMM baseline vs Strassen)
        M = B * 64
        Q = rng.standard_normal((B * 8, 64, 32), dtype=np.float32)
        KT = rng.standard_normal((B * 8, 32, 64), dtype=np.float32)
        P = rng.random((B * 8, 64, 64), dtype=np.float32)
        V = rng.standard_normal((B * 8, 64, 32), dtype=np.float32)

        X = rng.standard_normal((M, 256), dtype=np.float32)
        W_qkv = rng.standard_normal((256, 768), dtype=np.float32)
        W_dense = rng.standard_normal((256, 256), dtype=np.float32)
        W_ffn1 = rng.standard_normal((256, 1024), dtype=np.float32)
        X_ffn = rng.standard_normal((M, 1024), dtype=np.float32)
        W_ffn2 = rng.standard_normal((1024, 256), dtype=np.float32)

        cases = [
            ("QK^T",  Q,     KT,      64, 32, 64, B * 8),
            ("QKV",   X,     W_qkv,   M, 256, 768, 1),
            ("Dense", X,     W_dense, M, 256, 256, 1),
            ("FFN1",  X,     W_ffn1,  M, 256, 1024, 1),
            ("FFN2",  X_ffn, W_ffn2,  M, 1024, 256, 1),
        ]
        reps = 15 if B >= 64 else 30
        op_times = {}
        for op_name, A, W, mm, kk, nn, bcount in cases:
            ops0 = count_winograd_strassen_ops(mm, kk, nn, 0, bcount)
            op_times[op_name] = {}
            for depth in (1, 2):
                ops_d = count_winograd_strassen_ops(mm, kk, nn, depth, bcount)
                scratch = [0]
                _ = winograd_strassen(A, W, depth=depth, mode="fp32", scratch_tracker=scratch)
                res = bench_interleaved(
                    lambda A=A, W=W: A @ W,
                    lambda A=A, W=W, d=depth: winograd_strassen(A, W, depth=d, mode="fp32"),
                    warmup=3, repeats=reps,
                )
                mult_ratio = ops_d["mults"] / max(ops0["mults"], 1)
                add_ratio = ops_d["adds"] / max(ops0["adds"], 1)
                row = {
                    "B": B, "op": op_name, "shape": f"{bcount}x({mm},{kk})x({kk},{nn})",
                    "depth": depth,
                    "mult_ratio": round(mult_ratio, 4),
                    "add_ratio": round(add_ratio, 4),
                    "scratch_kb": round(scratch[0] / 1024.0, 1),
                    **res,
                }
                perf_rows.append(row)
                op_times[op_name][0] = res["base_ms"]
                op_times[op_name][depth] = res["cand_ms"]
                print(f"  B={B:3d} {op_name:5s} d={depth} | base={res['base_ms']:7.3f}ms cand={res['cand_ms']:7.3f}ms "
                      f"sp={res['speedup']:.2f}x | mults={mult_ratio:.3f}x scratch={row['scratch_kb']:8.1f}KB")

        # T-04 Attribution across 1 full T1 encoder block (QK^T + PV + QKV + Dense + FFN1 + FFN2)
        base_qkt_pv = 2.0 * op_times["QK^T"][0]
        base_proj = op_times["QKV"][0] + op_times["Dense"][0] + op_times["FFN1"][0] + op_times["FFN2"][0]
        base_tot = base_qkt_pv + base_proj
        qkt_only_d1 = 2.0 * op_times["QK^T"][1] + base_proj
        proj_only_d1 = base_qkt_pv + op_times["QKV"][1] + op_times["Dense"][1] + op_times["FFN1"][1] + op_times["FFN2"][1]
        both_d1 = 2.0 * op_times["QK^T"][1] + op_times["QKV"][1] + op_times["Dense"][1] + op_times["FFN1"][1] + op_times["FFN2"][1]
        brow = {
            "B": B,
            "base_block_ms": round(base_tot, 3),
            "qkt_pv_share_pct": round(100.0 * base_qkt_pv / max(base_tot, 1e-9), 2),
            "qkt_only_d1_ms": round(qkt_only_d1, 3),
            "proj_only_d1_ms": round(proj_only_d1, 3),
            "both_d1_ms": round(both_d1, 3),
            "qkt_only_speedup": round(base_tot / max(qkt_only_d1, 1e-9), 4),
            "proj_only_speedup": round(base_tot / max(proj_only_d1, 1e-9), 4),
            "both_speedup": round(base_tot / max(both_d1, 1e-9), 4),
        }
        block_rows.append(brow)
        print(f"  [T-04 B={B:3d}] base={base_tot:.3f}ms (QK^T+PV={brow['qkt_pv_share_pct']:.1f}%) | "
              f"QKT-d1={brow['qkt_only_speedup']:.3f}x | Proj-d1={brow['proj_only_speedup']:.3f}x | Both-d1={brow['both_speedup']:.3f}x")

    # Break-even sweep for square GEMM n x n (Find where Strassen d=1 actually beats BLAS on this CPU)
    print("\n=== T-03b: Square GEMM Break-Even Sweep (Winograd-Strassen d=1 vs BLAS) ===")
    breakeven_rows = []
    for n in [64, 128, 256, 512, 1024, 2048]:
        A = rng.standard_normal((n, n), dtype=np.float32)
        B_mat = rng.standard_normal((n, n), dtype=np.float32)
        reps = 10 if n >= 1024 else 25
        res = bench_interleaved(
            lambda A=A, B_mat=B_mat: A @ B_mat,
            lambda A=A, B_mat=B_mat: winograd_strassen(A, B_mat, depth=1, mode="fp32"),
            warmup=2, repeats=reps,
        )
        breakeven_rows.append({"n": n, **res})
        print(f"  n={n:4d} | base={res['base_ms']:8.3f}ms strassen_d1={res['cand_ms']:8.3f}ms speedup={res['speedup']:.3f}x")

    return {"perf": perf_rows, "attribution": block_rows, "breakeven": breakeven_rows}


def main() -> None:
    rng = np.random.default_rng(20261225)
    t01 = run_t01_correctness(rng)
    real_t1 = try_load_real_t1_tensors()
    t01_real = run_t01_real_t1(real_t1) if real_t1 else []
    t02 = run_t02_attention_stability(rng)
    t03_t04 = run_t03_t04_perf(rng)

    report = {
        "t01_synthetic": t01,
        "t01_real_t1": t01_real,
        "t02_attention": t02,
        "t03_perf": t03_t04["perf"],
        "t04_attribution": t03_t04["attribution"],
        "t03_breakeven": t03_t04["breakeven"],
    }
    out_file = OUT_DIR / "exp1_results.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 results to {out_file}")


if __name__ == "__main__":
    main()
