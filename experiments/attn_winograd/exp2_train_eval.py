#!/usr/bin/env python3
"""Experiment 2 (T-05 & T-06): Tiny 'First-10-Moves' Chess Transformer Trainer & Evaluator.

Trains and evaluates:
  - Arm A (Baseline): 4-block Transformer (D=128, H=4, d=32, DFF=256, L=64)
    with lc0-style attention policy head (Q_pol @ K_pol^T) and WDL head.
  - Arm B (Algebraic): Exact Arm A weights evaluated with Winograd-Strassen
    (depths 0, 1, 2 across FP32 / FP16 / INT8, QK^T-only vs Proj-only vs Both).
  - Arm C (Hybrid Winograd-native): Alternating 3x3 spatial Conv (exact
    Winograd F(2x2)/F(4x4) equivalent) + global MHA (blocks 0,2 = Conv3x3,
    blocks 1,3 = MHA), trained with identical data, seed, epochs, and AdamW schedule.

Pure NumPy (OpenBLAS) analytical backprop + AdamW: zero PyTorch dependency,
deterministic seed, exports trained weights (.npz) for native C++ end-to-end
NPS benchmarking (Arm A vs Arm B StripMined-WS1 vs Arm C WinoF4 Hybrid).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from exp1_microbench import winograd_strassen

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_exp2"
OUT_DIR = ROOT / "results_exp2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast vectorized im2col / col2im for 8x8 3x3 stride-1 pad-1 convolution
# ---------------------------------------------------------------------------

def im2col_8x8_3x3(x: np.ndarray) -> np.ndarray:
    """x: [B, 64, C] -> col: [B, 64, 9*C] (exact 3x3 pad-1 neighborhoods)."""
    B, _, C = x.shape
    grid = x.reshape(B, 8, 8, C)
    pad = np.zeros((B, 10, 10, C), dtype=x.dtype)
    pad[:, 1:9, 1:9, :] = grid
    patches = []
    for dy in range(3):
        for dx in range(3):
            patches.append(pad[:, dy:dy + 8, dx:dx + 8, :])
    # [B, 8, 8, 9, C] -> [B, 64, 9*C]
    return np.concatenate(patches, axis=-1).reshape(B, 64, 9 * C)


def col2im_8x8_3x3(dcol: np.ndarray, C: int) -> np.ndarray:
    """dcol: [B, 64, 9*C] -> dx: [B, 64, C]."""
    B = dcol.shape[0]
    dpad = np.zeros((B, 10, 10, C), dtype=dcol.dtype)
    dcol4 = dcol.reshape(B, 8, 8, 9, C)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            dpad[:, dy:dy + 8, dx:dx + 8, :] += dcol4[:, :, :, idx, :]
            idx += 1
    return dpad[:, 1:9, 1:9, :].reshape(B, 64, C)


# ---------------------------------------------------------------------------
# Exact Winograd F(2x2,3x3) forward verification helper (proves Arm C conv
# is algebraically identical to Winograd F(2x2,3x3) / F(4x4,3x3))
# ---------------------------------------------------------------------------

_F2_BT = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.float32)
_F2_G = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], dtype=np.float32)
_F2_AT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=np.float32)


def conv3x3_winograd_f2_check(x: np.ndarray, W_9cc: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Winograd F(2x2,3x3) forward for verification against im2col."""
    B, _, C = x.shape
    grid = x.reshape(B, 8, 8, C)
    pad = np.zeros((B, 10, 10, C), dtype=np.float32)
    pad[:, 1:9, 1:9, :] = grid
    # Extract 16 4x4 tiles: [B, 4, 4, 4, 4, C]
    tiles = np.empty((B, 4, 4, 4, 4, C), dtype=np.float32)
    for ti in range(4):
        for tj in range(4):
            tiles[:, ti, tj] = pad[:, 2 * ti:2 * ti + 4, 2 * tj:2 * tj + 4, :]
    V = np.einsum("au,nijuvc,bv->abnijc", _F2_BT, tiles, _F2_BT).reshape(16, B * 16, C)
    # W_9cc is [9*C, C] = [3, 3, Cin, Cout]
    W4 = W_9cc.reshape(3, 3, C, C)
    U = np.einsum("ae,efio,bf->abio", _F2_G, W4, _F2_G).reshape(16, C, C)
    M = np.matmul(V, U).reshape(4, 4, B * 16, C)
    Y = np.einsum("ua,abnc,vb->nuvc", _F2_AT, M, _F2_AT)
    Y = Y.reshape(B, 4, 4, 2, 2, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 64, C)
    return Y + b


# ---------------------------------------------------------------------------
# Layer primitives (forward + analytical backward)
# ---------------------------------------------------------------------------

def layernorm_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xn = xc * rstd
    y = xn * g + b
    return y, (xn, rstd, g)


def layernorm_bwd(dy: np.ndarray, cache):
    xn, rstd, g = cache
    D = dy.shape[-1]
    dg = np.sum(dy * xn, axis=tuple(range(dy.ndim - 1)))
    db = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    dxn = dy * g
    mean_dxn = np.mean(dxn, axis=-1, keepdims=True)
    mean_dxn_xn = np.mean(dxn * xn, axis=-1, keepdims=True)
    dx = (dxn - mean_dxn - xn * mean_dxn_xn) * rstd
    return dx, dg, db


def relu2_fwd(x: np.ndarray):
    r = np.maximum(x, 0.0)
    return r * r, r


def relu2_bwd(dy: np.ndarray, r: np.ndarray):
    return dy * (2.0 * r)


def softmax_masked(logits: np.ndarray, legal_indices: np.ndarray,
                   legal_offsets: np.ndarray, batch_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply legal move mask and return (probs, masked_logits) for batch."""
    B, P = logits.shape
    masked = np.full((B, P), -1e9, dtype=np.float32)
    for i, pos in enumerate(batch_idx):
        lo, hi = legal_offsets[pos], legal_offsets[pos + 1]
        leg = legal_indices[lo:hi]
        masked[i, leg] = logits[i, leg]
    mx = np.max(masked, axis=-1, keepdims=True)
    e = np.exp(masked - mx)
    probs = e / np.sum(e, axis=-1, keepdims=True)
    return probs, masked


def softmax_np(x: np.ndarray) -> np.ndarray:
    mx = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - mx)
    return e / np.sum(e, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Tiny Chess Transformer Model (supports Arm A = all MHA, Arm C = Hybrid Conv/MHA)
# ---------------------------------------------------------------------------

class TinyChessNet:
    def __init__(self, arch: str, D: int = 128, H: int = 4, DFF: int = 256,
                 n_blocks: int = 4, in_dim: int = 19, seed: int = 20261225):
        """arch: 'mha' (Arm A: 4x MHA) or 'hybrid' (Arm C: Conv3x3, MHA, Conv3x3, MHA)."""
        self.arch = arch
        self.D = D
        self.H = H
        self.d = D // H
        self.DFF = DFF
        self.n_blocks = n_blocks
        self.in_dim = in_dim
        self.block_types = [
            "mha" if arch == "mha" else ("conv3x3" if (i % 2 == 0) else "mha")
            for i in range(n_blocks)
        ]

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}

        def init_w(name: str, shape: Tuple[int, ...], scale: float):
            self.params[name] = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float32)

        def init_b(name: str, shape: Tuple[int, ...], val: float = 0.0):
            self.params[name] = np.full(shape, val, dtype=np.float32)

        # Input embedding + learned positional encoding
        init_w("emb_w", (in_dim, D), 1.0 / math.sqrt(in_dim))
        init_b("emb_b", (D,), 0.0)
        init_w("pos_emb", (64, D), 0.02)
        init_b("in_ln_g", (D,), 1.0)
        init_b("in_ln_b", (D,), 0.0)

        res_scale = 1.0 / math.sqrt(2.0 * n_blocks)
        for i, bt in enumerate(self.block_types):
            p = f"b{i}"
            init_b(f"{p}_ln1_g", (D,), 1.0)
            init_b(f"{p}_ln1_b", (D,), 0.0)
            if bt == "mha":
                init_w(f"{p}_qkv_w", (D, 3 * D), 1.0 / math.sqrt(D))
                init_b(f"{p}_qkv_b", (3 * D,), 0.0)
                init_w(f"{p}_out_w", (D, D), res_scale / math.sqrt(D))
                init_b(f"{p}_out_b", (D,), 0.0)
            else:
                # 3x3 spatial conv [9*D, D] (exact Winograd F2/F4 equivalent!)
                init_w(f"{p}_conv_w", (9 * D, D), res_scale / math.sqrt(9 * D))
                init_b(f"{p}_conv_b", (D,), 0.0)
            init_b(f"{p}_ln2_g", (D,), 1.0)
            init_b(f"{p}_ln2_b", (D,), 0.0)
            init_w(f"{p}_ffn1_w", (D, DFF), 1.0 / math.sqrt(D))
            init_b(f"{p}_ffn1_b", (DFF,), 0.0)
            init_w(f"{p}_ffn2_w", (DFF, D), res_scale / math.sqrt(DFF))
            init_b(f"{p}_ffn2_b", (D,), 0.0)

        # Policy attention head: [B, 64, D] -> Q_pol [B,64,64], K_pol [B,64,64] -> [B, 4096]
        self.pol_d = 64
        init_w("pol_q_w", (D, self.pol_d), 1.0 / math.sqrt(D))
        init_b("pol_q_b", (self.pol_d,), 0.0)
        init_w("pol_k_w", (D, self.pol_d), 1.0 / math.sqrt(D))
        init_b("pol_k_b", (self.pol_d,), 0.0)

        # WDL value head: mean-pool [B, D] -> 64 -> 3
        init_w("val1_w", (D, 64), 1.0 / math.sqrt(D))
        init_b("val1_b", (64,), 0.0)
        init_w("val2_w", (64, 3), 1.0 / math.sqrt(64))
        init_b("val2_b", (3,), 0.0)

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _mm(self, a: np.ndarray, b: np.ndarray, op_tag: str,
            ws_cfg: Optional[Dict] = None) -> np.ndarray:
        if ws_cfg is None:
            return a @ b
        depth = ws_cfg.get(op_tag, 0)
        mode = ws_cfg.get("mode", "fp32")
        if depth == 0 and mode == "fp32":
            return a @ b
        return winograd_strassen(a, b, depth=depth, mode=mode).astype(np.float32)

    def forward(self, X: np.ndarray, train: bool = False,
                ws_cfg: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
        B = X.shape[0]
        D, H, d = self.D, self.H, self.d
        P = self.params
        cache = {"X": X, "blocks": []} if train else None

        h0 = X.reshape(B * 64, self.in_dim) @ P["emb_w"] + P["emb_b"]
        h = h0.reshape(B, 64, D) + P["pos_emb"][None, :, :]
        h, in_ln_c = layernorm_fwd(h, P["in_ln_g"], P["in_ln_b"])
        if train:
            cache["in_ln_c"] = in_ln_c

        scale = 1.0 / math.sqrt(d)
        for i, bt in enumerate(self.block_types):
            p = f"b{i}"
            bc = {} if train else None
            # Pre-LN residual
            hn, ln1_c = layernorm_fwd(h, P[f"{p}_ln1_g"], P[f"{p}_ln1_b"])
            if bt == "mha":
                hn2 = hn.reshape(B * 64, D)
                qkv = self._mm(hn2, P[f"{p}_qkv_w"], "proj", ws_cfg) + P[f"{p}_qkv_b"]
                qkv = qkv.reshape(B, 64, 3, H, d)
                Q = qkv[:, :, 0].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                K = qkv[:, :, 1].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                V = qkv[:, :, 2].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                KT = np.swapaxes(K, -1, -2)
                scores = self._mm(Q, KT, "qkt", ws_cfg) * scale
                attn = softmax_np(scores)
                ctx = self._mm(attn, V, "pv", ws_cfg)
                ctx = ctx.reshape(B, H, 64, d).transpose(0, 2, 1, 3).reshape(B * 64, D)
                proj = self._mm(ctx, P[f"{p}_out_w"], "proj", ws_cfg) + P[f"{p}_out_b"]
                h = h + proj.reshape(B, 64, D)
                if train:
                    bc.update({"bt": "mha", "ln1_c": ln1_c, "hn2": hn2,
                               "Q": Q, "K": K, "V": V, "attn": attn, "ctx": ctx})
            else:
                col = im2col_8x8_3x3(hn)  # [B, 64, 9*D]
                col2 = col.reshape(B * 64, 9 * D)
                out_c = col2 @ P[f"{p}_conv_w"] + P[f"{p}_conv_b"]
                h = h + out_c.reshape(B, 64, D)
                if train:
                    bc.update({"bt": "conv3x3", "ln1_c": ln1_c, "col2": col2})

            # FFN (Pre-LN + ReLU^2 matching lc0 T1!)
            hn2_f, ln2_c = layernorm_fwd(h, P[f"{p}_ln2_g"], P[f"{p}_ln2_b"])
            hn2_flat = hn2_f.reshape(B * 64, D)
            f1 = self._mm(hn2_flat, P[f"{p}_ffn1_w"], "proj", ws_cfg) + P[f"{p}_ffn1_b"]
            f1a, f1r = relu2_fwd(f1)
            f2 = self._mm(f1a, P[f"{p}_ffn2_w"], "proj", ws_cfg) + P[f"{p}_ffn2_b"]
            h = h + f2.reshape(B, 64, D)
            if train:
                bc.update({"ln2_c": ln2_c, "hn2_flat": hn2_flat, "f1r": f1r, "f1a": f1a})
                cache["blocks"].append(bc)

        # Policy attention head
        h_flat = h.reshape(B * 64, D)
        Qp = (h_flat @ P["pol_q_w"] + P["pol_q_b"]).reshape(B, 64, self.pol_d)
        Kp = (h_flat @ P["pol_k_w"] + P["pol_k_b"]).reshape(B, 64, self.pol_d)
        pol_scale = 1.0 / math.sqrt(self.pol_d)
        pol_logits = (Qp @ np.swapaxes(Kp, -1, -2)) * pol_scale
        pol_logits = pol_logits.reshape(B, 4096)

        # WDL head
        h_pool = np.mean(h, axis=1)  # [B, D]
        v1 = h_pool @ P["val1_w"] + P["val1_b"]
        v1a, v1r = relu2_fwd(v1)
        wdl_logits = v1a @ P["val2_w"] + P["val2_b"]

        if train:
            cache.update({"h_flat": h_flat, "Qp": Qp, "Kp": Kp,
                          "h_pool": h_pool, "v1r": v1r, "v1a": v1a})
        return pol_logits, wdl_logits, cache

    def backward(self, dpol_logits: np.ndarray, dwdl_logits: np.ndarray,
                 cache: Dict) -> Dict[str, np.ndarray]:
        P = self.params
        grads: Dict[str, np.ndarray] = {}
        X = cache["X"]
        B = X.shape[0]
        D, H, d = self.D, self.H, self.d

        # WDL head backward
        grads["val2_w"] = cache["v1a"].T @ dwdl_logits
        grads["val2_b"] = np.sum(dwdl_logits, axis=0)
        dv1a = dwdl_logits @ P["val2_w"].T
        dv1 = relu2_bwd(dv1a, cache["v1r"])
        grads["val1_w"] = cache["h_pool"].T @ dv1
        grads["val1_b"] = np.sum(dv1, axis=0)
        dh_pool = dv1 @ P["val1_w"].T
        dh = np.broadcast_to((dh_pool / 64.0)[:, None, :], (B, 64, D)).copy()

        # Policy head backward
        pol_scale = 1.0 / math.sqrt(self.pol_d)
        dS = dpol_logits.reshape(B, 64, 64) * pol_scale
        dQp = (dS @ cache["Kp"]).reshape(B * 64, self.pol_d)
        dKp = (np.swapaxes(dS, -1, -2) @ cache["Qp"]).reshape(B * 64, self.pol_d)
        grads["pol_q_w"] = cache["h_flat"].T @ dQp
        grads["pol_q_b"] = np.sum(dQp, axis=0)
        grads["pol_k_w"] = cache["h_flat"].T @ dKp
        grads["pol_k_b"] = np.sum(dKp, axis=0)
        dh += (dQp @ P["pol_q_w"].T + dKp @ P["pol_k_w"].T).reshape(B, 64, D)

        # Residual blocks backward
        scale = 1.0 / math.sqrt(d)
        for i in range(self.n_blocks - 1, -1, -1):
            p = f"b{i}"
            bc = cache["blocks"][i]
            # FFN backward
            df2 = dh.reshape(B * 64, D)
            grads[f"{p}_ffn2_w"] = bc["f1a"].T @ df2
            grads[f"{p}_ffn2_b"] = np.sum(df2, axis=0)
            df1a = df2 @ P[f"{p}_ffn2_w"].T
            df1 = relu2_bwd(df1a, bc["f1r"])
            grads[f"{p}_ffn1_w"] = bc["hn2_flat"].T @ df1
            grads[f"{p}_ffn1_b"] = np.sum(df1, axis=0)
            dhn2 = (df1 @ P[f"{p}_ffn1_w"].T).reshape(B, 64, D)
            dh_ln2, dg2, db2 = layernorm_bwd(dhn2, bc["ln2_c"])
            grads[f"{p}_ln2_g"] = dg2
            grads[f"{p}_ln2_b"] = db2
            dh = dh + dh_ln2

            # Mixing sub-block backward
            if bc["bt"] == "mha":
                dproj = dh.reshape(B * 64, D)
                grads[f"{p}_out_w"] = bc["ctx"].T @ dproj
                grads[f"{p}_out_b"] = np.sum(dproj, axis=0)
                dctx = (dproj @ P[f"{p}_out_w"].T).reshape(B, 64, H, d).transpose(0, 2, 1, 3).reshape(B * H, 64, d)

                attn = bc["attn"]
                dattn = dctx @ np.swapaxes(bc["V"], -1, -2)
                dV = np.swapaxes(attn, -1, -2) @ dctx
                # Softmax backward: dscores = attn * (dattn - sum(attn * dattn))
                dot = np.sum(attn * dattn, axis=-1, keepdims=True)
                dscores = attn * (dattn - dot) * scale
                dQ = dscores @ bc["K"]
                dK = np.swapaxes(dscores, -1, -2) @ bc["Q"]

                dqkv = np.stack([
                    dQ.reshape(B, H, 64, d).transpose(0, 2, 1, 3),
                    dK.reshape(B, H, 64, d).transpose(0, 2, 1, 3),
                    dV.reshape(B, H, 64, d).transpose(0, 2, 1, 3),
                ], axis=2).reshape(B * 64, 3 * D)
                grads[f"{p}_qkv_w"] = bc["hn2"].T @ dqkv
                grads[f"{p}_qkv_b"] = np.sum(dqkv, axis=0)
                dhn1 = (dqkv @ P[f"{p}_qkv_w"].T).reshape(B, 64, D)
            else:
                dout_c = dh.reshape(B * 64, D)
                grads[f"{p}_conv_w"] = bc["col2"].T @ dout_c
                grads[f"{p}_conv_b"] = np.sum(dout_c, axis=0)
                dcol = (dout_c @ P[f"{p}_conv_w"].T).reshape(B, 64, 9 * D)
                dhn1 = col2im_8x8_3x3(dcol, D)

            dh_ln1, dg1, db1 = layernorm_bwd(dhn1, bc["ln1_c"])
            grads[f"{p}_ln1_g"] = dg1
            grads[f"{p}_ln1_b"] = db1
            dh = dh + dh_ln1

        # Input embedding backward
        dh0, d_ig, d_ib = layernorm_bwd(dh, cache["in_ln_c"])
        grads["in_ln_g"] = d_ig
        grads["in_ln_b"] = d_ib
        grads["pos_emb"] = np.sum(dh0, axis=0)
        dh0_flat = dh0.reshape(B * 64, D)
        grads["emb_w"] = X.reshape(B * 64, self.in_dim).T @ dh0_flat
        grads["emb_b"] = np.sum(dh0_flat, axis=0)
        return grads


# ---------------------------------------------------------------------------
# AdamW Optimizer
# ---------------------------------------------------------------------------

class AdamW:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 2e-3,
                 wd: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.wd = wd
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        # Global gradient norm clip = 1.0
        gnorm2 = sum(float(np.sum(g * g)) for g in grads.values())
        gscale = 1.0 / max(1.0, math.sqrt(gnorm2))
        for k, p in self.params.items():
            g = grads[k] * gscale
            m = self.m[k]
            v = self.v[k]
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)
            mhat = m / bc1
            vhat = v / bc2
            if p.ndim >= 2 and k != "pos_emb":
                p *= (1.0 - lr * self.wd)
            p -= lr * mhat / (np.sqrt(vhat) + self.eps)


# ---------------------------------------------------------------------------
# Evaluation helpers (T-05 + T-06)
# ---------------------------------------------------------------------------

def evaluate_model(
    net: TinyChessNet,
    split: Dict[str, np.ndarray],
    batch_size: int = 128,
    ws_cfg: Optional[Dict] = None,
    ref_out: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    X = split["X"]
    y_move = split["y_move"]
    y_wdl = split["y_wdl"]
    leg_idx = split["legal_indices"]
    leg_off = split["legal_offsets"]
    is_tac = split["is_tactical"]
    N = len(X)

    all_probs = np.empty((N, 4096), dtype=np.float32)
    all_wdl = np.empty((N, 3), dtype=np.float32)
    all_top1 = np.empty(N, dtype=np.int32)
    all_ent = np.empty(N, dtype=np.float32)
    pol_ce_sum = 0.0
    wdl_ce_sum = 0.0

    t0 = time.perf_counter()
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        b_idx = np.arange(s, e)
        pl, wl, _ = net.forward(X[s:e], train=False, ws_cfg=ws_cfg)
        probs, _ = softmax_masked(pl, leg_idx, leg_off, b_idx)
        wprobs = softmax_np(wl)

        all_probs[s:e] = probs
        all_wdl[s:e] = wprobs
        all_top1[s:e] = np.argmax(probs, axis=-1)
        p_clip = np.clip(probs, 1e-12, 1.0)
        all_ent[s:e] = -np.sum(probs * np.log(p_clip), axis=-1)
        pol_ce_sum += float(-np.sum(np.log(p_clip[np.arange(e - s), y_move[s:e]])))
        wdl_ce_sum += float(-np.sum(np.log(np.clip(wprobs[np.arange(e - s), y_wdl[s:e]], 1e-12, 1.0))))
    elapsed = time.perf_counter() - t0

    v_pred = all_wdl[:, 2] - all_wdl[:, 0]  # expected score in [-1, 1]
    v_true = y_wdl.astype(np.float32) - 1.0
    metrics = {
        "N": N,
        "pol_ce": round(pol_ce_sum / N, 5),
        "wdl_ce": round(wdl_ce_sum / N, 5),
        "total_loss": round((pol_ce_sum + 0.5 * wdl_ce_sum) / N, 5),
        "top1_gt_pct": round(100.0 * float(np.mean(all_top1 == y_move)), 3),
        "wdl_mse": round(float(np.mean((v_pred - v_true) ** 2)), 5),
        "py_nps": round(N / max(elapsed, 1e-9), 1),
    }

    if ref_out is not None:
        r_probs = np.clip(ref_out["probs"].astype(np.float64), 1e-12, 1.0)
        c_probs = np.clip(all_probs.astype(np.float64), 1e-12, 1.0)
        kl = np.sum(r_probs * np.log(r_probs / c_probs), axis=-1)
        r_v = ref_out["wdl"][:, 2] - ref_out["wdl"][:, 0]
        dv = np.abs(v_pred - r_v)
        agree = (all_top1 == ref_out["top1"])
        metrics.update({
            "kl_vs_ref": round(float(np.mean(kl)), 6),
            "kl_max_vs_ref": round(float(np.max(kl)), 6),
            "top1_agree_ref_pct": round(100.0 * float(np.mean(agree)), 3),
            "dv_mae_vs_ref": round(float(np.mean(dv)), 6),
            "dv_max_vs_ref": round(float(np.max(dv)), 6),
        })
        # T-06: Tail subsets — top-5% highest entropy (per Arm A) & tactical positions
        ent_thresh = float(np.quantile(ref_out["ent"], 0.95))
        hi_ent = ref_out["ent"] >= ent_thresh
        tac = is_tac.astype(bool)
        for tag, mask in (("tail_hi_ent5", hi_ent), ("tail_tactical", tac)):
            if np.any(mask):
                metrics[tag] = {
                    "n": int(np.sum(mask)),
                    "kl_mean": round(float(np.mean(kl[mask])), 6),
                    "top1_agree_pct": round(100.0 * float(np.mean(agree[mask])), 3),
                    "top1_gt_pct": round(100.0 * float(np.mean(all_top1[mask] == y_move[mask])), 3),
                    "dv_max": round(float(np.max(dv[mask])), 6),
                }
    else:
        # Store tactical / hi-ent ground-truth top-1 for Arm A / Arm C standalone
        ent_thresh = float(np.quantile(all_ent, 0.95))
        hi_ent = all_ent >= ent_thresh
        tac = is_tac.astype(bool)
        for tag, mask in (("tail_hi_ent5", hi_ent), ("tail_tactical", tac)):
            if np.any(mask):
                metrics[tag] = {
                    "n": int(np.sum(mask)),
                    "top1_gt_pct": round(100.0 * float(np.mean(all_top1[mask] == y_move[mask])), 3),
                }

    out_bundle = {"probs": all_probs, "wdl": all_wdl, "top1": all_top1, "ent": all_ent}
    return metrics, out_bundle


def train_arm(arch: str, train_sp: Dict, val_sp: Dict,
              epochs: int = 12, batch_size: int = 64, lr_max: float = 2.5e-3,
              seed: int = 20261225) -> Tuple[TinyChessNet, List[Dict]]:
    net = TinyChessNet(arch=arch, D=128, H=4, DFF=256, n_blocks=4, seed=seed)
    opt = AdamW(net.params, lr=lr_max, wd=1e-2)
    N = len(train_sp["X"])
    steps_per_ep = N // batch_size
    total_steps = epochs * steps_per_ep
    rng = np.random.default_rng(seed + 1)

    print(f"\n=== Training Arm [{arch}] | params={net.param_count():,} | blocks={net.block_types} | "
          f"N_train={N}, epochs={epochs}, B={batch_size} ===", flush=True)

    best_val = 1e9
    best_params = None
    history = []
    step = 0
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(N)
        ep_loss = 0.0
        for s in range(0, steps_per_ep * batch_size, batch_size):
            b_idx = perm[s:s + batch_size]
            step += 1
            # Linear warmup (5% steps) + cosine decay
            warm = max(1, int(0.05 * total_steps))
            if step <= warm:
                lr = lr_max * (step / warm)
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            pl, wl, cache = net.forward(train_sp["X"][b_idx], train=True)
            probs, _ = softmax_masked(pl, train_sp["legal_indices"], train_sp["legal_offsets"], b_idx)
            wprobs = softmax_np(wl)

            ym = train_sp["y_move"][b_idx]
            yw = train_sp["y_wdl"][b_idx]
            bs = len(b_idx)
            loss_p = float(-np.mean(np.log(np.clip(probs[np.arange(bs), ym], 1e-12, 1.0))))
            loss_w = float(-np.mean(np.log(np.clip(wprobs[np.arange(bs), yw], 1e-12, 1.0))))
            ep_loss += loss_p + 0.5 * loss_w

            dpl = probs.copy()
            dpl[np.arange(bs), ym] -= 1.0
            dpl /= bs
            # Zero gradients on illegal moves (exact)
            dpl_mask = np.zeros_like(dpl)
            for i, pos in enumerate(b_idx):
                lo, hi = train_sp["legal_offsets"][pos], train_sp["legal_offsets"][pos + 1]
                leg = train_sp["legal_indices"][lo:hi]
                dpl_mask[i, leg] = dpl[i, leg]

            dwl = wprobs.copy()
            dwl[np.arange(bs), yw] -= 1.0
            dwl *= (0.5 / bs)

            grads = net.backward(dpl_mask, dwl, cache)
            opt.step(grads, lr)

        val_m, _ = evaluate_model(net, val_sp, batch_size=128)
        dt = time.perf_counter() - t0
        rec = {"epoch": ep, "train_loss": round(ep_loss / steps_per_ep, 5), "sec": round(dt, 1), **val_m}
        history.append(rec)
        if val_m["total_loss"] < best_val:
            best_val = val_m["total_loss"]
            best_params = {k: v.copy() for k, v in net.params.items()}
        print(f"  ep {ep:2d}/{epochs} ({dt:4.1f}s) | tr_loss={rec['train_loss']:.4f} | "
              f"val_loss={val_m['total_loss']:.4f} pol_ce={val_m['pol_ce']:.4f} "
              f"top1={val_m['top1_gt_pct']:5.2f}% wdl_mse={val_m['wdl_mse']:.4f}", flush=True)

    if best_params is not None:
        net.params = best_params
    np.savez(OUT_DIR / f"weights_{arch}.npz", **net.params)
    return net, history


def main() -> None:
    train_sp = dict(np.load(DATA_DIR / "train.npz"))
    val_sp = dict(np.load(DATA_DIR / "val.npz"))
    test_sp = dict(np.load(DATA_DIR / "test.npz"))

    # Quick algebraic identity sanity check: im2col conv3x3 == Winograd F(2x2,3x3)
    rng_chk = np.random.default_rng(7)
    xc = rng_chk.standard_normal((2, 64, 16), dtype=np.float32)
    wc = rng_chk.standard_normal((9 * 16, 16), dtype=np.float32)
    bc = rng_chk.standard_normal((16,), dtype=np.float32)
    y_im2col = (im2col_8x8_3x3(xc).reshape(2 * 64, 9 * 16) @ wc + bc).reshape(2, 64, 16)
    y_wino = conv3x3_winograd_f2_check(xc, wc, bc)
    wino_id_err = float(np.max(np.abs(y_im2col - y_wino)))
    print(f"[sanity] im2col vs Winograd F(2x2,3x3) max_abs_err = {wino_id_err:.3e}", flush=True)
    assert wino_id_err < 1e-4

    # 1. Train Arm A (Baseline 4x MHA) and Arm C (Hybrid 2x Winograd-Conv3x3 + 2x MHA)
    net_a, hist_a = train_arm("mha", train_sp, val_sp, epochs=12, batch_size=64, lr_max=2.5e-3, seed=20261225)
    net_c, hist_c = train_arm("hybrid", train_sp, val_sp, epochs=12, batch_size=64, lr_max=2.5e-3, seed=20261225)

    # 2. Locked test evaluation: Arm A & Arm C
    print("\n=== T-05 & T-06: Locked Test Evaluation ===", flush=True)
    m_a, ref_a = evaluate_model(net_a, test_sp, batch_size=128)
    print(f"  Arm A (Baseline 4x MHA)       : loss={m_a['total_loss']:.4f} pol_ce={m_a['pol_ce']:.4f} "
          f"top1={m_a['top1_gt_pct']:.2f}% wdl_mse={m_a['wdl_mse']:.4f} py_nps={m_a['py_nps']}", flush=True)

    m_c, _ = evaluate_model(net_c, test_sp, batch_size=128, ref_out=ref_a)
    print(f"  Arm C (Hybrid 2xWino+2xMHA)   : loss={m_c['total_loss']:.4f} pol_ce={m_c['pol_ce']:.4f} "
          f"top1={m_c['top1_gt_pct']:.2f}% wdl_mse={m_c['wdl_mse']:.4f} py_nps={m_c['py_nps']} "
          f"(agree_A={m_c['top1_agree_ref_pct']:.2f}%)", flush=True)

    # 3. Arm B: Exact Arm A weights under Winograd-Strassen variants (FP32, FP16, INT8)
    arm_b_configs = [
        ("B_fp32_qkt_d1",   {"mode": "fp32",       "qkt": 1, "pv": 1, "proj": 0}),
        ("B_fp32_proj_d1",  {"mode": "fp32",       "qkt": 0, "pv": 0, "proj": 1}),
        ("B_fp32_both_d1",  {"mode": "fp32",       "qkt": 1, "pv": 1, "proj": 1}),
        ("B_fp16_d0",       {"mode": "fp16_acc32", "qkt": 0, "pv": 0, "proj": 0}),
        ("B_fp16_both_d1",  {"mode": "fp16_acc32", "qkt": 1, "pv": 1, "proj": 1}),
        ("B_fp16_both_d2",  {"mode": "fp16_acc32", "qkt": 2, "pv": 2, "proj": 2}),
        ("B_int8_d0",       {"mode": "int8_dyn",   "qkt": 0, "pv": 0, "proj": 0}),
        ("B_int8_qkt_d1",   {"mode": "int8_dyn",   "qkt": 1, "pv": 1, "proj": 0}),
        ("B_int8_both_d1",  {"mode": "int8_dyn",   "qkt": 1, "pv": 1, "proj": 1}),
        ("B_int8_both_d2",  {"mode": "int8_dyn",   "qkt": 2, "pv": 2, "proj": 2}),
    ]
    arm_b_results = {}
    for cname, cfg in arm_b_configs:
        mb, _ = evaluate_model(net_a, test_sp, batch_size=128, ws_cfg=cfg, ref_out=ref_a)
        arm_b_results[cname] = mb
        print(f"  Arm {cname:15s}: pol_ce={mb['pol_ce']:.4f} top1={mb['top1_gt_pct']:5.2f}% "
              f"agree_A={mb['top1_agree_ref_pct']:6.2f}% KL={mb['kl_vs_ref']:.5f} "
              f"dV_max={mb['dv_max_vs_ref']:.4f} tail_ent_agree={mb['tail_hi_ent5']['top1_agree_pct']:.2f}%",
              flush=True)

    summary = {
        "wino_f2_identity_err": wino_id_err,
        "arm_a_params": net_a.param_count(),
        "arm_c_params": net_c.param_count(),
        "arm_a_history": hist_a,
        "arm_c_history": hist_c,
        "test_arm_a": m_a,
        "test_arm_c": m_c,
        "test_arm_b": arm_b_results,
    }
    out_path = OUT_DIR / "exp2_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 2 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
