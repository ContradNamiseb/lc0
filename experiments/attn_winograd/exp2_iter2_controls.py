#!/usr/bin/env python3
"""Experiment 2 Iteration 2 — Controls to close the parameter-count confounder:

1. Arm C-3Wino : 3x Winograd 3x3 Conv + 1x global MHA (blocks 0,1,2 = conv3x3,
   block 3 = mha). Directly validates chess quality of the 1.20x-1.21x C++ NPS
   architecture that cleared the >=20% T-05 speed gate.
2. Arm C-iso   : Parameter-matched bottleneck Winograd Hybrid (blocks 0,2 =
   1x1 down 128->80 -> 3x3 Winograd conv 80->80 -> 1x1 up 80->128; blocks 1,3 =
   global MHA). Has FEWER parameters than Arm A (565,891) AND fewer FLOPs,
   eliminating the param-count confounder completely.

Evaluates both on the exact same locked test split (2,720 positions) against
saved Arm A weights.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from exp2_train_eval import (
    AdamW,
    DATA_DIR,
    OUT_DIR,
    TinyChessNet,
    col2im_8x8_3x3,
    evaluate_model,
    im2col_8x8_3x3,
    layernorm_bwd,
    layernorm_fwd,
    relu2_bwd,
    relu2_fwd,
    softmax_masked,
    softmax_np,
)


class TinyChessNetExtended(TinyChessNet):
    """Extends TinyChessNet to support '3wino' and 'iso_bottle' block schedules."""

    def __init__(self, arch: str, D: int = 128, H: int = 4, DFF: int = 256,
                 n_blocks: int = 4, in_dim: int = 19, bottle_c: int = 80,
                 seed: int = 20261225):
        self.arch = arch
        self.D = D
        self.H = H
        self.d = D // H
        self.DFF = DFF
        self.n_blocks = n_blocks
        self.in_dim = in_dim
        self.bottle_c = bottle_c
        if arch == "3wino":
            self.block_types = ["conv3x3", "conv3x3", "conv3x3", "mha"]
        elif arch == "iso_bottle":
            self.block_types = ["bottle3x3", "mha", "bottle3x3", "mha"]
        else:
            raise ValueError(arch)

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}

        def init_w(name: str, shape: Tuple[int, ...], scale: float):
            self.params[name] = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float32)

        def init_b(name: str, shape: Tuple[int, ...], val: float = 0.0):
            self.params[name] = np.full(shape, val, dtype=np.float32)

        init_w("emb_w", (in_dim, D), 1.0 / math.sqrt(in_dim))
        init_b("emb_b", (D,), 0.0)
        init_w("pos_emb", (64, D), 0.02)
        init_b("in_ln_g", (D,), 1.0)
        init_b("in_ln_b", (D,), 0.0)

        res_scale = 1.0 / math.sqrt(2.0 * n_blocks)
        bc = bottle_c
        for i, bt in enumerate(self.block_types):
            p = f"b{i}"
            init_b(f"{p}_ln1_g", (D,), 1.0)
            init_b(f"{p}_ln1_b", (D,), 0.0)
            if bt == "mha":
                init_w(f"{p}_qkv_w", (D, 3 * D), 1.0 / math.sqrt(D))
                init_b(f"{p}_qkv_b", (3 * D,), 0.0)
                init_w(f"{p}_out_w", (D, D), res_scale / math.sqrt(D))
                init_b(f"{p}_out_b", (D,), 0.0)
            elif bt == "conv3x3":
                init_w(f"{p}_conv_w", (9 * D, D), res_scale / math.sqrt(9 * D))
                init_b(f"{p}_conv_b", (D,), 0.0)
            elif bt == "bottle3x3":
                # 1x1 reduce (D -> bc), 3x3 Winograd conv (bc -> bc), 1x1 expand (bc -> D)
                init_w(f"{p}_down_w", (D, bc), 1.0 / math.sqrt(D))
                init_b(f"{p}_down_b", (bc,), 0.0)
                init_w(f"{p}_bconv_w", (9 * bc, bc), 1.0 / math.sqrt(9 * bc))
                init_b(f"{p}_bconv_b", (bc,), 0.0)
                init_w(f"{p}_up_w", (bc, D), res_scale / math.sqrt(bc))
                init_b(f"{p}_up_b", (D,), 0.0)
            init_b(f"{p}_ln2_g", (D,), 1.0)
            init_b(f"{p}_ln2_b", (D,), 0.0)
            init_w(f"{p}_ffn1_w", (D, DFF), 1.0 / math.sqrt(D))
            init_b(f"{p}_ffn1_b", (DFF,), 0.0)
            init_w(f"{p}_ffn2_w", (DFF, D), res_scale / math.sqrt(DFF))
            init_b(f"{p}_ffn2_b", (D,), 0.0)

        self.pol_d = 64
        init_w("pol_q_w", (D, self.pol_d), 1.0 / math.sqrt(D))
        init_b("pol_q_b", (self.pol_d,), 0.0)
        init_w("pol_k_w", (D, self.pol_d), 1.0 / math.sqrt(D))
        init_b("pol_k_b", (self.pol_d,), 0.0)
        init_w("val1_w", (D, 64), 1.0 / math.sqrt(D))
        init_b("val1_b", (64,), 0.0)
        init_w("val2_w", (64, 3), 1.0 / math.sqrt(64))
        init_b("val2_b", (3,), 0.0)

    def forward(self, X: np.ndarray, train: bool = False,
                ws_cfg: Optional[Dict] = None):
        B = X.shape[0]
        D, H, d, bc_dim = self.D, self.H, self.d, self.bottle_c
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
            hn, ln1_c = layernorm_fwd(h, P[f"{p}_ln1_g"], P[f"{p}_ln1_b"])
            if bt == "mha":
                hn2 = hn.reshape(B * 64, D)
                qkv = hn2 @ P[f"{p}_qkv_w"] + P[f"{p}_qkv_b"]
                qkv = qkv.reshape(B, 64, 3, H, d)
                Q = qkv[:, :, 0].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                K = qkv[:, :, 1].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                V = qkv[:, :, 2].transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                scores = (Q @ np.swapaxes(K, -1, -2)) * scale
                attn = softmax_np(scores)
                ctx = (attn @ V).reshape(B, H, 64, d).transpose(0, 2, 1, 3).reshape(B * 64, D)
                proj = ctx @ P[f"{p}_out_w"] + P[f"{p}_out_b"]
                h = h + proj.reshape(B, 64, D)
                if train:
                    bc.update({"bt": "mha", "ln1_c": ln1_c, "hn2": hn2,
                               "Q": Q, "K": K, "V": V, "attn": attn, "ctx": ctx})
            elif bt == "conv3x3":
                col2 = im2col_8x8_3x3(hn).reshape(B * 64, 9 * D)
                out_c = col2 @ P[f"{p}_conv_w"] + P[f"{p}_conv_b"]
                h = h + out_c.reshape(B, 64, D)
                if train:
                    bc.update({"bt": "conv3x3", "ln1_c": ln1_c, "col2": col2})
            elif bt == "bottle3x3":
                hn2 = hn.reshape(B * 64, D)
                z = (hn2 @ P[f"{p}_down_w"] + P[f"{p}_down_b"]).reshape(B, 64, bc_dim)
                col2 = im2col_8x8_3x3(z).reshape(B * 64, 9 * bc_dim)
                c_out = col2 @ P[f"{p}_bconv_w"] + P[f"{p}_bconv_b"]
                c_act, c_r = relu2_fwd(c_out)
                up = c_act @ P[f"{p}_up_w"] + P[f"{p}_up_b"]
                h = h + up.reshape(B, 64, D)
                if train:
                    bc.update({"bt": "bottle3x3", "ln1_c": ln1_c, "hn2": hn2,
                               "col2": col2, "c_r": c_r, "c_act": c_act})

            hn2_f, ln2_c = layernorm_fwd(h, P[f"{p}_ln2_g"], P[f"{p}_ln2_b"])
            hn2_flat = hn2_f.reshape(B * 64, D)
            f1 = hn2_flat @ P[f"{p}_ffn1_w"] + P[f"{p}_ffn1_b"]
            f1a, f1r = relu2_fwd(f1)
            f2 = f1a @ P[f"{p}_ffn2_w"] + P[f"{p}_ffn2_b"]
            h = h + f2.reshape(B, 64, D)
            if train:
                bc.update({"ln2_c": ln2_c, "hn2_flat": hn2_flat, "f1r": f1r, "f1a": f1a})
                cache["blocks"].append(bc)

        h_flat = h.reshape(B * 64, D)
        Qp = (h_flat @ P["pol_q_w"] + P["pol_q_b"]).reshape(B, 64, self.pol_d)
        Kp = (h_flat @ P["pol_k_w"] + P["pol_k_b"]).reshape(B, 64, self.pol_d)
        pol_logits = ((Qp @ np.swapaxes(Kp, -1, -2)) * (1.0 / math.sqrt(self.pol_d))).reshape(B, 4096)

        h_pool = np.mean(h, axis=1)
        v1 = h_pool @ P["val1_w"] + P["val1_b"]
        v1a, v1r = relu2_fwd(v1)
        wdl_logits = v1a @ P["val2_w"] + P["val2_b"]

        if train:
            cache.update({"h_flat": h_flat, "Qp": Qp, "Kp": Kp,
                          "h_pool": h_pool, "v1r": v1r, "v1a": v1a})
        return pol_logits, wdl_logits, cache

    def backward(self, dpol_logits: np.ndarray, dwdl_logits: np.ndarray, cache: Dict):
        P = self.params
        grads: Dict[str, np.ndarray] = {}
        X = cache["X"]
        B = X.shape[0]
        D, H, d, bc_dim = self.D, self.H, self.d, self.bottle_c

        grads["val2_w"] = cache["v1a"].T @ dwdl_logits
        grads["val2_b"] = np.sum(dwdl_logits, axis=0)
        dv1 = relu2_bwd(dwdl_logits @ P["val2_w"].T, cache["v1r"])
        grads["val1_w"] = cache["h_pool"].T @ dv1
        grads["val1_b"] = np.sum(dv1, axis=0)
        dh = np.broadcast_to(((dv1 @ P["val1_w"].T) / 64.0)[:, None, :], (B, 64, D)).copy()

        pol_scale = 1.0 / math.sqrt(self.pol_d)
        dS = dpol_logits.reshape(B, 64, 64) * pol_scale
        dQp = (dS @ cache["Kp"]).reshape(B * 64, self.pol_d)
        dKp = (np.swapaxes(dS, -1, -2) @ cache["Qp"]).reshape(B * 64, self.pol_d)
        grads["pol_q_w"] = cache["h_flat"].T @ dQp
        grads["pol_q_b"] = np.sum(dQp, axis=0)
        grads["pol_k_w"] = cache["h_flat"].T @ dKp
        grads["pol_k_b"] = np.sum(dKp, axis=0)
        dh += (dQp @ P["pol_q_w"].T + dKp @ P["pol_k_w"].T).reshape(B, 64, D)

        scale = 1.0 / math.sqrt(d)
        for i in range(self.n_blocks - 1, -1, -1):
            p = f"b{i}"
            bc = cache["blocks"][i]
            df2 = dh.reshape(B * 64, D)
            grads[f"{p}_ffn2_w"] = bc["f1a"].T @ df2
            grads[f"{p}_ffn2_b"] = np.sum(df2, axis=0)
            df1 = relu2_bwd(df2 @ P[f"{p}_ffn2_w"].T, bc["f1r"])
            grads[f"{p}_ffn1_w"] = bc["hn2_flat"].T @ df1
            grads[f"{p}_ffn1_b"] = np.sum(df1, axis=0)
            dh_ln2, dg2, db2 = layernorm_bwd((df1 @ P[f"{p}_ffn1_w"].T).reshape(B, 64, D), bc["ln2_c"])
            grads[f"{p}_ln2_g"] = dg2
            grads[f"{p}_ln2_b"] = db2
            dh = dh + dh_ln2

            if bc["bt"] == "mha":
                dproj = dh.reshape(B * 64, D)
                grads[f"{p}_out_w"] = bc["ctx"].T @ dproj
                grads[f"{p}_out_b"] = np.sum(dproj, axis=0)
                dctx = (dproj @ P[f"{p}_out_w"].T).reshape(B, 64, H, d).transpose(0, 2, 1, 3).reshape(B * H, 64, d)
                attn = bc["attn"]
                dattn = dctx @ np.swapaxes(bc["V"], -1, -2)
                dV = np.swapaxes(attn, -1, -2) @ dctx
                dscores = attn * (dattn - np.sum(attn * dattn, axis=-1, keepdims=True)) * scale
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
            elif bc["bt"] == "conv3x3":
                dout_c = dh.reshape(B * 64, D)
                grads[f"{p}_conv_w"] = bc["col2"].T @ dout_c
                grads[f"{p}_conv_b"] = np.sum(dout_c, axis=0)
                dhn1 = col2im_8x8_3x3((dout_c @ P[f"{p}_conv_w"].T).reshape(B, 64, 9 * D), D)
            elif bc["bt"] == "bottle3x3":
                dup = dh.reshape(B * 64, D)
                grads[f"{p}_up_w"] = bc["c_act"].T @ dup
                grads[f"{p}_up_b"] = np.sum(dup, axis=0)
                dc_out = relu2_bwd(dup @ P[f"{p}_up_w"].T, bc["c_r"])
                grads[f"{p}_bconv_w"] = bc["col2"].T @ dc_out
                grads[f"{p}_bconv_b"] = np.sum(dc_out, axis=0)
                dz = col2im_8x8_3x3((dc_out @ P[f"{p}_bconv_w"].T).reshape(B, 64, 9 * bc_dim), bc_dim)
                dz_flat = dz.reshape(B * 64, bc_dim)
                grads[f"{p}_down_w"] = bc["hn2"].T @ dz_flat
                grads[f"{p}_down_b"] = np.sum(dz_flat, axis=0)
                dhn1 = (dz_flat @ P[f"{p}_down_w"].T).reshape(B, 64, D)

            dh_ln1, dg1, db1 = layernorm_bwd(dhn1, bc["ln1_c"])
            grads[f"{p}_ln1_g"] = dg1
            grads[f"{p}_ln1_b"] = db1
            dh = dh + dh_ln1

        dh0, d_ig, d_ib = layernorm_bwd(dh, cache["in_ln_c"])
        grads["in_ln_g"] = d_ig
        grads["in_ln_b"] = d_ib
        grads["pos_emb"] = np.sum(dh0, axis=0)
        dh0_flat = dh0.reshape(B * 64, D)
        grads["emb_w"] = X.reshape(B * 64, self.in_dim).T @ dh0_flat
        grads["emb_b"] = np.sum(dh0_flat, axis=0)
        return grads


def train_ext(arch: str, train_sp: Dict, val_sp: Dict, epochs: int = 12,
              batch_size: int = 64, lr_max: float = 2.5e-3, seed: int = 20261225):
    net = TinyChessNetExtended(arch=arch, D=128, H=4, DFF=256, n_blocks=4, bottle_c=64, seed=seed)
    opt = AdamW(net.params, lr=lr_max, wd=1e-2)
    N = len(train_sp["X"])
    steps_per_ep = N // batch_size
    total_steps = epochs * steps_per_ep
    rng = np.random.default_rng(seed + 1)

    print(f"\n=== Training Control [{arch}] | params={net.param_count():,} | blocks={net.block_types} ===", flush=True)
    best_val, best_params = 1e9, None
    history = []
    step = 0
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(N)
        ep_loss = 0.0
        for s in range(0, steps_per_ep * batch_size, batch_size):
            b_idx = perm[s:s + batch_size]
            step += 1
            warm = max(1, int(0.05 * total_steps))
            if step <= warm:
                lr = lr_max * (step / warm)
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                lr = lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            pl, wl, cache = net.forward(train_sp["X"][b_idx], train=True)
            probs, _ = softmax_masked(pl, train_sp["legal_indices"], train_sp["legal_offsets"], b_idx)
            wprobs = softmax_np(wl)
            ym, yw, bs = train_sp["y_move"][b_idx], train_sp["y_wdl"][b_idx], len(b_idx)
            ep_loss += float(-np.mean(np.log(np.clip(probs[np.arange(bs), ym], 1e-12, 1.0))))
            ep_loss += 0.5 * float(-np.mean(np.log(np.clip(wprobs[np.arange(bs), yw], 1e-12, 1.0))))

            dpl = probs.copy()
            dpl[np.arange(bs), ym] -= 1.0
            dpl /= bs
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

        vm, _ = evaluate_model(net, val_sp, batch_size=128)
        dt = time.perf_counter() - t0
        history.append({"epoch": ep, "train_loss": round(ep_loss / steps_per_ep, 5), "sec": round(dt, 1), **vm})
        if vm["total_loss"] < best_val:
            best_val = vm["total_loss"]
            best_params = {k: v.copy() for k, v in net.params.items()}
        print(f"  ep {ep:2d}/{epochs} ({dt:4.1f}s) | tr={ep_loss/steps_per_ep:.4f} | "
              f"val={vm['total_loss']:.4f} pol_ce={vm['pol_ce']:.4f} top1={vm['top1_gt_pct']:5.2f}%", flush=True)

    if best_params is not None:
        net.params = best_params
    np.savez(OUT_DIR / f"weights_{arch}.npz", **net.params)
    return net, history


def main() -> None:
    train_sp = dict(np.load(DATA_DIR / "train.npz"))
    val_sp = dict(np.load(DATA_DIR / "val.npz"))
    test_sp = dict(np.load(DATA_DIR / "test.npz"))

    # Load saved Arm A reference outputs
    net_a = TinyChessNet(arch="mha", D=128, H=4, DFF=256, n_blocks=4, seed=20261225)
    w_a = np.load(OUT_DIR / "weights_mha.npz")
    net_a.params = {k: w_a[k] for k in w_a.files}
    _, ref_a = evaluate_model(net_a, test_sp, batch_size=128)

    net_iso, hist_iso = train_ext("iso_bottle", train_sp, val_sp, epochs=12)
    net_3w, hist_3w = train_ext("3wino", train_sp, val_sp, epochs=12)

    m_iso, _ = evaluate_model(net_iso, test_sp, batch_size=128, ref_out=ref_a)
    m_3w, _ = evaluate_model(net_3w, test_sp, batch_size=128, ref_out=ref_a)
    print("\n=== Locked Test Controls (N=2,720) ===", flush=True)
    print(f"  Arm C-iso  (params={net_iso.param_count():,}): loss={m_iso['total_loss']:.4f} pol_ce={m_iso['pol_ce']:.4f} "
          f"top1={m_iso['top1_gt_pct']:.2f}% wdl_mse={m_iso['wdl_mse']:.4f} "
          f"hi_ent={m_iso['tail_hi_ent5']['top1_gt_pct']:.2f}% tac={m_iso['tail_tactical']['top1_gt_pct']:.2f}%", flush=True)
    print(f"  Arm C-3Wino(params={net_3w.param_count():,}): loss={m_3w['total_loss']:.4f} pol_ce={m_3w['pol_ce']:.4f} "
          f"top1={m_3w['top1_gt_pct']:.2f}% wdl_mse={m_3w['wdl_mse']:.4f} "
          f"hi_ent={m_3w['tail_hi_ent5']['top1_gt_pct']:.2f}% tac={m_3w['tail_tactical']['top1_gt_pct']:.2f}%", flush=True)

    out = {
        "arm_c_iso_params": net_iso.param_count(),
        "arm_c_3wino_params": net_3w.param_count(),
        "hist_iso": hist_iso,
        "hist_3wino": hist_3w,
        "test_iso": m_iso,
        "test_3wino": m_3w,
    }
    (OUT_DIR / "exp2_controls.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved controls to results_exp2/exp2_controls.json", flush=True)


if __name__ == "__main__":
    main()
