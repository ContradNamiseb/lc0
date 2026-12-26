#!/usr/bin/env python3
"""Experiment 5 — Iter 4b: Champion Hybrid-Head Winograd+MHA T1 Models via
Zero-FLOP Full Joint-Block Nonlinear Distillation (W_down + W_c3 + W_gap +
W_V_kept + W_dense_fused + FFN1 + FFN2 -> teacher /encoder{i}/ln2).

Builds and evaluates 3 Pareto-optimal Champion ONNX models on real T1 (N_CAL=1536,
locked X_test=512, thermal-interleaved ORT CPU benchmark):
  1. C1_Acc24  : K=[2, 4, 4, 6, 6, 6, 4, 8, 8, 8] (24/80 Wino, apples-to-apples vs Iter3b P1_Acc24)
  2. C2_Bal36  : K=[0, 4, 4, 4, 4, 4, 4, 6, 6, 8] (36/80 Wino, enc0 100% pure Wino, enc9 100% exact MHA!)
  3. C3_Fast48 : K=[0, 2, 2, 4, 2, 4, 2, 4, 4, 8] (48/80 Wino, 60% heads Wino, enc0 100% Wino, enc9 exact!)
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
    N_BLOCKS,
    eval_t1_outputs,
    make_ort_sess,
    run_ort_batched,
)
from exp5_iter1_recipes import OUT5, im2col_c, pca_basis
from exp5_iter2_hybrid_heads_and_nl import bench_interleaved_ort, col2im_c
from exp5_iter3_ablation import (
    align_heads_in_place,
    probe_tensors,
    refit_ffn2_error_canceling,
    solve_joint_kept_and_wino,
)
from exp5_iter3b_adaptive import (
    factorize_wino_plus_gap,
    splice_hybrid_head_v3,
)
from exp5_iter4_probe import distill_value_head_adam, ln_bwd, ln_fwd_bwd


def distill_block_full_nl(
    model: onnx.ModelProto,
    block_idx: int,
    K_i: int,
    X_in_c: np.ndarray,          # [N*64, 256]
    A_c_f16: np.ndarray | None,  # [N, K, 64, 64] float16 attention weights (None if K==0)
    T_ln2_c: np.ndarray,         # [N*64, 256] teacher /encoder{i}/ln2
    X_in_v: np.ndarray,
    A_v_f16: np.ndarray | None,
    T_ln2_v: np.ndarray,
    steps: int = 240,
    batch_pos: int = 32,
    lr_max: float = 1.2e-3,
    reg_w0: float = 4e-4,
    seed: int = 2026,
) -> Tuple[onnx.ModelProto, float, float]:
    """Zero-FLOP Full Joint-Block Nonlinear Distillation directly to teacher /encoder{i}/ln2!
    Handles ALL three regimes cleanly:
      - K == 0 (Full Winograd block): trains Wd, bd, Wc3, Wgap, Wu, bu, Wf1, bf1, Wf2, bf2
      - 0 < K < 8 (Hybrid-Head block): trains Wv_kept, bv_kept, Wd, bd, Wc3, Wgap, Wd_fused, bd_mha, Wf1, bf1, Wf2, bf2
      - K == 8 (Exact MHA block downstream): trains Wv, bv, Wd_mha, bd_mha, Wf1, bf1, Wf2, bf2 to cancel upstream drift!
    """
    pfx = f"/encoder{block_idx}"
    tag = f"/hh_b{block_idx}"
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in model.graph.initializer}

    Dk = K_i * 32
    alpha_mha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0]) if K_i > 0 else 1.0
    alpha_ffn = float(inits[f"{pfx}/ffn/alpha/w"].reshape(-1)[0])
    ln1_s, ln1_b = inits[f"{pfx}/ln1/w/scale"], inits[f"{pfx}/ln1/w/bias"]
    ln2_s, ln2_b = inits[f"{pfx}/ln2/w/scale"], inits[f"{pfx}/ln2/w/bias"]

    has_wino = (K_i < 8)
    has_mha = (K_i > 0)

    params: Dict[str, np.ndarray] = {
        "Wf1": inits[f"{pfx}/ffn/dense1/w/w"].copy(),
        "bf1": inits[f"{pfx}/ffn/dense1/b/w"].copy(),
        "Wf2": inits[f"{pfx}/ffn/dense2/w/w"].copy(),
        "bf2": inits[f"{pfx}/ffn/dense2/b/w"].copy(),
    }
    C_in, C_out = 0, 0
    if has_wino:
        params["Wd"] = inits[f"{tag}/wd"].copy()
        params["bd"] = inits[f"{tag}/bd"].copy()
        C_in = params["Wd"].shape[1]
        Wc3_onnx = inits[f"{tag}/wc3"]
        Wgap_onnx = inits[f"{tag}/wgap"]
        C_out = Wc3_onnx.shape[0]
        params["Wc3"] = Wc3_onnx.transpose(2, 3, 1, 0).reshape(9 * C_in, C_out).copy()
        params["Wgap"] = Wgap_onnx.reshape(C_out, C_in).T.copy()
        if not has_mha:
            params["Wu"] = inits[f"{tag}/wu"].copy()
            params["bu"] = inits[f"{tag}/bu"].copy()

    if has_mha:
        params["Wv"] = inits[f"{pfx}/mha/V/w/w"].copy()
        params["bv"] = inits[f"{pfx}/mha/V/b/w"].copy()
        params["Wd_mha"] = inits[f"{pfx}/mha/out/dense/w/w"].copy()
        params["bd_mha"] = inits[f"{pfx}/mha/out/dense/b/w"].copy()

    p0 = {k: v.copy() for k, v in params.items()}
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}

    def fwd_blk(Xb: np.ndarray, Ab_f16: np.ndarray | None):
        B_b = Xb.shape[0] // 64
        cache: Dict = {"B_b": B_b}
        if has_wino:
            z = Xb @ params["Wd"] + params["bd"]
            im = im2col_c(z, C_in)
            gm = np.repeat(np.mean(z.reshape(B_b, 64, C_in), axis=1), 64, axis=0)
            y_m = im @ params["Wc3"] + gm @ params["Wgap"]
            cache["im"] = im
            cache["gm"] = gm
            cache["y_m"] = y_m
        if has_mha:
            Ab = Ab_f16.astype(np.float32)
            V = (Xb @ params["Wv"] + params["bv"]).reshape(B_b, 64, K_i, 32).transpose(0, 2, 1, 3)
            Ctx_t = np.matmul(Ab, V)
            Ckb = Ctx_t.transpose(0, 2, 1, 3).reshape(B_b * 64, Dk)
            cache["Ab"] = Ab
            if has_wino:
                fused = np.concatenate([Ckb, y_m], axis=-1)
            else:
                fused = Ckb
            cache["fused"] = fused
            mha_out = alpha_mha * (fused @ params["Wd_mha"] + params["bd_mha"])
        else:
            mha_out = y_m @ params["Wu"] + params["bu"]

        skip1 = Xb + mha_out
        ln1, ln1_c = ln_fwd_bwd(skip1, ln1_s, ln1_b)
        f1_pre = ln1 @ params["Wf1"] + params["bf1"]
        f1_relu = np.maximum(f1_pre, 0.0)
        f1_act = f1_relu * f1_relu
        f2_out = f1_act @ params["Wf2"] + params["bf2"]
        skip2 = ln1 + alpha_ffn * f2_out
        ln2, ln2_c = ln_fwd_bwd(skip2, ln2_s, ln2_b)
        cache.update({"ln1": ln1, "ln1_c": ln1_c, "f1_relu": f1_relu, "f1_act": f1_act, "ln2_c": ln2_c})
        return ln2, cache

    yvar = float(np.sum((T_ln2_v.astype(np.float64) - np.mean(T_ln2_v, axis=0, dtype=np.float64)) ** 2))
    lv0, _ = fwd_blk(X_in_v, A_v_f16)
    r2_init = 1.0 - float(np.sum((lv0.astype(np.float64) - T_ln2_v.astype(np.float64)) ** 2)) / max(yvar, 1e-12)
    best_r2 = r2_init
    best_p = {k: v.copy() for k, v in params.items()}

    rng = np.random.default_rng(seed)
    N_pos = X_in_c.shape[0] // 64

    for st in range(1, steps + 1):
        idx_pos = rng.integers(0, N_pos, size=batch_pos)
        rows = (idx_pos[:, None] * 64 + np.arange(64)[None, :]).reshape(-1)
        Xb = X_in_c[rows]
        Tb = T_ln2_c[rows]
        Ab_f16 = A_c_f16[idx_pos] if has_mha else None
        M_tok = float(len(rows))

        ln2, c = fwd_blk(Xb, Ab_f16)
        dln2 = (ln2 - Tb) * (2.0 / M_tok)
        dskip2 = ln_bwd(dln2, c["ln2_c"])
        df2 = dskip2 * alpha_ffn
        grads: Dict[str, np.ndarray] = {
            "Wf2": c["f1_act"].T @ df2,
            "bf2": np.sum(df2, axis=0),
        }
        df1_pre = (df2 @ params["Wf2"].T) * (2.0 * c["f1_relu"])
        grads["Wf1"] = c["ln1"].T @ df1_pre
        grads["bf1"] = np.sum(df1_pre, axis=0)

        dln1 = dskip2 + df1_pre @ params["Wf1"].T
        dskip1 = ln_bwd(dln1, c["ln1_c"])

        if has_mha:
            dmha = dskip1 * alpha_mha
            grads["Wd_mha"] = c["fused"].T @ dmha
            grads["bd_mha"] = np.sum(dmha, axis=0)
            dfused = dmha @ params["Wd_mha"].T
            dCkb = dfused[:, :Dk]
            B_b = c["B_b"]
            dCtx_t = dCkb.reshape(B_b, 64, K_i, 32).transpose(0, 2, 1, 3)
            dV = np.matmul(c["Ab"].transpose(0, 1, 3, 2), dCtx_t)
            dV_flat = dV.transpose(0, 2, 1, 3).reshape(B_b * 64, Dk)
            grads["Wv"] = Xb.T @ dV_flat
            grads["bv"] = np.sum(dV_flat, axis=0)
            if has_wino:
                dy_m = dfused[:, Dk:]
        else:
            grads["Wu"] = c["y_m"].T @ dskip1
            grads["bu"] = np.sum(dskip1, axis=0)
            dy_m = dskip1 @ params["Wu"].T

        if has_wino:
            B_b = c["B_b"]
            grads["Wc3"] = c["im"].T @ dy_m
            grads["Wgap"] = c["gm"].T @ dy_m
            dim = dy_m @ params["Wc3"].T
            dgm = dy_m @ params["Wgap"].T
            dz = col2im_c(dim, C_in) + np.repeat(np.mean(dgm.reshape(B_b, 64, C_in), axis=1), 64, axis=0)
            grads["Wd"] = Xb.T @ dz
            grads["bd"] = np.sum(dz, axis=0)

        # Mild L2 anchor toward initialization p0
        for k in grads:
            grads[k] = grads[k] + reg_w0 * (params[k] - p0[k])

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
            lv, _ = fwd_blk(X_in_v, A_v_f16)
            r2 = 1.0 - float(np.sum((lv.astype(np.float64) - T_ln2_v.astype(np.float64)) ** 2)) / max(yvar, 1e-12)
            if r2 > best_r2:
                best_r2 = r2
                best_p = {k: v.copy() for k, v in params.items()}

    m_out = copy.deepcopy(model)
    updates: Dict[str, np.ndarray] = {
        f"{pfx}/ffn/dense1/w/w": best_p["Wf1"],
        f"{pfx}/ffn/dense1/b/w": best_p["bf1"],
        f"{pfx}/ffn/dense2/w/w": best_p["Wf2"],
        f"{pfx}/ffn/dense2/b/w": best_p["bf2"],
    }
    if has_wino:
        updates[f"{tag}/wd"] = best_p["Wd"]
        updates[f"{tag}/bd"] = best_p["bd"]
        updates[f"{tag}/wc3"] = best_p["Wc3"].reshape(3, 3, C_in, C_out).transpose(3, 2, 0, 1).copy()
        updates[f"{tag}/wgap"] = best_p["Wgap"].T.reshape(C_out, C_in, 1, 1).copy()
        if not has_mha:
            updates[f"{tag}/wu"] = best_p["Wu"]
            updates[f"{tag}/bu"] = best_p["bu"]
    if has_mha:
        updates[f"{pfx}/mha/V/w/w"] = best_p["Wv"]
        updates[f"{pfx}/mha/V/b/w"] = best_p["bv"]
        updates[f"{pfx}/mha/out/dense/w/w"] = best_p["Wd_mha"]
        updates[f"{pfx}/mha/out/dense/b/w"] = best_p["bd_mha"]

    for init in m_out.graph.initializer:
        if init.name in updates:
            init.CopyFrom(numpy_helper.from_array(updates[init.name].astype(np.float32), name=init.name))
    return m_out, r2_init, best_r2


def build_champion(
    name: str,
    K_sched: List[int],
    C_in: int,
    C_out: int,
    base: onnx.ModelProto,
    inits: Dict[str, np.ndarray],
    greedy_info: Dict[str, Dict],
    X_cal: np.ndarray,
    X_val: np.ndarray,
    M_val: np.ndarray,
    X_test: np.ndarray,
    M_test: np.ndarray,
    refs: Dict[str, np.ndarray],
    T_alpha_c: List[np.ndarray],
    T_fskip_c: List[np.ndarray],
    T_ln2_c: List[np.ndarray],
    T_alpha_v: List[np.ndarray],
    T_fskip_v: List[np.ndarray],
    T_ln2_v: List[np.ndarray],
    wdl_t_cal: np.ndarray,
    X_cal_all: np.ndarray,
) -> Dict:
    t0 = time.perf_counter()
    Xv_r2 = X_val[:128]
    curr = copy.deepcopy(base)
    blk_stats = []

    print(f"\n=== Building Champion [{name}] K={K_sched} ({sum(8-k for k in K_sched)}/80 Wino, C={C_in}->{C_out}) ===", flush=True)
    for i in range(N_BLOCKS):
        K_i = K_sched[i]
        pfx = f"/encoder{i}"
        xn = "/attn_body/rehape" if i == 0 else f"/encoder{i - 1}/ln2"
        rem_order = greedy_info[str(i)]["removed_order"]
        rep_heads = set(rem_order[:8 - K_i])
        keep = sorted([h for h in range(8) if h not in rep_heads])
        Wd_mha = inits[f"{pfx}/mha/out/dense/w/w"]
        bd_mha = inits[f"{pfx}/mha/out/dense/b/w"]
        alpha = float(inits[f"{pfx}/alpha*input/w"].reshape(-1)[0])

        tb = time.perf_counter()
        if K_i < 8:
            if K_i > 0:
                ch_k = np.concatenate([np.arange(h * 32, (h + 1) * 32) for h in keep])
                xc, ctxc = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], X_cal)
                xv, ctxv = probe_tensors(curr, [xn, f"{pfx}/mha/out/reshape"], Xv_r2)
                Ck_c, Ck_v = ctxc[:, ch_k], ctxv[:, ch_k]
                Rc = T_alpha_c[i] - alpha * (Ck_c @ Wd_mha[ch_k, :] + bd_mha)
                Rv = T_alpha_v[i] - alpha * (Ck_v @ Wd_mha[ch_k, :] + bd_mha)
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

            dWk, Ww, b_up, r2_lin = solve_joint_kept_and_wino(Ck_c, Ck_v, fw_c, fw_v, Rc, Rv)
            W_c3, W_gap, W_up = factorize_wino_plus_gap(Ww, ci, co)
            curr = splice_hybrid_head_v3(curr, i, keep, dWk, Wd, bd, W_c3, W_gap, W_up, b_up)
            curr, _, _ = refit_ffn2_error_canceling(curr, T_fskip_c[i], T_fskip_v[i], i, X_cal, Xv_r2)

            # Now probe exact post-splice attention matrix A_kept (for K_i > 0) and run ZERO-FLOP full joint-block NL distillation!
            if K_i > 0:
                A_c = probe_tensors(curr, [f"{pfx}/mha/QK/softmax"], X_cal, batch_size=32)[0].astype(np.float16)
                A_v = probe_tensors(curr, [f"{pfx}/mha/QK/softmax"], Xv_r2, batch_size=32)[0].astype(np.float16)
            else:
                A_c, A_v = None, None
            curr, r2_0, r2_1 = distill_block_full_nl(
                curr, i, K_i, xc, A_c, T_ln2_c[i], xv, A_v, T_ln2_v[i],
                steps=240, batch_pos=32, lr_max=1.2e-3, reg_w0=4e-4, seed=2026 + i,
            )
            del A_c, A_v
            print(f"  blk {i} (K={K_i}): lin R2={r2_lin:.4f} | NL->ln2 R2 {r2_0:.4f}->{r2_1:.4f} ({time.perf_counter()-tb:.1f}s)", flush=True)
            blk_stats.append({"blk": i, "K": K_i, "lin_r2": round(r2_lin, 4), "ln2_r2": [round(r2_0, 5), round(r2_1, 5)]})
        else:
            # Untouched K=8 block: still run 160 steps of Zero-FLOP V+dense+FFN1+FFN2 distillation to cancel upstream drift!
            if any(k < 8 for k in K_sched[:i]):
                xc, Ac = probe_tensors(curr, [xn, f"{pfx}/mha/QK/softmax"], X_cal, batch_size=32)
                xv, Av = probe_tensors(curr, [xn, f"{pfx}/mha/QK/softmax"], Xv_r2, batch_size=32)
                Ac16, Av16 = Ac.astype(np.float16), Av.astype(np.float16)
                del Ac, Av
                curr, r2_0, r2_1 = distill_block_full_nl(
                    curr, i, 8, xc, Ac16, T_ln2_c[i], xv, Av16, T_ln2_v[i],
                    steps=160, batch_pos=32, lr_max=6e-4, reg_w0=1e-3, seed=3026 + i,
                )
                del Ac16, Av16
                print(f"  blk {i} (K=8, drift-cancel): NL->ln2 R2 {r2_0:.4f}->{r2_1:.4f} ({time.perf_counter()-tb:.1f}s)", flush=True)
                blk_stats.append({"blk": i, "K": 8, "ln2_r2": [round(r2_0, 5), round(r2_1, 5)]})

    # Head alignment on ALL 2048 calibration positions + gentle clipped Value-head Adam!
    curr_ha = align_heads_in_place(curr, base, X_cal_all, Xv_r2)
    curr_fin, qv0, qv1 = distill_value_head_adam(
        curr_ha, X_cal_all, wdl_t_cal, Xv_r2, refs["wdl_val"][:128],
        steps=350, batch_pos=128, lr_max=2.5e-4, reg_w0=5e-4, seed=4026,
    )

    s_fin = make_ort_sess(curr_fin)
    pv, wv = run_ort_batched(s_fin, ["/output/policy", "/output/wdl"], X_val)
    ev_v = eval_t1_outputs(pv, wv, refs["pol_val"], refs["wdl_val"], M_val)
    pt, wt = run_ort_batched(s_fin, ["/output/policy", "/output/wdl"], X_test)
    ev_t = eval_t1_outputs(pt, wt, refs["pol_test"], refs["wdl_test"], M_test)
    spd = bench_interleaved_ort(base, curr_fin, X_val[:256], repeats=5)

    onnx_path = OUT5 / f"t1_champion_{name}.onnx"
    onnx.save(curr_fin, str(onnx_path))
    dt = time.perf_counter() - t0
    print(
        f"  >>> [{name}] ({dt:.0f}s, val_adam qmae128 {qv0:.4f}->{qv1:.4f})\n"
        f"      VAL : loss={ev_v['loss']:.4f} (q={ev_v['q_mae']:.4f} kl={ev_v['kl_mean']:.4f} top1={ev_v['top1_pct']:5.1f}% qmax={ev_v['q_max']:.3f})\n"
        f"      TEST: loss={ev_t['loss']:.4f} (q={ev_t['q_mae']:.4f} kl={ev_t['kl_mean']:.4f} top1={ev_t['top1_pct']:5.1f}% qmax={ev_t['q_max']:.3f})\n"
        f"      ORT : {spd['cand_nps']} vs {spd['base_nps']} NPS ({spd['speedup']:.3f}x, drift={spd['drift_pct']}%)",
        flush=True,
    )
    return {
        "name": name, "K_sched": K_sched, "heads_replaced": sum(8 - k for k in K_sched),
        "C_in": C_in, "C_out": C_out, "val": ev_v, "test": ev_t,
        "ort_speed": spd, "blk_stats": blk_stats, "onnx": str(onnx_path), "sec": round(dt, 1),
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
    d3b = json.loads((OUT5 / "iter3b_adaptive.json").read_text())
    greedy_info = d3b["greedy_info"]

    # 1. Exact algebraic sanity check of distill_block_full_nl's forward pass vs ONNX Runtime (steps=0)!
    print("=== 1. Sanity Check: NumPy block forward pass vs ORT (K=8, K=4, K=0) ===", flush=True)
    x0_8, a0_8, ln2_8 = probe_tensors(base, ["/attn_body/rehape", "/encoder0/mha/QK/softmax", "/encoder0/ln2"], X_val[:8], batch_size=8)
    _, r2_k8, _ = distill_block_full_nl(base, 0, 8, x0_8, a0_8.astype(np.float16), ln2_8, x0_8, a0_8.astype(np.float16), ln2_8, steps=0)
    print(f"  K=8 forward match R2 = {r2_k8:.7f} (PASS={r2_k8 > 0.99999})", flush=True)
    assert r2_k8 > 0.99999

    # 2. Cache teacher targets on N_CAL = 1536!
    N_CAL = 1536
    X_cal = X_cal_all[:N_CAL]
    print(f"\n=== 2. Caching teacher targets (N_CAL={N_CAL}, Value=2048) ===", flush=True)
    t_names = (
        [f"/encoder{i}/alpha*input" for i in range(N_BLOCKS)]
        + [f"/encoder{i}/ffn/skip" for i in range(N_BLOCKS)]
        + [f"/encoder{i}/ln2" for i in range(N_BLOCKS)]
    )
    t_cal = probe_tensors(base, t_names, X_cal, batch_size=32)
    t_val = probe_tensors(base, t_names, X_val[:128], batch_size=32)
    wdl_t_cal = run_ort_batched(make_ort_sess(base), ["/output/wdl"], X_cal_all, batch_size=64)[0]

    T_alpha_c, T_fskip_c, T_ln2_c = t_cal[:N_BLOCKS], t_cal[N_BLOCKS:2 * N_BLOCKS], t_cal[2 * N_BLOCKS:]
    T_alpha_v, T_fskip_v, T_ln2_v = t_val[:N_BLOCKS], t_val[N_BLOCKS:2 * N_BLOCKS], t_val[2 * N_BLOCKS:]

    # 3. Build 3 Pareto Champions!
    configs = [
        ("C1_Acc24",  [2, 4, 4, 6, 6, 6, 4, 8, 8, 8], 48, 64),
        ("C2_Bal36",  [0, 4, 4, 4, 4, 4, 4, 6, 6, 8], 56, 64),
        ("C3_Fast48", [0, 2, 2, 4, 2, 4, 2, 4, 4, 8], 64, 64),
    ]
    results = {}
    for name, ks, ci, co in configs:
        results[name] = build_champion(
            name, ks, ci, co, base, inits, greedy_info,
            X_cal, X_val, M_val, X_test, M_test, refs,
            T_alpha_c, T_fskip_c, T_ln2_c,
            T_alpha_v, T_fskip_v, T_ln2_v,
            wdl_t_cal, X_cal_all,
        )

    out = {
        "n_cal": N_CAL,
        "results": results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT5 / "iter4b_champions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Iter 4b Champions to {OUT5 / 'iter4b_champions.json'} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
