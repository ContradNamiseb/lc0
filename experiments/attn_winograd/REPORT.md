# Overnight Experiment Report: Winograd-Strassen vs Winograd-Native Hybrid Attention

See full artifact summary and exact JSON/log outputs in:
- `experiments/attn_winograd/results_exp1/exp1_results.json`
- `experiments/attn_winograd/results_exp1/t1_vulkan_profile_b64.log`
- `experiments/attn_winograd/results_exp2/exp2_results.json`
- `experiments/attn_winograd/results_exp2/exp2_controls.json`
- `experiments/attn_winograd/data_exp2/meta.json`

## Summary Verdicts (Experiments 1 -> 2 -> 3)
1. **Winograd-Strassen on `QK^T` -> NO-GO**: `0.66x-0.72x` (T1) and `0.86x-0.87x` (T78) in zero-alloc C++20 Eigen AVX2; real Vulkan Iris Xe `LC0_VULKAN_PROFILE` shows all 10 `attn_fused` layers combined are only **6.76%** of T1 GPU time (`6.86 ms / 101.35 ms`), whereas `gemm_f16_slm` is **82.68%**.
2. **Strip-Mined 3-Buffer Prepacked Winograd-Strassen `d=1` on `QKV/Dense/FFN` -> NO-GO**: `strip=256` L3-resident schedule recovers `+1.7%..+8.7%` per GEMM (`FFN2_B64 1.087x`, `Sq_1024 1.088x`) and `1.01x-1.07x` end-to-end on T1-scale CPU (fails >=10% gate). INT8 Strassen fails the `KL <= 1e-3` gate at `both_d1` (`1.11e-3`) and collapses at `both_d2` (`KL=3.72e-3`, `dV_max=0.100`, high-entropy tail top-1 `89.71%`).
3. **Winograd-Native Bottleneck Hybrid (`Arm C-iso`: `2x BottleWino 128->64->3x3->128 + 2x MHA`) -> STRONG GO for new trained nets**:
   - **-4.4% fewer parameters** than `Arm A` (`540,803` vs `565,891`).
   - **Locked test (`N=2,720`, 136 unseen games):** `top-1 = 42.32%` vs `38.05%` (**+4.27%**), `pol_ce = 2.3277` vs `2.5118`, `wdl_mse = 0.3211` vs `0.3285`, tactical `61.83%` vs `60.67%`, sharp high-entropy `11.77%` vs `7.35%`.
   - **Native C++20 Eigen AVX2 NPS:** **`1.20x-1.26x`** (`B=1..64`); `3x BottleWino + 1x MHA` reaches **`1.31x-1.44x`** (T1-scale `1.12x-1.25x`).
   - Not ported into `lc0` backends tonight because it requires newly trained hybrid weights (existing `T1`/`T78` weights cannot use it drop-in).
