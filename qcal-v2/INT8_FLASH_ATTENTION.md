# DP4A INT8 FlashAttention for `lc0` Transformer Nets (`T1`)

`int8_flash_attn` (legacy alias: `sage_attn`) is a single-dispatch, on-the-fly INT8 attention kernel that fuses head-split, `QK^T`, Smolgen bias addition, Softmax, `Attn × V`, and head-merge into one GPU pass with **zero retraining** and **zero `.qcal` format changes**.

Its mean-smoothed key quantization ($\mu_K$ subtraction before INT8 `K` quantization) follows **SageAttention** (Zhang et al., ICLR 2025, arXiv:2410.02367; SageAttention2, arXiv:2411.10958), while diverging on `P × V` by using per-row max-normalized $q_P = \operatorname{round}(127 \cdot e^{s - m})$ for diffuse 64-square chess attention distributions plus fused Smolgen bias.

## How it works

For `T1-256x10` (`seq = 64` board squares, `H = 8` heads, `D = 32` per head), one entire head fits inside GPU shared local memory (`12.67 KB` SLM per workgroup), eliminating the `[B, H, 64, 64]` score tensor VRAM round-trips and split/merge transposes:

1. **Per-token INT8 `Q` and `mean(K)`-smoothed INT8 `K`:**
   - Softmax is shift-invariant along keys: subtracting the channel-wise key mean $\mu_K = \frac{1}{64}\sum_{j=1}^{64} K_j$ shifts every logit in row $i$ by the same constant $Q_i \cdot \mu_K$, which cancels out identically in Softmax.
   - Removing $\mu_K$ eliminates channel outliers in $K$ before dynamic per-token symmetric `int8` quantization (`[-127, 127]`).
2. **Hardware DP4A `QK^T` + SmolgenBias + single-pass in-wave FP32 Softmax:**
   - Computes $S = Q_{\text{i8}} K_{\text{i8}}^T \cdot s_Q s_K / \sqrt{D} + B_{\text{smolgen}}$ using hardware `dot4add_i8packed` (4× FP32 ALU rate on SM 6.4 GPUs).
   - Runs Softmax in registers across 16-lane sub-group butterfly reductions (portable across SIMD16, Wave32, and Wave64) with one `exp()` per score and zero score SLM.
   - Directly quantizes attention probabilities $P \in [0, 1]$ to per-row signed `int8` in `[0, 127]` using the exact identity:
     $$\max_j P_j = \frac{1}{\sum_k e^{s_k - m}} \implies \frac{P_j}{\max_k P_k} = e^{s_j - m}$$
     So $q_P = \operatorname{round}(127 \cdot e^{s - m})$ with scale $s_P = \frac{1}{127 \sum e^{s - m}}$ — zero per-element division and zero zero-point offset.
3. **Per-channel INT8 `V` + hardware DP4A `P × V`:**
   - Dynamically quantizes $V$ per output channel (`32` scales per head) into signed `int8`, wave-packs 4 consecutive rows into `uint32` words, and computes $O = P_{\text{i8}} V_{\text{i8}} \cdot s_P s_V$ via `dot4add_i8packed` with coalesced `Store4` output.

## Activation & overrides

- **DirectML (`experiment/qcal-v2-directml`):** Implemented in `shaders/int8_flash_attn.hlsl` (`Int8FlashAttnD32`, `12.67 KB` SLM). Enabled **automatically by default** whenever `dp4a_int8=true` (and `flash_attn` is off) on qualifying blocks (`D = 32`, FP32 container, SM 6.4, `WaveLaneCountMin >= 16`).
  - Disable for A/B testing: `--backend-opts="dp4a_int8=true,int8_flash_attn=false"` (legacy alias `sage_attn=false`)
  - Enable on unquantized FP32 nets: `--backend-opts="qcal=none,int8_flash_attn=true"`
- **SYCL-INT8 (`experiment/qcal-v2-sycl`):** Implemented via Intel ESIMD hardware DP4A (`__esimd_ssdp4a`, `esimd_int8_flash_attn.h`, 8 ESIMD threads/head, `5.5 KB` SLM with fused per-row GRF pass), fusing `QK^T + SmolgenBias + Softmax + P × V` **plus** the following static `quantizeToU8` epilogue directly into `int8_act_buf`. Enabled **automatically by default** under `sycl-int8` on Intel Gen12+ GPUs (`D = 32` blocks).
  - Disable for A/B testing: `--backend-opts="int8_flash_attn=false"` (legacy alias `sage_attn=false`)
  - Enable on FP16 `sycl`: `--backend-opts="int8_flash_attn=true"`

## Verified measurements (`T1-256x10`, Intel Iris Xe Gen12LP 80 EU, DirectML)

### Stage timing (`LC0_DML_PROFILE`, per encoder block)

| Batch | Unfused DML (`split + attn + merge`) | DP4A `Int8FlashAttnD32` | Attention speedup |
|---:|---:|---:|---:|
| `1` | `110 µs` | **`77 µs`** | `1.43×` |
| `16` | `989 µs` | **`291–316 µs`** | `3.2×` |
| `32` | `2,596 µs` (`45.5%` of block) | **`716–804 µs`** | **`3.5×`** |

### Raw GPU throughput (`backendbench`, `t1_full_dyn_fix.qcal`)

| Batch | `W3_111` base (`ms` / `nps`) | **`W3_111` + INT8 FlashAttention (`ms` / `nps`)** | Gain |
|---:|---:|---:|---:|
| `1` | `9.23 ms` / `108` | `8.90 ms` / `112` | `+3.7%` |
| `8` | `19.50 ms` / `410` | `16.10 ms` / `497` | `+21.2%` |
| `16` | `34.05 ms` / `470` | `25.87 ms` / `618` | `+31.5%` |
| `32` | `63.17 ms` / `507` | `45.30 ms` / `706` | `+39.3%` |
| `64` | `125.4 ms` / `510` | `84.06 ms` / `761` | `+49.2%` |
| `128` | `261.3 ms` / `490` | `163.9 ms` / `781` | **`+59.4%`** |
| `FP32 B=32` | `133.5 ms` / `240` | `113.3 ms` / `282` | `+17.5%` |

### End-to-end search speed, 300-FEN accuracy, and 100-game FastChess

- **Warm ABBA `lc0 benchmark` (`--num-positions=5 --threads=2 --minibatch-size=0`):**
  - `W3_111` base: `671` / `658` → `664.5 nps`
  - `W3_111` + INT8 FlashAttention: `1,117` / `1,125` → **`1,121.0 nps` (`+68.7%` vs `W3_111` base; `5.0×` vs DirectML FP32 `223 nps`)**
- **300-FEN accuracy vs FP32:**
  - `FP32` + INT8 FlashAttention: **`99.7%` top-1 (299/300)**, `mean |dV| 0.0021`, `max |dV| 0.0157`, `KL 0.0000`, `rule50 >= 10` **`30/30 (100.0%)`**
  - `W3_111` + INT8 FlashAttention: **`93.7%` top-1** (vs `90.3%` base), `mean |dV| 0.0170`, `max |dV| 0.2416`, `KL 0.0040`, `rule50 >= 10` `28/30 (93.3%)`
- **100-game FastChess (`UHO_2024_8mvs_+085_+094.epd`, `Threads=1`, `MinibatchSize=16`, `concurrency=1`, `0` timeouts):**
  - Fixed `400 nodes`: **`+13.90 ± 40.93` Elo** (`LOS 74.85%`, `26W-22L-52D`, PGN median `575` vs `424 nps`) — zero Elo cost at equal nodes.
  - Time control `30+0.5`: **`+111.37 ± 35.31` Elo** (`LOS 100.00%`, `37W-6L-57D`, `PairsRatio 28.00`, `Ptnml [0,1,21,24,4]`, PGN median `632 nps / 869 nodes` vs `410 nps / 514 nodes`).

## Verified measurements (`T1-256x10`, Intel Iris Xe Gen12LP 80 EU, SYCL-INT8 ESIMD)

- **Stage timing (`LC0_SYCL_T1_PROFILE=1`, `B=32`, per encoder block):**
  - `oneMKL` FP16 `qk (0.388 ms) + softmax (0.275 ms) + av (0.385 ms)` = `1.048 ms` → ESIMD DP4A `Int8FlashAttnD32` **`0.42–0.51 ms`** (`>2.1×` faster, plus fused `quantizeToU8`).
- **Raw GPU throughput (`backendbench`, `t1_full_dyn_fix.qcal`):**
  - `B=1`: `118 → 123` (`+4.2%`), `B=16`: `522 → 549` (`+5.2%`), `B=32`: `597 → 603` (`+1.0%`), `B=64`: `549 → 587` (`+6.9%`), `B=128`: `517 → 567` (`+9.7%`).
- **Warm ABBA `lc0 benchmark` (`--num-positions=5 --threads=2 --minibatch-size=0`):**
  - `W3_111` base: `631` / `609` → `620.0 nps`
  - `W3_111` + ESIMD INT8 FlashAttention: `789` / `766` → **`777.5 nps` (`+25.4%` vs `W3_111` base; `+115%` vs FP16/FP32 `362 nps`)**
- **300-FEN accuracy vs FP32:** `90.7%` top-1, `mean |dV| 0.0172` (vs `0.0174` base), `KL 0.0042`, `rule50 >= 10` `27/30 (90.0%)`, `max |dV| 0.0222` (vs `0.0232` base).
- **100-game FastChess (`30+0.5`, `max_batch=128`, `Threads=1`, `MinibatchSize=16`, `concurrency=1`, `0` timeouts):** **`+17.39 ± 33.90` Elo** (`LOS 84.38%`, `22W-17L-61D`, `Ptnml [0,9,28,12,1]`, PGN median `559 nps / 779 nodes` vs `519 nps / 700 nodes`, `+7.7%` in-game NPS at `MinibatchSize=16`).
