# QCALv2 INT8 Calibration Sidecars (`experiment/qcal-v2-sidecars`)

Compact binary `.qcal` calibration sidecars (`24–629 KB`) for W8A8 INT8 inference in `lc0`.

## What a `.qcal` sidecar does

A `.qcal` file stores FP32-calibrated quantization parameters and pairs at startup with an **unmodified upstream FP32 `.pb.gz` net**:

1. **Hash verification:** `qcal_loader` checks `source_proto_sha256` against the uncompressed protobuf inside the `.pb.gz` so a sidecar cannot load on the wrong net.
2. **Load-time folding:** `lc0` folds per-channel weight scales, LayerNorm/FFN SmoothQuant transforms, additive bias corrections (FBC), static/dynamic activation parameters, SQ109 plane-109 scaling, and Winograd `U = G W G^T` transforms into in-memory INT8 layers in tens of milliseconds.
3. **Fallback:** Layers without an INT8 kernel on the active backend fall back to FP32/FP16.

> **Do not pair `.qcal` files with `nets/*-int8.pb.gz`.** The `nets/` directory is inherited from `quantized-nets` and contains standalone pre-packed trunk-only INT8 nets. `qcal_loader` rejects already-INT8 `.pb.gz` files; every `.qcal` file requires the unmodified FP32 `.pb.gz` below.

## File pairing

FP32 `.pb.gz` nets are not committed to this branch. Download the matching upstream net and check its SHA-256:

| Net | Unmodified FP32 `.pb.gz` | Architecture | `source_file_sha256` |
| --- | --- | --- | --- |
| **T1** | `t1-256x10-distilled-swa-2432500.pb.gz` | Transformer, 10×256, 8 heads, Smolgen | `bc27a6cae8ad36f2b9a80a6ad9dabb0d6fda25b1e7f481a79bc359e14f563406` |
| **T79** | `791556.pb.gz` | SE-ResNet, 15×192, Mish, attn policy | `b1c7047582a8ad37620849bf328935cb46f2ccbbecb7f2696c30c6b913ed690d` |
| **T74** | `744021.pb.gz` | SE-ResNet, 10×128, ReLU, conv policy | `cbda6fe39c54bca948b7e10bd7d8ee7bbf9d3ade4e06830d7fa8b0f8991dcce1` |

Sidecars in [`qcal-v2/`](qcal-v2/) (checksums in [`qcal-v2/SHA256SUMS`](qcal-v2/SHA256SUMS); binary format spec and Python viewer in [`qcal-v2/QCAL_SIDECAR_FORMAT.md`](qcal-v2/QCAL_SIDECAR_FORMAT.md) and [`qcal-v2/qcal_inspect.py`](qcal-v2/qcal_inspect.py)):

| Sidecar | Size | FP32 net | Quantized sites |
| --- | ---: | --- | --- |
| [`qcal-v2/t1_full_dyn_fix.qcal`](qcal-v2/t1_full_dyn_fix.qcal) | 629 KB | `t1-256x10-distilled-swa-2432500.pb.gz` | 111 / 111 (trunk + Smolgen + policy + `ip_emb` SQ109 + value + MLH) |
| [`qcal-v2/t1_p1_dyn_final.qcal`](qcal-v2/t1_p1_dyn_final.qcal) | 453 KB | `t1-256x10-distilled-swa-2432500.pb.gz` | 100 / 111 (trunk + dynamic Smolgen; heads FP32) |
| [`qcal-v2/t79_p2_dyn_fix.qcal`](qcal-v2/t79_p2_dyn_fix.qcal) | 53 KB | `791556.pb.gz` | 33 (30 spatial trunk convs + 3 dynamic attn-policy GEMMs) |
| [`qcal-v2/t74_p2_dyn_fix.qcal`](qcal-v2/t74_p2_dyn_fix.qcal) | 24 KB | `744021.pb.gz` | 22 (20 spatial trunk convs + 2 dynamic conv-policy layers; GPU keeps FP policy) |
| [`qcal-v2/t79_wino_f2_dyn.qcal`](qcal-v2/t79_wino_f2_dyn.qcal) | 393 KB | `791556.pb.gz` | 30 trunk 3×3 convs in Winograd `F(2×2, 3×3)` |
| [`qcal-v2/t74_wino_f2_dyn.qcal`](qcal-v2/t74_wino_f2_dyn.qcal) | 175 KB | `744021.pb.gz` | 20 trunk 3×3 convs in Winograd `F(2×2, 3×3)` |

## Loading and running

### Sidecar discovery

- **Auto-load:** Place the `.qcal` file in the same folder as the FP32 net named `<weights>.pb.gz.qcal` (e.g. `791556.pb.gz.qcal`). `lc0` probes it automatically when no `qcal=` option is given; on mismatch it warns and falls back to FP32.
- **Explicit path:** Pass `qcal="<path>"` in `--backend-opts` (any folder/filename). Strict: missing file or hash mismatch aborts startup.
- **Disable:** Pass `--backend-opts="qcal=none"` (`off` and `false` also work) to run baseline FP32/FP16 when an auto-load `.qcal` is present.

### Engine branches (`ContradNamiseb/lc0`)

| Backend | Branch | Notes |
| --- | --- | --- |
| **DirectML** | `experiment/qcal-v2-directml` | Requires `dp4a_int8=true` (enables DP4A [INT8 FlashAttention](qcal-v2/INT8_FLASH_ATTENTION.md) automatically on `D=32` transformers; override with `int8_flash_attn=false`, legacy alias `sage_attn=false`); keep `dxcompiler.dll` and `dxil.dll` beside `lc0.exe` |
| **SYCL-INT8** | `experiment/qcal-v2-sycl` | Enables ESIMD DP4A [INT8 FlashAttention](qcal-v2/INT8_FLASH_ATTENTION.md) automatically on `D=32` transformers (override with `int8_flash_attn=false`, legacy alias `sage_attn=false`); pass `max_batch=128` for 2-engine matches on a 2 GB iGPU |
| **BLAS-INT8** | `experiment/qcal-v2-blas` | AVX-512 VNNI or AVX2 CPU |

```powershell
# DirectML
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz --backend=directml --backend-opts='dp4a_int8=true,qcal="qcal-v2/t1_full_dyn_fix.qcal"'

# SYCL-INT8
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz --backend=sycl-int8 --backend-opts='qcal="qcal-v2/t1_full_dyn_fix.qcal"'

# BLAS-INT8
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz --backend=blas --backend-opts='qcal="qcal-v2/t1_full_dyn_fix.qcal"'
```

Startup logs print `Loaded QCALv2 sidecar '...'` (or `QCALv1` on older builds); verify `recipe=` and site count in that line.

## Benchmarks and accuracy

Measured solo on **Intel Core i5-1135G7 (4C/8T, AVX-512 VNNI) + Intel Iris Xe Gen12LP (80 EU)**: warm interleaved ABBA `lc0 benchmark` (`--num-positions=5 --threads=2 --minibatch-size=0`), 300-FEN accuracy vs FP32 (`go nodes 1`), and 100-game FastChess (`UHO_2024_8mvs_+085_+094.epd`, `concurrency=1`).

### Throughput (NPS)

| Backend | Net | FP32 / FP16 | Spatial INT8 | Gain vs FP32/FP16 | Winograd `F(2×2)` INT8 |
| --- | --- | ---: | ---: | ---: | ---: |
| **DirectML** | **T1** (`t1_full_dyn_fix` + [INT8 FlashAttn](qcal-v2/INT8_FLASH_ATTENTION.md)) | 223 | **1,121** *(665 w/o INT8 Flash)* | +403% | — |
| **DirectML** | **T79** (`t79_p2_dyn_fix` / `t79_wino_f2_dyn`) | 386 | **1,368** | +254% | 292 |
| **DirectML** | **T74** (`t74_p2_dyn_fix` / `t74_wino_f2_dyn`) | 1,605 | **3,870** | +141% | 892 |
| **SYCL-INT8** | **T1** (`t1_full_dyn_fix` + [INT8 FlashAttn](qcal-v2/INT8_FLASH_ATTENTION.md)) | 362 | **778** *(620 w/o INT8 Flash)* | +115% | — |
| **SYCL-INT8** | **T79** (`t79_p2_dyn_fix` / `t79_wino_f2_dyn`) | 1,012 | **2,114** | +109% | 870 *(vs 1,013 spatial)* |
| **SYCL-INT8** | **T74** (`t74_p2_dyn_fix` / `t74_wino_f2_dyn`) | 1,978 | **3,628** | +83% | 2,194 |
| **BLAS-INT8** | **T1** (`t1_full_dyn_fix`) | 86.5 | **330.5** | +282% | — |
| **BLAS-INT8** | **T79** (`t79_p2_dyn_fix` / `t79_wino_f2_dyn`) | 109 | **448.0** | +311% | 235 |
| **BLAS-INT8** | **T74** (`t74_p2_dyn_fix` / `t74_wino_f2_dyn`) | 446 | **1,902–2,003** | +326% | 955 |

Spatial INT8 is currently the fastest path on all three backends. Winograd `F(2×2)` reduces quantization error by 26–41% vs spatial INT8 and beats FP32 on SYCL and BLAS, but trails spatial INT8 in throughput due to per-point transform/dispatch overhead.

### Accuracy vs FP32 (300 FENs: `top-1` / `mean |dV|` / `KL`)

| Backend | Net | Spatial INT8 | Winograd `F(2×2)` INT8 |
| --- | --- | --- | --- |
| **DirectML** | **T1** (`111/111` + INT8 FlashAttn) | 93.7% / 0.0170 / 0.0040 | — |
| **DirectML** | **T79** | 93.7% / 0.0087 / 0.0015 | **97.7% / 0.0062 / 0.0006** |
| **DirectML** | **T74** | 94.7% / 0.0103 / 0.0019 | **98.3% / 0.0077 / 0.0007** |
| **SYCL-INT8** | **T1** (`111/111` + INT8 FlashAttn) | 90.7% / 0.0172 / 0.0042 | — |
| **SYCL-INT8** | **T79** | 95.0% / 0.0093 / 0.0015 | **96.7% / 0.0060 / 0.0005** |
| **SYCL-INT8** | **T74** | 95.0% / 0.0115 / 0.0021 | **97.7% / 0.0074 / 0.0007** |
| **BLAS-INT8** | **T1** (`111/111`) | 90.3% / 0.0164 / 0.0039 | — |
| **BLAS-INT8** | **T79** | 95.0% / 0.0086 / 0.0015 | **96.3% / 0.0060** |
| **BLAS-INT8** | **T74** | 96.3% / 0.0118 / 0.0021 | **97.0% / 0.0075** |

### Playing strength (100-game FastChess)

- **DirectML `t1_full_dyn_fix` + INT8 FlashAttention vs `t1_full_dyn_fix` base** (`Threads=1`, `MinibatchSize=16`):
  - `30+0.5`: **`+111.37 ± 35.31` Elo** (`LOS 100.00%`, `37W-6L-57D`, `632` vs `410` median nps)
  - `400 nodes`: **`+13.90 ± 40.93` Elo** (`26W-22L-52D`, zero Elo cost at equal nodes)
- **SYCL-INT8 `t1_full_dyn_fix` + ESIMD INT8 FlashAttention vs `t1_full_dyn_fix` base** (`max_batch=128`, `Threads=1`, `MinibatchSize=16`):
  - `30+0.5`: **`+17.39 ± 33.90` Elo** (`LOS 84.38%`, `22W-17L-61D`, `559` vs `519` median nps)
- **`t1_full_dyn_fix` (`111/111`) vs `t1_p1_dyn_final` (`100/111`):**
  - DirectML `30+0.5`: `+10.43 ± 35.42` Elo (24W-21L-55D); `400 nodes`: `-13.90 ± 36.01` Elo (22W-26L-52D)
  - SYCL-INT8 `30+0.5` (`max_batch=128`): `-3.47 ± 35.50` Elo (19W-20L-61D)
  - BLAS-INT8 `30+0.5`: `+13.90 ± 37.30` Elo (19W-15L-66D)
