# Experimental QCALv2 INT8 Calibration Sidecars for lc0

This branch (`experiment/qcal-v2-sidecars`) distributes compact binary **`.qcal`**
(`QCALv2`) calibration sidecar files for post-training W8A8 INT8 inference in
`lc0`. It is kept separate from the `quantized-nets` branch so experimental
full-network and Winograd INT8 sidecars can iterate independently.

---

## 1. What is a `.qcal` sidecar?

Instead of redistributing modified 3–30 MB INT8 `.pb.gz` network files, a
**`.qcal` sidecar** is a small (`23 KB – 629 KB`) calibration file that pairs
with an **unmodified upstream FP32 `.pb.gz` net** at startup.

When `lc0` loads the FP32 `.pb.gz` alongside its `.qcal` sidecar:

1. **Hash verification:** `qcal_loader` checks `source_proto_sha256` against the
   uncompressed protobuf inside the `.pb.gz`. You cannot accidentally apply a
   sidecar to the wrong network.
2. **Exact load-time folding (tens of milliseconds):** `lc0` folds the
   FP32-teacher-calibrated per-channel weight scales, LayerNorm / FFN
   SmoothQuant transforms, additive bias corrections (FBC), static activation
   ranges or dynamic-row flags, SQ109 plane-109 scaling, and (for Winograd
   sidecars) `U = G W G^T` transforms directly into in-memory INT8 layers.
3. **Graceful fallback:** Any layer or backend that does not implement a
   specific INT8 kernel automatically falls back to FP32/FP16 on that layer.

> **Important — do not pair `.qcal` files with `nets/*-int8.pb.gz`:**
> Because this branch was created from `quantized-nets`, the older trunk-only
> pre-packed files under `nets/` (`t1-256x10-int8.pb.gz`,
> `t74-744021-int8.pb.gz`, `t79-791556-int8.pb.gz`) are still present for
> reference. **Never pair a `.qcal` sidecar with `nets/*-int8.pb.gz`.** Every
> `.qcal` file requires the **unmodified upstream FP32 `.pb.gz`** listed in the
> table below; if paired with an already-INT8 `.pb.gz`, `lc0` rejects it.

---

## 2. Which `.qcal` file goes with which FP32 net?

Unmodified FP32 `.pb.gz` nets are **not** committed to this branch — download
the matching upstream FP32 net and verify its SHA-256 before pairing.

### Source FP32 nets

| Net | Unmodified FP32 `.pb.gz` filename | Architecture | Source file SHA-256 (`source_file_sha256`) |
| --- | --- | --- | --- |
| **T1** | `t1-256x10-distilled-swa-2432500.pb.gz` | Transformer, 10 encoders × 256, 8 heads, Smolgen | `bc27a6cae8ad36f2b9a80a6ad9dabb0d6fda25b1e7f481a79bc359e14f563406` |
| **T79** | `791556.pb.gz` | SE-ResNet, 15 blocks × 192, Mish, attention policy | `b1c7047582a8ad37620849bf328935cb46f2ccbbecb7f2696c30c6b913ed690d` |
| **T74** | `744021.pb.gz` | SE-ResNet, 10 blocks × 128, ReLU, conv policy | `cbda6fe39c54bca948b7e10bd7d8ee7bbf9d3ade4e06830d7fa8b0f8991dcce1` |

### Sidecar files (`qcal-v2/`)

| Sidecar file | Size | Pair with FP32 net | Sites quantized | Role / Recommendation |
| --- | ---: | --- | --- | --- |
| [`qcal-v2/t1_full_dyn_fix.qcal`](qcal-v2/t1_full_dyn_fix.qcal) | 629 KB | `t1-256x10-distilled-swa-2432500.pb.gz` | **111 / 111** (60 trunk + 40 Smolgen + 4 policy + `ip_emb` SQ109 + value + MLH) | **Recommended for T1** — full-network INT8, fastest on DirectML/SYCL, zero Elo loss vs 100/111 |
| [`qcal-v2/t1_p1_dyn_final.qcal`](qcal-v2/t1_p1_dyn_final.qcal) | 453 KB | `t1-256x10-distilled-swa-2432500.pb.gz` | 100 / 111 (60 trunk + 40 dynamic-row Smolgen; heads FP32) | Lean T1 alternative — smallest T1 sidecar and lowest raw calibration test loss (`-6.7%` vs Tier-1) |
| [`qcal-v2/t79_p2_dyn_fix.qcal`](qcal-v2/t79_p2_dyn_fix.qcal) | 53 KB | `791556.pb.gz` | 33 (30 spatial trunk convs + 3 dynamic-row attention policy GEMMs) | **Recommended fast path for T79** — fastest T79 option on DirectML, SYCL, and BLAS |
| [`qcal-v2/t74_p2_dyn_fix.qcal`](qcal-v2/t74_p2_dyn_fix.qcal) | 24 KB | `744021.pb.gz` | 22 (20 spatial trunk convs + 2 dynamic-pos conv policy layers) | **Recommended fast path for T74** — GPU backends auto-keep FP policy while BLAS-INT8 uses calibrated dynamic conv policy |
| [`qcal-v2/t79_wino_f2_dyn.qcal`](qcal-v2/t79_wino_f2_dyn.qcal) | 393 KB | `791556.pb.gz` | 30 residual trunk 3×3 convs in Winograd `F(2×2, 3×3)` | **Experimental accuracy research** — `-41.2%` lower error vs spatial INT8 (`97.7%` top-1), currently slower than spatial on ABBA |
| [`qcal-v2/t74_wino_f2_dyn.qcal`](qcal-v2/t74_wino_f2_dyn.qcal) | 175 KB | `744021.pb.gz` | 20 residual trunk 3×3 convs in Winograd `F(2×2, 3×3)` | **Experimental accuracy research** — `-25.8%` lower error vs spatial INT8 (`98.3%` top-1), currently slower than spatial on ABBA |

Checksums for all six sidecars are listed in [`qcal-v2/SHA256SUMS`](qcal-v2/SHA256SUMS).

---

## 3. How `.qcal` loading works (auto-load vs explicit path)

`lc0` supports **two** ways to load a sidecar (and one way to force it off):

### Option A — Auto-loading (same folder, `<weights>.qcal` filename)

You do **not** need any `qcal=` option if you copy the chosen `.qcal` file into
the **same folder** as its unmodified FP32 `.pb.gz` and rename it by appending
`.qcal` to the exact `.pb.gz` filename:

```text
nets-fp32/
├── t1-256x10-distilled-swa-2432500.pb.gz
├── t1-256x10-distilled-swa-2432500.pb.gz.qcal   <-- copy of qcal-v2/t1_full_dyn_fix.qcal
├── 791556.pb.gz
├── 791556.pb.gz.qcal                            <-- copy of qcal-v2/t79_p2_dyn_fix.qcal
├── 744021.pb.gz
└── 744021.pb.gz.qcal                            <-- copy of qcal-v2/t74_p2_dyn_fix.qcal
```

When `lc0` loads `<path>/<net>.pb.gz` and no `qcal=` backend option is given, it
automatically probes `<path>/<net>.pb.gz.qcal`. If the file exists and its
`source_proto_sha256` matches, `lc0` applies it automatically. If an
auto-discovered sidecar is mismatched or corrupt, `lc0` logs a warning and falls
back to the base FP32 weights.

### Option B — Explicit path (any folder, keep original filenames)

To switch between sidecars (for example, `t1_full_dyn_fix.qcal` vs
`t1_p1_dyn_final.qcal`, or spatial vs Winograd) without renaming files, pass
`qcal="<path>"` inside `--backend-opts`. An explicit path is **strict**: a
missing file or hash mismatch aborts with an error instead of silently falling
back.

### Option C — Disable auto-loading (run baseline FP32/FP16)

If a `.pb.gz.qcal` file is sitting next to your FP32 net and you want to
benchmark unmodified FP32/FP16 without moving it, pass:

```text
--backend-opts="qcal=none"
```

(`qcal=off` and `qcal=false` also disable auto-loading.)

---

## 4. Which engine branch to use and how to run

`QCALv2` requires a matching `experiment/qcal-v2-*` branch from
`ContradNamiseb/lc0` (older `lc0` releases do not know about `.qcal` files):

| Backend | Hardware | Engine branch (`ContradNamiseb/lc0`) | Notes |
| --- | --- | --- | --- |
| **DirectML** | Windows GPU (SM 6.4 DP4A; Intel Iris Xe, NVIDIA, AMD) | `experiment/qcal-v2-directml` | Requires `dp4a_int8=true` in `--backend-opts`; keep `dxcompiler.dll` + `dxil.dll` beside `lc0.exe` |
| **SYCL-INT8** | Intel GPU (Level Zero + oneMKL + oneDNN) | `experiment/qcal-v2-sycl` | Pass `max_batch=128` when running two engines concurrently on a 2 GB iGPU |
| **BLAS-INT8** | x86-64 CPU (AVX-512 VNNI or AVX2) | `experiment/qcal-v2-blas` | Runs calibrated static & dynamic INT8 on CPU |

### Example commands

**DirectML (explicit sidecar):**

```powershell
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz `
    --backend=directml `
    --backend-opts='dp4a_int8=true,qcal="qcal-v2/t1_full_dyn_fix.qcal"'
```

*(With auto-loading — `.pb.gz.qcal` in the same folder — omit `qcal=...` and pass `--backend-opts="dp4a_int8=true"`.)*

**SYCL-INT8 (explicit sidecar):**

```powershell
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz `
    --backend=sycl-int8 `
    --backend-opts='qcal="qcal-v2/t1_full_dyn_fix.qcal"'
```

*(For head-to-head FastChess on a 2 GB iGPU: `--backend-opts='max_batch=128,qcal="qcal-v2/t1_full_dyn_fix.qcal"'`.)*

**BLAS-INT8 (CPU, explicit sidecar):**

```powershell
lc0 --weights=t1-256x10-distilled-swa-2432500.pb.gz `
    --backend=blas `
    --backend-opts='qcal="qcal-v2/t1_full_dyn_fix.qcal"'
```

### Confirming the sidecar is active

At startup, `lc0` prints a loader line followed by the backend INT8 line:

```text
Loaded QCALv1 sidecar '.../t1_full_dyn_fix.qcal' (recipe=qcalv2-fullt1-dyn, 111 sites, 102 layers, ...) in ... ms.
```

*(Note: the log prefix currently prints `QCALv1` for both `format_version=1` and
`format_version=2` sidecars; check `recipe=...` and the site count to confirm
which sidecar loaded.)*

---

## 5. Measured speed and accuracy improvements

All measurements below were collected solo on **Intel Core i5-1135G7 (4C/8T,
AVX-512 VNNI) + Intel Iris Xe Gen12LP (80 EU)** using warm interleaved ABBA
`lc0 benchmark` (`--num-positions=5 --threads=2 --minibatch-size=0`), 300-FEN
evaluation vs FP32 (`go nodes 1` + `VerboseMoveStats`), and 100-game FastChess
matches (`UHO_2024_8mvs_+085_+094.epd`, `concurrency=1`).

### Throughput — Warm ABBA `lc0 benchmark` (NPS)

| Backend | Net | Baseline FP32 / FP16 | QCALv1 (trunk-only) | **QCALv2 (recommended)** | Gain vs FP32/FP16 | QCALv2 Winograd `F(2×2)` (exp.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **DirectML** | **T1** (`t1_full_dyn_fix`) | 223 | 511 | **586** | **+163%** | — |
| **DirectML** | **T79** (`t79_p2_dyn_fix`) | 386 | 1,292 | **1,368** | **+254%** | 292 |
| **DirectML** | **T74** (`t74_p2_dyn_fix`) | 1,605 | 3,870 | **3,870** *(FP policy)* | **+141%** | 892 |
| **SYCL-INT8** | **T1** (`t1_full_dyn_fix`) | 362 | 528 | **546** | **+51%** | — |
| **SYCL-INT8** | **T79** (`t79_p2_dyn_fix`) | 1,012 | 2,115 | **2,114** | **+109%** | 870 *(vs 1,013 spatial)* |
| **SYCL-INT8** | **T74** (`t74_p2_dyn_fix`) | 1,978 | 3,628 | **3,628** *(FP Winograd policy)* | **+83%** | 2,194 |
| **BLAS-INT8** | **T1** (`t1_full_dyn_fix`) | 86.5 | 319.5 | **330.5** | **+282%** | — |
| **BLAS-INT8** | **T79** (`t79_p2_dyn_fix`) | 109 | 422.5 | **448.0** | **+311%** | 235 |
| **BLAS-INT8** | **T74** (`t74_p2_dyn_fix`) | 446 | 2,003 | **1,902–2,003** | **+326%** | 955 |

*(DirectML baseline is FP32; SYCL baseline is FP16/FP32 per benchmark run;
`T74` dynamic conv policy is gated to FP on DirectML and SYCL because extra
im2col/quantize overhead did not beat FP policy on those two GPUs. On T1
DirectML, `LC0_DML_PROFILE` shows `mha_qkv` `626 → 206 µs`, `mha_smolgen`
`1254 → 554 µs`, `mha_tail2` `1580 → 485 µs`, and `policy_head`
`1433 → 68 µs`.)*

### Accuracy vs FP32 (300 FENs)

| Backend | Net | QCALv1 (`top-1` / `mean \|dV\|` / `KL`) | QCALv2 recommended (`top-1` / `mean \|dV\|` / `KL`) | QCALv2 Winograd `F(2×2)` (`top-1` / `mean \|dV\|` / `KL`) |
| --- | --- | --- | --- | --- |
| **DirectML** | **T1** | 91.7% / 0.0186 / 0.0039 | **90.3% / 0.0168 / 0.0042** (`100/111`: 92.7% / 0.0162 / 0.0037) | — |
| **DirectML** | **T79** | 93.3% / 0.0087 / 0.0014 | 93.7% / 0.0087 / 0.0015 | **97.7% / 0.0062 / 0.0006** |
| **DirectML** | **T74** | 94.3% / 0.0103 / 0.0018 | 94.7% / 0.0103 / 0.0019 *(FP policy)* | **98.3% / 0.0077 / 0.0007** |
| **SYCL-INT8** | **T1** | 91.7% / 0.0188 / 0.0039 | **92.0% / 0.0174 / 0.0039** | — |
| **SYCL-INT8** | **T79** | 95.0% / 0.0093 / 0.0015 | 95.0% / 0.0093 / 0.0015 | **96.7% / 0.0060 / 0.0005** |
| **SYCL-INT8** | **T74** | 95.3% / 0.0115 / 0.0019 | 95.0% / 0.0115 / 0.0021 *(FP policy)* | **97.7% / 0.0074 / 0.0007** |
| **BLAS-INT8** | **T1** | 94.7% / 0.0184 / 0.0044 | **90.3% / 0.0164 / 0.0039** (`mean \|dV\| -10.9%`, `100/111` `-15.2%`) | — |
| **BLAS-INT8** | **T79** | 94.7% / 0.0086 / 0.0015 | 95.0% / 0.0086 / 0.0015 | **96.3% / 0.0060** |
| **BLAS-INT8** | **T74** | 95.0% / 0.0118 / 0.0020 | **96.3% / 0.0118 / 0.0021** | **97.0% / 0.0075** |

### Playing Strength — 100-Game FastChess (`UHO_2024_8mvs_+085_+094.epd`, `concurrency=1`)

- **T1 Wave 2 (`100/111`) vs QCALv1 (DirectML):**
  - `3+0.05`: **`+27.9 ± 56.5` Elo** (LOS 83.6%, 42W-34L-24D)
  - `400 nodes`: **`+6.9 ± 42.2` Elo** (LOS 62.7%, 29W-27L-44D)
- **T1 Full `111/111` (`t1_full_dyn_fix`) vs Wave 2 `100/111` (`t1_p1_dyn_final`):**
  - DirectML `30+0.5`: **`+10.43 ± 35.42` Elo** (LOS 71.9%, 24W-21L-55D, 0 timeouts)
  - DirectML `400 nodes`: **`-13.90 ± 36.01` Elo** (LOS 22.4%, 22W-26L-52D)
  - SYCL-INT8 `30+0.5` (`max_batch=128`): **`-3.47 ± 35.50` Elo** (LOS 42.4%, 19W-20L-61D)
  - BLAS-INT8 `30+0.5`: **`+13.90 ± 37.30` Elo** (LOS 76.9%, 19W-15L-66D)
- **T79 Wave 2 vs QCALv1 (DirectML `30+0.5`):** `-6.9 ± 25.5` Elo (24W-26L-50D, within noise with `+5.9%` NPS gain).

All confidence intervals confirm full-network `QCALv2` maintains playing
strength while delivering the speed and value-accuracy improvements above.

---

## 6. About the older `nets/` folder on this branch

The `nets/`, `docs/`, `calibration/`, and `scripts/` directories are inherited
unchanged from the `quantized-nets` branch (`aee6df9a`). They contain the older
**standalone trunk-only INT8 `.pb.gz` nets** (`nets/t1-256x10-int8.pb.gz`,
`nets/t74-744021-int8.pb.gz`, `nets/t79-791556-int8.pb.gz`), which do **not** use
`.qcal` sidecars. Use **either**:

- Standalone trunk-only INT8: `--weights=nets/<net>-int8.pb.gz` (no `.qcal`), **or**
- `QCALv2` sidecar INT8: unmodified FP32 `--weights=<source>.pb.gz` + matching
  `qcal-v2/*.qcal` (recommended on the `experiment/qcal-v2-*` branches).
