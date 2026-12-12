# QCALv2 experimental sidecars

Experimental INT8 calibration sidecars for `lc0`. Unmodified FP32 `.pb.gz` nets
are **not** included; pair each `.qcal` file with the unmodified upstream FP32
`.pb.gz` of the same net (`source_file_sha256` and `source_proto_sha256` in each
file header identify it). See [`../README.md`](../README.md) for full setup,
auto-loading rules, backend flags, and benchmark tables, and
[`SHA256SUMS`](SHA256SUMS) for sidecar hashes.

| Sidecar file | Bytes | Pair with unmodified FP32 net | Contents | Calibration gate (locked `X_test`) |
| --- | ---: | --- | --- | --- |
| `t1_full_dyn_fix.qcal` | 629,200 | `t1-256x10-distilled-swa-2432500.pb.gz` | T1 full 111/111: trunk + 40 dynamic-row Smolgen + dynamic attention policy + static `ip_emb` (SQ109), value, and MLH | Wave 3: test `0.02091` (`+0.59%` vs Tier-1) |
| `t1_p1_dyn_final.qcal` | 452,608 | `t1-256x10-distilled-swa-2432500.pb.gz` | T1 100/111: trunk + 40 dynamic-row Smolgen, biasless kinds 8/11 (no `TAG_BIAS_DELTA`) | Wave 2: test `0.01913` (`-8.0%` vs Tier-1 `0.02079`) |
| `t79_p2_dyn_fix.qcal` | 53,064 | `791556.pb.gz` | T79 33 sites: spatial trunk + 3 dynamic-row attention policy GEMMs | Wave 2: test `+0.88%` vs Tier-1 |
| `t74_p2_dyn_fix.qcal` | 23,848 | `744021.pb.gz` | T74 22 sites: spatial trunk + 2 dynamic-pos conv policy layers | Wave 2: test `+1.8%` vs Tier-1 |
| `t74_wino_f2_dyn.qcal` | 175,240 | `744021.pb.gz` | T74 20 residual trunk convs: Winograd `F(2×2, 3×3)` per-(point, `C_out`) FP32 weight scales + FBC biases (load-time `U = G W G^T` INT8 + dynamic per-point-per-tile acts) | Stage 6A: test `-25.8%` vs Tier-1 (`98.3%` top-1 live) |
| `t79_wino_f2_dyn.qcal` | 393,344 | `791556.pb.gz` | T79 30 residual trunk convs: Winograd `F(2×2, 3×3)` per-(point, `C_out`) FP32 weight scales + FBC biases (load-time `U = G W G^T` INT8 + dynamic per-point-per-tile acts) | Stage 6A: test `-41.2%` vs Tier-1 (`97.7%` top-1 live) |

Wire format: `QCALv2`, `format_version=2` (see `src/neural/qcal_loader.{h,cc}`
on the `experiment/qcal-v2-{directml,sycl,blas}` branches of
`ContradNamiseb/lc0`). All files are verified bit-exact against the Python
emitters (`0` INT8 diffs).
