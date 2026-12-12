# QCALv2 experimental sidecars

Experimental INT8 calibration sidecars for lc0. FP32 nets are NOT included;
pair each `.qcal` with the unmodified FP32 `.pb.gz` of the same net
(`source_proto_sha256` in each file header identifies it).
See `SHA256SUMS` for file hashes.

| file | bytes | contents | gate |
|---|---|---|---|
| `t1_p1_dyn_final.qcal` | 452,608 | T1 trunk + 40 dynamic-row Smolgen sites, biasless kinds 8/11 (no `TAG_BIAS_DELTA`) | Wave 2: test 0.019395 vs Tier-1 0.020786 (-6.7%) |
| `t1_full_dyn_fix.qcal` | 629,200 | T1 full 111/111: trunk + dynamic Smolgen + dynamic attention policy + static value/MLF/ip_emb | Wave 3: test 0.02091 (+0.59% vs Tier-1) |
| `t79_p2_dyn_fix.qcal` | 53,064 | T79 trunk + dynamic-row attention policy | Wave 2: test +0.88% vs Tier-1 |
| `t74_p2_dyn_fix.qcal` | 23,848 | T74 trunk + dynamic-pos conv policy | Wave 2: test +1.8% vs Tier-1 |
| `t74_wino_f2_dyn.qcal` | 175,240 | T74 residual-trunk F(2x2) per-point dynamic INT16 scales + FBC | Stage 6A: test -25.8% vs Tier-1 |
| `t79_wino_f2_dyn.qcal` | 393,344 | T79 residual-trunk F(2x2) per-point dynamic INT16 scales + FBC | Stage 6A: test -41.2% vs Tier-1 |

Wire format: `QCALv2`, `format_version=2` (see `qcal_loader.{h,cc}` on the
`experiment/qcal-v2-*` branches of `ContradNamiseb/lc0`). T1/attention-policy
sidecars use dynamic per-row activation (`QCAL_FLAG_DYNAMIC_ACT`); Winograd
sidecars carry per-frequency-point scales. All files verified bit-exact
against the Python emitters (0 INT8 diffs) before commit.
