# QCAL Sidecar Binary Format (`QCALv1` / `QCALv2`)

This document specifies the `.qcal` binary format parsed by `src/neural/qcal_loader.cc` in `lc0` and how to inspect `.qcal` files with [`qcal_inspect.py`](qcal_inspect.py).

## 1. File layout

A `.qcal` file has two parts separated by a `---` line and 8-byte zero alignment padding:

```text
+---------------------------------------------------------------+
| ASCII header:                                                 |
|   QCALv2                                                      |
|   format_version=2                                            |
|   key=value                                                   |
|   ...                                                         |
|   ---                                                         |
+---------------------------------------------------------------+
| 0..7 zero padding bytes so payload starts at 8-byte boundary  |
+---------------------------------------------------------------+
| Binary TLV payload (length = payload_bytes)                   |
|   Section 0: [16-byte header][byte_len bytes][0..7 zero pad]  |
|   Section 1: [16-byte header][byte_len bytes][0..7 zero pad]  |
|   ...                                                         |
+---------------------------------------------------------------+
```

All binary integers and IEEE-754 floats are **little-endian**. `payload_crc32` covers the entire binary TLV payload from the aligned payload start to EOF (IEEE 802.3 CRC-32, identical to Python `zlib.crc32`). Any non-zero padding byte or unconsumed trailing byte is rejected by `qcal_loader`.

## 2. ASCII header fields

Line 1 is the magic banner (`QCALv1` or `QCALv2`), followed by `key=value` lines until `---`. Unknown keys are ignored for forward compatibility.

| Key | Type | Meaning |
| --- | --- | --- |
| `format_version` | uint32 | Must be `1` for `QCALv1` or `2` for `QCALv2`. |
| `source_proto_sha256` | 64-hex | SHA-256 of the **uncompressed** protobuf inside the source FP32 `.pb.gz`. Checked strictly on load. |
| `source_file_sha256` | 64-hex (opt.) | SHA-256 of the compressed `.pb.gz` file on disk. |
| `arch` | string | `"transformer"` or `"resnet"`. |
| `recipe_id` | string | Calibration recipe identifier (logged at `lc0` startup). |
| `tiers_mask` | uint32 | Bitmask of active calibration tiers (table below). |
| `site_count` | uint32 | Number of quantized sites described by the sidecar. |
| `section_count` | uint32 | Exact number of TLV sections in the binary payload. |
| `payload_bytes` | uint32 | Exact byte length of the binary TLV payload. |
| `payload_crc32` | 8-hex | IEEE 802.3 CRC-32 of the binary TLV payload. |
| `calib_summary` | string (opt.) | Free-form calibration summary (e.g. validation/test loss). |

### `tiers_mask` bits

| Bit | Constant | Meaning |
| --- | --- | --- |
| `0x01` | `TIER1_W8A8` | Base W8A8 per-channel INT8 weight + activation calibration + FBC bias deltas. |
| `0x10` | `FULL_INT8_SITES` | Full-network QCALv2 sites (Smolgen, input embedding/conv, policy/value/MLH heads, dynamic activations). |
| `0x20` | `HEAD_REFIT` | Includes `TAG_HEAD_REFIT` / `TAG_LOGIT_CALIB` sections. |
| `0x40` | `OPTIMAL_ROUNDING` | Includes 1-bit `TAG_W_ROUND_BITS` weight rounding decisions. |
| `0x80` | `WINOGRAD_F2` | Includes Winograd `F(2×2, 3×3)` per-(point, `C_out`) scales (`FLAG_WINOGRAD_F2`). |

## 3. TLV section header (16 bytes)

Every section begins with a 16-byte little-endian header (`struct.unpack("<HBBHHII", ...)`):

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| `0` | 2 | `uint16` | `tag` | Payload type (`QcalTag`, table below). |
| `2` | 1 | `uint8` | `site_kind` | Logical network site (`Int8Site::Kind`, table below). |
| `3` | 1 | `uint8` | `sub_op` | Sub-operator selector within a site (e.g. `1=Q, 2=K, 3=V`). |
| `4` | 2 | `uint16` | `block_idx` | Encoder/residual block index (`0`-based), or `0xFFFF` (`65535`) for shared global weights (`smolgen_w`). |
| `6` | 2 | `uint16` | `flags` | Per-section bitflags (table below). |
| `8` | 4 | `uint32` | `elem_count` | Logical element count in the payload. |
| `12` | 4 | `uint32` | `byte_len` | Raw payload byte length (followed by `0..7` zero pad bytes to 8-byte alignment). |

Uniqueness key: `(tag, site_kind, sub_op, block_idx)` must be unique within a file.

### Per-section `flags` bits

| Bit | Constant | Meaning |
| --- | --- | --- |
| `0x0001` | `FLAG_DYNAMIC_ACT` | Site uses dynamic per-row/per-tile symmetric `int8` activations at runtime (omits `TAG_ACT_PARAMS`). |
| `0x0002` | `FLAG_SQ109` | Input channel 109 (rule50 plane) weight column is pre-scaled `×100` before quantization; runtime divides plane 109 by `100`. |
| `0x0004` | `FLAG_LN_SMOOTH` | `TAG_SMOOTH_S` applies to LayerNorm gamma/beta + downstream Smolgen weights. |
| `0x0008` | `FLAG_WINOGRAD_F2` | `TAG_W_SCALES` stores `16 × C_out` per-(Winograd point, output channel) scales; `qcal_loader` computes `U = G W G^T` in `double` and quantizes `U` at load time while keeping FP32 spatial `conv.weights` intact as fallback. |

## 4. Section tags and binary payloads

| Tag | Name | Binary payload (`byte_len`) | Meaning & formulas |
| --- | --- | --- | --- |
| `0x0001` | `TAG_ACT_PARAMS` | `12 B`: `<ffB3x>` (`r`, `m`, `act_zp`, 3 pad); `elem_count = 1` | Static `uint8` activation quantizer: `a_scale = 1 / r`, `m = (128 - act_zp) * a_scale`. Loader enforces `|128 - m * r - act_zp| <= 1e-3`. |
| `0x0002` | `TAG_W_SCALES` | `4 * elem_count B`: `float32[elem_count]` | Positive per-output-channel weight scales (`w_q = clamp(nearbyint(w / s), -127, 127)`). With `FLAG_WINOGRAD_F2`, layout is `[16, C_out]` row-major. |
| `0x0003` | `TAG_BIAS_DELTA` | `4 * elem_count B`: `float32[elem_count]` | Additive FP32 bias correction (FBC) added to the BN-folded layer bias at load time. |
| `0x0004` | `TAG_SMOOTH_S` | `4 * elem_count B`: `float32[elem_count]` | SmoothQuant per-channel scale vector `s`: FFN (`kind=4, sub=0, flags=0`), Smolgen LN1 (`kind=10, sub=1, flags=0x0004`), or Smolgen LN2 (`kind=11, sub=2, flags=0x0004`). |
| `0x0005` | `TAG_TIE_FIX` | `8 * elem_count B`: `<Ib3x>` (`flat_idx`, `int8 delta`, 3 pad) | Per-weight `±1` rounding tie-break adjustment applied after `nearbyint`. |
| `0x0006` | `TAG_W_ROUND_BITS` | `ceil(elem_count / 8) B`: packed LSB-first bits | Optimal 1-bit rounding choice per weight (`0 = floor`, `1 = ceil`). |
| `0x0040` | `TAG_HEAD_REFIT` | `4 * elem_count B`: `float32[elem_count]` | Optional FP32-teacher ridge head refit (`kind=0, block=0`; `sub=0` value, `sub=1` MLH). |
| `0x0041` | `TAG_LOGIT_CALIB` | `8 B`: `<ff>` (`a`, `b`); `elem_count = 1` | Optional affine policy logit calibration `logits' = a * logits + b` (`kind=0, sub=0, block=0`). |

*(Reserved tags for future tiers: `0x0010 TAG_ACT_LUT256`, `0x0020 TAG_OUTLIER_IDX`, `0x0030 TAG_W4_CODEBOOK`, `0x0031 TAG_W4_PACKED`.)*

## 5. `site_kind` and `sub_op` mapping

| `site_kind` | Name | `sub_op` / target layer |
| ---: | --- | --- |
| `0` | `GLOBAL` | `HEAD_REFIT` (`0=value`, `1=mlh`), `LOGIT_CALIB` (`0`) |
| `1` | `ATTN_IN` | `0=shared ACT`, `1=mha.q_w`, `2=mha.k_w`, `3=mha.v_w` |
| `2` | `ATTN_OUT` | `0=mha.dense_w` |
| `3` | `FFN_IN` | `0=ffn.dense1_w` |
| `4` | `FFN_MID` | `0=ffn.dense2_w` (also `TAG_SMOOTH_S` for FFN SmoothQuant) |
| `5` | `RESIDUAL_CONV1` | `0=residual[blk].conv1` |
| `6` | `RESIDUAL_CONV2` | `0=residual[blk].conv2` |
| `7` | `INPUT_CONV` | `0=input` conv (`FLAG_SQ109` on ResNet) |
| `8` | `SMOLGEN_COMPRESS` | `0=encoder[blk].mha.smolgen.compress` |
| `9` | `SMOLGEN_DENSE1` | `0=encoder[blk].mha.smolgen.dense1_w` |
| `10` | `SMOLGEN_DENSE2` | `0=smolgen.dense2_w`, `1=LN1 TAG_SMOOTH_S` |
| `11` | `SMOLGEN_GLOBAL` | `0=shared smolgen_w` (`block_idx=0xFFFF`), `2=LN2 TAG_SMOOTH_S` (per-encoder `blk`) |
| `12` | `POLICY_CONV1` | `0=policy1` conv |
| `13` | `POLICY_CONV2` | `0=policy` conv |
| `14` | `ATTN_POL_EMB` | `0=ip_pol_w` |
| `15` | `ATTN_POL_QK` | `0=shared Q/K ACT`, `1=ip2_pol_w` (Q), `2=ip3_pol_w` (K), `3=ip4_pol_w` (promotion) |
| `16` | `IP_EMB` | `0=ip_emb_w` (`FLAG_SQ109` on Transformer) |
| `19` | `VALUE_HEAD` | Transformer: `0=ip_val_w`, `1=ip1_val_w`, `2=ip2_val_w`. ResNet: `0=value` conv, `1=ip1_val_w`. |
| `20` | `MLH_HEAD` | Transformer: `0=ip_mov_w`, `1=ip1_mov_w`, `2=ip2_mov_w`. ResNet: `0=moves_left` conv, `1=ip1_mov_w`. |

## 6. Inspecting `.qcal` files with `qcal_inspect.py`

[`qcal_inspect.py`](qcal_inspect.py) uses only the Python 3 standard library (no `numpy` or `onnx` required). Full example output for all six sidecars is included in [`EXAMPLE_INSPECT_OUTPUT.txt`](EXAMPLE_INSPECT_OUTPUT.txt).

```powershell
# Header metadata, tier flags, CRC-32 check, and byte breakdown by tag
python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal

# Per-site table (scales, FBC bias deltas, static vs dynamic flags)
python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --sites

# Full TLV section dump
python qcal-v2/qcal_inspect.py qcal-v2/t74_wino_f2_dyn.qcal --sections

# Print decoded numeric values (filtered by block/tag/kind)
python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --values --block 0 --tag W_SCALES --limit 8

# Verify that a source FP32 .pb.gz net matches this sidecar's SHA-256 hashes
python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --verify-net t1-256x10-distilled-swa-2432500.pb.gz

# Machine-readable JSON output
python qcal-v2/qcal_inspect.py qcal-v2/t79_p2_dyn_fix.qcal --json
```
