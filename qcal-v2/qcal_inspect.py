#!/usr/bin/env python3
"""Inspect and validate lc0 QCALv1 / QCALv2 binary calibration sidecars (.qcal).

Zero external dependencies (Python 3.8+ standard library only).

Examples:
  python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal
  python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --sites
  python qcal-v2/qcal_inspect.py qcal-v2/t74_wino_f2_dyn.qcal --sections
  python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --values --block 0 --limit 8
  python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --verify-net t1-256x10-distilled-swa-2432500.pb.gz
  python qcal-v2/qcal_inspect.py qcal-v2/t1_full_dyn_fix.qcal --json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import sys
import zlib
from collections import defaultdict
from pathlib import Path

TAGS = {
    0x0001: "TAG_ACT_PARAMS",
    0x0002: "TAG_W_SCALES",
    0x0003: "TAG_BIAS_DELTA",
    0x0004: "TAG_SMOOTH_S",
    0x0005: "TAG_TIE_FIX",
    0x0006: "TAG_W_ROUND_BITS",
    0x0010: "TAG_ACT_LUT256",
    0x0020: "TAG_OUTLIER_IDX",
    0x0030: "TAG_W4_CODEBOOK",
    0x0031: "TAG_W4_PACKED",
    0x0040: "TAG_HEAD_REFIT",
    0x0041: "TAG_LOGIT_CALIB",
}

TIERS = [
    (0x01, "TIER1_W8A8"),
    (0x10, "FULL_INT8_SITES"),
    (0x20, "HEAD_REFIT"),
    (0x40, "OPTIMAL_ROUNDING"),
    (0x80, "WINOGRAD_F2"),
]

FLAGS = [
    (0x0001, "DYNAMIC_ACT"),
    (0x0002, "SQ109"),
    (0x0004, "LN_SMOOTH"),
    (0x0008, "WINOGRAD_F2"),
]

SITE_KINDS = {
    0: "GLOBAL",
    1: "ATTN_IN",
    2: "ATTN_OUT",
    3: "FFN_IN",
    4: "FFN_MID",
    5: "RESIDUAL_CONV1",
    6: "RESIDUAL_CONV2",
    7: "INPUT_CONV",
    8: "SMOLGEN_COMPRESS",
    9: "SMOLGEN_DENSE1",
    10: "SMOLGEN_DENSE2",
    11: "SMOLGEN_GLOBAL",
    12: "POLICY_CONV1",
    13: "POLICY_CONV2",
    14: "ATTN_POL_EMB",
    15: "ATTN_POL_QK",
    16: "IP_EMB",
    19: "VALUE_HEAD",
    20: "MLH_HEAD",
}

SHARED_BLOCK_IDX = 0xFFFF


def decode_mask(mask: int, table: list[tuple[int, str]]) -> list[str]:
    names = [name for bit, name in table if mask & bit]
    known = 0
    for bit, _ in table:
        known |= bit
    unknown = mask & ~known
    if unknown:
        names.append(f"UNKNOWN(0x{unknown:x})")
    return names


def describe_site(arch: str, kind: int, sub_op: int, block_idx: int) -> str:
    kname = SITE_KINDS.get(kind, f"KIND_{kind}")
    detail = ""
    if kind == 0:
        detail = {0: "global/value", 1: "mlh"}.get(sub_op, f"sub={sub_op}")
    elif kind == 1:
        detail = {0: "shared_act", 1: "q_w", 2: "k_w", 3: "v_w"}.get(sub_op, f"sub={sub_op}")
    elif kind == 2:
        detail = "mha.dense_w"
    elif kind == 3:
        detail = "ffn.dense1_w"
    elif kind == 4:
        detail = "ffn.dense2_w"
    elif kind == 5:
        detail = "res.conv1"
    elif kind == 6:
        detail = "res.conv2"
    elif kind == 7:
        detail = "input_conv"
    elif kind == 8:
        detail = "smolgen.compress"
    elif kind == 9:
        detail = "smolgen.dense1_w"
    elif kind == 10:
        detail = "ln1_smooth" if sub_op == 1 else "smolgen.dense2_w"
    elif kind == 11:
        detail = "ln2_smooth" if sub_op == 2 else "smolgen_w"
    elif kind == 12:
        detail = "policy1.conv"
    elif kind == 13:
        detail = "policy.conv"
    elif kind == 14:
        detail = "ip_pol_w"
    elif kind == 15:
        detail = {0: "shared_qk_act", 1: "ip2_pol_w(Q)", 2: "ip3_pol_w(K)", 3: "ip4_pol_w(promo)"}.get(
            sub_op, f"sub={sub_op}"
        )
    elif kind == 16:
        detail = "ip_emb_w"
    elif kind == 19:
        if arch == "transformer":
            detail = {0: "ip_val_w", 1: "ip1_val_w", 2: "ip2_val_w"}.get(sub_op, f"sub={sub_op}")
        else:
            detail = {0: "value.conv", 1: "ip1_val_w"}.get(sub_op, f"sub={sub_op}")
    elif kind == 20:
        if arch == "transformer":
            detail = {0: "ip_mov_w", 1: "ip1_mov_w", 2: "ip2_mov_w"}.get(sub_op, f"sub={sub_op}")
        else:
            detail = {0: "moves_left.conv", 1: "ip1_mov_w"}.get(sub_op, f"sub={sub_op}")

    blk = "shared" if block_idx == SHARED_BLOCK_IDX else f"b{block_idx}"
    return f"{kname}[{blk}]/{detail}" if detail else f"{kname}[{blk}]"


def decode_payload(tag: int, elem_count: int, data: bytes, flags: int) -> dict:
    if tag == 0x0001:  # TAG_ACT_PARAMS
        if len(data) != 12 or elem_count != 1:
            return {"error": f"expected 12 bytes / elem_count=1, got {len(data)} / {elem_count}"}
        r, m, zp = struct.unpack("<ffB3x", data)
        a_scale = (1.0 / r) if r != 0.0 else float("inf")
        zp_check = 128.0 - m * r
        return {
            "type": "act_params",
            "r": r,
            "m": m,
            "act_zp": zp,
            "act_scale": a_scale,
            "zp_err": abs(zp_check - zp),
        }

    if tag in (0x0002, 0x0003, 0x0004, 0x0040):  # float32 arrays
        if len(data) != elem_count * 4:
            return {"error": f"byte_len {len(data)} != elem_count*4 ({elem_count * 4})"}
        vals = struct.unpack(f"<{elem_count}f", data) if elem_count else ()
        nonfinite = sum(1 for v in vals if not math.isfinite(v))
        if vals:
            mn = min(vals)
            mx = max(vals)
            mean = sum(vals) / len(vals)
            mean_abs = sum(abs(v) for v in vals) / len(vals)
        else:
            mn = mx = mean = mean_abs = 0.0
        out = {
            "type": "f32_array",
            "count": elem_count,
            "min": mn,
            "max": mx,
            "mean": mean,
            "mean_abs": mean_abs,
            "nonfinite": nonfinite,
            "values": vals,
        }
        if tag == 0x0002 and (flags & 0x0008) and elem_count % 16 == 0:
            out["winograd_shape"] = f"16x{elem_count // 16} (F(2x2) pts x C_out)"
        return out

    if tag == 0x0005:  # TAG_TIE_FIX
        if len(data) != elem_count * 8:
            return {"error": f"byte_len {len(data)} != elem_count*8 ({elem_count * 8})"}
        fixes = [struct.unpack_from("<Ib3x", data, i * 8) for i in range(elem_count)]
        return {"type": "tie_fix", "count": elem_count, "entries": fixes}

    if tag == 0x0006:  # TAG_W_ROUND_BITS
        need = (elem_count + 7) // 8
        if len(data) < need:
            return {"error": f"byte_len {len(data)} < ceil(elem_count/8) ({need})"}
        ones = sum(bin(b).count("1") for b in data[:need])
        return {
            "type": "round_bits",
            "bits": elem_count,
            "bytes": len(data),
            "ones": ones,
            "ones_pct": (100.0 * ones / elem_count) if elem_count else 0.0,
        }

    if tag == 0x0041:  # TAG_LOGIT_CALIB
        if len(data) != 8 or elem_count != 1:
            return {"error": f"expected 8 bytes / elem_count=1, got {len(data)} / {elem_count}"}
        a, b = struct.unpack("<ff", data)
        return {"type": "logit_calib", "a": a, "b": b}

    return {"type": "raw", "bytes": len(data), "elem_count": elem_count}


def parse_qcal(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError("file too small to be a QCAL sidecar")

    file_sha256 = hashlib.sha256(raw).hexdigest()
    pos = 0
    magic = None
    header: dict[str, str] = {}
    saw_sep = False

    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            raise ValueError("header missing '---' terminator")
        line = raw[pos:nl].rstrip(b"\r").decode("ascii")
        pos = nl + 1
        if magic is None:
            if line not in ("QCALv1", "QCALv2"):
                raise ValueError(f"invalid magic banner: {line!r} (expected QCALv1 or QCALv2)")
            magic = line
            continue
        if line == "---":
            saw_sep = True
            break
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"malformed header line: {line!r}")
        k, v = line.split("=", 1)
        header[k] = v

    if not saw_sep:
        raise ValueError("header missing '---' separator")

    payload_offset = (pos + 7) & ~7
    pad_bytes = raw[pos:payload_offset]
    header_pad_ok = all(b == 0 for b in pad_bytes)

    payload = raw[payload_offset:]
    expected_bytes = int(header["payload_bytes"])
    expected_crc = int(header["payload_crc32"], 16)
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF

    section_count = int(header["section_count"])
    sections = []
    off = 0
    sec_pad_ok = True
    for idx in range(section_count):
        if off + 16 > len(payload):
            raise ValueError(f"truncated section header at index {idx}")
        tag, site_kind, sub_op, block_idx, flags, elem_count, byte_len = struct.unpack_from(
            "<HBBHHII", payload, off
        )
        off += 16
        if off + byte_len > len(payload):
            raise ValueError(f"truncated section data at index {idx}")
        data = payload[off : off + byte_len]
        off += byte_len
        aligned_off = (off + 7) & ~7
        if aligned_off > len(payload):
            raise ValueError(f"truncated section alignment padding at index {idx}")
        if any(b != 0 for b in payload[off:aligned_off]):
            sec_pad_ok = False
        off = aligned_off
        sections.append(
            {
                "index": idx,
                "tag": tag,
                "tag_name": TAGS.get(tag, f"TAG_0x{tag:04x}"),
                "site_kind": site_kind,
                "sub_op": sub_op,
                "block_idx": block_idx,
                "flags": flags,
                "flag_names": decode_mask(flags, FLAGS),
                "elem_count": elem_count,
                "byte_len": byte_len,
                "decoded": decode_payload(tag, elem_count, data, flags),
            }
        )

    trailing_bytes = len(payload) - off
    tiers_mask = int(header["tiers_mask"])

    return {
        "path": str(path),
        "file_bytes": len(raw),
        "file_sha256": file_sha256,
        "magic": magic,
        "header": header,
        "format_version": int(header["format_version"]),
        "arch": header.get("arch", ""),
        "recipe_id": header.get("recipe_id", ""),
        "tiers_mask": tiers_mask,
        "tier_names": decode_mask(tiers_mask, TIERS),
        "site_count": int(header["site_count"]),
        "section_count": section_count,
        "header_bytes": pos,
        "payload_offset": payload_offset,
        "payload_bytes_header": expected_bytes,
        "payload_bytes_actual": len(payload),
        "payload_crc32_header": f"{expected_crc:08x}",
        "payload_crc32_actual": f"{actual_crc:08x}",
        "checks": {
            "header_pad_zero": header_pad_ok,
            "section_pad_zero": sec_pad_ok,
            "payload_bytes_match": len(payload) == expected_bytes,
            "crc32_match": actual_crc == expected_crc,
            "trailing_bytes_zero": trailing_bytes == 0,
        },
        "sections": sections,
    }


def format_decoded_short(dec: dict) -> str:
    t = dec.get("type")
    if "error" in dec:
        return f"ERROR: {dec['error']}"
    if t == "act_params":
        return (
            f"r={dec['r']:.6g} m={dec['m']:.6g} zp={dec['act_zp']} "
            f"(a_scale={dec['act_scale']:.6g})"
        )
    if t == "f32_array":
        extra = f" [{dec['winograd_shape']}]" if "winograd_shape" in dec else ""
        return (
            f"n={dec['count']} min={dec['min']:.5g} max={dec['max']:.5g} "
            f"mean_abs={dec['mean_abs']:.5g}{extra}"
        )
    if t == "tie_fix":
        return f"n={dec['count']} fixes"
    if t == "round_bits":
        return f"bits={dec['bits']} ({dec['bytes']} B), ones={dec['ones']} ({dec['ones_pct']:.1f}%)"
    if t == "logit_calib":
        return f"a={dec['a']:.6g} b={dec['b']:.6g}"
    return f"{dec.get('bytes', 0)} bytes"


def verify_net(parsed: dict, net_path: Path) -> bool:
    raw = net_path.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    proto = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    proto_sha = hashlib.sha256(proto).hexdigest()

    exp_proto = parsed["header"].get("source_proto_sha256", "").lower()
    exp_file = parsed["header"].get("source_file_sha256", "").lower()
    proto_ok = (proto_sha == exp_proto)
    file_ok = (not exp_file) or (file_sha == exp_file)

    print("\nNetwork Verification")
    print(f"  net file           : {net_path}")
    print(f"  source_proto_sha256: {'MATCH' if proto_ok else 'MISMATCH'} ({proto_sha})")
    if exp_file:
        print(f"  source_file_sha256 : {'MATCH' if file_ok else 'MISMATCH'} ({file_sha})")
    return proto_ok and file_ok


def print_report(parsed: dict, args: argparse.Namespace) -> None:
    hdr = parsed["header"]
    checks = parsed["checks"]
    all_ok = all(checks.values())

    print(f"File               : {parsed['path']} ({parsed['file_bytes']:,} bytes)")
    print(f"File SHA-256       : {parsed['file_sha256']}")
    print(f"Format             : {parsed['magic']} (format_version={parsed['format_version']})")
    print(f"Architecture       : {parsed['arch']}")
    print(f"Recipe ID          : {parsed['recipe_id']}")
    if "calib_summary" in hdr:
        print(f"Calibration summary: {hdr['calib_summary']}")
    print(f"Tiers mask         : 0x{parsed['tiers_mask']:02x} ({', '.join(parsed['tier_names']) or 'none'})")
    print(f"Source proto SHA256: {hdr.get('source_proto_sha256', '')}")
    if hdr.get("source_file_sha256"):
        print(f"Source file SHA256 : {hdr['source_file_sha256']}")
    print(
        f"Counts             : {parsed['site_count']} sites, {parsed['section_count']} sections, "
        f"header={parsed['header_bytes']} B (payload@{parsed['payload_offset']}), "
        f"payload={parsed['payload_bytes_actual']:,} B"
    )
    print(
        f"Integrity          : {'OK' if all_ok else 'FAILED'} "
        f"(CRC32={parsed['payload_crc32_actual']}"
        f"{'' if checks['crc32_match'] else ' != ' + parsed['payload_crc32_header']})"
    )
    if not all_ok:
        for k, v in checks.items():
            if not v:
                print(f"  CHECK FAILED: {k}")

    # Section summary by tag
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for s in parsed["sections"]:
        by_tag[s["tag_name"]].append(s)

    print("\nSections by Tag")
    print(f"  {'Tag':<18} {'Count':>6} {'Payload bytes':>14}")
    print(f"  {'-'*18} {'-'*6} {'-'*14}")
    for tname, secs in sorted(by_tag.items()):
        total_b = sum(s["byte_len"] for s in secs)
        print(f"  {tname:<18} {len(secs):>6} {total_b:>14,}")

    # Filter helper
    def matches(s: dict) -> bool:
        if args.tag and args.tag.lower() not in s["tag_name"].lower():
            return False
        if args.kind is not None and s["site_kind"] != args.kind:
            return False
        if args.block is not None and s["block_idx"] != args.block:
            return False
        return True

    filtered = [s for s in parsed["sections"] if matches(s)]

    # Compact per-site view (grouped by (site_kind, sub_op, block_idx))
    if args.sites:
        groups: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
        for s in filtered:
            groups[(s["site_kind"], s["sub_op"], s["block_idx"])].append(s)
        print(f"\nSites ({len(groups)} groups)")
        print(f"  {'Site':<34} {'Flags':<22} {'Tags & Summary'}")
        print(f"  {'-'*34} {'-'*22} {'-'*50}")
        for (k, sub, blk), secs in sorted(groups.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])):
            name = describe_site(parsed["arch"], k, sub, blk)
            flag_set = sorted({fn for s in secs for fn in s["flag_names"]})
            fstr = ",".join(flag_set) or "STATIC"
            parts = []
            for s in secs:
                short = s["tag_name"].replace("TAG_", "")
                parts.append(f"{short}({format_decoded_short(s['decoded'])})")
            print(f"  {name:<34} {fstr:<22} {'; '.join(parts)}")

    # Full TLV section table
    if args.sections or args.values:
        print(f"\nTLV Sections ({len(filtered)} shown)")
        for s in filtered:
            name = describe_site(parsed["arch"], s["site_kind"], s["sub_op"], s["block_idx"])
            fstr = ",".join(s["flag_names"]) or "0"
            print(
                f"  [{s['index']:3d}] {s['tag_name']:<16} {name:<32} "
                f"k={s['site_kind']:2d} sub={s['sub_op']} blk={s['block_idx']:<5} "
                f"flags=0x{s['flags']:04x}({fstr}) | {format_decoded_short(s['decoded'])}"
            )
            if args.values:
                dec = s["decoded"]
                if dec.get("type") == "f32_array":
                    vals = dec["values"]
                    lim = args.limit if args.limit > 0 else len(vals)
                    shown = ", ".join(f"{v:.6g}" for v in vals[:lim])
                    suffix = f" ... (+{len(vals) - lim} more)" if len(vals) > lim else ""
                    print(f"        values: [{shown}{suffix}]")
                elif dec.get("type") == "tie_fix":
                    ent = dec["entries"]
                    lim = args.limit if args.limit > 0 else len(ent)
                    shown = ", ".join(f"({i}:{d:+d})" for i, d in ent[:lim])
                    suffix = f" ... (+{len(ent) - lim} more)" if len(ent) > lim else ""
                    print(f"        fixes : [{shown}{suffix}]")


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect and validate lc0 QCALv1/QCALv2 .qcal sidecar files.")
    ap.add_argument("qcal_file", type=Path, help="Path to .qcal sidecar file")
    ap.add_argument("--sites", action="store_true", help="Show per-site grouped summary table")
    ap.add_argument("--sections", action="store_true", help="List all TLV sections")
    ap.add_argument("--values", action="store_true", help="Print decoded numeric values per section")
    ap.add_argument("--limit", type=int, default=12, help="Max elements printed per array with --values (0 = all)")
    ap.add_argument("--tag", type=str, default=None, help="Filter sections by tag name substring (e.g. W_SCALES)")
    ap.add_argument("--kind", type=int, default=None, help="Filter sections by numeric site_kind")
    ap.add_argument("--block", type=int, default=None, help="Filter sections by block_idx (use 65535 for shared)")
    ap.add_argument("--verify-net", type=Path, default=None, help="Verify SHA-256 match against a source FP32 .pb.gz net")
    ap.add_argument("--json", action="store_true", help="Emit parsed metadata and section summaries as JSON")
    args = ap.parse_args()

    parsed = parse_qcal(args.qcal_file)

    if args.json:
        out = dict(parsed)
        out["sections"] = []
        for s in parsed["sections"]:
            s2 = dict(s)
            dec2 = dict(s["decoded"])
            if not args.values and "values" in dec2:
                dec2.pop("values")
            if not args.values and "entries" in dec2:
                dec2.pop("entries")
            s2["decoded"] = dec2
            out["sections"].append(s2)
        print(json.dumps(out, indent=2))
        return 0 if all(parsed["checks"].values()) else 1

    print_report(parsed, args)
    ok = all(parsed["checks"].values())
    if args.verify_net is not None:
        ok = verify_net(parsed, args.verify_net) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
