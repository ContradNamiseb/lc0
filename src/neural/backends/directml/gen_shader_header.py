#!/usr/bin/env python3
"""Embed shaders/*.hlsl into *_shader_source.h (verbatim R\"HLSL\" blocks).

Usage: gen_shader_header.py <name>   # e.g. dp4a_winograd_f2
Reads shaders/<name>.hlsl, writes <name>_shader_source.h in the same style
as the existing generated headers ("Generated verbatim ... do not hand-edit").
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHADERS = HERE / "shaders"


def varname(name):
    parts = name.split("_")
    return "k" + "".join(p[:1].upper() + p[1:] for p in parts) + "ShaderSource"


def generate(name):
    src = (SHADERS / f"{name}.hlsl").read_text(encoding="utf-8")
    const = varname(name)
    out = (f"#pragma once\n\n"
           f"// Generated verbatim from shaders/{name}.hlsl -- do not hand-edit;\n"
           f"// edit the .hlsl file and regenerate.\n\n"
           f"namespace lczero {{\nnamespace directml_backend {{\n\n"
           f"inline constexpr char {const}[] = R\"HLSL(\n{src})HLSL\";\n\n"
           f"}}  // namespace directml_backend\n}}  // namespace lczero\n")
    (HERE / f"{name}_shader_source.h").write_text(out, encoding="utf-8",
                                                 newline="")
    print(f"wrote {name}_shader_source.h ({len(out)} bytes)")


def check(name):
    """Verify the generator reproduces the existing header byte-identically."""
    before = (HERE / f"{name}_shader_source.h").read_bytes()
    generate(name)
    after = (HERE / f"{name}_shader_source.h").read_bytes()
    print(("IDENTICAL" if before == after else "DIFFERS") + f" for {name}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("gen", "check"):
        print("usage: gen_shader_header.py [gen|check] <name>")
        raise SystemExit(2)
    if sys.argv[1] == "gen":
        generate(sys.argv[2])
    else:
        check(sys.argv[2])
