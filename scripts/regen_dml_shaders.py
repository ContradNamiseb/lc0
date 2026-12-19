import re
import sys

HEADER_TEMPLATE = """#pragma once

// Generated verbatim from shaders/{name}.hlsl by concatenating its
// exact bytes into a raw string literal -- do not hand-edit; edit the .hlsl
// file and regenerate. Compiled at runtime with DXC (cs_6_4).

namespace lczero {{
namespace directml_backend {{

inline constexpr char {var}[] = R"HLSL(
{body})HLSL";

}}  // namespace directml_backend
}}  // namespace lczero
"""

JOBS = [
    ("dp4a_gemm", "kDp4aGemmShaderSource"),
    ("dp4a_conv3x3", "kDp4aConv3x3ShaderSource"),
    ("dp4a_winograd_f2", "kDp4aWinogradF2ShaderSource"),
    ("int8_flash_attn", "kInt8FlashAttnShaderSource"),
]

import os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dml = os.path.join(root, 'src', 'neural', 'backends', 'directml')
for name, var in JOBS:
    with open(os.path.join(dml, 'shaders', name + '.hlsl'), encoding='utf-8') as f:
        body = f.read()
    dst = os.path.join(dml, name + '_shader_source.h')
    with open(dst, encoding='utf-8') as f:
        old = f.read()
    # Keep each header's own comment block; regenerate only the R"HLSL body.
    m = re.search('R"HLSL\\(\n(.*)\\)HLSL";', old, re.S)
    if m is None:
        raise Exception('raw string not found in ' + dst)
    out = old[:m.start(1)] + body + old[m.end(1):]
    with open(dst, encoding='utf-8') as f:
        old = f.read()
    if old != out:
        with open(dst, 'w', encoding='utf-8', newline='') as f:
            f.write(out)
        print('regenerated', dst)
    else:
        print('unchanged', dst)
