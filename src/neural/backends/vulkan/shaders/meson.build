# This file is part of Leela Chess Zero.
# Copyright (C) 2026 The LCZero Authors
#
# Leela Chess is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 3 of the License, or
# (at your option) any later version.
#
# Leela Chess is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

# Shader compilation mirrors dx/shaders/meson.build: every .comp becomes a
# custom_target producing a SPIR-V header included by shaders.h. `glslc` must
# be on PATH (or found by Meson).
python = import('python').find_installation('python3')
glslc = find_program('glslc', 'glslc.exe', required: true)
spv_header_script = meson.project_source_root() / 'scripts' / 'spv_header.py'

glslc_common = [
  '--target-env=vulkan1.3', '-O', '-fshader-stage=compute',
  '-I', meson.current_source_dir(),
]

vulkan_shader_spv = []
vulkan_shader_headers = []

expand_planes_spv = custom_target(
  'expand_planes.spv',
  input: 'expand_planes.comp',
  output: 'expand_planes.spv',
  depfile: 'expand_planes.spv.d',
  command: [glslc, glslc_common, '-MD', '-MF', '@DEPFILE@',
            '@INPUT@', '-o', '@OUTPUT@'],
)
vulkan_shader_spv += expand_planes_spv

expand_planes_header = custom_target(
  'expand_planes_spv.h',
  input: expand_planes_spv,
  output: 'expand_planes_spv.h',
  command: [python, spv_header_script, '@INPUT@', '@OUTPUT@',
            'kExpandPlanesSpv'],
)
vulkan_shader_headers += expand_planes_header
files += expand_planes_header

# Additional kernels follow the same two-step pattern using glslc's depfile so
# edits to #included GLSL headers (e.g. lc0_common.glsl) rebuild dependent
# modules:
#   foo_spv = custom_target('foo.spv', input: 'foo.comp',
#       output: 'foo.spv', depfile: 'foo.spv.d',
#       command: [glslc, glslc_common, '-MD', '-MF', '@DEPFILE@',
#                 '@INPUT@', '-o', '@OUTPUT@'])
#   vulkan_shader_spv += foo_spv
#   foo_header = custom_target('foo_spv.h', input: foo_spv,
#       output: 'foo_spv.h',
#       command: [python, spv_header_script, '@INPUT@', '@OUTPUT@', 'kFooSpv'])
#   vulkan_shader_headers += foo_header
#   files += foo_header
