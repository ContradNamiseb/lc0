# This file is part of Leela Chess Zero.
# Copyright (C) 2026 The LCZero Authors
#
# Leela Chess is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Leela Chess is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

# Called from root meson.build via subdir('src/neural/backends/vulkan').
# Entries appended to `files` are root-relative because the root executable
# consumes `files`.
vulkan_backend_files = [
  'src/neural/backends/vulkan/vulkan_loader.cc',
  'src/neural/backends/vulkan/vulkan_context.cc',
  'src/neural/backends/vulkan/vulkan_buffer.cc',
  'src/neural/backends/vulkan/vulkan_pipeline.cc',
  'src/neural/backends/vulkan/vulkan_commands.cc',
  'src/neural/backends/vulkan/vulkan_weights.cc',
  'src/neural/backends/vulkan/layers.cc',
  'src/neural/backends/vulkan/inputs_outputs.cc',
  'src/neural/backends/vulkan/network_vulkan.cc',
]
files += vulkan_backend_files

# Shader custom_targets append generated headers to `files` and expose
# `vulkan_shader_headers` / `vulkan_shader_spv` for tests and CI.
subdir('shaders')
