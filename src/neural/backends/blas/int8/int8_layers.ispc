/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2026 The LCZero Authors

 Leela Chess is free software: you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.

 Leela Chess is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
 */

// Matches the [0.0f, 255.0f] clamping and round-half-to-even contract of
// QuantizeToUint8Scalar() in int8_layers.cc.
export void QuantizeToUint8(uniform const size_t count,
                            const uniform float input[],
                            uniform const float inverse_scale,
                            uniform const float zero_point,
                            uniform unsigned int8 output[]) {
  foreach (element_index = 0 ... count) {
    const float scaled_value = input[element_index] * inverse_scale + zero_point;
    const float clamped_value = clamp(scaled_value, 0.0f, 255.0f);
    const float rounded_value = round(clamped_value);
    output[element_index] = (unsigned int8)(int32)rounded_value;
  }
}

export void DequantizeRows(uniform const size_t rows,
                           uniform const size_t outputs,
                           const uniform int32 accumulators[],
                           const uniform float scales[],
                           const uniform int32 corrections[],
                           uniform float output[]) {
  for (uniform size_t row = 0; row < rows; ++row) {
    uniform const size_t row_offset = row * outputs;
    foreach (output_index = 0 ... outputs) {
      const size_t element_index = row_offset + output_index;
      output[element_index] =
          scales[output_index] *
          (float)(accumulators[element_index] - corrections[output_index]);
    }
  }
}
