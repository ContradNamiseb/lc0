/*
 This file is part of Leela Chess Zero.
 Copyright (C) 2022-2023 The LCZero Authors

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

#pragma once

#include <cmath>
#include <cstddef>

#ifdef USE_ISPC
#include "layer_norm_ispc.h"
#endif

namespace lczero {

inline void LayerNorm2DWithSkipConnection(const size_t batch_size,
                                          const size_t channels, float* data,
                                          const float alpha, const float* skip,
                                          const float* gammas,
                                          const float* betas, float epsilon) {
  for (size_t batch = 0; batch < batch_size; batch++) {
#ifndef USE_ISPC
    // Mean taken in dimension C.
    float mean = 0;
    if (skip != nullptr) {
      for (size_t channel = 0; channel < channels; ++channel) {
        data[batch * channels + channel] =
            data[batch * channels + channel] * alpha +
            skip[batch * channels + channel];
        mean += data[batch * channels + channel];
      }
    } else {
      for (size_t channel = 0; channel < channels; ++channel) {
        data[batch * channels + channel] *= alpha;
        mean += data[batch * channels + channel];
      }
    }
    mean /= channels;

    // Variance.
    float var = 0;
    for (size_t channel = 0; channel < channels; ++channel) {
      auto diff = data[batch * channels + channel] - mean;
      var += diff * diff;
    }
    var /= channels;

    // Norm.
    float inv_std = 1.0f / std::sqrt(var + epsilon);
    for (size_t channel = 0; channel < channels; ++channel) {
      data[batch * channels + channel] =
          betas[channel] +
          gammas[channel] * (data[batch * channels + channel] - mean) * inv_std;
    }
#else
    const auto num_channels = static_cast<uint32_t>(channels);
    if (skip != nullptr) {
      ispc::LayerNorm2DWithSkipConnection(num_channels, data + batch * channels,
                                          alpha, skip + batch * channels,
                                          gammas, betas, epsilon);
    } else {
      ispc::LayerNorm2DWithSkipConnection(num_channels, data + batch * channels,
                                          alpha, nullptr, gammas, betas,
                                          epsilon);
    }
#endif
  }
}

}  // namespace lczero
