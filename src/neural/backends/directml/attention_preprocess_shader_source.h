#pragma once

// Generated verbatim from shaders/attention_preprocess.hlsl by concatenating its
// exact bytes into a raw string literal -- do not hand-edit; edit the .hlsl
// file and regenerate. Compiled at runtime with D3DCompile, the same way
// kda_recurrence_shader_source.h is.

namespace lczero {
namespace directml_backend {

inline constexpr char kAttentionPreprocessShaderSource[] = R"HLSL(
// Input preprocessing for the attention body: NHWC conversion plus
// positional-encoding concat, ported line-for-line from the SYCL backend's
// preprocess_for_attention_body_kernel (sycl/common_kernels.dp.cpp) so the
// two backends agree on layout down to the element.
//
// One thread group covers one (sample, square) pair; group id = n * 64 + sq.
// Channels are walked by the group's threads in strides of 64.
//
// The input planes buffer is always float32 (the host-side expansion writes
// floats); everything downstream of this kernel is INPUT_TYPE, so encoding
// and output buffers use INPUT_TYPE.
//
// Modes (root constant "mode"):
//   0 (PE_MAP):   out[n, sq, c] = c < input_size
//                          ? in_nchw[n, c, sq]
//                          : encoding[sq * encoding_size + (c - input_size)]
//                 -- the classic 112-plane + 64-channel positional encoding.
//   1 (PE_DENSE):  out[n, sq, c] = c < input_size
//                          ? in_nchw[n, c, sq]
//                          : pre_gemm[n * enc_batch_stride + sq * encoding_size
//                                     + (c - input_size)]
//                 -- concat of the dense-embedding preprocess gemm output,
//                 laid out [N, 64, dense_size].
//   2 (DENSE_POS_INFO): pos_info[n, sq * 12 + c] = in_nchw[n, c, sq] for
//                 c < 12 -- the flattened 12-channel slice the preprocess
//                 gemm consumes. encoding_size must be 12 here and the
//                 output width per sample is 64 * 12.

#ifndef INPUT_TYPE
#define INPUT_TYPE float
#endif

cbuffer PreprocessConstants : register(b0) {
  uint mode;
  uint input_size;
  uint encoding_size;
  uint total_channels;    // input_size + encoding_size (modes 0/1)
  uint enc_batch_stride;  // only used by mode 1
  uint sq109;             // 1 = divide input plane 109 by 100 (INT8 SQ109)
  uint pad_extra;         // trailing zero channels appended (K % 32 pad)
  uint pad2;
};

// agora thread 19 RR2/P2 step S1: input_buf/encoding_buf move from raw SRV
// binds to raw UAV binds -- every buffer this backend allocates stays in
// D3D12_RESOURCE_STATE_UNORDERED_ACCESS throughout (including the raw
// input-planes upload, always float32 regardless of INPUT_TYPE per the
// comment above), so binding them via SRV read the resources in the wrong
// declared state -- this is the dispatch-index-0 error GBV reports (the
// first dispatch of every eval). Neither is ever written through here;
// RWStructuredBuffer only matches each resource's actual, unchanging
// state, keeping input_buf's type genuinely float and encoding_buf's type
// INPUT_TYPE exactly as declared before.
RWStructuredBuffer<float> input_buf : register(u0);
RWStructuredBuffer<INPUT_TYPE> encoding_buf : register(u1);
RWStructuredBuffer<INPUT_TYPE> output_buf : register(u2);

[numthreads(64, 1, 1)]
void AttentionPreprocess(uint3 tid : SV_GroupThreadID,
                         uint3 gtid : SV_GroupID) {
  const uint n = gtid.x / 64;
  const uint sq = gtid.x % 64;

  if (mode == 2) {
    // 12 channels per square; threads 0..11 do the work.
    for (uint c = tid.x; c < 12; c += 64) {
      output_buf[n * 768 + sq * 12 + c] =
          (INPUT_TYPE)input_buf[n * input_size * 64 + c * 64 + sq];
    }
    return;
  }

  for (uint c = tid.x; c < total_channels + pad_extra; c += 64) {
    INPUT_TYPE value;
    if (c >= total_channels) {
      value = (INPUT_TYPE)0.0f;
    } else if (c < input_size) {
      value = (INPUT_TYPE)input_buf[n * input_size * 64 + c * 64 + sq];
      if (sq109 != 0u && c == 109u) value *= (INPUT_TYPE)0.01f;
    } else {
      const uint ch = c - input_size;
      if (mode == 1) {
        value = encoding_buf[n * enc_batch_stride + sq * encoding_size + ch];
      } else {
        value = encoding_buf[64 * sq + ch];
      }
    }
    output_buf[n * 64 * (total_channels + pad_extra) + sq * (total_channels + pad_extra) + c] = value;
  }
}
)HLSL";

}  // namespace directml_backend
}  // namespace lczero
