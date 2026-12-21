vulkan backend for lc0. Brief file map:

1. network_vulkan.h/.cc -> VulkanNetwork, VulkanNetworkComputation, options,
   factory validation, registration (`vulkan-fp16`, `vulkan-auto`,
   `vulkan-int8` rejection) and the T74 Layer dispatch order.
2. layers.h/.cc -> T74 layer wrappers (expand planes, conv3x3 direct, SE unit,
   tiled GEMM, residual block, policy map, value/moves heads, WDL/MLH heads).
3. kernels.h -> push-constant blocks matching the GLSL shaders byte for byte.
4. inputs_outputs.h/.cc -> pooled compute slot: host-visible I/O buffer with
   64-byte aligned sub-regions, descriptor pool, command pool/buffer, fence,
   WDL softmax scratch; bounded destructor wait (never frees in-flight work).
5. vulkan_context.h/.cc -> process-wide VulkanRuntime, per-GPU VulkanContext,
   limits/pipeline/layout/pipeline-cache management, queue mutex, poison flag,
   subgroup-size resolution and timed fence waits.
6. vulkan_buffer.h/.cc -> Arena (buffer + memory + BumpAllocator), aligned
   host flush/invalidate, staging upload fallback, Tensor/BufferSlice helpers.
7. vulkan_pipeline.h/.cc -> KernelId, shader metadata and PipelineKey.
8. vulkan_commands.h/.cc -> CommandRecorder: binding range validation,
   per-dispatch descriptor set, pipeline/push-constant bind, dispatch and
   conservative compute->compute barrier.
9. vulkan_weights.h/.cc -> strict A3/A4 raw weight validation (rejects INT8
   encoding=5, non-finite weights/biases/scales, bad dims, non-positive BN
   stddivs) and CPU fp16/BIAS repacking into 64-byte aligned weight tensors.
10. vulkan_common.h / vulkan_loader.h/.cc -> RAII Vulkan handles, dynamic
    loader (`VK_NO_PROTOTYPES`, no SDK link dependency), Device/Instance and
    pipeline/pipeline-cache wrappers.
11. shaders/ -> GLSL compute shaders (T74 core set plus residual_act),
    lc0_common.glsl shared activation helpers and meson build rules.
12. readme.txt -> this file.

Precision/layout notes:
- fp16 storage is packed in `uint` words (two halves, low half first);
  all arithmetic, reductions, bias/scale/softmax/head math is FP32.
- Tensors are NHWC fp16 tokens `[N][64][C]` with `C` padded to a multiple
  of 8 (T74: input 112, residual 128, policy 80, value 32, moves 8).
- The host validates every bound buffer offset+range in 64-bit against the
  buffer size and maxStorageBufferRange before recording each dispatch.
- The T74 net path uses only the direct 3x3 implicit-GEMM kernels; Winograd
  and attention/smolgen backends are not implemented yet.
- `multi_stream`, `vulkan-int8`, attention policy/body networks, classical
  value heads and nets without a moves-left head are rejected at construction.
- `vulkan-auto` selects `vulkan-fp16`; priorities stay below cuda/cudnn/dx12.
