vulkan backend for lc0 (`vulkan-auto`, `vulkan-fp16`, `vulkan-fp32`). File map:

1. network_vulkan.h/.cc -> VulkanNetwork, VulkanNetworkComputation, options,
   factory validation, registration (`vulkan-auto`, `vulkan-fp16`,
   `vulkan-fp32`), Conv/ConvAttention/AttentionBody layer dispatch and network teardown
   (pipeline-cache save).
2. layers.h/.cc -> layer wrappers: expand/preprocess planes, input gating,
   conv3x3 direct, SE unit, tiled GEMM, SLM FP16 GEMMs, Winograd F(4x4,3x3)
   transforms, fused attention, residual block, attention QK/AV, layernorm
   (FP32 and single-pass FP16), smolgen chain, encoder block, policy
   map/attention heads, value/moves heads, WDL/MLH heads.
3. kernels.h -> push-constant blocks matching the GLSL shaders byte for byte.
4. inputs_outputs.h/.cc -> pooled compute slot: host-visible I/O buffer with
   64-byte aligned sub-regions, descriptor pool, command pool/buffer, fence,
   WDL softmax scratch, per-slot replay cache of recorded command buffers;
   bounded destructor wait (never frees in-flight work).
5. vulkan_context.h/.cc -> process-wide VulkanRuntime, per-GPU VulkanContext,
   limits/pipeline/layout/pipeline-cache management, queue mutex, poison flag,
   subgroup-size resolution, timed fence waits and atomic pipeline-cache save.
6. vulkan_buffer.h/.cc -> Arena (buffer + memory + BumpAllocator), aligned
   host flush/invalidate, staging upload fallback, Tensor/BufferSlice helpers.
7. vulkan_pipeline.h/.cc -> KernelId, shader metadata (incl. native-FP16
   kernels) and PipelineKey.
8. vulkan_commands.h/.cc -> CommandRecorder: binding range validation,
   per-dispatch descriptor set, prebuilt pipeline/layout table, push-constant
   bind, dispatch and conservative compute->compute barrier (trailing barriers
   are elided before the next writer/barrier chain).
9. vulkan_weights.h/.cc -> strict Conv/ConvAttention/AttentionBody raw weight validation (rejects
   INT8 encoding=5, non-finite/overflowing weights/biases/LN values, bad
   dims/formats, unexpected tensors) and CPU fp16/BIAS repacking into
   64-byte aligned weight tensors, including Winograd-transformed and
   transposed SLM GEMM weight layouts for native FP16.
10. vulkan_common.h / vulkan_loader.h/.cc -> RAII Vulkan handles, dynamic
    loader (`VK_NO_PROTOTYPES`, no SDK link dependency), Device/Instance and
    pipeline/pipeline-cache wrappers.
11. shaders/ -> 53 compiled SPIR-V compute shaders (16 baseline FP16 +
    14 native-FP16 fast paths + 23 standalone native-FP32 `*_f32.comp`
    shaders covering baseline, SLM GEMM, Winograd F(4x4,3x3), fused
    attention, fast LayerNorm, and fast policy QK), lc0_common.glsl /
    winograd_common.glsl / winograd_f16_common.glsl shared helpers and meson
    glslc rules (depfiles, no specialization constants).
12. readme.txt -> this file.

Supported networks (LINEAR16 / fp16 weights only):
- The backend derives every layer width, head count, depth, DFF, hidden and
  policy dimension from the supplied weights; it is not tied to one concrete
  net per family. All standard lc0 shapes are supported as long as widths are
  positive multiples of 8 (fp16 pair/vector kernel contract) within the shader
  limits below.
- Classical / SE ResNet family (`NETWORK_CLASSICAL_WITH_HEADFORMAT`,
  `NETWORK_SE_WITH_HEADFORMAT`, `NETWORK_SE`, `NETWORK_CLASSICAL` with
  `POLICY_CLASSICAL`, `POLICY_CONVOLUTION`, or `POLICY_ATTENTION`; e.g.
  11248, 35930, tinygyal-8, meangirl-8, badgyal-8, 744021, 744204, 753723,
  791556/T79, T78 x5570): arbitrary residual width C (multiple of 8, <= 1024),
  arbitrary residual block count, optional SE block (SE hidden K multiple of 8,
  <= 128), classical dense (1858-output) or conv-policy (multiple of 8, >= 73)
  or attention policy head (with optional policy encoder stack, uniform
  d_model/DFF, heads dividing d_model into depth multiples of 8 up to 1024,
  SELU FFN, LN eps 1e-6, alpha 1, no smolgen, promotion logits ip4_pol_w
  [4][d_model]), WDL or classical value head, and optional moves-left head.
- Attention-body family (`NETWORK_ATTENTIONBODY_WITH_HEADFORMAT` and
  `NETWORK_ATTENTIONBODY_WITH_MULTIHEADFORMAT`, `INPUT_EMBEDDING_PE_MAP` or
  `INPUT_EMBEDDING_PE_DENSE`, `POLICY_ATTENTION`; e.g.
  t1-256x10-distilled-swa-2432500, t3-512x15x16h-distill2-swa-03477500):
  arbitrary embedding width (multiple of 8), optional `PE_DENSE` embedding
  preprocessing + FFN + LayerNorm (`eps=1e-3`), arbitrary non-empty encoder
  stack with headcount dividing d_model into head depths that are multiples of
  8 in [8, 1024], arbitrary DFF (multiple of 8), smolgen compress/hidden/outputs
  (multiples of 8, with outputs divisible by heads and outputs/heads a multiple
  of 8), configurable FFN/smolgen activations (Mish, RELU_2, Swish, ReLU, SELU,
  etc.), optional input gating, attention policy head with independent
  embedding/d_model multiples of 8, WDL or classical value head, and optional
  moves-left head.
- Fast paths adapt automatically via `template <typename DataType>` (`fp16` /
  `float`, matching Lc0's CUDA/SYCL backend architecture): both `vulkan-fp16`
  and `vulkan-fp32` use SLM-tiled batched GEMMs (`gemm_f16_slm` /
  `gemm_f32_slm`, small-M, and split-K tiny-M), Winograd F(4x4,3x3) for ResNet
  towers (whenever 36-tile weights fit the <1 GiB arena cap; oversized 512x20
  FP32 towers cleanly fall back to direct 3x3 conv with a TDR-safe default
  `opt_batch`), fused FlashAttention (head depth 32 + SG16 when shared memory
  fits), single-pass LayerNorm, and SLM-tiled policy QK with fused Q+K
  projection. `vulkan-fp32` requires zero FP16 Vulkan extensions.
- Requirements enforced at factory construction: all 7 standard 112-plane
  input formats (`INPUT_CLASSICAL_112_PLANE` through
  `INPUT_112_WITH_CANONICALIZATION_V2_ARMAGEDDON`), WDL or classical value
  output, optional moves-left V1, standard activations (ReLU, Mish, Swish,
  RELU_2, SELU, etc.). Non-`"winner"` value heads, non-`"vanilla"` policy
  heads, multi_stream, INT8/unknown weight encodings, malformed/partial
  batch-norm tensors, non-finite or (in FP16 mode) post-fold out-of-FP16-range
  weights, and unsupported formats are rejected before GPU work.
- Shader limits (surfaced as clean validation errors): SE C <= 1024, SE K <=
  128; attention head depth in [8, 1024] and multiple of 8; all GEMM/conv
  widths and hidden sizes positive multiples of 8; conv-policy channels >= 73;
  encoder block dimensions uniform across the stack.

Options (all options are read unconditionally and type-checked; defaults):
- `gpu` (int, 0): physical Vulkan device index.
- `max_batch` (int, 256), `min_batch` (int, 1), `opt_batch`
  (int, clamp(80, min_batch, max_batch)), `sub_batch` (int, 0 = auto);
  validated positive/order. When a batch exceeds `sub_batch` (automatically
  capped to 48/96 on very large nets so each GPU submission stays well under
  the Windows 2 s TDR window), `ComputeBlocking()` transparently splits it into
  sequential submissions while keeping `max_batch` inputs supported.
  The network advertises 2 host threads (`GetThreads()`); one batch is in
  flight per slot, two pooled slots allow host recording/submission of the
  next batch while the previous one is still on the GPU.
- `multi_stream` (bool, false): true rejected (v1 single in-flight batch).
- `validation` (bool, false): enable VK_LAYER_KHRONOS_validation if installed
  (throws if requested and unavailable; local RC machine has no layers).
- `verbose` (bool, false): print device/limits/banner info once.
- `subgroup_size` (int, auto when omitted): explicit 8, 16 or 32 (supported
  sizes; explicit 0 uses the device's reported default subgroup size).
  Overrides auto-select; `requiredSubgroupSize` is resolved and pinned for
  subgroup kernels while non-subgroup kernels are never pinned.
- `gpu_timeout_ms` (int, 2000): bounded fence wait; timeout poisons context
  (prevents TDR hangs) and leaks in-flight resources instead of freeing them.
- `debug_checks` (bool, false): host checks finite policy/value/moves outputs.
- `res_block_fusing` (bool or string, ignored; other types rejected; accepted
  for CUDA compatibility with the direct-conv v1 path).
- `policy_head` (string, "vanilla"), `value_head` (string, "winner") only;
  `mlh` (bool, true) disables the moves-left head/capability when false.
- `pipeline_cache` (string, ""): path for on-disk pipeline cache load/save
  (empty disables; see Pipeline cache below).
- `replay_cache` (bool, true): cache one recorded command buffer per batch
  size per compute slot (up to 16 entries, LRU eviction); set false to record
  every batch from scratch.
- `winograd` (string/bool, "auto"): controls Winograd F(4x4,3x3) for ResNet
  convolutions (`auto` = enable when a single 36-tile layer fits maxArenaRange
  and total Winograd weights fit 75% of device-local VRAM; `false` = force
  direct 3x3 conv for ~4x smaller weight VRAM; `true` = override the 75% VRAM
  heuristic whenever hardware/maxArenaRange supports Winograd, throwing if
  unsupported).
- `debug_dump` (bool, false): accepted and read for compatibility (no-op).
- `LC0_VULKAN_PROFILE=1` (environment, optional debugging): enables GPU
  timestamp queries around every kernel; when profiling, batches serialize
  under the eval lock and `~VulkanNetwork` prints per-kernel us/batch shares
  to stderr. Off by default (no query-pool overhead, replay cache active).
- `vulkan-auto` (priority 100) selects `vulkan-fp16` (priority 99) when the
  selected Vulkan device supports native FP16 (`shaderFloat16` +
  `storageBuffer16BitAccess`), and falls back to `vulkan-fp32` (priority 98)
  on FP32-only Vulkan devices. INT8/fork INT8 networks (`encoding=5`) are
  rejected (LINEAR16/float weights only). The weight validators also reject
  non-finite values and (in FP16 mode) post-fold weights > 65504.

Subgroup auto-select and device limits:
- Subgroup auto-select and performance defaults:
  - auto default (when `subgroup_size` is absent) prefers SG=16 (then 32, 8)
    on native-FP16 devices (shaderFloat16 + storageBuffer16BitAccess) and for
    attention-body transformer networks; SG=8 (then 16, 32) on non-FP16 fallback
    devices. Explicit `subgroup_size=8/16/32` overrides the auto default;
    explicit `subgroup_size=0` means the device's reported default subgroup
    size (not auto). Fallback candidates among
    {8, 16, 32} are tried only if the preferred size cannot be pinned on the
    device, skipping candidates where `maxComputeWorkgroupSubgroups != 0 &&
    candidate * maxComputeWorkgroupSubgroups < 128` (so 128-invocation
    subgroup kernels fit VUID-02756 limits). Fixed-subgroup devices resolve to
    their fixed size. Device subgroupSize must be in {8, 16, 32}; Wave64 is
    unsupported for the subgroup shaders (attn_qk_softmax guards npairs=0 and
    returns).
- SG32 cliff: explicit SG=32 is dramatically slower on the reference Intel
  Iris Xe (attention-body B=32 ~31 nps / 1033 ms, B=256 ~30 nps / 8676 ms vs SG8/SG16
  ~170-200 nps); avoid SG32 unless a device requires it.
- Device validation (`ValidateKernel`): local size <= max workgroup invocations
  and maxComputeWorkGroupSize[0], bindings <= per-stage/per-set storage
  buffers, shared bytes <= maxComputeSharedMemorySize, subgroup kernels use
  supported sizes and satisfy full-subgroup/required-size feature rules,
  active subgroup size * maxComputeWorkgroupSubgroups >= local_size_x.
- All arena bindings are validated in 64-bit on the host against buffer size,
  maxStorageBufferRange, and `maxArenaRange` before recording each dispatch.
  `VulkanContext::MaxArenaRange()` is derived automatically per GPU as
  `align_down(min(maxStorageBufferRange, maxMemoryAllocationSize, maxBufferSize, kMaxArenaRange), arena_alignment)`
  where `kMaxArenaRange = (2<<30)-64` (strictly below 2 GiB, keeping 32-bit
  signed/unsigned offsets safe on all drivers). On Intel Iris Xe
  (`maxStorageBufferRange = 1 GiB - 4`) this resolves to `1 GiB - 64` and
  large FP32 Winograd weight sets (e.g. `512x20`) automatically span multiple
  `maxArenaRange`-capped `VkBuffer` chunks; discrete GPUs reporting `>= 2 GiB`
  automatically use up to `2 GiB - 64` per buffer.

Pipeline cache behavior:
- `pipeline_cache=<path>` loads the file once per process-wide per-GPU context
  (canonicalized path dedupe; multiple networks share the context cache).
  Missing/empty files are ignored; oversized files (> 64 MiB,
  `kMaxPipelineCacheFileSize`) and truncated/corrupt files warn and are
  ignored; vkCreatePipelineCache/vkMergePipelineCaches allocation/device
  errors mark the context poisoned and propagate (not swallowed as corrupt
  cache).
- On VulkanNetwork destruction, the context saves the cache with
  `vkGetPipelineCacheData` (under the pipeline mutex; `VK_INCOMPLETE` retries
  re-query the total size and the 64 MiB cap is enforced on every query),
  releases the mutex before disk I/O, writes a unique temporary file
  (`<name>.tmp.<pid>.<counter>` in the target's parent directory) and atomically
  replaces the destination (`MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` on
  Windows, `rename(2)` on POSIX). Paths without a filename or pointing at a
  directory are rejected; failures clean up only the temp file, never delete
  an existing target, warn and leave the destination untouched. Saving is
  best-effort `noexcept`: poisoned contexts are skipped, unwritable
  paths/IO/rename failures warn, and destructors never throw. A unit test in
  `vk_common_test` covers save/reload, replace, corrupt/oversized files,
  unwritable paths, directory-target rejection and no leftover temp files.

Precision/layout notes:
- fp16 storage is packed in `uint` words (two halves, low half first) or
  native `f16vec2/4` in native-FP16 shaders. Baseline kernels accumulate in
  FP32; native-FP16 fast paths use FP16 register accumulation flushed into
  FP32 accumulators (every 32 K steps for SLM GEMM, 16 K steps for small-C
  Winograd GEMM, and per-tile for attention QK/PV). SLM GEMM flushes are not
  per-step sanitized; FP16 stores use `packHalf2x16Clamped` (finite clamp,
  NaN -> 0) and FP32 GEMM stores apply `sanitize_finite` once per output
  element so extreme inputs saturate finitely instead of producing Inf/NaN.
  Softmax, bias/scale, WDL and moves-left math stay FP32.
- Tensors are NHWC fp16 tokens `[N][64][C]` with `C` a multiple of 8
  (input planes 112; residual width, policy channels, value/moves channels,
  and attention/embedding/hidden widths derived from the network).
- 3x3 convolutions and the convolution policy head use diagonally-rescaled
  Winograd F(4x4,3x3) (36-slice batched SLM GEMM + fused input/output/SE
  transforms) for ResNet towers when native FP16 is available; otherwise the direct
  implicit-GEMM `conv3x3_direct` kernel is used. In FP16 mode, C<=192
  (`winograd_out_se_32`/`128`/`192`) with SE K<=64 (multiple of 8) uses the
  single-dispatch fused output+SE transform; wider/FP32 SE blocks use the
  pipelined `winograd_out_gap` + `se_fc` + `se_apply_wino_in` path (with
  `se_unit.comp` fallback when scratch tensors are omitted). Winograd buffers
  are sized for the widest of the 112-channel input transform, residual width,
  and conv-policy width. fp16 stores use `packHalf2x16Clamped` /
  `to_f16_clamped` (finite clamp, NaN -> 0).
  Attention QK clamps logits (+/-131008) and maps NaN to the masked value
  before clamp; softmax64 and layernorm include NaN/Inf guards. Subgroup
  kernels (17 of 53 shaders using `GroupNonUniform` operations) require
  supported subgroup sizes (8/16/32) and full subgroups; 20 additional
  SLM/Winograd fast-path kernels opportunistically pin the resolved subgroup
  size (`pin_subgroup_size`) when `VK_EXT_subgroup_size_control` and
  VUID-02756 bounds allow it, degrading cleanly to unpinned otherwise.
- Performance: native-FP16 paths select SLM GEMMs (`gemm_f16_slm`,
  `_small`, `gemm_f16_tinym`), fused Q+K policy projection,
  `policy_attn_qk_f16`, single-pass `layernorm_f16`, fused `attn_fused` when
  head depth is 32 (zero [NB*H][64][64] DRAM buffer), and fused/dynamic SE
  unit kernels; replay cache and 2-slot pipelining remove per-batch
  descriptor/command-record overhead. `attn_qk_softmax` tiles runtime head
  depth (multiple of 8 <= 1024) through its 8 KiB shared K tile, and `attn_av`
  tiles output depth in 32-channel workgroups (4 KiB shared V tile) for
  arbitrary runtime depth (including deep policy encoders at depth 256).
- Extended parity (`vk_extended_check`, 33 cases) gates Q/D <= 2e-2, legal
  policy softmax <= 1e-2, top1_mismatch==0, finite/wdl_sum/legal and
  `!r.kl_negative` (`kl_neg==0`); worst raw_pol/M/KL divergence are reported
  diagnostics only (not gated).

Build and tests:
- Requires C++20, meson/ninja, a Vulkan 1.3 header set (system or
  `-Dvulkan_include=<dir containing vulkan/vulkan.h>`), and `glslc` on PATH
  (or found by meson; shaders rebuild via depfiles when lc0_common.glsl/
  winograd_common.glsl/shaders change). Example Windows static release
  configure:
  `meson setup build --buildtype=release -Dvulkan=true
  -Dvulkan_include=<path/to/vulkan/include> -Dgtest=true -Dblas=true
  -Dnative_arch=false` (reuse local zlib/etc subproject junctions as needed;
  `meson compile -C build lc0 vk_common_test vk_conv_test vk_conv_attn_test
  vk_attention_body_test vk_extended_check`). Tests use env `VK_TEST_CONV_WEIGHTS`,
  `VK_TEST_CONV_ATTN_WEIGHTS`, `VK_TEST_ATTENTION_BODY_WEIGHTS` and the three fork INT8 paths
  `VK_TEST_FORK_INT8_WEIGHTS` (conv ResNet), `VK_TEST_CONV_ATTN_FORK_INT8_WEIGHTS`,
  `VK_TEST_ATTENTION_BODY_FORK_INT8_WEIGHTS`; `meson test -C build --suite vulkan
  --no-rebuild --print-errorlogs` runs the four gtest suites.
- Validation status: local Windows development ran on Intel Iris Xe with 0
  instance validation layers available; local gates are `spirv-val
  --target-env vulkan1.3` on all 53 compiled shaders, 0 `OpSpecConstant`,
  unit/parity tests (`VkCommon`, `VkConv`, `VkConvAttention`, `VkAttentionBody`), 13-net parity
  against `blas` FP32 across both `vulkan-fp16` and `vulkan-fp32`, and
  bounded waits. `vk_extended_check` runs eigen vs Vulkan parity on 14 FENs
  at B=1 and batches B=2,7,32,256 plus default-options B=1/2 (33 lines). The gtest suites also build synthetic
  non-default-dimension nets for all three families (e.g. Conv C=64/96/128 with
  SE K=16/64/72, ConvAttention C=64/160/192 with SE K=16/24/40 and policy d_model 48,
  AttentionBody head depths 16/32/64/128 with embedding 96 != d_model, policy embedding 48 /
  d_model 24, independent value/moves hidden sizes) and the generic SE unit
  kernel covers non-transposed/transposed layouts at arbitrary C/K;
  representative synthetic variants (Conv C=96/C128+K64, ConvAttention C=160, AttentionBody head
  depth 16/32) were additionally cross-checked against eigen parity on 14 FENs
  at B=256.
