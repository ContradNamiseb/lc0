vulkan backend for lc0 (fp16 storage, FP32 accumulation/math). File map:

1. network_vulkan.h/.cc -> VulkanNetwork, VulkanNetworkComputation, options,
   factory validation, registration (`vulkan-fp16`, `vulkan-auto`,
   `vulkan-int8` rejection), T74/T79/T1 layer dispatch and network teardown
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
9. vulkan_weights.h/.cc -> strict T74/T79/T1 raw weight validation (rejects
   INT8 encoding=5, non-finite/overflowing weights/biases/LN values, bad
   dims/formats, unexpected tensors) and CPU fp16/BIAS repacking into
   64-byte aligned weight tensors, including Winograd-transformed and
   transposed SLM GEMM weight layouts for native FP16.
10. vulkan_common.h / vulkan_loader.h/.cc -> RAII Vulkan handles, dynamic
    loader (`VK_NO_PROTOTYPES`, no SDK link dependency), Device/Instance and
    pipeline/pipeline-cache wrappers.
11. shaders/ -> 26 GLSL compute shaders (15 baseline + 11 native-FP16 fast
    paths), lc0_common.glsl / winograd_common.glsl shared helpers and meson
    glslc rules (depfiles, no specialization constants).
12. readme.txt -> this file.

Supported networks (LINEAR16 / fp16 weights only):
- T74 (`NETWORK_SE_WITH_HEADFORMAT` + `POLICY_CONVOLUTION`, e.g. 744021):
  input 112, residual 128, policy 80, value 32, moves 8; SE C=128, K=32.
- T79 (`NETWORK_SE_WITH_HEADFORMAT` + `POLICY_ATTENTION`, e.g. 791556/T79):
  input 112, residual 192, policy attention head d_model=256; SE C=192, K=32;
  attention QK 64x64 dense per head with promotion logits and policy map.
- T1 (`NETWORK_ATTENTIONBODY_WITH_HEADFORMAT` + `INPUT_EMBEDDING_PE_MAP` +
  `POLICY_ATTENTION`, e.g. t1-256x10-distilled-swa-2432500): non-empty encoder
  stack (reference net has 10 blocks), 8 heads, d_model=256 (head dim 32),
  DFF=1024, Mish embedding/attention policy, RELU_2 FFN, SWISH smolgen chain
  (C=256/2048 LayerNorm, eps 1e-3 LN/1e-6 encoder), input gating, WDL value
  head and moves-left head.
- Requirements enforced at factory construction: input CLASSICAL_112_PLANE,
  output WDL (raw 3-logit value head, softmax computed on host), moves-left V1,
  default activation RELU (T74) or MISH (T79/T1); attention-policy requires
  MISH; attention-body requires PE_MAP input embedding, RELU_2 FFN and SWISH
  smolgen. Value classical, non-`"winner"` value heads, policy non-vanilla
  heads, missing moves-left, multi_stream, and unsupported formats are
  rejected. Factory checks happen before GPU work.

Options (all options are read unconditionally and type-checked; defaults):
- `gpu` (int, 0): physical Vulkan device index.
- `max_batch` (int, 256), `min_batch` (int, 1), `opt_batch`
  (int, clamp(80, min_batch, max_batch)); validated positive/order.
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
  every batch from scratch. `debug_dump` (bool, false) is accepted and read
  for compatibility (no-op).
- `LC0_VULKAN_PROFILE=1` (environment, optional debugging): enables GPU
  timestamp queries around every kernel; when profiling, batches serialize
  under the eval lock and `~VulkanNetwork` prints per-kernel us/batch shares
  to stderr. Off by default (no query-pool overhead, replay cache active).
- `vulkan-auto` selects `vulkan-fp16` (priority 100/99: `vulkan-auto` ties
  `opencl` 100 and is below `sycl-auto` 132 / `sycl` 131 / `sycl-fp16` 130 /
  `onednn` 110 / `metal` 105; `vulkan-fp16` 99 below those).
- `vulkan-int8` always rejects with a clear message; INT8/fork INT8 networks
  are rejected (LINEAR16 weights only), including the T1/T74/T79 fork INT8
  files. The weight validators also reject encoding=5 and non-finite/overflowing
  fp16 weights (post-fold fp16 weights must be finite and <= 65504; other
  validated tensors such as biases/LN values must be finite).

Subgroup auto-select and device limits:
- Subgroup auto-select and performance defaults:
  - auto default (when `subgroup_size` is absent) prefers SG=16 (then 32, 8)
    on native-FP16 devices (shaderFloat16 + storageBuffer16BitAccess) and for
    T1 attention-body networks; SG=8 (then 16, 32) on non-FP16 fallback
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
  Iris Xe (T1 B=32 ~31 nps / 1033 ms, B=256 ~30 nps / 8676 ms vs SG8/SG16
  ~170-200 nps); avoid SG32 unless a device requires it.
- Device validation (`ValidateKernel`): local size <= max workgroup invocations
  and maxComputeWorkGroupSize[0], bindings <= per-stage/per-set storage
  buffers, shared bytes <= maxComputeSharedMemorySize, subgroup kernels use
  supported sizes and satisfy full-subgroup/required-size feature rules,
  active subgroup size * maxComputeWorkgroupSubgroups >= local_size_x.
- All arena bindings are validated in 64-bit on the host against buffer size,
  maxStorageBufferRange and the <1 GiB arena cap before recording each
  dispatch. `kDefaultArenaRange = (1<<30)-64` (strictly below 1 GiB, 64-byte
  aligned); maxArenaRange = min(maxStorageBufferRange, cap). The host-side
  <1 GiB/buffer-range checks are mandatory on Intel because 4 GiB storage
  range/buffer wrapping is a driver hazard; T1 B=256 weights + activations +
  io is ~205.2 MB (max_batch=256), validated by tests.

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
  FP32 accumulators (every 16/32 K steps for SLM GEMM, Winograd kernels,
  attention QK/PV), with finite-sanitizing clamps before every store/flush so
  extreme inputs saturate finitely instead of producing Inf/NaN. Softmax,
  bias/scale, WDL and moves-left math stay FP32.
- Tensors are NHWC fp16 tokens `[N][64][C]` with `C` padded to a multiple
  of 8 (T74: input 112, residual 128, policy 80, value 32, moves 8).
- 3x3 convolutions use diagonally-rescaled Winograd F(4x4,3x3) (36-slice
  batched SLM GEMM + fused input/output/SE transforms) for T74/T79 when
  native FP16 is available; otherwise the direct implicit-GEMM
  `conv3x3_direct` kernel is used. fp16 stores use `packHalf2x16Clamped`
  (finite clamp, NaN -> 0); `sanitize_finite` guards FP16 accumulator flushes.
  Attention QK clamps logits (+/-131008) and maps NaN to the masked value
  before clamp; softmax64 and layernorm include NaN/Inf guards. Subgroup
  kernels (21 of 26 shaders, including SLM GEMM, Winograd, fused attention,
  FP16 layernorm/policy QK) require supported subgroup sizes (8/16/32).
- Performance: native-FP16 paths select SLM GEMMs (`gemm_f16_slm`,
  `_small`, `gemm_f16_tinym`), fused Q+K policy projection,
  `policy_attn_qk_f16`, single-pass `layernorm_f16`, fused `attn_fused`
  (zero [NB*H][64][64] DRAM buffer) and single-fc1/fc2 `se_unit`; replay cache
  and 2-slot pipelining remove per-batch descriptor/command-record overhead.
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
  `meson compile -C build lc0 vk_common_test vk_t74_test vk_t79_test
  vk_t1_test vk_extended_check`). Tests use env `VK_TEST_T74_WEIGHTS`,
  `VK_TEST_T79_WEIGHTS`, `VK_TEST_T1_WEIGHTS` and the three fork INT8 paths
  `VK_TEST_FORK_INT8_WEIGHTS` (T74), `VK_TEST_T79_FORK_INT8_WEIGHTS`,
  `VK_TEST_T1_FORK_INT8_WEIGHTS`; `meson test -C build --suite vulkan
  --no-rebuild --print-errorlogs` runs the four gtest suites.
- Validation/CI status: local Windows development ran on Intel Iris Xe with 0
  instance validation layers available; local gates are `spirv-val
  --target-env vulkan1.3` on all 26 shaders, 0 `OpSpecConstant`, unit/parity
  tests, and bounded waits. `.github/workflows/vulkan.yml` builds Linux and
  runs the Vulkan suite on lavapipe with `VK_INSTANCE_LAYERS=
  VK_LAYER_KHRONOS_validation` and fails on `Validation Error`/`VUID-` log
  lines (CI/lavapipe/validation layers were not executed in this local
  session), plus a Windows build/`spirv-val` job. `vk_extended_check` runs
  eigen vs Vulkan parity on 14 FENs at B=1 and batches B=2,7,32,256 plus
  default-options B=1/2 (33 lines).
