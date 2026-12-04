# DirectML backend — ownership & call-graph map (stage 2, codex-sol #835)

Target: `src/neural/backends/directml/` on `fix/dmlx-readiness`. Goal per #835:
a reviewer can trace one request and one allocation from creation to destruction
without guessing. Contracts match CUDA's shape; D3D12/DirectML semantics match
the API, not CUDA. Where the two diverge, it is marked *intentional*.

## 1. File-level CUDA -> DML map

| CUDA (`backends/cuda/`) | DirectML (`backends/directml/`) | Notes |
|---|---|---|
| `network_cuda.cc` | `network_directml.cc` | factory validation, ctor/topology, forwardEval, computation class |
| `inputs_outputs.h` | `inputs_outputs.h` | per-slot staging/outputs/recording (see §3 ownership table) |
| `layers.h` / `layers.cc` | `layers.h` / `layers.cc` | BaseLayer/EncoderBlock/heads; DML compiles graphs, CUDA launches kernels |
| `cuda_common.h` | `dml_common.h` | device/queue/recorder context, arenas, descriptor pool |
| `kernels*.cu` | `shaders/*.hlsl` + embedded `*_shader_source.h` | see §6; HLSL is canonical, headers are generated verbatim |

*Intentionally absent*: CUDA's conv/SE tower classes — this backend accepts
attention-body and KDA-hybrid formats only (factory throws otherwise).
*Intentionally absent*: CUDA multi-stream mode — see §5, `GetThreads()==1`.

## 2. One request, start to finish

```
lc0 --backend=directml
  BackendManager::CreateFromParams
    -> NetworkFactory::Create("directml", weights, opts)        [factory.h]
      -> MakeDirectMlNetwork<float|DmlHalf>                     validation only
         -> DirectMlNetwork ctor:
              ctx_.Init (adapter pick, device, DML device, recorder,
                        ONE command queue, descriptor pool, upload list)
              options parse (max_batch/min_batch/slots... capture default on)
              arena sizing -> Create: weight_arena_, tensor_arena_,
                        scratch_arena_, transient_arena_, smolgen_arena_
              build layers into network_ (order below) -> weights staged in
                        DmlWeightUploader (CPU-owned copies, addresses fixed)
              FlushWeights: ONE upload list -> Execute -> upload-fence wait
              zero-clear tensor/scratch (upload list + fence wait)
              PRECOMPILE: per ladder rung b: per layer EnsureCompiled(b)
                        -> ALL dml::Graph compiles + binding-table creates
                        (VOLATILE flag; nothing may compile after dispatch)
              eager EnsureCaptured(io0, b) for the pre-allocated io (first
                        list + recorded rebind set; other ios capture lazily)
  Per evaluation (classic search, one thread at a time per network):
    NetworkAsBackend -> NetworkComputation (wrapper.cc)
      NewComputation -> GetInputsOutputs: pops free-list front (FIFO: an io
                        released while its sibling is pinned comes back to the
                        SAME holder next -- the routing test exploits this)
      AddInput x N   -> writes expanded planes into io->input_mapped_
                        (per-io, mapped upload). One-shot: no reset after
                        ComputeBlocking; a computation = one batch.
      ComputeBlocking -> forwardEval(io, batch) = 4 named phases (stage 5):
        resolveLadderBatch: batch = max(min_batch); round UP to ladder rung;
                       reject > max_batch; zero the padding tail (lock-free)
        [eval_lock_ held for the three phases below -- why: §4]
        recordOrReplay: gate first (CompiledForBatch per layer, stage 5)
                      capture: EnsureCaptured(io,b)  (records once per io+rung)
                       -> re-apply THIS io's DmlRebindEntry list (Bind* only)
                       -> list = captured (already Closed)
        legacy path:  Reset io's list -> recordEvalInto(...) binds+records
                      every dispatch fresh -> Close
        submitAndWait: Execute -> Signal(io->fence_) -> WaitForFence
        finishEval (post-fence): LC0_DUMP_BODY stage dumps + CPU WDL softmax
        (GetDVal reads the softmaxed triplets from io->value_mapped_)
      GetQVal/GetDVal/GetPVal/GetMVal -> read io->*_mapped_ (host-visible)
      ~Computation -> ReleaseInputsOutputs (push_back; GPU work already done
                      behind the fence wait -- free-list reuse is only ever
                      after completion, per the lock + wait above)
```

Layer order inside `network_` (topology contract):
`[0] AttentionBody (preprocess HLSL + embedding gemm + encoders[EncoderBlock x
KDA|MHA] + final LN)` -> policy `AttentionPolicyHead` -> `PolicyMapLayer` ->
`ValueHead` -> optional `MovesLeftHead` (fused single graph, #830).

## 3. Mutable device objects: owner / users / fence boundary

| Object | Owner | Mutated by | Fence boundary |
|---|---|---|---|
| device, queue, IDMLDevice, recorder | `DmlDeviceContext` (network member) | init only | n/a |
| descriptor heap (`DmlDescriptorPool`) | `DmlDeviceContext` | `TakeCpu` at table creation (load only; no Reset ever — comment at dml_common.h corrected) | slots pinned for process life |
| `weight_arena_` | network | upload once (FlushWeights, upload-fence) | read-only after load |
| `tensor_arena_`, `scratch_arena_`, `transient_arena_`, `smolgen_arena_` | network — SHARED across ios | every eval's dispatches | ordered by queue FIFO + the per-dispatch global UAV barrier inside eval_lock_ |
| compiled graphs (`*_compiled_` maps), binding tables (`ctx.tables_`, one per op) | network (tables live in the op's entry) | `Bind*` CPU-side at record AND at every replay re-bind (§4) | contents authoritative at execution time (VOLATILE) |
| `input_upload_/input_mapped_`, `policy_gpu_`, `value_gpu_`, `moves_left_gpu_`, `*_readback_`, command list/allocator, `fence_` + event, `captured_` | **InputsOutputs (per-io)** | AddInput (host); list copies (GPU) | io returned to pool only after fence completion |
| `InputsOutputs` themselves | network's free list | create-on-demand, never destroyed while pinned | — |

## 4. Binding & capture contract (stage-1 outcome, #839/#841)

Compiled ops run with `DML_EXECUTION_FLAG_DESCRIPTORS_VOLATILE`: one table per
op, rewritten CPU-side before every execution. Consequences, all enforced
under `eval_lock_` (which therefore also serializes rebind-vs-execute and must
NOT be removed — per #835):

* First run of a (io, rung): record = Bind*(this io) + RecordDispatch; the
  dispatch list is then Closed and frozen inside that io's `captured_`.
* Replay: `RebindCaptured` re-applies the io's own stored `DmlRebindEntry`
  vector (the exact pointers it recorded with), THEN executes the frozen list.
  Without the re-bind, a different io's capture re-binding the same table
  steals this io's outputs — reproduced field-wise in #840, gate in
  `MultiIoCapturedDescriptorLifetime`.
* Hand-written HLSL kernels take part in neither hazard: their bindings are
  root parameters baked into the command list, and an io's captured list bakes
  that io's own buffer addresses -> replay-safe by construction. Only DML op
  tables are shared, hence only they need re-binds.
* fp16: compiled, refused at load (`allow_broken_fp16` only) — unchanged.

## 5. Threading posture

`GetThreads()==1` is truthful today: tensor/scratch/transient arenas and the
binding tables are network-shared; `eval_lock_` spans the whole eval including
the fence wait (required while §4's shared tables exist). A future
concurrent-eval design must move ALL per-eval mutable state together (arenas +
tables + command state) into per-execution contexts — not one field at a time
(#835 stage 3 note; depth beyond 1 also needs the memory cost recomputed:
transient alone is 256 MB per context).

## 6. Hand-written HLSL inventory (8 pairs; canonical source = .hlsl)

| Shader | Entry(ies) | Bound addresses | Replay note |
|---|---|---|---|
| `attention_preprocess` | AttentionPreprocess (modes 0/1/2) | arenas only | baked, per-io list |
| `kda_recurrence` | KdaRecurrence | arenas only | same |
| `kda_local_conv` | KdaLocalConv | arenas only | same |
| `kda_rms_gate` | KdaRmsGate | arenas only | same |
| `layer_norm` | LayerNorm | arenas only | same |
| `mha_transpose` | MhaTransposeSplit / MhaTransposeMerge | arenas only | same |
| `policy_finalize` | PolicyFinalize | arena in, `policy_gpu_` out (io!) | per-io baked -> per-io correct |
| `smolgen_bias` | SmolgenBias | arenas only | same |

Pair-sync rule (#835 stage 6): edit `.hlsl`, regenerate the embedded header;
never hand-edit one side. ENFORCED mechanically by
`DirectMlShaderMirror.EmbeddedHeadersAreVerbatimMirrorsOfHlsl`
(test_kda_parity_directml.cc): it reads all eight pairs from the source tree,
extracts the `R"HLSL( ... )HLSL"` payload, normalizes line endings, and
requires byte equality with `shaders/<name>.hlsl`. The audit that wrote this
rule found two pairs already drifted (comment blocks in `mha_transpose` and
`smolgen_bias` had diverged between header and source while their code
sections were identical); both headers were regenerated FROM the .hlsl per
the rule, and the parity suite (MHA/smolgen nets) confirmed the regeneration
inert — the drifted text was documentation only.

## 7. Layer inventory, contracts, and parity evidence (#835 stage 6)

`DebugName()` (layers.h, stage 6) is the stable diagnostic identity used by
the record-time gate, throws, and (stage 7) trace markers. Byte contracts
below are per-sample sizes at fp32; graphs are compiled per ladder rung, and
`EnsureCompiled` records each graph's exact output byte totals in its
`DmlCompiledOp` (the `Compile({...}, {bytes...})` argument), which is what
`DML_BUFFER_BINDING` is bound with — there is no second copy of any size to
drift.

| DebugName | Graph maps (per rung N) | Inputs (per sample) | Outputs (per sample) | Parity evidence |
|---|---|---|---|---|
| `fc` | `compiled_` | K floats | M floats | ladder nets via conv-free stacks (no production user today) |
| `embedding` | `compiled_` | K floats | C floats | MovesLeftHead nets: `MatchesBlasOnMhaMlhNet`, `ComputationContractEdges` (MLH) |
| `policy-map` | `compiled_` | 4184 logits | 4288+82 probs | every attention net (`*` suite-wide; bitdiff reports) |
| `attention-body` | `compiled_` (+`pre_compiled_` when PE_DENSE), encoders | 112 planes x64 | emb x64 | `FullRealistic_*`, `MatchesBlasOnPeDenseWithEncodersNet` |
| `mha-encoder` | qkv, attn, tail1, tail2 (+4 smolgen graphs iff `has_smolgen_`) | emb x64 | emb x64 | `FullRealistic_MhaNoSmolgen`/`_MhaSmolgen`, `MatchesBlasOnSmolgenMhaNet` |
| `kda-encoder` | proj, tail1, tail2 | emb x64 | emb x64 | `MatchesBlasOnKdaMhaNet`, `MatchesBlasOnKdaSerpentine*`, kda_recurrence_test (4) |
| `attention-policy-head` | `compiled_[N]` + `compiled_[-N-1]` (wqk/scores), encoders | emb x64 | 4184x64+82 | `MatchesBlasOnWidePolicyEncoder*` (policy encoders), `*PolicyDModelWiderThanBody*` |
| `value-head` | `compiled_` | emb x64 | 3 (WDL) or 1 (classical) | WDL: all WDL nets (softmax in `finishEval`); classical: `MatchesBlasOnClassicalValueNet` |
| `moves-left-head` | `compiled_` | emb x64 | 1 | `MatchesBlasOnMhaMlhNet`, `ComputationContractEdges` (GetMVal) |

Coverage required by #835 item 6 — all eight families have at least one
dedicated test above; smolgen additionally covered by
`FullRealistic_Everything`. FP16 remains guarded-broken (explicit non-goal).

Tensor-slot rotation / temporary overlaps (`recordEvalInto`'s
`tensor_mem[3]` cycle, `buffer1|buffer2` scratch halves, `ln_scratch` upper
half, `SmolgenBase` fixed offsets) were re-audited stage 6 with the stage-1
bitdiff evidence: all six report suites still zero-diff under capture on and
off — the overlap layout is unchanged by stages 3-5 by construction (the
record body moved verbatim into `recordEvalInto`).

## 8. Diagnostics & tracing (stage 7)

**Naming map** (what a capture tool / debug layer sees; all via
`detail::SetDebugName`, moved to dml_common.h so arenas and heaps can use it
too):
- `lczero-dml-device`, `lczero-dml-queue`, `dml-descriptor-heap`
- arenas: `dml-arena-weights|tensors|scratch|transient|smolgen`
- per io (M = io id from `GetInputsOutputs`):
  `dml-io<M>-{allocator,command-list,fence,input-upload,input-gpu,policy-gpu,
  policy-readback,value-gpu,value-readback,movements-gpu,movements-readback}`
- captures (one per io x rung): list `dml-io<M>-cap-b<B>`, allocator
  `dml-io<M>-cap-b<B>-alloc`
- captured DML operator graphs carry the same rung labels from stage 4.

**Correlation log**: `LC0_DML_TRACE=1` emits one line per phase per eval —
`[dml-trace net<N> io<M> tid<T> b<B>] enter|locked|replay|record|submit
fence=K|fence-complete K|done`. `enter` shows the REQUESTED batch, later
lines the rounded-up rung (the round-up is visible as the mismatch). The same
flag wraps command-list recording in `BeginEvent/EndEvent` markers
(`upload`, each layer's `DebugName()`, `readback`) so a PIX-style capture
sees the layer timeline inside the very list whose name pins io + rung.
Silent and zero-cost when the variable is unset.

**Perfetto/NVTX**: build with `-Dtrace_library=perfetto` (or `nvtx`);
`LCTRACE_FUNCTION_SCOPE` in `ComputeBlocking` matches the CUDA backend
(network_cuda.cc), so both backends' CPU scopes align in one trace. The
option is off by default — no production spam, no dependency.

**LC0_DUMP_BODY** now writes from a per-network `body_dumps_` vector handed to
layers through `DmlExecScope::body_dumps`; two live networks cannot mix
stage files anymore (the old process-global vector is deleted).

## 9. Known open items feeding later stages

* (stage 7 done) LC0_DUMP_BODY is per-network now; see section 8.
* Report* helpers attribute lines to the helper, not the caller — stage 8.
* No debug-config build wired in yet — stage 9 gates on release+debug.
* eager pre-capture covers the constructor's io only; lazily created ios
  capture on first use — legal (no DML object creation mid-run; D3D12
  allocator/list creation at runtime is routine and VOLATILE re-binds are
  CPU writes).
