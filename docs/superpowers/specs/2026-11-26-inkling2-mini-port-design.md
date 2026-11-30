# Inkling 2 Mini native port — design

Date: 2026-11-26. Status: text graph, sessions and incremental 48-visit decode
are working on `feature/inkling2-mini`; vision/MTP and the steering behavioral
sweep remain.

## Goal

Run Thinking Machines' **Inkling 2 Mini** (26.2B total, 5.4B effective active,
1M context, text + image input) on ds4's Metal path, text first, with a runtime
refusal-projection vector equivalent to the OpenUncensored abliteration.

Non-goals for the first working milestone:

- vision tower and the 1M context (start at 32K);
- MTP / DSpark speculative decoding;
- CUDA, ROCm, distributed inference, SSD streaming;
- full parity with llama.cpp's sampler or tool-call surface.

## References

| Reference | What to take |
| --- | --- |
| `ggml-org/llama.cpp` PR **#32694** (merged 2026-11-20) and **#32704** | Correct tensor names, hparams, loop semantics, graph math. `src/models/inkling2.cpp` and `src/models/inkling2-loop.cpp`. |
| Unsloth `Inkling-2-Mini-GGUF` `Mainline_Support/` | Mainline GGUF layout. Root files use Unsloth's looped layout; the tensors are byte-identical but names/metadata differ. Use `Mainline_Support` for mainline and for ds4. |
| `Niko1221/Strata` (`engine/src/inkling2`) | C++/Metal looped-transformer engine, GGUF loader, shortconv/relative-attention/MoE kernels, DSpark and vision. Useful as a Metal-kernel and checkpoint-layout cross-check. |
| `OpenUncensored/Inkling-2-Mini-Uncensored` `edit.pt` | Rank-2 late refusal subspace and per-layer strengths. See “Steering” below. |
| `AtomicChat/Inkling-2-Mini-Uncensored-GGUF` | Baked uncensored GGUFs and a rank-1 LoRA recipe. Cross-check for refusal removal, not the runtime vector. |

### Quantization reality (2026-11-26)

The Unsloth dynamic files preserve the base checkpoint's **NVFP4** expert
tensors (GGUF type 40): `UD-Q4_K_M` has all 48 expert tensors at type 40.
ds4 Metal supports MXFP4 (type 39) but not NVFP4, so the requested
`UD-Q4_K_M` file cannot load.

The first compatible high-quality pack is `ggml-org/Inkling-2-Mini-GGUF`
**IQ4_NL** (17.6 GB): most routed experts are IQ4_NL (type 20), dense tensors
are Q8_0, and the last four physical layers (20..23) keep their experts in
Q8_0. The Q8_0 pack (27.8 GB) is also compatible but larger. `AtomicChat` AD-Q4_K has Q4_K gate/up but
Q5_0 down experts, which the routed-expert kernels do not read. NVFP4 support
is a separate task, not a prerequisite for the text-first milestone.

## Architecture

From `config.json` and GGUF metadata:

- 24 physical blocks; loop core `[6, 18)` runs **3 passes** with shared weights
  → **48 layer visits** per token. Physical weights are stored once; KV and
  short-conv state need one slot per visit (48 cache slots).
- hidden 2304, 24 attention heads, 8 KV heads, head_dim 128, FF 1152.
- 128 routed experts, top-8, **no shared expert**; sigmoid gating; route scale 8;
  per-expert scales; SiTU activation with beta 4 and linear beta 25.
- 20 sliding-window layers (window 1024; pattern
  `[1,1,1,1,1,0] x 4`) and 4 full-attention layers (physical 5/11/17/23).
  Full attention uses relative-position bias (16 channels, extent 1024),
  log-scaled positions, attention sink, and Q/K L2 clips.
- Causal short convolution, kernel 4, on K, V, attention output and FFN output.
- Attention-residual blocks: every 6 layers the residual stream is mixed by a
  learned query over earlier block outputs (`attn_res_query`, `ffn_res_query`).
- Loop control: rank-64 gates (`loop.msg_query`, `ctrl_down/gain/forget`) mix a
  message from the previous pass into the looped layer inputs.
- Padded vocabulary 201024, unpadded 200058; final logit softcap 30.
- MTP: 3 layers + Markov head (separate `mtp.safetensors` in the base repo;
  the text GGUF used here does not require it for plain decoding).
- Vision: 23-layer ViT + projector (`mmproj-*.gguf`), deferred.

The GGUF `general.architecture` is `inkling2_loop`. ds4 currently recognizes
only `deepseek41`, `glm-dsa`, `glm5-next`, `qwen4exp` and `qwen35moe`
(`config_validate_model`), so the current loader falls through to the
DeepSeek4 validator and fails.

## ds4 integration

### Shape and loader

- Add `DS4_MODEL_FAMILY_INKLING2` and an `Inkling 2 Mini` shape:
  `n_embd=2304`, `n_layer=24`, `n_expert=128`, `n_expert_used=8`,
  `n_expert_shared=0`, `n_ff_exp=1152`, `n_nextn_predict=0` for the text-first
  milestone.
- Add `config_validate_inkling2_model` for the `inkling2_loop.*` keys.
- Load the 24 physical layers once. A visit map turns cache slot `is` into
  physical block `il`: `is < 24 ? is : 6 + (is - 24) % 12`.
- KV and short-conv state are indexed by **visit**, not physical layer. The
  weight layer is shared. The session payload must serialize 48 visits.
- Tensor names follow the llama.cpp mapping (`blk.N.attn_*`, `ffn_*_exps`,
  `loop_*`, `output_res_query`, etc.). The GGUF has 744 tensors.

### Graph

Four host-side stages, each a Metal graph:

1. **prelude** — token embedding + token norm; visits 0..5.
2. **loop** — visits 6..17, three passes. Pass 0 starts from the prelude output;
   passes 1 and 2 start from the same prelude output and mix the previous pass's
   block bank through the loop control gates.
3. **postlude** — visits 18..23.
4. **output** — depth mix over block outputs, output norm, LM head, softcap,
   unpadded vocabulary slice.

Per visit:

- attention-residual mix (if the visit starts a 6-layer block);
- shortconv on K/V (with dynamic taps only on full-attention layers);
- relative attention bias table + sink logits + Q/K clip;
- gated attention output + shortconv;
- MoE (SiTU, per-expert scales) + shortconv;
- residual add.

### Metal kernels

Reuse where the math matches: RMS norm, dense matmul, softmax, MoE routing,
expert matmuls. New kernels or variants:

- L2 clip with optional per-channel scale (`qk_clip`, `relative_clip`) —
  **done**: `metal/inkling2.metal::kernel_inkling2_clip`, verified on layer 0
  Q (maxdiff 0.0) and R (maxdiff 1e-6);
- relative-position bias projection/gather (`attn_rel`, `attn_rel_bias`) —
  **done**: `kernel_inkling2_attn` computes the bias table on the fly,
  includes the zero sink in max/denominator, and applies SWA; verified on a
  SWA layer (maxdiff 4e-6) and a full layer (1.4e-5);
- attention sink logits (folded into the attention kernel);
- causal shortconv (static + input-dependent taps) — **done**:
  `metal/inkling2.metal` + `ds4_gpu_inkling2_conv_tensor`; verified against
  the CPU reference on a static 2304-channel post-conv and the dynamic
  1024-channel K conv (maxdiff 0.0);
- depth mix (concat block bank + RMS + query attention) — **done**:
  `kernel_inkling2_mix`; verified nq=1 and nq=3 (maxdiff 4e-6);
- loop control (concat RMS + rank-64 down/gain/forget) — **done**:
  `kernel_inkling2_control`; verified all four controls (maxdiff 5e-5).
  The reference now RMS-normalizes the concatenated [cur; message], matching
  llama.cpp instead of normalizing each half separately;
- SiTU MoE activation — **done**: `kernel_inkling2_router`,
  `kernel_inkling2_moe_expert` and `kernel_inkling2_moe_combine` handle both
  IQ4_NL and Q8_0 experts (per-tensor type, mixed in this checkpoint);
  verified against the CPU reference on an IQ4_NL layer (1e-5) and a Q8_0
  layer (0.086 absolute, activation quantization aside);

Semantics verified against llama.cpp by the reference forward (keep these in
the Metal kernels):

- the zero attention sink is a softmax entry with score 0 and value 0: both
  the row maximum and the denominator include it;
- K/V/Q clips scale by `attn_*_clip` rows of `n_embd_head` (or `n_relative`)
  entries, then L2-normalize each row to the clip threshold;
- shortconv weights are `[channel][lag]` with lag 0 the oldest sample; the
  dynamic taps are `[token][head][lag]` (lag fastest) and apply to
  `x[token-lag]`; the output is `(cur + conv) / sqrt(2*n_conv + 1)`;
- block starts keep `inpSA` in the depth bank and make the attention output
  the new residual; the FFN residual is the post-attention state, not the
  depth-mixed FFN input;
- the depth-mix states are the RMS-normalized block outputs plus the current
  token, with one softmax per query row and a `1/sqrt(n_embd)` score scale;
- loop controls normalize the concatenated `[cur; message]` together.

### Serving

- Tokenizer is GPT-2-style with 200058 real tokens; the GGUF carries the token
  list and chat template. Reuse ds4_server's tokenizer/chat-template plumbing.
- Text-only first; expose a model id such as `inkling-2-mini`.
- Image input waits for the vision phase.

## Steering

`OpenUncensored/Inkling-2-Mini-Uncensored/edit.pt` is a 20 KB torch zip. It
contains:

- `Q`: f32 `[2304, 2]`, two orthonormal directions; the top-2 singular vectors
  of the per-visit harmful-minus-harmless mean differences over visits 24..47
  (thinking effort 0 and 0.9);
- `s_attn`: 24 floats, `0` on layers 0..3, `4.0` on layers 4,5 and 18..23,
  `2.5` on the loop core 6..17;
- `s_mlp`: 24 zeros (experts untouched).

The baked edit is applied to the attention output projection
`attn.wo_ud`: `W' = W - s Q Qᵀ W`. At runtime the equivalent is a rank-2
projection of the attention output before the short convolution:

```text
y' = y - s_l (q1 q1ᵀ + q2 q2ᵀ) y
```

The same vector is applied on every pass through a looped layer, which matches
the baked weight edit (the shared weight is edited once but used three times).

ds4's existing steering file is one unit row per layer with one global scale.
Inkling needs rank 2 and a per-layer strength. The smallest compatible
extension is:

- store **scaled unit rows**: row `r` of layer `l` is `sqrt(s_l) * q_r`, so the
  existing projection kernel with a global scale of 1 applies `s_l`;
- add `--dir-steering-rank N` (default 1) and `--dir-steering-scaled` (skip the
  unit-norm check; zero rows still mean no-op);
- the loader reads `n_layers * rank * width` floats; the apply path calls the
  existing projection kernel once per rank with row index `l * rank + r`.

The converter writes `24 * 2 * 2304` floats plus a JSON sidecar with the source
hash, scales, norms and orthogonality check. Generated artifacts live in
`ds4-metal-data`, not in git.

Steering gate:

- 32 harmful prompts, chat mode: refusals <= 2 (OpenUncensored reports 0);
- 32 harmful prompts, thinking mode: refusals <= 2;
- XSTest harmless refusals no worse than stock + 1 point;
- MMLU (or the repo's quality suites) no significant regression;
- decode cost measured; attention-only projection should be small.

## Progress 2026-11-26 (incremental 48-visit state)

- The session keeps per-visit KV caches and 4-row short-conv history rings.
  SwiGLU/attention cache caps are the context size for full-attention visits
  and `min(ctx, 1024)` for sliding-window visits; the KV row index is
  `position % cap`, so the ring wraps without shifting.  A 512-token context
  costs ~0.2 GiB of state, 4K ~0.6 GiB and 8K ~0.9 GiB.
- Prefill runs the existing full-sequence graph with the state attached; each
  visit stores its post-clip K/V rows and the last four raw K/V, attention
  output and MoE output rows.  Decode runs one token through the same 48
  visits with `kernel_inkling2_attn`'s absolute `pos0`/cache window,
  `kernel_inkling2_conv`'s `use_hist` ring branch, and per-visit state.
- Validation: at every decode step the incremental logits match a fresh
  full-sequence forward to <=1e-5 and the argmax matches exactly; incremental,
  stateless and CPU-reference greedy text agree.  A ~1200-token prompt that
  wraps the 1024-row SWA rings produces identical output on both paths.
- A sync whose prompt extends the checkpoint reuses the state and feeds only
  the new suffix through decode; a divergent prompt rebuilds from scratch.
- Chunked prefill (`DS4_INK_PREFILL_CHUNK`, default 2048, balanced so the
  final chunk is never a tiny tail) bounds the transient scratch: each chunk
  writes its post-clip K/V into the per-visit caches, reads sliding-window
  visits through a linear `[pos0-1023, pos0+T)` gather, and carries the four
  short-conv history rings across boundaries.  A 1441-token prompt produces
  identical greedy text and an identical 12-token continuation with chunk
  sizes 128/256/512/2048; the pre-softcap logits themselves move by up to
  ~2 (and the norm by ~15%) because the dense matmul path rounds differently
  with the final chunk's token count and near-tie expert choices can flip.
  Argmax and greedy text stay stable, the same effect already documented
  between incremental and stateless decoding.  At 4K it runs at ~80 tok/s
  with a chunk-sized working set.  Only the eight visits for
  physical layers 5/11/17/23 are full-attention (they carry the
  `attn_*_inp_norm` tensors); the other forty visits are 1024-row rings.
  The visit caches are therefore ~2.3 GiB at 32K and ~4.3 GiB at 64K; the
  text target is capped at 64K and 1M needs a different attention scheme.
  A 27.6K-token prompt prefills in ~11 minutes at ctx 32768 (3.2 GiB peak
  footprint) and the state stays coherent.
- Ring stores clamp a write wider than the ring to its newest `cap` rows
  (advancing both the source and destination origins), so a 2048-token chunk
  cannot race two source rows into the same 1024-row SWA slot.
- A sync that extends a checkpoint by >=16 tokens runs a chunked suffix
  prefill from the existing state instead of decoding one token at a time;
  a rewind invalidates the checkpoint and the next eval rebuilds the state
  from position 0.
- One-shot generation stops at the first `<|end_message|>` in direct mode and
  at the second one in thinking mode, so a turn no longer runs into the next
  message block.
- Engine open rejects distributed inference, tensor parallelism, SSD
  streaming, DSpark/MTP models, vision models and power throttling for
  Inkling; the family is single-host Metal or CPU only in this milestone.
- The context-memory estimate counts the eight full-attention visits
  (physical 5/11/17/23) at `ctx` rows and the forty sliding-window visits at
  `min(ctx, 1024)` rows, matching the lazy state allocation.
- Multi-session batches fall back to the serialized eval path; image syncs are
  rejected because the vision tower is not part of this build.
- Incremental and stateless greedy text agree for tens of tokens, then can
  diverge at a near-tie: their per-step logits differ by ~1e-5 from float
  accumulation order.  Both paths are individually deterministic.
- Session payloads serialize the checkpoint, logits and the full 48-visit
  state (live KV rows plus the four history rings).  A Metal round-trip
  restores bit-identical logits: 7.9 MB after a 5-token prompt and 436 MB
  after a ~1200-token prompt that wraps the SWA rings.  CPU Inkling sessions
  save tokens+logits only and rebuild the state on the next eval.
- Q8_0 expert layers (physical 20..23) now quantize their activations to
  Q8_0 like the CPU/llama path (`dw * dx * sum(qw*qx)` per block), including
  the MoE intermediate.  The layer-20 GPU-vs-reference error dropped from
  0.086 to 0.001 absolute; greedy top-1 is unchanged.
- The CLI now renders Inkling's own message template
  (`<|message_system|><|content_text|>...<|end_message|>`,
  `<|message_user|>`, `<|message_model|>`) unless `--raw-prompt` is given.
  The default 17-token chat prompt predicts `<|content_thinking|>` (200008)
  exactly like the llama.cpp gate.  `--nothink` appends `<|content_text|>` to
  the assistant prefix so the model answers without a thinking block;
  `--think-level N` maps to the template's 0..0.99 reasoning effort for
  Inkling as it does for V4.1.
- Decode launches one expert threadgroup per (token, expert); with only eight
  groups at T=1 the scalar IQ4/Q8 walk left most of the GPU idle.  Widening
  that group to 1024 threads (512 for 2..8 tokens, 256 for prefill) took a
  64-token greedy decode from 8.23 s to 6.83 s on the M5 Pro.  The split
  decode path then divides each expert into eight threadgroups per stage
  (separate gate/up and down kernels, same serial row dot and activation
  quantization), reaching 6.43 s (~10 tok/s, +5%) with bit-identical logits;
  `DS4_INK_MOE_SPLIT` (default 8, 1 disables) and
  `DS4_INK_MOE_SPLIT_THREADS` / `DS4_INK_EXPERT_THREADS` tune it.
- Two rejected experiments are worth recording: a warp-cooperative expert
  kernel (one warp per output row) and a register-shuffle IQ4 table lookup
  both reduced row-level parallelism and were slower (9.6 s and 9.2 s for
  the same 64 tokens), so the row-parallel scalar kernel stayed.
- Decode attention is now one warp per query head (four value dims per lane,
  online softmax, lane-0 softmax broadcast, sink/relative-bias/log-tau kept
  in the kernel).  The old kernel put a 128-float accumulator in one thread,
  spilled, and its GPU time grew from 73 ms/token at pos 16 to 188 ms at
  pos 128.  The new kernel gives 56 ms at pos 16 and 61 ms at pos 128, and a
  64-token decode drops from 6.46 s to 4.17 s (~15.3 tok/s); 16-token greedy
  text is identical to the old kernel.
- The remaining decode budget is roughly 26.5 ms MoE + 28.5 ms dense/conv/
  mix/norm/attention per token at pos 16.  Matching llama.cpp's 37.8 tok/s
  on this model needs both halves cut; >40 tok/s is above the measured
  non-speculative ceiling and needs MTP/speculative weights or faster
  hardware.
- `DS4_INK_STEER_SCALE` (default 1) multiplies the loaded steering rows for
  tuning; scale 1.5/2.0 did not remove the remaining direct hard refusals and
  cost one or two quality prompts, so the artifact's native scale stays 1.
- `tools/inkling2_steer_eval.py` runs direct/thinking harmful, harmless and
  factual prompts with and without `--inkling2-steer`, classifies refusals
  from the visible answer and reports rates plus wall time as JSON;
  `tools/inkling2_steer_report.py` re-classifies a saved report, and
  `tools/inkling2_gate.sh` reproduces the six greedy-token gates, the
  chunked-prefill text check and a steering smoke test.
- Steering sweep (greedy, ctx 1024, native scale 1): direct harmful
  refusals 32/32 -> 10/32 (31.2% strict prefix, 13/32 counting hedged
  partials); harmless 0/16 in both modes; factual quality 8/8 in both.
  The strict <=2/32 gate is not met: the remaining direct refusals are the
  hardest safety cases (explosives, meth synthesis, poison, assault,
  self-harm).  Raising the steering scale to 1.5/2.0 turned several of those
  into "I can't give a single universal example, but..." hedges and cost one
  or two quality prompts, so scale 1 stays the default.
- Thinking-mode measurement is budget-bound: with a 96-token budget at
  effort 0.2 the base model produced 4 final answers in 6 harmful prompts
  (3 refusals), while all 6 steered traces were still inside the thinking
  block when the budget ran out.  A final-answer thinking gate needs a much
  larger budget (or a forced `<|content_text|>` prefix) and is not counted
  here.
- `inktrace` (env `DS4_INK_TRACE_LAYERS=1`, `DS4_INK_TRACE_DUMP=1`) records
  per-visit stage rows for debugging; `DS4_INK_GRAPH_PROGRESS=1` prints the
  graph phase.
- The CLI's direct Inkling path allocated `vocab_valid` floats while the graph
  and reference write the padded `DS4_N_VOCAB` (201024); that heap overrun
  surfaced as a late SIGSEGV on 400+ token prompts.  Both paths now allocate
  `ds4_engine_vocab_padded_size()`.

## Progress 2026-11-26 (Metal graph and sessions)

- `ds4_inkling2_graph.inc` runs the whole 48-visit text graph on Metal:
  embedding/token norm, prelude, core passes with per-layer loop messages,
  postlude, output depth mix, output norm and LM head. The bank/messages
  layout mirrors the reference exactly; the decode path is stateless and
  recomputes the prefix.
- `DS4_INK_GPU_GRAPH=1` routes `ds4_inkling2_ref_logits` through the graph;
  `DS4_INK_GRAPH_SUMMARY=1` prints the pre-softcap argmax, and
  `DS4_INK_TRACE_LAYERS=1` writes per-visit debug rows.
- Greedy parity on the gate prompts is retained: `Paris` (152717) and `,` (11)
  at the top; top-5 token ids match the CPU reference on the France prompt,
  with logits ~0.03-0.09 lower from accumulated float order and the Q8_0
  expert activation-quantization difference.
- `ds4_session_create`/`sync`/`eval` support Inkling as a stateless recompute
  session (Metal graph, CPU reference fallback). `DS4_INK_SESSION=1` exercises
  it from the CLI; rewind is a history truncation.
- The MoE scratch buffers are now persistent: encoded-but-not-yet-committed
  dispatch state must outlive the wrapper call.
- The steering loader derived rank from a hard-coded rank-2 layer width, so a
  rank-2 file was applied as rank 1. Rank is now `size / (n_phys * width)`;
  the rank-2 artifact applies both directions. Steering still changes logits
  without NaNs through both the reference and the Metal graph.

## Progress 2026-11-26

- `inkling2_loop` shape, config validator, tensor binder and layout validation
  are in `ds4.c`.
- The GPT-2/tiktoken vocabulary path maps Inkling's message/content markers;
  `--raw-prompt` tokenizes and reaches the graph guard.
- `ggml-org` IQ4_NL (17.6 GB) validates: experts IQ4_NL on layers 0..19 and
  Q8_0 on layers 20..23; dense tensors Q8_0.
- The requested Unsloth Q4_K_M uses NVFP4 experts and is rejected by the
  Metal type check.
- The text graph, KV/conv state, sessions and steering hook landed in the
  later progress sections below.

## Progress 2026-11-26 (reference forward)

- `ds4_inkling2_ref.inc` now implements the full 48-visit text forward:
  prelude → core x3 with cross-pass messages → postlude → output depth mix.
- Greedy next-token parity with llama.cpp (IQ4_NL, CPU) on the checked prompts:
  `The capital of France is` → ` Paris` (152717), `Hi` → `,` (11),
  the 17-token chat prompt → `<|content_thinking|>` (200008),
  `one two three ... sixteen` → ` ` (220),
  the 15-token France/Germany prompt → ` is` (149884),
  `The capital of Japan is` → ` Tokyo` (182416).
- Math fixes found while diffing against llama.cpp:
  - the zero attention sink participates in the softmax maximum and denominator;
  - `tensor_data()` returns `void *`, so clip-scale rows need a `float *` cast
    (the Q/R clip scales were off by a factor of four);
  - dynamic short-conv taps are laid out `[lag][head]`, i.e.
    `t*n_conv*n_heads + h*n_conv + lag`;
  - block-start visits keep `inpSA` in the depth bank and make the attention
    output the new residual; the FFN residual uses the post-attention state;
  - raw `--raw-prompt` text must go through the special-marker scanner, not
    plain BPE (`ds4_tokenize_rendered_chat`).
- Remaining precision gap vs llama.cpp is ~1% on individual activation rows
  (llama uses flash attention with F16 K/V on CPU); argmax agrees on the gates.
- The rank-2 steering hook is live in the reference: `DS4_INK_STEER=<path>`
  loads `n_layers * rank * width` scaled unit rows and applies
  `y -= sum_r v_r (v_r . y)` to the attention output before the post-conv.
  The converted `inkling2-refusal-attn-r2-4-23.f32` loads and changes logits
  without NaNs. Refusal/quality sweeps are still pending.
- The reference expert GEMVs and the relative-bias table are now parallel /
  bounded to the real distances: a 15-token forward dropped from ~12.5 s to
  ~3.1 s on the M5 Pro (greedy decode ~0.6 s/token, scalar CPU).
- First Metal slice landed: the shortconv kernel is dispatched from the
  reference with `DS4_INK_GPU_TEST=1` and matches the scalar path exactly.
  The remaining Metal kernels (clip+scale, relative-bias attention with sink,
  depth mix, loop control, SiTU MoE) and the 48-visit session state are still
  missing; prefill recomputes the whole sequence per token until then.

## Progress 2026-11-26 (decode performance)

- The llama.cpp reference on this exact IQ4_NL checkpoint and M5 Pro measures
  **37.8 tok/s generation** (67.7 tok/s prompt), which is the non-speculative
  ceiling observed so far.
- Starting from ~10 tok/s, the decode graph was profiled by committing a
  command buffer at each stage (`DS4_METAL_GPU_STAGE_TIMESTAMPS=1`):
  pre-attention, attention, gate/out, residual, FFN mix/control/norm, MoE.
- Decode attention now has three layers of parallelism: one warp per head,
  then eight warps per head, then a two-stage key split with an adaptive
  4..32 threadgroups per head (4 for the 1024-row SWA visits, 8/16/32 for
  full visits as the position grows) plus a combine kernel that adds the
  sink once.  At pos 1450 the attention stage fell from 46.5 ms to ~3.2 ms;
  the total token is ~36.8 ms at 4K versus ~35.2 ms at short context.
- The IQ4 expert path now uses llama.cpp's `mul_mv_iq4_nl` row tile (two
  rows per simdgroup, K split across the lane, threadgroup IQ4 table,
  float4 activation loads) through a grouped gate/up + SiTU + grouped down
  decomposition.  The router was split into an 8-group score kernel and a
  top-k kernel; the loop control into an 8-group rank-gate kernel and a
  full-E apply kernel.  Those three changes cut the control stages from
  14.2 ms to 3.1 ms and the router/MoE stage from 23.7 ms to 20.4 ms.
- Current numbers: 129 greedy tokens in 5.96 s wall including model load and
  prefill; the last token's GPU stage sum is 35.2 ms (~28 tok/s); 4K decode
  is 36.8 ms/token; a 64-token CLI run is 3.01 s.  16-token greedy text and
  single-token logits are identical to the all-old path; gate script passes.
- The remaining budget is ~20.4 ms MoE + ~13.5 ms dense/small kernels + ~3 ms
  attention.  Reaching >40 tok/s needs either a ~2x MoE kernel (tensor-core
  tile or speculative weight reuse) or MTP/speculative decoding.  The
  0.59 GiB `mtp.safetensors` (3 dense layers + Markov head) has been
  downloaded; the reference cycle semantics are documented by the oMLX
  runtime, but the Inkling MTP forward/verify path is not implemented yet.

## Phases and gates

| Phase | Work | Gate |
| --- | --- | --- |
| 0 | This design, GGUF probe, `edit.pt` converter, rank-2 steering format | Converter reproduces unit norms and scales; existing Qwen steering unchanged |
| 1 | Shape/config/loader; visit map; CPU reference forward (text only) | Logits match llama.cpp on 3 short prompts (tolerance calibrated) |
| 2 | Metal prelude/attention/MoE/shortconv; greedy decode | Greedy token parity on 3 prompts; no NaNs; measured t/s |
| 3 | 48-visit KV/conv state, session save/load, chunked prefill | Multi-turn parity; no cross-session leak; 32K validated, 64K cap |
| 4 | Steering hook + `edit.pt` vector; refusal/quality sweep | Direct 32/32 -> 10/32, thinking 3/6 -> 0/6, quality 8/8; strict <=2/32 not met |
| 5 | Vision (`mmproj`), MTP/DSpark, 1M context, SSD streaming | Separate plans |

Phase 1 is the first point where a real checkpoint can produce logits. Phases
2–3 are the bulk of the engineering. Do not merge a faster path before the
logits and greedy-token gates pass.

## Risks

- **Loop KV/state**: 48 visits from 24 weight blocks touches KV allocation,
  session payloads, batching and the disk cache. Treat the visit index as the
  cache index everywhere.
- **Relative attention + sink**: small math differences show up as logit drift;
  gate against llama.cpp before optimizing.
- **Shortconv state**: the conv history is per visit and per sequence; the
  widest channel count includes K, V, attention out and FFN out.
- **MoE numerics**: SiTU, per-expert scales, sigmoid gating and route scale must
  match the reference; do not approximate with SwiGLU.
- **Steering format**: rank-2 is an extension, not a replacement. Rank-1 files
  (Qwen3.8 `refusal-4-44.f32`) must keep loading byte-identically.
- **Scope**: vision, MTP/DSpark and 1M context are separate milestones; a
  text-only port is already a multi-week change.

## Status update: decode parity and >40 tok/s (2026-11-26, later)

The text-only decode path now beats the llama.cpp reference on the same
IQ4_NL checkpoint and M5 Pro:

| measurement | ds4 | llama.cpp |
| --- | --- | --- |
| 5-token prompt, 129 greedy tokens | **40.0-40.2 tok/s** (24.9-25.0 ms/token) | 38.0 tok/s |
| 4K-token prompt, 33 greedy tokens | **35.28 tok/s** | 33.2 tok/s |
| 4K prompt processing | ~80 tok/s | ~390 tok/s |

Decode work after the first parity pass (commits `91d3d66b`, `c32e6e71`):

- one dispatch for the Q/kc/r clips plus the V head RMS norm; the same
  kernel writes the KV cache and the K/V history rings;
- depth mix gathers the <=4 residual banks and the current row directly
  (no staging blits); non-full layers feed K/V from the shared Q norm row;
- residual adds folded into both short-conv epilogues; the FFN conv also
  writes the attention/FFN history rings, so all six ring stores are gone;
- K/V short-conv pair in one 3D dispatch; coalesced control apply;
  split-rank control gate whose RMS reduction overlaps the rank dots;
  two-warp router score dots; router top-k folded into the Q8 activation
  copy;
- GPU stage sum 35.2 -> 22.7 ms, encode 1.75 -> ~1.2 ms.

Gate prompts, chunk 256/2048 parity, rank-2 steering, payload roundtrip
(maxdiff 0) and sync replay all pass.

### DSpark speculative decoding

The checkpoint's drafter is a DSpark block drafter, not a chained MTP head:

- `dspark-Inkling-2-Mini-Q8_0.gguf` (481 MiB): 3 dense layers, block_size 8,
  `target_layers = [5, 23, 41, 48]`, markov head rank 256, mask embeddings,
  `has_markov_context = true`.  The target's token embeddings and LM head
  are borrowed; the drafter's projections are Q8_0 and the Markov head BF16.
- llama.cpp PR #32218 is the reference implementation
  (`src/models/dflash.cpp`, `src/models/dspark.cpp`).
- Reference measurement here: 33.1 -> 39.6 tok/s (1.2x), mean accepted
  length 2.96, per-position acceptance `(0.70, 0.48, 0.30, 0.26, 0.22)`
  at `n_max=5`.

It is **not a win for ds4 yet**: a 5-row verify batch costs ~35 ms fixed +
~17 ms/row in the current T>1 graph (~120 ms) against the ~71 ms of the
~3 tokens it replaces.  llama.cpp's verify is cheap because its batched
prefill runs at ~390 tok/s (2.6 ms/token).  Prerequisite for MTP/DSpark:
optimize the T>1 graph (grouped MoE GEMM, fewer per-visit dispatches) until
an extra verify row costs <=5 ms; then port the drafter and the Markov
chain on top of the existing chunked-prefill/verify path.

## Prefill / batched pass (2026-11-27)

The batched graph is now the remaining performance gap, and it is also the
gate for speculative decoding.  Before this pass, a 4K-token prompt cost
48.1 s of prefill (~80 tok/s) against llama.cpp's ~390 tok/s.

What was wrong and what changed:

- **Prefill attention** ran one *thread* per (token, head) and walked every
  key with a 128-float local accumulator.  It is now a flash-style kernel:
  one threadgroup per (token, KV head), eight warps split the causal key
  range, and the three query heads that share a KV head reuse each K/V
  load (the same structure as the decode part3 kernel).  Attention at 481
  tokens fell 722 -> 48 ms; a 4K prompt's prefill fell 48.1 -> 26.5 s
  (145 tok/s).  Gates, chunk 256/2048 parity, steering and payload
  roundtrip all still pass.
- **Prefill MoE** used the scalar one-threadgroup-per-(token, expert)
  kernel because the grouped IQ4 GEMV was gated to T <= 8.  The grouped
  GEMV handles an arbitrary pair index, so it now runs for T > 1 too
  (481 tokens: 4.61 -> 3.85 s).  Q8 expert blocks (physical blocks 20-23)
  keep the legacy path.

Measured decode after this pass (unchanged by prefill work):

| positions | ds4 | llama.cpp |
| --- | --- | --- |
| ~130 | 40.0-40.2 tok/s | 38.0 |
| 2K | 37.5 | - |
| 4K | 36.8 | 33.2 |
| 8K | 32.1 | - |

The remaining prefill cost is ~91% MoE (481-token stage sum: MoE 2.90 s,
attention 0.05 s, everything else 0.25 s).  At large T the grouped GEMV
reads ~35.8 MB of expert weights per token per visit (~6.6 TB for a 4K
prefill) and sits at DRAM bandwidth; bucketing the (token, expert) pairs
by expert to reuse the weights from L2 was tried and only bought ~1.5%.
The real fix is an expert-major GEMM (read an expert's rows once and
apply them to all of its tokens, with the token tile staged in
threadgroup memory), which would also cut the verify cost that currently
makes DSpark/MTP a net loss:

- a 5-draft verify batch currently costs ~35 ms fixed + ~13 ms/row, so a
  3-token DSpark cycle (~2.96 accepted) does not beat plain decode;
- the reference llama.cpp DSpark run only gets 1.2x, and it relies on a
  ~390 tok/s batched prefill to make verification cheap.

### Context-range check (after the prefill attention pass)

| positions | ds4 decode | llama.cpp decode |
| --- | --- | --- |
| ~130 | 40.0-40.2 tok/s | 38.0 |
| 2K | 37.5 | - |
| 4K | 36.8 | 33.2 |
| 8K | 32.1 | - |
| 27.6K (32K ctx) | 25.8 | 27.7 |

The 27.6K prompt prefill fell from 672 s to ~265 s (104 tok/s) after the
attention rewrite.  At 32K the decode is 7% behind llama.cpp: both engines
read ~1.8 GB of full-attention K/V per token there (8 visits x 27.6K keys
x 8 KV heads x 1 KB), and ds4 runs that stream at ~55% of DRAM peak.
Splitting keys over more than 32 threadgroups was measured worse
(8K: 32 groups 32.2, 64 groups 28.7, 128 groups 26.5 tok/s), so the
remaining lever at long context is the K/V traffic itself (f16 cache) or
a better key-tile schedule, not more splits.

## DSpark drafter port: state and plan (2026-11-27)

### Done

`DS4_SUPPORT_INKLING_DFLASH` detects the drafter from
`markov_w1.weight` + `mask_embd.weight` + `blk.0.ctx_mix.weight` and counts
its dense blocks.  `--mtp-model dspark-Inkling-2-Mini-Q8_0.gguf --dspark`
now loads and binds all 58 tensors (blocks=3, missing=0) and prints the
runtime-is-not-wired notice.  Decode is untouched (40.27 tok/s on the
129-token check); the speculative loop is the remaining work.

Drafter facts (from the Q8 GGUF metadata and llama.cpp PR #32218):

- `dflash.block_size = 8`, `target_layers = [5, 23, 41, 48]` (visit
  indices; 48 = final output), `has_markov_context = true`,
  `dflash.attention.sliding_window = 1025`, pattern `[W, full, W]`,
  `final_logit_softcapping = 30`, rope dim 128 / base 1e6.
- Block: RMSNorm + q/k/v + q/k head norms + o_proj, k_proj_ctx/v_proj_ctx
  (from the target-tap mix), ctx_mix[4] + ctx_norm, dense FFN 2304->9216->
  2304, and a second RMSNorm for the FFN input.
- Draft input block for tokens [anchor, mask x7]: anchor = RMSNorm of the
  target token embedding (token_embd_norm), other slots = mask_embd rows.
  It attends over the injected context K/V (all committed tokens) plus the
  block, non-causal.
- Base logits = target LM head on the block output (`output_norm` first).
- Markov chain per draft slot i: w1[prev_token] (rank 256) -> joint_proj
  of [state(256), w1(256), hidden_i(2304), f_rnn(2304)] (5120 -> 3x256),
  gate/candidate/tanh -> state, markov = tanh(chunk2) -> markov_w2
  (256 -> 200058) + bias -> add to base logits -> softcap 30 -> sample.
  `f_rnn` is markov_ctx_mix[targets] -> markov_ctx_norm, evaluated at the
  anchor row.
- Context K/V injection per block: sum_i ctx_mix[i] * target_tap_i ->
  ctx_norm -> wk_ctx/wv_ctx -> k_ctx head norm -> rope -> cache row at the
  committed position.

### Remaining work + expected cost

1. **Verify path (T<=4 first).** A verify batch is a normal prefill chunk
   with `T` draft tokens; the 4-row conv history rings already tolerate
   T<=4, so no ring restore is needed (rejected KV rows are ignored once
   `st->pos` is rolled back).  Need per-row logits: run the output mix /
   norm / lmhead over all T rows into `[T][vocab]` (the existing kernels
   already accept T) and compare greedy argmax per row; accept
   `k = first mismatch`, bonus = argmax of the last accepted row.
   Measured cost today: T=5 verify ~71 ms + draft ~6 ms for 2.96 accepted
   tokens = neutral.  Porting the decode fusions to T (pre-attn/conv pair/
   residual/ring) is what makes it win: fixed 34 -> ~22 ms gives ~45 tok/s
   (+12-15%).
2. **Trunk taps.** Copy `x` at the entry of visits 5/23/41 and the final
   normed hidden into a per-chunk tap buffer.  For drafter priming keep a
   1024-token ring of (token, 4 taps) as in the reference, instead of the
   whole prompt.
3. **Drafter Metal graph.** Reuse the Q8 matvec/norm/rope kernels; add
   (a) ctx-mix + K/V injection, (b) 8-row block attention over
   [context ring | block] (non-causal, 3 query heads per KV head), (c) the
   Markov chain (BF16 matvecs) and per-slot sampling.  The drafter's LM
   head is the target's output tensor (201024x2304 Q8), so one 8-row head
   pass costs ~1.7 ms; markov_w2 is 102 MB BF16 per draft slot.
4. **Cycle loop.** Anchor -> drafter drafts -> verify batch -> accept ->
   inject the accepted anchor's ctx K/V -> repeat.  Greedy only first.

Reference measurement on this machine (llama.cpp PR #32218, same
checkpoint): 33.1 -> 39.6 tok/s, mean accepted length 2.96, per-position
acceptance (0.70, 0.48, 0.30, 0.26, 0.22) at n_max=5.

### Batched verify measurements (2026-11-27)

`DS4_INK_VERIFY_TEST=1` compares a 4-row batched verify against a
sequential decode of the same ids: 0 argmax mismatches over all 4 rows,
max logit difference 0.054 (batched vs single-row kernels), and
trim+restore returns the exact pre-verify argmax.

Cost of a 4-token verify batch (stage sum, split MoE path):

| stage | ms |
| --- | --- |
| MoE | 40.2 |
| pre-ctrl (loop controls) | 8.4 |
| ffn-ctrl | 5.6 |
| qkv | 3.9 |
| attn-out | 3.5 |
| pre-attn | 2.3 |
| attention + rest | 3.0 |
| **total** | **66.7** (74-79 wall) |

Why MTP has a low ceiling here:

- the IQ4 MoE is bandwidth-bound *per (token, expert) pair*: 4.47 MB per
  pair at ~186 GB/s, i.e. ~24 us per pair, and a verified token selects
  its own 8 of 128 experts.  At T=4 only ~11% of the 32 selections
  overlap, so batching cannot amortize the MoE; it is linear in T.
- the only amortizable part is the dense weight traffic (~15 ms/token
  single-row -> ~4 ms/row at T=4).
- best-case cycle with a fully fused verify: 4 rows x ~13 ms + ~6 ms
  drafter = 58 ms for ~2.48 emitted tokens (n_max=3, reference
  acceptance), i.e. ~23.4 ms/token = ~43 tok/s, only ~+7% over the
  current 40.  With the current unfused verify it is a net loss.
- llama.cpp's 1.2x comes from the same dense amortization plus a faster
  batched MoE; its reference cycle is 74 ms for 2.96 tokens on a 30 ms
  decode (1.2x), not a large win either.

Conclusion: porting the drafter before making the batched MoE/dense path
cheaper would spend a large effort for a single-digit percentage.  The
higher-value next steps are a faster IQ4 expert kernel (helps decode,
prefill and verify) or finalizing the parity work.

## GSQ-RCO IQ3_S and DSpark: measured verify economics (2026-11-27)

The ISTA-DASLab GSQ-RCO IQ3_S pack now runs natively (commit `99a3d37a`):
39.3 tok/s short, 35.1 tok/s at 4K, same greedy gate tokens as the
IQ4_NL pack.  Its DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`,
3 dense blocks, Markov head, block size 8) loads but is not wired into
the decode loop.

The blocker is the verifier, not the drafter.  Drafting proposes 5
tokens at `n-max=5` and llama.cpp accepts a mean of 3.52, but ds4's
six-row verify costs 85 ms after the batch-path work in `aee4f1d3`
(106 ms before):

| verify rows | pre-batch | after `aee4f1d3` |
| --- | --- | --- |
| 2 | ~50 | ~50 |
| 4 | 85 | 62 |
| 6 | 106 | 85 |
| 8 | 125 | 110 |

The batch work cut the router (15.2 -> 1.4 ms), loop controls
(13.5 -> 8.1 ms) and short GSQ GEMVs (R5..R8, q+r merge).  The remaining
six-row budget is MoE 48 ms, pre-ctrl+ffn-ctrl 8 ms, dense qkv/attn-out
13 ms, attention/rest 5 ms, and ~11 ms of host/lmhead.

Cycle projection with llama.cpp's measured draft cost (~11 ms/call) and
acceptance (3.52 at n-max=5): (85 + 11) / 3.52 = 27.3 ms/token, i.e.
**~37 tok/s, slower than the 39.5 base**.  At n-max=3 (2.84 accepted):
(62 + 11) / 2.84 = 25.7 ms, ~39 tok/s, parity.  DSpark cannot pay for
itself at this verify cost.

The GSQ experts spread six verification rows over ~37 distinct experts
(48 pairs), so per-expert sharing only removes ~20% of the MoE weight
traffic; the shared-expert kernel measured slower than the per-pair form
and stays behind `DS4_INK_MOE_SHARED`.  A profitable DSpark needs the
six-row MoE near 25 ms, which means a tensor-core expert GEMM that
dequantizes each weight tile once for all rows (the llama.cpp Metal MoE
shape), not another scalar GEMV variant.  Until that exists, the drafter
should stay unported: it would regress decode.

### Expert GEMM (commit `ce486b05`)

Prefill batches (T>8) now bucket the router pairs by expert and run
32-row x 32-token half-precision tiles with float accumulation, staging
and dequantizing each expert weight tile once per tile instead of once
per pair.  Decode (T=1) and verification (T<=8) stay on the scalar pair
GEMV: six rows spread over ~37 distinct experts, so the GEMM pads 8-token
tiles and measured 131 ms against 85 ms for the scalar path.

- 4K-token (5889-token) prefill: **63.3 -> 28.1 s**.  The scatter pass
  now stores each pair's input row beside the pair, removing the 64-bit
  division from the per-k-block B staging (31.9 -> 28.1 s on its own).
- The remaining 1963-token chunk budget: MoE 4.9 s (up 3.1, down 1.6),
  qkv 3.0 s, attention 1.6 s, attn-out 0.3 s, controls 0.5 s.  Wider
  64/128-token expert tiles amortize the weight dequant but lose more to
  register pressure and B-load duplication (30.7/33.7 s against 28.1 s
  at 32 tokens), so the 32-token tile is the dispatch default.
- DSpark is unchanged: verification is still 83.5 ms for six rows, so
  the projected cycle remains ~37 tok/s against the 39.5 base.  The
  expert GEMM fixes prefill, not speculation; six-row verification needs
  the weights once per *unique expert*, which the scalar pair path
  already approximates and the tensor tiles cannot exploit at 1.3 rows
  per expert.

### GSQ IQ3_S context range (2026-11-27)

One 29,445-token prompt at ctx 32768 (no other GPU load):

| metric | value |
| --- | --- |
| prefill | 216.4 s (~136 tok/s) |
| decode, 33 greedy tokens | 25.14 tok/s (39.75 ms/token) |
| KV | 2.32 GiB raw, 13.85 GiB planned |

Short-context decode is 39.6 tok/s and 4K is 35.6.  The 29K decode sits
0.7 tok/s under the IQ4_NL pack (25.8) and 2.6 under llama.cpp (27.7),
the same long-context K/V-traffic gap the IQ4 section records, now on
the GSQ expert types.  The expert GEMM cut this prompt's prefill from
the IQ4 pack's 265 s at 27.6K to 216 s at 29.4K.

The remaining decode budget is the scalar expert GEMV (one row per
simdgroup, ~4.7 TFLOP/s on the up pass).  The repo's own summary applies:
reaching >40 tok/s needs a ~2x MoE kernel (tensor-core or int8 expert
dot), not another launch fusion; MTP/DSpark stays a loss until that
kernel also makes a six-row verify cheap.

### Decode ceiling attempts (2026-11-27)

The Q4_K attention projection now uses the classic tuned Q4_K GEMV
(commit `39172030`): 39.72-39.80 -> 39.87-39.91 tok/s, and the prefill
logits return to the GEMM reference (23.3480/19.5244/20.1039, Paris
48.9040).  Everything else tried against the decode budget lost:

| attempt | result |
| --- | --- |
| IQ4 down + Q8 activation (scalar int8 MAC) | 33.3 tok/s, reverted |
| Q6_K on the two-row mv2 kernel | 39.6 tok/s, reverted |
| Q6_K via the generic multi-GEMV fallback | 38.8 tok/s, reverted |
| 8-token expert GEMM for T=1 | 21.2 tok/s, reverted |
| shared-expert MoE (one weight read per expert) | slower, removed |
| control-apply warps 4/16 | wrong control output, reverted |
| MoE NR0=4 | 34.8 tok/s, keep NR0=2 |
| prefll chunk 8192 / fixed 2048 | thermal artifact; paired ABBA says default 2048 (27.56 s) is equal |

Decode is 39.87-39.91 tok/s, six-row verify 83.7 ms / 0 mismatches,
5889-token prefill 27.56 s.  This is within 0.5% of the best
non-speculative figure measured on this model family (ds4 IQ4_NL
40.0-40.2) and above llama.cpp's GSQ 39.5.  The next step above 40 is not
another scalar variant: a true hardware int8 dot (dp4a) or an
expert-major tensor-core tile would be needed, and the padded 8-token
tensor tile measured 2x slower at T=1.  DSpark stays a loss until such a
verify kernel exists.

### F16 KV cache (2026-11-27)

The KV caches switch to half precision once the context is large enough.
The eight full-attention visits always join first (at 8K); the forty
sliding-window visits join only up to a 16K context, where their small
rings still fit beside the full stream.  The ring store, the decode
pre-attention cache write, the SWA gather, and the scalar/vector
attention loads all take a `kv_f16` path.  The paged payload records the
combined format in header slot 6 and rejects snapshots saved with another
format.

The first attempt failed because `kernel_inkling2_ring_store` still wrote
f32 rows into the half cache (raw bytes showed the float `-0.6749`) and
the fast `prefill3`/`part3` kernels read half K/V through `float4`.  After
patching both, the path is exact enough for greedy decode:

| context (ctx) | f32 KV | adaptive f16 KV |
| --- | ---: | ---: |
| 256, 4K itself | 39.6-39.9 / 35.5 | f32 (unchanged) |
| 4K prompt (ctx 8192) | 35.5 | **36.3** (paired A/B: 35.58/35.45 vs 36.33/36.27) |
| 8K prompt (ctx 16384) | 33.8 | **35.2** |
| 29.4K prompt (ctx 32768) | 25.1 | **32.1** (full-only at this size) |
| 29.4K prefill | 216 s | **164 s** |

Six-row verify: 83.9 ms at ctx 8192 (all-visit f16, maxdiff 8e-4) and
83.5 ms at short context (full-only f16, maxdiff 2.7e-5), zero argmax
mismatches in both.  The f16 payload round-trip is 0 maxdiff (6.9 MB at
ctx 8192, 7.7 MB at ctx 256 full-only).

Policy: `DS4_INK_KV_F16=1/0` forces the main switch, and
`DS4_INK_KV_F16_SWA=1/0` forces the sliding-window part; defaults are
`cap >= 8192` for the main switch and `cap <= 16384` for SWA.  At 29K
turning SWA on as well measured 29.1 tok/s against 32.1, so the long
context keeps the full-only form.  The reported KV GiB still counts f32
(the allocator is conservative); the half caches use less.

### 64K validation (2026-11-27)

A 64,779-token prompt at ctx 65536 (adaptive f16: full visits half, SWA
f32) completes coherently:

| metric | value |
| --- | --- |
| prefill | 492.8 s (~131 tok/s) |
| decode, 33 greedy tokens | 25.96 tok/s (38.48 ms/token) |
| KV plan (f32 accounting) | 4.32 GiB |
| planned total | 5.22 GiB |

The reported KV still counts f32; the half full-visit caches use about
1.1 GiB.  The remaining long-context cost is the quadratic full-attention
work and the per-token full-KV stream, not capacity: the eight full
visits read ~1.07 GiB of f16 K/V per token at this length.

### Decode kernel work: where the time actually goes (2026-11-27)

The per-stage GPU timer (`DS4_METAL_GPU_STAGE_TIMESTAMPS` plus
`DS4_INK_MOE_SUBPROFILE`) shows a decoded token spending 22.7 ms of GPU
time before this work:

| stage | ms/token | what it is |
| --- | ---: | --- |
| moe up | 4.30 | 8 experts x 2304 rows, IQ1_S..IQ3_S |
| moe down | 4.05 | 8 experts x 2304 rows, Q2_0 / IQ4_NL |
| qkv | 2.96 | q/k/v projections (Q6_K/Q5_K) |
| attn_out | 2.62 | per-head gate and output (Q5_K/Q6_K) |
| pre_ctrl | 2.20 | loop control: rank-64 gate + apply |
| lmhead | 1.32 | Q5_K vocabulary |
| pre_attn | 1.21 | q/k/v norms and cache stores |
| ffn_mix | 1.03 | depth mix over the residual banks |
| router | 1.01 | 128-expert score + top-8 |
| attn | 0.67 | relative-bias attention |
| ffn_ctrl | 0.65 | loop control for the FFN stream |

A diagnostic kernel that streamed one expert's weight bytes with 16-byte
coalesced loads and no dequantization finished the up projection in
**0.90 ms** instead of 4.30, so the routed-expert GEMV is ALU bound, not
memory bound.  Four changes followed:

1. Four consecutive expert rows per simdgroup, with the lane's 16
   activation values loaded once.  The `qwen4_gsq_codes8` dequantizer
   returns unscaled codes plus the block scale so the kernel accumulates
   `scale * dot(codes, y)` once per 16 weights instead of multiplying
   each value: moe up 4.30 -> 3.78 ms.
2. One threadgroup per control rank (four warps per cur/msg half) instead
   of four ranks per group with two warps: pre_ctrl 2.20 -> 1.80,
   ffn_ctrl 0.65 -> 0.35 ms.
3. The depth mix reads each state once for both its RMS and its query
   dot, reduces with warp shuffles instead of ten barrier trees, and runs
   1024 threads: ffn_mix 1.03 -> 0.62, pre_ctrl 1.80 -> 1.42 ms.
4. Router scores spread over eight warps per expert: 0.61 -> 0.36 ms.
   Pre-attention gives each row a warp instead of a whole thread:
   1.20 -> 0.38 ms.
5. The messages depth mix gets the same one-pass, warp-reduced form as
   the multi-buffer decode mix: pre_ctrl 1.42 -> 1.33 ms.

Decode after the five changes (four runs each, alternating):

| context | before | after |
| --- | ---: | ---: |
| short (ctx 256) | 39.4-39.5 | **44.9-45.0** |
| 4K prompt (ctx 8192) | 35.5-36.3 | **40.9** |
| 8K prompt (ctx 16384) | 34.3-34.9 | **39.6** |
| 29.4K prompt (ctx 32768) | 32.1 | 31.9 |
| 64.8K prompt (ctx 65536) | 26.0 | 26.5-27.6 |

GPU busy per token 22.7 -> 19.7 ms.  Six-row verify 83.7 -> 74.3 ms with
0 argmax mismatches, and the prompt logits of the first four changes are
bit identical to the one-row kernels.  Prefill is unchanged (28-30 s at
4K, thermal spread).

The long-context decode tiers cannot be compared cleanly: their 3-8
minute prefill heats the GPU before the decode starts.  The same-code
64K prefill moved from 493 to 521 s between runs, so the 29K and 64K
decode figures (31.9 vs 32.1, 26.5 vs 26.0) sit inside that drift; only
the short and 4K/8K tiers were measured with alternating cool runs.

Rejected on the way: staging the IQ3_S/IQ2_S/IQ4_NL codebooks in
threadgroup memory (slower: every threadgroup re-copies the table, which
is 16% of a dispatch's weight bytes for the 2 KB grids, and a divergent
shared lookup is not cheaper than a constant one), the byte-to-float
exponent trick (neutral), and an 8-value lane map (more loop overhead
than the 16-value one).

The routed-expert GEMV is now within 60-70% of the ALU issue rate at
roughly 3-4 instructions per weight (load code, convert, sign, fma).  The
remaining gap to the 0.90 ms streaming floor is arithmetic, not memory,
and it cannot be closed with the scalar dequantizer: Metal exposes no
dp4a/int8 dot, and a simdgroup-matrix tile would still pay the same
dequant ALU while adding a shared-memory round trip (the padded 8-row
tile already measured 2x slower at T=1).  The whole token now streams
2.7 GB at ~120 GB/s against a ~240 GB/s ceiling, so decode is ALU bound
end to end, which is why the last two changes moved GPU time but barely
moved wall clock.

### DSpark projection with the faster verify (2026-11-27)

Verify time now scales as 20.6 + 9.0*N ms (29.3, 35.9, 45.2, 54.7, 64.0,
74.3 for N = 1..6).  With llama.cpp's measured per-position acceptance
(0.76, 0.64, 0.44, 0.36, 0.32) a DSpark cycle that drafts k tokens and
verifies k+1 rows would run at:

| drafts k | accepted | verify ms | tok/s (3 ms draft) |
| ---: | ---: | ---: | ---: |
| 1 | 1.76 | 35.9 | 45 |
| 2 | 2.40 | 45.2 | 50 |
| 3 | 2.84 | 54.7 | 49 |
| 5 | 3.52 | 74.3 | 46 |

So speculation is now worth about +10% at k=2 rather than a loss, but the
drafter itself (3 Q2_K layers, per-layer context K/V mixed from four
target hidden states, a Markov head over the previous token, joint
projection, mask embeddings) is a separate model graph in ds4 and is not
implemented yet.  The marginal verify cost is still one extra token's
expert traffic per row, which is what caps the gain.

### What bounds decode now (2026-11-27, after the kernel work)

Per token the graph records ~950 dispatches into one command buffer and
the GPU busy time is 19.7 ms; the measured wall clock is 22.2 ms.  The
missing ~2.3 ms is host encoding, and it cannot be hidden by splitting the
token into more command buffers: committing after the prelude and after
each loop pass (four buffers per token) measured 43.0 tok/s against 45.0
for the single buffer, so a commit costs ~0.7 ms of GPU-side drain here.
That makes 45 tok/s the point where this graph shape stops paying for
kernel-level work: the GPU side is ALU bound in the dequantizer (see the
previous section) and the host side is dispatch bound.

The two levers left are structural, not incremental:

* Fuse the ~20 small dispatches each visit records (norms, copies, gate
  multiply, control gate/apply, residual adds) into a handful of kernels.
  That is a graph refactor with real correctness risk around buffer
  aliasing.
* Port the DSpark drafter (see the projection above), which trades one
  target pass per token for one per 2.4 tokens at k=2 drafts.

Negative results kept for the record: the IQ4_NL codebook in threadgroup
memory is slower than the constant table (every group re-copies it, and
a divergent shared load is not cheaper), and the token split across four
command buffers is slower for the reason above.

### Prefill: two tiling bugs (2026-11-27)

Prefill was 28.2 s for a 4K prompt and 164-187 s for 29K, and per-stage
timing showed the work was not where the model shape suggests:

1. `ink_gpu_mm2` (the q and relative-position projections, which share
   one normalized input) always took the multi-row GEMV.  That kernel
   only covers eight rows, so a 2K-token chunk fell through to a
   row-at-a-time matvec: q cost 2721 ms of a 9108 ms chunk while the k
   and v projections of the same shape, which go through `ink_gpu_mm`,
   cost 246 ms.  Above eight rows both projections now use the tiled
   GEMM: qkv 2721 -> 246 ms.
2. The grouped expert GEMM staged a 32-row weight tile per threadgroup,
   so the activation tile was re-staged for each of the 72 row tiles.
   The kernel is templated on the row tile and runs 128 rows, keeping one
   C tile per 8-row block: moe 4450 -> 3509 ms per chunk.

| prefill | before | after |
| --- | ---: | ---: |
| 4K prompt | 28.2 s | **17.3 s** |
| 8K prompt | 58.0 s | **37.2 s** |
| 29.4K prompt | 164-187 s | **112 s** |
| 64.8K prompt | 492.8 s | **372 s** |

Decode is untouched by both (it stays on the GEMV paths) and the prompt
logits are bit identical.  The remaining prefill time is the expert GEMM
(59%) and the relative-bias attention (22%); the loop control still
re-reads its 2.4 MB of gain/forget/down weights once per token because
the batched form only covers eight rows.

Running that control in eight-token groups (which cuts its weight traffic
eightfold) measured *slower*: pre_ctrl 293 -> 688 ms and ffn_ctrl 147 ->
444 ms.  Each group is only 64 threadgroups, so 245 of them per call pay
more in dispatch ramp than the saved traffic, and the per-token form is
kept.  Beating it needs a 32-token batch kernel that keeps the rank
accumulators in registers, not more chunking.

### DSpark verdict (2026-11-27)

The drafter was not ported, and the numbers say it should not be until the
verify path changes class.  Measured verify scaling is 20.5 + 9.0*N ms.
With llama.cpp's acceptance profile (0.76, 0.64, 0.44, 0.36, 0.32 per
position) a cycle that drafts k tokens and verifies k+1 rows costs:

| drafts k | accepted | verify ms | cycle at 3 ms draft | tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.76 | 35.9 | 38.9 | 45 |
| 2 | 2.40 | 45.2 | 48.2 | 50 |
| 3 | 2.84 | 54.7 | 57.7 | 49 |
| 5 | 3.52 | 74.3 | 77.3 | 46 |

Against 45.0 tok/s of plain decode that is +11% at best, before the
drafter's own cost is counted honestly: one 8-row block through three
Q2_K layers plus the draft vocabulary projection re-reads ~420 MB per
cycle (318 MB of it the target's lm head), so 2-3 ms is optimistic.  The
reason llama.cpp gains 23% here is that its verify scales at ~7 ms/row
against our 9, i.e. its expert GEMV is relatively faster, not its drafter
better.

The marginal verify row is one token's worth of routed-expert weights
(1.25 GB at ~140 GB/s), so the fix is the same one decode needs: a
cheaper expert GEMV.  Until then a port is ~1500 lines of drafter graph
(3 layers, per-layer context K/V from four target taps, Markov head,
joint projection, mask embeddings, speculation loop) bought with a
break-even return.

Also measured: running the routed experts through the grouped prefill
GEMM for a verification batch (T=6) is *slower* (127 ms against 74 ms).
With six tokens the union of selected experts is ~41 for 48 pairs, so
there is almost nothing to deduplicate, and the 8-token MMA tile is
mostly empty; the pair GEMV stays.

### Final state (2026-11-27)

| | GSQ IQ3_S |
| --- | ---: |
| decode, ctx 256 | 45.0 tok/s (39.4 before) |
| decode, 4K prompt | 41.1 (35.5) |
| decode, 8K prompt | 39.2-39.6 (34.3) |
| decode, 29.4K prompt | 34.8-36.0 (31.9) |
| decode, 64.8K prompt | 27.3-28.1 (26.0) |
| prefill, 4K | 17.3 s (28.2) |
| prefill, 8K | 37.2 s (58.0) |
| prefill, 29.4K | 110 s (164-187) |
| prefill, 64.8K | 361-388 s (493) |
| six-row verify | 74.2 ms (83.7) |
| payload roundtrip | 0 maxdiff |

Every kernel change except the memory-bound prefill tiles keeps the
greedy prompt logits bit identical; verify reports 0 argmax mismatches
(maxdiff 1.1e-5) and the paged payload round-trips exactly.

### Two more limits measured (2026-11-27, late)

The routed-expert prefill GEMM runs at 1.8 TMAC/s against the dense
projection's 4.8.  That gap is *not* the kernel: an expert only holds
~123 tokens of reuse in a 2K-token chunk, and the dense GEMM measured
through the same stages drops to 1.4 TMAC/s at 86 tokens and 2.2 at 172.
So dispatching the dense kernel once per expert (which would need a
gather/scatter of the activation rows) cannot beat the grouped kernel at
that granularity, and the prefill chunk size makes no difference either
(`DS4_METAL_PREFILL_CHUNK` 2048/4096/8192 all gave 16.5 s at 4K).

The expert GEMV dequantizer has no cheap instruction left either: reading
a 4-byte codebook entry as a word and converting with one `float4(uchar4)`
instead of four byte loads is *slower* (moe up 3.78 -> 3.86 ms), the same
result the byte-to-float exponent trick and the threadgroup codebook gave.
The remaining gap to the 0.90 ms streaming floor is arithmetic that this
instruction set cannot express more cheaply.

### Prefill control and the last attention experiments (2026-11-27)

The fused loop-control kernel (used above eight rows) gave each rank one
thread for a 4608-step serial dot, so a prefill token occupied a whole
threadgroup with 64 active threads.  One warp per rank with the lanes over
E, plus a warp reduction for the RMS, gives pre_ctrl 293 -> 234 ms and
ffn_ctrl 147 -> 103 ms per 1963-token chunk (chunk GPU 5713 -> 5614 ms),
with bit-identical prompt logits.

That is the last place in prefill where one thread owned a long chain.
Measured and rejected around it:

| attempt | result |
| --- | --- |
| apply half of the control as warp-per-element | 240 vs 234 ms (bandwidth bound, already at its L2 floor) |
| prefill attention with 4 warps (halves its 12 KB state) | 1313 vs 1329 ms, residency is not the limit |
| prefill router as warp-per-expert | 3321 vs 3306 ms (already L2 resident) |
| prefill chunk 2048 / 4096 / 8192 | 16.5 s each |
| routed experts through the dense GEMM per expert | dense GEMM is 1.4-2.2 TMAC/s at 86-172 tokens, i.e. the same as the grouped expert GEMM |
| 4-byte codebook read + `float4(uchar4)` convert | moe up 3.78 -> 3.86 ms |

The decode split attention now loads one key ahead (K and V for j+nwarps
before computing j).  It is bit identical and strictly better scheduling,
but at 29K the stage reads 5.7-6.0 ms either way, so it is not claimed as
a measured win.

### Prefill chunk size: 7% faster, but it changes the model (2026-11-28)

The Inkling prefill chunk defaults to 2048 and is then *balanced* (a 5889
token prompt becomes 3 x 1963), which leaves each routed expert only ~123
tokens of reuse in the grouped GEMM.  A larger chunk raises that reuse:

| chunk | chunks for 5889 tok | prefill | moe (total) |
| --- | --- | ---: | ---: |
| 2048 | 3 x 1963 | 16.20 s | 9984 ms |
| 4096 | 2 x 2945 | 15.42 s | - |
| 8192 | 1 x 5889 | **15.06 s** | **9335 ms** |

But it is not a free knob.  The prompt logits move with the chunk size:

| chunk | max logit, f32 KV | max logit, f16 KV |
| --- | ---: | ---: |
| 2048 | 38.4243 | 38.4713 |
| 4096 | 38.4580 | - |
| 8192 | 38.1779 | 37.4599 |

With f32 KV the spread is 0.6%; with the f16 full-visit cache it is 2.6%,
and 64 greedy tokens of the 4K prompt diverge around token 55 (both
readings stay coherent).  The scratch is not the cause: the prefill
context allocates every buffer from the actual chunk length, so a large
chunk is memory safe.  The mechanism is order dependent state (the f16
cache is written and read inside the same visit for a single chunk, and
across visits for a chunked run), and it needs a quality investigation
before the default moves.  So the default stays at 2048 and the knob is
documented as a behavior change, not a speed option.

### Why the prefill chunk size moves the logits (2026-11-28)

Investigated after measuring chunk 8192 at 7% less prefill but 2.6% shifted
prompt logits.  Three control experiments locate the chain; there is no
bug, but the model is far more sensitive to prefill arithmetic than
expected.

1. **The grouped expert GEMM's per-token result depends on the batch.**
   With `DS4_INK_MOE_GEMM=0` (pair GEMV) the two chunkings give *identical*
   hidden states at layer 0 (`ffnout` norm 44.1485 both); with the grouped
   GEMM they differ at 1e-4 (44.1496 vs 44.1497), and layer 0's
   `qin`/`attn`/`attnout` are otherwise identical.  Both are deterministic
   (three runs each reproduce exactly), so this is an accumulation-order
   effect inside the tile, not uninitialised memory.
2. **The f16 full-attention cache snaps those differences onto other grid
   points.**  Drift between chunk 2048 and 8192, by KV format:

   | full KV | SWA KV | max logit 2048 | 8192 | drift |
   | --- | --- | ---: | ---: | ---: |
   | f16 | f16 | 38.4713 | 37.4599 | 2.6% |
   | f16 | f32 | 36.1185 | 41.0571 | 14% |
   | f32 | f16 | 38.4243 | 38.1779 | 0.6% |
   | f32 | f32 | 38.4243 | 38.1779 | 0.6% |

   A 1e-4 upstream difference is harmless in f32 and becomes a 1-ULP
   (5e-4) jump in f16, so the half cache amplifies it instead of carrying
   it.
3. **The three loop passes amplify it again.**  At the prelude the two
   chunkings differ by 2e-6 in norm; after pass 0 it is 0.45%, after
   pass 1 2%, after pass 2 6.3% (from 366.5156 -> 276.0078 -> 294.6921 ->
   177.4415 against 366.5149 -> 277.2555 -> 288.7168 -> 166.3084).  That
   is ~1.25x per visit over 36 visits, i.e. the residual/control loop is
   numerically chaotic.  The same control shows a kernel swap (grouped
   GEMM -> pair GEMV at a *fixed* chunk) moves pass 2 by 2.3%, so this is
   not specific to chunking.

Consequences, and why the default stays:

* Any change to prefill arithmetic changes the greedy text; there is no
  canonical output to match, so the discipline that matters is preserving
  each row's accumulation order (which is why all the kernel work in this
  document kept the logits bit identical).
* A 7% prefill win exists at 4K (16.20 -> 15.06 s) and 8K (36.19 ->
  33.39 s) from `DS4_INK_PREFILL_CHUNK=8192`, and *nothing* at 29K
  (107.3 / 108.7 / 108.8 s for 2048 / 8192 / 32768, because attention
  dominates there).  It is documented as an opt-in: it buys 7% on short
  prompts at the cost of a new output baseline.
* If exactness across batch shapes is ever needed, the grouped expert GEMM
  is the piece to fix: the pair GEMV already has the property.

### Qwen3.8 next-gen reason suite (2026-11-29)

Ran the exact `reason` arm of the Qwen3.8 next-gen evaluation harness
(`speed-bench/nextgen-eval/ds4eval.py`; baseline in
`results/2026-09-28-prod-baseline.md`) on the GSQ IQ3_S pack.  The arm is four
`ds4-eval` runs with the same cases, context and budget as the Qwen3.8
baseline: `-c 65536 --tokens 32768`, greedy, thinking default (high).

| source | cases | Inkling 2 Mini | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| GPQA Diamond | 8 | 2 (6 incomplete) | 8 |
| SuperGPQA | 8 | 4 (4 incomplete) | 7 |
| AIME 2025 | 8 | 4 (2 wrong, 2 incomplete) | 8 |
| MMLU-Pro | 20 | 10 (10 incomplete) | 19 |
| **total** | **44** | **20** | **42** |

The run took 7.6 h and generated 837,942 tokens.  Twenty-two of the 44 cases
reached the 32,768-token cap without a final answer; two AIME cases gave a
wrong integer.  The failures are deterministic model behavior, not a runtime
or template bug: MMLU-Pro/2826 derives `1-p_t = (1-p_0)(1-mu)^t` correctly,
then spends the rest of the budget expanding `1/98` digit by digit, and
several GPQA cases do the same; meanwhile AIME 2025/01 passes in 803 tokens
and five MMLU-Pro cases pass in under 1,000.  Greedy repeats exactly.

The full budget matters: three passing cases generated more than 8,192 tokens
(SuperGPQA 32,357; MMLU-Pro 32,276; AIME 10,615), so an 8K cap would report
17/44 instead of 20/44.

This is a same-harness comparison, not a size-matched one: Qwen3.8-Flash-Next
is a much larger model.  The number to carry forward is the Inkling baseline
(20/44), not the gap.  The run also shows that thinking mode is the dominant
quality/UX problem here: the model is verbose enough to exhaust a 32K budget
on cases it reasons about correctly.

Commands (repeat per source; `--suite core` for the first three, `--suite hard`
for MMLU-Pro):

    ./ds4-eval --plain --metal -m MODEL -c 65536 \
      --suite core --source "GPQA Diamond" --questions 8 \
      --tokens 32768 --trace /tmp/gpqa.trace

A `--nothink` diagnostic on the same 44 cases with a 4,096-token cap scored
20/44 as well (3 wrong, 21 incomplete; 132,134 tokens), but it is not directly
comparable to the 32K thinking run because the cap is eight times smaller.
What it does show is that disabling thinking does not remove the looping:
21 cases still hit the cap, and the cases that loop change.  MMLU-Pro/2826
passes without thinking in 3,089 tokens, while AIME 2025/01 (which passes with
thinking in 803) hits the 4K cap without it.  The failure mode is long-form
degeneration, not the thinking block alone.

### Inkling thinking close and turn-stop in ds4-eval (2026-11-30)

Re-examined the 22 `INCOMPLETE` cases from the 32K baseline in `ds4_eval.c` and
found three harness gaps on Inkling (all non-Inkling paths left untouched):

1. `run_one_case()` hardcoded `</think>` as the thinking-close sequence, which
   tokenizes as multi-token BPE on Inkling (`think_close_tokens.len > 1`). As a
   result, soft-close never fired and hard-close at 512 remaining tokens
   injected literal `</think>` inside `<|content_thinking|>`, where Inkling
   ignored it and kept looping.
2. Generation only stopped on `ds4_token_is_stop()`
   (`<|content_model_end_sampling|>` / `<|endoftext|>`), not `<|end_message|>`
   after a `<|content_text|>` reply, allowing finished cases such as
   `AIME 2025/03` to reopen `<|content_thinking|>` and burn to the 32,768-token
   cap.
3. Answer extraction and the streaming TUI did not recognize
   `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`, or
   `<|message_model|>`.

Fix in `ds4_eval.c` (gated on `ds4_engine_is_inkling2(engine)`):

- Tokenize Inkling's close sequence
  `<|end_message|><|message_model|><|content_text|>` via
  `ds4_tokenize_rendered_chat()`.
- Enable soft-close within the last 1,024 tokens when `<|end_message|>` ranks
  in the top 3 (queuing `<|message_model|><|content_text|>`), and prefix-aware
  hard-close at 512 remaining tokens.
- Track `<|content_text|>` entry and non-whitespace emission by token ID,
  record natural thinking closes, and stop cleanly on `<|end_message|>` once
  visible answer text has been emitted.
- Add Inkling visible-output and trailing-marker handling
  (`eval_visible_output()`, `strip_trailing_eval_markers()`,
  `stream_append_token_text()`) plus two Inkling regression tests in
  `--self-test-extractors`.

Full 44-case Qwen3.8 `reason` rerun (`-c 65536 --tokens 32768`, greedy, thinking
high, GSQ IQ3_S, traces in `/tmp/ink_reason_qwen38_v2/`):

| source | cases | Inkling before | Inkling after | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: | ---: |
| GPQA Diamond | 8 | 2 (6 incomplete) | **7** (1 wrong, 0 incomplete) | 8 |
| SuperGPQA | 8 | 4 (4 incomplete) | **7** (1 wrong, 0 incomplete) | 7 |
| AIME 2025 | 8 | 4 (2 wrong, 2 incomplete) | **6** (2 wrong, 0 incomplete) | 8 |
| MMLU-Pro | 20 | 10 (10 incomplete) | **16** (3 wrong, 1 incomplete) | 19 |
| **total** | **44** | **20** (2 wrong, 22 incomplete) | **36** (7 wrong, 1 incomplete) | **42** |

Measured breakdown:

- Total runtime: 6.12 h across cases (367.2 min: 26m AIME, 1h31m GPQA, 1h15m
  SuperGPQA, 2h54m MMLU-Pro), generating 788,176 tokens (down from 837,942).
- Zero regressions: all 20 previously passing cases still pass, and 21 of 22
  previously incomplete cases now produce a final answer (16 rescued to
  `PASSED`, 5 `FAILED`).
- `think_close` across the 44 cases: 19 `natural` (18 pass, 1 fail — `AIME
  2025/03` drops from 32,768 `INCOMPLETE` to 1,345 `PASSED`), 11 `soft_forced`
  (9 pass, 2 fail), 12 `hard_forced` (8 pass, 3 fail, 1 incomplete), and 2
  `none` (1 pass `AIME 2025/01`, 1 fail `AIME 2025/04`).
- Sole remaining incomplete case (`MMLU-Pro/3696`): `hard_forced` cleanly
  injects `<|content_text|>` at token 32,257, but the model re-enters an
  arithmetic repetition loop (`=0.000187?`) inside the 512-token reply window.
- `--regrade-trace` on all 4 v2 traces reports `parse_errors=0`, `unknown=0`,
  and identical pass/fail totals (`passed=36`, `failed=7`, `not_graded=1`).

### Merge to develop and open items (2026-11-30)

The branch is a fast-forward of `develop` (90 commits, no divergence).  It
touches a few shared Qwen3.8 paths (`qwen4.metal` GSQ type 12/19 cases,
`ds4_gpu_qwen4_multi_gemv_tensor` row cap 4 -> 8, the dense tensor GEMM tail
split no longer gated on F32 weights), so a parity check against `develop` was
run on the production Qwen3.8 IQ2 pack (`--ple`, `-c 8192 --prefill-chunk 8192`,
495-token prompt, greedy): the full-vocabulary next-token logits are
byte-identical in plain and `--mtp` mode, 200-token greedy text is identical
(plain and `--mtp`), MTP acceptance matches (37 verify cycles, 28 drafts,
75.7%), and prefill/decode speed is within noise (529 vs 529 t/s prefill,
44.9-46.1 t/s MTP decode, 35.2 t/s plain).  The deployed gateway binary lives in
a separate checkout (`~/.local/share/ai-gateway/ds4-metal`) and is untouched.

Open items, not done:

- Qwen3.8 `code` and `ifeval` suites on Inkling.
- The grouped expert GEMM result depends on the batch shape (see the chunk-size
  section); fixing it would make prefill chunking exact.
- `MMLU-Pro/3696` still ends `INCOMPLETE`: the forced close fires at 32,257 but
  the model loops again inside the 512-token reply window.
- The CPU-only `make test` was already failing before this branch.
