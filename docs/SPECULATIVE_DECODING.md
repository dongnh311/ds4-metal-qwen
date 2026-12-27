# Speculative Decoding

[README](../README.md)

Speculation proposes future tokens with a smaller draft block, then checks
them with the main model. An accepted prefix advances generation by several
tokens in one verification pass. It does not accelerate prefill.

It is opt-in. Gains depend on the prompt, model, backend, and context length;
poor acceptance can make it slower. Measure your workload rather than assuming
that a draft model always helps.

## DeepSeek Flash: DSpark

DSpark is a separate support GGUF, not a standalone language model. It proposes
up to five future tokens. Match its checkpoint to the main model:

| Main checkpoint | Download | Support file |
| --- | --- | --- |
| Flash 0731 | `ds4f-dspark` | `gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf` |
| Flash Vision Experimental | `ds4f-vision-dspark` | `gguf/DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf` |

For the 0731 Q2 model:

```sh
./download_model.sh ds4f-q2
./download_model.sh ds4f-dspark
./ds4 --dspark --mtp-model gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

For Vision Experimental, substitute its matching main model and support file.
Do not mix the two checkpoints. DSpark is not supported for PRO.
The same flags work in `ds4-agent` and non-batched `ds4-server` requests.

The support file adds about 5.6 GiB of weights plus runtime state. On Metal,
the main model can be resident or SSD-streamed. DSpark replaces the legacy
one-stage MTP drafter for that run; the two are not stacked.

Resident M5 paths batch supported verifier expert rows, including two-Mac TP.
On DGX Spark, resident Q2 also batches the seed with longer drafts and uses
small-batch Q8 and expert kernels. No extra flags are needed.
The scheduler can back off when drafting is unproductive. Defaults select the
fast paths; diagnostic environment variables are not needed for normal use.
Recorded comparisons are in [the QA guide](../QA_BEFORE_RELEASES.md).

For the tested Strix Halo coding configuration, use `--dspark --dspark-confidence 0.7` with the default five-token draft cap and scheduler. Client sampling is temperature `1.0`, `top_p=0.95`, `min_p=0`, and `top_k=0`; high reasoning was also checked on coding and tool-use requests. This uses opportunistic sampling as described below; exact-mode throughput is not qualified by these measurements. `--mtp-draft` controls legacy autoregressive MTP, not the DSpark draft width.

## GLM: built-in MTP

GLM's draft block is already in its main GGUF:

```sh
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --mtp
```

`--mtp-timing` also enables it and prints acceptance and timing counters.
The current GLM cycle commits up to two tokens. No external support file is
needed, and ordinary decode remains the default.

## Qwen3.8: built-in MTP

Both Qwen downloads include MTP and native BF16 n-grams in the main GGUF:

```sh
./download_model.sh qwen38-q4k
./ds4 --mtp
```

Ordinary decode uses the same file with `--mtp` omitted. For non-zero
temperature, add `--mtp-exact-sampling` to preserve the target sampling
distribution. See [Qwen setup](QWEN38_FLASH_NEXT.md) for Metal and CUDA.

The cycle drafts one token ahead by default and engages a **second, chained
draft** (one extra nextn-layer step conditioned on the predictor's own
stream, verified in a 3-row pass) while recent first-draft acceptance is
perfect, disengaging after repeated second-draft rejections.
`DS4_QWEN4_MTP_DEPTH=2` or `=3` fixes the depth;
`0` (default) is the adaptive policy.

## Qwen4-35B: DFlash2 drafter

On Metal, Qwen4-35B-A3B can draft with DFlash2, a separate five-layer block
that proposes up to seven tokens at once. `gguf-tools/qwen4_dflash2_gguf.py`
converts the published safetensors to a GGUF of about 0.5 GB:

```sh
python3 gguf-tools/qwen4_dflash2_gguf.py --help
./ds4-server -m Qwen4-35B-A3B.gguf --mtp --mtp-model Qwen4-35B-A3B-DFlash2-Q8_0.gguf
```

Any other `--mtp-model` file is refused for this model. The drafter replaces
the built-in MTP layer, which still drafts where the drafter has no context.
Each cycle verifies a tree of up to eight rows: the likeliest continuations,
siblings included, as many as are expected to pay for their row. The accepted
path is committed from saved layer inputs, without a second forward.
`DS4_QWEN4_DRAFT_TREE=0` keeps the draft a single chain.

A request that samples with a `top_k` is drawn by Gumbel noise: the token taken
is the one with the largest log probability plus noise, among those that
`top_k`, `top_p` and `min_p` leave. The noise of a token is a hash of its id and
the random generator's next number, so this is an ordinary draw from the same
distribution, one number a token. The drafter computes the same noise ahead of
the verify and drafts what is likely to be drawn, not just what is likely; a
network of 233 numbers weighs the two. What is drawn never depends on the
draft. A seed gives another text than in builds before this.
`DS4_QWEN4_SHARED_NOISE=0` draws the way those did. Greedy requests, requests
without a `top_k` and all other models are not touched.

`DS4_QWEN4_DFLASH_VOCAB=FILE` (one token id per line) limits the drafter's
output to a subset of the vocabulary, which makes a draft cheaper; the target
still picks from all of it. `DS4_QWEN4_DFLASH_TIMING=1` prints cycle times.

On GPUs whose tensor operations read 4-bit weights, the drafter runs on 4-bit
copies of its matrices, made at load. The verified rows then go through a
4-bit copy of the output matrix first (about 290 MB more memory), and only the
groups of 32 tokens that come near the best one, or that the request's
temperature and `min_p` leave in reach, are computed again at full precision;
those logits are the same bits as without the copy. How near is a measured
margin, about 2.5 times the largest error seen over 745 million logits, not a
proven bound. Requests with `min_p` 0 at a non-zero temperature use the full
matrix, and so does any caller that reads every logit.
`DS4_QWEN4_SCREEN=0` always uses the full matrix, and
`DS4_QWEN4_DFLASH_I4=0` keeps the drafter at 8 bits, without the screen.

With a drafter loaded, the target's dense Q8_0 projections also get a second
copy in the order the GPU's tensor operations read fastest. It costs about
1.4 GB of memory, changes no bit of the result and is skipped when experts are
streamed; `DS4_QWEN4_SPEC_TILES=0` turns it off. While a verify runs, the CPU
sleeps until the GPU has done half of the layers and then polls for the end,
which keeps a core busy for part of each cycle; `DS4_QWEN4_SPEC_POLL=0` makes
it sleep until the GPU signals. No timer is involved: macOS batches those of a
server that launchd or one of its jobs started, and a sleep of 10 ms takes 40
to 50 there.

With `DS4_QWEN4_SPEC_GATE=1`, the first layer's start of the next verify is
committed while the drafter still runs, behind a kernel that holds the GPU
until the host has written the tree's rows (`kernel_ds4_gate`). When the host
is late by more than some milliseconds, the GPU goes on without them and the
verify is run again. It defaults to off because it relies on post-commit
CPU-to-GPU shared-buffer visibility outside the Metal specification.

With the drafter, every verified row is sampled with the request's settings,
with or without `--mtp-exact-sampling`: a seeded request follows the same
draws as ordinary decoding.

[QWEN4_35B_PRODUCTION.md](QWEN4_35B_PRODUCTION.md) has the settings the local
gateway uses, with measured speed and accuracy.

## Sampling and reproducibility

At temperature zero, accepted drafts must match the target's greedy
continuation. At non-zero temperature, the default mode is opportunistic:
ordinary tokens use the requested sampling settings, but matching greedy
drafts are accepted directly. Sampling resumes when the proposed suffix does
not match. This is deliberately more deterministic than ordinary sampling.

Use `--mtp-exact-sampling` to preserve the ordinary target sampling
distribution. Exact mode accepts greedy proposals with their target
probability and samples from the remaining distribution on rejection.

When a verified block crosses a tool sampling-mode boundary (for example
entering tool-call syntax during server decoding), the server rewinds to the
block start and re-evaluates the boundary token so the next sample uses the
new mode. Under exact sampling that rewind restores a pre-verify snapshot of
the recurrent state instead of resetting the graph, so long retained
contexts are not replayed at every boundary.

Accepted tokens keep the state produced by the batched verifier. Floating-point
reduction order can differ from one-token decode, so long greedy continuations
need not be byte-identical. For DeepSeek comparisons against the ordinary
target-only path, use `--quality` or `--dspark-strict`; these disable the
speculative acceptance path. They do not promise identical output across
different hardware or execution configurations.

Session-batched serving uses ordinary target decoding instead of combining
DSpark/MTP with the session batch. See [serving](SERVER.md#multiple-sessions).
