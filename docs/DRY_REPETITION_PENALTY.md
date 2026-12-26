# DRY repetition penalty (ds4-server)

A DRY ("don't repeat yourself") penalty in the server's sampler, added to fight
the degenerate reasoning loops seen on Qwen4-35B at long context: the model
dithers before a tool call and repeats a short phrase
("Let me do it.\n\nNow.\n\nGo.\n\n…") for thousands of tokens until `--think-budget`
forces the thinking closed or the gateway cuts the turn.

**Status (2026-12-26): mechanically verified, real-loop benefit UNPROVEN. Off by
default. Not merged to develop, not deployed.** See "What is and isn't proven".

## What it does

Only tokens that would extend an *exact* suffix repeat beyond `allowed_len` are
penalized, so ordinary prose and code — short, non-degenerate repeats — are left
alone. It is applied in two places, both in `ds4_server.c`, reusing the machinery
built for `logit_bias`; the `ds4.c` sampler and the GPU speculative cycles are
unchanged:

1. **Boundary token** of every speculative block: the session logits are copied,
   the penalty subtracted from each repeat-continuation token, and the copy
   sampled (the session keeps raw logits, exactly as `logit_bias` does).
2. **Drafted tail** of a block: a drafted token whose verbatim repeat reaches
   `reject_len` is rejected like a banned draft — the block's prefix is kept, the
   tail rewound, and the next boundary resampled with the penalty. This bounds
   how long a loop can run inside a speculative block without touching the GPU
   cycle.

The penalty is `multiplier * base^(match_len - allowed_len)`, taking the largest
match per token, over the last `window` generated tokens of the turn (the prompt
is not matched). An overlap cap stops a run from matching itself.

## Knobs (environment, off unless the first is set)

| Variable | Default | Meaning |
| --- | --- | --- |
| `DS4_DRY_MULTIPLIER` | `0` (off) | penalty scale; a sane starting point is `0.8` |
| `DS4_DRY_BASE` | `1.75` | growth per token of match beyond `allowed_len` |
| `DS4_DRY_ALLOWED_LEN` | `2` | a repeat this long or shorter is free |
| `DS4_DRY_WINDOW` | `512` | how many recent tokens are matched (cap 2048) |
| `DS4_DRY_REJECT_LEN` | `allowed_len + 1` | a drafted tail token repeating this long is rejected |
| `DS4_DRY_THINKING_ONLY` | `1` | apply only inside `<think>`, where every observed loop was |

Ignored with `--batched-session` (like `--think-budget`). When enabled the server
logs `DRY repetition penalty on: …` at start and `DRY rejected N repeating
speculative tokens` per turn that triggered a tail rejection.

## What is and isn't proven

- **Proven.** Unit tests (`test_dry_repetition_penalty` in the `--server` group)
  cover the penalty, the per-token reject, the thinking-only gate, the
  grows-with-length property and the "no penalty for distinct text" case. In a
  live server on the Q4 model with the DFlash2 drafter, DRY fires on real
  degenerate text (13–25 drafted repeat tokens rejected per turn) and leaves
  normal Vietnamese and code generation untouched — no spurious rejections, no
  quality change in a smoke.
- **Not proven.** That DRY *rescues* a genuinely stuck loop. The production loops
  arose only at ~140K tokens of frustrated agentic context; priming a short
  context with up to ~3800 tokens of the model's own real loop text did **not**
  reproduce the stuck state — the model escaped on its own at temperature 1.0 and
  0.6, with DRY off as well as on. So off-vs-on could not be compared on a real
  loop. Proving the benefit needs a full ~140K-token replay of the exact turn
  (reconstructing the gateway's prompt), which has not been done.

## Before deploying

Measure on a reproduced real loop first. Without that, enabling it on PROD is a
bet that an unproven penalty helps more than it risks. If deployed, start with
`DS4_DRY_MULTIPLIER=0.8 DS4_DRY_THINKING_ONLY=1` and read decode t/s and the
nextgen evaluation against the Q4 baseline, because the boundary token now takes
the logit-copy path on every thinking step instead of the fast sampler.
