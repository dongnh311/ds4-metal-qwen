# Qwen4-35B-A3B in production

What runs behind the local AI-Gateway, why each setting is there, and what is
still open. State of 2026-12-26. Update this file with every change to the row;
[DEPLOY_AI_GATEWAY.md](DEPLOY_AI_GATEWAY.md) is how to make one.

## State

| | |
| --- | --- |
| Registry row | `unsloth--Qwen4-35B-A3B-UD-Q4_K_M`, port 18087 (Qwen3.8 is on 18086; the gateway on 8090) |
| Model | **UD-Q5_K_XL, on trial** since 2026-12-26 at the owner's request; UD-Q4_K_M before. The row keeps its name |
| Installed build | `prod/qwen4-q5-20261226` |
| DFlash2 drafter | **on** |
| Qwen3.8 on this build | not run yet, see Open |

**Do not go back to `prod/qwen4-dflash2-20261225` (`fcf31f7d`) with the drafter
on.** That build replays the whole conversation at most tool calls (10 s and
more from 12K tokens of context on).

## The command

The registry (`~/.local/ai-gateway/runtime-registry.json`) holds the live one.
Paths below are relative to `~/.local/share/ai-gateway/ds4-models/`.

```sh
DS4_METAL_DISABLE_QUEUE_KEEPALIVE=1 DS4_QWEN4_PLE_PREFETCH_FULL=0 \
DS4_QWEN4_MTP_DRAFT_VOCAB=Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt \
DS4_QWEN4_KV_GROW=1 DS4_QWEN4_KV_Q4=0 DS4_QWEN4_VISION_REWIND=1 DS4_QWEN4_PLD=1 \
DS4_QWEN4_DFLASH_VOCAB=qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-draft-vocab.txt \
ds4-server --metal -m qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  -c 262144 --prefill-chunk 8192 \
  --mtp --mtp-model qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-vi-code-Q8_0.gguf \
  --mtp-timing --think-budget 4096 \
  --kv-disk-dir ~/.local/share/ai-gateway/ds4-kv-cache-qwen4-35b-q5 --kv-disk-space-mb 32768 \
  --kv-cache-cold-max-tokens 262144 --kv-cache-min-tokens 4096 --rewind-point-min-tokens 512 \
  --vision qwen4-35b-a3b/mmproj-F16.gguf \
  --dir-steering-file adapters/qwen4-35b-refusal-8-31.f32 --dir-steering-ffn 0.7 \
  --host 127.0.0.1 --port 18087
```

`DS4_QWEN4_DFLASH_VOCAB` and `--mtp-model` are all that the drafter adds;
without the two, the built-in MTP layer drafts.

| File | sha256 |
| --- | --- |
| `Qwen4-35B-A3B-DFlash2-vi-code-Q8_0.gguf` | `a128e77ceda299cd2686a2f6cc7a75e8ca7882331cc1a97fc563c18b6f066470` |
| `Qwen4-35B-A3B-DFlash2-draft-vocab.txt` | `e433994324cb670e1e870769fa36c5831bd2ddff66404f98382670abd65e79f3` |

Both are in the public Hugging Face repository
`dongnhdev/Qwen4-35B-A3B-DFlash2-vi-code-GGUF`, with the safetensors.

Settings that look removable and are not:

- `DS4_QWEN4_PLD=1` drafts from the text itself: file edits gain about half,
  prose loses 1.5%. Do not copy it to rows that receive `logit_bias` bans
  without measuring.
- `DS4_QWEN4_KV_Q4=0` keeps the KV cache at F16.
- `--kv-disk-dir`: one per quantization. A checkpoint names only the
  architecture, so one of Q4_K_M would load into Q5_K_XL without a word.
- `--think-budget 4096` ends greedy thinking that would loop to the context's end.
- `max_concurrent` is 1 in the registry: a second request gets a 429.

Temperature, since 2026-12-26 and by the owner's decision: **1.0 with thinking
on, 0.7 with thinking off**, the same for Qwen3.8 (top_p 0.95, top_k 20). It is
the gateway's, not the server's: `temperature` and `temperature_think_off` in
the model's profile (`config/model-profiles/` in AI-Gateway-MLX, staged by
`scripts/restage.sh`). A temperature a client sends wins, and one in the
registry row's `options` holds for both modes, so the rows carry none: saving a
temperature in the Dashboard puts one back. A gateway older than that date
rejects the whole profile for the unknown key and falls back to its global
sampling. Until then both modes ran at 0.6, and so did every measurement below.

## Measured

Full nextgen evaluation of UD-Q4_K_M (seven suites, no errors), without and
with the drafter:

| | MTP | DFlash2 |
| --- | --- | --- |
| Code / tools / faithfulness | 64/67, 38/44, 8/9 | the same |
| Vietnamese / reasoning | 30/30, 42/44 | the same |
| Instruction following | 166/200 | 163/200 (p 0.63) |
| Median speed | 72 t/s | 117 t/s |
| Code | 79 t/s | 199 t/s |
| Memory at 240K tokens | 13 GB | 15 GB, some swap |

Agent turns through launchd (12K tokens of context, temperature 0.6, eight tool
calls), drafter on: `fcf31f7d` stalled in 7 of 88 chunks and made 38 t/s;
`1b1a94dd` stalled in none of 71 and made 117 t/s, and 103 to 106 through the
gateway with other work on the machine. Real tool traffic made 68 to 72 t/s with
the MTP layer. (The message of `03bb541b` says 40 and 194: those were divided by
the client's time, which misses calls that arrive in one piece. Read decode
speed from the server's log.)

UD-Q5_K_XL on `prod/qwen4-q5-20261226` against Q4_K_M on the build before,
interleaved, t/s: +0.2% (se 1.3) at temperature 1.0 from a shell, +5.0% (se 2.0)
at 1.0 and +5.1% (se 3.3) at 0.7 as launchd jobs on a busy machine; the time of
a cycle is the same within the noise. Its file is 4.2 GB larger.

## Switching parts of the drafter off

Each of these set to 0 removes one part, to find which one a fault comes from:
`DS4_QWEN4_DRAFT_TREE` (a chain instead of a tree), `DS4_QWEN4_SCREEN` (4-bit
screening of the output matrix), `DS4_QWEN4_DFLASH_I4` (4-bit drafter, and the
screen with it), `DS4_QWEN4_SPEC_TILES` and `DS4_QWEN4_MOE_TILES` (tensor-op
layouts), `DS4_QWEN4_FEW_ROWS` (kernels for a few rows), `DS4_QWEN4_SPEC_POLL`
(polling for the GPU). `DS4_QWEN4_SPEC_GATE=1` opts into committing the next
verify's start ahead behind `kernel_ds4_gate` (off by default).
[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md)
explains them. Greedy text may part from the reference where two tokens are
nearly tied; that is rounding, not a fault.

## Traps already paid for

- **A shell is not the gateway.** Its children run under launchd, with late
  timers and a lower priority. Read tokens per second in the gateway's log
  after a deploy.
- **Greedy tests miss the tool-call path.** The server goes back to a block's
  start where the sampling changes, only at a temperature above zero. Test with
  agent turns, 12K tokens of context or more, at the live temperatures.
- **`ds4-eval` never loads a drafter.** Evaluate it through the server.
- **Two test servers must not share a `--kv-disk-dir`.**
- `kill -0` succeeds on a gateway child that has exited; read `ps -o stat=` and
  ignore `Z`.

## Open

0. **UD-Q5_K_XL has no accuracy numbers yet**: run the full nextgen evaluation
   (about 2 hours, holds the slot, ask first) against
   `qwen4-35b-final-20261225`, and measure memory at 240K tokens beside
   SmartShop.
1. Smoke Qwen3.8 on the installed build. Every ds4 row shares the binary, and
   this deploy went out without it for want of memory; the owner agreed. With
   that row's settings the change only allocates one more row of logits.
2. Qwen3.8's full regression gate (`speed-bench/qwen-regression`) has not run
   against this work, only its smokes on `fcf31f7d`, identical to the build
   before. Both need about 43 GB: only when the owner says the machine is free.
   Record a fresh reference with `prod/qwen4-parallel-calls-20261224` first; the
   stored one is stale.
3. A Q6 build of the model waits until 200 t/s is reached; code is there,
   Vietnamese (about 120) is not.

## Rollback

From Q5_K_XL to Q4_K_M: restore the row from
`runtime-registry.json.bak-prod-qwen4-q5-20261226` and stop the slot in a quiet
window. The build may stay, and Q4_K_M's disk KV cache is where it was.

The drafter off, on any build: take `--mtp-model` and
`DS4_QWEN4_DFLASH_VOCAB` out of the row, or restore the row from
`runtime-registry.json.bak-prod-qwen4-dflash2-fix-20261226` (the row only: others
may have changed since). The last build without this work:
`./deploy-ai-gateway.sh install prod/qwen4-parallel-calls-20261224`.
