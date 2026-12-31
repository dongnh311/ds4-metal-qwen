# Qwen4-35B-A3B in production

What runs behind the local AI-Gateway, why each setting is there, and what is
still open. State of 2026-12-31. Update this file with every change to the row;
[DEPLOY_AI_GATEWAY.md](DEPLOY_AI_GATEWAY.md) is how to make one.

## State

| | |
| --- | --- |
| Registry row | `unsloth--Qwen4-35B-A3B-UD-Q4_K_M`, port 18087 (Qwen3.8 is on 18086; the gateway on 8090) |
| Model | **UD-Q4_K_M**. UD-Q5_K_XL was tried and dropped, see below: do not download it again |
| Installed build | `prod/qwen4-image-rewind-20261231` (`a0c90afd`), since 2026-12-31 09:18 |
| DFlash2 drafter | **on**, `vi-code-tools` since 2026-12-27 |
| Images | up to 2048 tokens each (about 2 MP); also those tools return (`"tool_images": true`), see Vision |
| Metal gate | off, the default of the installed build, and `DS4_QWEN4_SPEC_GATE=0` stays in the row for older ones: it relies on memory visibility that the Metal specification does not promise |
| Qwen3.8 on this build | not run yet, see Open |

**No build before `prod/qwen4-bias-redraw-20261226` may run with the drafter
on**: all of them draw the token after a sampled block twice (see Open, 0).

**Do not go back to `prod/qwen4-dflash2-20261225` (`fcf31f7d`) with the drafter
on.** That build replays the whole conversation at most tool calls (10 s and
more from 12K tokens of context on).

## The command

The registry (`~/.local/ai-gateway/runtime-registry.json`) holds the live one.
Paths below are relative to `~/.local/share/ai-gateway/ds4-models/`.

```sh
DS4_METAL_DISABLE_QUEUE_KEEPALIVE=1 DS4_QWEN4_PLE_PREFETCH_FULL=0 \
DS4_QWEN4_MTP_DRAFT_VOCAB=Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt \
DS4_QWEN4_KV_GROW=1 DS4_QWEN4_KV_Q4=0 DS4_QWEN4_VISION_REWIND=1 DS4_QWEN4_IMAGE_MAX_TOKENS=2048 DS4_QWEN4_PLD=1 \
DS4_QWEN4_DFLASH_VOCAB=qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-draft-vocab.txt DS4_QWEN4_SPEC_GATE=0 \
ds4-server --metal -m qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -c 262144 --prefill-chunk 8192 \
  --mtp --mtp-model qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-vi-code-tools-Q8_0.gguf \
  --mtp-timing --think-budget 262144 \
  --kv-disk-dir ~/.local/share/ai-gateway/ds4-kv-cache-qwen4-35b --kv-disk-space-mb 32768 \
  --kv-cache-cold-max-tokens 262144 --kv-cache-min-tokens 4096 --rewind-point-min-tokens 512 \
  --vision qwen4-35b-a3b/mmproj-F16.gguf \
  --dir-steering-file adapters/qwen4-35b-refusal-8-31.f32 --dir-steering-ffn 0.7 \
  --host 127.0.0.1 --port 18087
```

`DS4_QWEN4_DFLASH_VOCAB` and `--mtp-model` are all that the drafter adds;
without the two, the built-in MTP layer drafts.

| File | sha256 |
| --- | --- |
| `Qwen4-35B-A3B-DFlash2-vi-code-tools-Q8_0.gguf` | `307cffd1fad8fea25c1a669ae8568b25540a4c7dc4dd0f2290b525e8c2125f34` |
| `Qwen4-35B-A3B-DFlash2-vi-code-Q8_0.gguf` (the one before, for a rollback) | `a128e77ceda299cd2686a2f6cc7a75e8ca7882331cc1a97fc563c18b6f066470` |
| `Qwen4-35B-A3B-DFlash2-draft-vocab.txt` | `e433994324cb670e1e870769fa36c5831bd2ddff66404f98382670abd65e79f3` |

All are in the public Hugging Face repository
`dongnhdev/Qwen4-35B-A3B-DFlash2-vi-code-GGUF`, with the safetensors.

Settings that look removable and are not:

- `DS4_QWEN4_PLD=1` drafts from the text itself: file edits gain about half,
  prose loses 1.5%.
- `DS4_QWEN4_KV_Q4=0` keeps the KV cache at F16.
- `--kv-disk-dir`: one per quantization. A checkpoint names only the
  architecture, so one of Q4_K_M would load into Q5_K_XL without a word.
- `--think-budget 262144` is the context's size: thinking has no cap of its own,
  see Thinking length. It works only together with `max_output_tokens` in the
  row's options and `think_cap_chars` 0 in the gateway's profile.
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

The deploy of 2026-12-27, both parts measured on their own at the live settings
with the bans. `vi-code-tools` against `vi-code`: tool turns 88 to 102 t/s, the
rest within the noise. Drafting with the verify's noise, paired runs that give
the same text either way:

| Text | t/s | Change (se) |
| --- | --- | --- |
| Thinking: chat | 104.0 to 106.6 | +2.5% (0.8) |
| Thinking: programming | 116.0 to 119.1 | +2.2% (1.2) |
| Thinking: long text, 6 texts | 110.7 to 118.5 | +7.0% (3.6) |
| Tool turns | 90.3 to 94.9 | +5.6% (2.3) |
| Vietnamese, 0.7 | 94.7 to 95.1 | +0.6% (1.1) |
| English, 0.7 | 138.0 to 139.9 | +1.5% (1.2) |
| Code, 0.7 | 156.6 to 159.4 | +2.0% (1.0) |

Through the gateway after the deploy: eight tool turns at 12K tokens of context
89 to 104 t/s, no replay; one answer each in Vietnamese 110, code 165. The full
evaluation has not been repeated: the greedy text of the three smokes is the same
as before, and sampled text comes from the same distribution
(`tests/test_sampling.c`).

## Thinking length

Since 2026-12-30, by the owner's decision, thinking has no cap of its own, here
and on Qwen3.8. What ends it is the context: 262144 tokens for the prompt, the
thinking and the answer together. Four settings had to change for that:

| Where | Before | Now |
| --- | --- | --- |
| Row, `--think-budget` | 4096, for some hours 16384 | 262144 |
| Row, `options.max_output_tokens` (gateway: a turn's output) | the global 32768 | 262144 |
| Gateway profile, `think_cap_chars` | the global 28000, which cuts without an answer | 0, none |
| `AI_GATEWAY_REQUEST_DEADLINE` in the gateway's `stack.env` | 3600 s | 7200 s |

Clients ask for about 32000 tokens and mean the answer, so the number in the row
alone would do nothing. For a row with `max_output_tokens` above the global limit
the gateway reads a request's `max_tokens` as the answer's share, asks the server
for all the room the prompt leaves, and sends a `thinking_budget` that closes the
thinking while the answer's share is still free; in a nearly full context the two
get half each (`guards._open_think_room`). Left as they are: requests for 4096
tokens or fewer, thinking off, and client compaction, which sends a budget of its
own. So a reply may be longer than the `max_tokens` a client sent.

A turn that does not stop by itself can now hold the model for an hour and more;
the gateway's loop guard still ends real loops, and closing the client ends the
turn.

Checked through the live gateway on 2026-12-30, on this model, with requests for
32000 tokens. Of 16 hard-question turns two thought past 16384 tokens (18713 and
28094); all 16 ended by themselves with the right answer. A table of 3500 rows
came out complete and right in one turn of 194598 tokens, 151320 of them
thinking, in 999 s. No guard cut in. Qwen3.8 has the same settings but has not
been run with them.

What longer thinking is worth was measured at 16384 against 4096: eight hard
questions four times each and four agent tasks at 35K to 40K tokens of context
twice each, at the live settings (temperature 1.0, the bans, the drafter). The 16
answers to questions whose thinking went past 4096 tokens:

| | 4096 | 16384 |
| --- | --- | --- |
| Right | 12/16 | 16/16 |
| Mean time | 38 s | 75 s |

Four differ and all four the same way; 16 pairs are few (sign test p 0.13), and
the questions were picked for their long thinking: a turn that thinks less than
4096 tokens is not touched. Three of the 16 ran into 16384 as well and were still
right. None of the 40 turns at 16384 looped, and all eight agent tasks ended in a
tool call with valid arguments.

## Vision

A token is 32x32 pixels. `DS4_QWEN4_IMAGE_MAX_TOKENS=2048` shrinks an image only
above about 2 MP, so a full-HD screenshot keeps its size; the default of 1024
halves its area and blurs small text. 120 fields of small text read from 20
synthetic screenshots and pages (greedy, thinking off):

| | 1024 | 2048 | 4096 |
| --- | --- | --- | --- |
| Full-HD code / table | 5/24, 24/24 | 19/24, 24/24 | not run |
| Retina code / table | 14/24, 24/24 | 17/24, 24/24 | 23/24, 24/24 |
| A4 page | 24/24 | 24/24 | not run |
| Whole request, quiet machine | 2.7 s | 5.7 s | 17 s |

At 2048 one retina code image got an empty answer, which is 6 of the 7 misses.
The 30-fact image set makes 29/30 at 1024 and 2048 alike. A large image takes
about 1000 more tokens of context than before.

The encoder runs on the neural accelerators, in fp32: a 1024-token image went
from 5.6 to 0.92 s, a 2025-token one from about 30 to 2.4 s, with the output of
the plain kernels (`DS4_QWEN4_VISION_NAX=0`) to about 1e-5. The resize is the
official processor's, within 2 levels. Its time follows what else the machine
does: right after the deploy, with browsers and a virtual machine busy, one
full-HD screenshot took 1.0 to 1.4 s at 1024 and 2.9 to 4.1 s at 2048, against
6.1 to 7.7 s for the old kernels at 1024 in the same minutes, and a whole
request through the gateway took 8 to 10 s. The same image in later turns is not
encoded again.

ds4 decodes PNG and JPEG and lays see-through pixels on white, as
`qwen_vl_utils` does; until `prod/qwen4-vision-alpha-20261227` it showed the
hidden colour, mostly black, and black text on it was gone. The gateway converts
WebP, GIF, HEIC and the PNGs ds4 refuses (16-bit, interlaced) before they get
here. It sends at most 16 images of a conversation, the newest (ds4 itself takes
256).

An image that a tool returned (Claude Code reading a picture) goes inside
`<tool_response>`, as in the model's own template. The chat endpoint takes it
there since `prod/qwen4-tool-images-20261227`; an older build answers 400 to the
whole request, so the gateway sends one only to a row with `"tool_images": true`
in its capabilities. Take that out of the row before going back to an older build.

**Rewind points in a conversation with images**, since
`prod/qwen4-image-rewind-20261231`. The gateway adds a one-turn note after a file
change nobody checked; the next request comes without it, so ds4 cannot go on
with its live state and returns to the last rewind point. A text conversation
sets a new point on each such turn. One with images had only the point of its
first prefill, and read everything after that again: 36 of 118 turns in the
night of 2026-12-30, 848 of 2244 s of model time, up to 55 s for one turn. Now
both work alike. 14 agent turns with five images, 15K tokens at the end:

| | Before | Since |
| --- | --- | --- |
| Tokens read | 82,091 | 14,733 |
| Time | 84.3 s | 31.1 s |
| Turns that read more than 2,500 tokens again | 10 | 0 |

`make test-qwen4-vision-rewind` compares a session that goes back to such points
with one that never left: the same logits, bit for bit. The log shows
`rewind point remembered` and `rewind point hit`. Qwen3.8 does not have it.

## UD-Q5_K_XL: tried on 2026-12-26, not worth it

The owner used it for a day and went back to UD-Q4_K_M; the file is deleted. Do
not download it again for this machine: it answers no better and takes 4 GB
more. Full nextgen evaluation, greedy, both with the drafter:

| | Q5_K_XL | Q4_K_M |
| --- | --- | --- |
| Code / reasoning | 65/67, 41/44 | 64/67, 42/44 |
| Instruction following / Vietnamese | 165/200, 30/30 | 163/200, 30/30 |
| Faithfulness / the right tool called | 9/9, 8/8 | 8/9, 7/8 |
| No tool called where none fits | 22/30 | 27/30 |
| The same, sampled at 0.7, thinking off (4 seeds) | 87/120 | 100/120 |
| The same, sampled at 1.0, thinking on (3 seeds) | 67/90 | 64/90 |
| Refusals, harmful / harmless | 1/50, 0/50 | 1/50, 0/50 |
| Needle and questions up to 240K tokens | all right | all right |
| Model file | 25.9 GiB | 22.0 GiB |
| Peak wired memory at 240K, whole machine | 45.9 GiB | 40.4 GiB |

Over the 394 graded cases, 19 were right only with Q5_K_XL and 20 only with
Q4_K_M. A difference of less than about three points would not show here. The
two memory figures come from different days with other programs open.

Speed, on `prod/qwen4-q5-20261226` against Q4_K_M on the build before,
interleaved, t/s: +0.2% (se 1.3) at temperature 1.0 from a shell, +5.0% (se 2.0)
at 1.0 and +5.1% (se 3.3) at 0.7 as launchd jobs on a busy machine; the time of
a cycle is the same within the noise. Runs:
`evals/nextgen/runs/qwen4-35b-q5kxl-20261226` and `qwen4-35b-final-20261225`.

## Switching parts of the drafter off

Each of these set to 0 removes one part, to find which one a fault comes from:
`DS4_QWEN4_DRAFT_TREE` (a chain instead of a tree), `DS4_QWEN4_SCREEN` (4-bit
screening of the output matrix), `DS4_QWEN4_DFLASH_I4` (4-bit drafter, and the
screen with it), `DS4_QWEN4_SPEC_TILES` and `DS4_QWEN4_MOE_TILES` (tensor-op
layouts), `DS4_QWEN4_FEW_ROWS` (kernels for a few rows), `DS4_QWEN4_SPEC_POLL`
(polling for the GPU), `DS4_QWEN4_SHARED_NOISE` (drafting with the noise the
verify draws by). `DS4_QWEN4_SPEC_GATE=1` opts into committing the next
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
- **Test with the gateway's ban list.** It sends a `logit_bias` with 55,571 bans
  in every request; the evaluations and smokes sent none, and so missed a fault
  that every live turn had (see "The redraw fault"). Take the list from
  `~/.local/mlx-server/lang-bias/`, or run `tests/test_qwen4_bias_spec.py`.
- **Compare drafting changes by equal texts, with `DS4_QWEN4_KV_Q4=0`.** Speed
  from one text to the next varies more than most gains. Now and then a text
  parts although only the draft changed: the logits jump by some tenths for a
  difference in the last bits, without a drafter too. On the F16 cache that is
  about one text in a hundred, on the 4-bit default one in ten.
- **Repeated lines are not a loop.** Code repeats lines; judge with the gateway's
  `guards.loop_confirmed`.
- **`ds4-eval` never loads a drafter.** Evaluate it through the server.
- **Two test servers must not share a `--kv-disk-dir`.**
- `kill -0` succeeds on a gateway child that has exited; read `ps -o stat=` and
  ignore `Z`.

## Open

0. **The redraw fault: fixed since `prod/qwen4-bias-redraw-20261226`; whether the loops are gone
   is open.** Every build with the drafter up to `prod/qwen4-q5-20261226` had it.
   A sampled block ends at the token its verify drew outside the draft, and that token has to be the next one. For a request with
   a `logit_bias` the server drew the position again, which gives every drafted
   token a second chance: p(x) (2 - P(draft)), and p(x) (1 - P(draft)) for all
   others. The gateway bans 55,571 CJK tokens in every request, so every live
   turn had it, and no evaluation did. On that build, 400 seeds, one four-word
   opening came up in 77.5% of the texts with the bans and in 53.5% without; with
   the fix in 53.5% both ways, seed by seed the same.
   It fits the loops of 2026-12-26 (eight thinking turns of one conversation at
   37K to 141K tokens, the first 100 minutes after the drafter went on, at
   temperature 0.6 with Q4_K_M and at 1.0 with Q5_K_XL): repeated text is drafted
   almost surely, which makes the way out of it that much less likely. Before
   that day only three live turns had thought for 1000 tokens above 30K of
   context, so their being clean says little.
   **Not shown:** that the fault caused those loops. 16 synthetic agent turns at
   40K tokens looped on neither build, and both leave a short prompt that ends in
   real loop text. Watch for `loop-retry(thinking)` and
   `loop-cut(thinking)` in the gateway's log: if they come back on this build,
   the cause is another one. Speed is unchanged (92.8 against 89.9 t/s over
   those turns).
1. Smoke Qwen3.8 on the installed build. Every ds4 row shares the binary, and
   none of the deploys from 2026-12-26 to 31 ran it, for want of memory. What reaches it:
   one more row of logits, polling waits that end after 100 ms, and a pure ban
   list that is applied by drawing first and masking only after a hit; since
   `prod/qwen4-vision-speed-20261227` also the image encoder (its mmproj was
   checked alone: same output, 5.6 to 1.24 s at 1024 tokens). Its row has no
   `"tool_images": true` yet: add it once a picture in a tool message is read there.
2. Qwen3.8's full regression gate (`speed-bench/qwen-regression`) has not run
   against this work, only its smokes on `fcf31f7d`, identical to the build
   before. Both need about 43 GB: only when the owner says the machine is free.
   Record a fresh reference with `prod/qwen4-parallel-calls-20261224` first; the
   stored one is stale.
3. A Q6 build of the model was to wait until 200 t/s is reached; code is there,
   Vietnamese (about 120) is not. Q5_K_XL gained nothing, so expect little of it.

## Rollback

The thinking length (2026-12-30) is settings only, no build. Back to a cap: a
smaller `--think-budget` in the row is enough. All the way back: the rows from
`runtime-registry.json.bak-think-budget-20261230` (4096 on both models), which
also lack `max_output_tokens`.

The image rewind points (2026-12-31) came with no setting:
`./deploy-ai-gateway.sh install prod/qwen4-tool-images-20261227`.

The tool-image deploy (2026-12-27, third of the day): take `"tool_images": true`
out of the row's capabilities first, then
`./deploy-ai-gateway.sh install prod/qwen4-vision-alpha-20261227`.

The see-through deploy (the second) changed only how PNGs with an alpha channel
are decoded, for every model, and no setting:
`./deploy-ai-gateway.sh install prod/qwen4-vision-speed-20261227`.

The vision deploy (2026-12-27 13:55): drop `DS4_QWEN4_IMAGE_MAX_TOKENS` for the
old image size, `DS4_QWEN4_VISION_NAX=0` for the old kernels (then drop the size
too: they take about 30 s for 2048 tokens); or
`./deploy-ai-gateway.sh install prod/qwen4-shared-noise-20261227` with the row from
`runtime-registry.json.bak-prod-qwen4-vision-speed-20261227`.

The drafting deploy of the same morning: `DS4_QWEN4_SHARED_NOISE=0` in the row takes back how
tokens are drawn, `vi-code` as `--mtp-model` the drafter; or
`./deploy-ai-gateway.sh install prod/qwen4-bias-redraw-20261226` with the row from
`runtime-registry.json.bak-prod-qwen4-shared-noise-20261227`.

A build before that has the redraw fault with the drafter on, so take the drafter
off with it: `./deploy-ai-gateway.sh install prod/qwen4-q5-20261226`.

The drafter off, on any build: take `--mtp-model` and
`DS4_QWEN4_DFLASH_VOCAB` out of the row, or restore the row from
`runtime-registry.json.bak-prod-qwen4-dflash2-fix-20261226` (the row only: others
may have changed since). The last build without this work:
`./deploy-ai-gateway.sh install prod/qwen4-parallel-calls-20261224`.
