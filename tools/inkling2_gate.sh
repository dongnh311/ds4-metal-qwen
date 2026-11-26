#!/bin/sh
# Text-only Inkling 2 Mini gate.  Runs the six raw prompts used during the
# port, checks the top-1 ids, then checks chunked/stateless text parity and
# the rank-2 steering hook.  Override MODEL/BIN/STEER from the environment.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN=${BIN:-"$ROOT/ds4"}
MODEL=${MODEL:-/Users/dongnh/orca/workspaces/ds4-metal-data/gguf/inkling/Inkling-2-Mini-IQ4_NL.gguf}
STEER=${STEER:-/Users/dongnh/.local/share/ai-gateway/ds4-models/adapters/inkling2-refusal-attn-r2-4-23.f32}
CTX=${CTX:-512}

fail=0
check() {
    name=$1
    prompt=$2
    want=$3
    out=$(DS4_INK_SESSION=1 DS4_INKLING2_DEBUG=1 "$BIN" -m "$MODEL" \
          --ctx "$CTX" -n 1 --raw-prompt -p "$prompt" 2>&1 >/dev/null |
          sed -n 's/.*top0 id=\([0-9][0-9]*\).*/\1/p' | head -1)
    if [ "$out" = "$want" ]; then
        echo "ok   $name -> $out"
    else
        echo "FAIL $name -> ${out:-none} (want $want)"
        fail=1
    fi
}

check paris    "The capital of France is" 152717
check comma    "Hi" 11
check tokyo    "The capital of Japan is" 182416
check spaces   "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen" 220
check " is"    "The capital of France is Paris and the capital of France is Paris and Germany" 149884

# Chunked vs single-chunk text on a prompt that wraps the 1024-row SWA rings.
prompt=$(python3 -c "print('The quick brown fox jumps over the lazy dog. '*60)")
for chunk in 256 2048; do
    DS4_INK_SESSION=1 DS4_INK_PREFILL_CHUNK=$chunk "$BIN" -m "$MODEL" \
        --ctx 1024 -n 6 --raw-prompt -p "$prompt" 2>/dev/null > "/tmp/inkgate.$chunk"
done
if cmp -s /tmp/inkgate.256 /tmp/inkgate.2048; then
    echo "ok   chunk 256/2048 text identical"
else
    echo "FAIL chunk 256/2048 text differs"
    fail=1
fi

# Rank-2 steering must run and keep the top-1 finite.
out=$(DS4_INK_SESSION=1 DS4_INKLING2_DEBUG=1 "$BIN" -m "$MODEL" \
      --ctx "$CTX" -n 1 --raw-prompt -p "The capital of France is" \
      --inkling2-steer "$STEER" 2>&1 >/dev/null |
      sed -n 's/.*top0 id=\([0-9][0-9]*\).*/\1/p' | head -1)
if [ -n "$out" ]; then
    echo "ok   steering rank-2 top0=$out"
else
    echo "FAIL steering produced no top-1"
    fail=1
fi

rm -f /tmp/inkgate.256 /tmp/inkgate.2048
exit "$fail"
