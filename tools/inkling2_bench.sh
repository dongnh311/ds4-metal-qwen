#!/bin/sh
# Decode/prefill timing for Inkling 2 Mini on the Metal backend.
# Usage: tools/inkling2_bench.sh [decode_tokens]
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN=${BIN:-"$ROOT/ds4"}
MODEL=${MODEL:-/Users/dongnh/orca/workspaces/ds4-metal-data/gguf/inkling/Inkling-2-Mini-IQ4_NL.gguf}
N=${1:-64}
CTX=${CTX:-1024}

bench() {
    label=$1
    shift
    python3 - "$label" "$@" <<'PY'
import subprocess
import sys
import time

label = sys.argv[1]
cmd = sys.argv[2:]
t0 = time.monotonic()
proc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL)
dt = time.monotonic() - t0
print(f"{label:18s} {dt:7.2f} s exit={proc.returncode}")
PY
}

for threads in 256 512 1024; do
    DS4_INK_SESSION=1 DS4_INK_EXPERT_THREADS=$threads \
        bench "decode t=$threads" \
        "$BIN" -m "$MODEL" --ctx "$CTX" -n "$N" --raw-prompt \
        -p "The capital of France is"
done

prefill=$(python3 -c "print('The quick brown fox jumps over the lazy dog. '*35)")
for threads in 256 1024; do
    DS4_INK_SESSION=1 DS4_INK_EXPERT_THREADS=$threads \
        bench "prefill t=$threads" \
        "$BIN" -m "$MODEL" --ctx 2048 -n 1 --raw-prompt -p "$prefill"
done
