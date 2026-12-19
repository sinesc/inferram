#!/bin/sh
# Decode throughput benchmark: fixed prompt, greedy, parses the tok/s line
# from `inferram generate`. Reports the median of N runs (default 3).
set -e
cd "$(dirname "$0")/../.."

INFERRAM=./target/release/inferram
WEIGHTS="${WEIGHTS:-/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM="${ENGRAM:-/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf}"
MAX_TOKENS="${MAX_TOKENS:-64}"
REPEAT="${REPEAT:-3}"
PROMPT="${PROMPT:-The capital of France is}"
# BACKEND=cpu|nvidia (select the CUDA GPU via CUDA_VISIBLE_DEVICES, e.g.
#   CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia dev/scripts/bench.sh)
BACKEND="${BACKEND:-cpu}"

[ -x "$INFERRAM" ] || { echo "build first: scripts/build.sh"; exit 1; }

rates=""
for i in $(seq 1 "$REPEAT"); do
    line=$("$INFERRAM" generate --weights "$WEIGHTS" --engram "$ENGRAM" --backend "$BACKEND" \
        --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --temp 0 --quiet 2>&1 >/dev/null \
        | grep -o '[0-9.]* tok/s' | head -1 | cut -d' ' -f1)
    [ -n "$line" ] || { echo "run $i: no tok/s found"; exit 1; }
    rates="$rates $line"
    echo "run $i: $line tok/s"
done

# median via sort (REPEAT small; awk-free)
median=$(echo "$rates" | tr ' ' '\n' | grep -v '^$' | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
echo "median: $median tok/s (backend=$BACKEND, threads=${INFERRAM_THREADS:-default}, max_tokens=$MAX_TOKENS)"