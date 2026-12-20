#!/bin/sh
# Start the server with the default model paths. Override with env vars or
# extra args, e.g.  PORT=9000 ./scripts/run.sh --host 0.0.0.0
set -e
cd "$(dirname "$0")/.."

WEIGHTS="${WEIGHTS:-/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM="${ENGRAM:-/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
PROFILE="${EXPERT_PROFILE:-$HOME/.cache/inferram/qwen4-35b-a3b.profile}"
mkdir -p "$(dirname "$PROFILE")"

exec ./target/release/inferram serve \
    --weights "$WEIGHTS" \
    --engram "$ENGRAM" \
    --host "$HOST" \
    --port "$PORT" \
    --expert-profile "$PROFILE" \
    --prefill-batch "${PREFILL_BATCH:-1024}" \
    "$@"