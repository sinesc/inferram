#!/bin/sh
# Decode GPU busy-vs-idle, measured the way nvtop measures it: sample nvidia-smi
# while a fixed decode runs, then report the distribution over the generating
# samples. This exists because summing CUPTI (nsys) kernel durations overstates
# how busy the GPU is at ~1700 launches/token - the profiler inflates each one -
# so busy-vs-idle has to come from the driver's own utilisation signal instead.
#
#   CUDA_VISIBLE_DEVICES=0 dev/scripts/util.sh
#   MAX_TOKENS=500 SKIP=20 CUDA_VISIBLE_DEVICES=1 dev/scripts/util.sh
set -e
cd "$(dirname "$0")/../.."

INFERRAM=./target/release/inferram
WEIGHTS="${WEIGHTS:-/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM="${ENGRAM:-/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf}"
MAX_TOKENS="${MAX_TOKENS:-250}"
BACKEND="${BACKEND:-nvidia}"
DEV="${CUDA_VISIBLE_DEVICES:-0}"
PROMPT="${PROMPT:-Write a short story about a robot who learns to paint. Include dialogue.}"
# samples to drop before the window counts: covers process start, model load and
# the prompt pass, which are not decode
SKIP="${SKIP:-15}"
RATE="${RATE:-100}"
PROFILE="${PROFILE:-/tmp/prof.bin}"
STATS="${STATS:-1}"

[ -x "$INFERRAM" ] || { echo "build first: scripts/build.sh --features nvidia"; exit 1; }

TMP=$(mktemp)
# -i uses the same index as CUDA_VISIBLE_DEVICES, which holds for one GPU visible
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm \
    --format=csv,noheader -lms "$RATE" -i "$DEV" >"$TMP" 2>&1 &
SAMP=$!

# built as positional parameters so the prompt keeps its spaces
set -- --weights "$WEIGHTS" --engram "$ENGRAM" --backend "$BACKEND" \
    --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" --temp 0 --quiet
[ -f "$PROFILE" ] && set -- "$@" --expert-profile "$PROFILE"
out=$(CUDA_VISIBLE_DEVICES="$DEV" INFERRAM_STATS="$STATS" "$INFERRAM" generate "$@" 2>&1 >/dev/null || true)
sleep 0.4
kill "$SAMP" 2>/dev/null || true
wait "$SAMP" 2>/dev/null || true

echo "$out" | grep -E "generated|decode host|expert io" || true
python3 - "$TMP" "$SKIP" "$RATE" <<'PY'
import statistics as st, sys
path, skip, rate = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
for line in open(path):
    p = [x.strip() for x in line.split(',')]
    if len(p) < 4:
        continue
    try:
        rows.append((float(p[0].split()[0]), float(p[1].split()[0]), float(p[2].split()[0]), float(p[3].split()[0])))
    except ValueError:
        pass
if len(rows) <= skip + 2:
    print(f"only {len(rows)} samples; raise the token count or lower SKIP")
    sys.exit(0)
w = rows[skip:]
u = [r[0] for r in w]
# the window is generating whenever the device reports work; idle gaps between
# kernels still register >0, so a zero sample means the process was loading or done
act = [r for r in w if r[0] > 0]
uu = [r[0] for r in act]
print(f"decode window: {len(act)} active of {len(w)} samples ({len(w)*rate/1000:.1f}s)")
print(f"gpu util  mean {st.mean(uu):5.1f}%  median {st.median(uu):5.1f}%  p90 {sorted(uu)[int(len(uu)*0.9) if len(uu)>1 else 0]:5.1f}%  max {max(uu):5.1f}%")
print(f"mem util  mean {st.mean([r[1] for r in act]):5.1f}%   power mean {st.mean([r[2] for r in act]):5.1f} W   sm clock mean {st.mean([r[3] for r in act]):5.0f} MHz")
print(f"(all samples incl idle: util mean {st.mean(u):.1f}%)")
PY
