#!/bin/sh
# Token-for-token greedy parity against the Strata reference binary.
#
# For each prompt in the set: tokenize with inferram, run BOTH engines greedy,
# and compare the generated token id sequences. Acceptance: identical ids.
#
# Requirements:
#   - the trunk + engram GGUFs at the paths below (override via env)
#   - the Strata checkout with engine-q4lite/strata, the qwen4 pack and the
#     prepared trunk40/expert-profile files (override STRATA_ROOT)
#   - a CUDA GPU for the reference (expert cache offloads the rest)
#
# Known caveats (see README):
#   - Strata's KV defaults to fp16, ours is f32: tiny numeric differences can
#     flip near-ties. We use the server config's arg set minus --kv int8 so
#     the reference math stays as close to f32 as its kernels allow.
#   - Strata prefills GDN chunked, we do it per token: same math, different
#     rounding. Divergence past the first token usually means one of these.
#   - IMPORTANT: Strata's adaptive expert cache is documented "not bit-exact
#     run to run" (observed 2026-12: the CJK case alternated between two valid
#     greedy sequences across invocations while inferram stayed constant).
#     A divergence therefore re-runs the reference up to RETRIES times before
#     counting as a failure; only persistent failures need investigation.
set -e
cd "$(dirname "$0")/.."

INFERRAM=./target/release/inferram
WEIGHTS="${WEIGHTS:-/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM="${ENGRAM:-/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf}"
STRATA_ROOT="${STRATA_ROOT:-/workspaces/Projekte/Strata}"
MAX_NEW="${MAX_NEW:-8}"
RETRIES="${RETRIES:-3}"

PACK="$STRATA_ROOT/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_m"
PREPARED="$STRATA_ROOT/Strata-data/models/qwen4-35b-a3b/prepared/UD-Q4_K_M"

[ -x "$INFERRAM" ] || { echo "build first: scripts/build.sh"; exit 1; }
[ -x "$STRATA_ROOT/engine-q4lite/strata" ] || { echo "missing $STRATA_ROOT/engine-q4lite/strata"; exit 1; }

# fixed prompt set: greeting, CJK, code
run_case() {
    name="$1"; prompt="$2"
    echo "== case: $name"

    ids=$("$INFERRAM" tokenize --weights "$WEIGHTS" --prompt "$prompt" --ids-only)
    echo "   prompt ids: $ids"

    run_ref() {
        (cd "$STRATA_ROOT" && STRATA_ROUTE_TAIL_SKIP=0 ./engine-q4lite/strata \
            --pack "$PACK" \
            --native "$PREPARED/trunk40-UD-Q4_K_M.gguf" \
            --native-dense-gguf "$PREPARED/trunk40-UD-Q4_K_M.gguf" \
            --ple-gguf "$ENGRAM" \
            --expert-profile "$PREPARED/expert-profile-40x256.bin" \
            --expert-cache auto \
            --prefill 4096 \
            --vram-reserve-mib 512 \
            --spec 2 \
            --max-context 262144 \
            --tokens "$ids" \
            --max-new "$MAX_NEW" 2>/dev/null | sed -n 's/^output *: *//p')
    }

    ref=$(run_ref)

    mine=$("$INFERRAM" generate --weights "$WEIGHTS" --engram "$ENGRAM" \
        --tokens "$ids" --max-tokens "$MAX_NEW" --temp 0 2>/dev/null \
        | awk -F'[][]' '/^ids/{print $2}')

    # normalise spacing; refuse to compare empty extractions
    ref_n=$(echo "$ref" | tr ' ' ',')
    mine_n=$(echo "$mine" | tr -d ' ')

    if [ -z "$ref_n" ] || [ -z "$mine_n" ]; then
        echo "   FAIL - empty extraction (strata='$ref' inferram='$mine');"
        echo "          rerun the commands without 2>/dev/null to see why"
        return 1
    fi

    echo "   strata : $ref_n"
    echo "   inferra: $mine_n"
    if [ "$ref_n" = "$mine_n" ]; then
        echo "   PASS"
        return 0
    fi

    # divergence: re-run the reference up to RETRIES-1 more times - its expert
    # cache is adaptive and documented not bit-exact run to run
    attempt=1
    while [ "$attempt" -lt "$RETRIES" ]; do
        echo "   retrying reference ($((attempt + 1))/$RETRIES)..."
        ref_n=$(run_ref | tr ' ' ',')
        if [ "$ref_n" = "$mine_n" ]; then
            echo "   PASS (reference agreed on retry)"
            return 0
        fi
        attempt=$((attempt + 1))
    done

    echo "   FAIL (persistent across $RETRIES reference runs) - investigate:"
    echo "     strata ... --dump-logits /tmp/ref.log vs"
    echo "     inferram forward --tokens <prompt prefix> --topk 20"
    echo "   At the divergence position, a top-1/top-2 margin below ~1e-3 is a"
    echo "   documented numeric tie; larger means a real bug."
    return 1
}

rc=0
run_case greeting "Hello!" || rc=1
run_case cjk "用中文说一句问候语" || rc=1
run_case code "def f(x): return x*2" || rc=1

if [ "$rc" = 0 ]; then
    echo "ALL PARITY CASES PASS"
else
    echo "PARITY FAILURE (see cases above)"
fi
exit "$rc"