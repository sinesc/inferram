#!/bin/sh
# Greedy token-for-token parity check for inferram.
#
# DEFAULT MODE (no GPU, deterministic): compare `inferram generate` output
# against the frozen goldens in tests/parity_golden.txt - sequences captured
# from the Strata reference binary when all three cases first matched. The
# live Strata reference is NOT bit-exact run to run (its adaptive expert
# cache is documented as such), so the goldens are the standard.
#
# STRATA_VERIFY=1 additionally re-runs the live Strata reference per case and
# reports agreement (advisory only; the golden comparison decides PASS/FAIL).
# A divergence from the live reference that still matches the golden is a
# reference-side flip, not our bug; investigate persistent mismatches with:
#   strata ... --dump-logits /tmp/ref.log  vs  inferram forward --tokens <prefix> --topk 20
# (a top-1/top-2 margin below ~1e-3 at the divergence position is a numeric
# tie; larger means a real bug).
#
# Requirements:
#   - the trunk + engram GGUFs at the paths below (override via env)
#   - STRATA_VERIFY=1 also needs the Strata checkout (STRATA_ROOT) + CUDA GPU
set -e
cd "$(dirname "$0")/../.."

INFERRAM=./target/release/inferram
WEIGHTS="${WEIGHTS:-/media/dennis/storage/Models/LLMs/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM="${ENGRAM:-/media/dennis/storage/Models/LLMs/!shared/Qwen4-35B-A3B-engram-Q8_0.gguf}"
GOLDEN="${GOLDEN:-tests/parity_golden.txt}"
STRATA_ROOT="${STRATA_ROOT:-/workspaces/Projekte/Strata}"
MAX_NEW="${MAX_NEW:-8}"
# BACKEND=cpu|nvidia selects the compute backend (select the CUDA GPU via
#   CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1 BACKEND=nvidia dev/scripts/parity.sh)
BACKEND="${BACKEND:-cpu}"
# long-context golden cases (prompt > 4096 tokens) run only with INCLUDE_LONG=1
INCLUDE_LONG="${INCLUDE_LONG:-0}"
STRATA_VERIFY="${STRATA_VERIFY:-0}"

PACK="$STRATA_ROOT/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_m"
PREPARED="$STRATA_ROOT/Strata-data/models/qwen4-35b-a3b/prepared/UD-Q4_K_M"

[ -x "$INFERRAM" ] || { echo "build first: scripts/build.sh"; exit 1; }
[ -f "$GOLDEN" ] || { echo "missing golden file $GOLDEN"; exit 1; }
if [ "$STRATA_VERIFY" = 1 ]; then
    [ -x "$STRATA_ROOT/engine-q4lite/strata" ] || { echo "missing $STRATA_ROOT/engine-q4lite/strata"; exit 1; }
fi

run_strata() {
    ids="$1"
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

rc=0
while read -r name ids expected; do
    case "$name" in ''|'#'*) continue ;; esac
    # long-context cases (prompt > 4096 tokens) are opt-in: they run ~80 min
    # at prototype prefill speeds and the user's test budget is ~5 min
    if [ "$INCLUDE_LONG" != 1 ]; then
        n_prompt=$(echo "$ids" | tr ',' '\n' | grep -c .)
        if [ "$n_prompt" -gt 4096 ]; then
            echo "== case: $name (SKIPPED, INCLUDE_LONG=1 to run)"
            continue
        fi
    fi
    echo "== case: $name"
    echo "   prompt ids: $ids"

    # ctx must fit prompt + generation headroom; count prompt tokens
    n_prompt=$(echo "$ids" | tr ',' '\n' | grep -c .)
    ctx=$((n_prompt + MAX_NEW + 16))
    mine=$("$INFERRAM" generate --weights "$WEIGHTS" --engram "$ENGRAM" --backend "$BACKEND" \
        --tokens "$ids" --max-tokens "$MAX_NEW" --temp 0 --ctx "$ctx" 2>/dev/null \
        | awk -F'[][]' '/^ids/{print $2}' | tr -d ' ')

    if [ -z "$mine" ]; then
        echo "   FAIL - empty generation; rerun without 2>/dev/null to see why"
        rc=1
        continue
    fi

    # normalise both sides to comma-separated
    exp_n=$(echo "$expected" | tr ' ' ',')
    echo "   golden : $exp_n"
    echo "   inferra: $mine"

    if [ "$mine" != "$exp_n" ]; then
        echo "   FAIL - differs from golden"
        rc=1
    else
        echo "   PASS (matches golden)"
    fi

    if [ "$STRATA_VERIFY" = 1 ]; then
        ref_n=$(run_strata "$ids" | tr ' ' ',')
        if [ "$ref_n" = "$mine" ]; then
            echo "   strata advisory: agrees with us and the golden"
        elif [ "$ref_n" = "$exp_n" ]; then
            echo "   strata advisory: disagrees with us but MATCHES THE GOLDEN"
            echo "                    -> reference-side flip (known oracle flakiness), not a bug"
        else
            echo "   strata advisory: $ref_n (differs from BOTH - inspect logits manually)"
        fi
    fi
done < "$GOLDEN"

if [ "$rc" = 0 ]; then
    echo "ALL PARITY CASES PASS (vs golden)"
else
    echo "PARITY FAILURE (see cases above)"
fi
exit "$rc"