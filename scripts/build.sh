#!/bin/sh
# Build inferram (release). Run from anywhere.
#
# Extra args are passed through to cargo, e.g.
#   scripts/build.sh                      # CPU-only (default features)
#   scripts/build.sh --features nvidia    # CUDA backend compiled in
#
# Note: cargo writes both variants to target/release/inferram, so the last
# build wins. The summary below says which backend you actually got.
set -e
cd "$(dirname "$0")/.."
cargo build --release "$@"

BIN=target/release/inferram
if grep -aq "nvidia backend is not compiled in" "$BIN"; then
    echo "backends: cpu only (add --features nvidia for CUDA)"
else
    echo "backends: cpu + nvidia (run with --backend nvidia, e.g. CUDA_VISIBLE_DEVICES=1)"
fi
echo "built: $BIN"
