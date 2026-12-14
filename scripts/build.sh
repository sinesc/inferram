#!/bin/sh
# Build inferram (release). Run from anywhere.
set -e
cd "$(dirname "$0")/.."
cargo build --release
echo "built: target/release/inferram"