#!/bin/sh
# Rebuild the nv-kernels PTX artifacts with the pinned cuda-oxide toolchain.
#
# Requires:
#   - a cuda-rust checkout (CUDA_OXIDE_ROOT, default /workspaces/Projekte/cuda-rust)
#   - CUDA 13.x toolkit (CUDA_TOOLKIT_PATH, default /usr/local/cuda-13.2)
#   - rustup toolchain 1.99.1 with rust-src/rustc-dev/llvm-tools + cargo-oxide
#
# The PTX is checked into nv-kernels/artifact/ and embedded by the host at
# compile time, so `cargo build --features nvidia` itself needs neither
# cuda-oxide nor nvcc - only a CUDA driver at runtime.
#
# Usage: dev/scripts/build-nv-kernels.sh [sm_89|sm_120a|...]   (default sm_89)
set -e
cd "$(dirname "$0")/../../nv-kernels"

ARCH="${1:-sm_89}"
CUDA_OXIDE_ROOT="${CUDA_OXIDE_ROOT:-/workspaces/Projekte/cuda-rust}"
export CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-/usr/local/cuda-13.2}"
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH"

# point the crate at the configured checkout
sed -i "s|path = \"[^\"]*/cuda-oxide/crates/cuda-device\"|path = \"$CUDA_OXIDE_ROOT/cuda-oxide/crates/cuda-device\"|" Cargo.toml

# --unchecked-indexing: elides the per-access bounds checks cuda-oxide otherwise
# emits in every kernel (get_unchecked contract: the host launchers validate every
# buffer length and the kernels guard their own indices). Validated with
# compute-sanitizer memcheck over the kernel suite; see
# dev/plans/kernel-efficiency-plan.md.
cargo-oxide build --arch "$ARCH" --unchecked-indexing -- --release
mkdir -p artifact
# artifact name without the underscore (qwen4_sm89.ptx)
NAME="qwen4_$(echo "$ARCH" | tr -d '_')"
cp nv_kernels.ptx "artifact/${NAME}.ptx"
echo "wrote artifact/${NAME}.ptx ($(grep -m1 '^\.target' "artifact/${NAME}.ptx"))"