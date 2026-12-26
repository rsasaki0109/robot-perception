#!/usr/bin/env bash
# Builds the command line program for Linux on x86-64 and ARM64 and packs it.
#
# usage: package.sh <output directory>
# Needs the two Rust targets (rustup target add x86_64-unknown-linux-gnu
# aarch64-unknown-linux-gnu) and: pip install cargo-zigbuild==0.25.1 ziglang==0.17.1
set -euo pipefail
output=$(realpath -m "$1")
cd "$(dirname "$0")/../.."
# Runs with this C library or a newer one: Ubuntu 20.04, Debian 10, JetPack 5.
glibc=2.28
version=$(python3 scripts/release/release.py version)
target_dir=${CARGO_TARGET_DIR:-target}

mkdir -p "$output"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for arch in x86_64 aarch64; do
    target=$arch-unknown-linux-gnu
    cargo zigbuild --release --locked --target "$target.$glibc" -p robot-perception
    name=robot-perception-$version-linux-$arch
    mkdir "$work/$name"
    cp "$target_dir/$target/release/robot-perception" LICENSE-MIT LICENSE-APACHE CHANGELOG.md "$work/$name/"
    python3 scripts/release/release.py licenses "$target" > "$work/$name/THIRD-PARTY-LICENSES.txt"
    tar -C "$work" --owner=0 --group=0 -czf "$output/$name.tar.gz" "$name"
done
cd "$output"
sha256sum "robot-perception-$version-linux-"*.tar.gz > SHA256SUMS
cat SHA256SUMS
