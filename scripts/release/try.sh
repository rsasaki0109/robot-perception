#!/bin/sh
# Unpacks the program for this machine and tracks the demo with it. Needs
# nothing but a shell and tar, so it runs in a bare container.
#
# usage: [ARCH=aarch64] try.sh <directory with the archives> [emulator command]
set -eu
archives=$1
emulator=${2:-}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -C "$work" --strip-components=1 -xzf "$archives"/robot-perception-*-linux-"${ARCH:-$(uname -m)}".tar.gz
cd "$work"
for file in LICENSE-MIT LICENSE-APACHE THIRD-PARTY-LICENSES.txt CHANGELOG.md; do
    test -s "$file"
done
$emulator ./robot-perception --version
$emulator ./robot-perception cam-demo --out-dir demo
$emulator ./robot-perception stream --setup demo/setup.json < demo/inputs.jsonl > tracks.jsonl
test "$(grep -c '"type":"lidar_frame"' tracks.jsonl)" = 40
echo "works on ${ARCH:-$(uname -m)}"
