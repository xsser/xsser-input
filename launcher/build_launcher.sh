#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$SCRIPT_DIR/main.c"
OUT="$SCRIPT_DIR/XsserInput"

echo "[build_launcher] 编译 Universal 2 (arm64 + x86_64) 原生宿主启动器 -> $OUT"
clang \
    -arch arm64 \
    -arch x86_64 \
    -mmacosx-version-min=12.0 \
    -O2 \
    -Wall \
    -Wextra \
    "$SRC" \
    -o "$OUT"

chmod 755 "$OUT"
lipo -info "$OUT"
