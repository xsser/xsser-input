#!/usr/bin/env bash
# xsser输入法 — 全离线完整版 Universal 2 分卷 DMG 一键下载、SHA-256 校验与挂载脚本
set -euo pipefail

REPO="${XSSER_INPUT_REPO:-xsser/xsser-input}"
TAG="${1:-latest}"
DEST_DIR="${HOME}/Downloads/xsser-input-installer"
mkdir -p "$DEST_DIR"
cd "$DEST_DIR"

if [[ "$TAG" == "latest" ]]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
fi

echo "==> 正在获取 SHA256SUMS.txt 校验清单 (${BASE_URL}) ..."
curl -fSL --retry 5 -o SHA256SUMS.txt "${BASE_URL}/SHA256SUMS.txt"

OFFLINE_FILES="$(awk '/Offline\.(dmg|[0-9]+\.dmgpart)$/ {print $2}' SHA256SUMS.txt | sed 's/^\*//')"
if [[ -z "$OFFLINE_FILES" ]]; then
  echo "错误: 未在 SHA256SUMS.txt 中找到离线分卷清单" >&2
  exit 1
fi

for fn in $OFFLINE_FILES; do
  echo "==> 下载 ${fn} ..."
  curl -fSL --retry 8 --retry-delay 2 -C - -o "${fn}" "${BASE_URL}/${fn}"
done

echo "==> 正在严格校验所有离线分卷 SHA-256 哈希 ..."
grep -E 'Offline\.(dmg|[0-9]+\.dmgpart)$' SHA256SUMS.txt | shasum -a 256 -c -

MAIN_DMG="$(printf '%s\n' "$OFFLINE_FILES" | grep '\.dmg$' | head -n 1)"
echo "==> 校验通过！正在挂载 ${MAIN_DMG} 并打开安装向导 ..."
open "${DEST_DIR}/${MAIN_DMG}"
