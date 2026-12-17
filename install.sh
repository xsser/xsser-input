#!/bin/bash
# xsser输入法 (xsser-input) — 一行命令极速免拦截安装器 (支持国内外网络 · Apple Silicon & Intel 通用)
#
# 用法:
#   海外 / 国际网络:
#     curl -fsSL https://raw.githubusercontent.com/xsser/xsser-input/main/install.sh | bash
#   中国大陆免代理加速:
#     curl -fsSL https://ghfast.top/https://raw.githubusercontent.com/xsser/xsser-input/main/install.sh | bash

set -euo pipefail

REPO="xsser/xsser-input"
VERSION="${XSSER_INPUT_VERSION:-v5.3.0}"
DMG_NAME="xsser-input-${VERSION}-macOS-Universal.dmg"
SUMS_NAME="SHA256SUMS.txt"
DST_APP="/Applications/xsser输入法.app"
LAUNCHD_LABEL="com.xsser.inputmethod"
PLIST_PATH="$HOME/Library/LaunchAgents/${LAUNCHD_LABEL}.plist"
LOG_DIR="$HOME/Library/Logs/XsserInput"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "❌ 错误：xsser输入法仅支持 macOS 12.0 及以上系统。" >&2
    exit 1
fi

echo "=========================================================="
echo "  🚀 xsser输入法 (${VERSION}) 极速安装器 (ARM64 + Intel 通用)"
echo "=========================================================="

TMP_DIR="$(mktemp -d /tmp/xsser_input_install.XXXXXX)"
MOUNT_POINT=""
cleanup() {
    if [[ -n "$MOUNT_POINT" && -d "$MOUNT_POINT" ]]; then
        hdiutil detach "$MOUNT_POINT" -quiet -force 2>/dev/null || true
    fi
    rm -rf "$TMP_DIR" 2>/dev/null || true
}
trap cleanup EXIT

BASE_REL="https://github.com/${REPO}/releases/download/${VERSION}"
CANDIDATE_BASES=(
    "${BASE_REL}"
    "https://ghfast.top/${BASE_REL}"
    "https://gh-proxy.com/${BASE_REL}"
)

select_fastest_base() {
    local best=""
    local best_ms=999999
    for b in "${CANDIDATE_BASES[@]}"; do
        local t_sec
        t_sec="$(curl -fsSL -o /dev/null -w '%{time_total}' --connect-timeout 2.5 --max-time 4 "${b}/${SUMS_NAME}" 2>/dev/null || true)"
        if [[ -n "$t_sec" ]]; then
            local ms
            ms="$(awk -v t="$t_sec" 'BEGIN { printf "%d", t * 1000 }')"
            if [[ "$ms" -gt 0 && "$ms" -lt "$best_ms" ]]; then
                best_ms="$ms"
                best="$b"
            fi
        fi
    done
    if [[ -z "$best" ]]; then
        echo "${BASE_REL}"
    else
        echo "$best"
    fi
}

echo "🔍 正在自动探测最快下载节点（支持国内镜像加速与国际直连）..."
FAST_BASE="$(select_fastest_base)"
echo "⬇️  选用高速源: ${FAST_BASE}"

DMG_PATH="$TMP_DIR/$DMG_NAME"
SUMS_PATH="$TMP_DIR/$SUMS_NAME"

DOWNLOAD_OK=0
for b in "$FAST_BASE" "${CANDIDATE_BASES[@]}"; do
    echo "📦 正在下载 ${DMG_NAME} (~295 MB) ..."
    if curl -fL --connect-timeout 8 --retry 2 --progress-bar "${b}/${DMG_NAME}" -o "$DMG_PATH"; then
        curl -fsSL --connect-timeout 4 --max-time 8 "${b}/${SUMS_NAME}" -o "$SUMS_PATH" 2>/dev/null || true
        DOWNLOAD_OK=1
        break
    fi
    echo "⚠️  当前源中断，自动切换备用源重试..."
done

if [[ "$DOWNLOAD_OK" -ne 1 || ! -s "$DMG_PATH" ]]; then
    echo "❌ 下载安装包失败，请检查网络连接后重试。" >&2
    exit 1
fi

if [[ -s "$SUMS_PATH" ]]; then
    EXPECTED_SHA="$(awk -v fn="$DMG_NAME" '$2 == fn || $2 == "*"fn { print $1; exit }' "$SUMS_PATH")"
    if [[ -n "$EXPECTED_SHA" ]]; then
        ACTUAL_SHA="$(shasum -a 256 "$DMG_PATH" | awk '{print $1}')"
        if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
            echo "❌ SHA-256 校验不匹配 (expected=$EXPECTED_SHA, actual=$ACTUAL_SHA)" >&2
            exit 1
        fi
        echo "🔒 SHA-256 完整性校验通过 (${ACTUAL_SHA:0:16}...)"
    fi
fi

echo "💿 正在挂载磁盘映像并自动部署至 /Applications ..."
MOUNT_POINT="$TMP_DIR/mnt"
mkdir -p "$MOUNT_POINT"
hdiutil attach "$DMG_PATH" -mountpoint "$MOUNT_POINT" -nobrowse -readonly -quiet

SRC_APP="$MOUNT_POINT/xsser输入法.app"
if [[ ! -d "$SRC_APP" ]]; then
    echo "❌ 安装包内未找到 xsser输入法.app" >&2
    exit 1
fi

# 平滑关闭旧版守护进程
launchctl bootout "gui/$(id -u)/${LAUNCHD_LABEL}" 2>/dev/null || true
pkill -TERM -f "/Applications/xsser输入法.app/Contents/MacOS/XsserInput" 2>/dev/null || true
sleep 0.4

if [[ -w "/Applications" && ( ! -e "$DST_APP" || -w "$DST_APP" ) ]]; then
    rm -rf "$DST_APP"
    cp -R "$SRC_APP" "$DST_APP"
    /usr/bin/xattr -cr "$DST_APP" 2>/dev/null || true
else
    echo "🔑 写入 /Applications 需要系统管理员授权："
    sudo rm -rf "$DST_APP"
    sudo cp -R "$SRC_APP" "$DST_APP"
    sudo chown -R "$(id -un):staff" "$DST_APP" 2>/dev/null || true
    sudo /usr/bin/xattr -cr "$DST_APP" 2>/dev/null || true
fi
chmod 755 "$DST_APP/Contents/MacOS/XsserInput" 2>/dev/null || true

hdiutil detach "$MOUNT_POINT" -quiet -force 2>/dev/null || true
MOUNT_POINT=""

# 注册开机自启 LaunchAgent 与 CLI
mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR" "$HOME/.local/bin"
cat > "$HOME/.local/bin/voice" << 'EOF'
#!/bin/bash
exec "/Applications/xsser输入法.app/Contents/MacOS/XsserInput" --cli "$@"
EOF
chmod 755 "$HOME/.local/bin/voice"

cat > "$PLIST_PATH" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LAUNCHD_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${DST_APP}/Contents/MacOS/XsserInput</string>
        <string>--background</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>5</integer>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/voiceinput.out.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/voiceinput.err.log</string>
</dict>
</plist>
EOF
chmod 644 "$PLIST_PATH"

launchctl enable "gui/$(id -u)/${LAUNCHD_LABEL}" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
sleep 0.8
open "$DST_APP"

echo ""
echo "✅ xsser输入法安装并启动完成！"
echo "   1. 首次弹窗点击 [允许] 麦克风权限，并在系统设置中勾选 [辅助功能] 1 个开关即可（无需输入监控，无需重启）"
echo "   2. 在 [模型与引擎] 页点击 [一键下载] 即可满速下载离线模型（国内 ModelScope / 海外 HuggingFace 自动选源）"
