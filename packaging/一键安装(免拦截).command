#!/bin/bash
# xsser输入法 — DMG 盘内一键免拦截极速安装脚本（无需 .pkg 五步向导，自动清除 Gatekeeper 隔离标记）

set -euo pipefail

VOLUME_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_APP="$VOLUME_DIR/xsser输入法.app"
DST_APP="/Applications/xsser输入法.app"
LAUNCHD_LABEL="com.xsser.inputmethod"
PLIST_PATH="$HOME/Library/LaunchAgents/${LAUNCHD_LABEL}.plist"
LOG_DIR="$HOME/Library/Logs/XsserInput"

echo "=================================================="
echo "  正在极速安装 xsser输入法 (Apple Silicon + Intel)"
echo "=================================================="

if [[ ! -d "$SRC_APP" ]]; then
    echo "错误：未在当前安装盘找到 $SRC_APP"
    exit 1
fi

# 1. 平滑停止旧进程
launchctl bootout "gui/$(id -u)/${LAUNCHD_LABEL}" 2>/dev/null || true
pkill -TERM -f "/Applications/xsser输入法.app/Contents/MacOS/XsserInput" 2>/dev/null || true
sleep 0.4

# 2. 拷入 /Applications（当前管理员用户可直写则零密码秒装；仅在目录只读时请求 sudo）
if [[ -w "/Applications" && ( ! -e "$DST_APP" || -w "$DST_APP" ) ]]; then
    rm -rf "$DST_APP"
    cp -R "$SRC_APP" "$DST_APP"
    /usr/bin/xattr -cr "$DST_APP" 2>/dev/null || true
else
    echo "正在写入 /Applications（请输入您的 Mac 登录密码）..."
    sudo rm -rf "$DST_APP"
    sudo cp -R "$SRC_APP" "$DST_APP"
    sudo chown -R "$(id -un):staff" "$DST_APP" 2>/dev/null || true
    sudo /usr/bin/xattr -cr "$DST_APP" 2>/dev/null || true
fi
chmod 755 "$DST_APP/Contents/MacOS/XsserInput" 2>/dev/null || true

# 3. 注册开机自启 LaunchAgent 与 ~/.local/bin/voice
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

echo "✅ 安装完成！已自动清除未公证拦截并启动 xsser输入法。"
