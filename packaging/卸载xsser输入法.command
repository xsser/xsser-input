#!/bin/bash
# xsser输入法 一键卸载脚本
set -euo pipefail

AUTO_YES=0
PURGE_DATA=0
for arg in "$@"; do
    case "$arg" in
        --yes|-y) AUTO_YES=1 ;;
        --purge)  PURGE_DATA=1 ;;
    esac
done

APP_PATH="/Applications/xsser输入法.app"
CLI_BIN="/usr/local/bin/voice"
LAUNCHD_LABEL="com.xsser.inputmethod"
PLIST_PATH="$HOME/Library/LaunchAgents/${LAUNCHD_LABEL}.plist"
USER_DATA_DIR="$HOME/Library/Application Support/XsserInput"
USER_LOG_DIR="$HOME/Library/Logs/XsserInput"
IPC_DIR="/tmp/xsser-input-$(id -u)"
CURRENT_UID="$(id -u)"

echo "=================================================="
echo "  xsser输入法 一键卸载程序"
echo "=================================================="
echo ""
echo "将执行以下清理操作："
echo "  1. 停止并移除开机自启动服务 ($PLIST_PATH)"
echo "  2. 移除应用程序 ($APP_PATH)"
echo "  3. 移除终端命令 ($CLI_BIN)"
echo "  4. 清理运行临时文件 ($IPC_DIR)"
echo ""

if [[ "$AUTO_YES" -eq 0 ]]; then
    read -r -p "确认卸载 xsser输入法？[y/N] " CONFIRM
    if [[ ! "$CONFIRM" =~ ^[Yy]$ ]]; then
        echo "已取消卸载。"
        exit 0
    fi
fi

/bin/launchctl bootout "gui/$CURRENT_UID/${LAUNCHD_LABEL}" 2>/dev/null || true
if [[ -f "$PLIST_PATH" ]]; then
    /bin/launchctl bootout "gui/$CURRENT_UID" "$PLIST_PATH" 2>/dev/null || true
    rm -f "$PLIST_PATH"
fi
pkill -TERM -f "/Applications/xsser输入法.app/Contents/MacOS/XsserInput" 2>/dev/null || true
sleep 0.4
pkill -KILL -f "/Applications/xsser输入法.app/Contents/MacOS/XsserInput" 2>/dev/null || true

NEED_SUDO=0
if [[ -e "$APP_PATH" && ! -w "/Applications" ]] || [[ -e "$CLI_BIN" && ! -w "/usr/local/bin" ]]; then
    NEED_SUDO=1
fi

run_priv() {
    if [[ "$NEED_SUDO" -eq 1 && "$(id -u)" -ne 0 ]]; then
        sudo "$@"
    else
        "$@"
    fi
}

if [[ -d "$APP_PATH" ]]; then
    run_priv rm -rf "$APP_PATH"
fi
if [[ -e "$CLI_BIN" || -L "$CLI_BIN" ]]; then
    run_priv rm -f "$CLI_BIN"
fi
run_priv pkgutil --forget "com.xsser.inputmethod" >/dev/null 2>&1 || true

rm -rf "$IPC_DIR" 2>/dev/null || true

if [[ "$PURGE_DATA" -eq 0 && "$AUTO_YES" -eq 0 ]]; then
    if [[ -d "$USER_DATA_DIR" || -d "$USER_LOG_DIR" ]]; then
        read -r -p "是否同时删除个人热词表、纠错规则与识别历史？[y/N] " DEL_DATA
        if [[ "$DEL_DATA" =~ ^[Yy]$ ]]; then
            PURGE_DATA=1
        fi
    fi
fi

if [[ "$PURGE_DATA" -eq 1 ]]; then
    rm -rf "$USER_DATA_DIR" "$USER_LOG_DIR" 2>/dev/null || true
    echo "  已清除个人词库与历史日志。"
else
    echo "  已保留个人词库与设置（位于 $USER_DATA_DIR），重装时可自动恢复。"
fi

echo "卸载完成！"
if [[ "$AUTO_YES" -eq 0 ]]; then
    read -r -p "按回车键关闭窗口..." _
fi
