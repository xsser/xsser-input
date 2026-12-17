#!/bin/bash
# 千问语音输入 (QwenVoiceInput) — Universal 2 (.app / .pkg / .dmg) 组装、签名与发行流水线
#
# 用法:
#   ./packaging/assemble_app_and_pkg.sh                 # 完整组装 .app + 签名 + .pkg + .dmg
#   ./packaging/assemble_app_and_pkg.sh --app-only      # 仅组装并签名 dist/千问语音输入.app（快速集成测试）
#   ./packaging/assemble_app_and_pkg.sh --skip-dmg      # 组装 .app 与 .pkg，跳过 .dmg
#   ./packaging/assemble_app_and_pkg.sh --allow-partial # 开发期允许缺失部分 build/ 资产执行干跑自测

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_SRC_DIR="$PROJECT_ROOT/app"
LAUNCHER_DIR="$PROJECT_ROOT/launcher"
ASSETS_DIR="$PROJECT_ROOT/assets"
BUILD_DIR="$PROJECT_ROOT/build"
PACKAGING_DIR="$PROJECT_ROOT/packaging"
DIST_DIR="$PROJECT_ROOT/dist"

APP_NAME="xsser输入法"
APP_BUNDLE_NAME="${APP_NAME}.app"
APP_VERSION="5.3.0"
BUNDLE_ID="com.xsser.inputmethod"

APP_DIR="$DIST_DIR/$APP_BUNDLE_NAME"
FINAL_PKG="$DIST_DIR/xsser-input-v${APP_VERSION}-macOS-Universal-Installer.pkg"
FINAL_DMG="$DIST_DIR/xsser-input-v${APP_VERSION}-macOS-Universal.dmg"

APP_ONLY=0
SKIP_DMG=0
ALLOW_PARTIAL=0
BUNDLE_MODELS=0

for arg in "$@"; do
    case "$arg" in
        --app-only)      APP_ONLY=1 ;;
        --skip-dmg)      SKIP_DMG=1 ;;
        --allow-partial) ALLOW_PARTIAL=1 ;;
        --bundle-models) BUNDLE_MODELS=1 ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "[assemble] 未知参数: $arg" >&2
            exit 2
            ;;
    esac
done

log() {
    echo "[assemble] $*"
}

fail() {
    echo "[assemble] 错误: $*" >&2
    exit 1
}

fast_copy_dir() {
    local src="$1"
    local dst="$2"
    rm -rf "$dst"
    mkdir -p "$(dirname "$dst")"
    # 同一 APFS 卷上优先采用 CoW 零空间克隆，速度极快且不重复占用磁盘；跨卷自动回退 rsync
    if cp -cR "$src" "$dst" 2>/dev/null; then
        :
    else
        mkdir -p "$dst"
        rsync -a "$src/" "$dst/"
    fi
    find "$dst" \( -name "__pycache__" -o -name ".DS_Store" \) -exec rm -rf {} + 2>/dev/null || true
    find "$dst" -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.bak" -o -name "*.orig" \) -delete 2>/dev/null || true
}

check_and_sanitize_symlinks() {
    local root_dir="$1"
    python3 - "$root_dir" << 'PYEOF'
import os
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
fixed = 0
removed = 0

for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    entries = list(dirnames) + list(filenames)
    for name in entries:
        p = Path(dirpath) / name
        if not p.is_symlink():
            continue
        try:
            target = p.resolve(strict=True)
        except OSError:
            # 悬空符号链接直接清理，避免 codesign 校验失败
            p.unlink(missing_ok=True)
            removed += 1
            continue
        try:
            target.relative_to(root)
        except ValueError:
            # 指向 .app 外部的符号链接会导致 macOS codesign 报错，自动解引用为包内实体
            p.unlink()
            if target.is_dir():
                shutil.copytree(target, p, symlinks=False)
            else:
                shutil.copy2(target, p)
            fixed += 1

if fixed or removed:
    print(f"[assemble] 符号链接净化完成: 解引用外部链接 {fixed} 处，移除失效链接 {removed} 处")
PYEOF
}

# ==============================================================================
# 1. 前置检查：Universal 2 启动器、高清图标、核心业务与双芯构建资产
# ==============================================================================
log "项目根目录: $PROJECT_ROOT"

LAUNCHER_BIN="$LAUNCHER_DIR/XsserInput"
if [[ ! -x "$LAUNCHER_BIN" || "$LAUNCHER_DIR/main.c" -nt "$LAUNCHER_BIN" ]]; then
    log "构建 Universal 2 原生启动器..."
    bash "$LAUNCHER_DIR/build_launcher.sh"
fi

LAUNCHER_ARCHS="$(lipo -info "$LAUNCHER_BIN")"
log "原生启动器架构: $LAUNCHER_ARCHS"
if [[ "$LAUNCHER_ARCHS" != *"x86_64"* || "$LAUNCHER_ARCHS" != *"arm64"* ]]; then
    fail "XsserInput 启动器不是 Universal 2 (缺少 x86_64 或 arm64)"
fi

ICON_FILE="$ASSETS_DIR/AppIcon.icns"
if [[ ! -f "$ICON_FILE" ]]; then
    log "生成高清应用图标 AppIcon.icns..."
    PY_GEN="$BUILD_DIR/runtime/arm64/python/bin/python3"
    [[ -x "$PY_GEN" ]] || PY_GEN="python3"
    "$PY_GEN" "$ASSETS_DIR/generate_icon.py" -o "$ICON_FILE"
fi

check_required() {
    local desc="$1"
    local path="$2"
    if [[ ! -e "$path" ]]; then
        if [[ "$ALLOW_PARTIAL" -eq 1 ]]; then
            log "警告(--allow-partial): 缺失 $desc ($path)，继续部分组装"
            return 1
        else
            fail "缺少必需构建资产: $desc ($path)"
        fi
    fi
    return 0
}

check_required "Universal 2 录音动态库" "$APP_SRC_DIR/libnative_audio.dylib" || true
if [[ -f "$APP_SRC_DIR/libnative_audio.dylib" ]]; then
    AUDIO_ARCHS="$(lipo -info "$APP_SRC_DIR/libnative_audio.dylib" 2>/dev/null || true)"
    log "libnative_audio.dylib 架构: $AUDIO_ARCHS"
    if [[ "$ALLOW_PARTIAL" -eq 0 && ( "$AUDIO_ARCHS" != *"x86_64"* || "$AUDIO_ARCHS" != *"arm64"* ) ]]; then
        fail "libnative_audio.dylib 未包含完整 Universal 2 (arm64 + x86_64) 架构"
    fi
fi

HAS_ARM_PY=0;   check_required "ARM64 独立 Python 运行时" "$BUILD_DIR/runtime/arm64/python/lib/libpython3.11.dylib" && HAS_ARM_PY=1 || true
HAS_X64_PY=0;   check_required "Intel x86_64 独立 Python 运行时" "$BUILD_DIR/runtime/x86_64/python/lib/libpython3.11.dylib" && HAS_X64_PY=1 || true
HAS_ARM_BIN=0;  check_required "ARM64 llama-server" "$BUILD_DIR/bin/arm64/llama-server" && HAS_ARM_BIN=1 || true
HAS_X64_BIN=0;  check_required "Intel x86_64 llama-server" "$BUILD_DIR/bin/x86_64/llama-server" && HAS_X64_BIN=1 || true
HAS_MLX_MOD=0
HAS_ONNX_MOD=0
HAS_GGUF_MOD=0
if [[ "$BUNDLE_MODELS" -eq 1 ]]; then
    check_required "MLX 离线模型目录" "$BUILD_DIR/models/mlx" && HAS_MLX_MOD=1 || true
    check_required "ONNX 离线模型目录" "$BUILD_DIR/models/onnx" && HAS_ONNX_MOD=1 || true
    check_required "GGUF 离线模型目录" "$BUILD_DIR/models/gguf" && HAS_GGUF_MOD=1 || true
else
    log "默认构建轻量安装包 (不含 8.6GB 模型权重，安装后在后台多源高速按需下载)"
fi

# ==============================================================================
# 2. 组装 dist/千问语音输入.app
# ==============================================================================
log "正在组装 $APP_DIR ..."
mkdir -p "$DIST_DIR"
rm -rf "$APP_DIR"
mkdir -p \
    "$APP_DIR/Contents/MacOS" \
    "$APP_DIR/Contents/Resources/app" \
    "$APP_DIR/Contents/Resources/runtime" \
    "$APP_DIR/Contents/Resources/bin" \
    "$APP_DIR/Contents/Resources/models"

cp "$PACKAGING_DIR/Info.plist" "$APP_DIR/Contents/Info.plist"
printf 'APPL????' > "$APP_DIR/Contents/PkgInfo"
cp "$LAUNCHER_BIN" "$APP_DIR/Contents/MacOS/XsserInput"
chmod 755 "$APP_DIR/Contents/MacOS/XsserInput"
cp "$ICON_FILE" "$APP_DIR/Contents/Resources/AppIcon.icns"

# 拷贝应用逻辑源码与默认模板（排除开发机 config.json、缓存与备份文件）
rsync -a \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='*.bak' \
    --exclude='*.orig' \
    --exclude='.DS_Store' \
    --exclude='config.json' \
    --exclude='*.c' \
    --exclude='*.o' \
    "$APP_SRC_DIR/" "$APP_DIR/Contents/Resources/app/"

if [[ "$HAS_ARM_PY" -eq 1 ]]; then
    log "打包 ARM64 Python 3.11 离线运行时..."
    fast_copy_dir "$BUILD_DIR/runtime/arm64" "$APP_DIR/Contents/Resources/runtime/arm64"
fi
if [[ "$HAS_X64_PY" -eq 1 ]]; then
    log "打包 Intel x86_64 Python 3.11 离线运行时..."
    fast_copy_dir "$BUILD_DIR/runtime/x86_64" "$APP_DIR/Contents/Resources/runtime/x86_64"
fi
if [[ "$HAS_ARM_BIN" -eq 1 ]]; then
    log "打包 ARM64 llama-server..."
    fast_copy_dir "$BUILD_DIR/bin/arm64" "$APP_DIR/Contents/Resources/bin/arm64"
fi
if [[ "$HAS_X64_BIN" -eq 1 ]]; then
    log "打包 Intel x86_64 llama-server..."
    fast_copy_dir "$BUILD_DIR/bin/x86_64" "$APP_DIR/Contents/Resources/bin/x86_64"
fi
if [[ "$HAS_MLX_MOD" -eq 1 ]]; then
    log "打包 MLX 离线模型..."
    fast_copy_dir "$BUILD_DIR/models/mlx" "$APP_DIR/Contents/Resources/models/mlx"
fi
if [[ "$HAS_ONNX_MOD" -eq 1 ]]; then
    log "打包 ONNX 离线模型..."
    fast_copy_dir "$BUILD_DIR/models/onnx" "$APP_DIR/Contents/Resources/models/onnx"
fi
if [[ "$HAS_GGUF_MOD" -eq 1 ]]; then
    log "打包 GGUF 离线模型..."
    fast_copy_dir "$BUILD_DIR/models/gguf" "$APP_DIR/Contents/Resources/models/gguf"
fi

# 修正从 HuggingFace 缓存拷贝带来的只读文件权限（如 0444 权重），再净化符号链接与扩展属性
chmod -R u+w "$APP_DIR"
chmod -R a+rX "$APP_DIR"
chmod 755 "$APP_DIR/Contents/MacOS/XsserInput"
check_and_sanitize_symlinks "$APP_DIR"
/usr/bin/xattr -cr "$APP_DIR"

# ==============================================================================
# 3. 由内向外执行一致性 Ad-hoc 签名并严格校验
# ==============================================================================
log "正在扫描并签名包内所有 Mach-O 二进制 (.so / .dylib / python3 / llama-server)..."
SIGN_LIST="$(mktemp /tmp/qwen_sign_list.XXXXXX)"
trap 'rm -f "$SIGN_LIST"' EXIT

python3 - "$APP_DIR/Contents/Resources" "$SIGN_LIST" << 'PYEOF'
import os
import struct
import sys
from pathlib import Path

MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",  # 32-bit Mach-O
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",  # 64-bit Mach-O
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",  # Universal Fat Mach-O
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",  # Universal Fat 64 Mach-O
}

root = Path(sys.argv[1])
out_path = Path(sys.argv[2])
targets: list[str] = []

for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    # 跳过纯模型权重目录，加速扫描（模型目录不含 Mach-O 可执行文件）
    rel = Path(dirpath).relative_to(root)
    if rel.parts and rel.parts[0] == "models":
        dirnames[:] = []
        continue
    for name in filenames:
        p = Path(dirpath) / name
        if p.is_symlink():
            continue
        is_candidate = (
            name.endswith(".so")
            or name.endswith(".dylib")
            or os.access(p, os.X_OK)
        )
        if not is_candidate:
            continue
        try:
            with open(p, "rb") as fh:
                magic = fh.read(4)
            if magic in MACHO_MAGICS:
                targets.append(str(p))
        except OSError:
            continue

with open(out_path, "wb") as out_fh:
    for item in targets:
        out_fh.write(item.encode("utf-8") + b"\x00")

print(f"[assemble] 共发现 {len(targets)} 个内部 Mach-O 二进制待签名")
PYEOF

if [[ -s "$SIGN_LIST" ]]; then
    xargs -0 -P 8 -n 1 /usr/bin/codesign --force --sign - --timestamp=none < "$SIGN_LIST"
fi

log "正在对外层应用包执行带 entitlements 的 Ad-hoc 签名..."
/usr/bin/codesign \
    --force \
    --sign - \
    --timestamp=none \
    --entitlements "$PACKAGING_DIR/entitlements.plist" \
    "$APP_DIR"

log "执行 codesign --verify --deep --strict 严格校验..."
/usr/bin/codesign --verify --deep --strict --verbose=2 "$APP_DIR"
log "应用包体积: $(du -sh "$APP_DIR" | awk '{print $1}')"

if [[ "$APP_ONLY" -eq 1 ]]; then
    log "--app-only 模式完成: $APP_DIR"
    exit 0
fi

# ==============================================================================
# 4. 构建 Universal 2 图形向导安装包 (.pkg)
# ==============================================================================
log "正在准备组件包 (.pkg) 构建目录..."
PKG_ROOT="$DIST_DIR/_pkg_root"
PKG_BUILD_DIR="$DIST_DIR/_pkg_build"
COMPONENT_PLIST="$PKG_BUILD_DIR/component.plist"
COMPONENT_PKG="$PKG_BUILD_DIR/XsserInput-Component.pkg"

rm -rf "$PKG_ROOT" "$PKG_BUILD_DIR" "$FINAL_PKG"
mkdir -p "$PKG_ROOT" "$PKG_BUILD_DIR"

if cp -cR "$APP_DIR" "$PKG_ROOT/$APP_BUNDLE_NAME" 2>/dev/null; then
    :
else
    rsync -a "$APP_DIR/" "$PKG_ROOT/$APP_BUNDLE_NAME/"
fi

# 生成并修正 component.plist：禁止 Installer 自动重定位，强制始终安装到 /Applications
pkgbuild --analyze --root "$PKG_ROOT" "$COMPONENT_PLIST"
/usr/libexec/PlistBuddy -c "Set :0:BundleIsRelocatable false" "$COMPONENT_PLIST"
/usr/libexec/PlistBuddy -c "Set :0:BundleIsVersionChecked false" "$COMPONENT_PLIST"
/usr/libexec/PlistBuddy -c "Set :0:BundleHasStrictIdentifier false" "$COMPONENT_PLIST"
/usr/libexec/PlistBuddy -c "Set :0:BundleOverwriteAction upgrade" "$COMPONENT_PLIST"

chmod 755 "$PACKAGING_DIR/scripts/preinstall" "$PACKAGING_DIR/scripts/postinstall"
/usr/bin/xattr -cr "$PACKAGING_DIR/scripts" 2>/dev/null || true

log "运行 pkgbuild 构建组件包 (--min-os-version 12.0 --large-payload --compression latest)..."
COPYFILE_DISABLE=1 pkgbuild \
    --root "$PKG_ROOT" \
    --component-plist "$COMPONENT_PLIST" \
    --identifier "$BUNDLE_ID" \
    --version "$APP_VERSION" \
    --install-location "/Applications" \
    --scripts "$PACKAGING_DIR/scripts" \
    --min-os-version "12.0" \
    --large-payload \
    --compression latest \
    "$COMPONENT_PKG"

log "运行 productbuild 合成双芯通用图形安装向导包..."
productbuild \
    --distribution "$PACKAGING_DIR/Distribution.xml" \
    --resources "$PACKAGING_DIR/Resources" \
    --package-path "$PKG_BUILD_DIR" \
    "$FINAL_PKG"

log "校验 .pkg 归档目录结构:"
xar -tf "$FINAL_PKG" | sed 's/^/  /'
log "安装包体积: $(ls -lh "$FINAL_PKG" | awk '{print $5}') -> $FINAL_PKG"

# ==============================================================================
# 5. 构建标准免密码拖拽 + 一键免拦截安装磁盘映像 (.dmg)
# ==============================================================================
if [[ "$SKIP_DMG" -eq 0 ]]; then
    log "正在组装 Universal 拖拽式极速安装磁盘映像 (.dmg)..."
    DMG_STAGE="$DIST_DIR/_dmg_stage"
    rm -rf "$DMG_STAGE" "$FINAL_DMG"
    mkdir -p "$DMG_STAGE"

    fast_copy_dir "$APP_DIR" "$DMG_STAGE/$APP_BUNDLE_NAME"
    ln -s /Applications "$DMG_STAGE/Applications"
    if [[ -f "$PACKAGING_DIR/一键安装(免拦截).command" ]]; then
        cp "$PACKAGING_DIR/一键安装(免拦截).command" "$DMG_STAGE/一键安装(免拦截).command"
        chmod 755 "$DMG_STAGE/一键安装(免拦截).command"
    fi
    cp "$PACKAGING_DIR/卸载xsser输入法.command" "$DMG_STAGE/卸载xsser输入法.command"
    chmod 755 "$DMG_STAGE/卸载xsser输入法.command"
    cp "$PACKAGING_DIR/使用说明.txt" "$DMG_STAGE/使用说明.txt"
    chmod 644 "$DMG_STAGE/使用说明.txt"
    /usr/bin/xattr -cr "$DMG_STAGE" 2>/dev/null || true

    # 采用 macOS 12+ 原生 ULFO (LZFSE) 高速高压缩格式，兼顾免密直接拖入 Applications 与 ~135MB 小体积
    hdiutil create \
        -volname "xsser输入法 v${APP_VERSION} (Universal)" \
        -srcfolder "$DMG_STAGE" \
        -ov \
        -format ULFO \
        "$FINAL_DMG"

    log "校验 .dmg 映像完整性..."
    hdiutil verify "$FINAL_DMG"
    rm -rf "$DMG_STAGE"
fi

# 清理中间构建目录
rm -rf "$PKG_ROOT" "$PKG_BUILD_DIR"

echo ""
echo "============================================================"
echo "  xsser输入法 Universal 2 发行包构建完成"
echo "============================================================"
echo "  .app : $APP_DIR ($(du -sh "$APP_DIR" | awk '{print $1}'))"
echo "  .pkg : $FINAL_PKG ($(ls -lh "$FINAL_PKG" | awk '{print $5}'))"
if [[ "$SKIP_DMG" -eq 0 && -f "$FINAL_DMG" ]]; then
    echo "  .dmg : $FINAL_DMG ($(ls -lh "$FINAL_DMG" | awk '{print $5}'))"
fi
echo "============================================================"
