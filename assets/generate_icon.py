#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 xsser输入法 专属品牌图标 ("曜石离线声波盾 Cyber-Shield Waveform")
同时输出：
- macOS 原生全尺寸 `assets/AppIcon.icns` (16x16 ~ 1024x1024)
- 高清透明底 PNG 徽标 `docs/assets/logo-512.png`
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import Quartz


ICONSET_SIZES: list[tuple[str, int]] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]


def _cg_color(r: float, g: float, b: float, a: float = 1.0):
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    return Quartz.CGColorCreate(cs, (r, g, b, a))


def _rounded_rect_path(x: float, y: float, w: float, h: float, radius: float):
    r = min(radius, w / 2.0, h / 2.0)
    path = Quartz.CGPathCreateMutable()
    Quartz.CGPathMoveToPoint(path, None, x + r, y)
    Quartz.CGPathAddLineToPoint(path, None, x + w - r, y)
    Quartz.CGPathAddArcToPoint(path, None, x + w, y, x + w, y + r, r)
    Quartz.CGPathAddLineToPoint(path, None, x + w, y + h - r)
    Quartz.CGPathAddArcToPoint(path, None, x + w, y + h, x + w - r, y + h, r)
    Quartz.CGPathAddLineToPoint(path, None, x + r, y + h)
    Quartz.CGPathAddArcToPoint(path, None, x, y + h, x, y + h - r, r)
    Quartz.CGPathAddLineToPoint(path, None, x, y + r)
    Quartz.CGPathAddArcToPoint(path, None, x, y, x + r, y, r)
    Quartz.CGPathCloseSubpath(path)
    return path


def _shield_path(cx: float, top_y: float, shoulder_y: float, waist_y: float, bot_y: float, half_w: float):
    """在 CoreGraphics 坐标系（y 向上）构造棱角几何六边形护盾路径。"""
    p = Quartz.CGPathCreateMutable()
    Quartz.CGPathMoveToPoint(p, None, cx, top_y)
    Quartz.CGPathAddLineToPoint(p, None, cx + half_w, shoulder_y)
    Quartz.CGPathAddLineToPoint(p, None, cx + half_w, waist_y)
    Quartz.CGPathAddCurveToPoint(
        p, None,
        cx + half_w, waist_y - (waist_y - bot_y) * 0.52,
        cx + half_w * 0.56, bot_y + (waist_y - bot_y) * 0.16,
        cx, bot_y,
    )
    Quartz.CGPathAddCurveToPoint(
        p, None,
        cx - half_w * 0.56, bot_y + (waist_y - bot_y) * 0.16,
        cx - half_w, waist_y - (waist_y - bot_y) * 0.52,
        cx - half_w, waist_y,
    )
    Quartz.CGPathAddLineToPoint(p, None, cx - half_w, shoulder_y)
    Quartz.CGPathCloseSubpath(p)
    return p


def _make_gradient(color_stops: list[tuple[float, tuple[float, float, float, float]]]):
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    colors = [_cg_color(*rgba) for _, rgba in color_stops]
    locations = [pos for pos, _ in color_stops]
    return Quartz.CGGradientCreateWithColors(cs, colors, locations)


def render_master_cgimage(size: int = 1024):
    """绘制 1024x1024 曜石离线声波盾主图标。"""
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    ctx = Quartz.CGBitmapContextCreate(
        None, size, size, 8, size * 4, cs, Quartz.kCGImageAlphaPremultipliedLast
    )
    if ctx is None:
        raise RuntimeError("CGBitmapContextCreate 失败")

    Quartz.CGContextSetAllowsAntialiasing(ctx, True)
    Quartz.CGContextSetShouldAntialias(ctx, True)
    Quartz.CGContextSetInterpolationQuality(ctx, Quartz.kCGInterpolationHigh)

    scale = size / 1024.0
    Quartz.CGContextScaleCTM(ctx, scale, scale)

    tile_x, tile_y, tile_w, tile_h = 100.0, 100.0, 824.0, 824.0
    tile_r = 188.0
    tile_path = _rounded_rect_path(tile_x, tile_y, tile_w, tile_h, tile_r)

    # 1. 外围柔和阴影
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextSetShadowWithColor(
        ctx, Quartz.CGSizeMake(0.0, -18.0), 36.0, _cg_color(0.01, 0.03, 0.09, 0.46)
    )
    Quartz.CGContextAddPath(ctx, tile_path)
    Quartz.CGContextSetRGBFillColor(ctx, 0.03, 0.05, 0.11, 1.0)
    Quartz.CGContextFillPath(ctx)
    Quartz.CGContextRestoreGState(ctx)

    # 2. 曜石深空底板渐变
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextAddPath(ctx, tile_path)
    Quartz.CGContextClip(ctx)

    bg_grad = _make_gradient([
        (0.00, (0.027, 0.043, 0.090, 1.0)),  # #070B17
        (0.50, (0.051, 0.094, 0.192, 1.0)),  # #0D1831
        (1.00, (0.075, 0.153, 0.298, 1.0)),  # #13274C
    ])
    Quartz.CGContextDrawLinearGradient(
        ctx,
        bg_grad,
        Quartz.CGPointMake(tile_x + 60.0, tile_y + tile_h),
        Quartz.CGPointMake(tile_x + tile_w - 60.0, tile_y),
        Quartz.kCGGradientDrawsBeforeStartLocation | Quartz.kCGGradientDrawsAfterEndLocation,
    )

    # 中心翡翠-电光青安全护盾背光
    aura = _make_gradient([
        (0.00, (0.063, 0.725, 0.506, 0.30)),  # #10B981
        (0.52, (0.086, 0.714, 0.831, 0.13)),  # #16B6D4
        (1.00, (0.027, 0.043, 0.090, 0.00)),
    ])
    Quartz.CGContextDrawRadialGradient(
        ctx, aura,
        Quartz.CGPointMake(512.0, 535.0), 0.0,
        Quartz.CGPointMake(512.0, 520.0), 400.0, 0,
    )

    # 3. 物理隔离环形刻度圈
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextSetRGBStrokeColor(ctx, 0.22, 0.74, 0.97, 0.11)
    Quartz.CGContextSetLineWidth(ctx, 3.5)
    Quartz.CGContextSetLineDash(ctx, 0.0, [10.0, 16.0], 2)
    Quartz.CGContextStrokeEllipseInRect(ctx, Quartz.CGRectMake(512.0 - 332.0, 512.0 - 332.0, 664.0, 664.0))
    Quartz.CGContextRestoreGState(ctx)

    # 4. 几何六边形离线安全护盾（外环渐变 + 深曜石内腔）
    outer_shield = _shield_path(512.0, 824.0, 738.0, 494.0, 174.0, 258.0)
    inner_shield = _shield_path(512.0, 782.0, 709.0, 496.0, 218.0, 220.0)

    # 护盾外发光
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextSetShadowWithColor(
        ctx, Quartz.CGSizeMake(0.0, -10.0), 34.0, _cg_color(0.08, 0.78, 0.72, 0.38)
    )
    Quartz.CGContextAddPath(ctx, outer_shield)
    Quartz.CGContextSetRGBFillColor(ctx, 0.13, 0.82, 0.76, 1.0)
    Quartz.CGContextFillPath(ctx)
    Quartz.CGContextRestoreGState(ctx)

    # 护盾外环渐变填充
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextAddPath(ctx, outer_shield)
    Quartz.CGContextClip(ctx)
    rim_grad = _make_gradient([
        (0.00, (0.204, 0.827, 0.600, 1.0)),  # #34D399 翡翠安全绿
        (0.48, (0.133, 0.827, 0.933, 1.0)),  # #22D3EE 赛博冰青
        (1.00, (0.231, 0.510, 0.965, 1.0)),  # #3B82F6 深海钴蓝
    ])
    Quartz.CGContextDrawLinearGradient(
        ctx, rim_grad,
        Quartz.CGPointMake(260.0, 820.0),
        Quartz.CGPointMake(764.0, 180.0),
        Quartz.kCGGradientDrawsBeforeStartLocation | Quartz.kCGGradientDrawsAfterEndLocation,
    )
    Quartz.CGContextRestoreGState(ctx)

    # 护盾深曜石内腔
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextAddPath(ctx, inner_shield)
    Quartz.CGContextClip(ctx)
    core_grad = _make_gradient([
        (0.00, (0.043, 0.082, 0.165, 1.0)),
        (1.00, (0.024, 0.043, 0.098, 1.0)),
    ])
    Quartz.CGContextDrawLinearGradient(
        ctx, core_grad,
        Quartz.CGPointMake(512.0, 782.0),
        Quartz.CGPointMake(512.0, 218.0),
        Quartz.kCGGradientDrawsBeforeStartLocation | Quartz.kCGGradientDrawsAfterEndLocation,
    )
    Quartz.CGContextRestoreGState(ctx)

    # 5. 护盾内部 5 柱黄金谐波语音脉冲胶囊
    bars = [
        (-146.0, 40.0, 104.0, False),
        (-74.0, 44.0, 224.0, False),
        (0.0, 48.0, 356.0, True),
        (74.0, 44.0, 224.0, False),
        (146.0, 40.0, 104.0, False),
    ]
    center_y = 508.0
    for dx, bw, bh, is_center in bars:
        bp = _rounded_rect_path(512.0 + dx - bw / 2.0, center_y - bh / 2.0, bw, bh, bw / 2.0)
        Quartz.CGContextSaveGState(ctx)
        Quartz.CGContextSetShadowWithColor(
            ctx, Quartz.CGSizeMake(0.0, -4.0), 22.0, _cg_color(0.16, 0.84, 0.86, 0.45)
        )
        Quartz.CGContextAddPath(ctx, bp)
        Quartz.CGContextSetRGBFillColor(ctx, 0.9, 1.0, 1.0, 1.0)
        Quartz.CGContextFillPath(ctx)
        Quartz.CGContextRestoreGState(ctx)

        Quartz.CGContextSaveGState(ctx)
        Quartz.CGContextAddPath(ctx, bp)
        Quartz.CGContextClip(ctx)
        if is_center:
            bgrad = _make_gradient([
                (0.00, (0.431, 0.906, 0.718, 1.0)),  # #6EE7B7
                (0.46, (0.945, 0.996, 1.000, 1.0)),  # #F1FEFF
                (1.00, (0.220, 0.741, 0.973, 1.0)),  # #38BDF8
            ])
        else:
            bgrad = _make_gradient([
                (0.00, (0.204, 0.827, 0.600, 0.94)),
                (1.00, (0.133, 0.827, 0.933, 0.94)),
            ])
        Quartz.CGContextDrawLinearGradient(
            ctx, bgrad,
            Quartz.CGPointMake(512.0 + dx, center_y + bh / 2.0),
            Quartz.CGPointMake(512.0 + dx, center_y - bh / 2.0),
            Quartz.kCGGradientDrawsBeforeStartLocation | Quartz.kCGGradientDrawsAfterEndLocation,
        )
        Quartz.CGContextRestoreGState(ctx)

    # 6. 护盾顶部离线锁芯绿点
    Quartz.CGContextSaveGState(ctx)
    Quartz.CGContextSetRGBFillColor(ctx, 0.204, 0.827, 0.600, 1.0)
    Quartz.CGContextFillEllipseInRect(ctx, Quartz.CGRectMake(512.0 - 11.0, 732.0 - 11.0, 22.0, 22.0))
    Quartz.CGContextRestoreGState(ctx)

    # 7. 方块内侧微光边缘描边
    Quartz.CGContextSaveGState(ctx)
    inner_border = _rounded_rect_path(tile_x + 2.0, tile_y + 2.0, tile_w - 4.0, tile_h - 4.0, tile_r - 2.0)
    Quartz.CGContextAddPath(ctx, inner_border)
    Quartz.CGContextSetLineWidth(ctx, 3.5)
    Quartz.CGContextSetRGBStrokeColor(ctx, 0.35, 0.88, 0.96, 0.26)
    Quartz.CGContextStrokePath(ctx)
    Quartz.CGContextRestoreGState(ctx)

    Quartz.CGContextRestoreGState(ctx)  # 结束 tile clip
    return Quartz.CGBitmapContextCreateImage(ctx)


def _save_cgimage_png(cg_img, out_path: Path, target_px: int) -> None:
    cs = Quartz.CGColorSpaceCreateDeviceRGB()
    if target_px == Quartz.CGImageGetWidth(cg_img):
        scaled = cg_img
    else:
        ctx = Quartz.CGBitmapContextCreate(
            None, target_px, target_px, 8, target_px * 4, cs, Quartz.kCGImageAlphaPremultipliedLast
        )
        Quartz.CGContextSetInterpolationQuality(ctx, Quartz.kCGInterpolationHigh)
        Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, target_px, target_px), cg_img)
        scaled = Quartz.CGBitmapContextCreateImage(ctx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = Quartz.CFURLCreateWithFileSystemPath(
        None, str(out_path), Quartz.kCFURLPOSIXPathStyle, False
    )
    dest = Quartz.CGImageDestinationCreateWithURL(url, "public.png", 1, None)
    Quartz.CGImageDestinationAddImage(dest, scaled, None)
    if not Quartz.CGImageDestinationFinalize(dest):
        raise RuntimeError(f"写入 PNG 失败: {out_path}")


def build_icns(output_icns: Path, png_preview: Path | None = None) -> None:
    master = render_master_cgimage(1024)
    if png_preview is not None:
        _save_cgimage_png(master, png_preview, 512)

    tmp_root = Path(tempfile.mkdtemp(prefix="xsser_iconset_"))
    try:
        iconset_dir = tmp_root / "AppIcon.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)
        for filename, px in ICONSET_SIZES:
            _save_cgimage_png(master, iconset_dir / filename, px)
        output_icns.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", str(iconset_dir), "-o", str(output_icns)],
            check=True,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 xsser输入法 AppIcon.icns 与高清 Logo PNG")
    parser.add_argument(
        "-o", "--output",
        default=str(Path(__file__).resolve().parent / "AppIcon.icns"),
        help="输出 .icns 路径",
    )
    parser.add_argument(
        "--png",
        default=str(Path(__file__).resolve().parent.parent / "docs" / "assets" / "logo-512.png"),
        help="同步输出 512x512 PNG 预览路径",
    )
    args = parser.parse_args()
    out = Path(args.output).resolve()
    png = Path(args.png).resolve() if args.png else None
    build_icns(out, png_preview=png)
    print(f"已生成图标: {out} ({out.stat().st_size} bytes)")
    if png and png.is_file():
        print(f"已生成 PNG Logo: {png} ({png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
