#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Windows exe 图标 app.ico（不依赖 cairosvg，用 Pillow 直接绘制）。"""
import os

try:
    from PIL import Image, ImageDraw
except ImportError:
    print("[WARN] Pillow 未安装，跳过图标生成")
    raise SystemExit(0)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.ico")


def draw_icon(size):
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    k = s / 128.0

    def box(xy, fill, radius=0):
        xy = [int(v * k) for v in xy]
        if radius:
            d.rounded_rectangle(xy, radius=int(radius * k), fill=fill)
        else:
            d.rectangle(xy, fill=fill)

    # 背景圆角方块
    box([0, 0, 128, 128], "#f2f6fc", radius=26)
    # 摄像头机身
    box([22, 34, 86, 94], "#2f7de1", radius=10)
    # 镜头凸起
    box([86, 58, 114, 75], "#1f5fb8")
    d.polygon([(int(86*k), int(58*k)), (int(114*k), int(45*k)),
               (int(114*k), int(88*k)), (int(86*k), int(75*k))], fill="#1f5fb8")
    # 镜头
    d.ellipse([int(34*k), int(45*k), int(72*k), int(83*k)], fill="#ffffff")
    d.ellipse([int(41*k), int(52*k), int(65*k), int(76*k)], fill="#2b3440")
    d.ellipse([int(47*k), int(58*k), int(59*k), int(70*k)], fill="#6f7d8c")
    # 录制红点
    d.ellipse([int(94*k), int(31*k), int(112*k), int(49*k)], fill="#f5222d")
    return img


sizes = [16, 24, 32, 48, 64, 128, 256]
imgs = [draw_icon(s) for s in sizes]
imgs[0].save(OUT, format="ICO", sizes=[(s, s) for s in sizes])
print("ICON_OK:", OUT, "size=", os.path.getsize(OUT), "bytes")
