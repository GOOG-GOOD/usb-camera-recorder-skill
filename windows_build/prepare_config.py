#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Windows 版干净的默认配置：去掉 Linux 硬编码路径，摄像头索引归零。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "config.json")
DST = os.path.join(ROOT, "camera_data", "config.json")

os.makedirs(os.path.dirname(DST), exist_ok=True)

try:
    with open(SRC, "r", encoding="utf-8") as f:
        cfg = json.load(f)
except Exception:
    cfg = {}

# Windows 通用默认值：不指定录像目录（程序自动用 camera_data\recordings），摄像头从 0 开始自动探测
cfg["record_dir"] = ""
cfg["camera_index"] = 0
cfg["camera_indices"] = [0]

with open(DST, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)

print("CONFIG_OK:", DST)
print("  record_dir=", repr(cfg["record_dir"]), " camera_index=", cfg["camera_index"])
