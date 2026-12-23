#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB 摄像头录像控制台 —— 后端服务

功能：
  - 实时预览（MJPEG）
  - 开始 / 停止录像，本地磁盘保存
  - 人体检测录像（可按触发人数过滤，可调灵敏度）
  - 人脸识别（家人/陌生人区分，只保存陌生人）
  - 人脸库管理（添加 / 删除）
  - 录像列表与预览回放
  - 局域网手机访问
"""
import os
import re
import sys
import base64
# 摄像头自动探测会刷大量 VIDEOIO/cap_v4l 警告：既淹没真实错误又让日志膨胀。
# 必须在 import cv2 之前设置，OpenCV 只在加载时读取一次；
# 摄像头是否可用由 /api/status 的 camera_ok 反映。
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import json
import time
import shutil
import socket
import urllib.parse
import subprocess
import threading
import glob
import numpy as np
from datetime import datetime

from flask import (
    Flask, render_template, Response, request,
    jsonify, send_file, abort,
)

# 精确人脸识别（SFace）：模型缺失时内部自动降级，不影响主流程
try:
    import sface_engine
except Exception as _e:
    sface_engine = None
    print("[sface] 引擎模块加载失败（不影响录像）: %s" % _e, flush=True)

# OpenCV 的 HOG/级联检测默认会开满 16 个线程，640x480 实时检测时
# 线程切换反而更慢、系统负载飙到 3 核以上；限制为 2 线程足够且更稳。
try:
    cv2.setNumThreads(2)
except Exception:
    pass
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_SILENT", 0))
except Exception:
    pass

# 自动入库档案使用纯时间戳命名，例如 20261129_181000_123456。
# 识别这个格式即可统计自动入库数量，不再依赖 AUTO_ 前缀。
_AUTO_FACE_NAME_RE = re.compile(r"^\d{8}_\d{6}_\d{6}(?:_\d+)?$")


def _is_auto_face_name(name):
    return bool(_AUTO_FACE_NAME_RE.match(name))


def _resolve_base_dir():
    """数据根目录。

    普通运行：脚本所在目录（保持原有行为）。
    PyInstaller 打包运行（sys.frozen）：__file__ 指向临时解压目录，数据必须放到
    持久目录，否则退出后录像/人脸库/配置全部丢失。优先级：
      1) 环境变量 CAMERA_DATA_DIR（如果指定）
      2) exe 同级的 camera_data 目录（默认，可移植）
      3) 用户 AppData/Local/CameraRecorder（exe 所在目录不可写时回退，Windows）
    """
    if not getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(__file__))
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    candidates = []
    env_dir = os.environ.get("CAMERA_DATA_DIR") or ""
    if env_dir:
        candidates.append(env_dir)
    candidates.append(os.path.join(exe_dir, "camera_data"))
    local = os.environ.get("LOCALAPPDATA") or ""
    if local:
        candidates.append(os.path.join(local, "CameraRecorder"))
    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_test")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            return d
        except Exception:
            continue
    return exe_dir


BASE_DIR = _resolve_base_dir()
DEFAULT_REC_DIR = os.path.join(BASE_DIR, "recordings")
REC_DIR = DEFAULT_REC_DIR  # 默认目录；实际生效目录见 get_rec_dir()
FACE_DIR = os.path.join(BASE_DIR, "faces")
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
DEFAULT_META_DIR = os.path.join(DEFAULT_REC_DIR, ".meta")
META_DIR = DEFAULT_META_DIR  # 默认元数据目录；实际目录见 get_meta_dir()
CAPTURE_DIR = os.path.join(BASE_DIR, "face_captures")       # 只存人脸抓拍小图
SNAPSHOT_DIR = os.path.join(BASE_DIR, "event_snapshots")    # 事件/告警整帧快照（与人脸图分离）
BLACKLIST_DIR = os.path.join(BASE_DIR, "blacklist")

for d in (DEFAULT_REC_DIR, FACE_DIR, DEFAULT_META_DIR, CAPTURE_DIR, SNAPSHOT_DIR, BLACKLIST_DIR):
    os.makedirs(d, exist_ok=True)

# 事件日志：人形 / 陌生人 / 黑名单 / 手动抓拍，供时间轴按类型着色与跳转
EVENT_LOG = os.path.join(BASE_DIR, "event_log.jsonl")

DEFAULT_CONFIG = {
    "camera_index": 0,
    # 稳定设备路径（Linux /dev/v4l/by-id/...）。留空则使用 camera_index。
    "camera_device_path": "",
    "width": 640,
    "height": 480,
    "fps": 20,
    "detect_human": True,
    "sensitivity": "standard",   # low / standard / high
    "min_people": 1,             # 触发录像所需最少人数
    "face_filter": False,        # 只保存陌生人（家人不录）
    "face_confidence": 80,       # LBPH 置信度阈值，越小越严格
    "grace_seconds": 3,          # 目标消失后继续录制几秒
    "face_as_human": False,      # 关闭：仅人形（且移动）才触发，人脸不单独触发录像
    "motion_min_area": 1200,     # 运动检测最小轮廓面积（像素），过滤轻微噪点/光照变化
    "motion_grace": 1.5,         # 运动消失后仍视为"移动中"的宽限秒数，避免说话时断续
    "capture_faces_during_record": True,  # 录像中自动抓拍人脸信息
    "capture_interval": 5,       # 同一目标抓拍间隔（秒）
    "auto_enroll_captured": True, # 抓拍到的陌生人自动入库
    "auto_enroll_threshold": 50, # 自动入库时的同一人判定阈值（越小越严格）
    "face_deleted_count": 0,
    "record_dir": DEFAULT_REC_DIR,
    # --- 功能 1：录像画面叠加人脸识别标签 ---
    "overlay_face_label": True,  # 录像帧上叠加识别姓名
    # --- 功能 2：侦测区域 ROI（归一化 0~1：x, y, w, h）---
    "roi_enabled": False,
    "roi_rect": [0.0, 0.0, 1.0, 1.0],
    # 侦测擦除遮罩：base64 PNG，255=参与检测，0=已擦除不侦测
    "roi_mask_png": "",
    # --- 功能 3：磁盘容量自动保护（MB）---
    "max_storage_mb": 5120,
    # --- 磁盘剩余空间保护（GB）：低于此值强制清理旧录像 ---
    "min_free_gb": 10,
    # --- 磁盘清理巡检间隔（秒）---
    "cleanup_interval": 300,
    # --- 抓拍图容量上限（MB）：超过后按从旧到新删除，0=不限制 ---
    "capture_max_mb": 200,
    # --- 抓拍图保留天数：超过后按从旧到新删除，0=不限制 ---
    "capture_keep_days": 90,
    # --- 单段录像最长时长（秒）：持续有人时强制切段，意外中断最多丢这一段 ---
    "segment_max_seconds": 180,
    # --- 用 ffmpeg 编码 H.264（体积小、浏览器直接播放、崩溃安全）---
    "use_h264": True,
    # --- 局域网访问固定口令（留空 = 不加密）---
    "web_password": "",
    # --- 录像同时录声音（默认用系统默认音频输入源）---
    "record_audio": True,
    "audio_device": "",          # 留空=自动探测（PulseAudio default），可填 pulse 源名
    # --- 低照度自动提亮 ---
    "low_light_boost": True,
    "low_light_threshold": 60,   # 画面平均亮度低于该值触发提亮（0-255）
    # --- 陌生人告警渠道：serverchan / dingtalk / bark / webhook ---
    "notify_bark_key": "",
    "notify_webhook_url": "",
    # --- 功能 4：宠物过滤（按检测框宽高比排除猫狗）---
    "pet_filter": True,
    "pet_max_ratio": 1.1,        # 宽/高 大于此值视为宠物（人通常更高）
    # --- 功能 5：定时布防计划 ---
    "schedule_enabled": False,
    "schedule_start": "22:00",
    "schedule_end": "06:00",
    # --- 工作时间段标注：仅着色标注录像，不影响录像行为 ---
    # 工作日（周一至周五）在 work_start~work_end 内视为工作时段；其余（周末、
    # 法定节假日及调休放假日、时间窗之外）为时段外。标注配色（工作浅黄/时段外深灰）
    # 在 GUI 层实现；mark_outside_enabled=False 时全不标。
    "mark_outside_enabled": True,
    "work_start": "08:00",
    "work_end": "16:30",
    # 额外指定的放假日 / 补班日（YYYY-MM-DD），叠加到内置 2026 法定节假日表
    "work_extra_holidays": [],
    "work_extra_workdays": [],
    # --- 功能 6：事件通知（Server酱/DingTalk Webhook）---
    "notify_enabled": False,
    "notify_method": "serverchan",   # serverchan / dingtalk
    "notify_serverchan_key": "",
    "notify_dingtalk_token": "",
    "notify_cooldown": 60,           # 同类通知冷却秒数
    # --- 功能 10：多摄像头（摄像头索引列表）---
    "camera_indices": [0],
    # --- 功能11：人脸黑名单（画像/壁画等误检的人脸不再抓拍）---
    "blacklist_enabled": True,
    "blacklist_threshold": 60,   # 与黑名单样本的 LBPH 距离阈值，越小越严格
    # --- 检测频率调优（默认每 10 帧检测一次；空闲时最多每 1 秒补检一次）---
    "detect_every_frames": 10,
    "idle_detect_seconds": 1.0,
    # --- 检测分辨率与步长：HOG 是最大 CPU 开销，半分辨率 + stride8 可提速约 30 倍 ---
    # detect_scale=1.0 恢复全分辨率（更灵敏但更吃 CPU）；hog_stride 越小越精细越慢
    "detect_scale": 0.5,
    "hog_stride": 8,
    # --- 告警附带抓拍图：公网图片基址留空时只在文字里给本地路径 ---
    "notify_include_snapshot": True,
    "notify_image_base_url": "",
    # --- 精确人脸识别（SFace）：模型就绪时优先用 SFace 识别姓名，LBPH 兜底 ---
    # 模型缺失时自动降级，不影响录像与人形检测。运行 get_face_models.py 下载模型。
    "sface_enabled": True,
    "sface_threshold": 0.42,     # 余弦相似度阈值，越小越严格（0.42 为实测调优值）
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_config(cfg):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def list_camera_devices():
    """列出可用 USB 摄像头，优先返回 /dev/v4l/by-id 稳定路径。

    每个 dict: {id, path, name, index, available}。id 可直接写入
    config.camera_device_path；index 是 /dev/videoN 的数字，供回退使用。
    """
    devices = []
    seen = set()
    candidates = []

    # by-id 软链接带厂商/序列号，热插拔后路径不变，是最稳的选择
    for link in sorted(glob.glob("/dev/v4l/by-id/*")):
        try:
            real = os.path.realpath(link)
        except Exception:
            continue
        m = re.search(r"video(\d+)$", real)
        candidates.append((link, real, int(m.group(1)) if m else None))
        seen.add(real)

    # 没有 by-id 时补充裸设备节点（枚举顺序可能变化，仅作回退）
    for dev in sorted(glob.glob("/dev/video*")):
        if not re.match(r"^/dev/video\d+$", dev):
            continue
        real = os.path.realpath(dev)
        if real in seen:
            continue
        m = re.search(r"video(\d+)$", dev)
        candidates.append((dev, real, int(m.group(1)) if m else None))
        seen.add(real)

    for source, real, idx in candidates:
        available = False
        cap = None
        try:
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            available = bool(cap.isOpened())
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        devices.append({
            "id": source,
            "path": real,
            "name": os.path.basename(source),
            "index": idx,
            "available": available,
        })
    return devices


def resolve_camera_source(cfg):
    """返回 (source, label)：优先稳定设备路径，否则退回数字索引。"""
    path = str(cfg.get("camera_device_path", "") or "").strip()
    if path and os.path.exists(path):
        return path, path
    idx = int(cfg.get("camera_index", 0) or 0)
    return idx, "摄像头索引 %d" % idx


_TIMELINE_CACHE = {}  # date -> (目录签名, 结果)；避免每次遍历上千个 meta json 卡住 GUI


def compute_timeline(date=None):
    """纯函数版时间轴计算：Flask 路由和桌面 GUI 都调用它（避免 GUI 绕 HTTP）。"""
    date = date or datetime.now().strftime("%Y-%m-%d")
    meta_files = iter_meta_files()
    # 文件数 + 各文件 mtime 之和作为签名：子目录有新录像/清理时自动失效，平时命中缓存
    try:
        sig = (len(meta_files), sum(int(os.path.getmtime(p)) for p in meta_files))
    except OSError:
        sig = (0, 0)
    cached = _TIMELINE_CACHE.get(date)
    if cached and cached[0] == sig:
        return cached[1]
    ranges = []
    for meta_path in meta_files:
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                m = json.load(fh)
        except Exception:
            continue
        if str(m.get("start", "")).startswith(date):
            ranges.append([m["start"], float(m.get("duration", 0))])
    ranges.sort()
    merged = []
    for start_str, dur in ranges:
        try:
            s = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        e = s.timestamp() + dur
        if merged and s.timestamp() - merged[-1][1] <= 120:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s.timestamp(), e])
    out = []
    for s, e in merged:
        sd, ed = datetime.fromtimestamp(s), datetime.fromtimestamp(e)
        out.append({
            "start": sd.strftime("%H:%M:%S"),
            "end": ed.strftime("%H:%M:%S"),
            "minutes": round((e - s) / 60.0, 1),
        })
    result = {"date": date, "ranges": out,
              "total_minutes": round(sum(r["minutes"] for r in out), 1)}
    _TIMELINE_CACHE[date] = (sig, result)
    return result


def load_events(date=None, limit=500):
    """读取事件日志，按时间倒序返回。date 为 YYYY-MM-DD。"""
    date = date or datetime.now().strftime("%Y-%m-%d")
    items = []
    if os.path.exists(EVENT_LOG):
        try:
            with open(EVENT_LOG, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if str(ev.get("time", "")).startswith(date):
                        items.append(ev)
        except Exception:
            pass
    items.reverse()
    return items[:max(1, int(limit))]


def get_rec_dir():
    """当前生效的录像目录：配置里的 record_dir 有效则用它，否则回退默认目录。"""
    try:
        p = cm.cfg.get("record_dir") or DEFAULT_REC_DIR
        if os.path.isabs(p) and os.path.isdir(p) and os.access(p, os.W_OK):
            return p
    except Exception:
        pass
    return DEFAULT_REC_DIR


def get_meta_dir():
    """当前录像目录对应的 .meta 子目录。"""
    return os.path.join(get_rec_dir(), ".meta")


def find_meta_path(name):
    """定位录像元数据 json：兼容 .meta/ 根目录与 .meta/YYYYMM/ 子目录。

    name 形如 1126_140416.mp4.json（或旧格式 REC_1126_...）；优先按文件名
    精确匹配，同时兼容带年份的更旧格式。找不到返回空串。
    """
    base_name = os.path.basename(name)
    meta_dir = get_meta_dir()
    # 1) 直接命中（根目录）
    p = os.path.join(meta_dir, base_name)
    if os.path.isfile(p):
        return p
    # 2) 年月子目录：把去掉年份的名字映射回去（REC_1126_... → REC_20261126_...）
    old_name = re.sub(r"(REC_)(\d{4})_", lambda m: m.group(1) + "2026" + m.group(2) + "_", base_name, count=1)
    for root, _dirs, files in os.walk(meta_dir):
        for fn in files:
            if fn == base_name or fn == old_name:
                return os.path.join(root, fn)
    return ""


def iter_meta_files():
    """遍历 .meta/ 及所有年月子目录下的 json（绝对路径列表）。"""
    out = []
    meta_dir = get_meta_dir()
    for root, _dirs, files in os.walk(meta_dir):
        for fn in files:
            if fn.endswith(".json"):
                out.append(os.path.join(root, fn))
    return out


def iter_video_files():
    """遍历录像目录及年月子目录下的视频文件，返回 (文件名, 绝对路径)。"""
    out = []
    rec_dir = get_rec_dir()
    for root, _dirs, files in os.walk(rec_dir):
        for fn in files:
            if fn.lower().endswith((".mp4", ".avi", ".mkv")):
                out.append((fn, os.path.join(root, fn)))
    return out


def is_app_recording(name):
    """判断文件名是否为本程序生成的录像，兼容新旧命名：
    新格式 1210_173000.mp4 / 1210_173000_123.mp4（MMDD_HHMMSS[_序号]）
    旧格式 REC_1210_173000.mp4 / REC_20261210_173000.mp4。
    用于「清空全部录像」时避免误删用户放进目录的其它视频。
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    if stem.startswith("REC_"):
        return True
    return bool(re.match(r"^\d{4}_\d{6}(_\d+)?$", stem))


def find_video_path(name):
    """按录像文件名定位绝对路径：兼容根目录与 YYYYMM/ 子目录。"""
    base = os.path.basename(name)
    p = os.path.join(get_rec_dir(), base)
    if os.path.isfile(p):
        return p
    for root, _dirs, files in os.walk(get_rec_dir()):
        if base in files:
            return os.path.join(root, base)
    return ""


def set_rec_dir(path):
    """切换录像目录：创建目录、校验可写、写入配置，下一段录像立即生效。
    返回 (是否成功, 规范路径或错误信息)。已有录像仍留在原目录，不会被移动。
    """
    path = os.path.abspath(os.path.expanduser(str(path or "").strip()))
    if not path:
        return False, "路径不能为空"
    try:
        os.makedirs(path, exist_ok=True)
        os.makedirs(os.path.join(path, ".meta"), exist_ok=True)
        probe = os.path.join(path, ".write_probe")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
    except Exception as e:
        return False, "目录不可写：%s" % e
    cm.cfg["record_dir"] = path
    save_config(cm.cfg)
    return True, path


config = load_config()


class FFMpegWriter:
    """通过 ffmpeg 管道写 H.264 MP4。

    优点：文件小一半以上、浏览器全部可直接播放；
    使用分片 MP4 封装（frag_keyframe+empty_moov），进程崩溃/断电时
    已写入的部分仍然可播放，不会出现 moov atom not found。
    """

    def __init__(self, path, w, h, fps, audio_device=None):
        self.has_audio = bool(audio_device)
        try:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", "%dx%d" % (w, h), "-r", str(max(10, int(fps))),
                 "-i", "pipe:0"]
            if audio_device:
                # 同时录制声音（默认 PulseAudio，可选指定 alsa/pulse 源）
                cmd += ["-f", "pulse", "-i", audio_device,
                        "-c:a", "aac", "-b:a", "64k"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p",
                 "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                 path]
            self.proc = subprocess.Popen(cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.ok = self.proc.poll() is None
        except Exception:
            self.proc = None
            self.ok = False

    def write(self, frame):
        if self.proc is None:
            return
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except Exception:
            self.ok = False

    def release(self):
        if self.proc is None:
            return
        import signal
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
            return
        except Exception:
            pass
        # 录了声音时音频流不会自然 EOF，需 SIGINT 让 ffmpeg 优雅写完文件尾
        try:
            self.proc.send_signal(signal.SIGINT)
            self.proc.wait(timeout=10)
            return
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass

    def isOpened(self):
        return self.ok and self.proc is not None and self.proc.poll() is None


def _screensaver_inhibit(enable=True):
    """录像期间阻止系统息屏/待机，返回解除用的 cookie；失败返回 None。

    参数 enable 仅为兼容旧调用（曾写作 _screensaver_inhibit(True)），实际总是抑制。
    """
    try:
        r = subprocess.run(
            ["dbus-send", "--session", "--print-reply",
             "--dest=org.freedesktop.ScreenSaver",
             "/org/freedesktop/ScreenSaver",
             "org.freedesktop.ScreenSaver.Inhibit",
             "string:camera_recorder", "string:recording"],
            capture_output=True, timeout=3)
        m = re.search(rb"uint32 (\d+)", r.stdout)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _screensaver_uninhibit(cookie):
    try:
        subprocess.run(
            ["dbus-send", "--session", "--print-reply",
             "--dest=org.freedesktop.ScreenSaver",
             "/org/freedesktop/ScreenSaver",
             "org.freedesktop.ScreenSaver.UnInhibit",
             "uint32:%d" % int(cookie)],
            capture_output=True, timeout=3)
    except Exception:
        pass
_custom_rec = config.get("record_dir")
if _custom_rec and os.path.isabs(_custom_rec):
    try:
        os.makedirs(_custom_rec, exist_ok=True)
        os.makedirs(os.path.join(_custom_rec, ".meta"), exist_ok=True)
    except Exception:
        pass

SENSITIVITY = {
    "low":      {"scale": 1.05, "hit": 0.5,  "min_area": 4000},
    "standard": {"scale": 1.05, "hit": 0.0,  "min_area": 1800},
    "high":     {"scale": 1.03, "hit": -0.5, "min_area": 600},
}


def fmt_duration(seconds):
    seconds = int(max(0, seconds))
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    return "%02d:%02d:%02d" % (h, m, s)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# ---------------------------------------------------------------------------
# 工作时间段标注：判断一条录像是否落在“工作时段外”（周末 / 法定节假日 / 时间窗外）。
# 纯函数，不依赖摄像头；GUI 与 Web 共用。仅用于标注，不影响任何录像行为。
# 内置 2026 年国务院办公厅节假日安排（国办发明电〔2025〕7 号）。
# ---------------------------------------------------------------------------
def _expand_holiday_ranges(ranges):
    out = []
    for a, b in ranges:
        ma, da = [int(x) for x in a.split("-")[1:]]
        mb, db = [int(x) for x in b.split("-")[1:]]
        for d in range(da, db + 1):
            out.append("2026-%02d-%02d" % (ma, d))
    return out


# 2026 放假日期（含调休连休中的周末）；补班日期（周末上班）
CN_HOLIDAYS_2026 = _expand_holiday_ranges([
    ("2026-01-01", "2026-01-03"),   # 元旦
    ("2026-02-15", "2026-02-23"),   # 春节
    ("2026-04-04", "2026-04-06"),   # 清明
    ("2026-05-01", "2026-05-05"),   # 劳动节
    ("2026-06-19", "2026-06-21"),   # 端午
    ("2026-09-25", "2026-09-27"),   # 中秋
    ("2026-10-01", "2026-10-07"),   # 国庆
])
CN_MAKEUP_WORKDAYS_2026 = [
    "2026-01-04", "2026-02-14", "2026-02-28",
    "2026-05-09", "2026-09-20", "2026-10-10",
]


def work_calendar(cfg=None):
    """返回 (放假日集合, 补班日集合)，叠加内置 2026 表与用户额外配置。"""
    cfg = cfg or config
    holidays = set(CN_HOLIDAYS_2026)
    workdays = set(CN_MAKEUP_WORKDAYS_2026)
    for d in (cfg.get("work_extra_holidays") or []):
        d = str(d).strip()
        if d:
            holidays.add(d)
            workdays.discard(d)
    for d in (cfg.get("work_extra_workdays") or []):
        d = str(d).strip()
        if d:
            workdays.add(d)
            holidays.discard(d)
    return holidays, workdays


def _hhmm_to_min_strict(s):
    """严格解析 HH:MM，失败返回 None（用于区分“未配置”与“配置错误”）。"""
    try:
        parts = str(s).split(":")
        if len(parts) < 2:
            return None
        h, m = int(parts[0]), int(parts[1])
        if not (0 <= h < 24 and 0 <= m < 60):
            return None
        return h * 60 + m
    except Exception:
        return None


def is_off_worktime(when=None, cfg=None):
    """判断时刻是否处于工作时段外（GUI 中着色标注用）。when 可为 datetime 或
    'YYYY-MM-DD HH:MM:SS' 字符串，缺省为当前时间。

    规则：周六日、法定节假日（含调休放假日）、以及工作日 work_start~work_end
    时间窗之外的时刻，都视为“时段外”。补班日（周末上班）视为工作日。
    特性关闭（mark_outside_enabled=False）或时间窗配置无效时一律返回 False（不标注）。
    """
    cfg = cfg or config
    if not cfg.get("mark_outside_enabled", True):
        return False
    if when is None:
        when = datetime.now()
    elif isinstance(when, str):
        try:
            when = datetime.strptime(str(when)[:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            return False
    start = _hhmm_to_min_strict(cfg.get("work_start", "08:00"))
    end = _hhmm_to_min_strict(cfg.get("work_end", "16:30"))
    if start is None or end is None:
        return False
    date_str = when.strftime("%Y-%m-%d")
    holidays, workdays = work_calendar(cfg)
    # 周末默认休息，补班日例外；节假日优先（即使在周一至周五）
    is_rest = date_str in holidays or (when.weekday() >= 5 and date_str not in workdays)
    if is_rest:
        return True
    minute = when.hour * 60 + when.minute
    if start <= end:
        in_window = start <= minute <= end
    else:  # 跨午夜时间窗
        in_window = minute >= start or minute <= end
    return not in_window


def work_off_ranges(date=None, cfg=None):
    """返回某天“工作时段外”的分钟区间 [(start, end), ...]（0~1440），供时间轴着色标注。
    功能关闭或时间窗无效时返回空列表。date 可为 date、'YYYY-MM-DD'，缺省今天。"""
    cfg = cfg or config
    if not cfg.get("mark_outside_enabled", True):
        return []
    if date is None:
        date = datetime.now().date()
    elif isinstance(date, str):
        try:
            date = datetime.strptime(str(date)[:10], "%Y-%m-%d").date()
        except Exception:
            return []
    start = _hhmm_to_min_strict(cfg.get("work_start", "08:00"))
    end = _hhmm_to_min_strict(cfg.get("work_end", "16:30"))
    if start is None or end is None:
        return []
    holidays, workdays = work_calendar(cfg)
    ds = date.strftime("%Y-%m-%d")
    is_rest = ds in holidays or (date.weekday() >= 5 and ds not in workdays)
    if is_rest:
        return [(0, 1440)]
    if start <= end:
        return [(0, start), (end, 1440)]
    return [(end, start)]  # 跨午夜：工作窗外的中段


class CameraManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.cap = None
        self.frame = None            # 最新原始帧
        self.display_frame = None    # 带检测框的预览帧
        self.jpeg = None             # 最新 JPEG（供 MJPEG 流）
        self._detection_mask = None  # 侦测擦除遮罩：255=参与检测，0=擦除
        self._mask_key = None        # 遮罩配置缓存键
        self.running = False
        self.thread = None

        # 录像状态
        self.recording = False       # 用户是否点了“开始录像”
        self.writer = None
        self.current_file = None
        self.current_path = None
        self.segment_start = 0
        self.segment_count = 0       # 本次“开始”后的片段数
        self.total_segments = 0
        self.last_target_time = 0
        self.human_detected = False
        # 移动侦测（帧差法）：判断画面是否真的有人在移动
        self.prev_gray = None
        self.motion_detected = False
        self.last_motion_time = 0
        self.motion_hold = False   # 运动消失后 grace 期内仍视为移动
        self.detected_people_count = 0
        self.face_count = 0
        self.known_count = 0
        self.stranger_count = 0
        self.known_names = []
        self.detector_error = None
        # 摄像头稳定性：连续读帧失败后主动重开（设备假死自愈）
        self.read_fail_count = 0
        self.camera_reconnect_count = 0
        self.camera_source_label = ""
        self.suggested_camera_index = None
        self._storage_cache = {"time": 0.0, "used": 0, "free": 0}
        # 事件日志与告警图
        self._prev_blacklist_hit = False
        self.last_event_image = ""
        # 功能6：通知冷却与定时布防状态
        self.last_notify_time = 0
        self.schedule_was_active = None
        self.notify_log = []
        # 磁盘清理巡检计时
        self.last_cleanup_time = 0.0

        # 录像中人脸抓拍
        self.capture_log = os.path.join(CAPTURE_DIR, "face_log.jsonl")
        self.last_face_capture = {}
        self.captured_count = 0
        self.need_retrain = False
        self.last_retrain = 0
        if os.path.exists(self.capture_log):
            try:
                with open(self.capture_log, "r", encoding="utf-8") as fh:
                    self.captured_count = sum(1 for line in fh if line.strip())
            except Exception:
                self.captured_count = 0

        # 检测器
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        # 功能12：眼睛级联二次验证，过滤衣服/床单/纸巾等纹理误检成脸
        self.eye_cascades = [
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"),
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"),
        ]
        self.face_recognizer = None
        self.face_label_names = {}
        self.face_trained = False
        self.train_faces()

        # 功能11：人脸黑名单（独立 LBPH 识别器，不污染家人脸库）
        self.blacklist_recognizer = None
        self.blacklist_names = {}
        self.blacklist_trained = False
        self.blacklist_hits = 0
        self.train_blacklist()

        # 精确人脸识别（SFace）：模型就绪时优先用其姓名识别结果，LBPH 兜底
        self.sface = sface_engine.get_engine() if sface_engine is not None else None
        self.sface_enabled = bool(self.cfg.get("sface_enabled", True))

    def detect_faces(self, gray, min_face=60):
        """检测人脸：Haar 正面脸 + 眼睛二次验证 + 宽高比过滤。

        单独用 frontalface 级联会把衣服/床单/纸巾的重复纹理误检成脸，
        这里要求检测框接近人脸比例，且上半脸能检测到眼睛才认定为真人脸。
        min_face 是输入图像上的最小脸边长；半分辨率检测时传 min_face≈30。
        """
        try:
            rects = self.face_cascade.detectMultiScale(gray, 1.08, 6, minSize=(min_face, min_face))
        except Exception:
            return []
        out = []
        min_side = max(20, int(min_face * 0.66))
        for (x, y, w, h) in rects:
            # 真实人脸接近正方形（略高或略宽），排除细长条/横条纹理
            ar = w / float(h) if h else 0
            if ar < 0.62 or ar > 1.35:
                continue
            face = gray[y:y + h, x:x + w]
            if face.size == 0 or face.shape[0] < min_side or face.shape[1] < min_side:
                continue
            # 眼睛只在脸的上 2/3 区域找，避免衣服纹理误报
            upper = face[:int(face.shape[0] * 0.66), :]
            min_eye = max(int(min_face * 0.15), int(face.shape[1] * 0.09))
            eyes_found = 0
            for ec in getattr(self, "eye_cascades", []):
                if ec is None or ec.empty():
                    continue
                try:
                    eyes = ec.detectMultiScale(
                        upper, scaleFactor=1.08, minNeighbors=3,
                        minSize=(min_eye, min_eye))
                    eyes_found = max(eyes_found, len(eyes))
                except Exception:
                    pass
            # 至少检测到 1 只眼睛才算有效人脸（兼容闭眼/侧脸/眼镜）
            if eyes_found < 1:
                continue
            out.append((int(x), int(y), int(w), int(h)))
        return out

    # ---------- 摄像头 ----------
    def open_camera(self):
        """打开摄像头：优先 config.camera_device_path（稳定 by-id 路径）。

        探测其它索引时只记录建议值，不自动回写配置——避免用户刻意选择的设备
        被静默覆盖。热插拔后 by-id 路径不变，因此不需要重新选设备。
        """
        source, label = resolve_camera_source(self.cfg)
        width = int(self.cfg.get("width", 640))
        height = int(self.cfg.get("height", 480))
        fps = int(self.cfg.get("fps", 20))

        def _try(src):
            for backend in (cv2.CAP_V4L2, cv2.CAP_ANY):
                cap = None
                opened = False
                try:
                    cap = cv2.VideoCapture(src, backend)
                    if cap.isOpened():
                        opened = True
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                        cap.set(cv2.CAP_PROP_FPS, fps)
                        self.camera_source_label = label
                        return cap
                except Exception:
                    pass
                finally:
                    if cap is not None and not opened:
                        try:
                            cap.release()
                        except Exception:
                            pass
            return None

        cap = _try(source)
        if cap is not None:
            return cap

        # 配置的设备打不开：尝试常见索引作为临时回退（不写配置，只给建议）
        idx = int(self.cfg.get("camera_index", 0) or 0)
        for idx2 in (0, 1, 2):
            if idx2 == idx:
                continue
            probe = None
            usable = False
            try:
                probe = cv2.VideoCapture(idx2, cv2.CAP_V4L2)
                usable = bool(probe.isOpened())
            except Exception:
                pass
            finally:
                if probe is not None:
                    try:
                        probe.release()
                    except Exception:
                        pass
            if not usable:
                continue
            self.suggested_camera_index = idx2
            fallback = _try(idx2)
            if fallback is not None:
                self.camera_source_label = "临时回退到索引 %d（建议更新配置）" % idx2
                return fallback
        self.camera_source_label = "摄像头未就绪"
        return None

    def switch_camera(self, device_path=None, index=None):
        """运行时切换摄像头：保存配置、释放旧设备并立即重开。"""
        if device_path is not None:
            self.cfg["camera_device_path"] = str(device_path or "")
        if index is not None:
            self.cfg["camera_index"] = int(index)
        save_config(self.cfg)
        old = self.cap
        self.cap = None
        if old is not None:
            try:
                old.release()
            except Exception:
                pass
        self.read_fail_count = 0
        self.cap = self.open_camera()
        if self.cap is None:
            self.detector_error = "无法打开所选摄像头，请检查设备连接"
        else:
            self.detector_error = None
        return self.cap is not None

    def stop(self):
        """优雅停止：停录像、关线程、释放摄像头与屏保抑制。"""
        self.running = False
        try:
            self.stop_recording()
        except Exception:
            pass
        t = getattr(self, "thread", None)
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            try:
                t.join(timeout=2.0)
            except Exception:
                pass
        cap = getattr(self, "cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            self.cap = None

    def start(self):
        if self.running:
            return
        self.cap = self.open_camera()
        if self.cap is None:
            self.detector_error = "无法打开摄像头，请检查设备连接或索引设置"
            return
        self.running = True
        self.thread = threading.Thread(target=self.run_loop, daemon=True)
        self.thread.start()

    def run_loop(self):
        fps = max(1, int(self.cfg.get("fps", 20)))
        frame_interval = 1.0 / fps
        # HOG + 人脸级联是最大开销：20fps 下原本每 3 帧跑一次（约 6.7 次/秒）。
        # 改为每 8 帧一次，且无运动时最多每秒补检一次；有移动时仍按 8 帧间隔检测，
        # 配合 motion_grace 宽限，触发及时性基本不变，但 CPU 大幅下降。
        detect_every = max(1, int(self.cfg.get("detect_every_frames", 8)))
        idle_detect_seconds = max(0.2, float(self.cfg.get("idle_detect_seconds", 1.0)))
        # 桌面窗口直接读 display_frame，MJPEG 网页预览 10fps 足够。
        jpeg_every = max(1, int(round(fps / 10.0)))
        counter = 0
        last_detect_time = 0.0
        last_result = ([], [], 0, 0, [])
        while self.running:
            t0 = time.time()
            # 功能5：定时布防（每秒检查一次）
            if counter % fps == 0:
                self.update_schedule()
            if self.cap is None or not self.cap.isOpened():
                self.read_fail_count = 0
                time.sleep(0.5)
                self.cap = self.open_camera()
                if self.cap is not None:
                    self.camera_reconnect_count += 1
                    self.detector_error = None
                continue
            ret, frame = self.cap.read()
            if not ret or frame is None:
                # 设备假死：fd 仍 open 但读不出帧。连续失败后主动释放重开，
                # 否则界面会一直显示“未就绪”却永远不会自愈。
                self.read_fail_count += 1
                if self.read_fail_count >= 15:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    self.read_fail_count = 0
                    self.camera_reconnect_count += 1
                    self.detector_error = "摄像头读取失败，已尝试自动重连"
                time.sleep(0.2)
                continue
            self.read_fail_count = 0

            # 低照度自动提亮（预览/检测/录像共用同一帧）
            frame = self.boost_low_light(frame)
            # 擦除区域只作用于侦测副本，录像和预览仍用原始 frame
            detect_frame = self.mask_frame(frame)

            counter += 1
            # 运动侦测（每帧计算）+ 宽限保持，避免人说话/短暂停顿时录像断续
            moving = self.detect_motion(detect_frame)
            motion_grace = float(self.cfg.get("motion_grace", 1.5))
            motion_hold = moving or (time.time() - self.last_motion_time <= motion_grace)

            now = time.time()
            if counter % detect_every == 0 and (motion_hold or now - last_detect_time >= idle_detect_seconds):
                last_result = self.detect(detect_frame)
                last_detect_time = now
            if motion_hold:
                humans, faces, known, stranger, names = last_result
            else:
                humans, faces, known, stranger, names = [], [], 0, 0, []

            pending_events = []
            with self.lock:
                self.frame = frame
                # 触发条件：检测到"移动的人形"，或（人脸优先模式下）检测到人脸
                body_hit = len(humans) >= int(self.cfg.get("min_people", 1))
                face_hit = len(faces) > 0 and self.cfg.get("face_as_human", False)
                self.motion_detected = motion_hold
                self.human_detected = (body_hit and motion_hold) if self.cfg.get("detect_human", True) else face_hit
                self.detected_people_count = len(humans)
                self.face_count = len(faces)
                self._last_faces_for_overlay = list(faces)  # 功能1：供录像帧叠加标签使用
                self.known_count = known
                self.stranger_count = stranger
                self.known_names = names

                # 事件只在锁内登记，网络发送放到锁外，避免通知卡死整个采集线程
                prev_human = getattr(self, "_prev_human_detected", False)
                if self.human_detected and not prev_human and self.recording:
                    known_txt = "、".join(names) if names else "陌生人"
                    pending_events.append((
                        "human", "摄像头检测到人形移动",
                        "时间：%s\n画面人数：%d\n识别：%s" % (
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            self.detected_people_count, known_txt)))
                self._prev_human_detected = self.human_detected

                prev_stranger = getattr(self, "_prev_stranger_count", 0)
                if stranger > 0 and prev_stranger == 0:
                    known_txt = "、".join(names) if names else "无"
                    pending_events.append((
                        "stranger", "摄像头检测到陌生人",
                        "时间：%s\n陌生人：%d 人\n在场家人：%s" % (
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            stranger, known_txt or "无")))
                self._prev_stranger_count = stranger

                blacklist_hit = any(item[4] == "黑名单" for item in faces)
                if blacklist_hit and not self._prev_blacklist_hit:
                    pending_events.append(("blacklist", "摄像头命中黑名单",
                                           "时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                self._prev_blacklist_hit = blacklist_hit

                # 预览画面叠加检测框
                disp = frame.copy()
                for (x, y, w, h) in humans:
                    cv2.rectangle(disp, (x, y), (x + w, y + h), (40, 170, 40), 2)
                    cv2.putText(disp, "PERSON", (x, max(16, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 170, 40), 1)
                for item in faces:
                    x, y, w, h, label = item
                    color = (255, 150, 30) if label.startswith("?") else (30, 130, 255)
                    cv2.rectangle(disp, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(disp, label, (x, max(16, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                # 遮罩只用于侦测，不在预览画面上显示任何色块
                self.display_frame = disp

                self.handle_recording(frame)
                writing = self.writer is not None

            # 锁外处理事件：写事件日志 + 告警带图（网络请求不持锁）
            if pending_events:
                snapshot = self.save_event_snapshot(frame)
                for kind, title, content in pending_events:
                    self.record_event(kind, content, image=snapshot)
                    self.send_notification(title, content, image=snapshot)

            # 仅在真正写入录像帧时抓取人脸信息并入库
            if faces and writing and self.recording:
                self.capture_faces(faces, frame)

            # 入库后延迟重训识别器，避免频繁重建模型
            if self.need_retrain and time.time() - self.last_retrain > 10:
                with self.lock:
                    self.train_faces()
                    self.need_retrain = False
                    self.last_retrain = time.time()

            if counter % jpeg_every == 0:
                ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    self.jpeg = buf.tobytes()

            elapsed = time.time() - t0
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    # ---------- 功能2：ROI 区域过滤 ----------
    def in_roi(self, box, frame_shape):
        """判断检测框中心是否落在 ROI 区域内。box=(x,y,w,h)。"""
        if not self.cfg.get("roi_enabled", False):
            return True
        x, y, w, h = box
        cx, cy = x + w / 2.0, y + h / 2.0
        rx, ry, rw, rh = self.cfg.get("roi_rect", [0, 0, 1, 1])
        fh, fw = frame_shape[:2]
        return rx * fw <= cx <= (rx + rw) * fw and ry * fh <= cy <= (ry + rh) * fh

    # ---------- 侦测区域擦除（橡皮擦） ----------
    def _get_detection_mask(self):
        """从配置里的 base64 PNG 读取擦除遮罩：255=参与检测，0=已擦除。"""
        raw = self.cfg.get("roi_mask_png", "") or ""
        key = (len(raw), hash(raw))
        if getattr(self, "_mask_key", None) == key:
            return self._detection_mask
        self._mask_key = key
        self._detection_mask = None
        # 遮罩变了，帧差从下一帧重新开始，避免误报一次运动
        self.prev_gray = None
        if not raw:
            return None
        try:
            data = base64.b64decode(raw)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self._detection_mask = img
        except Exception:
            self._detection_mask = None
        return self._detection_mask

    def get_detection_mask(self, shape):
        """取得与当前帧同尺寸的擦除遮罩，未设置时返回 None。"""
        mask = self._get_detection_mask()
        if mask is None:
            return None
        if mask.shape[:2] != shape[:2]:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return mask

    def mask_frame(self, frame):
        """只在用于侦测的副本上应用遮罩，不影响录像和预览原画面。"""
        mask = self.get_detection_mask(frame.shape)
        if mask is None:
            return frame
        return cv2.bitwise_and(frame, frame, mask=mask)

    # ---------- 功能4：宠物过滤 ----------
    def is_pet(self, box):
        """按检测框宽高比过滤宠物：人通常瘦高，猫狗通常宽扁。"""
        if not self.cfg.get("pet_filter", True):
            return False
        x, y, w, h = box
        if h <= 0:
            return False
        return (float(w) / float(h)) > float(self.cfg.get("pet_max_ratio", 1.1))

    # ---------- 功能5：定时布防 ----------
    def _in_schedule(self, now=None):
        """当前时间是否处于布防时段（支持跨午夜）。"""
        now = now or datetime.now()
        cur = now.hour * 60 + now.minute
        try:
            sh, sm = [int(v) for v in str(self.cfg.get("schedule_start", "22:00")).split(":")[:2]]
            eh, em = [int(v) for v in str(self.cfg.get("schedule_end", "06:00")).split(":")[:2]]
        except Exception:
            return True
        start, end = sh * 60 + sm, eh * 60 + em
        if start <= end:
            return start <= cur < end
        return cur >= start or cur < end

    def update_schedule(self):
        """按计划自动开/关布防，返回是否发生变化。"""
        if not self.cfg.get("schedule_enabled", False):
            self.schedule_was_active = None
            return False
        active = self._in_schedule()
        if self.schedule_was_active is None:
            self.schedule_was_active = active
            if active:
                self.start_recording()
            else:
                self.stop_recording()
            return True
        if active != self.schedule_was_active:
            self.schedule_was_active = active
            if active:
                self.start_recording()
            else:
                self.stop_recording()
            return True
        return False

    # ---------- 功能6：事件通知 ----------
    def send_notification(self, title, content, image=None):
        """通过 Server酱 / 钉钉 / Bark / Webhook 发送通知，可附带抓拍图。"""
        if not self.cfg.get("notify_enabled", False):
            return False
        now = time.time()
        if now - self.last_notify_time < float(self.cfg.get("notify_cooldown", 60)):
            return False
        image_name = str(image or "").strip() if image else ""
        image_url = ""
        if image_name and self.cfg.get("notify_include_snapshot", True):
            base = str(self.cfg.get("notify_image_base_url", "") or "").strip().rstrip("/")
            if base:
                image_url = base + "/api/events/snapshot/" + urllib.parse.quote(image_name)
            else:
                content = content + "\n抓拍图（本地）：%s" % os.path.join(SNAPSHOT_DIR, image_name)
        try:
            import urllib.request
            method = self.cfg.get("notify_method", "serverchan")
            if method == "serverchan":
                key = str(self.cfg.get("notify_serverchan_key", "")).strip()
                if not key:
                    return False
                url = "https://sctapi.ftqq.com/%s.send" % key
                desp = content + ("\n\n![抓拍](%s)" % image_url if image_url else "")
                data = urllib.parse.urlencode({"title": title, "desp": desp}).encode("utf-8")
            elif method == "dingtalk":
                token = str(self.cfg.get("notify_dingtalk_token", "")).strip()
                if not token:
                    return False
                url = "https://oapi.dingtalk.com/robot/send?access_token=%s" % token
                if image_url:
                    payload = {"msgtype": "image",
                               "image": {"picURL": image_url, "title": title}}
                else:
                    payload = {"msgtype": "text", "text": {"content": title + "\n" + content}}
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=2) as resp:
                    resp.read()
                self.last_notify_time = now
                self.notify_log.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "title": title})
                return True
            elif method == "bark":
                # Bark（iOS 推送 App）：https://api.day.app/<key>/<title>/<content>
                key = str(self.cfg.get("notify_bark_key", "")).strip()
                if not key:
                    return False
                url = "https://api.day.app/%s/%s/%s" % (key, urllib.parse.quote(title), urllib.parse.quote(content))
                if image_url:
                    url += "?image=" + urllib.parse.quote(image_url, safe="")
                with urllib.request.urlopen(url, timeout=2) as resp:
                    resp.read()
                self.last_notify_time = now
                self.notify_log.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "title": title})
                return True
            elif method == "webhook":
                # 通用 Webhook：POST JSON {"title","content","time"}，可对接自有服务
                url = str(self.cfg.get("notify_webhook_url", "")).strip()
                if not url:
                    return False
                payload = {"title": title, "content": content,
                           "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                           "image": image_url or (image_name if image_name else ""),
                           "image_path": os.path.join(SNAPSHOT_DIR, image_name) if image_name else ""}
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=2) as resp:
                    resp.read()
                self.last_notify_time = now
                self.notify_log.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "title": title})
                return True
            else:
                return False
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=2) as resp:
                resp.read()
            self.last_notify_time = now
            self.notify_log.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "title": title})
            return True
        except Exception as e:
            self.detector_error = "通知发送失败: %s" % e
            return False

    # ---------- 事件日志与告警抓拍 ----------
    def save_event_snapshot(self, frame):
        """为事件/告警保存一张当前帧整图，返回文件名（存于 event_snapshots/）。"""
        if frame is None:
            return ""
        try:
            ts = datetime.now()
            # 事件快照按年月分文件夹（如 202612/1209_110736_925.jpg），与人脸抓拍目录分离
            ym = ts.strftime("%Y%m")
            os.makedirs(os.path.join(SNAPSHOT_DIR, ym), exist_ok=True)
            name = "%s/%s_%03d.jpg" % (
                ym, ts.strftime("%m%d_%H%M%S"), int(time.time() * 1000) % 1000)
            ok = cv2.imwrite(os.path.join(SNAPSHOT_DIR, name), frame,
                             [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                self.last_event_image = name
                return name
        except Exception:
            pass
        return ""

    def record_event(self, kind, message="", image="", recording=None):
        """写入一条事件记录，供时间轴着色与告警回溯。"""
        entry = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ts": time.time(),
            "kind": kind,
            "message": message or "",
            "image": image or "",
            "recording": recording or self.current_file or "",
        }
        try:
            with open(EVENT_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return entry

    # ---------- 功能3：磁盘容量自动保护 ----------
    def _disk_free_gb(self, path=None):
        try:
            return shutil.disk_usage(path or get_rec_dir()).free / (1024 ** 3)
        except Exception:
            return None

    def cleanup_needed(self):
        """是否需要清理：占用超上限 或 磁盘剩余空间低于保护值。"""
        limit = float(self.cfg.get("max_storage_mb", 5120))
        if limit > 0:
            total = 0
            for _f, p in iter_video_files():
                try:
                    total += os.path.getsize(p)
                except OSError:
                    pass
            if total / (1024 * 1024.0) > limit:
                return True
        free_gb = self._disk_free_gb()
        min_free = float(self.cfg.get("min_free_gb", 10))
        if free_gb is not None and min_free > 0 and free_gb < min_free:
            return True
        return False

    def periodic_cleanup_check(self):
        """按间隔巡检磁盘，需要时才触发清理（持续录像也能及时腾空间）。"""
        now = time.time()
        if now - self.last_cleanup_time < float(self.cfg.get("cleanup_interval", 300)):
            return
        self.last_cleanup_time = now
        # 抓拍图按天数/容量清理（独立于录像清理条件）
        try:
            self.cleanup_captures()
        except Exception:
            pass
        if self.cleanup_needed():
            self.cleanup_storage()

    def cleanup_captures(self):
        """抓拍图自动清理：超过保留天数或容量上限时，按从旧到新删除。

        同时处理 face_captures（人脸小图）与 event_snapshots（事件整帧图）的年月子目录
        jpg（不动 faces 人脸库、不动日志本体），删除后同步剔除 face_log.jsonl /
        event_log.jsonl 里的引用，避免界面出现空图。
        """
        max_mb = float(self.cfg.get("capture_max_mb", 200) or 0)
        keep_days = float(self.cfg.get("capture_keep_days", 90) or 0)
        if max_mb <= 0 and keep_days <= 0:
            return 0
        now = time.time()
        # 收集两个目录所有归档子目录里的 jpg（记录所属根目录, 绝对路径, mtime, size）
        entries = []
        for cap in (CAPTURE_DIR, SNAPSHOT_DIR):
            for root, _dirs, files in os.walk(cap):
                for fn in files:
                    if not fn.lower().endswith(".jpg"):
                        continue
                    p = os.path.join(root, fn)
                    try:
                        st = os.stat(p)
                    except OSError:
                        continue
                    entries.append((st.st_mtime, p, st.st_size, cap))
        if not entries:
            return 0
        total_mb = sum(e[2] for e in entries) / (1024 * 1024.0)
        expired_days = keep_days > 0
        over_cap = max_mb > 0 and total_mb > max_mb
        if not expired_days and not over_cap:
            return 0
        entries.sort()  # 旧的在前
        to_delete = set()
        for mt, p, sz, _cap in entries:
            too_old = expired_days and (now - mt) > keep_days * 86400
            need_space = over_cap and total_mb > max_mb * 0.95
            if too_old or need_space:
                to_delete.add(p)
                total_mb -= sz / (1024 * 1024.0)
            elif over_cap and not need_space:
                continue
        if not to_delete:
            return 0
        # 文件名集合（用于清理日志引用；_prune_capture_logs 按 basename 匹配）
        rel_deleted = set()
        removed = 0
        for p in to_delete:
            try:
                os.remove(p)
                removed += 1
                rel_deleted.add(os.path.basename(p))
            except OSError:
                pass
        if not removed:
            return 0
        # 同步剔除日志里对这些图片的引用（原子写）
        self._prune_capture_logs(rel_deleted)
        return removed

    def _prune_capture_logs(self, rel_deleted):
        """从抓拍/事件日志中删除指向已删图片的条目。"""
        import tempfile
        # 抓拍日志：整条记录的 file 字段命中则剔除
        for path, field in ((self.capture_log, "file"), (EVENT_LOG, "image")):
            if not os.path.exists(path) or not rel_deleted:
                continue
            try:
                kept = []
                with open(path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            kept.append(line.rstrip("\n"))
                            continue
                        val = str(obj.get(field, "") or "")
                        # 兼容旧格式（不带年月前缀）与新格式（年月/文件名）
                        base = val.split("/")[-1]
                        hit = val in rel_deleted or any(r.split("/")[-1] == base for r in rel_deleted)
                        if not hit:
                            kept.append(json.dumps(obj, ensure_ascii=False))
                fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".prune_")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(kept) + ("\n" if kept else ""))
                os.replace(tmp, path)
            except Exception:
                pass

    def cleanup_storage(self):
        """按时间从旧到新删除录像，直到占用低于上限且剩余空间高于保护值。"""
        limit = float(self.cfg.get("max_storage_mb", 5120))
        min_free = float(self.cfg.get("min_free_gb", 10))
        if limit <= 0 and min_free <= 0:
            return 0
        videos = []
        for _f, p in iter_video_files():
            try:
                videos.append((os.path.getmtime(p), p, os.path.getsize(p)))
            except OSError:
                pass
        total = sum(v[2] for v in videos) / (1024 * 1024.0)
        free_gb = self._disk_free_gb()
        # 两个条件都满足才算安全：占用低于上限 且 剩余空间高于保护值
        safe_size = total <= limit or limit <= 0
        safe_free = free_gb is None or min_free <= 0 or free_gb >= min_free
        if safe_size and safe_free:
            return 0
        videos.sort()
        removed = 0
        for mt, p, sz in videos:
            if p == self.current_path:  # 不删正在写的
                continue
            # 安全条件：占用降到 95% 以下 且 剩余空间恢复到保护值以上
            if (limit <= 0 or total <= limit * 0.95) and (free_gb is None or min_free <= 0 or free_gb >= min_free):
                break
            try:
                os.remove(p)
                meta = os.path.join(get_meta_dir(), os.path.basename(p) + ".json")
                if os.path.exists(meta):
                    os.remove(meta)
                total -= sz / (1024 * 1024.0)
                removed += 1
            except OSError:
                pass
            # 每删一个都刷新剩余空间估算
            free_gb = self._disk_free_gb()
        return removed

    def detect_motion(self, frame):
        """帧差法运动侦测：当前帧与上一帧比较，过滤小幅噪点与光照变化。"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return False
        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray
        _, th = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, None, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = int(self.cfg.get("motion_min_area", 1200))
        # ROI：用边界判断，避免每帧重建 640x480 掩码并反复求和
        roi = self.cfg.get("roi_rect", [0, 0, 1, 1]) if self.cfg.get("roi_enabled", False) else [0, 0, 1, 1]
        rh, rw = gray.shape[:2]
        x0, y0 = int(roi[0] * rw), int(roi[1] * rh)
        x1, y1 = int((roi[0] + roi[2]) * rw), int((roi[1] + roi[3]) * rh)
        full_roi = x0 <= 0 and y0 <= 0 and x1 >= rw and y1 >= rh
        moving = False
        for c in contours:
            if cv2.contourArea(c) < min_area:
                continue
            cx, cy = cv2.boundingRect(c)[:2]
            if full_roi or (x0 <= cx < x1 and y0 <= cy < y1):
                moving = True
                break
        if moving:
            self.last_motion_time = time.time()
        return moving

    def detect(self, frame):
        humans, faces, known, stranger, names = [], [], 0, 0, []
        # HOG 是最大 CPU 开销，耗时与像素数和扫描步长强相关。
        # 默认在半分辨率缩略图上检测（320x240）+ stride8，实测比全分辨率 stride4
        # 快约 30 倍（744ms → 25ms）。检测框再按比例映射回原图用于显示与抓拍。
        # detect_scale=1.0 可恢复全分辨率（更灵敏但更吃 CPU）。
        scale = min(1.0, max(0.25, float(self.cfg.get("detect_scale", 0.5))))
        if scale < 1.0:
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = frame

        # --- 人体检测 ---
        if self.cfg.get("detect_human", True):
            try:
                s = SENSITIVITY.get(self.cfg.get("sensitivity", "standard"), SENSITIVITY["standard"])
                stride = min(16, max(4, int(self.cfg.get("hog_stride", 8))))
                rects, weights = self.hog.detectMultiScale(
                    small, winStride=(stride, stride), padding=(8, 8),
                    scale=s["scale"], hitThreshold=s["hit"]
                )
                for (x, y, w, h), wt in zip(rects, weights):
                    # 检测框从缩略图坐标映射回原图
                    if scale < 1.0:
                        x, y, w, h = x / scale, y / scale, w / scale, h / scale
                    box = (int(x), int(y), int(w), int(h))
                    if w * h < s["min_area"]:
                        continue
                    # 宠物过滤：宽扁的框视为猫狗，排除
                    if self.is_pet(box):
                        continue
                    # ROI：只保留区域内的目标
                    if not self.in_roi(box, frame.shape):
                        continue
                    humans.append(box)
            except Exception as e:
                self.detector_error = "人体检测异常: %s" % e

        # --- 人脸检测 / 识别（同样在缩略图上检测，识别仍用原图保证清晰度）---
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rects = self.detect_faces(small_gray, min_face=max(20, int(round(60 * scale))))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0 and rects:
            rects = [(int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                     for (x, y, w, h) in rects]
        # 精确识别（SFace）：模型就绪时优先用其姓名结果，失败则回退 LBPH。
        # 图库 faces/<姓名>/ 自动重载，重命名目录后无需重启即可生效。
        sface_ok = bool(self.sface and self.sface_enabled and getattr(self, "sface", None)
                        and self.sface.available())
        sface_thr = float(self.cfg.get("sface_threshold", 0.42))
        for (x, y, w, h) in rects:
            label = "?"
            roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
            # 功能11：先比对黑名单（墙上的画/壁画等误检脸），命中则不再抓拍
            blacklisted, _ = self.is_blacklisted(roi)
            if blacklisted:
                self.blacklist_hits += 1
                faces.append((int(x), int(y), int(w), int(h), "黑名单"))
                continue
            identified = False
            if sface_ok:
                sname, _score = self.sface.identify(frame, (x, y, w, h), threshold=sface_thr)
                if sname:
                    label = sname
                    known += 1
                    names.append(sname)
                    identified = True
            if not identified:
                if self.face_trained and self.face_recognizer is not None:
                    try:
                        lbl, conf = self.face_recognizer.predict(roi)
                        if conf <= float(self.cfg.get("face_confidence", 80)):
                            label = self.face_label_names.get(lbl, "家人")
                            known += 1
                            names.append(label)
                        else:
                            stranger += 1
                    except Exception:
                        stranger += 1
                else:
                    stranger += 1
            faces.append((int(x), int(y), int(w), int(h), label))
        return humans, faces, known, stranger, names

    # ---------- 录像中人脸抓拍 ----------
    def is_full_face_crop(self, crop):
        """判断裁剪图是否为完整人脸，过滤只有鼻子/嘴巴的局部脸。

        局部脸多因检测框偏下产生；眼睛级联会把鼻孔误判成眼睛，不可靠，
        因此用正面脸级联做二次验证：放大后检测不到完整脸就判为局部。
        检测不可用时（级联未加载）保守放行，避免误伤正常抓拍。
        """
        try:
            if crop is None or getattr(crop, "size", 0) == 0:
                return False
            cascade = getattr(self, "face_cascade", None)
            if cascade is None or cascade.empty():
                return True
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            h, w = gray.shape[:2]
            scale = max(1.0, 220.0 / max(h, w))
            g = cv2.resize(gray, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC) if scale > 1 else gray
            return len(self.face_cascade.detectMultiScale(g, 1.08, 4, minSize=(60, 60))) > 0
        except Exception:
            return True

    def capture_faces(self, faces, frame, force=False):
        """录像过程中保存人脸小图并记录身份信息（同一目标按间隔节流）。"""
        if not force and not self.cfg.get("capture_faces_during_record", True):
            return 0
        if not force and not self.recording:
            return 0
        now = time.time()
        interval = float(self.cfg.get("capture_interval", 5))
        saved = 0
        saved_files = []
        for (x, y, w, h, label) in faces:
            if label == "黑名单":
                continue  # 已拉黑的人脸（画里的人）不再抓拍
            if not force and now - self.last_face_capture.get(label, 0) < interval:
                continue
            crop = frame[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            # 质量过滤：只保存完整人脸，跳过只有鼻子/嘴巴的局部脸
            if not self.is_full_face_crop(crop):
                continue
            self.last_face_capture[label] = now
            ts = datetime.now()
            safe = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", label or "陌生人")[:20] or "陌生人"
            # 按年月分文件夹，文件名去掉年份（如 202612/1209_110736_陌生人_925.jpg）
            ym = ts.strftime("%Y%m")
            os.makedirs(os.path.join(CAPTURE_DIR, ym), exist_ok=True)
            fname = "%s/%s_%s_%03d.jpg" % (
                ym, ts.strftime("%m%d_%H%M%S"), safe, int(time.time() * 1000) % 1000)
            try:
                cv2.imwrite(os.path.join(CAPTURE_DIR, fname), crop)
                entry = {
                    "time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "label": label or "陌生人",
                    "file": fname,
                    "recording": bool(self.recording),
                    "enrolled": "",
                }
                # 录像中抓拍到的陌生人自动入库（重复人脸归入同一档案）
                if self.cfg.get("auto_enroll_captured", True) and label in ("?", "陌生人", ""):
                    entry["enrolled"] = self._auto_enroll(crop, ts)
                with open(self.capture_log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self.captured_count += 1
                saved += 1
                saved_files.append(fname)
            except Exception:
                pass
        if force and saved_files:
            self.record_event("manual", "手动抓拍 %d 张人脸" % saved,
                              image=saved_files[0])
        return saved

    def _auto_enroll(self, crop, ts):
        """将陌生人脸自动归入人脸库：相似脸归入同一 AUTO 档案，否则新建档案。"""
        try:
            roi = cv2.resize(crop, (200, 200))
            if roi.ndim == 3:
                roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            target = None
            if self.face_trained and self.face_recognizer is not None:
                lbl, conf = self.face_recognizer.predict(roi)
                if conf <= float(self.cfg.get("auto_enroll_threshold", 50)):
                    target = self.face_label_names.get(lbl)
            if not target:
                # 新建档案按首次入库时间命名，纯时间戳、无 AUTO_ 前缀。
                stamp = ts.strftime("%Y%m%d_%H%M%S_%f")
                target = stamp
                suffix = 1
                while os.path.exists(os.path.join(FACE_DIR, target)):
                    suffix += 1
                    target = "%s_%d" % (stamp, suffix)
            pdir = os.path.join(FACE_DIR, target)
            os.makedirs(pdir, exist_ok=True)
            cv2.imwrite(os.path.join(pdir, ts.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"), crop)
            self.need_retrain = True
            return target
        except Exception:
            return ""

    def list_captured_faces(self):
        items = []
        if os.path.exists(self.capture_log):
            try:
                with open(self.capture_log, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            item = json.loads(line)
                            item["url"] = "/api/faces/captured/" + item.get("file", "")
                            items.append(item)
            except Exception:
                pass
        return list(reversed(items))

    # ---------- 录像 ----------
    def _should_record(self):
        """根据人体检测与人脸过滤规则，判断当前是否应写入录像。"""
        if self.cfg.get("detect_human", True):
            if not self.human_detected:
                return False
        elif self.cfg.get("face_as_human", False):
            # 人脸优先模式：不要求人形+移动，但必须真的检测到人脸
            if self.face_count <= 0:
                return False
        if self.cfg.get("face_filter", False):
            # 只保存陌生人：检测到已登记家人且没有陌生人时暂停
            if self.known_count > 0 and self.stranger_count == 0:
                return False
        return True

    _audio_device_cache = None

    @classmethod
    def _audio_source(cls):
        """探测可用的音频输入源：config 指定优先，其次 PulseAudio 默认源。"""
        if cls._audio_device_cache is not None:
            return cls._audio_device_cache
        dev = str(cls.__dict__.get("_audio_probe_failed", "") or "")
        cfg_dev = str(load_config().get("audio_device", "") or "").strip()
        if cfg_dev:
            cls._audio_device_cache = cfg_dev
            return cfg_dev
        if shutil.which("pactl"):
            try:
                r = subprocess.run(["pactl", "info"], capture_output=True, timeout=3)
                if r.returncode == 0:
                    cls._audio_device_cache = "default"
                    return "default"
            except Exception:
                pass
        cls._audio_device_cache = ""
        return ""

    def boost_low_light(self, frame):
        """低照度自动提亮。

        普通暗场景用线性增益；原始均值低于 12（几乎全黑）时，单纯 2.2 倍增益
        仍然看不清（实测原始帧均值只有 1.4~2.5，提亮后才 14），改用更强的
        线性提亮 + 轻度模糊降噪 + 降低饱和度，避免极暗传感器产生的紫绿色噪点。
        """
        if not self.cfg.get("low_light_boost", True):
            return frame
        thr = float(self.cfg.get("low_light_threshold", 60))
        # 直接取三通道均值，省掉每帧一次全尺寸灰度转换
        mean = sum(cv2.mean(frame)[:3]) / 3.0
        if mean >= thr:
            return frame
        if mean < 12:
            out = cv2.convertScaleAbs(frame, alpha=5.0, beta=20)
            out = cv2.GaussianBlur(out, (5, 5), 0)
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] *= 0.25
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        alpha = min(2.2, thr / max(mean, 1.0))
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=8)

    def _open_segment(self, frame):
        now = datetime.now()
        # 录像按年月分文件夹，文件名去掉年份与 REC_ 前缀（如 recordings/202612/1210_173000.mp4）
        ym = now.strftime("%Y%m")
        ts = now.strftime("%m%d_%H%M%S")
        name = "%s.mp4" % ts
        rec_dir = os.path.join(get_rec_dir(), ym)
        os.makedirs(rec_dir, exist_ok=True)
        if os.path.exists(os.path.join(rec_dir, name)):
            name = "%s_%d.mp4" % (ts, int(time.time()) % 1000)
        path = os.path.join(rec_dir, name)
        h, w = frame.shape[:2]
        fps = max(10, int(self.cfg.get("fps", 20)))
        writer = None
        # 优先用 ffmpeg H.264：体积小、浏览器直播、崩溃安全（分片封装）
        if self.cfg.get("use_h264", True) and shutil.which("ffmpeg"):
            audio_dev = self._audio_source() if self.cfg.get("record_audio", True) else None
            writer = FFMpegWriter(path, w, h, fps, audio_device=audio_dev)
            if not writer.isOpened():
                writer = None
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if not writer.isOpened():
            # 回退到 AVI
            name = name.replace(".mp4", ".avi")
            path = os.path.join(rec_dir, name)
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"),
                                     max(10, int(self.cfg.get("fps", 20))), (w, h))
        self.writer = writer
        self.current_file = name
        self.current_path = path
        self.segment_start = time.time()
        self.last_target_time = time.time()
        return path

    def _close_segment(self):
        if self.writer is None:
            return
        try:
            self.writer.release()
        except Exception:
            pass
        duration = time.time() - self.segment_start
        self.segment_count += 1
        self.total_segments += 1
        if self.current_path and os.path.exists(self.current_path):
            size = os.path.getsize(self.current_path)
            meta = {
                "file": self.current_file,
                "start": datetime.fromtimestamp(self.segment_start).strftime("%Y-%m-%d %H:%M:%S"),
                "duration": round(duration, 2),
                "size": size,
            }
            meta_dir = os.path.join(get_meta_dir(), datetime.fromtimestamp(self.segment_start).strftime("%Y%m"))
            os.makedirs(meta_dir, exist_ok=True)
            with open(os.path.join(meta_dir, self.current_file + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
        self.writer = None
        self.current_file = None
        self.current_path = None

    def handle_recording(self, frame):
        if self.recording:
            should = self._should_record()
            # 定时巡检磁盘容量（无论是否在写盘，持续录像也能及时清理）
            self.periodic_cleanup_check()
            if should:
                self.last_target_time = time.time()
                if self.writer is None:
                    self._open_segment(frame)
                # 单段最长时长保护：超时强制切段，进程意外中断最多丢最近一段
                max_seg = float(self.cfg.get("segment_max_seconds", 180))
                if max_seg > 0 and self.writer is not None and time.time() - self.segment_start >= max_seg:
                    self._close_segment()
                    self._open_segment(frame)
                if self.writer is not None:
                    out = frame.copy()
                    # 功能1：录像帧上叠加人脸识别标签（身份直接写进视频画面）
                    if self.cfg.get("overlay_face_label", True) and self.face_count:
                        for fx, fy, fw, fh, label in getattr(self, "_last_faces_for_overlay", []):
                            if label == "黑名单":
                                text, color = "黑名单·不抓拍", (0, 0, 255)
                            else:
                                text = "Stranger" if label in ("?", "陌生人", "") else label
                                color = (30, 130, 255) if text == "Stranger" else (40, 220, 80)
                            cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), color, 2)
                            cv2.putText(out, text, (fx, max(18, fy - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(out, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    self.writer.write(out)
            else:
                # 目标消失后延迟关闭，避免频繁切段
                if self.writer is not None and time.time() - self.last_target_time > float(self.cfg.get("grace_seconds", 3)):
                    self._close_segment()
                    # 功能3：关闭片段后检查磁盘容量
                    self.cleanup_storage()
        elif self.writer is not None:
            self._close_segment()

    def start_recording(self):
        with self.lock:
            self.recording = True
            self.segment_count = 0
            # 录像期间阻止系统息屏/待机，保证预览与录像连续
            if getattr(self, "screensaver_cookie", None) is None:
                self.screensaver_cookie = _screensaver_inhibit()

    def stop_recording(self):
        with self.lock:
            self.recording = False
            self._close_segment()
            cookie = getattr(self, "screensaver_cookie", None)
            if cookie is not None:
                _screensaver_uninhibit(cookie)
                self.screensaver_cookie = None

    # ---------- 人脸库 ----------
    def train_faces(self):
        images, labels = [], []
        self.face_label_names = {}
        if os.path.isdir(FACE_DIR):
            for idx, person in enumerate(sorted(os.listdir(FACE_DIR))):
                pdir = os.path.join(FACE_DIR, person)
                if not os.path.isdir(pdir):
                    continue
                self.face_label_names[idx] = person
                for fname in sorted(os.listdir(pdir)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        img = cv2.imread(os.path.join(pdir, fname), cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            images.append(cv2.resize(img, (200, 200)))
                            labels.append(idx)
        if images:
            try:
                self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.face_recognizer.train(images, np.array(labels))
                self.face_trained = True
            except Exception:
                self.face_trained = False
        else:
            self.face_recognizer = None
            self.face_trained = False

    # ---------- 功能11：人脸黑名单 ----------
    def train_blacklist(self):
        """从 blacklist/ 目录训练独立的 LBPH 识别器（与家人脸库隔离）。"""
        images, labels = [], []
        self.blacklist_names = {}
        if os.path.isdir(BLACKLIST_DIR):
            for idx, entry in enumerate(sorted(os.listdir(BLACKLIST_DIR))):
                p = os.path.join(BLACKLIST_DIR, entry)
                if not os.path.isfile(p) or not entry.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                self.blacklist_names[idx] = os.path.splitext(entry)[0]
                images.append(cv2.resize(img, (200, 200)))
                labels.append(idx)
        if images:
            try:
                self.blacklist_recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.blacklist_recognizer.train(images, np.array(labels))
                self.blacklist_trained = True
            except Exception:
                self.blacklist_recognizer = None
                self.blacklist_trained = False
        else:
            self.blacklist_recognizer = None
            self.blacklist_trained = False

    def is_blacklisted(self, roi):
        """判断一张人脸（灰度 200x200 ROI）是否命中黑名单，返回 (是否命中, 名称)。"""
        if not self.cfg.get("blacklist_enabled", True):
            return False, ""
        if not self.blacklist_trained or self.blacklist_recognizer is None:
            return False, ""
        try:
            lbl, conf = self.blacklist_recognizer.predict(roi)
            if conf <= float(self.cfg.get("blacklist_threshold", 60)):
                return True, self.blacklist_names.get(lbl, "黑名单")
        except Exception:
            pass
        return False, ""

    def add_to_blacklist(self, source_path, name=None):
        """把一张抓拍图加入黑名单。source_path 可为绝对路径或抓拍文件名。"""
        if not os.path.isabs(source_path):
            source_path = os.path.join(CAPTURE_DIR, source_path)
        if not os.path.isfile(source_path):
            return False, "图片文件不存在"
        try:
            img = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return False, "无法读取图片"
            h, w = img.shape[:2]
            if w > h * 1.6:
                crop = img[:, (w - h) // 2:(w + h) // 2]
            else:
                crop = img
            roi = cv2.resize(crop, (200, 200))
            base = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", (name or "画像").strip())[:20] or "画像"
            fname = "%s_%s.jpg" % (base, datetime.now().strftime("%Y%m%d_%H%M%S"))
            cv2.imwrite(os.path.join(BLACKLIST_DIR, fname), roi)
            self.train_blacklist()
            return True, fname
        except Exception as e:
            return False, str(e)

    def remove_from_blacklist(self, fname):
        """删除一个黑名单样本。"""
        path = os.path.join(BLACKLIST_DIR, os.path.basename(fname))
        if not os.path.isfile(path):
            return False, "文件不存在"
        try:
            os.remove(path)
            self.train_blacklist()
            return True, "已删除"
        except Exception as e:
            return False, str(e)

    def cluster_captures(self, threshold=180.0):
        """按人脸相似度把抓拍聚类：同一个人归到一组。

        策略：
          1) 已入库(档案)或已识别出姓名的抓拍作为"种子"，按档案/姓名归组；
          2) 未识别的抓拍用 LBPH 直方图卡方距离与已有组比对，距离小于阈值归入该组，
             否则新建"未知人物N"组；
          3) 组名优先采用档案名，保证同一档案 + 相似未识别脸合并到一组。
        """
        items = [i for i in self.list_captured_faces()
                 if os.path.isfile(os.path.join(CAPTURE_DIR, i.get("file", "")))]
        if not items:
            return []

        # 提取每个人脸的 LBPH 直方图特征
        feats = {}
        try:
            gray = [cv2.resize(cv2.imread(os.path.join(CAPTURE_DIR, i["file"]),
                                          cv2.IMREAD_GRAYSCALE), (200, 200)) for i in items]
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.train(gray, np.arange(len(items)))
            for k, h in enumerate(rec.getHistograms()):
                feats[k] = h.flatten().astype(np.float32)
        except Exception:
            feats = {}

        def dist(a, b):
            if a not in feats or b not in feats:
                return float("inf")
            return float(cv2.compareHist(feats[a], feats[b], cv2.HISTCMP_CHISQR))

        groups = []          # [{name, indexes:[...], seeds:[...]}]
        name_to_group = {}

        # 第一轮：有明确身份的作为种子建组
        for k, item in enumerate(items):
            person = item.get("enrolled") or ""
            if not person:
                label = item.get("label", "")
                if label and label not in ("?", "陌生人", ""):
                    person = label
            if person:
                # 去掉"识别:"前缀，让同档案合并
                person = person.replace("识别:", "").strip()
                if person not in name_to_group:
                    name_to_group[person] = len(groups)
                    groups.append({"name": person, "indexes": [k]})
                else:
                    groups[name_to_group[person]]["indexes"].append(k)

        # 第二轮：未识别抓拍按相似度归入最近的组
        unknown_names = {}
        for k, item in enumerate(items):
            if any(k in g["indexes"] for g in groups):
                continue
            best, best_d = None, float("inf")
            for gi, g in enumerate(groups):
                # 与该组所有成员比对，取最小距离
                d = min((dist(k, m) for m in g["indexes"]), default=float("inf"))
                if d < best_d:
                    best, best_d = gi, d
            if best is not None and best_d <= threshold:
                groups[best]["indexes"].append(k)
            else:
                # 未匹配到任何组：先看看能否归入其他"未知人物"组
                matched = None
                for uname, gi in unknown_names.items():
                    d = min((dist(k, m) for m in groups[gi]["indexes"]), default=float("inf"))
                    if d <= threshold:
                        matched = gi
                        break
                if matched is not None:
                    groups[matched]["indexes"].append(k)
                else:
                    uname = "未知人物%d" % (len(unknown_names) + 1)
                    unknown_names[uname] = len(groups)
                    groups.append({"name": uname, "indexes": [k]})

        result = []
        for g in groups:
            g["indexes"].sort()
            result.append({
                "archive": g["name"],   # 原始档案名，供追溯
                "count": len(g["indexes"]),
                "items": [items[k] for k in g["indexes"]],
            })
        # 按抓拍数量降序编号：抓拍最多的人为"人物1"，依次类推
        result.sort(key=lambda x: (-x["count"], x["archive"]))
        for i, r in enumerate(result, 1):
            r["person"] = "人物%d" % i
        return result

    def list_blacklist(self):
        items = []
        if os.path.isdir(BLACKLIST_DIR):
            for f in sorted(os.listdir(BLACKLIST_DIR)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    p = os.path.join(BLACKLIST_DIR, f)
                    items.append({
                        "file": f,
                        "name": os.path.splitext(f)[0],
                        "size": os.path.getsize(p),
                        "time": datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S"),
                    })
        return items

    def clean_blacklist_captures(self):
        """清理历史抓拍中命中黑名单的记录（图片 + jsonl 条目）。"""
        if not self.blacklist_trained:
            return 0, 0
        try:
            with open(self.capture_log, "r", encoding="utf-8") as fh:
                entries = [json.loads(l) for l in fh if l.strip()]
        except Exception:
            return 0, 0
        keep, removed = [], 0
        for entry in entries:
            p = os.path.join(CAPTURE_DIR, entry.get("file", ""))
            hit = False
            if os.path.isfile(p):
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    hit, _ = self.is_blacklisted(cv2.resize(img, (200, 200)))
            if hit:
                try:
                    if os.path.isfile(p):
                        os.remove(p)
                except Exception:
                    pass
                removed += 1
            else:
                keep.append(entry)
        try:
            with open(self.capture_log, "w", encoding="utf-8") as fh:
                for e in keep:
                    fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        except Exception:
            pass
        self.captured_count = len(keep)
        return len(keep), removed

    def add_face(self, name):
        with self.lock:
            frame = self.frame
        if frame is None:
            return False, "摄像头未就绪"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detect_faces(gray)
        if len(rects) == 0:
            return False, "未检测到人脸，请正对摄像头"
        x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
        crop = gray[y:y + h, x:x + w]
        safe = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", name.strip())[:30]
        if not safe:
            safe = "家人"
        pdir = os.path.join(FACE_DIR, safe)
        os.makedirs(pdir, exist_ok=True)
        cv2.imwrite(os.path.join(pdir, datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"), crop)
        self.train_faces()
        return True, "已添加人脸：%s（建议不同角度采集 3~5 次）" % safe

    def delete_face(self, name):
        pdir = os.path.join(FACE_DIR, name)
        if not os.path.isdir(pdir):
            return False, "人脸不存在"
        shutil.rmtree(pdir)
        self.cfg["face_deleted_count"] = int(self.cfg.get("face_deleted_count", 0)) + 1
        save_config(self.cfg)
        self.train_faces()
        return True, "已删除：%s" % name

    def list_faces(self):
        result = []
        if os.path.isdir(FACE_DIR):
            for person in sorted(os.listdir(FACE_DIR)):
                pdir = os.path.join(FACE_DIR, person)
                if os.path.isdir(pdir):
                    imgs = sorted(f for f in os.listdir(pdir)
                                  if f.lower().endswith((".jpg", ".png", ".jpeg")))
                    result.append({
                        "name": person,
                        "samples": len(imgs),
                        "thumb": ("/api/faces/sample?name=" + urllib.parse.quote(person)
                                  + "&file=" + urllib.parse.quote(imgs[0])) if imgs else "",
                    })
        return result

    def scan_false_faces(self):
        """扫描人脸库样本，返回疑似误检（未通过人脸+眼睛验证）的列表。

        样本图常被裁得很小，这里先放大到合适尺寸再用 detect_faces 验证：
        正面脸/眼镜脸应能通过，年画、柜门、手指、衣物纹理等通不过。
        """
        suspects = []
        if not os.path.isdir(FACE_DIR):
            return suspects
        for person in sorted(os.listdir(FACE_DIR)):
            pdir = os.path.join(FACE_DIR, person)
            if not os.path.isdir(pdir):
                continue
            for f in sorted(os.listdir(pdir)):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                path = os.path.join(pdir, f)
                img = cv2.imread(path)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape[:2]
                # 样本常是 60~80px 的小裁剪图，眼睛级联在这种分辨率下几乎检测不到，
                # 所以只用「正面脸级联能否检测到脸」作主判据，避免误伤真人样本。
                scale = max(1.0, 120.0 / max(h, w))
                g = cv2.resize(gray, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC) if scale > 1 else gray
                try:
                    faces = self.face_cascade.detectMultiScale(g, 1.08, 5, minSize=(50, 50))
                except Exception:
                    faces = []
                if len(faces) == 0:
                    suspects.append({"name": person, "file": f, "path": path})
        return suspects

    def delete_face_samples(self, items):
        """批量删除人脸样本：items = [(人员名, 文件名), ...]。返回 (删除数, 清空的人员列表)。"""
        removed = 0
        emptied = []
        groups = {}
        for name, f in items:
            groups.setdefault(name, []).append(f)
        for name, files in groups.items():
            pdir = os.path.join(FACE_DIR, name)
            if not os.path.isdir(pdir):
                continue
            for f in files:
                path = os.path.join(pdir, f)
                if os.path.isfile(path):
                    os.remove(path)
                    removed += 1
            if os.path.isdir(pdir) and not os.listdir(pdir):
                os.rmdir(pdir)
                emptied.append(name)
        self.train_faces()
        return removed, emptied

    # ---------- 状态 ----------
    def status(self):
        with self.lock:
            # 存储统计每秒被 GUI 调用，缓存 10 秒，避免反复 os.walk/stat 大目录
            cache = self._storage_cache
            if time.time() - cache["time"] >= 10:
                used = 0
                for _f, p in iter_video_files():
                    try:
                        used += os.path.getsize(p)
                    except OSError:
                        pass
                try:
                    free = shutil.disk_usage(get_rec_dir()).free
                except Exception:
                    free = 0
                cache.update({"time": time.time(), "used": used, "free": free})
            used, free = cache["used"], cache["free"]
            st = {
                "recording": self.recording,
                "writing": self.writer is not None,   # 是否真正有视频段在写盘
                "state_text": "录像中" if self.writer is not None else ("监测中" if self.recording else "待机"),
                "current_file": self.current_file or "—",
                "segment_duration": fmt_duration(time.time() - self.segment_start) if self.writer else "00:00:00",
                "segment_count": self.segment_count,
                "total_segments": self.total_segments,
                "used_mb": round(used / (1024 * 1024), 1),
                "free_gb": round(free / (1024 ** 3), 1),
                "record_dir": get_rec_dir(),
                "human_detected": self.human_detected,
                "motion_detected": self.motion_detected,
                "people_count": self.detected_people_count,
                "face_count": self.face_count,
                "captured_face_count": self.captured_count,
                "auto_enrolled_count": len([d for d in os.listdir(FACE_DIR)
                                            if _is_auto_face_name(d) and os.path.isdir(os.path.join(FACE_DIR, d))]),
                "known_count": self.known_count,
                "stranger_count": self.stranger_count,
                "known_names": list(dict.fromkeys(self.known_names)),
                "known_face_count": len(self.list_faces()),
                "deleted_face_count": int(self.cfg.get("face_deleted_count", 0)),
                "blacklist_hits": self.blacklist_hits,
                "blacklist_count": len(self.list_blacklist()),
                "sface_available": bool(getattr(self, "sface", None) and self.sface.available()),
                "sface_enabled": bool(getattr(self, "sface_enabled", True)),
                "named_face_count": len(self.sface.gallery_names()) if getattr(self, "sface", None) else 0,
                "camera_ok": bool(self.cap and self.cap.isOpened()),
                "camera_device_path": self.cfg.get("camera_device_path", ""),
                "camera_index": int(self.cfg.get("camera_index", 0) or 0),
                "camera_source": self.camera_source_label,
                "camera_reconnect_count": self.camera_reconnect_count,
                "suggested_camera_index": self.suggested_camera_index,
                "detector_error": self.detector_error,
                "config": {
                    "detect_human": self.cfg.get("detect_human", True),
                    "sensitivity": self.cfg.get("sensitivity", "standard"),
                    "min_people": self.cfg.get("min_people", 1),
                    "face_filter": self.cfg.get("face_filter", False),
                    "capture_faces_during_record": self.cfg.get("capture_faces_during_record", True),
                    "auto_enroll_captured": self.cfg.get("auto_enroll_captured", True),
                    "blacklist_enabled": self.cfg.get("blacklist_enabled", True),
                },
            }
            return st

    def get_display_jpeg(self):
        with self.lock:
            return self.jpeg

    def get_frame_copy(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def get_display_frame_copy(self):
        with self.lock:
            return None if self.display_frame is None else self.display_frame.copy()


def auto_migrate_captures_and_recordings():
    """启动时把根目录遗留的旧格式抓拍/录像元数据与视频归档到年月子目录并去掉年份。

    幂等：只处理根目录（非 YYYYMM 子目录）内文件名含 2026 的文件；
    程序在运行期间生成的新文件若仍是旧格式，重启后由本函数兜底迁移。
    """
    import shutil as _shutil

    def migrate_dir(root, is_video=False, json_field=None):
        try:
            names = os.listdir(root)
        except OSError:
            return 0
        count = 0
        for name in names:
            full = os.path.join(root, name)
            if not os.path.isfile(full):
                continue
            m = re.search(r"2026(\d{2})", name)
            if not m:
                continue
            ym = "2026" + m.group(1)
            newname = name.replace("2026", "")
            subdir = os.path.join(root, ym)
            dst = os.path.join(subdir, newname)
            if os.path.abspath(full) == os.path.abspath(dst):
                continue
            try:
                os.makedirs(subdir, exist_ok=True)
                # json 元数据同步改内部文件名字段
                if name.endswith(".json") and json_field:
                    try:
                        obj = json.load(open(full, encoding="utf-8"))
                        if obj.get(json_field):
                            obj[json_field] = obj[json_field].replace("2026", "")
                        with open(full, "w", encoding="utf-8") as fh:
                            json.dump(obj, fh, ensure_ascii=False)
                    except Exception:
                        pass
                if os.path.exists(dst):
                    os.remove(full)
                else:
                    _shutil.move(full, dst)
                count += 1
            except Exception:
                pass
        return count

    n1 = migrate_dir(CAPTURE_DIR, json_field="file")
    rec_root = get_rec_dir()
    n2 = migrate_dir(os.path.join(rec_root, ".meta"), json_field="file")
    # 录像视频：按文件名里的年份月份归档（如 REC_20261210_... → 202612/1210_...）
    try:
        for name in os.listdir(rec_root):
            full = os.path.join(rec_root, name)
            if not os.path.isfile(full) or not name.lower().endswith((".mp4", ".avi", ".mkv")):
                continue
            m = re.search(r"2026(\d{2})", name)
            if not m:
                continue
            ym = "2026" + m.group(1)
            subdir = os.path.join(rec_root, ym)
            os.makedirs(subdir, exist_ok=True)
            dst = os.path.join(subdir, name.replace("2026", ""))
            if os.path.exists(dst):
                os.remove(full)
            else:
                _shutil.move(full, dst)
            n2 += 1
    except Exception:
        pass
    if n1 or n2:
        print("[migrate] 归档抓拍 %d 个、录像/元数据 %d 个" % (n1, n2), flush=True)


def auto_migrate_event_prefix():
    """去掉事件抓拍图的 EVENT_ 前缀并同步 event_log.jsonl 引用。幂等。"""
    if not os.path.isdir(CAPTURE_DIR):
        return
    renamed = 0
    for root, _dirs, files in os.walk(CAPTURE_DIR):
        for name in files:
            if not name.startswith("EVENT_"):
                continue
            full = os.path.join(root, name)
            dst = os.path.join(root, name[len("EVENT_"):])
            try:
                if os.path.exists(dst):
                    os.remove(full)
                else:
                    os.replace(full, dst)
                renamed += 1
            except Exception:
                pass
    fixed = 0
    try:
        lines = []
        changed = False
        with open(EVENT_LOG, "r", encoding="utf-8") as fh:
            for line in fh:
                if "EVENT_" not in line:
                    lines.append(line)
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    lines.append(line)
                    continue
                img = obj.get("image", "")
                if "EVENT_" not in img:
                    lines.append(line)
                    continue
                # 旧格式 EVENT_20261210_xxx → 202612/1210_xxx（补齐年月目录）
                m = re.match(r"EVENT_2026(\d{2})(\d{2})_(.+)$", img)
                if m:
                    newimg = "2026%s/%s%s_%s" % (m.group(1), m.group(1), m.group(2), m.group(3))
                else:
                    newimg = img.replace("EVENT_", "")
                obj["image"] = newimg
                lines.append(json.dumps(obj, ensure_ascii=False) + "\n")
                changed = True
                fixed += 1
        if changed:
            with open(EVENT_LOG, "w", encoding="utf-8") as fh:
                fh.writelines(lines)
    except Exception:
        pass
    if renamed or fixed:
        print("[migrate] 去掉 EVENT_ 前缀：文件 %d 个、日志引用 %d 条" % (renamed, fixed), flush=True)


def auto_migrate_event_snapshots():
    """把历史事件/告警整帧快照从 face_captures 迁到 event_snapshots。幂等。

    只迁移 event_log.jsonl 引用、且文件名符合事件快照模式（MMDD_HHMMSS_mmm.jpg）的
    文件；人脸抓拍小图（带标签）由 face_log.jsonl 引用，不会被误迁。
    event_log 的 image 值保持相对路径不变——基准目录由 face_captures 改为
    event_snapshots 后，/api/events/snapshot 仍可按原值定位，故无需改日志。
    """
    if not os.path.isdir(CAPTURE_DIR) or not os.path.exists(EVENT_LOG):
        return
    # 事件快照文件名模式：MMDD_HHMMSS_mmm.jpg（人脸小图为 MMDD_HHMMSS_label_mmm.jpg）
    evt_pat = re.compile(r"^\d{4}_\d{6}_\d{3}\.jpg$")
    refs = set()
    try:
        with open(EVENT_LOG, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    img = str(json.loads(line).get("image", "") or "")
                except Exception:
                    continue
                if img and evt_pat.match(os.path.basename(img)):
                    refs.add(img)
    except Exception:
        return
    moved = 0
    cap_abs = os.path.abspath(CAPTURE_DIR)
    for rel in refs:
        src = os.path.normpath(os.path.join(CAPTURE_DIR, rel))
        # 只处理 face_captures 下的 jpg，防止越权路径
        if not (src.startswith(cap_abs + os.sep) and src.lower().endswith(".jpg")):
            continue
        if not os.path.isfile(src):
            continue
        dst = os.path.join(SNAPSHOT_DIR, os.path.normpath(rel).lstrip("/"))
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                os.remove(src)          # 目标已存在（此前迁移过），删除源
            else:
                os.replace(src, dst)    # 原子移动
            moved += 1
        except OSError:
            continue
    if moved:
        print("[migrate] 事件快照迁至 event_snapshots：文件 %d 个" % moved, flush=True)


auto_migrate_captures_and_recordings()
auto_migrate_event_prefix()
auto_migrate_event_snapshots()
cm = CameraManager(config)
cm.start()

# 是否为“桌面窗口版”进程：desktop_app.py 启动后会置为 True。
# 纯后端进程（start_web.sh / app.py）为 False，供 /api/gui_status 与快捷方式判断。
GUI_MODE = os.environ.get("CAMERA_GUI_MODE") == "1"

# 唤起窗口请求标志：第二次双击桌面图标时 POST /api/raise_window 置位，
# 桌面窗口的 QTimer 轮询到后把已运行窗口 showNormal + 激活。
RAISE_WINDOW_REQUESTED = False

app = Flask(__name__)


# ---------------- 页面与视频流 ----------------
@app.before_request
def _check_web_password():
    """固定口令保护：config.json 里设置 web_password 后，所有页面与接口需输入口令。

    浏览器会弹出原生登录框（用户名随意，填口令即可），手机端同样适用。
    """
    pwd = str(load_config().get("web_password", "") or "")
    if not pwd:
        return None
    # 本机回环地址豁免：桌面 GUI 内部通过 127.0.0.1 调用后端接口，
    # 若一并拦截会导致存储/录像/窗口唤起等功能失效。密码只约束局域网访问。
    if request.remote_addr in ("127.0.0.1", "::1"):
        return None
    auth = request.authorization
    if auth and auth.password == pwd:
        return None
    return Response("需要访问口令", 401,
                    {"WWW-Authenticate": 'Basic realm="Camera Console"'})


@app.route("/api/timeline")
def api_timeline():
    """某天的"有人时段"：由各录像段元数据合并得到（录像即有人）。"""
    return jsonify(compute_timeline(request.args.get("date")))


@app.route("/api/events")
def api_events():
    """某天的事件列表（人形/陌生人/黑名单/手动抓拍）。"""
    date = request.args.get("date")
    limit = request.args.get("limit", 500)
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 500
    return jsonify({"date": date or datetime.now().strftime("%Y-%m-%d"),
                    "events": load_events(date, limit)})


@app.route("/api/cameras")
def api_cameras():
    """列出可用 USB 摄像头与当前绑定设备。"""
    return jsonify({
        "current": {
            "device_path": cm.cfg.get("camera_device_path", ""),
            "index": int(cm.cfg.get("camera_index", 0) or 0),
            "source": cm.camera_source_label,
            "reconnect_count": cm.camera_reconnect_count,
        },
        "devices": list_camera_devices(),
    })


@app.route("/api/camera/select", methods=["POST"])
def api_camera_select():
    """运行时切换摄像头：{"device_path": "..."} 或 {"index": 0}。"""
    data = request.get_json(silent=True) or {}
    ok = cm.switch_camera(device_path=data.get("device_path"), index=data.get("index"))
    return jsonify({"ok": ok, "msg": "已切换摄像头" if ok else "无法打开所选摄像头",
                    "status": cm.status()})


# 场景模式功能已取消：不再提供一键切换预设的接口。
# 检测参数统一由设置中心各选项手动配置（config.json 中现有参数保持生效）。


@app.route("/")
def index():
    return render_template("index.html", ip=lan_ip(), port=8899,
                           default_dir=get_rec_dir())


@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            jpeg = cm.get_display_jpeg()
            if jpeg is None:
                time.sleep(0.1)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify(cm.status())


@app.route("/api/debug_preview")
def api_debug_preview():
    """诊断用：预览帧与原始帧是否在生产，便于定位 GUI 黑屏。"""
    with cm.lock:
        df = cm.display_frame
        fr = cm.frame
        return jsonify({
            "display_frame": None if df is None else list(df.shape),
            "raw_frame": None if fr is None else list(fr.shape),
            "camera_ok": cm.cap is not None and cm.cap.isOpened(),
            "running": cm.running,
            "thread_alive": cm.thread.is_alive() if cm.thread else False,
        })


@app.route("/api/gui_status")
def api_gui_status():
    """供桌面快捷方式判断：后端是否属于一个带 GUI 窗口的完整进程。"""
    return jsonify({"gui_mode": GUI_MODE})


@app.route("/api/raise_window", methods=["POST"])
def api_raise_window():
    """第二次双击桌面图标时调用：请求已运行的 GUI 窗口显示并激活。"""
    global RAISE_WINDOW_REQUESTED
    if not GUI_MODE:
        return jsonify({"ok": False, "reason": "no_gui"})
    RAISE_WINDOW_REQUESTED = True
    return jsonify({"ok": True})


def consume_raise_request():
    """GUI 轮询用：取出并清除唤起请求标志。"""
    global RAISE_WINDOW_REQUESTED
    if RAISE_WINDOW_REQUESTED:
        RAISE_WINDOW_REQUESTED = False
        return True
    return False


@app.route("/api/shutdown", methods=["POST"])
def api_shutdown():
    """优雅关闭纯后端进程：先停止录像/释放摄像头，再异步退出。
    仅对纯后端（非 GUI 模式）生效，避免误杀正在使用的桌面窗口程序。
    """
    global GUI_MODE
    if GUI_MODE:
        return jsonify({"ok": False, "msg": "GUI 进程不可通过此接口关闭"}), 400
    try:
        cm.stop()
    except Exception:
        pass
    # 延迟退出，先让响应返回给调用方
    def _exit():
        import time as _t
        _t.sleep(0.6)
        os._exit(0)
    threading.Thread(target=_exit, daemon=True).start()
    return jsonify({"ok": True, "msg": "后端正在关闭"})


@app.route("/api/start", methods=["POST"])
def api_start():
    cm.start_recording()
    return jsonify({"ok": True, "msg": "已开始录像"})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    cm.stop_recording()
    return jsonify({"ok": True, "msg": "已停止录像"})


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        for key in ("detect_human", "sensitivity", "min_people", "face_filter", "face_confidence",
                    "grace_seconds", "face_as_human", "capture_faces_during_record", "capture_interval",
                    "auto_enroll_captured", "auto_enroll_threshold", "overlay_face_label",
                    "roi_enabled", "roi_rect", "max_storage_mb", "pet_filter", "pet_max_ratio",
                    "min_free_gb", "cleanup_interval", "segment_max_seconds",
                    "capture_max_mb", "capture_keep_days",
                    "use_h264", "web_password",
                    "record_audio", "audio_device",
                    "low_light_boost", "low_light_threshold",
                    "notify_bark_key", "notify_webhook_url",
                    "schedule_enabled", "schedule_start", "schedule_end", "notify_enabled",
                    "notify_method", "notify_serverchan_key", "notify_dingtalk_token",
                    "notify_cooldown", "camera_indices", "camera_index",
                    "camera_device_path", "detect_every_frames",
                    "idle_detect_seconds", "detect_scale", "hog_stride",
                    "notify_include_snapshot", "notify_image_base_url",
                    "mark_outside_enabled", "work_start", "work_end",
                    "work_extra_holidays", "work_extra_workdays"):
            if key in data:
                cm.cfg[key] = data[key]
        # 切换摄像头时重新打开
        if "camera_index" in data or "camera_device_path" in data:
            try:
                if cm.cap:
                    cm.cap.release()
                cm.read_fail_count = 0
                cm.cap = cm.open_camera()
            except Exception:
                pass
        save_config(cm.cfg)
    return jsonify(cm.cfg)


@app.route("/api/recordings")
def api_recordings():
    items = []
    for f, path in iter_video_files():
        meta_path = find_meta_path(f + ".json")
        item = {
            "name": f,
            "time": datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S"),
            "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
            "duration": "—",
        }
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    m = json.load(fh)
                    item["duration"] = fmt_duration(m.get("duration", 0))
                    item["time"] = m.get("time", item["time"]) or m.get("start", item["time"])
            except Exception:
                pass
        item["off_work"] = is_off_worktime(item["time"])
        items.append(item)
    return jsonify(items)


@app.route("/api/recordings/<path:name>")
def api_video(name):
    path = find_video_path(name)
    if not path:
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True, as_attachment=False)


@app.route("/api/recordings/<path:name>/delete", methods=["POST"])
def api_delete_video(name):
    path = find_video_path(name)
    if path and os.path.isfile(path):
        os.remove(path)
    meta = find_meta_path(os.path.basename(name) + ".json")
    if meta and os.path.isfile(meta):
        os.remove(meta)
    return jsonify({"ok": True})


@app.route("/api/recordings/clear", methods=["POST"])
def api_clear_recordings():
    """删除当前录像目录下的全部录像（含元数据），只处理本程序生成的录像文件。"""
    removed = 0
    freed = 0
    for f, path in iter_video_files():
        # 只删本程序生成的录像（兼容新旧命名），避免误删用户放在目录里的其他视频
        if not is_app_recording(f):
            continue
        if os.path.isfile(path):
            try:
                freed += os.path.getsize(path)
                os.remove(path)
                removed += 1
            except OSError:
                pass
        meta = find_meta_path(f + ".json")
        if meta and os.path.isfile(meta):
            try:
                os.remove(meta)
            except OSError:
                pass
    return jsonify({"ok": True, "removed": removed,
                    "freed_mb": round(freed / (1024 * 1024), 2)})


@app.route("/api/faces")
def api_faces():
    return jsonify({"faces": cm.list_faces(), "deleted": int(cm.cfg.get("face_deleted_count", 0))})


@app.route("/api/faces/add", methods=["POST"])
def api_add_face():
    data = request.get_json(silent=True) or {}
    ok, msg = cm.add_face(data.get("name", ""))
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/faces/delete", methods=["POST"])
def api_delete_face():
    data = request.get_json(silent=True) or {}
    ok, msg = cm.delete_face(data.get("name", ""))
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/faces/sample")
def api_face_sample():
    name = os.path.basename(request.args.get("name", ""))
    fname = os.path.basename(request.args.get("file", ""))
    path = os.path.join(FACE_DIR, name, fname)
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/faces/samples")
def api_face_samples():
    name = os.path.basename(request.args.get("name", ""))
    pdir = os.path.join(FACE_DIR, name)
    if not os.path.isdir(pdir):
        return jsonify([])
    items = []
    for f in sorted(os.listdir(pdir)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            items.append({
                "file": f,
                "url": "/api/faces/sample?name=" + urllib.parse.quote(name)
                       + "&file=" + urllib.parse.quote(f),
            })
    return jsonify(items)


@app.route("/api/faces/sample/delete", methods=["POST"])
def api_delete_face_sample():
    data = request.get_json(silent=True) or {}
    name = os.path.basename(data.get("name", ""))
    fname = os.path.basename(data.get("file", ""))
    path = os.path.join(FACE_DIR, name, fname)
    if os.path.isfile(path):
        os.remove(path)
    pdir = os.path.join(FACE_DIR, name)
    if os.path.isdir(pdir) and not os.listdir(pdir):
        os.rmdir(pdir)
    cm.train_faces()
    return jsonify({"ok": True, "msg": "已删除该样本"})


@app.route("/api/faces/rename", methods=["POST"])
def api_rename_face():
    data = request.get_json(silent=True) or {}
    old = os.path.basename((data.get("old") or "").strip())
    new_raw = (data.get("new") or "").strip()
    new = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", new_raw)[:30]
    if not old or not new:
        return jsonify({"ok": False, "msg": "姓名不能为空"})
    if old == new:
        return jsonify({"ok": True, "msg": "姓名未变化"})
    src, dst = os.path.join(FACE_DIR, old), os.path.join(FACE_DIR, new)
    if not os.path.isdir(src):
        return jsonify({"ok": False, "msg": "原档案不存在"})
    if os.path.exists(dst):
        return jsonify({"ok": False, "msg": "新姓名已存在，请勿重复"})
    try:
        os.rename(src, dst)
        # 同步更新抓拍记录中的入库档案名
        if os.path.exists(cm.capture_log):
            with open(cm.capture_log, "r", encoding="utf-8") as fh:
                lines = [json.loads(l) for l in fh if l.strip()]
            changed = False
            for entry in lines:
                if entry.get("enrolled") == old:
                    entry["enrolled"] = new
                    changed = True
            if changed:
                with open(cm.capture_log, "w", encoding="utf-8") as fh:
                    for e in lines:
                        fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        cm.train_faces()
        if getattr(cm, "sface", None):
            cm.sface.refresh_gallery()  # 精确识别图库立即生效
        return jsonify({"ok": True, "msg": "已将「%s」重命名为「%s」" % (old, new)})
    except Exception as e:
        return jsonify({"ok": False, "msg": "重命名失败：%s" % e})


@app.route("/api/sface/status")
def api_sface_status():
    """精确人脸识别引擎状态（模型是否就绪、图库姓名数等）。"""
    if not getattr(cm, "sface", None):
        return jsonify({"available": False, "reason": "引擎模块未加载", "gallery_names": []})
    return jsonify(cm.sface.status())


@app.route("/api/sface/cluster")
def api_sface_cluster():
    """从抓拍图按人脸聚类分组（免摆拍），供用户查看后命名。

    可选参数 days：只聚类最近 N 天的抓拍图（默认 0=全部）。
    """
    if not getattr(cm, "sface", None) or not cm.sface.available():
        return jsonify({"ok": False, "msg": "精确识别模型未就绪，请先运行 get_face_models.py", "groups": []})
    try:
        days = int(request.args.get("days", 0))
        cutoff = time.time() - days * 86400 if days > 0 else 0
        paths = []
        for root, _, files in os.walk(CAPTURE_DIR):
            for f in files:
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                p = os.path.join(root, f)
                try:
                    if os.path.getmtime(p) >= cutoff:
                        paths.append(p)
                except OSError:
                    pass
        paths.sort(key=lambda p: os.path.getmtime(p))
        res = cm.sface.cluster_captures(paths)
        # 绝对路径转相对，便于前端调用 /api/faces/captured/<path>
        for g in res["groups"]:
            g["files"] = [os.path.relpath(f, CAPTURE_DIR).replace(os.sep, "/") for f in g["files"]]
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "msg": "聚类失败：%s" % e, "groups": []})


@app.route("/api/sface/name", methods=["POST"])
def api_sface_name():
    """把一批抓拍图复制到 faces/<姓名>/ 完成命名（免摆拍入库）。

    body: {"name": "张三", "files": ["YYYYMM/xxx.jpg", ...]}
    """
    data = request.get_json(silent=True) or {}
    name_raw = (data.get("name") or "").strip()
    name = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", name_raw)[:30]
    files = data.get("files") or []
    if not name or not files:
        return jsonify({"ok": False, "msg": "姓名和图片不能为空"})
    if not sface_engine.is_semantic_name(name):
        return jsonify({"ok": False, "msg": "姓名不能是纯时间戳格式"})
    dest = os.path.join(FACE_DIR, name)
    try:
        os.makedirs(dest, exist_ok=True)
        saved = 0
        for rel in files:
            rel = os.path.normpath(str(rel)).lstrip("/")
            if rel.startswith("..") or os.path.isabs(rel):
                continue
            src = os.path.join(CAPTURE_DIR, rel)
            if not os.path.isfile(src):
                continue
            ext = os.path.splitext(src)[1] or ".jpg"
            dst = os.path.join(dest, "%s_%03d%s" % (name, saved, ext))
            shutil.copy2(src, dst)
            saved += 1
        if saved == 0:
            return jsonify({"ok": False, "msg": "没有可入库的图片"})
        cm.train_faces()
        if getattr(cm, "sface", None):
            cm.sface.refresh_gallery()
        return jsonify({"ok": True, "msg": "已将 %d 张「%s」样本入库" % (saved, name), "saved": saved})
    except Exception as e:
        return jsonify({"ok": False, "msg": "入库失败：%s" % e})


@app.route("/api/faces/captured")
def api_captured_faces():
    return jsonify(cm.list_captured_faces())


@app.route("/api/faces/captured/<path:name>")
def api_captured_image(name):
    # 支持 YYYYMM/文件名 的两级路径；规范化防止越权读取目录外文件
    rel = os.path.normpath(name).lstrip("/")
    if rel.startswith("..") or os.path.isabs(rel):
        abort(404)
    path = os.path.join(CAPTURE_DIR, rel)
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/events/snapshot/<path:name>")
def api_event_snapshot(name):
    """事件/告警整帧快照（event_snapshots/），与人脸抓拍目录分离。"""
    rel = os.path.normpath(name).lstrip("/")
    if rel.startswith("..") or os.path.isabs(rel):
        abort(404)
    path = os.path.join(SNAPSHOT_DIR, rel)
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/faces/capture", methods=["POST"])
def api_capture_now():
    """手动抓拍当前画面中的人脸信息。"""
    frame = cm.get_frame_copy()
    if frame is None:
        return jsonify({"ok": False, "msg": "摄像头未就绪"})
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = cm.detect_faces(gray)
    faces = []
    for (x, y, w, h) in rects:
        label = "陌生人"
        if cm.face_trained and cm.face_recognizer is not None:
            roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
            try:
                lbl, conf = cm.face_recognizer.predict(roi)
                if conf <= float(cm.cfg.get("face_confidence", 80)):
                    label = cm.face_label_names.get(lbl, "家人")
            except Exception:
                pass
        faces.append((int(x), int(y), int(w), int(h), label))
    if not faces:
        return jsonify({"ok": False, "msg": "当前画面未检测到人脸"})
    n = cm.capture_faces(faces, frame, force=True)
    return jsonify({"ok": n > 0, "msg": "已抓拍 %d 张人脸信息" % n})


@app.route("/api/faces/enroll-all", methods=["POST"])
def api_enroll_all_captured():
    """把历史抓拍中尚未入库的人脸批量入库。"""
    lines = []
    if os.path.exists(cm.capture_log):
        try:
            with open(cm.capture_log, "r", encoding="utf-8") as fh:
                lines = [json.loads(l) for l in fh if l.strip()]
        except Exception:
            lines = []
    updated = 0
    for entry in lines:
        if entry.get("enrolled"):
            continue
        rel = os.path.normpath(entry.get("file", "")).lstrip("/")
        path = os.path.join(CAPTURE_DIR, rel)
        if not os.path.isfile(path):
            continue
        crop = cv2.imread(path)
        if crop is None:
            continue
        name = cm._auto_enroll(crop, datetime.now())
        if name:
            entry["enrolled"] = name
            updated += 1
            if updated % 5 == 0:
                cm.train_faces()
    if updated:
        with open(cm.capture_log, "w", encoding="utf-8") as fh:
            for e in lines:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        cm.train_faces()
    return jsonify({"ok": True, "msg": "已入库 %d 条历史抓拍" % updated})


@app.route("/api/faces/enroll", methods=["POST"])
def api_enroll_captured():
    """把某条抓拍记录手动入库到指定姓名下。"""
    data = request.get_json(silent=True) or {}
    fname = os.path.normpath(str(data.get("file", ""))).lstrip("/")
    if fname.startswith("..") or os.path.isabs(fname):
        return jsonify({"ok": False, "msg": "抓拍图片不存在"})
    name = (data.get("name") or "").strip()
    src = os.path.join(CAPTURE_DIR, fname)
    if not os.path.isfile(src):
        return jsonify({"ok": False, "msg": "抓拍图片不存在"})
    if not name:
        return jsonify({"ok": False, "msg": "请输入入库姓名"})
    safe = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", name)[:30]
    pdir = os.path.join(FACE_DIR, safe)
    os.makedirs(pdir, exist_ok=True)
    dst = os.path.join(pdir, "enroll_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg")
    try:
        shutil.copy2(src, dst)
        cm.train_faces()
        return jsonify({"ok": True, "msg": "已入库到「%s」" % safe})
    except Exception as e:
        return jsonify({"ok": False, "msg": "入库失败：%s" % e})


@app.route("/api/open-dir", methods=["POST"])
def api_open_dir():
    """调用系统文件管理器打开录像目录（路径固定，避免任意路径访问）。"""
    data = request.get_json(silent=True) or {}
    target = data.get("which", "recordings")
    if target == "captures":
        path = CAPTURE_DIR
    elif target == "snapshots":
        path = SNAPSHOT_DIR
    else:
        path = get_rec_dir()
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
    for cmd in (["dde-file-manager", path], ["xdg-open", path]):
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return jsonify({"ok": True, "msg": "已打开目录：" + path})
        except Exception:
            continue
    return jsonify({"ok": False, "msg": "无法启动文件管理器，请手动打开：" + path})


@app.route("/api/snapshot")
def api_snapshot():
    frame = cm.get_frame_copy()
    if frame is None:
        abort(404)
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        abort(500)
    return Response(buf.tobytes(), mimetype="image/jpeg")


# ---------------- 扩展功能 API ----------------
@app.route("/api/notify/test", methods=["POST"])
def api_notify_test():
    """发送一条测试通知，验证通知配置是否正确。"""
    ok = cm.send_notification("摄像头测试通知", "这是一条来自摄像头录像控制台的测试消息。")
    return jsonify({"ok": ok, "msg": "测试通知已发送" if ok else "发送失败或未启用（请检查配置/密钥）"})


@app.route("/api/notify/log")
def api_notify_log():
    return jsonify(list(reversed(cm.notify_log)))


@app.route("/api/storage/dir", methods=["POST"])
def api_set_rec_dir():
    """切换录像存储位置（供网页端调用；桌面设置直接改同一份配置）。"""
    data = request.get_json(silent=True) or {}
    ok, msg = set_rec_dir(data.get("path", ""))
    return jsonify({"ok": ok, "msg": msg, "record_dir": cm.cfg.get("record_dir")})


@app.route("/api/storage")
def api_storage():
    total = 0
    videos = []
    for f, p in iter_video_files():
        try:
            sz = os.path.getsize(p)
            total += sz
            videos.append({"name": f, "size_mb": round(sz / (1024 * 1024), 2),
                           "time": datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S")})
        except OSError:
            pass
    videos.sort(key=lambda v: v["time"], reverse=True)
    return jsonify({"total_mb": round(total / (1024 * 1024), 1),
                    "limit_mb": cm.cfg.get("max_storage_mb", 5120),
                    "count": len(videos), "videos": videos})


@app.route("/api/storage/cleanup", methods=["POST"])
def api_storage_cleanup():
    n = cm.cleanup_storage()
    return jsonify({"ok": True, "msg": "已清理 %d 个旧录像" % n})


@app.route("/api/schedule/status")
def api_schedule_status():
    return jsonify({"enabled": cm.cfg.get("schedule_enabled", False),
                    "active": cm._in_schedule(),
                    "start": cm.cfg.get("schedule_start", "22:00"),
                    "end": cm.cfg.get("schedule_end", "06:00")})


@app.route("/api/cameras/legacy")
def api_cameras_legacy():
    """旧版按索引探测接口（保留兼容）；新界面请用 /api/cameras。"""
    found = []
    current_idx = int(cm.cfg.get("camera_index", 0))
    for idx in range(5):
        # 摄像头被主程序占用时无法重复打开，直接标记为占用
        if cm.cap is not None and cm.cap.isOpened() and idx == current_idx:
            found.append({"index": idx, "ok": True, "in_use": True,
                          "width": int(cm.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          "height": int(cm.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, frame = cap.read()
            found.append({"index": idx, "ok": ok, "in_use": False,
                          "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
            cap.release()
    return jsonify(found)


@app.route("/api/captures/grouped")
def api_captures_grouped():
    """按人脸相似度聚类返回抓拍记录：同一个人归到一组。"""
    return jsonify(cm.cluster_captures())


# ---------- 功能11：人脸黑名单 API ----------
@app.route("/api/blacklist")
def api_blacklist_list():
    return jsonify({
        "enabled": bool(config.get("blacklist_enabled", True)),
        "threshold": config.get("blacklist_threshold", 60),
        "trained": cm.blacklist_trained,
        "hits": cm.blacklist_hits,
        "items": cm.list_blacklist(),
    })


@app.route("/api/blacklist/add", methods=["POST"])
def api_blacklist_add():
    data = request.get_json(silent=True) or {}
    ok, msg = cm.add_to_blacklist(data.get("file", ""), data.get("name", ""))
    return jsonify({"ok": ok, "msg": msg, "items": cm.list_blacklist()})


@app.route("/api/blacklist/delete", methods=["POST"])
def api_blacklist_delete():
    data = request.get_json(silent=True) or {}
    ok, msg = cm.remove_from_blacklist(data.get("file", ""))
    return jsonify({"ok": ok, "msg": msg, "items": cm.list_blacklist()})


@app.route("/api/blacklist/clean", methods=["POST"])
def api_blacklist_clean():
    keep, removed = cm.clean_blacklist_captures()
    return jsonify({"ok": True, "kept": keep, "removed": removed,
                    "captures": cm.list_captured_faces()})


@app.route("/api/blacklist/image/<path:fname>")
def api_blacklist_image(fname):
    path = os.path.join(BLACKLIST_DIR, os.path.basename(fname))
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


if __name__ == "__main__":
    print("摄像头录像控制台已启动: http://0.0.0.0:8899")
    print("手机访问: http://%s:8899" % lan_ip())
    app.run(host="0.0.0.0", port=8899, threaded=True, use_reloader=False)
