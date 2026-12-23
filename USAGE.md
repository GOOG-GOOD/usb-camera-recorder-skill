# USB Camera Recorder Console · User Guide

> Fully offline: all processing runs on your local CPU. No cloud, no account, no footage is ever uploaded.
> 中文版见 [使用说明.md](使用说明.md).

A local USB camera recorder with human / face detection. The main interface is a **native desktop window** (PyQt5), with a companion LAN web service so you can also view from a phone on the same Wi-Fi.

---

## 1. Installation

Requires Python 3.8+. On Linux you also need `ffmpeg` (H.264 encoding) and optionally `v4l-utils` (to list devices).

```bash
pip install -r requirements.txt          # opencv-python numpy PyQt5 flask
sudo apt install ffmpeg v4l-utils        # Linux only
```

---

## 2. Launch

```bash
./start.sh                 # Launch the native desktop window (recommended)
./start.sh --record        # Start recording immediately (good for autostart)
./start.sh --minimized     # Start minimized to the taskbar
./start_web.sh             # Web service only, no desktop window
./tunnel.sh                # Remote access (tries Cloudflare Tunnel / frp / Tailscale)
```

The desktop window shows the LAN address; on the same Wi-Fi, open `http://<your-IP>:8899` on your phone. The app has single-instance protection and self-healing for stale services (it clears a leftover process holding port 8899), and remembers its window position and size across restarts.

---

## 3. Accurate Face Recognition (Optional)

Two recognition engines are built in:

| Engine | Notes |
|---|---|
| **LBPH** (bundled with OpenCV) | Works out of the box; groups similar faces into timestamped profiles, displays "家人" (family) |
| **SFace** (YuNet detection + 128-D vector + cosine similarity) | More accurate, can recognize real names; models must be downloaded on first use |

Download the models (with SHA256 verification; YuNet ~228 KB, SFace ~37 MB):

```bash
python3 get_face_models.py
```

Models go in `models/`. **If the models are missing, the app gracefully falls back to LBPH — recording is never affected.**

### Give a person a real name (either method)

1. Settings → "人脸识别库管理" (Face Library) → "智能聚类命名…" (Smart Cluster & Name): group captured faces, then type a name for each group;
2. Or rename a timestamped folder under `faces/` to a real name (e.g. `张三`). The SFace gallery auto-reloads by file mtime — no restart needed.

Once named, real names appear in the recording overlay and alerts. The SFace similarity threshold defaults to `0.42` (tuned on real data) and can be adjusted in Settings → "检测与画面" (Detection & Display).

---

## 4. Features

| Feature | Description |
|---|---|
| Human-triggered recording | Writes only when a person is detected and the frame is moving; auto-splits when the person leaves to avoid empty clips. Configurable sensitivity, minimum people count, and pet filter |
| Detection grid mask | Settings lets you divide the frame into cells and click to ignore areas (excluded from detection and never written to recordings) |
| In-recording face capture | Automatically saves face crops to `face_captures/YYYYMM/`; supports auto-enroll, manual enroll, and naming |
| Face recognition & blacklist | Dual LBPH + SFace engines; false positives (paintings, wall art) can be blacklisted so they are no longer captured |
| Today's activity timeline | 24-hour bar: light yellow = work hours, dark gray = off-hours, red = people present, bottom color strips = events. Click a block to play the matching clip at that moment; selecting a clip highlights its time span |
| Work-hours marking | Weekdays 08:00–16:30 = work hours (light yellow); weekends / public holidays / outside the window = off-hours (dark gray). Includes the 2026 China public holiday & makeup-workday calendar. Color marking only — does not affect recording |
| Monthly archiving | Recordings in `recordings/YYYYMM/`, face captures in `face_captures/YYYYMM/`, event snapshots in `event_snapshots/YYYYMM/`; timestamped filenames, legacy prefixes removed automatically |
| Disk protection | Automatically cleans old recordings and captures by total size / retention days / free space |
| Multiple cameras | Supports device index selection and stable `/dev/v4l/by-id/` path binding; auto-reconnects a frozen device |
| Event notifications | Server酱 / DingTalk / Bark / generic Webhook; alerts can include full-frame event snapshots |
| Window memory | Remembers position, size, and maximized state; restores on launch and pulls back on-screen if off-screen |

---

## 5. Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl + B` | Add the selected face to the blacklist (active on the current sub-tab in the Face Library) |
| `Ctrl + Shift + Delete` | Delete all recordings (confirmation dialog, defaults to "No"; ⚠️ irreversible — back up important clips first) |

---

## 6. Settings Center

All options live in the desktop window's "⚙ 设置中心" (Settings Center). Click "保存设置" (Save Settings) to apply:

- **摄像头 (Camera)**: device selection, stable-path binding, rescan
- **检测与识别选项 (Detection & Recognition)**: human-only recording, sensitivity, trigger count, strangers-only, capture faces, auto-enroll
- **检测与画面 (Detection & Display)**: recognition thresholds, SFace toggle & similarity threshold, detection grid mask
- **存储管理 (Storage)**: recording directory, capture quota/days, disk limit, auto cleanup
- **定时布防 (Schedule)**, **工作时间段标注 (Work-hours marking)**, **告警通知 (Alerts)**, **Web 口令 (Web password)**
- **人脸识别库管理 (Face Library)**: view / rename / delete people, capture current frame, smart cluster & name, clean false positives

---

## 7. Directory Structure

```
.
├── SKILL.md                 # Skill manifest
├── 使用说明.md / USAGE.md   # This guide (Chinese / English)
├── app.py                   # Backend: capture, detection, recording, recognition, archiving, Flask API
├── desktop_app.py           # Native desktop window (PyQt5)
├── sface_engine.py          # SFace accurate recognition engine
├── get_face_models.py       # ONNX model downloader
├── start.sh / start_web.sh / tunnel.sh
├── config.json              # Runtime config (defaults generated on first launch)
├── requirements.txt         # Python dependencies
├── models/                  # YuNet / SFace ONNX models (generated by the downloader)
├── static/ templates/       # Web assets
└── windows_build/           # Windows packaging scripts & docs
```

Data directories are created automatically at runtime (all archived by month): `recordings/`, `face_captures/`, `event_snapshots/`, `faces/` (gallery, subfolder name = person's name), `blacklist/`.

---

## 8. Main API (LAN Web Service, Port 8899)

- `GET /api/status`: running state, latest recognition result, disk usage
- `GET /api/recordings`: recording list (includes `off_work` work-hours marking)
- `GET /api/config` / `POST /api/config`: read / write config
- `GET /api/faces/captured/<path:name>`: face capture thumbnails
- `GET /api/events/snapshot/<path:name>`: full-frame event snapshots
- `GET /api/sface/status` / `GET /api/sface/cluster` / `POST /api/sface/name`: SFace status, capture clustering, batch naming

---

## 9. FAQ

**Q: Camera won't open / black screen?**
Make sure no other app (WeChat, QQ, etc.) is using it. In Settings → Camera, rescan and pick the right device index. On Linux, confirm your user is in the camera group and log out / back in once.

**Q: Recognition shows a timestamp instead of a name?**
That's an LBPH auto-generated timestamped profile. Rename it or use Smart Cluster & Name as described in Section 3, and SFace will show the real name.

**Q: SFace isn't active?**
Run `python3 get_face_models.py` first. Without models it falls back to LBPH, and recording is unaffected.

**Q: Where are the recordings?**
By default in `recordings/YYYYMM/` under the project directory. Change the location in Settings → Storage.
