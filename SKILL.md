---
name: usb-camera-recorder
description: Local USB camera recorder with human/pet detection, face recognition and a native PyQt5 desktop console. Trigger when the user wants to record a local USB webcam, detect when a person appears ("only record when someone is present"), recognize family/strangers/blacklist faces offline, build a face gallery from captured photos, mark recordings inside/outside work hours, view a 24h activity timeline, or archive clips/snapshots by month. Runs fully offline on CPU (OpenCV + PyQt5 + Flask), no cloud, no account.
---

# USB 摄像头录像控制台（本地离线）

基于本地 USB 摄像头的录像与人形/人脸识别程序，主界面为原生桌面窗口（PyQt5），
同时附带一个局域网 Web 服务便于手机访问。全部计算在本机 CPU 完成，无云端、无账号。

## 依赖

Python 3.8+，以及：

```bash
pip install -r requirements.txt
# 即：opencv-python numpy PyQt5 flask
```

Linux 下还需要 `ffmpeg`（H.264 编码）与 `v4l-utils`（可选，用于列设备）：

```bash
sudo apt install ffmpeg v4l-utils
```

## 快速开始

```bash
./start.sh                 # 启动原生桌面窗口（推荐）
./start.sh --record        # 启动即开始录像（适合开机自启）
./start.sh --minimized     # 启动即最小化到任务栏
./start_web.sh             # 只启动 Web 服务，不要桌面窗口
```

启动后桌面窗口会显示局域网地址，同一 WiFi 下用手机访问 `http://<本机IP>:8899`。
程序带单实例保护与残留服务自愈（8899 端口被后台进程占用时会自动清理）。

## 精确人脸识别（可选，模型需先下载）

程序同时支持两套识别：

- **LBPH**（OpenCV 自带，开箱即用）：自动把抓拍到的相似脸归入时间戳档案，识别结果显示「家人」。
- **SFace**（YuNet 检测 + SFace 128 维向量 + 余弦相似度，更精确，可识别真实姓名）：
  首次使用需下载两个 OpenCV Zoo ONNX 模型：

```bash
python3 get_face_models.py
```

模型放到 `models/` 下（YuNet 约 228KB，SFace 约 37MB，脚本带 SHA256 校验）。
模型缺失时程序自动降级到 LBPH，不影响录像主流程。

**给来人起真实姓名**（二选一）：
1. 设置中心 →「人脸识别库管理」→「智能聚类命名…」，把抓拍图分组后输入姓名；
2. 或把 `faces/` 下的时间戳档案目录重命名为真实姓名（如「张三」），SFace 图库按 mtime 自动重载，无需重启。

命名后，录像叠加标签与告警里会显示真实姓名。SFace 相似度阈值默认 `0.42`（实测调优值），
可在设置中心「检测与画面」中调整。

## 主要功能

| 功能 | 说明 |
|---|---|
| 人形触发录像 | 仅检测到人且画面在移动时写盘；目标离开后自动切段，避免空录像；可设灵敏度、触发人数、宠物过滤 |
| 侦测区域网格点选 | 设置中心里把画面切格子，点选忽略区域（不参与检测、不写入录像） |
| 录像中抓拍人脸 | 自动抓拍人脸小图到 `face_captures/YYYYMM/`，可自动入库、手动入库、按姓名归档 |
| 人脸识别与黑名单 | LBPH + SFace 双引擎；画像/壁画等误检可加入黑名单，不再抓拍 |
| 今日活动时间轴 | 24 小时横条：浅黄=工作时段、深灰=时段外、红色=有人活动、底部彩条=事件；点色块播放对应录像并 seek 到该时刻；选中录像反向高亮所属时段 |
| 工作时间段标注 | 工作日 08:00–16:30 为工作时段（浅黄），周末/法定节假日/时间窗外为时段外（深灰）；仅着色标注，不影响录像 |
| 按月归档 | 录像存 `recordings/YYYYMM/`、人脸抓拍存 `face_captures/YYYYMM/`、事件快照存 `event_snapshots/YYYYMM/`；文件名含时间戳，自动去旧前缀 |
| 磁盘容量保护 | 按总容量/保留天数/剩余空间自动清理旧录像与抓拍 |
| 多摄像头 | 支持多设备索引与稳定设备路径（`/dev/v4l/by-id/...`）切换 |
| 事件通知 | Server 酱 / DingTalk / Bark / Webhook，告警可带事件整帧快照 |
| 窗口记忆 | 记住关闭前的位置与大小（含最大化状态），重启恢复；越界自动拉回屏幕内 |

## 目录结构

```
.
├── SKILL.md            # 本文件
├── app.py              # 后端：摄像头采集、检测、录像、人脸识别、归档、Flask API
├── desktop_app.py      # 原生桌面窗口（PyQt5）：预览、录像列表、时间轴、设置中心
├── sface_engine.py     # SFace 精确识别引擎（YuNet + SFace，优雅降级）
├── get_face_models.py  # 带 SHA256 校验的 ONNX 模型下载脚本
├── start.sh            # 桌面窗口启动脚本（含残留服务自愈、日志轮转）
├── start_web.sh        # 仅 Web 服务启动
├── config.json         # 运行配置（首次启动自动生成默认值）
├── requirements.txt    # Python 依赖
├── models/             # YuNet / SFace ONNX 模型（运行 get_face_models.py 生成）
├── static/ templates/  # Web 端静态资源
├── windows_build/      # Windows 打包脚本与说明
└── README.md 安装说明.md
```

运行后会自动生成数据目录（均按月归档）：`recordings/`、`face_captures/`、
`event_snapshots/`、`faces/`（人脸库，子目录名=姓名）、`blacklist/`。

## 主要 API（局域网 Web 服务，端口 8899）

- `GET /api/status`：运行状态、最新识别结果、磁盘占用
- `GET /api/recordings`：录像列表（含 `off_work` 工作时段标注）
- `GET /api/config` / `POST /api/config`：读写配置
- `GET /api/faces/captured/<path:name>`：人脸抓拍小图
- `GET /api/events/snapshot/<path:name>`：事件整帧快照
- `GET /api/sface/status` / `GET /api/sface/cluster` / `POST /api/sface/name`：SFace 引擎状态、抓拍图聚类、批量命名

## Settings 说明

所有可调项集中在桌面窗口「⚙ 设置中心」：摄像头设备、检测与识别选项、检测与画面
（识别阈值、SFace 开关与相似度阈值、网格点选）、存储管理、定时布防、工作时间段标注、
告警通知、Web 口令、人脸识别库管理。修改后点「保存设置」生效。
