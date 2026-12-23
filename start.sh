#!/bin/bash
# 启动摄像头录像控制台（原生桌面窗口）；参数透传给 desktop_app.py（如 --record 启动即录像）
cd "$(dirname "$0")" || exit 1
# restart.log 日志轮转：超过 512KB 时滚动备份（保留 .1/.2 两份）并原地清空。
# 用截断而非改名，避免外部 shell 重定向的文件描述符继续写进旧 inode。
LOG=restart.log
if [ -f "$LOG" ]; then
    size=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
    if [ "$size" -gt 524288 ]; then
        cp -f "$LOG.1" "$LOG.2" 2>/dev/null || true
        cp -f "$LOG" "$LOG.1" 2>/dev/null || true
        : > "$LOG"
    fi
fi
export OPENCV_LOG_LEVEL=ERROR
# 选择 Python：优先项目自带 venv，其次当前用户的 camera_recorder venv，最后系统 python3。
# 依赖：PyQt5、opencv-python、numpy、flask（可用 pip install -r requirements.txt 安装）。
if [ -x "venv/bin/python" ]; then
    PY="venv/bin/python"
elif [ -x "$HOME/.workbuddy/binaries/python/envs/camera_recorder/bin/python" ]; then
    PY="$HOME/.workbuddy/binaries/python/envs/camera_recorder/bin/python"
else
    PY=$(command -v python3)
fi

# 若 8899 已被占用：
#  - 若是带窗口的完整程序（gui_mode=true），不处理，交给程序自身提示“已在运行”；
#  - 若是后台纯后端（如 start_web.sh 启动的 app.py），先结束它，释放端口与摄像头，
#    否则 desktop_app.py 会因端口占用而弹“已在运行”退出，导致桌面快捷方式打不开窗口。
api() { curl --noproxy '*' -sS --max-time 2 "$@" 2>/dev/null; }

if api http://127.0.0.1:8899/api/status >/dev/null; then
    gui_mode=$(api http://127.0.0.1:8899/api/gui_status | grep -o '"gui_mode"[[:space:]]*:[[:space:]]*true' | head -n1)
    if [ -z "$gui_mode" ]; then
        echo "正在关闭后台摄像头服务，以便打开桌面窗口…"
        # 优先走新版的优雅关闭接口；旧版没有该接口则忽略
        api -X POST -H 'Content-Type: application/json' -d '{}' \
            http://127.0.0.1:8899/api/shutdown >/dev/null || true
        for i in $(seq 1 20); do
            api http://127.0.0.1:8899/api/status >/dev/null || break
            sleep 0.25
        done
        # 仍未退出（旧版后端），结束占用 8899 的进程
        if api http://127.0.0.1:8899/api/status >/dev/null; then
            fuser -k 8899/tcp >/dev/null 2>&1 || true
            for i in $(seq 1 20); do
                api http://127.0.0.1:8899/api/status >/dev/null || break
                sleep 0.25
            done
        fi
    else
        # GUI 模式自愈：gui_mode=true 但实际没有窗口（上次异常退出残留），
        # 直接结束占用 8899 的进程，否则新实例会被单实例保护挡掉，表现为“打不开”。
        if command -v xdotool >/dev/null 2>&1 && ! xdotool search --name "摄像头录像控制台" >/dev/null 2>&1; then
            echo "检测到残留的摄像头服务（无窗口），正在清理…"
            fuser -k 8899/tcp >/dev/null 2>&1 || true
            # 兜底：按命令行精确匹配残留的 GUI 进程（[c] 写法避免匹配到本脚本自身）
            pkill -9 -f '[c]amera_recorder/bin/python.*[d]esktop_app.py' 2>/dev/null || true
            for i in $(seq 1 20); do
                api http://127.0.0.1:8899/api/status >/dev/null || break
                sleep 0.25
            done
        fi
    fi
fi

exec "$PY" desktop_app.py "$@"
