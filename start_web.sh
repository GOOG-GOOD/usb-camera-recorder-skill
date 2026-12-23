#!/bin/bash
# 仅启动网页服务（手机/局域网访问用，无桌面窗口）
cd "$(dirname "$0")" || exit 1
if [ -x "venv/bin/python" ]; then
    PY="venv/bin/python"
else
    PY=$(command -v python3)
fi
exec "$PY" app.py
