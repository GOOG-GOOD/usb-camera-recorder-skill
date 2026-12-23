# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：摄像头录像控制台（Windows 64 位）"""
import os

block_cipher = None

# 项目根目录（本 spec 在 windows_build/ 下，代码在其上一级）
ROOT = os.path.abspath(os.path.join(os.path.dirname(SPEC), ".."))

a = Analysis(
    [os.path.join(ROOT, "desktop_app.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[
        (os.path.join(ROOT, "templates", "index.html"), "templates"),
        (os.path.join(ROOT, "static"), "static"),
        (os.path.join(ROOT, "config.json"), "."),
        (os.path.join(ROOT, "icon.svg"), "."),
        # camera_data 是运行时数据目录，由程序自动创建，不需要打进包里
    ],
    hiddenimports=[
        "flask", "werkzeug", "jinja2", "click",
        "cv2", "numpy", "PIL",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter", "matplotlib", "scipy", "pandas",
        "PyQt5.QtWebEngineWidgets", "PyQt5.QtQml",
        "PyQt5.QtQuick", "PyQt5.Qt3DCore", "PyQt5.QtBluetooth",
        "PyQt5.QtMultimedia", "PyQt5.QtNetworkAuth",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="摄像头录像控制台",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # 不显示黑色控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(ROOT, "windows_build", "app.ico") if os.path.exists(
        os.path.join(ROOT, "windows_build", "app.ico")) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="摄像头录像控制台",
)
