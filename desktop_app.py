#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""摄像头录像控制台 —— 原生桌面窗口版（PyQt5）

复用 app.py 中的 CameraManager 后端（摄像头、人体检测、人脸识别、录像、入库），
提供与网页版相同功能的桌面窗口界面。
"""
import os
import re
import sys
import base64
import cv2
import json
import time
import shutil
import socket
import urllib.request
import threading
from datetime import datetime

import numpy as np
from PyQt5.QtCore import Qt, QTimer, QUrl, QSize, QEvent, QRect, QByteArray, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont, QFontMetrics, QDesktopServices, QBrush, QColor, QCursor, QIcon, QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QCheckBox, QComboBox, QLabel, QGroupBox, QTableWidget,
    QTableWidgetItem, QMessageBox, QInputDialog, QDialog, QListWidget,
    QListWidgetItem, QFileDialog, QSlider, QAbstractItemView, QSizePolicy, QHeaderView,
    QSpinBox, QLineEdit, QDoubleSpinBox, QTabWidget, QTextEdit,
    QTreeWidget, QTreeWidgetItem, QShortcut, QScrollArea, QMenu,
)

if getattr(sys, "frozen", False):
    # PyInstaller 打包后模块被解压到 _MEIPASS，用它来 import app
    BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
# 告诉后端“本进程是带 GUI 窗口的完整程序”，供快捷方式区分纯后端进程
os.environ["CAMERA_GUI_MODE"] = "1"
GEOM_FILE = os.path.join(BASE_DIR, "window_geom.json")
import app as backend  # noqa: E402

cm = backend.cm
REC_DIR = backend.REC_DIR
FACE_DIR = backend.FACE_DIR
CAPTURE_DIR = backend.CAPTURE_DIR
SNAPSHOT_DIR = backend.SNAPSHOT_DIR

# 纯白模式：窗口与卡片背景均为不透明白色，保留轮廓与可读性。
# 视频标签背景保持深色（画面填满时看不到，未就绪时作为占位）。
STYLE = """
QMainWindow, QDialog { background: #ffffff; font-family: 'Microsoft YaHei','PingFang SC',sans-serif; font-size: 13px; }
QGroupBox { background: #ffffff; border: 1px solid #dfe4ea; border-radius: 6px; margin-top: 8px; padding: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #344054; font-weight: bold; }
QPushButton { background: #f7f8fa; border: 1px solid #dfe4ea; border-radius: 5px; padding: 7px 16px; color: #344054; }
QPushButton:hover { background: #eef2f7; }
QPushButton:disabled { color: #b0b8c4; background: #f2f4f7; }
QPushButton#btnStart { background: #8c8c8c; border-color: #8c8c8c; color: #fff; font-weight: bold; }
QPushButton#btnStart[mode="idle"] { background: #2eb45c; border-color: #2eb45c; color: #fff; }
QPushButton#btnStart[mode="armed"] { background: #fa8c16; border-color: #fa8c16; color: #fff; }
QPushButton#btnStart[mode="recording"] { background: #f5222d; border-color: #f5222d; color: #fff; }
QPushButton#btnStop { background: #f0f2f5; color: #667085; }
QPushButton#btnView { background: #2f7de1; border-color: #2f7de1; color: #fff; font-weight: bold; }
QPushButton#btnMinor { padding: 4px 10px; font-size: 12px; color: #667085; }
QPushButton#btnDanger { color: #d4380d; border-color: #ffccc7; background: #fff2e8; }
QCheckBox { spacing: 5px; }
QComboBox { border: 1px solid #dfe4ea; border-radius: 4px; padding: 4px 8px; background: #ffffff; }
QLabel#videoLabel { background: #101820; border-radius: 5px; }
QLabel#statusTitle { font-size: 15px; font-weight: bold; color: #344054; }
QLabel#recLabel { color: #98a2b3; font-weight: bold; }
QLabel#recLabel[active="true"] { color: #f5222d; }
QLabel#detectChip { color: #98a2b3; background: #f2f4f7; border-radius: 10px; padding: 3px 8px; }
QLabel#detectChip[active="true"] { color: #cf1322; background: #fff1f0; }
QTableWidget { background: #ffffff; border: 1px solid #dfe4ea; border-radius: 5px; }
QHeaderView::section { background: #f7f8fa; color: #8a95a5; border: none; border-bottom: 1px solid #eef1f5; padding: 6px; }
QListWidget { background: #ffffff; border: 1px solid #dfe4ea; border-radius: 5px; }
QScrollArea, QScrollBar { background: #ffffff; }
QScrollBar::handle { background: #c4ccd6; border-radius: 4px; }
"""


def frame_to_pixmap(frame, label, fill=False, cover=False, size=None):
    if frame is None:
        return None
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        lw, lh = size if size else (label.width(), label.height())
        if lw <= 0 or lh <= 0:
            return QPixmap.fromImage(img)
        if cover:
            # 等比放大到覆盖容器，再居中裁剪：宽高都充满、无黑边、画面不变形。
            # 与 fill=True（拉伸变形）不同，这里保持原始比例，只裁掉超出部分。
            pix = QPixmap.fromImage(img).scaled(
                lw, lh, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            x = max(0, (pix.width() - lw) // 2)
            y = max(0, (pix.height() - lh) // 2)
            return pix.copy(x, y, lw, lh)
        # fill=True：容器已按帧比例设定，直接填满、无黑边（比例仍正确不拉伸）
        aspect = Qt.IgnoreAspectRatio if fill else Qt.KeepAspectRatio
        return QPixmap.fromImage(img).scaled(
            lw, lh, aspect, Qt.SmoothTransformation)
    except Exception:
        return None


def fmt_size(path):
    try:
        return round(os.path.getsize(path) / (1024 * 1024), 2)
    except OSError:
        return 0.0


def fmt_duration(seconds):
    seconds = int(max(0, seconds))
    return "%02d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


# ---------------------------------------------------------------- 录像播放器
class VideoDialog(QDialog):
    def __init__(self, path, parent=None, seek_sec=0):
        super().__init__(parent)
        self.setWindowTitle("录像预览 - " + os.path.basename(path))
        self.resize(880, 660)
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 20
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.paused = False
        # 事件点击后直接跳到对应秒数
        if seek_sec and seek_sec > 0 and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_POS_MSEC, float(seek_sec) * 1000)
            pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.slider_initial_pos = pos
        else:
            self.slider_initial_pos = 0

        layout = QVBoxLayout(self)
        self.video = QLabel("无法打开视频")
        self.video.setObjectName("videoLabel")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumHeight(480)
        layout.addWidget(self.video, 1)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(0, self.total - 1))
        self.slider.valueChanged.connect(self.seek)
        if getattr(self, "slider_initial_pos", 0):
            self.slider.setValue(self.slider_initial_pos)
        layout.addWidget(self.slider)

        row = QHBoxLayout()
        self.btnPause = QPushButton("暂停")
        self.btnPause.clicked.connect(self.toggle_pause)
        btnClose = QPushButton("关闭")
        btnClose.clicked.connect(self.close)
        row.addWidget(self.btnPause)
        row.addStretch(1)
        row.addWidget(btnClose)
        layout.addLayout(row)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.timer.start(int(1000 / max(1, self.fps)))

    def next_frame(self):
        if self.paused or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.timer.stop()
            return
        pix = frame_to_pixmap(frame, self.video)
        if pix:
            self.video.setPixmap(pix)
        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.slider.blockSignals(True)
        self.slider.setValue(pos)
        self.slider.blockSignals(False)

    def seek(self, value):
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, value)

    def toggle_pause(self):
        self.paused = not self.paused
        self.btnPause.setText("播放" if self.paused else "暂停")

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        event.accept()


# ---------------------------------------------------------------- 误检样本确认对话框
class FalseFaceDialog(QDialog):
    """列出疑似误检样本，用户勾选后批量删除。"""
    def __init__(self, suspects, parent=None):
        super().__init__(parent)
        self.setWindowTitle("清理误检样本")
        self.resize(720, 520)
        self.suspects = suspects
        self.removed_count = 0

        lay = QVBoxLayout(self)
        tip = QLabel("以下是人脸库里的全部样本（画像、衣物纹理等误抓混在其中）。\n"
                     "看图勾选后点「删除选中」；拿不准的先双击看大图，默认不勾选。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#475467;background:#fff7e6;border-radius:5px;padding:8px;")
        lay.addWidget(tip)

        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setIconSize(QSize(110, 110))
        self.list.setSpacing(10)
        self.list.setMovement(QListWidget.Static)
        self.list.itemDoubleClicked.connect(self.show_big)
        for s in suspects:
            item = QListWidgetItem()
            item.setText("%s / %s" % (s["name"], s["file"][:16]))
            item.setToolTip("%s / %s\n双击看大图" % (s["name"], s["file"]))
            item.setData(Qt.UserRole, (s["name"], s["file"], s["path"]))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            pix = QPixmap(s["path"]).scaled(110, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            if not pix.isNull():
                item.setIcon(QIcon(pix))
            self.list.addItem(item)
        lay.addWidget(self.list, 1)

        bar = QHBoxLayout()
        bAll = QPushButton("全选")
        bAll.clicked.connect(lambda: self.set_all(True))
        bNone = QPushButton("取消全选")
        bNone.clicked.connect(lambda: self.set_all(False))
        bDel = QPushButton("删除选中")
        bDel.setObjectName("btnDanger")
        bDel.clicked.connect(self.delete_selected)
        bClose = QPushButton("关闭")
        bClose.clicked.connect(self.close)
        bar.addWidget(bAll)
        bar.addWidget(bNone)
        bar.addWidget(bDel)
        bar.addStretch(1)
        bar.addWidget(bClose)
        lay.addLayout(bar)

    def set_all(self, checked):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def show_big(self, item):
        _, f, path = item.data(Qt.UserRole)
        dlg = QDialog(self)
        dlg.setWindowTitle("样本预览 - " + f)
        dlg.resize(480, 480)
        lay = QVBoxLayout(dlg)
        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)
        pix = QPixmap(path)
        if not pix.isNull():
            lab.setPixmap(pix.scaled(440, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        lay.addWidget(lab)
        bclose = QPushButton("关闭")
        bclose.clicked.connect(dlg.close)
        lay.addWidget(bclose)
        dlg.exec_()

    def delete_selected(self):
        items = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.Checked:
                name, f, _ = it.data(Qt.UserRole)
                items.append((name, f))
        if not items:
            QMessageBox.warning(self, "提示", "请先勾选要删除的样本")
            return
        if QMessageBox.question(self, "确认", "确定删除选中的 %d 个样本？此操作不可恢复。" % len(items),
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        removed, emptied = cm.delete_face_samples(items)
        self.removed_count = removed
        for i in range(self.list.count() - 1, -1, -1):
            if self.list.item(i).checkState() == Qt.Checked:
                self.list.takeItem(i)
        QMessageBox.information(
            self, "完成", "已删除 %d 个样本%s。" % (
                removed, ("，清空的档案：" + "、".join(emptied)) if emptied else ""))


class SmartClusterDialog(QDialog):
    """SFace 聚类结果：每组给出代表图，用户输入姓名后入库（免摆拍）。"""
    def __init__(self, groups, parent=None):
        super().__init__(parent)
        self.setWindowTitle("智能聚类命名")
        self.resize(680, 520)
        self.groups = groups
        self.named = 0

        lay = QVBoxLayout(self)
        tip = QLabel("抓拍图已按人脸自动分组。看图确认是同一个人后，输入姓名并点「命名入库」。\n"
                     "拿不准的双击看大图；没有姓名的组可跳过，不影响原有档案。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#475467;background:#eef6ff;border-radius:5px;padding:8px;")
        lay.addWidget(tip)

        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["组", "样本数", "代表图"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.doubleClicked.connect(self.show_big)
        for row, g in enumerate(groups):
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem("#%d" % g["index"]))
            self.table.setItem(row, 1, QTableWidgetItem(str(g["count"])))
            first = g["files"][0] if g["files"] else ""
            self.table.setItem(row, 2, QTableWidgetItem(first))
        lay.addWidget(self.table, 1)

        bar = QHBoxLayout()
        self.edName = QLineEdit()
        self.edName.setPlaceholderText("输入姓名，如：张三")
        self.edName.setMinimumWidth(160)
        bar.addWidget(QLabel("姓名："))
        bar.addWidget(self.edName, 1)
        bName = QPushButton("命名入库")
        bName.clicked.connect(self.name_group)
        bar.addWidget(bName)
        bClose = QPushButton("完成")
        bClose.clicked.connect(self.accept)
        bar.addWidget(bClose)
        lay.addLayout(bar)

    def _selected_group(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.groups):
            return None
        return self.groups[row]

    def show_big(self):
        g = self._selected_group()
        if not g or not g["files"]:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("组 #%d 代表图" % g["index"])
        dlg.resize(520, 460)
        lay = QVBoxLayout(dlg)
        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)
        path = os.path.join(backend.CAPTURE_DIR, g["files"][0])
        pix = QPixmap(path)
        if not pix.isNull():
            lab.setPixmap(pix.scaled(480, 420, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        lay.addWidget(lab)
        b = QPushButton("关闭")
        b.clicked.connect(dlg.close)
        lay.addWidget(b)
        dlg.exec_()

    def name_group(self):
        g = self._selected_group()
        name = self.edName.text().strip()
        if not g:
            QMessageBox.warning(self, "提示", "请先选中一组")
            return
        if not name:
            QMessageBox.warning(self, "提示", "请输入姓名")
            return
        dest = os.path.join(FACE_DIR, re.sub(r"[^\w\u4e00-\u9fa5-]", "_", name)[:30])
        try:
            os.makedirs(dest, exist_ok=True)
            saved = 0
            for rel in g["files"]:
                src = os.path.join(backend.CAPTURE_DIR, rel)
                if not os.path.isfile(src):
                    continue
                shutil.copy2(src, os.path.join(dest, "%s_%03d.jpg" % (name, saved)))
                saved += 1
            if saved:
                cm.train_faces()
                if getattr(cm, "sface", None):
                    cm.sface.refresh_gallery()
                self.named += saved
                QMessageBox.information(self, "完成", "已将 %d 张「%s」样本入库。" % (saved, name))
            else:
                QMessageBox.warning(self, "提示", "该组没有可入库的图片")
        except Exception as e:
            QMessageBox.warning(self, "提示", "入库失败：%s" % e)


# ---------------------------------------------------------------- 人脸库管理
class FaceLibraryPage(QWidget):
    """人脸库统一管理页：人脸库 / 抓拍记录 / 人脸黑名单。"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current = None
        self.records = []

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # ---- 子页 1：人脸库（全部样本图片网格预览）----
        libPage = QWidget()
        layout = QVBoxLayout(libPage)
        top = QHBoxLayout()
        for text, slot, obj in (
            ("刷新", self.reload_persons, None),
            ("抓取当前画面添加", self.add_person, None),
            ("智能聚类命名…", self.smart_cluster, None),
            ("重命名", self.rename_person, None),
            ("清理误检", self.scan_false_faces, None),
            ("删除人员", self.delete_person, "btnDanger"),
        ):
            b = QPushButton(text)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(slot)
            top.addWidget(b)
        top.addStretch(1)
        layout.addLayout(top)

        self.sampleList = QListWidget()
        self.sampleList.setViewMode(QListWidget.IconMode)
        self.sampleList.setResizeMode(QListWidget.Adjust)
        self.sampleList.setIconSize(QSize(120, 120))
        self.sampleList.setSpacing(12)
        self.sampleList.setMovement(QListWidget.Static)
        self.sampleList.itemDoubleClicked.connect(self.preview_sample)
        self.sampleList.currentItemChanged.connect(self.on_sample_changed)
        layout.addWidget(self.sampleList, 1)

        bottom = QHBoxLayout()
        b = QPushButton("删除选中样本")
        b.setObjectName("btnDanger")
        b.clicked.connect(self.delete_sample)
        bottom.addWidget(b)
        bottom.addStretch(1)
        layout.addLayout(bottom)
        self.tabs.addTab(libPage, "人脸库")

        # ---- 子页 2：抓拍记录 ----
        recPage = QWidget()
        rlayout = QVBoxLayout(recPage)
        rtop = QHBoxLayout()
        for text, slot in (("单条入库", self.enroll_selected),
                           ("历史全部入库", self.enroll_all)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            rtop.addWidget(b)
        rtop.addStretch(1)
        rlayout.addLayout(rtop)
        rbody = QHBoxLayout()
        self.recordList = QListWidget()
        # 原固定 330px 会在窄窗口下把整页撑宽，右侧内容不可见；改为可伸缩
        self.recordList.setMinimumWidth(140)
        self.recordList.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.recordList.currentItemChanged.connect(self.on_selected)
        rbody.addWidget(self.recordList, 1)
        self.preview = QLabel("选择一条记录")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(300)
        self.preview.setStyleSheet("background:#f7f8fa;border:1px solid #e3e7ec;border-radius:5px;")
        rbody.addWidget(self.preview, 1)
        rlayout.addLayout(rbody, 1)
        self.tabs.addTab(recPage, "抓拍记录")

        # ---- 子页 3：人脸黑名单 ----
        self.blacklistPage = BlacklistPage(self)
        self.tabs.addTab(self.blacklistPage, "人脸黑名单")

        # 统一操作栏单独占一行、靠左显示（放标签栏右端在窄窗口会被截断）
        actionBar = QHBoxLayout()
        actionBar.setContentsMargins(0, 0, 0, 0)
        actionBar.setSpacing(6)
        bBlacklist = QPushButton("🚫 此人脸不再抓拍")
        bBlacklist.setObjectName("btnDanger")
        bBlacklist.setToolTip("把当前子页选中人脸加入黑名单，快捷键 Ctrl+B")
        bBlacklist.clicked.connect(self.blacklist_current)
        bRefresh = QPushButton("刷新")
        bRefresh.clicked.connect(self.refresh_all)
        actionBar.addWidget(bBlacklist)
        actionBar.addWidget(bRefresh)
        actionBar.addStretch(1)
        root.insertLayout(0, actionBar)

        # 快捷键 Ctrl+B：对当前子页生效
        QShortcut(QKeySequence("Ctrl+B"), self, self.blacklist_current)
        self.reload_persons()
        self.reload()

    def scan_false_faces(self):
        """打开误检清理对话框：列出全部样本，由用户看图勾选（避免自动判定误伤真人）。"""
        suspects = []
        for p in cm.list_faces():
            name = p["name"]
            pdir = os.path.join(FACE_DIR, name)
            if not os.path.isdir(pdir):
                continue
            for f in sorted(os.listdir(pdir)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    suspects.append({"name": name, "file": f,
                                     "path": os.path.join(pdir, f)})
        if not suspects:
            QMessageBox.information(self, "提示", "人脸库里还没有样本。")
            return
        dlg = FalseFaceDialog(suspects, self)
        dlg.exec_()
        if dlg.removed_count:
            self.reload_persons()

    def reload_persons(self):
        """重新加载：把所有人员的所有样本以图片网格铺开。"""
        self.sampleList.clear()
        for p in cm.list_faces():
            name = p["name"]
            pdir = os.path.join(FACE_DIR, name)
            if not os.path.isdir(pdir):
                continue
            imgs = sorted(f for f in os.listdir(pdir)
                          if f.lower().endswith((".jpg", ".jpeg", ".png")))
            for f in imgs:
                item = QListWidgetItem()
                item.setText(name)
                item.setTextAlignment(Qt.AlignHCenter)
                item.setToolTip("%s / %s\n双击看大图" % (name, f))
                item.setData(Qt.UserRole, (name, f))
                pix = QPixmap(os.path.join(pdir, f)).scaled(
                    120, 120, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                if not pix.isNull():
                    item.setIcon(QIcon(pix))
                self.sampleList.addItem(item)

    def on_sample_changed(self, current, previous):
        """选中任意样本，即记住它所属的人员，供重命名/删除人员使用。"""
        data = current.data(Qt.UserRole) if current else None
        self.current = data[0] if data else None

    def preview_sample(self, item):
        """双击样本：弹窗按原始比例预览大图。"""
        data = item.data(Qt.UserRole) if item else None
        if not data:
            return
        name, f = data
        path = os.path.join(FACE_DIR, name, f)
        if not os.path.isfile(path):
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("样本预览 - " + f)
        dlg.resize(480, 480)
        lay = QVBoxLayout(dlg)
        area = QScrollArea()
        area.setWidgetResizable(True)
        img = QLabel()
        img.setAlignment(Qt.AlignCenter)
        area.setWidget(img)
        lay.addWidget(area, 1)
        row = QHBoxLayout()
        bopen = QPushButton("系统打开")
        bopen.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        row.addWidget(bopen)
        row.addStretch(1)
        bclose = QPushButton("关闭")
        bclose.clicked.connect(dlg.close)
        row.addWidget(bclose)
        lay.addLayout(row)
        pix = QPixmap(path)
        if not pix.isNull():
            img.setPixmap(pix.scaled(440, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        dlg.exec_()

    def add_person(self):
        name, ok = QInputDialog.getText(self, "添加人员", "输入姓名：")
        if not ok or not name.strip():
            return
        success, msg = cm.add_face(name.strip())
        QMessageBox.information(self, "提示", msg)
        if success:
            self.reload_persons()

    def smart_cluster(self):
        """从抓拍图按人脸智能聚类，免摆拍为每组命名入库（需 SFace 模型就绪）。"""
        if not getattr(cm, "sface", None) or not cm.sface.available():
            QMessageBox.information(
                self, "精确识别未就绪",
                "智能聚类需要 SFace 模型。\n请在项目目录运行 python3 get_face_models.py 下载模型后重启程序。")
            return
        try:
            res = cm.sface.cluster_captures([
                os.path.join(root, f)
                for root, _, files in os.walk(backend.CAPTURE_DIR)
                for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
        except Exception as e:
            QMessageBox.warning(self, "提示", "聚类失败：%s" % e)
            return
        groups = res.get("groups") or []
        if not groups:
            QMessageBox.information(self, "提示", "抓拍图里没有可识别的人脸。")
            return
        dlg = SmartClusterDialog(groups, self)
        if dlg.exec_() == QDialog.Accepted:
            self.reload_persons()

    def rename_person(self):
        if not self.current:
            QMessageBox.warning(self, "提示", "请先选中一张该人员的照片")
            return
        old = self.current
        new, ok = QInputDialog.getText(self, "重命名", "将「%s」重命名为：" % old, text=old)
        if not ok or not new.strip() or new.strip() == old:
            return
        new = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", new.strip())[:30]
        src, dst = os.path.join(FACE_DIR, old), os.path.join(FACE_DIR, new)
        if not os.path.isdir(src):
            QMessageBox.warning(self, "提示", "原档案不存在")
            return
        if os.path.exists(dst):
            QMessageBox.warning(self, "提示", "新姓名已存在")
            return
        try:
            os.rename(src, dst)
            if os.path.exists(cm.capture_log):
                lines = [json.loads(l) for l in open(cm.capture_log, encoding="utf-8") if l.strip()]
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
            self.reload_persons()
            QMessageBox.information(self, "提示", "已重命名为「%s」" % new)
        except Exception as e:
            QMessageBox.warning(self, "提示", "重命名失败：%s" % e)

    def delete_person(self):
        if not self.current:
            QMessageBox.warning(self, "提示", "请先选中一张该人员的照片")
            return
        if QMessageBox.question(self, "确认", "确定删除人员「%s」？" % self.current,
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        ok, msg = cm.delete_face(self.current)
        QMessageBox.information(self, "提示", msg)
        if ok:
            self.reload_persons()

    def delete_sample(self):
        item = self.sampleList.currentItem()
        if not item:
            QMessageBox.warning(self, "提示", "请先选择样本")
            return
        name, f = item.data(Qt.UserRole)
        path = os.path.join(FACE_DIR, name, f)
        if os.path.isfile(path):
            os.remove(path)
        pdir = os.path.join(FACE_DIR, name)
        if os.path.isdir(pdir) and not os.listdir(pdir):
            os.rmdir(pdir)
        cm.train_faces()
        self.reload_persons()
        QMessageBox.information(self, "提示", "已删除样本")

    def apply(self):
        """设置中心关闭时调用：保存黑名单启用状态。"""
        self.blacklistPage.apply()

    def reload(self):
        self.recordList.clear()
        self.records = []
        if os.path.exists(cm.capture_log):
            try:
                self.records = [json.loads(l) for l in open(cm.capture_log, encoding="utf-8") if l.strip()]
            except Exception:
                self.records = []
        for item in reversed(self.records):
            label = "%s  %s%s" % (item.get("time", ""), item.get("label", ""),
                                  ("  → " + item["enrolled"]) if item.get("enrolled") else "")
            wi = QListWidgetItem(label)
            wi.setData(Qt.UserRole, item.get("file", ""))
            self.recordList.addItem(wi)

    def refresh_all(self):
        """一次刷新三个子页。"""
        self.reload_persons()
        self.reload()
        self.blacklistPage.reload()

    def blacklist_current(self):
        """统一入口：从当前子页取选中的人脸加入黑名单。"""
        idx = self.tabs.currentIndex()
        if idx == 1:  # 抓拍记录
            item = self.recordList.currentItem()
            if not item:
                QMessageBox.warning(self, "提示", "请先在「抓拍记录」里选中一条记录")
                return
            f = item.data(Qt.UserRole)
        else:
            QMessageBox.information(self, "提示", "请到「抓拍记录」页选中一条人脸记录后再操作。")
            return
        name, ok = QInputDialog.getText(
            self, "此人脸不再抓拍", "给这张脸起个名字：", text="画里的人")
        if not ok:
            return
        ok2, msg = cm.add_to_blacklist(f, name.strip() or "画里的人")
        if ok2:
            QMessageBox.information(
                self, "已生效",
                "已把「%s」加入黑名单。\n以后检测到相似人脸将不再抓拍、不再入库。" % msg)
            self.refresh_all()
        else:
            QMessageBox.warning(self, "失败", msg)

    def on_selected(self, current, previous):
        if not current:
            return
        f = current.data(Qt.UserRole)
        path = os.path.join(CAPTURE_DIR, f)
        if os.path.isfile(path):
            pix = QPixmap(path).scaled(360, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(pix)

    def enroll_selected(self):
        item = self.recordList.currentItem()
        if not item:
            QMessageBox.warning(self, "提示", "请先选择记录")
            return
        f = item.data(Qt.UserRole)
        name, ok = QInputDialog.getText(self, "入库", "输入入库姓名：", text="家人")
        if not ok or not name.strip():
            return
        name = re.sub(r"[^\w\u4e00-\u9fa5-]", "_", name.strip())[:30]
        src = os.path.join(CAPTURE_DIR, f)
        pdir = os.path.join(FACE_DIR, name)
        os.makedirs(pdir, exist_ok=True)
        shutil.copy2(src, os.path.join(pdir, "enroll_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"))
        for entry in self.records:
            if entry.get("file") == f:
                entry["enrolled"] = name
        self.save_log()
        cm.train_faces()
        self.reload()
        QMessageBox.information(self, "提示", "已入库到「%s」" % name)

    def enroll_all(self):
        updated = 0
        for entry in self.records:
            if entry.get("enrolled"):
                continue
            path = os.path.join(CAPTURE_DIR, os.path.basename(entry.get("file", "")))
            crop = cv2.imread(path) if os.path.isfile(path) else None
            if crop is None:
                continue
            name = cm._auto_enroll(crop, datetime.now())
            if name:
                entry["enrolled"] = name
                updated += 1
                if updated % 5 == 0:
                    cm.train_faces()
        if updated:
            self.save_log()
            cm.train_faces()
        self.reload()
        QMessageBox.information(self, "提示", "已入库 %d 条历史抓拍" % updated)

    def save_log(self):
        with open(cm.capture_log, "w", encoding="utf-8") as fh:
            for e in self.records:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")


class GridMaskDialog(QDialog):
    """网格点选侦测区域：画面切格子，点/拖动切换「侦测 / 忽略」。

    与橡皮擦共用 roi_mask_png：255=参与侦测，0=忽略。格子是整块切换，
    不需要精确拖框；显示容器按帧比例固定，鼠标坐标与格子严格对应。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("网格点选侦测区域")
        self.resize(700, 620)
        self.cols = 8
        self.rows = 6
        self.history = []
        self.mask = None
        self.painting = False
        self.restore = False
        self._last_cell = None
        self._fw, self._fh = 640, 480

        layout = QVBoxLayout(self)
        self.view = QLabel("画面加载中…")
        self.view.setObjectName("videoLabel")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(480, 360)
        self.view.mousePressEvent = self.on_press
        self.view.mouseMoveEvent = self.on_move
        self.view.mouseReleaseEvent = self.on_release
        layout.addWidget(self.view, 1)

        tools = QHBoxLayout()
        tools.addWidget(QLabel("网格："))
        tools.addWidget(QLabel("列"))
        self.spCols = QSpinBox()
        self.spCols.setRange(2, 20)
        self.spCols.setValue(self.cols)
        self.spCols.valueChanged.connect(self.on_grid_changed)
        tools.addWidget(self.spCols)
        tools.addWidget(QLabel("行"))
        self.spRows = QSpinBox()
        self.spRows.setRange(2, 16)
        self.spRows.setValue(self.rows)
        self.spRows.valueChanged.connect(self.on_grid_changed)
        tools.addWidget(self.spRows)
        tools.addStretch(1)
        self.btnUndo = QPushButton("撤销上一步")
        self.btnUndo.clicked.connect(self.undo)
        tools.addWidget(self.btnUndo)
        self.btnClear = QPushButton("全部恢复")
        self.btnClear.clicked.connect(self.clear_all)
        tools.addWidget(self.btnClear)
        layout.addLayout(tools)

        hint = QLabel("左键点／拖动＝忽略该格（不触发侦测）；右键点／拖动＝恢复侦测。"
                      "红色格仅作预览提示，不会写入录像。")
        hint.setStyleSheet("color:#b23b2e;font-size:12px;")
        layout.addWidget(hint)

        row = QHBoxLayout()
        btnOk = QPushButton("确定")
        btnOk.clicked.connect(self.accept)
        btnCancel = QPushButton("取消")
        btnCancel.clicked.connect(self.reject)
        row.addStretch(1)
        row.addWidget(btnOk)
        row.addWidget(btnCancel)
        layout.addLayout(row)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(200)
        self.refresh()

    def on_grid_changed(self):
        self.cols = self.spCols.value()
        self.rows = self.spRows.value()

    def _load_mask(self):
        raw = cm.cfg.get("roi_mask_png", "") or ""
        if raw:
            try:
                data = base64.b64decode(raw)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.mask = img
            except Exception:
                pass
        if self.mask is None:
            self.mask = np.full((self._fh, self._fw), 255, dtype=np.uint8)

    def refresh(self):
        frame = cm.get_frame_copy()
        if frame is None:
            return
        h, w = frame.shape[:2]
        self._fw, self._fh = w, h
        if self.mask is None:
            self._load_mask()
        if self.mask.shape[:2] != (h, w):
            self.mask = cv2.resize(self.mask, (w, h), interpolation=cv2.INTER_NEAREST)
        # 固定显示容器为画面比例，避免黑边导致格子与鼠标错位
        dw = min(600, w)
        dh = max(1, int(dw * h / float(w)))
        if self.view.width() != dw or self.view.height() != dh:
            self.view.setFixedSize(dw, dh)

        disp = frame.copy()
        cw, ch = w / float(self.cols), h / float(self.rows)
        tint = np.array([0, 0, 200], dtype=np.float32)
        for r in range(self.rows):
            y0, y1 = int(r * ch), int((r + 1) * ch)
            for c in range(self.cols):
                x0, x1 = int(c * cw), int((c + 1) * cw)
                cell = self.mask[y0:y1, x0:x1]
                if cell.size and (cell == 0).mean() > 0.5:
                    disp[y0:y1, x0:x1] = (disp[y0:y1, x0:x1].astype(np.float32) * 0.55
                                          + tint * 0.45).astype(np.uint8)
        for c in range(1, self.cols):
            cv2.line(disp, (int(c * cw), 0), (int(c * cw), h - 1), (200, 200, 200), 1)
        for r in range(1, self.rows):
            cv2.line(disp, (0, int(r * ch)), (w - 1, int(r * ch)), (200, 200, 200), 1)

        pix = frame_to_pixmap(disp, self.view, fill=True)
        if pix:
            self.view.setPixmap(pix)

    def _cell_at(self, pos):
        x = pos.x() * self._fw / max(1, self.view.width())
        y = pos.y() * self._fh / max(1, self.view.height())
        c = int(x * self.cols / self._fw)
        r = int(y * self.rows / self._fh)
        return (max(0, min(self.cols - 1, c)), max(0, min(self.rows - 1, r)))

    def _push_history(self):
        self.history.append(self.mask.copy())
        if len(self.history) > 20:
            self.history.pop(0)

    def _paint_cell(self, pos):
        cell = self._cell_at(pos)
        if cell == self._last_cell:
            return
        self._last_cell = cell
        c, r = cell
        x0, x1 = int(c * self._fw / self.cols), int((c + 1) * self._fw / self.cols)
        y0, y1 = int(r * self._fh / self.rows), int((r + 1) * self._fh / self.rows)
        self.mask[y0:y1, x0:x1] = 255 if self.restore else 0

    def on_press(self, event):
        if self.mask is None:
            return
        self._push_history()
        self.painting = True
        self.restore = event.button() == Qt.RightButton
        self._last_cell = None
        self._paint_cell(event.pos())

    def on_move(self, event):
        if self.painting and self.mask is not None:
            self._paint_cell(event.pos())

    def on_release(self, event):
        self.painting = False
        self._last_cell = None

    def contextMenuEvent(self, event):
        event.ignore()

    def undo(self):
        if self.history:
            self.mask = self.history.pop()

    def clear_all(self):
        if self.mask is None:
            return
        self._push_history()
        self.mask[:] = 255

    def get_png(self):
        if self.mask is None:
            return ""
        ok, buf = cv2.imencode(".png", self.mask)
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------- 设置中心
class SettingsDialog(QDialog):
    """集中管理所有扩展功能配置。"""
    # 灵敏度预设：数值均为 LBPH 距离，越小越严格（少误抓、可能漏识别）
    THR_PRESETS = {
        "严格（少误抓）":   {"face_confidence": 60,  "auto_enroll_threshold": 35, "blacklist_threshold": 45},
        "标准（默认）":     {"face_confidence": 80,  "auto_enroll_threshold": 50, "blacklist_threshold": 60},
        "宽松（少漏识别）": {"face_confidence": 105, "auto_enroll_threshold": 66, "blacklist_threshold": 78},
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置中心")
        self.resize(612, 780)
        self.setMinimumWidth(600)
        self.cfg = dict(cm.cfg)
        self.mask_png = self.cfg.get("roi_mask_png", "") or ""

        # 全部设置项平铺到一个可滚动页面，不再用顶层标签切换
        layout = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        self.pageLayout = QVBoxLayout(page)
        self.pageLayout.setContentsMargins(10, 8, 10, 8)
        self.pageLayout.setSpacing(10)
        self.scroll.setWidget(page)
        layout.addWidget(self.scroll, 1)

        self._sections = {}
        self._build_camera_section()
        self._build_detect_options_section()
        self._build_detection_section()
        self._build_storage_section()
        self._build_schedule_section()
        self._build_worktime_section()
        self._build_alert_section()

        # 人脸库统一管理：放在滚动页底部，内部四个子页保持不变
        faceBox = QGroupBox("人脸识别库管理")
        faceLayout = QVBoxLayout(faceBox)
        self.facePage = FaceLibraryPage(self)
        self.facePage.setMinimumHeight(460)
        faceLayout.addWidget(self.facePage)
        self.pageLayout.addWidget(faceBox)
        self._sections["face"] = faceBox

        bottom = QHBoxLayout()
        btnSave = QPushButton("保存设置")
        btnSave.clicked.connect(self.save)
        btnClose = QPushButton("关闭")
        btnClose.clicked.connect(self.close)
        bottom.addStretch(1)
        bottom.addWidget(btnSave)
        bottom.addWidget(btnClose)
        layout.addLayout(bottom)

    def _fit_page_width(self):
        """把滚动页宽度锁到可视区：窄窗口下内部控件的最小尺寸提示会撑宽页面，
        而横向滚动条已关闭，右侧内容会看不到。强制同宽后长文本靠 wordWrap 换行。"""
        page = self.scroll.widget()
        if page is not None:
            vw = self.scroll.viewport().width()
            # 预留 2px 抵消垂直滚动条占位，避免再触发横向溢出
            target = max(200, vw - 2)
            if target > 0 and page.width() != target:
                page.setFixedWidth(target)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit_page_width()

    def showEvent(self, ev):
        super().showEvent(ev)
        # 延迟一拍：等垂直滚动条出现、viewport 二次变化后再锁定页宽
        QTimer.singleShot(0, self._fit_page_width)
        # 打开设置中心时刷新一次存储占用（取代原来手动的「刷新占用」按钮）
        self.refresh_storage()

    def closeEvent(self, ev):
        # 人脸黑名单启用状态随设置中心关闭一起保存
        self.facePage.apply()
        super().closeEvent(ev)

    def _section(self, key, title):
        """创建一个分组区块，返回它的网格布局。"""
        box = QGroupBox(title)
        grid = QGridLayout(box)
        grid.setVerticalSpacing(8)
        # 窄窗口下标签列固定 120px 并换行，输入列吸收剩余空间
        grid.setColumnMinimumWidth(0, 120)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        self.pageLayout.addWidget(box)
        self._sections[key] = box
        return grid

    def scroll_to_face(self, sub_index=None):
        """滚动到人脸识别库区块，可同时切换其内部子页。"""
        if sub_index is not None:
            self.facePage.tabs.setCurrentIndex(sub_index)
        box = self._sections.get("face")
        if box is not None:
            self.scroll.ensureWidgetVisible(box)

    def _add(self, grid, label, widget, row):
        lab = QLabel(label)
        lab.setWordWrap(True)
        grid.addWidget(lab, row, 0)
        grid.addWidget(widget, row, 1)

    def _build_camera_section(self):
        grid = self._section("camera", "摄像头设备")
        self.cmbCamera = QComboBox()
        self.refresh_camera_devices()
        btnRefreshCam = QPushButton("刷新设备")
        btnRefreshCam.clicked.connect(self.refresh_camera_devices)
        row = QHBoxLayout()
        row.addWidget(self.cmbCamera, 1)
        row.addWidget(btnRefreshCam)
        labCam = QLabel("USB 摄像头（按设备名绑定）")
        labCam.setWordWrap(True)
        grid.addWidget(labCam, 0, 0)
        grid.addLayout(row, 0, 1)
        self.lblCameraInfo = QLabel(self._camera_info_text())
        self.lblCameraInfo.setWordWrap(True)
        grid.addWidget(self.lblCameraInfo, 1, 0, 1, 2)
        hint = QLabel("优先用 /dev/v4l/by-id 稳定路径；热插拔后不需要重新选。"
                      "设备假死会自动释放重连，重连次数见上方状态。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#475467;font-size:12px;")
        grid.addWidget(hint, 2, 0, 1, 2)

    def _camera_info_text(self):
        st = cm.status()
        parts = ["当前来源：%s" % st.get("camera_source", "—"),
                 "自动重连：%d 次" % st.get("camera_reconnect_count", 0)]
        if st.get("suggested_camera_index") is not None:
            parts.append("建议索引：%d（可在 config.json 手动设置）" % st["suggested_camera_index"])
        if st.get("detector_error"):
            parts.append("错误：%s" % st["detector_error"])
        return "\n".join(parts)

    def refresh_camera_devices(self):
        """枚举 USB 摄像头；下拉 data 为稳定设备路径，空项表示沿用当前配置。"""
        devices = backend.list_camera_devices()
        current = str(self.cfg.get("camera_device_path", "") or "")
        self.cmbCamera.blockSignals(True)
        self.cmbCamera.clear()
        self.cmbCamera.addItem("自动 / 按索引 %d" % int(self.cfg.get("camera_index", 0) or 0), "")
        for d in devices:
            label = "%s%s" % (d["name"], "" if d["available"] else "（不可用）")
            self.cmbCamera.addItem(label, d["id"])
        idx = self.cmbCamera.findData(current)
        self.cmbCamera.setCurrentIndex(max(0, idx))
        self.cmbCamera.blockSignals(False)

    def _build_alert_section(self):
        grid = self._section("alert", "告警与事件")
        self.chkNotifyImage = QCheckBox("告警附带抓拍图")
        self.chkNotifyImage.setChecked(bool(self.cfg.get("notify_include_snapshot", True)))
        grid.addWidget(self.chkNotifyImage, 0, 0, 1, 2)
        self.edImageBase = QLineEdit(str(self.cfg.get("notify_image_base_url", "") or ""))
        self.edImageBase.setMinimumWidth(160)
        self.edImageBase.setPlaceholderText("例如 https://your-domain.com （留空则只在文字里给本地路径）")
        self._add(grid, "公网图片基址", self.edImageBase, 1)
        tip = QLabel("时间轴底部彩条：绿=人形、橙=陌生人、紫=黑名单、蓝=手动抓拍；浅黄=工作时段内、深灰=工作时段外（含周末/法定节假日）；点彩条跳到录像对应秒数。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#475467;font-size:12px;")
        grid.addWidget(tip, 2, 0, 1, 2)
        # Web 访问口令：只约束局域网访问，本机 127.0.0.1 免密（GUI 内部调用不受影响）
        self.edWebPassword = QLineEdit(str(self.cfg.get("web_password", "") or ""))
        self.edWebPassword.setEchoMode(QLineEdit.Password)
        self.edWebPassword.setPlaceholderText("留空=局域网免密；设置后手机/局域网访问需输入此口令")
        self.edWebPassword.setMinimumWidth(160)
        self._add(grid, "Web访问口令", self.edWebPassword, 3)
        wtip = QLabel("提示：口令只保护局域网(手机)访问；本机桌面程序不受影响。")
        wtip.setWordWrap(True)
        wtip.setStyleSheet("color:#475467;font-size:12px;")
        grid.addWidget(wtip, 4, 0, 1, 2)

    def _build_detect_options_section(self):
        """从主窗口移入的「检测与识别选项」两行，集中到设置中心管理。"""
        grid = self._section("detect_options", "检测与识别选项")
        cfg = self.cfg
        self.chkHuman = QCheckBox("仅检测到人形才录像")
        self.cmbSens = QComboBox()
        self.cmbSens.addItems(["低", "标准", "高"])
        self.cmbSens.setFixedWidth(78)
        self.cmbPeople = QComboBox()
        self.cmbPeople.addItems(["1 人", "2 人", "3 人", "4 人"])
        self.cmbPeople.setFixedWidth(78)
        self.chkFaceFilter = QCheckBox("只保存陌生人（家人不录）")
        self.chkCapture = QCheckBox("录像中抓取人脸信息")
        self.chkEnroll = QCheckBox("自动抓取人脸入库")

        row1 = QHBoxLayout()
        row1.addWidget(self.chkHuman)
        row1.addWidget(QLabel("灵敏度"))
        row1.addWidget(self.cmbSens)
        row1.addWidget(QLabel("触发人数"))
        row1.addWidget(self.cmbPeople)
        row1.addStretch(1)
        grid.addLayout(row1, 0, 0, 1, 2)

        row2 = QHBoxLayout()
        row2.addWidget(self.chkFaceFilter)
        row2.addWidget(self.chkCapture)
        row2.addWidget(self.chkEnroll)
        row2.addStretch(1)
        grid.addLayout(row2, 1, 0, 1, 2)

        self.chkHuman.setChecked(bool(cfg.get("detect_human", True)))
        self.chkFaceFilter.setChecked(bool(cfg.get("face_filter", False)))
        self.chkCapture.setChecked(bool(cfg.get("capture_faces_during_record", True)))
        self.chkEnroll.setChecked(bool(cfg.get("auto_enroll_captured", True)))
        self.cmbSens.setCurrentText({"low": "低", "high": "高"}.get(cfg.get("sensitivity"), "标准"))
        self.cmbPeople.setCurrentIndex(max(0, min(3, int(cfg.get("min_people", 1)) - 1)))

    def _build_detection_section(self):
        grid = self._section("detection", "检测与画面")

        self.chkOverlay = QCheckBox("录像画面叠加人脸识别标签（身份写进视频）")
        self.chkOverlay.setChecked(bool(self.cfg.get("overlay_face_label", True)))
        grid.addWidget(self.chkOverlay, 0, 0, 1, 2)

        self.chkPet = QCheckBox("宠物过滤（排除猫狗等宽扁目标）")
        self.chkPet.setChecked(bool(self.cfg.get("pet_filter", True)))
        grid.addWidget(self.chkPet, 1, 0, 1, 2)

        self.spinPetRatio = QDoubleSpinBox()
        self.spinPetRatio.setRange(0.8, 2.0)
        self.spinPetRatio.setSingleStep(0.1)
        self.spinPetRatio.setValue(float(self.cfg.get("pet_max_ratio", 1.1)))
        self._add(grid,"宽高比阈值（超过视为宠物）", self.spinPetRatio, 2)

        self.btnGrid = QPushButton("网格点选侦测区域…")
        self.btnGrid.setToolTip("画面切格子，点一下切换侦测/忽略；不参与侦测的区域不会写入录像")
        self.btnGrid.clicked.connect(self.pick_grid)
        grid.addWidget(self.btnGrid, 3, 0, 1, 2)

        self.lblMask = QLabel("点选区域：%s" % self._mask_text())
        grid.addWidget(self.lblMask, 4, 0, 1, 2)

        # 识别阈值：本质是 LBPH 距离，数值越小越严格（少误抓但可能漏）
        self.thrSliders = {}
        self._applying_preset = True  # 初始化期间阻止滑块变更把预设切成"自定义"
        thrDefs = (
            ("face_confidence", "识别距离阈值", 30, 150, 80, "LBPH 距离，越小越严格；默认 80"),
            ("auto_enroll_threshold", "入库距离阈值", 20, 100, 50, "同一人判定距离，越小越严格；默认 50"),
            ("blacklist_threshold", "黑名单距离阈值", 20, 120, 60, "黑名单匹配距离，越小越严格；默认 60"),
        )
        for row, (key, label, lo, hi, default, tip) in enumerate(thrDefs, start=7):
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(int(self.cfg.get(key, default)))
            s.setToolTip(tip)
            s.valueChanged.connect(self.on_thr_slider_changed)
            val = QLabel(str(s.value()))
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignRight)
            s.valueChanged.connect(lambda v, l=val: l.setText(str(v)))
            self.thrSliders[key] = s
            rowLay = QHBoxLayout()
            rowLay.addWidget(QLabel(label), 0)
            rowLay.addWidget(s, 1)
            rowLay.addWidget(val, 0)
            grid.addLayout(rowLay, row, 0, 1, 2)

        presetRow = QHBoxLayout()
        presetRow.addWidget(QLabel("识别灵敏度预设："))
        self.cmbThrPreset = QComboBox()
        self.cmbThrPreset.addItems(["严格（少误抓）", "标准（默认）", "宽松（少漏识别）", "自定义"])
        presetRow.addWidget(self.cmbThrPreset)
        btnResetThr = QPushButton("恢复默认")
        btnResetThr.setToolTip("把三个阈值恢复为默认值 80 / 50 / 60")
        btnResetThr.clicked.connect(self.reset_thresholds)
        presetRow.addWidget(btnResetThr)
        presetRow.addStretch(1)
        grid.addLayout(presetRow, 6, 0, 1, 2)

        self.cmbThrPreset.setCurrentText(self.match_threshold_preset())
        self._applying_preset = False
        self.cmbThrPreset.currentIndexChanged.connect(self.apply_threshold_preset)

        hint = QLabel("提示：距离数值越小越严格（误抓少、可能漏识别）；越大越宽松（识别多、可能误抓）。"
                      "调乱了点「恢复默认」。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#b23b2e;font-size:12px;font-weight:bold;padding:6px 0;")
        grid.addWidget(hint, 10, 0, 1, 2)

        # ---- 精确人脸识别（SFace）----
        try:
            sf_status = cm.sface.status() if getattr(cm, "sface", None) else {}
        except Exception:
            sf_status = {}
        sf_avail = bool(sf_status.get("available"))
        self.chkSface = QCheckBox("启用精确人脸识别（SFace，模型就绪时优先识别姓名）")
        self.chkSface.setChecked(bool(self.cfg.get("sface_enabled", True)))
        grid.addWidget(self.chkSface, 11, 0, 1, 2)

        if sf_avail:
            sf_tip = QLabel("模型已就绪 · 已命名 %d 人：%s" % (
                sf_status.get("gallery_count", 0),
                "、".join(sf_status.get("gallery_names", [])) or "（把人脸库档案重命名为姓名即可识别）"))
            sf_tip.setStyleSheet("color:#1d7a4d;font-size:12px;")
        else:
            sf_tip = QLabel("模型未就绪（当前用 LBPH 识别）。运行 get_face_models.py 下载模型后重启即可启用。")
            sf_tip.setStyleSheet("color:#b23b2e;font-size:12px;")
        sf_tip.setWordWrap(True)
        grid.addWidget(sf_tip, 12, 0, 1, 2)

        sfaceRow = QHBoxLayout()
        sfaceRow.addWidget(QLabel("相似度阈值："))
        self.spinSfaceThr = QDoubleSpinBox()
        self.spinSfaceThr.setRange(0.20, 0.80)
        self.spinSfaceThr.setSingleStep(0.01)
        self.spinSfaceThr.setDecimals(2)
        self.spinSfaceThr.setValue(float(self.cfg.get("sface_threshold", 0.42)))
        self.spinSfaceThr.setToolTip("余弦相似度，越小越严格；0.42 为实测调优值")
        sfaceRow.addWidget(self.spinSfaceThr)
        sfaceRow.addStretch(1)
        grid.addLayout(sfaceRow, 13, 0, 1, 2)

    def _mask_text(self):
        return "已点选忽略区（不参与侦测）" if self.mask_png else "全画面侦测"

    def pick_grid(self):
        dlg = GridMaskDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            self.mask_png = dlg.get_png()
            self.lblMask.setText("点选区域：" + self._mask_text())

    def match_threshold_preset(self):
        """按当前三个滑块值匹配预设名，匹配不上则显示"自定义"。"""
        cur = {k: s.value() for k, s in getattr(self, "thrSliders", {}).items()}
        for name, preset in self.THR_PRESETS.items():
            if all(cur.get(k) == v for k, v in preset.items()):
                return name
        return "自定义"

    def on_thr_slider_changed(self):
        """手动拖动滑块时，预设下拉自动切到"自定义"。"""
        if getattr(self, "_applying_preset", False):
            return
        cmb = getattr(self, "cmbThrPreset", None)
        if cmb is not None and cmb.currentText() != "自定义":
            cmb.blockSignals(True)
            cmb.setCurrentText("自定义")
            cmb.blockSignals(False)

    def apply_threshold_preset(self, *_):
        """选择预设：一次性同步三个滑块（阻止触发"自定义"）。"""
        name = self.cmbThrPreset.currentText()
        preset = self.THR_PRESETS.get(name)
        if not preset:
            return
        self._applying_preset = True
        for key, value in preset.items():
            s = self.thrSliders.get(key)
            if s is not None:
                s.setValue(value)
        self._applying_preset = False

    def reset_thresholds(self):
        """恢复默认：三个阈值回到 80/50/60，并切到"标准"预设。"""
        self._applying_preset = True
        self.cmbThrPreset.setCurrentText("标准（默认）")
        for key, value in self.THR_PRESETS["标准（默认）"].items():
            self.thrSliders[key].setValue(value)
        self._applying_preset = False

    def _build_storage_section(self):
        grid = self._section("storage", "存储管理")

        self.spinStorage = QSpinBox()
        self.spinStorage.setRange(100, 100000)
        self.spinStorage.setSuffix(" MB")
        self.spinStorage.setValue(int(self.cfg.get("max_storage_mb", 5120)))
        self._add(grid,"录像占用上限（超过自动删旧）", self.spinStorage, 0)

        # 录像存储位置：可选任意可写目录，切换后下一段录像立即生效
        self.edRecDir = QLineEdit(str(self.cfg.get("record_dir") or backend.REC_DIR))
        self.edRecDir.setReadOnly(True)
        self.edRecDir.setMinimumWidth(160)
        self.edRecDir.setToolTip("录像保存到这个目录；点「选择…」更换，保存设置后生效")
        btnPick = QPushButton("选择…")
        btnPick.clicked.connect(self.pick_rec_dir)
        dirRow = QHBoxLayout()
        dirRow.addWidget(self.edRecDir, 1)
        dirRow.addWidget(btnPick)
        labRecDir = QLabel("录像存储位置")
        labRecDir.setWordWrap(True)
        grid.addWidget(labRecDir, 1, 0)
        grid.addLayout(dirRow, 1, 1)

        self.lblStorage = QLabel("当前占用：查询中…")
        self.lblStorage.setWordWrap(True)
        grid.addWidget(self.lblStorage, 2, 0, 1, 2)

        btnClean = QPushButton("立即清理旧录像")
        btnClean.clicked.connect(self.clean_storage)
        row = QHBoxLayout()
        row.addWidget(btnClean)
        grid.addLayout(row, 3, 0, 1, 2)

        # 抓拍图自动清理：容量上限 + 保留天数（0=不限制）
        self.spinCaptureMb = QSpinBox()
        self.spinCaptureMb.setRange(0, 100000)
        self.spinCaptureMb.setSuffix(" MB")
        self.spinCaptureMb.setValue(int(self.cfg.get("capture_max_mb", 200)))
        self.spinCaptureMb.setToolTip("抓拍图占用超过此值时自动删旧图，0=不限制")
        self._add(grid, "抓拍图占用上限", self.spinCaptureMb, 4)
        self.spinCaptureDays = QSpinBox()
        self.spinCaptureDays.setRange(0, 3650)
        self.spinCaptureDays.setSuffix(" 天")
        self.spinCaptureDays.setValue(int(self.cfg.get("capture_keep_days", 90)))
        self.spinCaptureDays.setToolTip("抓拍图保留超过此天数后自动删除，0=不限制")
        self._add(grid, "抓拍图保留天数", self.spinCaptureDays, 5)
        self.refresh_storage()

    def pick_rec_dir(self):
        """弹出目录选择框；点「保存设置」后新录像才写入新目录。"""
        start = self.edRecDir.text().strip() or backend.REC_DIR
        path = QFileDialog.getExistingDirectory(self, "选择录像存储位置", start)
        if path:
            self.edRecDir.setText(os.path.abspath(path))

    def refresh_storage(self):
        try:
            import urllib.request
            with urllib.request.urlopen("http://127.0.0.1:8899/api/storage", timeout=3) as r:
                d = json.loads(r.read().decode("utf-8"))
            self.lblStorage.setText(
                "存储位置：%s\n当前占用：%.1f MB / 上限 %s MB（%d 个录像）" % (
                    cm.cfg.get("record_dir") or backend.REC_DIR,
                    d["total_mb"], d["limit_mb"], d["count"]))
        except Exception:
            self.lblStorage.setText("当前占用：查询失败")

    def clean_storage(self):
        try:
            import urllib.request
            req = urllib.request.Request("http://127.0.0.1:8899/api/storage/cleanup", data=b"{}",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
            QMessageBox.information(self, "提示", d.get("msg", "已清理"))
            self.refresh_storage()
        except Exception as e:
            QMessageBox.warning(self, "提示", "清理失败：%s" % e)

    def _build_schedule_section(self):
        grid = self._section("schedule", "定时布防")

        self.chkSchedule = QCheckBox("启用定时布防（自动开/关监测）")
        self.chkSchedule.setChecked(bool(self.cfg.get("schedule_enabled", False)))
        grid.addWidget(self.chkSchedule, 0, 0, 1, 2)

        self.edStart = QLineEdit(str(self.cfg.get("schedule_start", "22:00")))
        self.edEnd = QLineEdit(str(self.cfg.get("schedule_end", "06:00")))
        self._add(grid,"开始时间（HH:MM）", self.edStart, 1)
        self._add(grid,"结束时间（HH:MM）", self.edEnd, 2)
        grid.addWidget(QLabel("支持跨午夜，例如 22:00 到 06:00"), 3, 0, 1, 2)

    def _build_worktime_section(self):
        grid = self._section("worktime", "工作时间段标注（仅标注，不影响录像）")

        self.chkMarkOutside = QCheckBox("启用：按工作时段着色（工作内浅黄 / 时段外深灰）")
        self.chkMarkOutside.setChecked(bool(self.cfg.get("mark_outside_enabled", True)))
        grid.addWidget(self.chkMarkOutside, 0, 0, 1, 2)

        self.edWorkStart = QLineEdit(str(self.cfg.get("work_start", "08:00")))
        self.edWorkEnd = QLineEdit(str(self.cfg.get("work_end", "16:30")))
        self._add(grid, "工作时段开始（HH:MM）", self.edWorkStart, 1)
        self._add(grid, "工作时段结束（HH:MM）", self.edWorkEnd, 2)

        tip = QLabel("工作时段 = 工作日（周一至周五）在起止时间内；工作时段内标浅黄，非工作时段（周末/节假日/时间窗外）标深灰。仅做标注，录像照常进行。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#475467;font-size:12px;")
        grid.addWidget(tip, 3, 0, 1, 2)

        self.edExtraHolidays = QLineEdit(", ".join(self.cfg.get("work_extra_holidays", []) or []))
        self.edExtraHolidays.setPlaceholderText("例如 2026-12-25, 2026-12-31")
        self._add(grid, "额外放假日", self.edExtraHolidays, 4)
        self.edExtraWorkdays = QLineEdit(", ".join(self.cfg.get("work_extra_workdays", []) or []))
        self.edExtraWorkdays.setPlaceholderText("补班日，例如 2027-01-04")
        self._add(grid, "额外补班日", self.edExtraWorkdays, 5)

        tip2 = QLabel("已内置 2026 年国务院法定节假日与调休安排（含周末补班）；上面两项可补充其他年份。留空即只用内置表。")
        tip2.setWordWrap(True)
        tip2.setStyleSheet("color:#475467;font-size:12px;")
        grid.addWidget(tip2, 6, 0, 1, 2)

    @staticmethod
    def _parse_date_list(text):
        out = []
        for part in re.split(r"[,，\s]+", str(text or "")):
            part = part.strip()
            if re.match(r"^\d{4}-\d{2}-\d{2}$", part):
                out.append(part)
        return out

    def save(self):
        # 直接引用实时配置，避免对话框打开期间其它改动被旧快照覆盖
        c = cm.cfg
        # 摄像头设备：选择后立刻切换并生效
        try:
            device_path = self.cmbCamera.currentData() or ""
            if device_path != c.get("camera_device_path", ""):
                cm.switch_camera(device_path=device_path)
        except Exception:
            pass
        # 存储位置：校验目录可写后切换；已有录像不移动，下一段录像写入新目录
        new_dir = self.edRecDir.text().strip()
        if new_dir and new_dir != cm.cfg.get("record_dir"):
            ok, msg = backend.set_rec_dir(new_dir)
            if not ok:
                QMessageBox.warning(self, "提示", "存储位置设置失败：%s" % msg)
                return
            c["record_dir"] = cm.cfg["record_dir"]
        else:
            c["record_dir"] = cm.cfg.get("record_dir", backend.REC_DIR)
        c["detect_human"] = self.chkHuman.isChecked()
        c["face_filter"] = self.chkFaceFilter.isChecked()
        c["capture_faces_during_record"] = self.chkCapture.isChecked()
        c["auto_enroll_captured"] = self.chkEnroll.isChecked()
        c["sensitivity"] = {"低": "low", "标准": "standard", "高": "high"}.get(
            self.cmbSens.currentText(), "standard")
        c["min_people"] = self.cmbPeople.currentIndex() + 1
        c["overlay_face_label"] = self.chkOverlay.isChecked()
        c["pet_filter"] = self.chkPet.isChecked()
        c["pet_max_ratio"] = self.spinPetRatio.value()
        c["sface_enabled"] = self.chkSface.isChecked()
        c["sface_threshold"] = round(self.spinSfaceThr.value(), 2)
        cm.sface_enabled = c["sface_enabled"]
        # 只保留网格点选：矩形 ROI 强制关闭、复位全画面，避免旧配置继续生效
        c["roi_enabled"] = False
        c["roi_rect"] = [0.0, 0.0, 1.0, 1.0]
        c["roi_mask_png"] = self.mask_png
        for key, s in getattr(self, "thrSliders", {}).items():
            c[key] = s.value()
        c["max_storage_mb"] = self.spinStorage.value()
        c["capture_max_mb"] = self.spinCaptureMb.value()
        c["capture_keep_days"] = self.spinCaptureDays.value()
        c["schedule_enabled"] = self.chkSchedule.isChecked()
        c["schedule_start"] = self.edStart.text().strip() or "22:00"
        c["schedule_end"] = self.edEnd.text().strip() or "06:00"
        c["mark_outside_enabled"] = self.chkMarkOutside.isChecked()
        c["work_start"] = self.edWorkStart.text().strip() or "08:00"
        c["work_end"] = self.edWorkEnd.text().strip() or "16:30"
        c["work_extra_holidays"] = self._parse_date_list(self.edExtraHolidays.text())
        c["work_extra_workdays"] = self._parse_date_list(self.edExtraWorkdays.text())
        c["notify_include_snapshot"] = self.chkNotifyImage.isChecked()
        c["notify_image_base_url"] = self.edImageBase.text().strip()
        c["web_password"] = self.edWebPassword.text().strip()
        backend.save_config(c)
        cm.cfg.update(c)
        self.refresh_storage()
        QMessageBox.information(
            self, "提示",
            "设置已保存。\n当前存储位置：%s\n（已有录像仍在原位置，不会移动）" % c["record_dir"])



class BlacklistPage(QWidget):
    """人脸黑名单管理（作为抓拍中心标签页嵌入）。

    画像/壁画等误检人脸加入黑名单后，检测到相似脸不再抓拍、不再入库。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        tip = QLabel(
            "黑名单里的人脸一旦被检测到，会直接跳过：不抓拍、不入库。\n"
            "适合屏蔽墙上的画像、海报、壁画等被误当成真人的目标。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#475467;background:#f7f8fa;border-radius:5px;padding:8px;")
        layout.addWidget(tip)

        self.chkEnabled = QCheckBox("启用人脸黑名单")
        self.chkEnabled.setChecked(bool(cm.cfg.get("blacklist_enabled", True)))
        layout.addWidget(self.chkEnabled)

        self.list = QListWidget()
        self.list.setIconSize(QSize(48, 48))
        layout.addWidget(self.list, 1)

        bar = QHBoxLayout()
        for text, slot in (("删除选中", self.remove_selected),
                           ("清理历史误抓", self.clean_history)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bar.addWidget(b)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.reload()

    def reload(self):
        self.list.clear()
        for item in cm.list_blacklist():
            wi = QListWidgetItem("%s   (%s)" % (item["name"], item["time"]))
            wi.setData(Qt.UserRole, item["file"])
            p = os.path.join(backend.BLACKLIST_DIR, item["file"])
            if os.path.isfile(p):
                pix = QPixmap(p)
                if not pix.isNull():
                    wi.setIcon(QIcon(pix.scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            self.list.addItem(wi)

    def remove_selected(self):
        item = self.list.currentItem()
        if not item:
            QMessageBox.warning(self, "提示", "请先选择一项")
            return
        ok, msg = cm.remove_from_blacklist(item.data(Qt.UserRole))
        if ok:
            self.reload()
        else:
            QMessageBox.warning(self, "失败", msg)

    def clean_history(self):
        keep, removed = cm.clean_blacklist_captures()
        QMessageBox.information(
            self, "完成",
            "已清理 %d 条历史误抓记录。\n剩余抓拍记录 %d 条。" % (removed, keep))
        self.reload()

    def open_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(backend.BLACKLIST_DIR))

    def apply(self):
        """抓拍中心关闭时调用：保存黑名单启用状态。"""
        cm.cfg["blacklist_enabled"] = self.chkEnabled.isChecked()
        backend.save_config(cm.cfg)


# ---------------------------------------------------------------- 今日活动时间轴
class TimelineWidget(QWidget):
    """24 小时横条时间轴：浅黄=工作时段、深灰=时段外、红色=有人时段，底部彩条=事件；选中录像后所属时段变蓝。"""
    segmentClicked = pyqtSignal(str)  # 时段开始时间 "HH:MM:SS"（保留兼容）
    eventClicked = pyqtSignal(dict)   # 事件记录
    timeClicked = pyqtSignal(float)   # 点击位置对应的当天秒数 0~86400

    EVENT_COLORS = {
        "human": "#52c41a",
        "stranger": "#fa8c16",
        "blacklist": "#722ed1",
        "manual": "#1890ff",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ranges = []  # [{"start":"HH:MM:SS","end":"HH:MM:SS","minutes":x}]
        self.events = []
        self.off_ranges = []  # 工作时段外的分钟区间 [(start_min, end_min)] → 深灰
        self.in_ranges = []   # 工作时段内的分钟区间（补集）→ 浅黄
        self.mark_enabled = True  # 标注功能开关；关闭时全部不标
        self.highlight = None  # {"hms","end","seg_start","seg_end"}
        self.setFixedHeight(38)
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self.setStyleSheet("background:#ffffff;border:1px solid #e3e7ec;border-radius:4px;")

    def set_ranges(self, ranges):
        self.ranges = ranges or []
        self.update()

    def set_events(self, events):
        self.events = events or []
        self.update()

    def set_off_ranges(self, ranges, enabled=True):
        self.mark_enabled = bool(enabled)
        self.off_ranges = (ranges or []) if self.mark_enabled else []
        # 工作时段内 = 全天减去非工作区间（补集），用于给工作时间标浅黄
        self.in_ranges = []
        if self.mark_enabled:
            cur = 0
            for a, b in sorted(self.off_ranges):
                if a > cur:
                    self.in_ranges.append((cur, a))
                cur = max(cur, b)
            if cur < 1440:
                self.in_ranges.append((cur, 1440))
        self.update()

    @staticmethod
    def _sec(hms):
        try:
            v = [int(x) for x in str(hms).split(":")]
            return v[0] * 3600 + v[1] * 60 + (v[2] if len(v) > 2 else 0)
        except Exception:
            return None

    def _is_off_min(self, minute):
        """某分钟是否落在工作时段外。"""
        return any(a <= minute < b for a, b in self.off_ranges)

    def _is_in_min(self, minute):
        """某分钟是否落在工作时段内。"""
        return any(a <= minute < b for a, b in self.in_ranges)

    def set_highlight(self, hms=None, end_hms=None, seg=None):
        """hms：选中录像的开始时刻；seg：它所属的今日有人时段 dict 或 None。"""
        if not hms:
            self.highlight = None
        else:
            self.highlight = {
                "hms": hms, "end": end_hms,
                "seg_start": str(seg.get("start", "")) if seg else None,
                "seg_end": str(seg.get("end", "")) if seg else None,
            }
        self.update()

    def paintEvent(self, ev):
        from PyQt5.QtGui import QPainter
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#f7f8fa"))
        # 小时刻度：0/6/12/18/24
        for hh in (0, 6, 12, 18, 24):
            x = int(w * hh / 24.0)
            p.setPen(QColor("#c9d0da"))
            p.drawLine(x, 0, x, h)
            if hh < 24:
                p.setPen(QColor("#8a95a5"))
                p.drawText(x + 2, 12, "%02d" % hh)
        # 有人时段（红色）；被选中的录像所属时段改为蓝色高亮
        p.fillRect(0, 16, w, 10, QColor("#e8ebef"))
        # 配色对调：工作时段内标浅黄，工作时段外（周末/节假日/时间窗外）标深灰
        # 功能关闭（mark_enabled=False）时区间均为空，保持中性灰底不标注。
        for a, b in self.in_ranges:   # 工作时段内 → 浅黄
            x0 = int(w * a / 1440.0)
            x1 = int(w * b / 1440.0)
            p.fillRect(x0, 16, max(1, x1 - x0), 10, QColor("#ffe082"))
            p.fillRect(x0, 28, max(1, x1 - x0), 7, QColor("#ffe082"))
        for a, b in self.off_ranges:  # 工作时段外 → 深灰
            x0 = int(w * a / 1440.0)
            x1 = int(w * b / 1440.0)
            p.fillRect(x0, 16, max(1, x1 - x0), 10, QColor("#8c95a3"))
            p.fillRect(x0, 28, max(1, x1 - x0), 7, QColor("#8c95a3"))
        hl = self.highlight or {}
        hl_s, hl_e = hl.get("seg_start"), hl.get("seg_end")
        for r in self.ranges:
            try:
                sh, sm, _ = [int(v) for v in str(r.get("start", "")).split(":")]
                eh, em, _ = [int(v) for v in str(r.get("end", "")).split(":")]
            except Exception:
                continue
            x0 = int(w * (sh * 60 + sm) / 1440.0)
            x1 = int(w * (eh * 60 + em) / 1440.0)
            if x1 <= x0:
                x1 = x0 + 2
            is_hl = (hl_s is not None
                     and str(r.get("start", "")) == hl_s
                     and str(r.get("end", "")) == hl_e)
            if is_hl:
                # 蓝色描边 + 蓝色实心，和其余红色时段明显区分
                p.fillRect(x0 - 1, 13, max(4, x1 - x0) + 2, 16, QColor("#2f7de1"))
                p.fillRect(x0, 16, max(2, x1 - x0), 10, QColor("#5aa0f2"))
            else:
                # 红色竖条只表示“有人活动”，与工作/非工作无关；时段信息由底色（浅黄/深灰）承载
                p.fillRect(x0, 16, max(2, x1 - x0), 10, QColor("#f5222d"))
        # 选中录像：整轴一条定位竖线 + 顶部三角指针，精确指出片段开始时刻
        hms = hl.get("hms")
        if hms:
            sec = self._sec(hms)
            end_sec = self._sec(hl.get("end") or hms)
            if sec is not None:
                x = int(w * sec / 86400.0)
                # 片段自身的极细区间（通常只有几秒，用半透明蓝色带轻微加宽）
                if end_sec is not None and end_sec > sec:
                    x2 = max(x + 2, int(w * end_sec / 86400.0))
                    p.fillRect(x, 16, x2 - x, 10, QColor("#2f7de1"))
                p.setPen(QColor("#0b4fd8"))
                p.drawLine(x, 0, x, h)
                p.setBrush(QColor("#0b4fd8"))
                p.setPen(Qt.NoPen)
                from PyQt5.QtGui import QPolygon
                from PyQt5.QtCore import QPoint
                p.drawPolygon(QPolygon([QPoint(x - 5, 0), QPoint(x + 5, 0), QPoint(x, 7)]))
        # 事件彩条：不同事件类型用不同颜色，点击可跳到录像对应秒数
        for ev in self.events:
            t = str(ev.get("time", ""))
            if len(t) < 19:
                continue
            sec = self._sec(t[11:19])
            if sec is None:
                continue
            x = int(w * sec / 86400.0)
            color = QColor(self.EVENT_COLORS.get(ev.get("kind", ""), "#8c8c8c"))
            p.fillRect(x, 28, max(2, int(w / 1440.0)), 7, color)
        p.end()

    def mousePressEvent(self, ev):
        x = ev.pos().x()
        w = self.width()
        # 优先命中底部事件彩条（容差 6px）
        if ev.pos().y() >= 26:
            best_ev, best_ev_d = None, None
            for event in self.events:
                t = str(event.get("time", ""))
                if len(t) < 19:
                    continue
                sec = self._sec(t[11:19])
                if sec is None:
                    continue
                ex = int(w * sec / 86400.0)
                d = abs(x - ex)
                if d <= 6 and (best_ev_d is None or d < best_ev_d):
                    best_ev, best_ev_d = event, d
            if best_ev is not None:
                self.eventClicked.emit(best_ev)
                return
        # 点击任意色块（浅黄/深灰/红色有人时段）→ 按点击位置换算成当天时刻，
        # 由主窗口定位到该时刻对应的录像并打开播放。
        sec_of_day = max(0.0, min(86400.0, x / float(w) * 86400.0)) if w > 0 else 0.0
        self.timeClicked.emit(sec_of_day)
        # 保留旧信号：命中某个有人时段时仍发该时段起点，便于兼容旧连接
        hit, best = None, None
        for r in self.ranges:
            try:
                sh, sm, ss = [int(v) for v in str(r.get("start", "")).split(":")]
                eh, em, es = [int(v) for v in str(r.get("end", "")).split(":")]
            except Exception:
                continue
            s = (sh * 60 + sm) / 1440.0
            e = (eh * 60 + em) / 1440.0
            if s <= x / float(w) <= e:
                hit, best = r, None
                break
        if hit:
            self.segmentClicked.emit(str(hit.get("start", "")))


# ---------------------------------------------------------------- 主窗口
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # 贴边隐藏状态必须在任何 setGeometry/resize/show 之前初始化：
        # Qt 在构造早期就可能派发 moveEvent/changeEvent，晚赋值会导致 AttributeError 崩溃。
        self._edge_hidden = None      # 当前藏在哪条边：left/right/top/bottom
        self._normal_geom = None      # 隐藏前的窗口几何
        self._last_move_ts = 0.0      # 最近一次窗口移动时间（判定用户拖动）
        self._edge_busy = False
        self._edge_hide_ts = 0.0
        self._edge_ready = False      # 构造未完成前忽略拖动判定
        self._edge_timers_paused = False
        self._timer_intervals = {}
        self.setWindowTitle("摄像头录像控制台")
        # 纯白不透明背景：关闭窗口透明属性，保留系统标题栏，
        # 因此最小化/拖动/任意缩放仍可正常使用。
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.resize(536, 780)
        # 允许窗口自由拖动缩放：布局的最小尺寸提示约 622x815 会把窗口撑住，
        # 显式设一个较小下限，让用户能拖到任意大小（预览按比例缩放填充）。
        self.setMinimumSize(360, 300)
        # 恢复上次关闭时的窗口位置与大小（关闭时由 _save_geometry 写入）
        self._restore_geometry()

        # 贴边隐藏已按用户要求取消：不再启动检测定时器，窗口拖到屏幕边缘不会再自动藏起。
        # 相关方法(_check_edge_state/_hide_to_edge/_restore_from_edge)全部保留，
        # 日后若需恢复，把下面 start(150) 的注释去掉即可。
        self._edgeTimer = QTimer(self)
        self._edgeTimer.timeout.connect(self._check_edge_state)
        # self._edgeTimer.start(150)   # 已禁用：贴边隐藏
        self._edge_ready = True

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # 顶部按钮：录像 / 打开目录(下拉) / 设置中心，一行排列
        bar = QHBoxLayout()
        self.btnStart = QPushButton("● 录像开始")
        self.btnStart.setObjectName("btnStart")
        bar.addWidget(self.btnStart)
        btnDir = QPushButton("打开目录 ▾")
        menuDir = QMenu(self)
        menuDir.addAction("录像目录", self.open_rec_dir)
        menuDir.addAction("抓拍目录（人脸）", self.open_capture_dir)
        menuDir.addAction("事件快照目录", self.open_snapshot_dir)
        menuDir.addAction("人脸黑名单目录", self.open_blacklist_dir)
        btnDir.setMenu(menuDir)
        bar.addWidget(btnDir)
        btnSettings = QPushButton("⚙ 设置中心")
        btnSettings.clicked.connect(self.open_settings)
        bar.addWidget(btnSettings)
        # 场景模式功能已取消：检测参数统一在设置中心手动配置
        root.addLayout(bar)

        # 检测与识别选项已移入「设置中心」，主窗口不再显示

        # 状态 + 画面（左右横排：状态区单列紧凑，画面区自适应）
        content = QHBoxLayout()
        statusBox = QGroupBox("当前状态")
        # 状态区固定宽度：否则长文件名/识别结果会撑宽状态区，把画面挤得左右跳动。
        # 左侧收窄 1cm（96DPI ≈ 38px：210 → 172），右侧画面区随之加宽 1cm。
        statusBox.setFixedWidth(172)
        form = QGridLayout(statusBox)
        self.labels = {}
        rows = [
            ("当前文件", "curFile"), ("本段时长", "duration"), ("已录片段", "segments"),
            ("已占用", "used"), ("磁盘剩余", "free"), ("人体检测", "human"),
            ("移动侦测", "motion"), ("所需人数", "people"), ("画面人数", "faces"),
            ("识别结果", "recognize"), ("抓拍人脸", "captured"), ("自动入库", "enrolled"),
            ("黑名单拦截", "blacklistHits"),
        ]
        for i, (title, key) in enumerate(rows):
            form.addWidget(QLabel(title), i, 0)
            lab = QLabel("—")
            lab.setAlignment(Qt.AlignRight)
            form.addWidget(lab, i, 1)
            self.labels[key] = lab
        self.errLabel = QLabel("")
        self.errLabel.setStyleSheet("color:#d4380d;")
        self.errLabel.setWordWrap(True)
        form.addWidget(self.errLabel, len(rows), 0, 1, 2)
        content.addWidget(statusBox)

        videoBox = QGroupBox("实时画面")
        vlayout = QVBoxLayout(videoBox)
        vhead = QHBoxLayout()
        self.recLabel = QLabel("● 预览中")
        self.recLabel.setObjectName("recLabel")
        self.detectChip = QLabel("未检测到人")
        self.detectChip.setObjectName("detectChip")
        vhead.addWidget(self.recLabel)
        vhead.addWidget(self.detectChip)
        vhead.addStretch(1)
        vlayout.addLayout(vhead)
        self.videoLabel = QLabel("摄像头画面加载中…")
        self.videoLabel.setObjectName("videoLabel")
        self.videoLabel.setAlignment(Qt.AlignCenter)
        self.videoLabel.setMinimumSize(160, 120)
        self.videoLabel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # 让预览标签吃满整个画面区（去掉原先底部的 addStretch，避免留白）
        vlayout.addWidget(self.videoLabel, 1)
        videoBox.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content.addWidget(videoBox, 1)
        root.addLayout(content, 1)

        # 今日活动：24 小时时间轴 + 时段摘要
        tlBox = QGroupBox("今日活动")
        tlLay = QVBoxLayout(tlBox)
        self.timelineLabel = QLabel("加载中…")
        self.timelineLabel.setStyleSheet("color:#475467;font-size:12px;")
        self.timelineLabel.setWordWrap(True)
        tlLay.addWidget(self.timelineLabel)
        self.timeline = TimelineWidget()
        self.timeline.timeClicked.connect(self.jump_to_time)
        self.timeline.eventClicked.connect(self.jump_to_event)
        tlLay.addWidget(self.timeline)
        self.timelineSelLabel = QLabel("")
        self.timelineSelLabel.setStyleSheet("color:#0b4fd8;font-size:12px;font-weight:bold;padding:2px 0;")
        self.timelineSelLabel.setWordWrap(True)
        self.worktimeLegend = QLabel(
            '<span style="color:#e6b800;font-size:14px;">■</span>'
            '<span style="color:#8a6d00;">浅黄 = 工作时段内（%s-%s）</span>　'
            '<span style="color:#8c95a3;font-size:14px;">■</span>'
            '<span style="color:#5c6672;">深灰 = 工作时段外（周末/法定节假日/时段外）</span>' % (
                cm.cfg.get("work_start", "08:00"), cm.cfg.get("work_end", "16:30")))
        self.worktimeLegend.setStyleSheet("font-size:11px;padding:1px 0;")
        self.worktimeLegend.setTextFormat(Qt.RichText)
        self.worktimeLegend.setWordWrap(True)
        tlLay.addWidget(self.worktimeLegend)
        tlLay.addWidget(self.timelineSelLabel)
        root.addWidget(tlBox)

        # 录像列表（双击预览）
        listBox = QGroupBox("录像列表（双击预览）")
        llayout = QVBoxLayout(listBox)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["时间", "文件名", "大小", "时长", "识别人物"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.doubleClicked.connect(self.play_selected)
        self.table.itemSelectionChanged.connect(self.on_recording_selected)
        llayout.addWidget(self.table)
        root.addWidget(listBox, 1)

        # 底部（仅保留局域网地址）
        netrow = QHBoxLayout()
        netrow.addStretch(1)
        self.netLabel = QLabel("局域网 http://%s:8899" % backend.lan_ip())
        self.netLabel.setStyleSheet("color:#2f7de1;")
        netrow.addWidget(self.netLabel)
        root.addLayout(netrow)

        # 事件
        self.btnStart.clicked.connect(self.toggle_recording)
        # 删除全部录像快捷键：Ctrl+Shift+Delete（带二次确认，防误触）
        QShortcut(QKeySequence("Ctrl+Shift+Delete"), self, self.clear_all_recordings)

        self.timerVideo = QTimer(self)
        self.timerVideo.timeout.connect(self.update_video)
        self.timerVideo.start(100)
        self.timerStatus = QTimer(self)
        self.timerStatus.timeout.connect(self.update_status)
        self.timerStatus.start(1000)
        self.timerList = QTimer(self)
        self.timerList.timeout.connect(self.refresh_recordings)
        self.timerList.start(5000)
        self.timerTimeline = QTimer(self)
        self.timerTimeline.timeout.connect(self.refresh_timeline)
        self.timerTimeline.start(30000)
        # 第二次双击桌面图标时：后端收到 /api/raise_window 会置标志，这里轮询并唤起窗口
        self.timerRaise = QTimer(self)
        self.timerRaise.timeout.connect(self._check_raise_request)
        self.timerRaise.start(400)
        self._timer_intervals = {
            "video": self.timerVideo.interval(),
            "status": self.timerStatus.interval(),
            "list": self.timerList.interval(),
            "timeline": self.timerTimeline.interval(),
        }
        # 默认启动即开始录像
        cm.start_recording()
        self.update_status()
        self.refresh_recordings()
        self.refresh_timeline()

    # ---- 窗口贴边隐藏（保留标题栏；拖到边缘藏起，碰边缘或点任务栏唤回）----
    EDGE_STRIP = 4      # 隐藏后留在屏幕内的细边像素
    EDGE_TRIGGER = 12   # 鼠标进入这个范围就唤回
    EDGE_SNAP = 14      # 窗口离屏幕边缘多近算“贴边”（放宽，任务栏/面板也能触发）
    EDGE_DRAG_WINDOW = 6.0  # 拖动结束后多久内贴边仍算有效

    def _screen_geometry(self):
        """返回窗口所在屏幕的几何（多显示器时以窗口当前位置为准）。"""
        try:
            return QApplication.desktop().screenGeometry(self)
        except Exception:
            return QApplication.desktop().screenGeometry()

    def _available_geometry(self):
        """返回工作区几何（扣除任务栏/面板），底部和顶部贴边要靠它判定。"""
        try:
            return QApplication.desktop().availableGeometry(self)
        except Exception:
            return QApplication.desktop().availableGeometry()

    def _save_geometry(self):
        """关闭时记住窗口位置/大小/最大化状态（含窗口框架，Qt saveGeometry 不会漂移）。"""
        try:
            with open(GEOM_FILE, "w", encoding="utf-8") as f:
                json.dump({"geom": bytes(self.saveGeometry()).hex()}, f)
        except Exception:
            pass

    def _restore_geometry(self):
        """启动时恢复到上次关闭前的位置与大小；越界或文件损坏则忽略用默认值。"""
        try:
            if not os.path.isfile(GEOM_FILE):
                return
            with open(GEOM_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw = bytes.fromhex(data.get("geom", ""))
            if not raw:
                return
            ba = QByteArray(raw)
            # 先试恢复，再检查是否落在某个屏幕工作区内（防止换分辨率/拔显示器后窗口跑到屏幕外）
            if not self.restoreGeometry(ba):
                return
            g = self.geometry()
            desk = QApplication.desktop()
            ok = False
            for i in range(desk.screenCount()):
                ag = desk.availableGeometry(i)
                # 至少 160x120 落在工作区内，且窗口左上角不被完全推出屏幕
                if g.intersects(ag) and min(g.right(), ag.right()) - max(g.left(), ag.left()) >= 160 \
                        and min(g.bottom(), ag.bottom()) - max(g.top(), ag.top()) >= 120:
                    ok = True
                    break
            if not ok:
                self.setGeometry(0, 0, 536, 780)
        except Exception:
            pass

    def moveEvent(self, ev):
        super().moveEvent(ev)
        if getattr(self, "_edge_ready", False) \
                and not getattr(self, "_edge_busy", False) \
                and not getattr(self, "_edge_hidden", None):
            self._last_move_ts = time.time()

    def showEvent(self, ev):
        super().showEvent(ev)
        # 最小化时不唤回，尊重用户的 minimize 操作
        if self.isMinimized():
            return
        # 点任务栏图标唤回：窗口处于隐藏态且不是我们自己触发的 show
        if getattr(self, "_edge_hidden", None) and not getattr(self, "_edge_busy", False) \
                and time.time() - getattr(self, "_edge_hide_ts", 0) > 1.0:
            QTimer.singleShot(0, self._restore_from_edge)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if not getattr(self, "_edge_hidden", None) or getattr(self, "_edge_busy", False):
            return
        # 用户点最小化按钮时 Qt 会发 WindowStateChange，此时窗口真的处于最小化态。
        # 不能把它当成“点任务栏唤回”而立刻弹回来，否则最小化永远失效。
        if self.isMinimized():
            return
        if time.time() - getattr(self, "_edge_hide_ts", 0) <= 1.0:
            return
        # 点任务栏激活 / 从最小化恢复 → 唤回；真正的最小化已在上面排除
        if ev.type() in (QEvent.WindowActivate, QEvent.WindowStateChange):
            QTimer.singleShot(0, self._restore_from_edge)

    def _check_raise_request(self):
        """轮询后端的唤起窗口请求：程序已运行时双击桌面图标，把窗口显示并激活。"""
        try:
            if not backend.consume_raise_request():
                return
            # 从最小化/隐藏态恢复并置前
            self.showNormal()
            self.raise_()
            self.activateWindow()
        except Exception:
            pass

    def _check_edge_state(self):
        """定时检查：拖到边缘则藏起；鼠标碰到细边则弹出。"""
        # 用户已最小化：跳过贴边判定，否则 _hide_to_edge 里的 show() 会把最小化撤销
        if self.isMinimized():
            return
        now = time.time()
        sg = self._screen_geometry()
        edge = self._edge_hidden

        if edge:
            # 刚藏起时给个冷却，避免鼠标本就在边缘触发带内导致瞬间又弹出
            if now - getattr(self, "_edge_hide_ts", 0) < 0.8:
                return
            # 已隐藏：鼠标碰到藏入那一侧的屏幕边缘触发带 → 弹出
            p = QCursor.pos()
            t = self.EDGE_TRIGGER
            in_y = sg.top() <= p.y() <= sg.bottom()
            hit_left = sg.left() <= p.x() <= sg.left() + t
            hit_right = sg.right() - t <= p.x() <= sg.right()
            if edge == "left":
                hit = in_y and hit_left
            elif edge == "right":
                hit = in_y and hit_right
            elif edge == "top":
                hit = sg.top() <= p.y() <= sg.top() + t and sg.left() <= p.x() <= sg.right()
            else:  # bottom
                hit = sg.bottom() - t <= p.y() <= sg.bottom() and sg.left() <= p.x() <= sg.right()
            if hit:
                self._restore_from_edge()
            return

        # 未隐藏：拖动过 + 鼠标已松开 + 贴边 → 藏起
        if self.isMaximized():
            return
        g = self.geometry()
        s = self.EDGE_SNAP
        # 同时按整屏和工作区判定：有任务栏/面板时，窗口只能贴到工作区边缘，
        # 只看整屏会让上下边缘永远差一个任务栏高度，导致贴边失效。
        ag = self._available_geometry()
        hit = None
        for ref in (sg, ag):
            if ref is None:
                continue
            if abs(g.left() - ref.left()) <= s:
                hit = "left"
            elif abs(g.right() - ref.right()) <= s:
                hit = "right"
            elif abs(g.top() - ref.top()) <= s:
                hit = "top"
            elif abs(g.bottom() - ref.bottom()) <= s:
                hit = "bottom"
            if hit:
                break
        if not hit:
            return
        if QApplication.mouseButtons() != Qt.NoButton:
            # 拖动过程中贴边时持续刷新时间，松手后再隐藏
            self._last_move_ts = now
            return
        if now - getattr(self, "_last_move_ts", 0.0) > self.EDGE_DRAG_WINDOW:
            return
        self._hide_to_edge(hit, sg)

    def _hide_to_edge(self, edge, sg):
        g = self.geometry()
        self._normal_geom = QRect(g)
        self._edge_hidden = edge
        self._edge_hide_ts = time.time()
        self._edge_busy = True
        try:
            # 隐藏期间置顶，保证屏幕边缘那条细边不被其他窗口盖住
            self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
            e = self.EDGE_STRIP
            if edge == "left":
                self.setGeometry(sg.left() - g.width() + e, g.top(), g.width(), g.height())
            elif edge == "right":
                self.setGeometry(sg.right() - e, g.top(), g.width(), g.height())
            elif edge == "top":
                self.setGeometry(g.left(), sg.top() - g.height() + e, g.width(), g.height())
            else:  # bottom
                self.setGeometry(g.left(), sg.bottom() - e, g.width(), g.height())
            self.show()
        finally:
            self._edge_busy = False
        self._pause_timers_for_edge()

    def _restore_from_edge(self):
        if not self._edge_hidden:
            return
        edge = self._edge_hidden
        sg = self._screen_geometry()
        g = QRect(self._normal_geom or self.geometry())
        # 从边缘往里挪一点，避免弹出后又立刻被判定贴边
        inset = 24
        if edge == "left":
            g.moveLeft(max(sg.left() + inset, g.left()))
        elif edge == "right":
            g.moveRight(min(sg.right() - inset, g.right()))
        elif edge == "top":
            g.moveTop(max(sg.top() + inset, g.top()))
        else:  # bottom
            g.moveBottom(min(sg.bottom() - inset, g.bottom()))
        self._edge_hidden = None
        self._edge_busy = True
        try:
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowStaysOnTopHint)
            self.setGeometry(g)
            self.show()
            self.raise_()
            self.activateWindow()
        finally:
            self._edge_busy = False
        self._resume_timers_from_edge()
        self._last_move_ts = 0.0

    def _pause_timers_for_edge(self):
        """贴边隐藏后降负载：预览降到 1fps 但绝不停止，避免恢复路径遗漏导致黑屏。"""
        if getattr(self, "_edge_timers_paused", False):
            return
        self._edge_timers_paused = True
        # 关键：不要 stop() timerVideo。之前完全停掉后，若窗口通过任务栏等
        # 非 _restore_from_edge 路径显示出来，预览定时器就再也不会启动，画面永远黑屏。
        # 降频到 1fps 既省资源，又保证任何情况下画面都能自愈恢复。
        self.timerVideo.setInterval(1000)
        self.timerStatus.stop()
        self.timerStatus.start(5000)
        self.timerList.stop()
        self.timerList.start(30000)
        self.timerTimeline.stop()
        self.timerTimeline.start(120000)

    def _resume_timers_from_edge(self):
        """从边缘恢复：还原定时器间隔并立即刷新一次预览。"""
        if not getattr(self, "_edge_timers_paused", False):
            return
        self._edge_timers_paused = False
        iv = getattr(self, "_timer_intervals", {})
        self.timerStatus.stop()
        self.timerStatus.start(iv.get("status", 1000))
        self.timerList.stop()
        self.timerList.start(iv.get("list", 5000))
        self.timerTimeline.stop()
        self.timerTimeline.start(iv.get("timeline", 30000))
        self.timerVideo.setInterval(iv.get("video", 100))
        if not self.timerVideo.isActive():
            self.timerVideo.start()
        self.update_video()

    def refresh_timeline(self):
        """直接调用后端纯函数，显示今日有人时段与事件彩条（不再绕 HTTP）。"""
        try:
            d = backend.compute_timeline()
            ranges = d.get("ranges", [])
            total = d.get("total_minutes", 0)
            self.timeline.set_ranges(ranges)
            self.timeline.set_off_ranges(
                backend.work_off_ranges(),
                enabled=bool(cm.cfg.get("mark_outside_enabled", True)))
            events = backend.load_events(limit=200)
            self.timeline.set_events(events)
            self.on_recording_selected()  # ranges 刷新后重算选中片段的变色段
            if ranges:
                segs = "、".join("%s-%s(%g分)" % (r["start"][:5], r["end"][:5], r["minutes"])
                                for r in ranges[:6])
                if len(ranges) > 6:
                    segs += " 等 %d 段" % len(ranges)
                self.timelineLabel.setText(
                    "今日有人 %d 段，共 %g 分钟：%s（点色块播放对应录像；底部彩条为事件）" % (
                        len(ranges), total, segs))
            else:
                self.timelineLabel.setText("今日暂无有人活动记录（底部彩条为事件）")
        except Exception as e:
            self.timelineLabel.setText("今日活动：查询失败（%s）" % e)

    def jump_to_time(self, sec_of_day):
        """点击时间轴任意色块：定位到该时刻对应的今日录像，选中并打开播放。

        优先找覆盖点击时刻的录像（并 seek 到点击秒数），否则找开始时刻最接近的录像。
        """
        today = datetime.now().strftime("%Y-%m-%d")
        t = int(max(0, min(86400, sec_of_day)))
        # 从录像列表收集今日录像：日期由 📅 分隔行给出，时刻在第 0 列（可能带 ■前缀）
        day = None
        cands = []  # (row, start_sec, dur_sec, filename)
        for row in range(self.table.rowCount()):
            c0 = self.table.item(row, 0)
            if not c0:
                continue
            txt = c0.text().strip()
            if txt.startswith("📅"):
                day = txt.replace("📅", "").strip()
                continue
            if day != today:
                continue
            c1 = self.table.item(row, 1)
            if not c1:
                continue
            fname = c1.data(Qt.UserRole) or c1.text()
            m = re.search(r"(\d{2}):(\d{2}):(\d{2})", txt)
            if not m:
                continue
            start = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            c3 = self.table.item(row, 3)
            dur = self._hms_to_sec(c3.text()) if c3 else 0
            cands.append((row, start, int(dur or 0), fname))
        if not cands:
            QMessageBox.information(self, "提示", "今日暂无可播放的录像。")
            return
        # 覆盖点击时刻的录像优先（取开始最晚但仍覆盖的那段）
        cover = [c for c in cands if c[1] <= t <= c[1] + max(c[2], 2)]
        if cover:
            chosen = max(cover, key=lambda c: c[1])
            seek = max(0.0, t - chosen[1])
        else:
            chosen = min(cands, key=lambda c: abs(c[1] - t))
            seek = 0.0
        row, start, dur, fname = chosen
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        self.play_file(fname, seek_sec=seek)

    def jump_to_segment(self, start_hms):
        """点击时间轴红色时段：跳到录像列表里该时刻附近的录像并选中。"""
        if not start_hms:
            return
        today = datetime.now().strftime("%Y-%m-%d")
        target = datetime.strptime(today + " " + start_hms, "%Y-%m-%d %H:%M:%S")
        best_row, best_diff = None, None
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if not item or not item.data(Qt.UserRole):
                continue  # 跳过日期分隔行
            try:
                t = datetime.strptime(today + " " + item.text(), "%Y-%m-%d %H:%M:%S")
            except Exception:
                continue
            diff = abs((t - target).total_seconds())
            if best_diff is None or diff < best_diff:
                best_row, best_diff = row, diff
        if best_row is not None:
            self.table.selectRow(best_row)
            self.table.scrollToItem(self.table.item(best_row, 0))
        else:
            QMessageBox.information(self, "提示", "该时段没有找到对应录像。")

    def jump_to_event(self, event):
        """点击事件彩条：选中对应录像，并打开播放器跳到事件发生的秒数。"""
        time_str = str(event.get("time", ""))
        if len(time_str) < 19:
            return
        self.jump_to_segment(time_str[11:19])
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 1)
        if not item:
            return
        filename = item.data(Qt.UserRole) or item.text()
        seek = 0.0
        try:
            meta_path = backend.find_meta_path(filename + ".json")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            start = datetime.strptime(meta.get("start", ""), "%Y-%m-%d %H:%M:%S")
            when = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            seek = max(0.0, (when - start).total_seconds())
        except Exception:
            seek = 0.0
        self.play_file(filename, seek_sec=seek)

    # ---- 录像列表 ↔ 时间轴 双向联动 ----
    @staticmethod
    def _hms_to_sec(s):
        try:
            v = [int(x) for x in str(s).split(":")]
            if len(v) == 3:
                return v[0] * 3600 + v[1] * 60 + v[2]
            if len(v) == 2:
                return v[0] * 60 + v[1]
        except Exception:
            pass
        return None

    @staticmethod
    def _sec_to_hms(sec):
        sec = int(max(0, sec)) % 86400
        return "%02d:%02d:%02d" % (sec // 3600, (sec % 3600) // 60, sec % 60)

    def _selected_recording_info(self):
        """返回 (日期, 开始时刻 HH:MM:SS, 时长秒)，日期分隔行返回 None。"""
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if not item:
            return None
        hms = item.text().strip()
        if hms.startswith("📅"):
            return None
        dur_item = self.table.item(row, 3)
        dur_sec = self._hms_to_sec(dur_item.text()) if dur_item else 0
        # 向上找最近的日期分隔行（列表按日期分组）
        date_str = datetime.now().strftime("%Y-%m-%d")
        for r in range(row, -1, -1):
            it = self.table.item(r, 0)
            if it and it.text().startswith("📅"):
                date_str = it.text().replace("📅", "").strip()
                break
        return date_str, hms, int(dur_sec or 0)

    def _find_segment(self, hms):
        """找到包含该时刻的今日有人时段；找不到时取最接近的一段（容差 3 分钟）。"""
        sec = self._hms_to_sec(hms)
        if sec is None:
            return None
        best, best_d = None, None
        for r in self.timeline.ranges:
            s = self._hms_to_sec(r.get("start", ""))
            e = self._hms_to_sec(r.get("end", ""))
            if s is None or e is None:
                continue
            if s <= sec <= e:
                return r
            d = min(abs(sec - s), abs(sec - e))
            if best_d is None or d < best_d:
                best, best_d = r, d
        return best if (best_d is not None and best_d <= 180) else None

    def on_recording_selected(self):
        """单击选中录像片段 → 时间轴上把所属时段变色 + 竖线定位。"""
        info = self._selected_recording_info()
        if not info:
            self.timeline.set_highlight(None)
            self.timelineSelLabel.setText("")
            return
        date_str, hms, dur_sec = info
        today = datetime.now().strftime("%Y-%m-%d")
        dur_txt = self._sec_to_hms(dur_sec) if dur_sec else "不足 1 秒"
        if date_str != today:
            self.timeline.set_highlight(None)
            self.timelineSelLabel.setText(
                "已选 %s %s（时长 %s），是 %s 的录像；时间轴只显示今日，暂不标记。"
                % (date_str, hms, dur_txt, date_str))
            return
        sec = self._hms_to_sec(hms) or 0
        end_hms = self._sec_to_hms(sec + dur_sec)
        seg = self._find_segment(hms)
        self.timeline.set_highlight(hms, end_hms, seg)
        if seg:
            self.timelineSelLabel.setText(
                "已选 %s（时长 %s）→ 属于 %s~%s 有人时段，上方时间轴已用蓝色标出"
                % (hms, dur_txt, str(seg.get("start", ""))[:5], str(seg.get("end", ""))[:5]))
        else:
            self.timelineSelLabel.setText(
                "已选 %s（时长 %s）→ 上方时间轴已用竖线定位该片段"
                % (hms, dur_txt))

    def toggle_recording(self):
        """单个按钮切换录像：录像中->结束，否则->开始。"""
        if cm.status()["recording"]:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        cm.start_recording()
        self.update_status()

    def stop_recording(self):
        cm.stop_recording()
        QTimer.singleShot(300, self.refresh_recordings)
        self.update_status()

    def capture_face(self):
        frame = cm.get_frame_copy()
        if frame is None:
            QMessageBox.warning(self, "提示", "摄像头未就绪")
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = cm.detect_faces(gray)
        if not rects:
            QMessageBox.information(self, "提示", "当前画面未检测到人脸")
            return
        n = cm.capture_faces([(int(x), int(y), int(w), int(h), "陌生人")
                              for x, y, w, h in rects], frame, force=True)
        QMessageBox.information(self, "提示", "已抓拍 %d 张人脸信息" % n)
        self.update_status()

    def snapshot(self):
        frame = cm.get_frame_copy()
        if frame is None:
            QMessageBox.warning(self, "提示", "摄像头未就绪")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存截图", "snapshot.jpg", "JPEG (*.jpg)")
        if path:
            cv2.imwrite(path, frame)
            QMessageBox.information(self, "提示", "已保存：" + path)

    def update_video(self):
        # 保持摄像头画面的原始宽高比：宽度仍随窗口充满，
        # 高度按帧的原始比例换算（h/w），画面完整显示、不裁剪、不变形、无黑边。
        frame = cm.get_display_frame_copy()
        if frame is None:
            if not cm.status()["camera_ok"]:
                self.videoLabel.setText("摄像头未就绪")
            return
        fh, fw = frame.shape[:2]
        lw = self.videoLabel.width()
        target = None
        if fw > 0 and lw > 0:
            th = max(90, int(round(lw * fh / fw)))
            target = (lw, th)
            # 仅在高度变化时调整，避免每帧都触发布局重算
            if abs(self.videoLabel.height() - th) > 2:
                self.videoLabel.setFixedHeight(th)
        pix = frame_to_pixmap(frame, self.videoLabel, size=target)
        if pix:
            self.videoLabel.setPixmap(pix)

    def update_status(self):
        # 自愈保护：窗口处于正常显示态（未贴边隐藏）但预览定时器被停掉时，
        # 说明某条恢复路径遗漏了重启，这里补上，避免实时画面永久黑屏。
        if not getattr(self, "_edge_hidden", None) and not self.timerVideo.isActive():
            self.timerVideo.start(getattr(self, "_timer_intervals", {}).get("video", 100))
            self.update_video()
        s = cm.status()
        # 文件名过长时用省略号，避免撑宽状态区导致画面左右跳动
        fm = QFontMetrics(self.labels["curFile"].font())
        self.labels["curFile"].setText(
            fm.elidedText(s["current_file"] or "—", Qt.ElideMiddle, 84))
        self.labels["duration"].setText(s["segment_duration"])
        self.labels["segments"].setText("%d 个" % s["segment_count"])
        self.labels["used"].setText("%s MB" % s["used_mb"])
        self.labels["free"].setText("%s GB" % s["free_gb"])
        self.labels["human"].setText("移动人形" if s["human_detected"] else "未检测到")
        self.labels["motion"].setText("有移动" if s.get("motion_detected") else "静止")
        self.labels["people"].setText("%s 人" % s["config"]["min_people"])
        self.labels["faces"].setText("%s 人" % s["face_count"])
        rec = "—"
        if s["known_count"] and s["stranger_count"]:
            rec = "家人 + 陌生人"
        elif s["known_count"]:
            rec = "家人：" + "、".join(s["known_names"]) 
        elif s["stranger_count"]:
            rec = "陌生人"
        self.labels["recognize"].setText(rec)
        self.labels["captured"].setText("%d 张" % s["captured_face_count"])
        self.labels["enrolled"].setText("%d 人" % s["auto_enrolled_count"])
        self.labels["blacklistHits"].setText("%d 次" % s.get("blacklist_hits", 0))
        self.errLabel.setText(s.get("detector_error") or "")
        writing = s.get("writing", False)
        if writing:
            btn_text, mode = "■ 录像结束", "recording"
            rec_text, rec_active = "● 录像中", "true"
        elif s["recording"]:
            btn_text, mode = "◉ 监测待机", "armed"
            rec_text, rec_active = "◉ 监测待机", "false"
        else:
            btn_text, mode = "● 录像开始", "idle"
            rec_text, rec_active = "● 预览中", "false"
        self.btnStart.setText(btn_text)
        self.btnStart.setEnabled(True)
        self.btnStart.setProperty("mode", mode)
        self.btnStart.style().unpolish(self.btnStart)
        self.btnStart.style().polish(self.btnStart)
        self.recLabel.setText(rec_text)
        self.recLabel.setProperty("active", rec_active)
        self.recLabel.style().unpolish(self.recLabel)
        self.recLabel.style().polish(self.recLabel)
        self.detectChip.setText("移动人形 (%d)" % s["people_count"] if s["human_detected"] else "未检测到人")
        self.detectChip.setProperty("active", "true" if s["human_detected"] else "false")
        self.detectChip.style().unpolish(self.detectChip)
        self.detectChip.style().polish(self.detectChip)

    def _recognition_index(self):
        """建立 (抓拍档案名 -> 人物N) 和 抓拍时间列表，用于给录像标注识别到的人物。

        结果按抓拍日志文件的修改时间缓存，避免录像列表每 5 秒重复做人脸聚类。
        """
        log = cm.capture_log
        sig = os.path.getmtime(log) if os.path.isfile(log) else 0
        if getattr(self, "_recog_sig", None) == sig:
            return self._archive_to_person, self._capture_times

        def _identity(entry):
            """抓拍记录里的身份可能在 enrolled，也可能在 label（自动入库后 label=档案名）。"""
            name = (entry.get("enrolled") or "").replace("识别:", "").strip()
            if not name:
                label = entry.get("label", "")
                if label and label not in ("?", "陌生人", ""):
                    name = label.replace("识别:", "").strip()
            return name

        archive_to_person = {}
        try:
            for g in cm.cluster_captures():
                for item in g.get("items", []):
                    archive = _identity(item)
                    if archive and g.get("person"):
                        archive_to_person.setdefault(archive, g["person"])
        except Exception:
            archive_to_person = {}

        capture_times = []          # (时间字符串, 人物)  —— 兼容其他地方使用
        capture_ts = []             # (时间戳float, 人物) —— 预解析，供列表二分查找
        try:
            with open(log, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    e = json.loads(line)
                    if not e.get("recording"):
                        continue
                    person = archive_to_person.get(_identity(e), "")
                    if person:
                        tstr = e.get("time", "")
                        capture_times.append((tstr, person))
                        try:
                            ts = datetime.strptime(tstr, "%Y-%m-%d %H:%M:%S").timestamp()
                            capture_ts.append((ts, person))
                        except Exception:
                            pass
        except Exception:
            capture_times = []
        capture_ts.sort(key=lambda x: x[0])

        self._recog_sig = sig
        self._archive_to_person = archive_to_person
        self._capture_times = capture_times
        self._capture_ts = capture_ts
        return archive_to_person, capture_times

    def _persons_for_recording(self, start_str, duration, capture_times):
        """返回落在录像时间段内的抓拍对应的识别人物（去重、按编号排序）。

        capture_times 参数保留兼容；实际用预解析并排序好的 _capture_ts 做二分查找，
        避免对每段录像都 strptime 整张抓拍表（录像多时这是界面卡顿主因）。
        """
        if not start_str:
            return ""
        ts_list = getattr(self, "_capture_ts", None)
        if not ts_list:
            return ""
        try:
            start = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            return ""
        end = start + float(duration or 0)
        import bisect
        lo = bisect.bisect_left(ts_list, (start, ""))
        hi = bisect.bisect_right(ts_list, (end, "\uffff"))
        found = {person for _, person in ts_list[lo:hi]}

        def key(p):
            import re as _re
            m = _re.search(r"\d+", p)
            return int(m.group()) if m else 9999
        return "、".join(sorted(found, key=key))

    def refresh_recordings(self):
        # 增量刷新：录像文件名+mtime、抓拍索引签名都没变就跳过重建。
        # 原来每 5 秒推倒重建 2000+ 行 QTableWidgetItem，主线程要卡 9 秒。
        try:
            self._recognition_index()  # 先刷新抓拍索引签名，避免首次比较误判
            vids = backend.iter_video_files()
            wt_cfg = (cm.cfg.get("mark_outside_enabled", True), cm.cfg.get("work_start", "08:00"),
                      cm.cfg.get("work_end", "16:30"),
                      tuple(cm.cfg.get("work_extra_holidays") or []),
                      tuple(cm.cfg.get("work_extra_workdays") or []))
            sig = (tuple(sorted((f, int(os.path.getmtime(p))) for f, p in vids)),
                   getattr(self, "_recog_sig", None), wt_cfg)
            if getattr(self, "_rec_list_sig", None) == sig and self.table.rowCount() > 0:
                return
            self._rec_list_sig = sig
        except Exception:
            pass
        mark_on = bool(cm.cfg.get("mark_outside_enabled", True))
        # 记住当前选中的录像，重建表格后恢复选中，避免时间轴标记每 5 秒闪断
        cur = self.table.currentRow()
        sel_file = None
        if cur >= 0:
            it = self.table.item(cur, 1)
            if it:
                sel_file = it.data(Qt.UserRole)
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(0)
            _, capture_times = self._recognition_index()
            files = sorted(backend.iter_video_files(), key=lambda x: x[0], reverse=True)
            entries = []
            for f, path in files:
                tm = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S")
                dur = "—"
                persons = ""
                meta = backend.find_meta_path(f + ".json")
                if meta and os.path.isfile(meta):
                    try:
                        m = json.load(open(meta, encoding="utf-8"))
                        tm = m.get("start", tm)
                        duration = float(m.get("duration", 0))
                        dur = fmt_duration(duration)
                        persons = self._persons_for_recording(tm, duration, capture_times)
                    except Exception:
                        pass
                off = backend.is_off_worktime(tm)
                entries.append((tm, f, "%s MB" % fmt_size(path), dur, persons, off))

            # 功能9：按日期分组，每组前插入日期分隔行
            last_day = None
            for tm, f, size, dur, persons, off in entries:
                day = tm[:10]
                if day != last_day:
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    head = QTableWidgetItem("📅 %s" % day)
                    head.setFlags(Qt.ItemIsEnabled)
                    head.setBackground(QBrush(QColor("#eaf2ff")))
                    head.setForeground(QBrush(QColor("#2f7de1")))
                    self.table.setItem(row, 0, head)
                    self.table.setSpan(row, 0, 1, 5)
                    last_day = day
                row = self.table.rowCount()
                self.table.insertRow(row)
                for col, text in enumerate((tm[11:], f, size, dur, persons or "—")):
                    # 配色对调：工作时段标浅黄、非工作时段标深灰（功能关闭时不标）
                    if mark_on and col == 0:
                        text = ("■工作时段 " if not off else "■时段外 ") + text
                    item = QTableWidgetItem(text)
                    item.setData(Qt.UserRole, f)
                    if mark_on:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                        if off:
                            # 非工作时段：深灰底 + 浅色字
                            item.setBackground(QBrush(QColor("#8c95a3")))
                            item.setForeground(QBrush(QColor("#ffffff")))
                        else:
                            # 工作时段：浅黄底 + 中深黄字
                            item.setBackground(QBrush(QColor("#fff4c2")))
                            item.setForeground(QBrush(QColor("#8a6d00")))
                    self.table.setItem(row, col, item)
        finally:
            self.table.blockSignals(False)

        # 恢复选中行；selectRow 会触发 itemSelectionChanged 自动重算时间轴标记
        restored = False
        if sel_file:
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 1)
                if it and it.data(Qt.UserRole) == sel_file:
                    self.table.selectRow(r)
                    restored = True
                    break
        if not restored:
            self.on_recording_selected()

    def play_selected(self, index):
        item = self.table.item(index.row(), 1)
        if item:
            self.play_file(item.data(Qt.UserRole))

    def play_file(self, filename, seek_sec=0):
        path = backend.find_video_path(filename)
        if path and os.path.isfile(path):
            self.player = VideoDialog(path, self, seek_sec=seek_sec)
            self.player.show()

    def open_face_library(self):
        """打开设置中心并滚动到人脸识别库的人脸库页。"""
        dlg = self.open_settings()
        dlg.scroll_to_face(0)
        return dlg

    def open_captures(self):
        """打开设置中心并滚动到抓拍记录页。"""
        dlg = self.open_settings()
        dlg.scroll_to_face(1)
        return dlg

    def open_rec_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(backend.get_rec_dir()))

    def open_capture_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(CAPTURE_DIR))

    def open_snapshot_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(SNAPSHOT_DIR))

    def open_blacklist_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(backend.BLACKLIST_DIR))

    def clear_all_recordings(self):
        """删除全部录像（Ctrl+Shift+Delete）——一次确认，默认选「否」防误触。"""
        # 统计当前录像
        try:
            with urllib.request.urlopen("http://127.0.0.1:8899/api/recordings", timeout=5) as resp:
                items = json.loads(resp.read().decode("utf-8"))
        except Exception:
            items = []
        items = [x for x in items if backend.is_app_recording(str(x.get("name", "")))]
        if not items:
            QMessageBox.information(self, "提示", "当前没有可删除的录像。")
            return
        total_mb = sum(float(x.get("size_mb", 0)) for x in items)
        # 唯一确认：显示数量与大小，默认按钮为「否」，误按快捷键不会删除
        reply = QMessageBox.warning(
            self, "删除全部录像",
            "即将永久删除全部 %d 段录像（共 %.2f MB）！\n\n"
            "此操作不可恢复，请确认已备份重要录像。\n\n"
            "确定要继续吗？" % (len(items), total_mb),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        # 先停止正在进行的录像，避免删掉正在写的文件
        was_recording = cm.status()["recording"]
        if was_recording:
            cm.stop_recording()
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:8899/api/recordings/clear", data=b"{}",
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                r = json.loads(resp.read().decode("utf-8"))
            removed = r.get("removed", 0)
            freed = r.get("freed_mb", 0)
            QMessageBox.information(
                self, "完成", "已删除 %d 段录像，释放 %.2f MB。" % (removed, freed))
        except Exception as e:
            QMessageBox.warning(self, "失败", "删除失败：%s" % e)
        finally:
            if was_recording:
                cm.start_recording()
            self.refresh_recordings()

    def open_settings(self, section=None):
        """打开设置中心（可指定滚动到某个区块 key 或控件）；复用同一窗口。"""
        dlg = getattr(self, "settingsDlg", None)
        if dlg is None:
            dlg = SettingsDialog(self)
            self.settingsDlg = dlg
        if isinstance(section, str):
            box = getattr(dlg, "_sections", {}).get(section)
            if box is not None:
                dlg.scroll.ensureWidgetVisible(box)
        elif isinstance(section, QWidget):
            dlg.scroll.ensureWidgetVisible(section)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def open_blacklist(self):
        """打开设置中心并滚动到人脸识别库的人脸黑名单。"""
        dlg = self.open_settings()
        dlg.scroll_to_face(2)
        return dlg

    def closeEvent(self, event):
        """关闭窗口时优雅释放摄像头/录像/屏保抑制，避免残留进程与坏片段。"""
        # 记住关闭前的位置与大小，下次启动恢复
        self._save_geometry()
        try:
            if getattr(self, "settingsDlg", None) is not None:
                self.settingsDlg.close()
        except Exception:
            pass
        try:
            cm.stop()
        except Exception:
            pass
        event.accept()


def maybe_start_web_service():
    """保留手机局域网访问（后台线程），桌面窗口为唯一主界面。"""
    s = socket.socket()
    s.settimeout(0.3)
    try:
        s.connect(("127.0.0.1", 8899))
        in_use = True
    except Exception:
        in_use = False
    s.close()
    if in_use:
        return
    try:
        threading.Thread(
            target=backend.app.run,
            kwargs={"host": "0.0.0.0", "port": 8899, "threaded": True, "use_reloader": False},
            daemon=True,
        ).start()
    except Exception:
        pass


def _port_in_use(port=8899, timeout=0.3):
    s = socket.socket()
    s.settimeout(timeout)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except Exception:
        return False
    finally:
        s.close()


def _local_opener():
    """不走系统代理，避免 127.0.0.1 请求被代理拦截。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _close_background_backend():
    """关闭后台独立运行的纯后端（如 start_web.sh 启动的 app.py）。
    返回 True 表示端口已释放。带 GUI 的完整进程不会被关闭。
    """
    opener = _local_opener()
    try:
        with opener.open("http://127.0.0.1:8899/api/gui_status", timeout=2) as r:
            info = json.loads(r.read().decode("utf-8"))
    except Exception:
        info = {}
    if info.get("gui_mode"):
        # 已有一个带窗口的完整程序在运行，不能关闭它
        return False
    # 纯后端（或旧版本没有该接口），请求其优雅关闭并等待端口释放
    try:
        req = urllib.request.Request("http://127.0.0.1:8899/api/shutdown",
                                     data=b"{}", headers={"Content-Type": "application/json"})
        opener.open(req, timeout=3).read()
    except Exception:
        pass
    for _ in range(20):
        if not _port_in_use():
            return True
        time.sleep(0.25)
    return not _port_in_use()


def main():
    qt_app = QApplication(sys.argv)
    qt_app.setStyleSheet(STYLE)
    qt_app.setFont(QFont("Microsoft YaHei", 10))

    # 单实例保护：
    # - 端口被占用且属于“带窗口的完整程序” → 提示已在运行；
    # - 端口被占用但只是“后台纯后端”（无窗口） → 先关闭它，再由本进程启动后端+窗口，
    #   解决后台启动后桌面快捷方式打不开界面的问题。
    running = _port_in_use()
    if running and not _close_background_backend():
        # 已有一个带窗口的完整程序在运行：不弹“请勿重复启动”，
        # 而是请求那个实例的窗口显示并激活（等价于双击图标弹出窗口）。
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:8899/api/raise_window",
                data=b"{}", headers={"Content-Type": "application/json"})
            _local_opener().open(req, timeout=2).read()
        except Exception:
            pass
        sys.exit(0)

    if not _port_in_use():
        maybe_start_web_service()
    win = MainWindow()
    # 开机自启默认最小化到任务栏：--minimized / -m 启动即最小化，不打扰桌面。
    # 点击任务栏图标即可唤回（贴边隐藏逻辑不受影响）。
    if any(a in ("--minimized", "-m") for a in sys.argv[1:]):
        win.showMinimized()
    else:
        win.show()
    # 启动即录像模式（--record / --autorecord）：开机自启或掉电重启后无需人工干预
    if any(a in ("--record", "--autorecord", "-r") for a in sys.argv[1:]):
        try:
            backend.cm.start_recording()
        except Exception:
            pass
    sys.exit(qt_app.exec_())


if __name__ == "__main__":
    main()
