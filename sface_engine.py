"""精确人脸识别引擎（SFace）：适配 camera_recorder 的 faces/ 图库结构。

来源：doorbell-face-recognition（MIT，g4vvj4n7z6-eng）的 faces.py / enroll.py，
针对本项目做了如下适配：
  - 图库沿用现有 faces/<姓名>/*.jpg（子目录名即姓名，无需改造历史数据）
  - 模型放 models/（YuNet 检测 + SFace 识别），可用 FACE_MODELS 覆盖
  - 检测框复用调用方已有的 Haar 结果（避免重复检测、不增加 CPU 开销）
  - 任何异常都优雅降级：模型缺失/OpenCV 异常时 available()=False，
    who() 返回空，绝不抛异常中断录像主流程

环境变量：
  FACE_MODELS   模型目录（默认 <本文件目录>/models）
  FACE_GALLERY  图库目录（默认 <本文件目录>/faces）
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("FACE_MODELS", os.path.join(HERE, "models"))
GALLERY_DIR = os.environ.get("FACE_GALLERY", os.path.join(HERE, "faces"))

DETECT_MODEL = "face_detection_yunet_2023mar.onnx"
RECOG_MODEL = "face_recognition_sface_2021dec.onnx"

# 阈值：来自 doorbell-face-recognition 在 ~100 次真实门铃访问上的调优结果
MATCH_COSINE = 0.42   # 单张脸判定为某人所需的最低余弦相似度
SURE_COSINE = 0.48    # 一张达到此值即可单独确认
MIN_HITS = 2          # 低于 SURE 时，一次访问内需 ≥2 张命中才确认
MIN_FACE_PX = 40      # 小于此像素的脸太模糊，不参与识别
DETECT_SCORE = 0.8    # YuNet 检测置信度

# 现有人脸库里，自动入库的档案名是纯时间戳（如 20261207_153107_421188），
# 这类档案没有语义姓名，SFace 不把它们当姓名识别（否则会显示一串时间戳），
# 仍由 LBPH 兜底显示"家人"。只有用户重命名成语义姓名后，SFace 才精确识别。
_AUTO_NAME_RE = re.compile(r"^\d{8}_\d{6}_\d{6}(?:_\d+)?$")


def is_semantic_name(name: str) -> bool:
    """是否是可展示的语义姓名（非自动入库的时间戳档案名）。"""
    return bool(name) and not _AUTO_NAME_RE.match(name)


def unit(v: np.ndarray) -> np.ndarray:
    """L2 归一化，零向量原样返回。接受 list 或 ndarray。"""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def best_match(feature: np.ndarray, gallery: dict, threshold: float = MATCH_COSINE) -> tuple:
    """(姓名, 分数)；无匹配时返回 (None, 最高分)。gallery: 姓名 -> (n,d) 归一化特征矩阵。"""
    best_name, best = None, -1.0
    f = unit(feature)
    for name, feats in gallery.items():
        try:
            score = float(np.max(feats @ f))
        except Exception:
            continue
        if score > best:
            best_name, best = name, score
    return (best_name, best) if best >= threshold else (None, best)


def names_seen(matches: list, sure: float = SURE_COSINE, min_hits: int = MIN_HITS) -> list:
    """一次访问内的投票：一张高分命中，或 ≥min_hits 张普通命中，才确认姓名。按分数排序。"""
    best, hits = {}, {}
    for name, score in matches:
        if name:
            best[name] = max(score, best.get(name, -1.0))
            hits[name] = hits.get(name, 0) + 1
    named = [n for n in best if best[n] >= sure or hits[n] >= min_hits]
    return sorted(named, key=best.get, reverse=True)


class SFaceEngine:
    """线程安全的 SFace 识别器，模型缺失时静默降级。

    用法：
        eng = SFaceEngine()
        if eng.available():
            name, score = eng.identify(bgr_image, (x, y, w, h))
    """

    def __init__(self, verbose: bool = True, models: str = None, gallery: str = None):
        self.cv2 = None
        self.detector = None
        self.recog = None
        self.gallery: dict = {}
        self._stamp = None
        self._lock = threading.RLock()
        self._reason = "未初始化"
        self._models_dir = models or MODELS_DIR
        self._gallery_dir = gallery or GALLERY_DIR
        try:
            self._init(verbose)
        except Exception as e:
            self._reason = "初始化失败: %s" % e
            if verbose:
                print("[sface] 不可用（不影响录像）: %s" % e, flush=True)

    def _init(self, verbose: bool):
        try:
            import cv2
        except Exception as e:
            self._reason = "OpenCV 未安装: %s" % e
            return
        missing = [m for m in (DETECT_MODEL, RECOG_MODEL)
                   if not os.path.exists(os.path.join(self._models_dir, m))]
        if missing:
            self._reason = "缺少模型: %s（运行 python3 get_face_models.py 下载）" % ", ".join(missing)
            if verbose:
                print("[sface] %s" % self._reason, flush=True)
            return
        try:
            self.detector = cv2.FaceDetectorYN.create(
                os.path.join(self._models_dir, DETECT_MODEL), "", (320, 320), DETECT_SCORE)
            self.recog = cv2.FaceRecognizerSF.create(
                os.path.join(self._models_dir, RECOG_MODEL), "")
        except Exception as e:
            self._reason = "模型加载失败: %s" % e
            return
        self.cv2 = cv2
        self.refresh_gallery()
        self._reason = ""

    def available(self) -> bool:
        return self.recog is not None

    def reason(self) -> str:
        return self._reason

    def refresh_gallery(self) -> bool:
        """图库文件变化时自动重载，返回是否发生重载。"""
        with self._lock:
            if self.recog is None or not os.path.isdir(self._gallery_dir):
                return False
            stamp = []
            for root, _, files in os.walk(self._gallery_dir):
                for f in files:
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        p = os.path.join(root, f)
                        try:
                            stamp.append((p, os.path.getmtime(p), os.path.getsize(p)))
                        except OSError:
                            pass
            stamp = tuple(sorted(stamp))
            if stamp == self._stamp:
                return False
            self._stamp = stamp
            gallery = {}
            for name in sorted(os.listdir(self._gallery_dir)):
                folder = os.path.join(self._gallery_dir, name)
                if not os.path.isdir(folder):
                    continue
                if not is_semantic_name(name):
                    continue  # 跳过自动入库的时间戳档案，交给 LBPH 兜底
                feats = []
                for f in sorted(os.listdir(folder)):
                    if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    img = self.cv2.imread(os.path.join(folder, f))
                    if img is None:
                        continue
                    feat = self._feature_of_biggest(img)
                    if feat is not None:
                        feats.append(feat)
                if feats:
                    gallery[name] = np.stack(feats)
            self.gallery = gallery
            return True

    def _feature_of_biggest(self, img: np.ndarray):
        """从一张注册图里取最大人脸的特征（用于建库）。"""
        try:
            h, w = img.shape[:2]
            self.detector.setInputSize((w, h))
            _, found = self.detector.detect(img)
            if found is None or len(found) == 0:
                return None
            face = max(found, key=lambda f: f[2] * f[3])
            if min(face[2], face[3]) < MIN_FACE_PX:
                return None
            aligned = self.recog.alignCrop(img, face)
            return unit(self.recog.feature(aligned).flatten())
        except Exception:
            return None

    def identify(self, bgr_full: np.ndarray, box, threshold: float = MATCH_COSINE) -> tuple:
        """识别图中指定人脸框 [x,y,w,h]，返回 (姓名或None, 余弦分数)。

        失败（无模型/图库空/异常）一律返回 (None, -1.0)，不抛异常。
        """
        if not self.available():
            return (None, -1.0)
        try:
            self.refresh_gallery()
            if not self.gallery:
                return (None, -1.0)
            x, y, w, h = [int(v) for v in box[:4]]
            h_img, w_img = bgr_full.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w_img, x + w), min(h_img, y + h)
            if x1 - x0 < MIN_FACE_PX or y1 - y0 < MIN_FACE_PX:
                return (None, -1.0)
            roi = bgr_full[y0:y1, x0:x1]
            aligned = self.recog.alignCrop(roi, np.array([x0, y0, x1 - x0, y1 - y0, 0, 0, 0, 0, 0, 0], dtype=np.float32))
            feat = unit(self.recog.feature(aligned).flatten())
            return best_match(feat, self.gallery, threshold)
        except Exception:
            return (None, -1.0)

    def identify_bytes(self, jpeg_bytes: bytes, threshold: float = MATCH_COSINE) -> tuple:
        """识别一张 JPEG 字节图里最大的人脸，返回 (姓名或None, 分数)。"""
        if not self.available():
            return (None, -1.0)
        try:
            self.refresh_gallery()
            if not self.gallery:
                return (None, -1.0)
            img = self.cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), self.cv2.IMREAD_COLOR)
            if img is None:
                return (None, -1.0)
            feat = self._feature_of_biggest(img)
            if feat is None:
                return (None, -1.0)
            return best_match(feat, self.gallery, threshold)
        except Exception:
            return (None, -1.0)

    def gallery_names(self) -> list:
        """返回图库中的姓名列表（自动重载）。"""
        try:
            self.refresh_gallery()
            return sorted(self.gallery.keys())
        except Exception:
            return []

    def cluster_captures(self, image_paths: list, threshold: float = 0.45) -> dict:
        """把一批抓拍图按人脸聚类成组（免摆拍）。

        返回 {"groups": [{"index":n, "files":[...], "count":n}], "total_faces":n}
         greedily 分组：每张脸加入第一个与其余弦相似度 >= threshold 的组。
        """
        result = {"groups": [], "total_faces": 0}
        if not self.available():
            return result
        groups, sums, files = [], [], []
        for path in image_paths:
            try:
                img = self.cv2.imread(path)
                if img is None:
                    continue
                feat = self._feature_of_biggest(img)
                if feat is None:
                    continue
                placed = False
                for g, s in enumerate(sums):
                    if float(feat @ unit(s)) >= threshold:
                        groups[g].append(feat)
                        sums[g] = s + feat
                        files[g].append(path)
                        placed = True
                        break
                if not placed:
                    groups.append([feat])
                    sums.append(feat.copy())
                    files.append([path])
            except Exception:
                continue
        order = sorted(range(len(groups)), key=lambda i: len(groups[i]), reverse=True)
        for n, i in enumerate(order, 1):
            result["groups"].append({"index": n, "files": files[i], "count": len(groups[i])})
        result["total_faces"] = sum(len(g) for g in groups)
        return result

    def status(self) -> dict:
        """供 API/界面展示的引擎状态。"""
        return {
            "available": self.available(),
            "reason": self._reason,
            "models_dir": self._models_dir,
            "gallery_names": self.gallery_names(),
            "gallery_count": len(self.gallery),
            "threshold": MATCH_COSINE,
        }


# 单例：整个进程共享一个引擎（模型只加载一次）
_engine = None
_engine_lock = threading.Lock()


def get_engine(verbose: bool = True) -> SFaceEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = SFaceEngine(verbose=verbose)
    return _engine
