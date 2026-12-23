"""下载精确人脸识别所需的两个 OpenCV Zoo 模型（带 SHA256 校验）。

用法：
    python3 get_face_models.py

模型：
    models/face_detection_yunet_2023mar.onnx    (~232 KB, 人脸检测)
    models/face_recognition_sface_2021dec.onnx  (~37 MB, 人脸特征比对)

不下载也能正常使用摄像头程序：SFace 引擎会自动降级，回退到原有的 LBPH 识别。
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.environ.get("FACE_MODELS", os.path.join(HERE, "models"))

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
FILES = {
    "face_detection_yunet_2023mar.onnx": (
        f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, url: str, digest: str, target: str) -> bool:
    path = os.path.join(target, name)
    if os.path.exists(path) and sha256(path) == digest:
        print(f"{name}: 已存在且校验通过")
        return True
    print(f"下载 {name} ...")
    part = path + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        # GitHub 对未带 UA 的请求会返回 Git LFS 指针文本（约 130 字节）而非真实模型，
        # 校验会失败；带 UA 后拿到的才是真实 ONNX 文件。
        if os.path.getsize(part) < 1000:
            head = open(part, "rb").read(80)
            if b"git-lfs" in head:
                os.remove(part)
                print(f"{name}: 收到 Git LFS 指针而非模型文件，请检查网络后重试")
                return False
        if sha256(part) != digest:
            os.remove(part)
            print(f"{name}: 校验失败，文件已删除（可能是网络中断）")
            return False
        os.replace(part, path)
        print(f"{name}: 下载完成并校验通过")
        return True
    except Exception as e:
        if os.path.exists(part):
            os.remove(part)
        print(f"{name}: 下载失败: {e}")
        return False


def main() -> None:
    os.makedirs(TARGET, exist_ok=True)
    print(f"模型目录: {TARGET}")
    ok = all(download(name, url, digest, TARGET) for name, (url, digest) in FILES.items())
    if ok:
        print("全部就绪。重启摄像头程序即可启用精确识别。")
    else:
        print("部分模型未就绪。程序仍可正常运行，只是暂用 LBPH 识别。")
        print("可稍后重试本脚本，或手动把两个 .onnx 文件放到上述目录。")


if __name__ == "__main__":
    main()
