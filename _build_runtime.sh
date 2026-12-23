#!/bin/bash
set -e
cd "$(dirname "$0")"
RT="${RT:-/opt/apps/com.tencent.workbuddy/files/resources/runtime/python}"
VENV="${VENV:-venv}"
DST=_pkgbuild/opt/camera-recorder
PY="$DST/python"

echo "[1/7] 复制 Python 运行时..."
rm -rf "$PY"
cp -a "$RT" "$PY"

echo "[2/7] strip 运行时二进制（去调试符号）..."
strip --strip-debug "$PY/bin/python3.13" "$PY/lib/libpython3.13.so.1.0" 2>/dev/null || true

echo "[3/7] 合并 site-packages 依赖..."
cp -a "$VENV/lib/python3.13/site-packages/." "$PY/lib/python3.13/site-packages/"

echo "[4/7] 删除 pip / setuptools / 缓存..."
rm -rf "$PY/lib/python3.13/site-packages/pip" "$PY/lib/python3.13/site-packages/pip-"* \
       "$PY/lib/python3.13/site-packages/setuptools" "$PY/lib/python3.13/site-packages/setuptools-"* \
       "$PY/lib/python3.13/site-packages/pkg_resources" 2>/dev/null || true
find "$PY" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$PY" -type f -name "*.pyc" -delete 2>/dev/null || true

echo "[5/7] 精简 Qt5（删 qml/translations/qsci/无用插件）..."
Q="$PY/lib/python3.13/site-packages/PyQt5/Qt5"
rm -rf "$Q/qml" "$Q/translations" "$Q/qsci" 2>/dev/null || true
for p in "$Q/plugins"/*; do
  case "$(basename "$p")" in
    platforms|imageformats|xcbglintegrations|generic|platformthemes) ;;
    *) rm -rf "$p" 2>/dev/null || true ;;
  esac
done
# 只保留程序实际用到的 Qt 库（Core/Gui/Widgets/Network 及依赖）
for lib in "$Q/lib"/*.so*; do
  b=$(basename "$lib")
  case "$b" in
    libQt5Core.so*|libQt5Gui.so*|libQt5Widgets.so*|libQt5Network.so*|libQt5XcbQpa.so*|libicu*.so*) ;;
    *) rm -f "$lib" 2>/dev/null || true ;;
  esac
done

echo "[6/7] strip 主要 .so（可选）..."
for so in "$PY/lib/python3.13/site-packages/cv2/cv2.abi3.so" \
          "$PY/lib/python3.13/site-packages/PyQt5/QtWidgets.abi3.so" \
          "$PY/lib/python3.13/site-packages/PyQt5/QtGui.abi3.so" \
          "$PY/lib/python3.13/site-packages/PyQt5/QtCore.abi3.so"; do
  [ -f "$so" ] && strip --strip-debug "$so" 2>/dev/null || true
done

echo "[7/7] 完成，统计体积..."
echo "python 运行时: $(du -sh "$PY" | cut -f1)"
echo "PyQt5: $(du -sh "$PY/lib/python3.13/site-packages/PyQt5" | cut -f1)"
echo "cv2+libs: $(du -sh "$PY/lib/python3.13/site-packages/cv2" "$PY"/lib/python3.13/site-packages/opencv* 2>/dev/null | awk '{s+=$1} END{print s"M(约)"}')"
echo "总包: $(du -sh "$DST" | cut -f1)"
echo "BUILD_RUNTIME_DONE"
