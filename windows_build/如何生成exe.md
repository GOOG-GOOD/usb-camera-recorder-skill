# 如何生成 Windows exe 安装包

由于 Linux 无法交叉编译 Windows 程序，请在**一台 Windows 64 位电脑**上按下面步骤操作。
全程有脚本自动完成，只需双击运行。

## 准备工作

1. 把整个 `camera_recorder` 项目文件夹拷贝到 Windows 电脑（比如 `D:\camera_recorder\`）。
2. 安装 Python 3.10 ~ 3.12（64 位）：https://www.python.org/downloads/
   - **安装时务必勾选「Add Python to PATH」**。
   - 不要装 3.13 或更高（PyInstaller 对最新版支持滞后）。

## 一键打包

1. 进入项目里的 `windows_build` 文件夹。
2. 双击 **`build_windows.bat`**。
3. 脚本会自动完成 7 步：
   - 创建虚拟环境
   - 安装 PyQt5 / OpenCV / Flask / PyInstaller 等依赖
   - 生成 exe 图标
   - 准备默认数据目录
   - 下载 ffmpeg.exe
   - PyInstaller 打包
   - 生成 `摄像头录像控制台_windows.zip`
4. 首次运行需联网下载依赖和 ffmpeg，约 5~15 分钟，请耐心等待。
5. 完成后，`windows_build` 目录下会出现 **`摄像头录像控制台_windows.zip`**。

这个 zip 就是可以拷贝到**任何其他 Windows 64 位电脑**上直接用的安装包（对方无需装 Python）。

## 打包失败排查

- **提示找不到 Python**：确认安装时勾选了 Add to PATH，或重新打开命令行再试。
- **依赖安装失败**：换网络重试，或手动执行
  `pip install -r requirements-windows.txt` 看具体报错。
- **PyInstaller 打包失败**：确认 Python 版本是 3.10~3.12，且路径中没有中文/空格过长。
- **杀毒软件误报**：PyInstaller 生成的 exe 偶尔被误报，添加信任即可（这是打包工具的普遍现象）。

## 文件清单

| 文件 | 作用 |
|---|---|
| `build_windows.bat` | 一键打包脚本（双击运行这个） |
| `requirements-windows.txt` | Python 依赖清单 |
| `camera_recorder.spec` | PyInstaller 打包配置 |
| `make_icon.py` | 生成 exe 图标 |
| `app.ico` | 已生成的图标（可直接使用） |
| `prepare_config.py` | 生成干净的默认配置（去掉 Linux 路径） |
| `Windows使用说明.md` | 最终用户的使用说明（会打进 zip） |
