@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title 摄像头录像控制台 - Windows 一键打包

echo ============================================================
echo   摄像头录像控制台 - Windows 一键打包脚本
echo   产物：摄像头录像控制台_windows.zip（解压即用，无需装 Python）
echo ============================================================
echo.

cd /d "%~dp0"
set "ROOT=%~dp0.."
set "BUILD=%~dp0"
set "VENV=%BUILD%.venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"

REM ---------- 1. 检查 Python ----------
echo [1/7] 检查 Python ...
where python >nul 2>&1
if errorlevel 1 (
    echo   错误：未找到 Python，请先安装 Python 3.10~3.12（64 位）并勾选 Add to PATH。
    echo   下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)
python -c "import sys; assert (3,10)<=sys.version_info[:2]<(3,13), sys.version" >nul 2>&1
if errorlevel 1 (
    echo   警告：Python 版本建议 3.10~3.12，当前版本可能不兼容某些依赖。
)

REM ---------- 2. 创建虚拟环境 ----------
echo [2/7] 创建虚拟环境 ...
if not exist "%PY%" (
    python -m venv "%VENV%"
    if errorlevel 1 (
        echo   错误：创建虚拟环境失败。
        pause
        exit /b 1
    )
)

REM ---------- 3. 安装依赖 ----------
echo [3/7] 安装依赖（首次较慢，请耐心等待）...
"%PIP%" install --upgrade pip >nul 2>&1
"%PIP%" install -r "%BUILD%requirements-windows.txt"
if errorlevel 1 (
    echo   错误：依赖安装失败，请检查网络连接后重试。
    pause
    exit /b 1
)

REM ---------- 4. 生成 ico 图标 ----------
echo [4/7] 生成 exe 图标 ...
"%PY%" "%BUILD%make_icon.py"
if errorlevel 1 (
    echo   警告：图标生成失败，将使用默认图标。
)

REM ---------- 5. 准备默认数据目录 ----------
echo [5/7] 准备默认数据目录 ...
if not exist "%ROOT%\camera_data" mkdir "%ROOT%\camera_data"
if not exist "%ROOT%\camera_data\recordings" mkdir "%ROOT%\camera_data\recordings"
if not exist "%ROOT%\camera_data\faces" mkdir "%ROOT%\camera_data\faces"
if not exist "%ROOT%\camera_data\face_captures" mkdir "%ROOT%\camera_data\face_captures"
if not exist "%ROOT%\camera_data\blacklist" mkdir "%ROOT%\camera_data\blacklist"
REM 生成干净的默认配置到数据目录（去掉 Linux 硬编码路径）
"%PY%" "%BUILD%prepare_config.py"

REM ---------- 6. 下载 ffmpeg.exe（H.264 录像需要）----------
echo [6/7] 下载 ffmpeg.exe（用于 H.264 录像）...
if not exist "%ROOT%\ffmpeg.exe" (
    powershell -NoProfile -Command ^
      "$ErrorActionPreference='Stop'; try { Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile '%BUILD%ffmpeg.zip' -TimeoutSec 300 } catch { Write-Host 'DOWNLOAD_FAIL' }"
    if exist "%BUILD%ffmpeg.zip" (
        powershell -NoProfile -Command ^
          "Add-Type -AssemblyName System.IO.Compression.FileSystem; $z=[IO.Compression.ZipFile]::OpenRead('%BUILD%ffmpeg.zip'); $e=$z.Entries | Where-Object { $_.Name -eq 'ffmpeg.exe' } | Select-Object -First 1; if ($e) { [IO.Compression.ZipFileExtensions]::ExtractToFile($e,'%ROOT%ffmpeg.exe',$true) }; $z.Dispose()"
        del "%BUILD%ffmpeg.zip" >nul 2>&1
    )
)
if exist "%ROOT%\ffmpeg.exe" (
    echo   ffmpeg.exe 已就绪。
) else (
    echo   警告：ffmpeg 下载失败。程序会退回 AVI 格式录像（文件较大但可用）。
    echo   可手动下载 ffmpeg.exe 放到程序目录：https://www.gyan.dev/ffmpeg/builds/
)

REM ---------- 7. PyInstaller 打包 ----------
echo [7/7] PyInstaller 打包中（需要几分钟）...
cd /d "%BUILD%"
"%PY%" -m PyInstaller --clean --noconfirm camera_recorder.spec
if errorlevel 1 (
    echo   错误：PyInstaller 打包失败。
    pause
    exit /b 1
)

REM ---------- 组装最终目录 ----------
echo.
echo 正在组装最终程序目录 ...
set "OUT=%BUILD%摄像头录像控制台"
if exist "%OUT%" rmdir /s /q "%OUT%"
xcopy /E /I /Y "%BUILD%dist\摄像头录像控制台" "%OUT%" >nul
if exist "%ROOT%\ffmpeg.exe" copy /Y "%ROOT%\ffmpeg.exe" "%OUT%\ffmpeg.exe" >nul
if exist "%ROOT%\camera_data" xcopy /E /I /Y "%ROOT%\camera_data" "%OUT%\camera_data" >nul
copy /Y "%ROOT%\README.md" "%OUT%\使用说明.txt" >nul
copy /Y "%BUILD%Windows使用说明.md" "%OUT%\Windows安装说明.txt" >nul

REM ---------- 打 zip 包 ----------
echo 正在生成 zip 压缩包 ...
powershell -NoProfile -Command ^
  "Compress-Archive -Path '%OUT%' -DestinationPath '%BUILD%摄像头录像控制台_windows.zip' -Force"

echo.
echo ============================================================
echo   打包完成！
echo   压缩包：%BUILD%摄像头录像控制台_windows.zip
echo   解压后运行其中的「摄像头录像控制台.exe」即可使用。
echo ============================================================
pause
