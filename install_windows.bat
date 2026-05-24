@echo off
REM ============================================================
REM BiliBili AI Dubber — Windows Installation Script
REM Run this script once to set up everything.
REM Right-click → "Run as administrator" NOT needed.
REM ============================================================

echo.
echo  ==========================================
echo   BiliBili AI Dubber — Windows Setup
echo  ==========================================
echo.

REM ── Check Python ─────────────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10 or 3.11 from:
    echo         https://www.python.org/downloads/
    echo         IMPORTANT: Check "Add Python to PATH" during install
    pause & exit /b 1
)

python -c "import sys; v=sys.version_info; exit(0 if v.major==3 and v.minor>=10 else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10+ required. Current version:
    python --version
    pause & exit /b 1
)
echo [OK] Python found

REM ── Check FFmpeg ─────────────────────────────────────────────
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [WARNING] FFmpeg not found in PATH.
    echo.
    echo  Install FFmpeg:
    echo  1. Download from: https://www.gyan.dev/ffmpeg/builds/
    echo     Get: ffmpeg-release-essentials.zip
    echo  2. Extract to: C:\ffmpeg\
    echo  3. Add C:\ffmpeg\bin to your system PATH:
    echo     Windows Search → "Environment Variables" → Path → New → C:\ffmpeg\bin
    echo  4. Restart this script.
    echo.
    pause & exit /b 1
)
echo [OK] FFmpeg found

REM ── Create virtual environment ───────────────────────────────
echo.
echo Creating virtual environment...
if exist venv (
    echo [INFO] venv already exists, skipping creation
) else (
    python -m venv venv
    echo [OK] Virtual environment created
)

REM ── Activate venv ────────────────────────────────────────────
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated

REM ── Upgrade pip ──────────────────────────────────────────────
python -m pip install --upgrade pip setuptools wheel

REM ── Install PyTorch with CUDA 12.4 ───────────────────────────
echo.
echo Installing PyTorch with CUDA 12.4 support...
echo (This may take 5-10 minutes on first install)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM Verify CUDA
python -c "import torch; print('[OK] PyTorch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

REM ── Install main dependencies ─────────────────────────────────
echo.
echo Installing main dependencies...
pip install -r requirements.txt

REM ── Install faster-whisper ────────────────────────────────────
echo.
echo Installing faster-whisper (CTranslate2 backend)...
pip install faster-whisper

REM ── Install XTTS-v2 (optional, large) ────────────────────────
echo.
set /p install_xtts="Install XTTS-v2 for high-quality local TTS? (~2GB) [y/N]: "
if /i "%install_xtts%"=="y" (
    pip install TTS
    echo [OK] XTTS-v2 installed
)

REM ── Install Kokoro TTS (optional, fast) ──────────────────────
set /p install_kokoro="Install Kokoro TTS (fast local TTS, ~300MB)? [y/N]: "
if /i "%install_kokoro%"=="y" (
    pip install kokoro misaki[en]
    echo [OK] Kokoro TTS installed
)

REM ── Create folder structure ───────────────────────────────────
echo.
echo Creating folder structure...
mkdir input 2>nul
mkdir output 2>nul
mkdir models 2>nul
mkdir cache 2>nul
mkdir logs 2>nul

REM ── Test installation ─────────────────────────────────────────
echo.
echo Running installation test...
python test_install.py

echo.
echo  ==========================================
echo   Installation complete!
echo  ==========================================
echo.
echo  Quick start:
echo    1. Put your .mp4/.mkv videos in:  .\input\
echo    2. Run CLI:  python main.py --input .\input --output .\output
echo    3. Run UI:   python main.py --ui
echo.
echo  First run will download AI models (~3-6GB depending on config).
echo  Models are cached in .\models\ for future runs.
echo.
pause
