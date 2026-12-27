@echo off
setlocal
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo FFmpeg is not installed or not on PATH.
  echo Install FFmpeg, add its bin folder to PATH, then retry.
  pause
  exit /b 1
)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
