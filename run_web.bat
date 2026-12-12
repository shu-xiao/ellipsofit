@echo off
chcp 65001 > nul
REM ellipsofit web app, desktop version (Windows native Python)
REM Double-click to start. The browser opens by itself.
REM Fit records are saved in %USERPROFILE%\.ellipsofit\records.json
REM To stop: close this window.

cd /d "%~dp0"
python webapp\desktop.py %*
if errorlevel 1 (
  echo.
  echo Python or the packages may be missing. Install with:
  echo   python -m pip install -r requirements.txt
  pause
)
