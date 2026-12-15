@echo off
chcp 65001 > nul
REM ellipsofit web app, desktop version (Python inside WSL)
REM Double-click to start. The Windows browser opens by itself.
REM Fit records are saved in WSL at ~/.ellipsofit/records.json
REM To stop: close this window.

wsl.exe --cd "%~dp0." python3 webapp/desktop.py %*
if errorlevel 1 (
  echo.
  echo Python or the packages may be missing in WSL. Install with:
  echo   wsl python3 -m pip install --user -r requirements.txt
  pause
)
