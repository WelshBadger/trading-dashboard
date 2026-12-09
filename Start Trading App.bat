@echo off
title Trading Dashboard
cd /d "%~dp0"

rem Use the virtual environment's own Python directly. This avoids having to
rem "activate" anything, which is the step that most often goes wrong.
set PY=%~dp0.venv\Scripts\python.exe

if not exist "%PY%" (
  echo.
  echo   Could not find Python at:
  echo   %PY%
  echo.
  echo   The virtual environment is missing or this file has been moved out
  echo   of the Trading folder. Keep this file in the same folder as
  echo   dashboard.py -- put a SHORTCUT on your desktop instead of moving it.
  echo.
  pause
  exit /b 1
)

"%PY%" dashboard.py --network

rem Only reached once the app stops, so any error stays on screen to read.
echo.
echo   The app has stopped. Close this window, or run it again.
echo.
pause
