@echo off
chcp 65001 >nul
cd /d "%~dp0"
title DINGPANXING CALIBER - Chinese Chess Engine
call "%~dp0_python.bat"
if not defined PYEXE (
    echo.
    echo ============================================================
    echo   ERROR: Python not found
    echo   Checked PATH, the py launcher, and the usual install folders
    echo   Install Python, or force one by setting CHESS_PY
    echo   Example:  set CHESS_PY=C:\path\to\python.exe
    echo ============================================================
    pause
    exit /b 1
)
"%PYEXE%" main.py
pause
