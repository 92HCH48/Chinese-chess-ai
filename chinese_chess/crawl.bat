@echo off
title Chinese Chess Spider
cd /d "%~dp0"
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
)echo.
echo =============================================
echo  DPXQ Kifu Spider - default 300 games
echo  Output: kifu\master  kifu\opening  kifu\endgame
echo =============================================
echo.
echo  1) Crawl 300 games
echo  2) Custom count
echo  3) Reset progress
echo  4) Exit
echo.
set /p choice=Enter 1/2/3/4: 

if "%choice%"=="1" goto :run300
if "%choice%"=="2" goto :runcustom
if "%choice%"=="3" goto :runreset
if "%choice%"=="4" goto :bye
echo Invalid choice.
pause
exit /b

:run300
"%PYEXE%" kifu_spider.py --limit 300
goto :checkerror

:runcustom
set /p n=How many games?
"%PYEXE%" kifu_spider.py --limit %n%
goto :checkerror

:runreset
"%PYEXE%" kifu_spider.py --reset --limit 300
goto :checkerror

:checkerror
if errorlevel 9009 (
    echo.
    echo ================================
    echo  [ERROR] 'python' command not found.
    echo  Python is NOT installed or not in PATH.
    echo.
    echo  Fix:
    echo   1. Go to https://www.python.org/downloads/
    echo   2. Install Python
    echo   3. CHECK the box: "Add Python to PATH"
    echo   4. Reboot, then run this bat again
    echo ================================
    pause
    exit /b 1
)
if errorlevel 1 (
    echo.
    echo ================================
    echo  [ERROR] Spider crashed.
    echo  Scroll UP to see the RED error message.
    echo ================================
    pause
    exit /b 1
)
echo.
echo Done! Kifu saved under kifu\
pause
exit /b 0

:bye
exit /b
