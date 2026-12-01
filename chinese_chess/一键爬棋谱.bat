@echo off
title DPXQ Kifu Spider - 300 games per run, auto-dedup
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
)echo ============================================
echo   DPXQ xiangqi kifu spider
echo   Default: 300 games per run; re-running
echo   resumes and skips games already saved.
echo ============================================
echo.
echo   1) Crawl 300 games
echo   2) Custom count
echo   3) Reset progress and start over
echo   4) Exit
echo.
set /p choice=Enter 1/2/3/4: 

if "%choice%"=="1" goto run300
if "%choice%"=="2" goto runcustom
if "%choice%"=="3" goto runreset
if "%choice%"=="4" goto bye
echo.
echo Invalid choice, enter 1/2/3/4.
pause
exit /b 1

:run300
"%PYEXE%" kifu_spider.py --limit 300
goto done

:runcustom
set /p n=How many games: 
if not defined n goto done
"%PYEXE%" kifu_spider.py --limit %n%
goto done

:runreset
"%PYEXE%" kifu_spider.py --reset --limit 300
goto done

:done
echo.
echo Finished. Kifu are stored under kifu\ in the category folders.
pause
exit /b 0

:bye
exit /b
