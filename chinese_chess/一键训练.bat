@echo off
title One-Click Training - auto-backup before training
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
)set WEIGHTS=model\weights.npz
set PREV=model\weights.npz.bak
set ORIG=model\weights.npz.orig.bak

echo.
echo ============================================================
echo   One-click training (search distillation)
echo.
echo   Pipeline: search engine acts as teacher, generates data,
echo             the network is trained on it, then evaluated.
echo   Output file: %WEIGHTS%
echo   This is the model the GUI loads when you play.
echo   It is backed up automatically before training starts, so a
echo   failed run can always be rolled back.
echo ============================================================
echo.
echo   1) Start training (20 games of data, 30 epochs)
echo   2) Exit
echo.
set /p choice=Enter 1/2: 

if "%choice%"=="1" goto run
if "%choice%"=="2" goto bye
echo Invalid choice.
pause
exit /b 1

REM ================= backup =================
:run
echo.
echo ---- 1/3 Backing up the current weights ----
if not exist "%WEIGHTS%" goto nobackup
if exist "%ORIG%" goto skiporig
copy /y "%WEIGHTS%" "%ORIG%" >nul
echo     First run: current weights saved as %ORIG%
echo     This file is never overwritten (your "original" safety net).
:skiporig
copy /y "%WEIGHTS%" "%PREV%" >nul
echo     Backed up to %PREV%
echo     This one is refreshed on every run (your "previous" safety net).
goto trainit

:nobackup
echo     %WEIGHTS% not found, skipping backup.

REM ================= train =================
:trainit
echo.
echo ---- 2/3 Training: 20 games of data, 30 epochs ----
echo.
"%PYEXE%" train_local.py --games 20 --epochs 30 --net fc

if errorlevel 9009 goto nopython
if errorlevel 1 goto failed

echo.
echo ---- 3/3 Done ----
echo     New weights written to %WEIGHTS%
echo     The GUI will load them next time it starts.
if exist "%PREV%" echo     Roll back to previous: copy /y "%PREV%" "%WEIGHTS%"
if exist "%ORIG%" echo     Roll back to original: copy /y "%ORIG%" "%WEIGHTS%"
echo.
echo Done!
pause
exit /b 0

:nopython
echo.
echo ================================
echo  [ERROR] 'python' command not found
echo  Python is not installed, or not on PATH
echo ================================
echo  Your pre-training weights are still safe at: %PREV%
pause
exit /b 1

:failed
echo.
echo ================================
echo  [ERROR] Training did not finish cleanly
echo ================================
echo  Your pre-training weights are still safe at: %PREV%
echo  Restore with: copy /y "%PREV%" "%WEIGHTS%"
pause
exit /b 1

:bye
exit /b
