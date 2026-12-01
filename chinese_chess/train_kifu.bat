@echo off
title Kifu Training - auto-backup before training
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
set DATASET=data\kifu_u8.npz

echo.
echo ============================================================
echo   Kifu supervised training (policy network)
echo.
echo   Output file: %WEIGHTS%
echo   This is the model the GUI loads when you play.
echo   It is backed up automatically before training starts, so a
echo   failed run can always be rolled back.
echo ============================================================
echo.
echo   1) Quick     50 epochs, batch=64
echo   2) Standard 100 epochs, batch=128   [recommended]
echo   3) Deep     200 epochs, batch=128
echo   4) Custom
echo   5) FROM SCRATCH - random init, ignores existing weights
echo      (use this one: "continue" barely learns and can wreck the model)
echo   6) Exit
echo.
set /p choice=Enter 1/2/3/4/5/6: 

if "%choice%"=="1" goto quick
if "%choice%"=="2" goto standard
if "%choice%"=="3" goto deep
if "%choice%"=="4" goto custom
if "%choice%"=="5" goto fresh
if "%choice%"=="6" goto bye
echo Invalid choice.
pause
exit /b 1

:fresh
set FRESH=--fresh
set EPOCHS=100
set BATCH=128
set MODE_NOTE=FROM SCRATCH (random init; old curve archived as .prev.json)
goto run

:quick
set EPOCHS=50
set BATCH=64
set MODE_NOTE=continue from existing weights
goto run

:standard
set EPOCHS=100
set BATCH=128
set MODE_NOTE=continue from existing weights
goto run

:deep
set EPOCHS=200
set BATCH=128
set MODE_NOTE=continue from existing weights
goto run

:custom
set /p EPOCHS=Number of epochs [100]: 
set /p BATCH=Batch size [128]: 
if "%EPOCHS%"=="" set EPOCHS=100
if "%BATCH%"=="" set BATCH=128
set MODE_NOTE=continue from existing weights
goto run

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
echo ---- 2/3 Training: %EPOCHS% epochs, batch=%BATCH% ----
echo     Mode: %MODE_NOTE%
if exist "%DATASET%" echo     Using cached dataset %DATASET%
if not exist "%DATASET%" echo     No cache yet; parsing kifu first (~36s) and caching it
echo.
"%PYEXE%" kifu_train.py --kifu-dir kifu --data "%DATASET%" --epochs %EPOCHS% --batch-size %BATCH% --weights "%WEIGHTS%" %FRESH%

if errorlevel 9009 goto nopython
if errorlevel 1 goto failed

echo.
echo ---- 3/3 Done ----
echo     New weights written to %WEIGHTS%
echo     The GUI will load them next time it starts.
if exist "%PREV%" echo     Roll back to previous: copy /y "%PREV%" "%WEIGHTS%"
if exist "%ORIG%" echo     Roll back to original: copy /y "%ORIG%" "%WEIGHTS%"
echo.
set /p gen=Generate training-curve HTML? Enter Y to generate, any other key to skip: 
if /i "%gen%"=="Y" python make_report.py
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
