@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ============================================
echo   Chess AI - CPU Full Training
echo ============================================
echo.
echo  Step 1: Generate legal game records (search engine)
echo  Step 2: Learn from game records
echo  Step 3: Self-play reinforcement
echo.
echo  This runs in a loop. Press Ctrl+C to stop.
echo.
pause

set CYCLE=1

:loop
echo.
echo ====== Cycle %CYCLE%: Generate kifu (30 games) ======
python make_kifu.py --games 30 --time-ms 200

echo.
echo ====== Cycle %CYCLE%: Learn kifu (40 epochs) ======
python kifu_train.py --kifu-dir kifu --epochs 40 --net fc

echo.
echo ====== Cycle %CYCLE%: Self-play (5 rounds x 8 games) ======
python self_play_train.py --rounds 5 --games 8 --epochs 10 --net fc

set /a CYCLE+=1
echo.
echo [%date% %time%] Cycle done. Next...
goto loop
