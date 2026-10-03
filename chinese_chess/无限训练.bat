@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ============================================
echo   Chess AI - Infinite Training Loop
echo ============================================
echo.
echo  This will run forever until you close the window.
echo  Each cycle: generate data + train + self-play.
echo.
echo  Press Ctrl+C to stop at any time.
echo.
pause

set COUNT=1

:loop
echo.
echo [%date% %time%] ====== Cycle %COUNT%: Distillation ======
python train_local.py --games 50 --epochs 30 --net fc --skip-eval

echo.
echo [%date% %time%] ====== Cycle %COUNT%: Self-Play ======
python self_play_train.py --rounds 5 --games 10 --epochs 10 --net fc

set /a COUNT+=1
echo.
echo [%date% %time%] Cycle %COUNT%-1 done. Starting next...
goto loop
