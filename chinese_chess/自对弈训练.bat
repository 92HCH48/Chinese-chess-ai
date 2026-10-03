@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ============================================
echo   Chess AI - Self-Play Training
echo ============================================
echo.
echo  Neural network plays against itself to get stronger.
echo  Default: 20 rounds, 10 games/round, 15 epochs/round
echo.
python self_play_train.py --rounds 20 --games 10 --epochs 15 --net fc
echo.
echo Done! Run main.py to play against the AI.
echo.
pause
