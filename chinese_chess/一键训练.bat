@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ============================================
echo   Chess AI - One-Click Training
echo ============================================
echo.
echo  Step 1: Generate training data (distillation)
echo  Step 2: Train neural network
echo  Step 3: Evaluate
echo.
python train_local.py --games 20 --epochs 30 --net fc
echo.
echo Done! Run main.py to play against the AI.
echo.
pause
