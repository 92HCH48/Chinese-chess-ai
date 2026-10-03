@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo ============================================
echo   Chess AI - PyTorch GPU Training
echo ============================================
echo.
echo  This runs forever. Press Ctrl+C to stop.
echo.
echo  Checking PyTorch...
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')" 2>nul
if errorlevel 1 (
    echo.
    echo ERROR: PyTorch not installed!
    echo Run: pip install torch
    echo Or visit: https://pytorch.org/get-started/locally/
    echo.
    pause
    exit /b 1
)
echo.
pause

:loop
echo.
echo [%date% %time%] ====== Cycle: Distill + Self-Play ======
python torch_train.py --mode infinite --games 50 --epochs 30 --rounds 3 --sp-games 10 --sp-epochs 10
echo.
echo [%date% %time%] Cycle done. Next...
goto loop
