@echo off
chcp 65001 >nul
echo ============================================
echo   Install PyTorch (CUDA 12.8)
echo ============================================
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy
echo.
echo ---- Verify GPU ----
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
echo.
pause
