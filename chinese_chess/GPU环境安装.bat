@echo off
chcp 65001 >nul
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
)
echo ============================================
echo   Install PyTorch (CUDA 12.8)
echo ============================================
"%PYEXE%" -m pip install --upgrade pip
"%PYEXE%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
"%PYEXE%" -m pip install numpy
echo.
echo ---- Verify GPU ----
"%PYEXE%" -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
echo.
pause
