@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo.
echo ============================================
echo   Learn from Game Records (CPU)
echo ============================================
echo.
echo  Step 1 (optional): python make_kifu.py --games 30
echo  Step 2: this script learns from kifu/ folder
echo.
pause

python kifu_train.py --kifu-dir kifu --epochs 100 --net fc

echo.
echo Done. Run main.py and choose hybrid mode to play.
echo.
pause
