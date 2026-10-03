@echo off
chcp 65001 >nul
title 东萍棋谱爬虫 - 每次300局自动去重
cd /d %~dp0

echo ============================================
echo   东萍象棋网棋谱爬虫
echo   默认每次抓 300 局，重复运行自动跳过已抓
echo ============================================
echo.
echo   1) 开始抓取（默认300局）
echo   2) 自定义本局数量
echo   3) 清空进度，从头开始
echo   4) 退出
echo.
set /p choice=请选择 (1/2/3/4): 

if "%choice%"=="1" (
    python kifu_spider.py --limit 300
)
if "%choice%"=="2" (
    set /p n=本次抓多少局: 
    python kifu_spider.py --limit %n%
)
if "%choice%"=="3" (
    python kifu_spider.py --reset --limit 300
)
if "%choice%"=="4" exit /b

echo.
echo 抓取结束，棋谱已存入 kifu\\ 下各分类目录。
pause
