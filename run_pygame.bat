@echo off
cd /d "%~dp0"
echo ========================================
echo   Traffic Light AI - Pygame Simulation
echo ========================================
echo.
echo  [DIEU KHIEN]
echo   W = Them xe Bac       S = Them xe Nam
echo   A = Them xe Tay       D = Them xe Dong
echo   T = Auto-spawn ON/OFF
echo   SPACE = Tam dung / Tiep tuc
echo   + / - = Tang / Giam toc do (1x, 2x, 3x)
echo   R = Reset              ESC = Thoat
echo.
echo ========================================
echo  LUU Y QUAN TRONG:
echo  Tat UNIKEY hoac bo go tieng Viet truoc khi chay!
echo  (Unikey bat se chan phim W/S/A/D)
echo ========================================
echo.

python -c "import pygame" 2>nul
if %errorlevel% neq 0 (
    echo [*] Dang cai pygame...
    pip install pygame -q
)

echo [*] Khoi dong simulation...
echo.
python -X utf8 src\simulation_visual.py
pause
