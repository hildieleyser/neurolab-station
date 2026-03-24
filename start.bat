@echo off
setlocal
:: Auto-detect Python
where python >nul 2>&1 && (set PY=python) || (
    where python3 >nul 2>&1 && (set PY=python3) || (
        echo ERROR: Python not found. Install Python 3.11+ and add to PATH.
        pause & exit /b 1
    )
)
set DIR=%~dp0

echo ============================================================
echo   Netholabs Station — LSL Recording Stack
echo ============================================================
echo.

echo [1/7] Checking Kortex (Kernel Flow 2)...
tasklist /FI "IMAGENAME eq Kortex.exe" 2>NUL | find /I "Kortex.exe" >NUL
if ERRORLEVEL 1 (
    echo       Kortex not running -- launching...
    start "" "C:\Program Files\Kortex\Kortex.exe"
    timeout /t 4 /nobreak >nul
) else (
    echo       Kortex already running.
)
echo.

echo [2/7] Gazepoint Control must be open and calibrated.
echo       Press any key when ready...
pause >nul
echo.

echo [3/7] Starting Gazepoint LSL bridge...
start "Gazepoint LSL" "%PY%" "%DIR%scripts\gazepoint_lsl.py"
timeout /t 2 /nobreak >nul

echo [4/7] Starting Kernel Flow LSL bridge...
start "KernelFlow LSL" "%PY%" "%DIR%scripts\kernel_flow_lsl.py"
timeout /t 3 /nobreak >nul

echo [5/7] Starting microphone bridge...
start "Microphone LSL" "%PY%" "%DIR%scripts\microphone_lsl.py" --channels 1
timeout /t 2 /nobreak >nul

echo [6/7] Checking LSL streams...
echo.
"%PY%" "%DIR%check_streams.py"
echo.

echo [7/7] Launching dashboard...
start "Station Dashboard" "%PY%" "%DIR%dashboard.py"

echo.
echo ============================================================
echo   Pi Camera reminders:
echo   On Pi 1, run:  python3 scripts/pi_camera_lsl.py
echo   On Pi 2, run:  python3 scripts/pi_camera2_lsl.py
echo   Also start MJPEG: libcamera-vid -t 0 --width 640 --height 480
echo     --framerate 30 --codec mjpeg --inline --listen -o tcp://0.0.0.0:8080
echo ============================================================
echo.
echo Done. Press any key to close.
pause >nul
endlocal
