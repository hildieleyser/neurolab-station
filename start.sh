#!/usr/bin/env bash
# Netholabs Station — LSL Recording Stack launcher (Linux/macOS)
set -euo pipefail

# Auto-detect Python
if command -v python3 &>/dev/null; then
    PY=python3
elif command -v python &>/dev/null; then
    PY=python
else
    echo "ERROR: Python not found. Install Python 3.11+ and add to PATH."
    exit 1
fi

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "  Netholabs Station — LSL Recording Stack"
echo "============================================================"
echo

echo "[1/6] Starting Gazepoint LSL bridge..."
"$PY" "$DIR/scripts/gazepoint_lsl.py" &
sleep 2

echo "[2/6] Starting Kernel Flow LSL bridge..."
"$PY" "$DIR/scripts/kernel_flow_lsl.py" &
sleep 3

echo "[3/6] Starting microphone bridge..."
"$PY" "$DIR/scripts/microphone_lsl.py" --channels 1 &
sleep 2

echo "[4/6] Checking LSL streams..."
echo
"$PY" "$DIR/check_streams.py"
echo

echo "[5/6] Launching dashboard..."
"$PY" "$DIR/dashboard.py" &

echo
echo "============================================================"
echo "  Pi Camera reminders:"
echo "  On Pi 1, run:  python3 scripts/pi_camera_lsl.py"
echo "  On Pi 2, run:  python3 scripts/pi_camera2_lsl.py"
echo "  Also start MJPEG:"
echo "    libcamera-vid -t 0 --width 640 --height 480 \\"
echo "      --framerate 30 --codec mjpeg --inline --listen \\"
echo "      -o tcp://0.0.0.0:8080"
echo "============================================================"
echo
echo "Done. All processes running in background."
echo "Press Ctrl+C to stop all."
wait
