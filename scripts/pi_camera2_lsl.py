"""
pi_camera2_lsl.py — Second Raspberry Pi Camera → LSL timestamp stream.

Identical to pi_camera_lsl.py but publishes as "PiCamera2" so the
dashboard picks it up in the Pi Camera 2 slot.

This script runs ON the Raspberry Pi at 192.168.1.23.
The Pi must also serve an MJPEG video stream for the dashboard:

    libcamera-vid -t 0 --width 640 --height 480 --framerate 30 \
        --codec mjpeg --inline --listen -o tcp://0.0.0.0:8080

Requirements (install on the Pi):
    sudo apt install -y python3-picamera2 python3-libcamera
    pip install pylsl

Usage:
    python3 pi_camera2_lsl.py
"""

from picamera2 import Picamera2
import pylsl
import time
import signal
import sys

TARGET_FPS     = 30
FRAME_INTERVAL = 1.0 / TARGET_FPS
STREAM_NAME    = "PiCamera2"
STREAM_TYPE    = "Markers"
NUM_CHANNELS   = 2

running = True

def handle_sigint(sig, frame):
    global running
    print("\n[PiCamera2 LSL] Shutting down...")
    running = False

signal.signal(signal.SIGINT, handle_sigint)


def main():
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (640, 480)})
    picam2.configure(config)
    picam2.start()
    print("[PiCamera2 LSL] Camera started at 640x480.")

    info = pylsl.StreamInfo(
        name=STREAM_NAME,
        type=STREAM_TYPE,
        channel_count=NUM_CHANNELS,
        nominal_srate=TARGET_FPS,
        channel_format=pylsl.cf_double64,
        source_id="raspi_cam2",
    )
    outlet = pylsl.StreamOutlet(info)
    print(f"[PiCamera2 LSL] LSL outlet '{STREAM_NAME}' created ({NUM_CHANNELS}ch @ {TARGET_FPS}Hz).")
    print("[PiCamera2 LSL] Streaming... Press Ctrl+C to stop.\n")

    frame_number = 0

    while running:
        loop_start = time.time()
        _ = picam2.capture_array()
        timestamp = time.time()
        frame_number += 1
        outlet.push_sample([timestamp, float(frame_number)])

        if frame_number % TARGET_FPS == 0:
            print(f"  Frame {frame_number:>7d}  |  timestamp {timestamp:.3f}")

        elapsed = time.time() - loop_start
        sleep_time = FRAME_INTERVAL - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    picam2.stop()
    print(f"[PiCamera2 LSL] Stopped after {frame_number} frames.")


if __name__ == "__main__":
    main()
