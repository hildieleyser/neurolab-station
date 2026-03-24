"""
pi_camera_lsl.py — Raspberry Pi 5 Camera → LSL timestamp stream.

This script runs on the Raspberry Pi. It captures frames from the Pi camera
at ~30 Hz and pushes a timestamp + frame number as an LSL outlet called
"PiCamera". LabRecorder on the Windows machine will discover this stream
over the local network and record it into the .xdf file.

Requirements (install on the Pi):
    sudo apt install -y python3-picamera2 python3-libcamera
    pip install pylsl

Usage:
    python3 pi_camera_lsl.py
"""

# ---------- Imports ----------

# picamera2 is the official Python library for Raspberry Pi cameras on
# Bookworm OS.  It wraps libcamera and provides a simple capture API.
from picamera2 import Picamera2

# pylsl provides Lab Streaming Layer bindings so we can broadcast data
# that LabRecorder (or any LSL consumer) can pick up over the network.
import pylsl

# time.time() gives us a wall-clock timestamp for each frame,
# and time.sleep() lets us throttle to the desired frame rate.
import time

# signal lets us handle Ctrl+C gracefully so the camera shuts down cleanly.
import signal
import sys

# ---------- Configuration ----------

# Target frame rate in Hz.  30 is a common choice for behavioral video.
TARGET_FPS = 30

# The time to sleep between frames to approximate the target rate.
# Actual capture time will eat into this, so effective rate may be
# slightly below 30 Hz.
FRAME_INTERVAL = 1.0 / TARGET_FPS

# LSL stream name — this is what appears in LabRecorder's stream list.
STREAM_NAME = "PiCamera"

# LSL stream type — "Markers" is appropriate for event/timestamp streams
# that don't carry continuous signal data.
STREAM_TYPE = "Markers"

# Number of channels per sample.  We send two values:
#   channel 0: wall-clock timestamp (seconds since epoch)
#   channel 1: frame number (integer counter, sent as float)
NUM_CHANNELS = 2

# ---------- Graceful shutdown ----------

# This flag is flipped by the signal handler so the main loop exits cleanly.
running = True


def handle_sigint(sig, frame):
    """Called when the user presses Ctrl+C.  Sets the flag to stop the loop."""
    global running
    print("\n[PiCamera LSL] Shutting down...")
    running = False


# Register the handler for SIGINT (Ctrl+C).
signal.signal(signal.SIGINT, handle_sigint)

# ---------- Main ----------


def main():
    # --- 1. Initialize the camera ---
    # Picamera2() auto-detects the connected camera module.
    picam2 = Picamera2()

    # create_preview_configuration() returns a config dict suitable for
    # live preview / streaming.  We set a modest resolution to keep
    # throughput high and CPU usage low.
    config = picam2.create_preview_configuration(
        main={"size": (640, 480)}  # width x height in pixels
    )

    # Apply the configuration to the camera hardware.
    picam2.configure(config)

    # Start the camera.  Frames are now being captured internally;
    # we pull them with capture_array() below.
    picam2.start()
    print("[PiCamera LSL] Camera started at 640x480.")

    # --- 2. Create the LSL outlet ---
    # StreamInfo describes the stream metadata that LSL broadcasts so
    # consumers (like LabRecorder) can discover it.
    info = pylsl.StreamInfo(
        name=STREAM_NAME,        # human-readable name
        type=STREAM_TYPE,         # stream type category
        channel_count=NUM_CHANNELS,  # number of values per sample
        nominal_srate=TARGET_FPS,    # expected samples per second
        channel_format=pylsl.cf_double64,  # 64-bit float for timestamps
        source_id="raspi5_cam"    # unique ID for this source device
    )

    # StreamOutlet is the object we push samples through.
    # It handles network advertisement and data transmission.
    outlet = pylsl.StreamOutlet(info)
    print(f"[PiCamera LSL] LSL outlet '{STREAM_NAME}' created ({NUM_CHANNELS}ch @ {TARGET_FPS}Hz).")
    print("[PiCamera LSL] Streaming... Press Ctrl+C to stop.\n")

    # --- 3. Capture loop ---
    frame_number = 0  # running counter of captured frames

    while running:
        # Record the time at the start of this iteration so we can
        # compensate for capture + push latency when sleeping.
        loop_start = time.time()

        # capture_array() grabs the latest frame as a NumPy array.
        # We don't send the pixels over LSL (too much data); instead we
        # just use this call to advance the camera and get a timestamp.
        _ = picam2.capture_array()

        # The wall-clock time right after capture — this is the timestamp
        # we associate with this frame.
        timestamp = time.time()

        # Increment the frame counter.
        frame_number += 1

        # Push a two-element sample: [timestamp, frame_number].
        # pylsl.local_clock() is used internally by LSL for
        # synchronization; we also embed our own wall-clock time so
        # the .xdf file contains an explicit epoch timestamp.
        outlet.push_sample([timestamp, float(frame_number)])

        # Print a status line every 30 frames (~once per second) so
        # we know the stream is alive without flooding the terminal.
        if frame_number % TARGET_FPS == 0:
            print(f"  Frame {frame_number:>7d}  |  timestamp {timestamp:.3f}")

        # --- 4. Throttle to target frame rate ---
        # Calculate how long this iteration took and sleep for the
        # remainder of the frame interval.
        elapsed = time.time() - loop_start
        sleep_time = FRAME_INTERVAL - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # --- 5. Cleanup ---
    # Stop the camera hardware gracefully.
    picam2.stop()
    print(f"[PiCamera LSL] Stopped after {frame_number} frames.")


if __name__ == "__main__":
    main()
