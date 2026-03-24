"""
kernel_flow_lsl.py — Kernel Flow 2 fNIRS → LSL streams.

Uses kernel.sdk.socket.SdkClient to subscribe to moments data (per-module
optical intensity at two wavelengths) and retained-channel quality, then
pushes all three as separate LSL outlets for synchronized recording via
LabRecorder.

Streams created
───────────────
  KernelFlow_Red      48 ch @ ~5 Hz   Zeroth-moment intensity, 690 nm (Red)
  KernelFlow_IR       48 ch @ ~5 Hz   Zeroth-moment intensity, 850 nm (IR)
  KernelFlow_Quality  48 ch @ ~5 Hz   Retained-channel percentage per module

Requirements:
    kernel.sdk.socket   (installed with Kortex)
    pip install pylsl numpy

Usage:
    python kernel_flow_lsl.py
    (Kortex must be running; Flow device should be powered on)
"""

import signal
import sys
import threading
import time

import numpy as np
import pylsl
from kernel.sdk.socket import MomentNumber, SdkClient, Wavelength

# ── Configuration ─────────────────────────────────────────────────────────────

# Study / API key for initialize_flow().  Leave API_KEY empty to skip the
# initialization step (safe if the device was already initialized this session).
STUDY_ID = "netholabs"
API_KEY  = ""        # ← paste your Kernel API key here if first run of session

MAX_MODULES  = 48    # Kernel Flow 2 maximum module count
STREAM_RATE  = 5.0   # fNIRS data arrives every ~200 ms

# ── Graceful shutdown ──────────────────────────────────────────────────────────

_running = True

def _sigint_handler(sig, frame):
    global _running
    print("\n[KernelFlow LSL] Shutting down...")
    _running = False

signal.signal(signal.SIGINT,  _sigint_handler)
signal.signal(signal.SIGTERM, _sigint_handler)

# ── LSL outlet factory ────────────────────────────────────────────────────────

def _make_outlet(name: str, labels: list[str], source_id: str) -> pylsl.StreamOutlet:
    info = pylsl.StreamInfo(
        name           = name,
        type           = "fNIRS",
        channel_count  = len(labels),
        nominal_srate  = STREAM_RATE,
        channel_format = pylsl.cf_float32,
        source_id      = source_id,
    )
    chns = info.desc().append_child("channels")
    for label in labels:
        ch = chns.append_child("channel")
        ch.append_child_value("label", label)
        ch.append_child_value("type",  "fNIRS")
    return pylsl.StreamOutlet(info)

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    module_labels = [f"M{i}" for i in range(MAX_MODULES)]

    outlet_red     = _make_outlet("KernelFlow_Red",     module_labels, "kf2_red")
    outlet_ir      = _make_outlet("KernelFlow_IR",      module_labels, "kf2_ir")
    outlet_quality = _make_outlet("KernelFlow_Quality", module_labels, "kf2_quality")

    print("[KernelFlow LSL] LSL outlets created:")
    print("  KernelFlow_Red      (48 ch @ ~5 Hz)")
    print("  KernelFlow_IR       (48 ch @ ~5 Hz)")
    print("  KernelFlow_Quality  (48 ch @ ~5 Hz)")

    # ── Connect to Kortex ─────────────────────────────────────────────────────
    print("[KernelFlow LSL] Connecting to Kortex...")
    try:
        client = SdkClient(autostart=True)
    except Exception as exc:
        print(f"[KernelFlow LSL] ERROR: {exc}")
        print("  → Make sure Kortex.exe is running.")
        sys.exit(1)

    usb = client.current_flow_usb_state()
    print(f"[KernelFlow LSL] Connected.  USB state: {usb}")

    # Optionally initialize (only needed once after power-on).
    if API_KEY:
        print("[KernelFlow LSL] Initializing Flow device...")
        client.initialize_flow(STUDY_ID, API_KEY)
        print("[KernelFlow LSL] Tuning...")
        client.tune()

    # ── Discover available modules ────────────────────────────────────────────
    try:
        modules = client.get_available_modules()
        print(f"[KernelFlow LSL] Available modules: {modules}")
    except Exception as exc:
        print(f"[KernelFlow LSL] Warning — could not enumerate modules ({exc}). Using 0–47.")
        modules = list(range(MAX_MODULES))

    # ── Shared state ──────────────────────────────────────────────────────────
    latest_red  = np.zeros(MAX_MODULES, dtype=np.float32)
    latest_ir   = np.zeros(MAX_MODULES, dtype=np.float32)
    _lock       = threading.Lock()
    _new_data   = threading.Event()

    # ── Moments callbacks (called on SDK background thread) ───────────────────

    def _make_cb(arr: np.ndarray, mod_idx: int):
        """Return a callback that stores the latest mean intensity for one module."""
        def cb(timestamps: np.ndarray, data: np.ndarray) -> None:
            # data shape: (t, 6) — 6 detectors, already averaged within-module sources
            # Use mean across detectors of the most recent time-step.
            val = float(np.nanmean(data[-1]))
            with _lock:
                arr[mod_idx] = val
            _new_data.set()
        return cb

    subscriptions = []
    for mod in modules:
        subscriptions.append(
            client.on_moments_by_module(
                MomentNumber.Zeroth, Wavelength.Red, mod, _make_cb(latest_red, mod)
            )
        )
        subscriptions.append(
            client.on_moments_by_module(
                MomentNumber.Zeroth, Wavelength.IR, mod, _make_cb(latest_ir, mod)
            )
        )

    # ── Retained-channels callback ────────────────────────────────────────────
    def _on_quality(timestamps: np.ndarray, data: np.ndarray) -> None:
        # data shape: (t, MAX_MODULES), values are retention percentages 0–100.
        row = np.clip(data[-1], 0.0, 100.0).astype(np.float32)
        outlet_quality.push_sample(row.tolist())

    subscriptions.append(client.on_retained_channels(_on_quality))

    print("[KernelFlow LSL] Subscribed to all modules. Streaming... (Ctrl+C to stop)\n")

    # ── Push loop ─────────────────────────────────────────────────────────────
    push_interval = 1.0 / STREAM_RATE
    sample_count  = 0
    last_report   = time.time()

    while _running:
        # Block until new moments data arrives (or timeout for status update).
        _new_data.wait(timeout=push_interval)
        _new_data.clear()

        with _lock:
            red_sample = latest_red.tolist()
            ir_sample  = latest_ir.tolist()

        outlet_red.push_sample(red_sample)
        outlet_ir.push_sample(ir_sample)
        sample_count += 1

        now = time.time()
        if now - last_report >= 5.0:
            hz = sample_count / (now - last_report)
            print(f"  [KernelFlow LSL] {sample_count:>5d} samples  {hz:.1f} Hz")
            sample_count = 0
            last_report  = now

    # ── Cleanup ───────────────────────────────────────────────────────────────
    for sub in subscriptions:
        try:
            sub.cancel()
        except Exception:
            pass
    client.stop()
    print("[KernelFlow LSL] Stopped.")


if __name__ == "__main__":
    main()
