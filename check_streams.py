"""
check_streams.py — Discover all active LSL streams on the local network.
Run this to verify that every device (Kernel Flow 2, Gazepoint, Microphone,
Pi Cameras) is visible before starting a LabRecorder session.
"""

import pylsl
import sys
import time


# ── Troubleshooting hints per stream ──────────────────────────────────────────

_HINTS = {
    "KernelFlow_Red": (
        "  - Is Kortex.exe running?\n"
        "  - Is the Flow device powered on and connected via USB?\n"
        "  - Run: python scripts/kernel_flow_lsl.py"
    ),
    "KernelFlow_IR": (
        "  - kernel_flow_lsl.py pushes Red, IR, and Quality together.\n"
        "  - If Red is missing too, see KernelFlow_Red hints above."
    ),
    "KernelFlow_Quality": (
        "  - kernel_flow_lsl.py pushes Red, IR, and Quality together.\n"
        "  - If Red is missing too, see KernelFlow_Red hints above."
    ),
    "Gazepoint": (
        "  - Is Gazepoint Control open and a participant calibrated?\n"
        "  - Run: python scripts/gazepoint_lsl.py"
    ),
    "AudioCapture or Microphone": (
        "  - Run: python scripts/microphone_lsl.py --channels 1\n"
        "  - Or launch AudioCapture.exe (LabRecorder companion app).\n"
        "  - Check that a microphone is plugged in and set as default."
    ),
    "PiCamera": (
        "  - On Raspberry Pi 1, run: python3 scripts/pi_camera_lsl.py\n"
        "  - Make sure the Pi is on the same network subnet.\n"
        "  - Check Windows Firewall allows UDP port 16571."
    ),
    "PiCamera2": (
        "  - On Raspberry Pi 2, run: python3 scripts/pi_camera2_lsl.py\n"
        "  - Make sure the Pi is on the same network subnet.\n"
        "  - Check Windows Firewall allows UDP port 16571."
    ),
}


def main():
    print("=" * 64)
    print("  Netholabs Station — LSL Stream Checker")
    print("  Scanning the network for active streams...")
    print("=" * 64)

    # Resolve all streams, waiting up to 5 seconds
    streams = pylsl.resolve_streams(wait_time=5.0)

    if not streams:
        print("\n  [!] No LSL streams found.")
        print("      - Make sure all devices are powered on and streaming.")
        print("      - Check that Windows Firewall allows UDP port 16571.")
        print("      - Ensure all devices are on the same subnet.\n")
        sys.exit(1)

    print(f"\n  Found {len(streams)} stream(s):\n")
    print(f"  {'#':<4} {'Name':<25} {'Type':<15} {'Channels':<10} {'Rate (Hz)':<10} {'Host'}")
    print(f"  {'-'*4} {'-'*25} {'-'*15} {'-'*10} {'-'*10} {'-'*20}")

    for i, info in enumerate(streams, 1):
        print(
            f"  {i:<4} {info.name():<25} {info.type():<15} "
            f"{info.channel_count():<10} {info.nominal_srate():<10.1f} {info.hostname()}"
        )

    # Check for expected streams.
    # Audio entry is a tuple = either source counts as present.
    expected = [
        "KernelFlow_Red",
        "KernelFlow_IR",
        "KernelFlow_Quality",
        "Gazepoint",
        ("AudioCapture", "Microphone"),   # AudioCapture.exe OR microphone_lsl.py
        "PiCamera",
        "PiCamera2",
    ]
    found_names = {info.name() for info in streams}

    print("\n" + "-" * 64)
    print("  Expected stream check:")
    missing = []
    for entry in expected:
        if isinstance(entry, tuple):
            label  = " or ".join(entry)
            ok     = any(any(e.lower() in f.lower() for f in found_names)
                         for e in entry)
        else:
            label  = entry
            ok     = any(entry.lower() in f.lower() for f in found_names)
        symbol = "[+]" if ok else "[!]"
        status = "OK" if ok else "MISSING"
        print(f"    {symbol} {label}: {status}")
        if not ok:
            missing.append(label)

    if missing:
        print(f"\n  WARNING: {len(missing)} expected stream(s) not found.\n")
        print("  Troubleshooting hints:")
        for m in missing:
            hint = _HINTS.get(m, "  - Check that the device is on and the bridge script is running.")
            print(f"\n  {m}:")
            print(hint)
        print()
    else:
        print("\n  All expected streams found! Ready to record.\n")

    print("=" * 64)


if __name__ == "__main__":
    main()
