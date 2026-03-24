"""
gazepoint_lsl.py — Gazepoint GP3 → LSL stream.

Connects to Gazepoint Control on TCP port 4242, enables fixation and
best-point gaze streams, parses incoming XML records, and pushes gaze
coordinates to an LSL outlet named "Gazepoint".

Requirements:
    pip install pylsl

Usage:
    python gazepoint_lsl.py
    (Gazepoint Control must already be open and running)
"""

import re
import socket
import signal
import sys
import time

import pylsl

HOST = "127.0.0.1"
PORT = 4242

STREAM_NAME = "Gazepoint"
STREAM_TYPE = "Gaze"
TARGET_HZ   = 60   # GP3 standard; GP3 HD runs at 150 Hz

# Channels pushed per sample
CHANNEL_LABELS = ["FPOGX", "FPOGY", "FPOGD", "FPOGV", "BPOGX", "BPOGY"]
NUM_CHANNELS   = len(CHANNEL_LABELS)

# ── Graceful shutdown ──────────────────────────────────────────────────────────

running = True

def _sigint_handler(sig, frame):
    global running
    print("\n[Gazepoint LSL] Shutting down...")
    running = False

signal.signal(signal.SIGINT,  _sigint_handler)
signal.signal(signal.SIGTERM, _sigint_handler)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_attr(xml: str, name: str) -> str | None:
    """Return the value of a named XML attribute, or None if absent."""
    m = re.search(rf'\b{name}="([^"]*)"', xml)
    return m.group(1) if m else None

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Create LSL outlet ──────────────────────────────────────────────────────
    info = pylsl.StreamInfo(
        name           = STREAM_NAME,
        type           = STREAM_TYPE,
        channel_count  = NUM_CHANNELS,
        nominal_srate  = TARGET_HZ,
        channel_format = pylsl.cf_double64,
        source_id      = "gazepoint_gp3",
    )
    # Add per-channel metadata so LabRecorder annotates the XDF correctly.
    chns = info.desc().append_child("channels")
    units = {"FPOGD": "seconds", "FPOGV": "boolean"}
    for label in CHANNEL_LABELS:
        ch = chns.append_child("channel")
        ch.append_child_value("label", label)
        ch.append_child_value("unit",  units.get(label, "normalized"))
        ch.append_child_value("type",  "Gaze")

    outlet = pylsl.StreamOutlet(info)
    print(f"[Gazepoint LSL] Outlet '{STREAM_NAME}' created  ({NUM_CHANNELS} ch @ {TARGET_HZ} Hz)")

    # ── Connect to Gazepoint Control ──────────────────────────────────────────
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((HOST, PORT))
    except ConnectionRefusedError:
        print(f"[Gazepoint LSL] ERROR: Cannot reach Gazepoint Control on {HOST}:{PORT}")
        print("  → Make sure Gazepoint Control is open and a participant is calibrated.")
        sys.exit(1)

    sock.setblocking(False)

    # Ask GP3 to stream fixation + best-estimate gaze at full rate.
    for cmd in (
        b'<SET ID="ENABLE_SEND_DATA"    STATE="1" />\r\n',
        b'<SET ID="ENABLE_SEND_POG_FIX" STATE="1" />\r\n',
        b'<SET ID="ENABLE_SEND_POG_BEST" STATE="1" />\r\n',
    ):
        sock.send(cmd)

    print(f"[Gazepoint LSL] Connected. Streaming to LSL... (Ctrl+C to stop)")

    # ── Read loop ─────────────────────────────────────────────────────────────
    buf          = ""
    sample_count = 0
    last_report  = time.time()

    while running:
        # Non-blocking read; sleep briefly when nothing available.
        try:
            chunk = sock.recv(4096)
            if not chunk:          # remote closed
                print("[Gazepoint LSL] Connection closed by Gazepoint Control.")
                break
            buf += chunk.decode("utf-8", errors="ignore")
        except BlockingIOError:
            time.sleep(0.001)
            continue
        except OSError as exc:
            print(f"[Gazepoint LSL] Socket error: {exc}")
            break

        # Process every complete <REC … /> record in the buffer.
        while True:
            rec_start = buf.find("<REC")
            if rec_start == -1:
                buf = ""          # discard noise before next REC
                break
            rec_end = buf.find("/>", rec_start)
            if rec_end == -1:
                buf = buf[rec_start:]   # keep partial record
                break

            record = buf[rec_start : rec_end + 2]
            buf    = buf[rec_end + 2 :]

            try:
                fpogx = float(_parse_attr(record, "FPOGX") or 0.0)
                fpogy = float(_parse_attr(record, "FPOGY") or 0.0)
                fpogd = float(_parse_attr(record, "FPOGD") or 0.0)
                fpogv = float(_parse_attr(record, "FPOGV") or 0.0)
                bpogx = float(_parse_attr(record, "BPOGX") or 0.0)
                bpogy = float(_parse_attr(record, "BPOGY") or 0.0)
            except ValueError:
                continue

            outlet.push_sample([fpogx, fpogy, fpogd, fpogv, bpogx, bpogy])
            sample_count += 1

        # Status line every 5 s.
        now = time.time()
        if now - last_report >= 5.0:
            hz = sample_count / (now - last_report)
            print(f"  [Gazepoint LSL] {sample_count:>6d} samples  {hz:5.1f} Hz")
            sample_count = 0
            last_report  = now

    # ── Cleanup ───────────────────────────────────────────────────────────────
    try:
        sock.send(b'<SET ID="ENABLE_SEND_DATA" STATE="0" />\r\n')
    except OSError:
        pass
    sock.close()
    print("[Gazepoint LSL] Stopped.")


if __name__ == "__main__":
    main()
