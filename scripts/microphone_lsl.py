"""
microphone_lsl.py — Microphone → LSL stream (Python alternative to AudioCapture.exe)

Captures audio from the default recording device (or a specified device) and
pushes it as an LSL outlet named "Microphone" (type "Audio").

Use this if AudioCapture.exe is unavailable or you need more control over the
device / sample rate.  Do NOT run both at the same time.

Streams created
───────────────
  Microphone   1 ch  @  44100 Hz   float32   (mono, normalised –1 … +1)

Usage:
    python microphone_lsl.py                   # default device
    python microphone_lsl.py --list            # list available devices
    python microphone_lsl.py --device 2        # specific device index
    python microphone_lsl.py --rate 16000      # lower sample rate
    python microphone_lsl.py --channels 2      # stereo (pushed as 2-ch LSL stream)

Requirements  (install one of):
    pip install sounddevice        ← preferred
    pip install pyaudio            ← fallback
"""

import argparse
import signal
import sys
import time

import numpy as np
import pylsl

# ── Config ────────────────────────────────────────────────────────────────────

STREAM_NAME = "Microphone"
STREAM_TYPE = "Audio"
CHUNK_FRAMES = 1024      # frames per callback (≈23 ms at 44100 Hz)

# ── Graceful shutdown ──────────────────────────────────────────────────────────

_running = True

def _stop(sig=None, frame=None):
    global _running
    print("\n[Microphone LSL] Stopping…")
    _running = False

signal.signal(signal.SIGINT,  _stop)
signal.signal(signal.SIGTERM, _stop)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_outlet(channels: int, rate: int) -> pylsl.StreamOutlet:
    info = pylsl.StreamInfo(
        STREAM_NAME, STREAM_TYPE, channels, rate,
        pylsl.cf_float32, f"mic_{rate}_{channels}ch")
    chns = info.desc().append_child("channels")
    for i in range(channels):
        ch = chns.append_child("channel")
        ch.append_child_value("label", "L" if i == 0 else "R")
        ch.append_child_value("type", "Audio")
    return pylsl.StreamOutlet(info, chunk_size=CHUNK_FRAMES)


def _log_rms(arr: np.ndarray, rate: int, t_last: list) -> None:
    """Print RMS level every 5 s."""
    now = time.time()
    if now - t_last[0] >= 5.0:
        rms    = float(np.sqrt(np.mean(arr ** 2)))
        rms_db = 20.0 * np.log10(max(rms, 1e-9))
        print(f"  [Microphone LSL]  {len(arr) / rate:.3f} s chunk  |  "
              f"RMS {rms_db:+.1f} dBFS")
        t_last[0] = now


# ── sounddevice backend ───────────────────────────────────────────────────────

def _run_sounddevice(device, rate: int, channels: int) -> None:
    import sounddevice as sd

    if device is None:
        dev_info = sd.query_devices(kind="input")
    else:
        dev_info = sd.query_devices(device)
    print(f"[Microphone LSL] sounddevice  |  "
          f"device: {dev_info['name']!r}  |  {channels} ch @ {rate} Hz")

    outlet  = _make_outlet(channels, rate)
    t_last  = [time.time()]

    def _cb(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"  [!] {status}")
        arr = indata.astype(np.float32)          # (frames, channels)
        outlet.push_chunk(arr.tolist())
        _log_rms(arr[:, 0], rate, t_last)

    print("[Microphone LSL] Streaming…  (Ctrl+C to stop)\n")
    with sd.InputStream(device=device, samplerate=rate, channels=channels,
                        blocksize=CHUNK_FRAMES, dtype="float32",
                        callback=_cb):
        while _running:
            time.sleep(0.1)

    print("[Microphone LSL] Stopped.")


# ── pyaudio backend ───────────────────────────────────────────────────────────

def _run_pyaudio(device, rate: int, channels: int) -> None:
    import pyaudio

    pa = pyaudio.PyAudio()
    if device is None:
        device = pa.get_default_input_device_info()["index"]
    dev_name = pa.get_device_info_by_index(device)["name"]
    print(f"[Microphone LSL] pyaudio  |  device: {dev_name!r}  |  "
          f"{channels} ch @ {rate} Hz")

    outlet = _make_outlet(channels, rate)
    t_last = [time.time()]

    def _cb(in_data, frame_count, time_info, status):
        arr = (np.frombuffer(in_data, dtype=np.float32)
               .reshape(frame_count, channels))
        outlet.push_chunk(arr.tolist())
        _log_rms(arr[:, 0], rate, t_last)
        return (in_data, pyaudio.paContinue)

    stream = pa.open(
        format=pyaudio.paFloat32,
        channels=channels,
        rate=rate,
        input=True,
        input_device_index=device,
        frames_per_buffer=CHUNK_FRAMES,
        stream_callback=_cb,
    )
    stream.start_stream()
    print("[Microphone LSL] Streaming…  (Ctrl+C to stop)\n")

    while _running and stream.is_active():
        time.sleep(0.1)

    stream.stop_stream()
    stream.close()
    pa.terminate()
    print("[Microphone LSL] Stopped.")


# ── Entry ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Microphone → LSL stream")
    parser.add_argument("--device",   type=int, default=None,
                        help="Audio input device index (default: system default)")
    parser.add_argument("--rate",     type=int, default=44100,
                        help="Sample rate in Hz (default: 44100)")
    parser.add_argument("--channels", type=int, default=1,
                        help="Number of input channels (default: 1 = mono)")
    parser.add_argument("--list",     action="store_true",
                        help="List available audio devices and exit")
    args = parser.parse_args()

    # Try sounddevice first, then pyaudio
    try:
        import sounddevice as sd
        if args.list:
            print(sd.query_devices())
            return
        _run_sounddevice(args.device, args.rate, args.channels)
        return
    except ImportError:
        pass

    try:
        import pyaudio
        if args.list:
            pa = pyaudio.PyAudio()
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                if d["maxInputChannels"] > 0:
                    print(f"  [{i:2d}]  {d['name']}  "
                          f"({d['maxInputChannels']} in ch)")
            pa.terminate()
            return
        _run_pyaudio(args.device, args.rate, args.channels)
        return
    except ImportError:
        pass

    print("[!] No audio backend installed.")
    print("    Run one of:")
    print("      pip install sounddevice   ← recommended")
    print("      pip install pyaudio")
    sys.exit(1)


if __name__ == "__main__":
    main()
