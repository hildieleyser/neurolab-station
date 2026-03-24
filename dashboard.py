"""
dashboard.py — Netholabs Station live recording dashboard

Layout
------
  +-- header: status dots ---------------------------------------------------+
  +-- recording toolbar: save path -- filename -- [START RECORDING] -- timer-+
  +--------------------------------------------+-----------------------------+
  |  HEMODYNAMIC RESPONSE  (avg, 30 s window)  |  GAZE POSITION              |
  |  --- Red 690 nm   --- IR 850 nm            |  XY scatter trail           |
  |  |stim| markers                            |                             |
  +---------------------+---------------------+-----------------------------+
  |  Red topomap        |  IR topomap         |  Pi Camera 1  | Pi Camera 2 |
  |                     |                     |  video+telem  |  video+telem|
  +---------------------+---------------------+--------------+--------------+
  |  Channel Quality  ████████ 38/48 active   |  USB Webcam                 |
  +--------------------------------------------+-----------------------------+
  |                                            |  Microphone waveform + VU   |
  +--------------------------------------------+-----------------------------+
"""

import collections
import datetime
import os
import platform
import socket
import subprocess
import sys
import threading
import time

os.environ["PYQTGRAPH_QT_LIB"] = "PyQt5"

import cv2
import numpy as np
import pyqtgraph as pg
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
from PyQt5 import QtCore, QtGui, QtWidgets

import pylsl

# ── Recording defaults ─────────────────────────────────────────────────────────
DEFAULT_SAVE_DIR = os.path.join(os.path.expanduser("~"), "Documents", "CurrentStudy")


# ── LabRecorder TCP remote control ─────────────────────────────────────────────

class _LabRecorderClient:
    """Text-protocol TCP socket to LabRecorder remote control (port 22345).
    LabRecorder must be running (launched by start.bat) for commands to work."""

    HOST    = "localhost"
    PORT    = 22345
    TIMEOUT = 2.0

    def _send(self, *commands: str) -> bool:
        try:
            with socket.create_connection(
                    (self.HOST, self.PORT), timeout=self.TIMEOUT) as s:
                for cmd in commands:
                    s.sendall((cmd + "\n").encode("utf-8"))
            return True
        except Exception as exc:
            print(f"[LabRecorder] {exc}")
            return False

    def is_alive(self) -> bool:
        try:
            socket.create_connection((self.HOST, self.PORT), timeout=0.4).close()
            return True
        except Exception:
            return False

    def start(self, save_dir: str, filename: str) -> bool:
        os.makedirs(save_dir, exist_ok=True)
        root = save_dir.rstrip("/\\") + os.sep
        return self._send(
            "select all",
            f"filename {{root:{root}}} {{template:{filename}}}",
            "start",
        )

    def stop(self) -> bool:
        return self._send("stop")


class _XdfWatchdog:
    """Monitors expected XDF file to ensure LabRecorder is actually writing."""

    CHECK_INTERVAL_S = 5
    MIN_SIZE_BYTES   = 1024          # XDF header alone is ~few KB

    def __init__(self):
        self.expected_path: str | None = None
        self._last_size: int = -1
        self._stall_count: int = 0
        self._file_seen: bool = False

    def arm(self, xdf_path: str) -> None:
        self.expected_path = xdf_path
        self._last_size    = -1
        self._stall_count  = 0
        self._file_seen    = False

    def disarm(self) -> None:
        self.expected_path = None

    def check(self) -> tuple[str, str]:
        """Returns (status, detail).
        status: 'ok' | 'warning' | 'critical'"""
        if not self.expected_path:
            return ("ok", "")
        try:
            sz = os.path.getsize(self.expected_path)
            self._file_seen = True
            if sz == self._last_size:
                self._stall_count += 1
                if self._stall_count >= 3:
                    return ("critical",
                            f"XDF file has NOT grown for {self._stall_count * self.CHECK_INTERVAL_S}s!")
                return ("warning",
                        f"XDF file size unchanged ({sz:,} bytes) — may be stalled")
            self._stall_count = 0
            self._last_size = sz
            return ("ok", f"XDF: {sz / 1048576:.1f} MB")
        except FileNotFoundError:
            if self._file_seen:
                return ("critical", "XDF file DISAPPEARED from disk!")
            return ("warning", "XDF file not yet created — waiting for LabRecorder...")
        except OSError as e:
            return ("warning", f"Cannot read XDF: {e}")

    def verify_final(self) -> tuple[bool, str]:
        """After recording stops, verify the XDF file exists and is non-trivial."""
        if not self.expected_path:
            return (False, "No expected XDF path set")
        # Give LabRecorder a moment to flush
        for attempt in range(6):
            try:
                sz = os.path.getsize(self.expected_path)
                if sz >= self.MIN_SIZE_BYTES:
                    return (True, f"XDF saved: {self.expected_path}\nSize: {sz / 1048576:.1f} MB")
                if attempt < 5:
                    time.sleep(0.5)
            except FileNotFoundError:
                if attempt < 5:
                    time.sleep(0.5)
            except OSError as e:
                return (False, f"OS error checking XDF: {e}")
        # Final check
        try:
            sz = os.path.getsize(self.expected_path)
            if sz < self.MIN_SIZE_BYTES:
                return (False,
                        f"XDF file exists but is only {sz} bytes — recording likely failed!\n"
                        f"Path: {self.expected_path}")
        except FileNotFoundError:
            return (False,
                    f"XDF FILE NOT FOUND — recording was LOST!\n"
                    f"Expected: {self.expected_path}\n\n"
                    f"LabRecorder may have failed silently.\n"
                    f"Check LabRecorder window for errors.")
        return (False, "Unknown verification failure")


# ── Camera video capture (background thread) ──────────────────────────────────

class _CamCapture(threading.Thread):
    """Connects to a camera (URL or device index) on a daemon thread.
    Reconnects automatically on drop.  Call stop() to shut down.
    Optionally records to an AVI file when start_recording()/stop_recording()
    are called."""

    def __init__(self, source, name: str = "CamCapture",
                 lsl_stream_name: str | None = None) -> None:
        super().__init__(daemon=True, name=name)
        self._source  = source          # str URL or int device index
        self._label   = name
        self._frame:  np.ndarray | None = None
        self._lock    = threading.Lock()
        self._running = True
        self._ok      = False
        # Recording
        self._rec_path: str | None = None
        self._writer: cv2.VideoWriter | None = None
        self._rec_lock = threading.Lock()
        # Optional LSL outlet for frame timestamps
        self._lsl_outlet: pylsl.StreamOutlet | None = None
        if lsl_stream_name:
            info = pylsl.StreamInfo(
                name=lsl_stream_name,
                type="VideoTimestamps",
                channel_count=2,
                nominal_srate=30,
                channel_format=pylsl.cf_double64,
                source_id=lsl_stream_name.lower().replace(" ", "_"),
            )
            chns = info.desc().append_child("channels")
            for label, unit in [("timestamp", "seconds"), ("frame_number", "count")]:
                ch = chns.append_child("channel")
                ch.append_child_value("label", label)
                ch.append_child_value("unit", unit)
            self._lsl_outlet = pylsl.StreamOutlet(info)
            print(f"[{self._label}] LSL stream '{lsl_stream_name}' created")

    @property
    def connected(self) -> bool:
        return self._ok

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def start_recording(self, path: str, fps: float = 15.0) -> None:
        """Begin saving frames to an AVI file (crash-safe container)."""
        with self._rec_lock:
            self._rec_path = path
            self._rec_fps  = fps
            # Writer is created on first frame so we know the resolution

    def stop_recording(self) -> None:
        """Stop saving and close the video file."""
        with self._rec_lock:
            if self._writer:
                self._writer.release()
                print(f"[{self._label}] Saved recording: {self._rec_path}")
                self._writer = None
            self._rec_path = None

    def stop(self) -> None:
        self._running = False
        self.stop_recording()

    def run(self) -> None:
        self._lsl_frame_num = 0
        while self._running:
            print(f"[{self._label}] Connecting to {self._source} ...")
            cap = cv2.VideoCapture(self._source)
            self._ok = cap.isOpened()
            if self._ok:
                print(f"[{self._label}] Connected.")
            while self._running and cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    with self._lock:
                        self._frame = rgb
                    self._ok = True
                    # Push LSL timestamp if outlet is active
                    if self._lsl_outlet:
                        self._lsl_frame_num += 1
                        self._lsl_outlet.push_sample(
                            [time.time(), float(self._lsl_frame_num)],
                            pylsl.local_clock())
                    # Write frame to disk if recording
                    with self._rec_lock:
                        if self._rec_path and self._writer is None:
                            h, w = frame.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                            self._writer = cv2.VideoWriter(
                                self._rec_path, fourcc, self._rec_fps, (w, h))
                            if self._writer.isOpened():
                                print(f"[{self._label}] Recording to {self._rec_path} ({w}x{h})")
                            else:
                                print(f"[{self._label}] ERROR: could not open {self._rec_path}")
                                self._writer = None
                        if self._writer:
                            self._writer.write(frame)
                else:
                    self._ok = False
                    break
            cap.release()
            self._ok = False
            if self._running:
                print(f"[{self._label}] Disconnected -- retrying in 3 s ...")
                time.sleep(3.0)
        print(f"[{self._label}] Stopped.")


# Keep old name as alias for compatibility
_PiCamCapture = _CamCapture


class _ScreenRecorder(threading.Thread):
    """Records the screen to an AVI file (crash-safe) on a daemon thread.
    AVI writes headers up-front so the file is playable even if the
    process is killed.  Call stop() to finish and close the video file."""

    def __init__(self, path: str, fps: float = 15.0) -> None:
        super().__init__(daemon=True, name="ScreenRecorder")
        # Force .avi extension for crash safety
        self._path    = path.rsplit(".", 1)[0] + ".avi"
        self._fps     = fps
        self._running = True

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        from PIL import ImageGrab
        # Grab one frame to get screen dimensions
        first = np.array(ImageGrab.grab())
        h, w = first.shape[:2]
        # Scale down to half for smaller file size
        out_w, out_h = w // 2, h // 2

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(self._path, fourcc, self._fps, (out_w, out_h))
        if not writer.isOpened():
            print(f"[ScreenRec] ERROR: could not open {self._path}")
            return
        print(f"[ScreenRec] Recording to {self._path}  ({out_w}x{out_h} @ {self._fps} fps)")

        interval = 1.0 / self._fps
        while self._running:
            t0 = time.perf_counter()
            img = np.array(ImageGrab.grab())
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            small = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(small)
            elapsed = time.perf_counter() - t0
            sleep_t = interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

        writer.release()
        print(f"[ScreenRec] Saved {self._path}")


# ── Kernel Flow 2 scalp layout ───────────────────────────────────────────────
_KF2_POS = np.array([
    (-0.12, 0.72), ( 0.12, 0.72),
    (-0.36, 0.52), (-0.12, 0.52), ( 0.12, 0.52), ( 0.36, 0.52),
    (-0.48, 0.32), (-0.24, 0.32), ( 0.00, 0.32), ( 0.24, 0.32), ( 0.48, 0.32),
    (-0.60, 0.12), (-0.36, 0.12), (-0.12, 0.12), ( 0.12, 0.12), ( 0.36, 0.12), ( 0.60, 0.12),
    (-0.60,-0.08), (-0.36,-0.08), (-0.12,-0.08), ( 0.12,-0.08), ( 0.36,-0.08), ( 0.60,-0.08),
    (-0.54,-0.28), (-0.30,-0.28), (-0.06,-0.28), ( 0.06,-0.28), ( 0.30,-0.28), ( 0.54,-0.28),
    (-0.42,-0.48), (-0.21,-0.48), ( 0.00,-0.48), ( 0.21,-0.48), ( 0.42,-0.48),
    (-0.28,-0.65), (-0.09,-0.65), ( 0.09,-0.65), ( 0.28,-0.65),
    (-0.12,-0.80), ( 0.12,-0.80),
], dtype=np.float32)

_REGIONS = [
    ("Frontal",     0.00,  0.88),
    ("Motor",       0.00,  0.20),
    ("Parietal",    0.00, -0.35),
    ("Occipital",   0.00, -0.92),
    ("L.Temporal", -0.88,  0.00),
    ("R.Temporal",  0.88,  0.00),
]

_TOPO_CMAP = pg.colormap.ColorMap(
    pos=np.array([0.0, 0.5, 1.0]),
    color=np.array([
        [ 20,  60, 210, 255],
        [230, 230, 230, 255],
        [210,  30,  30, 255],
    ], dtype=np.uint8),
)


class _TopoInterp:
    RES = 120

    def __init__(self, positions: np.ndarray) -> None:
        xs = np.linspace(-1.15, 1.15, self.RES)
        ys = np.linspace(-1.15, 1.15, self.RES)
        gx, gy = np.meshgrid(xs, ys)
        self._grid_pts  = np.column_stack([gx.ravel(), gy.ravel()])
        self._head_mask = (gx**2 + gy**2) <= 1.0
        self._tri       = Delaunay(positions)

    def to_rgba(self, values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        interp = LinearNDInterpolator(self._tri, values)
        grid   = interp(self._grid_pts).reshape(self.RES, self.RES)
        mid    = (vmin + vmax) / 2.0
        half   = max((vmax - vmin) / 2.0, 1e-9)
        norm   = np.clip((grid - mid) / half * 0.5 + 0.5, 0.0, 1.0)
        lut    = _TOPO_CMAP.getLookupTable(nPts=256, alpha=True)
        idx    = (norm * 255).astype(np.uint8)
        rgba   = lut[idx]
        rgba[~self._head_mask | np.isnan(grid)] = 0
        return rgba.astype(np.uint8)


# ── Configuration ────────────────────────────────────────────────────────────

WINDOW_SECS    = 30
FNIRS_HZ       = 5
N_MODULES      = 48
GAZE_TRAIL     = 250
AUDIO_RATE     = 44100
AUDIO_BUF_SECS = 2

LSL_RED      = "KernelFlow_Red"
LSL_IR       = "KernelFlow_IR"
LSL_QUALITY  = "KernelFlow_Quality"
LSL_GAZE     = "Gazepoint"
LSL_MARKERS  = "StimulusMarkers"
LSL_KF_MARKS = "MAB_Kernel_Markers"
LSL_AUDIO    = ("AudioCapture", "Microphone")
LSL_PICAM    = "PiCamera"
LSL_PICAM2   = "PiCamera2"

MARKER_PALETTE = {
    "trial_start":  (  0, 230,  90),
    "trial_end":    (230,  60,  60),
    "tier1":        (255, 190,   0),
    "tier2":        (255, 130,   0),
    "tier3":        ( 60, 200, 255),
    "tier4":        (200,  80, 255),
}
MARKER_DEFAULT = (220, 220, 60)


# ── LSL worker thread ────────────────────────────────────────────────────────

class _LSLWorker(QtCore.QThread):
    sig_red     = QtCore.pyqtSignal(list)
    sig_ir      = QtCore.pyqtSignal(list)
    sig_quality = QtCore.pyqtSignal(list)
    sig_gaze    = QtCore.pyqtSignal(list)
    sig_marker  = QtCore.pyqtSignal(str)
    sig_audio   = QtCore.pyqtSignal(list)
    sig_picam   = QtCore.pyqtSignal(float, int)   # wall_ts, frame_number
    sig_picam2  = QtCore.pyqtSignal(float, int)   # wall_ts, frame_number
    sig_status  = QtCore.pyqtSignal(dict)

    _NUMERIC = {LSL_RED: "sig_red", LSL_IR: "sig_ir",
                LSL_QUALITY: "sig_quality", LSL_GAZE: "sig_gaze"}
    _STRING  = {LSL_MARKERS, LSL_KF_MARKS}
    _AUDIO   = set(LSL_AUDIO)
    _CAMERA  = {LSL_PICAM, LSL_PICAM2}

    def run(self) -> None:
        inlets: dict[str, pylsl.StreamInlet] = {}
        status: dict[str, bool] = {}

        while not self.isInterruptionRequested():
            all_targets = set(self._NUMERIC) | self._STRING | self._AUDIO | self._CAMERA
            for name in all_targets:
                if name not in inlets:
                    found = pylsl.resolve_byprop("name", name, timeout=0.05)
                    if found:
                        inlets[name] = pylsl.StreamInlet(
                            found[0], max_buflen=2, recover=True)
                        status[name] = True
                        self.sig_status.emit(dict(status))

            dead = []
            for name, inlet in inlets.items():
                try:
                    if name in self._STRING:
                        s, _ = inlet.pull_sample(timeout=0.0)
                        if s:
                            self.sig_marker.emit(str(s[0]))
                    elif name in self._AUDIO:
                        chunks, _ = inlet.pull_chunk(timeout=0.0, max_samples=4096)
                        if chunks:
                            arr = np.array(chunks, dtype=np.float32)
                            arr = arr.mean(axis=1) if (arr.ndim == 2 and arr.shape[1] > 1) \
                                  else arr.flatten()
                            self.sig_audio.emit(arr.tolist())
                    elif name in self._CAMERA:
                        chunks, _ = inlet.pull_chunk(timeout=0.0, max_samples=10)
                        sig = self.sig_picam if name == LSL_PICAM else self.sig_picam2
                        for s in chunks:
                            sig.emit(float(s[0]), int(s[1]))
                    else:
                        chunks, _ = inlet.pull_chunk(timeout=0.0, max_samples=32)
                        sig = self._NUMERIC[name]
                        for s in chunks:
                            getattr(self, sig).emit(s)
                except pylsl.LostError:
                    dead.append(name)
                except Exception:
                    pass

            for name in dead:
                del inlets[name]
                status[name] = False
                self.sig_status.emit(dict(status))

            time.sleep(0.008)


# ── Dashboard ────────────────────────────────────────────────────────────────

class Dashboard(QtWidgets.QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Netholabs Station — Live Recording")
        self.resize(1440, 920)

        N = WINDOW_SECS * FNIRS_HZ

        self._buf_red  = np.full((N_MODULES, N), np.nan, dtype=np.float32)
        self._buf_ir   = np.full((N_MODULES, N), np.nan, dtype=np.float32)
        self._col      = 0

        self._avg_red: collections.deque = collections.deque([0.0] * N, maxlen=N)
        self._avg_ir:  collections.deque = collections.deque([0.0] * N, maxlen=N)

        N_ACT = min(len(_KF2_POS), N_MODULES)
        self._topo_interp       = _TopoInterp(_KF2_POS[:N_ACT])
        self._latest_red        = np.zeros(N_ACT, dtype=np.float32)
        self._latest_ir         = np.zeros(N_ACT, dtype=np.float32)
        self._topo_baseline_red = np.zeros(N_ACT, dtype=np.float32)
        self._topo_baseline_ir  = np.zeros(N_ACT, dtype=np.float32)

        self._gaze_x: collections.deque = collections.deque(maxlen=GAZE_TRAIL)
        self._gaze_y: collections.deque = collections.deque(maxlen=GAZE_TRAIL)

        self._marker_events: list[tuple[int, str]] = []

        # Audio
        self._audio_buf = collections.deque(maxlen=AUDIO_RATE * AUDIO_BUF_SECS)
        self._audio_rms = 0.0

        # Pi Camera (LSL telemetry)
        self._picam_frames   = 0
        self._picam_fps_buf: collections.deque = collections.deque(maxlen=60)
        self._picam_last_ts  = 0.0

        # Pi Camera (live video via TCP/RTSP)
        self._picam_cap: _PiCamCapture | None = None

        # Pi Camera 2 (LSL telemetry)
        self._picam2_frames   = 0
        self._picam2_fps_buf: collections.deque = collections.deque(maxlen=60)
        self._picam2_last_ts  = 0.0

        # Pi Camera 2 (live video via TCP/RTSP)
        self._picam2_cap: _PiCamCapture | None = None

        # USB Webcam
        self._usb_cam_cap: _CamCapture | None = None

        # Screen recorder
        self._screen_rec: _ScreenRecorder | None = None

        self._t0 = time.time()

        # Recording
        self._recording    = False
        self._rec_t0       = 0.0
        self._rec_xdf_path: str | None = None
        self._lr           = _LabRecorderClient()
        self._xdf_dog      = _XdfWatchdog()
        _ri = pylsl.StreamInfo("DashboardMarkers", "Markers", 1, 0,
                               pylsl.cf_string, "dash_markers_out")
        self._marker_outlet = pylsl.StreamOutlet(_ri)

        pg.setConfigOptions(antialias=True, background="#0d0d0d", foreground="#cccccc")
        self._build_ui()
        self._start_lsl()

        # Auto-connect Pi cameras and USB webcam
        QtCore.QTimer.singleShot(500, self._auto_connect_cameras)

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(4)

        # ── Header ────────────────────────────────────────────────────────────
        hdr = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("NETHOLABS  STATION  LIVE RECORDING")
        title.setStyleSheet(
            "color:#00ff99;font-size:14px;font-weight:bold;font-family:monospace;")
        hdr.addWidget(title)
        hdr.addStretch()

        self._dots: dict[str, QtWidgets.QLabel] = {}
        for key, label in [(LSL_RED, "fNIRS"), (LSL_GAZE, "Gaze"),
                           (LSL_MARKERS, "Stim"), ("mic", "Mic"),
                           (LSL_PICAM, "PiCam1"), (LSL_PICAM2, "PiCam2"),
                           ("usb", "USB")]:
            d = QtWidgets.QLabel(f"● {label}")
            d.setStyleSheet(
                "color:#444;font-size:12px;font-family:monospace;margin:0 6px;")
            hdr.addWidget(d)
            self._dots[key] = d

        self._time_lbl = QtWidgets.QLabel("00:00:00")
        self._time_lbl.setStyleSheet(
            "color:#888;font-size:13px;font-family:monospace;")
        hdr.addWidget(self._time_lbl)
        root.addLayout(hdr)

        # ── Recording toolbar ─────────────────────────────────────────────────
        rec_bar = QtWidgets.QHBoxLayout()
        rec_bar.setSpacing(6)

        self._lr_dot = QtWidgets.QLabel("● LabRecorder")
        self._lr_dot.setStyleSheet(
            "color:#ff4444;font-family:monospace;font-size:11px;font-weight:bold;")
        rec_bar.addWidget(self._lr_dot)

        rec_bar.addSpacing(6)

        save_lbl = QtWidgets.QLabel("Save:")
        save_lbl.setStyleSheet("color:#888;font-family:monospace;font-size:10px;")
        rec_bar.addWidget(save_lbl)

        self._save_dir_edit = QtWidgets.QLineEdit(DEFAULT_SAVE_DIR)
        self._save_dir_edit.setStyleSheet(
            "QLineEdit{background:#1a1a1a;color:#aaa;border:1px solid #333;"
            "font-family:monospace;font-size:10px;padding:1px 6px;border-radius:2px;}")
        self._save_dir_edit.setMinimumWidth(270)
        self._save_dir_edit.setMaximumHeight(22)
        rec_bar.addWidget(self._save_dir_edit)

        browse_btn = QtWidgets.QPushButton("...")
        browse_btn.setFixedSize(26, 22)
        browse_btn.setStyleSheet(
            "QPushButton{background:#222;color:#aaa;border:1px solid #333;"
            "border-radius:2px;}QPushButton:hover{background:#2d2d2d;}")
        browse_btn.clicked.connect(self._browse_save_dir)
        rec_bar.addWidget(browse_btn)

        open_btn = QtWidgets.QPushButton("Open folder")
        open_btn.setFixedHeight(22)
        open_btn.setStyleSheet(
            "QPushButton{background:#1a1a1a;color:#666;border:1px solid #2a2a2a;"
            "font-family:monospace;font-size:10px;padding:0 8px;border-radius:2px;}"
            "QPushButton:hover{color:#aaa;border-color:#444;}")
        open_btn.clicked.connect(self._open_recordings)
        rec_bar.addWidget(open_btn)

        rec_bar.addStretch()

        fname_lbl = QtWidgets.QLabel("File:")
        fname_lbl.setStyleSheet("color:#888;font-family:monospace;font-size:10px;")
        rec_bar.addWidget(fname_lbl)

        self._fname_edit = QtWidgets.QLineEdit(self._gen_filename())
        self._fname_edit.setStyleSheet(
            "QLineEdit{background:#1a1a1a;color:#aaa;border:1px solid #333;"
            "font-family:monospace;font-size:10px;padding:1px 6px;border-radius:2px;}")
        self._fname_edit.setFixedWidth(200)
        self._fname_edit.setMaximumHeight(22)
        rec_bar.addWidget(self._fname_edit)

        new_fn_btn = QtWidgets.QPushButton("↺")
        new_fn_btn.setFixedSize(22, 22)
        new_fn_btn.setToolTip("New timestamped filename")
        new_fn_btn.setStyleSheet(
            "QPushButton{background:#222;color:#aaa;border:1px solid #333;"
            "border-radius:2px;}QPushButton:hover{background:#2d2d2d;}")
        new_fn_btn.clicked.connect(
            lambda: self._fname_edit.setText(self._gen_filename()))
        rec_bar.addWidget(new_fn_btn)

        rec_bar.addSpacing(10)

        self._rec_btn = QtWidgets.QPushButton("  ⬤  START RECORDING  ")
        self._rec_btn.setFixedHeight(30)
        self._rec_btn.setStyleSheet(
            "QPushButton{background:#1a3a1a;color:#00cc44;border:2px solid #007722;"
            "font-family:monospace;font-size:12px;font-weight:bold;"
            "padding:0 18px;border-radius:4px;}"
            "QPushButton:hover{background:#1f4a1f;}")
        self._rec_btn.clicked.connect(self._on_rec_toggle)
        rec_bar.addWidget(self._rec_btn)

        self._rec_dur = QtWidgets.QLabel("00:00:00")
        self._rec_dur.setStyleSheet(
            "color:#444;font-family:monospace;font-size:14px;"
            "font-weight:bold;min-width:80px;")
        rec_bar.addWidget(self._rec_dur)

        self._xdf_status = QtWidgets.QLabel("")
        self._xdf_status.setStyleSheet(
            "color:#555;font-family:monospace;font-size:10px;"
            "min-width:200px;padding-left:10px;")
        rec_bar.addWidget(self._xdf_status)

        root.addLayout(rec_bar)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet("color:#1e1e1e;")
        root.addWidget(sep)

        # ── Body ──────────────────────────────────────────────────────────────
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(6)
        root.addLayout(body)

        left  = QtWidgets.QVBoxLayout()
        left.setSpacing(5)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(5)
        body.addLayout(left,  stretch=62)
        body.addLayout(right, stretch=38)

        # ============================
        # LEFT COLUMN
        # ============================

        # ── fNIRS time series ─────────────────────────────────────────────────
        self._avg_plot = pg.PlotWidget()
        self._avg_plot.setMinimumHeight(220)
        self._avg_plot.setLabel("left",   "Signal (a.u.)", color="#aaa", size="9pt")
        self._avg_plot.setLabel("bottom", "Time",          color="#aaa", size="9pt")
        self._avg_plot.setTitle(
            "Hemodynamic Response  —  mean across active modules",
            color="#ccc", size="11pt")
        self._avg_plot.addLegend(offset=(10, 10))
        self._avg_plot.showGrid(x=True, y=True, alpha=0.15)

        N   = WINDOW_SECS * FNIRS_HZ
        x_ax = np.linspace(-WINDOW_SECS, 0, N)
        self._curve_red = self._avg_plot.plot(
            x_ax, np.zeros(N),
            pen=pg.mkPen("#ff6666", width=2.5), name="Red  690 nm")
        self._curve_ir  = self._avg_plot.plot(
            x_ax, np.zeros(N),
            pen=pg.mkPen("#6699ff", width=2.5), name="IR  850 nm")
        self._avg_plot.setXRange(-WINDOW_SECS, 0, padding=0)
        self._avg_plot.disableAutoRange(axis=pg.ViewBox.XAxis)
        self._avg_marker_lines: list[pg.InfiniteLine] = []
        left.addWidget(self._avg_plot)

        # ── Scalp topomaps ────────────────────────────────────────────────────
        topo_row = QtWidgets.QHBoxLayout()
        topo_row.setSpacing(8)
        left.addLayout(topo_row)

        self._topo_imgs:  list[pg.ImageItem]       = []
        self._topo_dots:  list[pg.ScatterPlotItem] = []

        for title_txt, color in (
            ("Red  690 nm  (↓ = blue,  ↑ = red)", "#ff8888"),
            ("IR   850 nm  (↓ = blue,  ↑ = red)", "#8899ff"),
        ):
            col_box = QtWidgets.QVBoxLayout()
            col_box.setSpacing(2)
            lbl = QtWidgets.QLabel(title_txt)
            lbl.setStyleSheet(
                f"color:{color};font-family:monospace;font-size:10px;")
            col_box.addWidget(lbl)

            gv = pg.GraphicsView()
            gv.setBackground("#0d0d0d")
            gv.setMinimumHeight(260)
            gv.setMaximumHeight(340)

            vb = pg.ViewBox()
            vb.setAspectLocked(True)
            vb.setRange(QtCore.QRectF(-1.3, -1.3, 2.6, 2.6), padding=0)
            vb.disableAutoRange()
            gv.setCentralItem(vb)

            img = pg.ImageItem(np.zeros((_TopoInterp.RES, _TopoInterp.RES, 4), dtype=np.uint8))
            img.setRect(QtCore.QRectF(-1.15, -1.15, 2.3, 2.3))
            vb.addItem(img)

            th = np.linspace(0, 2 * np.pi, 256)
            vb.addItem(pg.PlotDataItem(
                np.cos(th), np.sin(th), pen=pg.mkPen("#ffffff", width=2)))

            th_n = np.linspace(np.pi * 0.42, np.pi * 0.58, 30)
            vb.addItem(pg.PlotDataItem(
                0.18 * np.cos(th_n + np.pi / 2),
                1.0  + 0.18 * np.sin(th_n + np.pi / 2),
                pen=pg.mkPen("#ffffff", width=2)))

            for sign in (-1, 1):
                th_e = np.linspace(-np.pi * 0.18, np.pi * 0.18, 20)
                vb.addItem(pg.PlotDataItem(
                    sign * (1.0 + 0.12 * np.cos(th_e)),
                    0.12 * np.sin(th_e),
                    pen=pg.mkPen("#ffffff", width=2)))

            for txt, tx, ty in (("FRONT", 0, 1.12), ("BACK", 0, -1.12)):
                ti = pg.TextItem(txt, color="#666666", anchor=(0.5, 0.5))
                ti.setFont(QtGui.QFont("monospace", 7))
                ti.setPos(tx, ty)
                vb.addItem(ti)

            for region, rx, ry in _REGIONS:
                ti = pg.TextItem(region, color="#aaaaaa", anchor=(0.5, 0.5))
                ti.setFont(QtGui.QFont("monospace", 7))
                ti.setPos(rx, ry)
                vb.addItem(ti)

            dots = pg.ScatterPlotItem(
                size=12, pen=pg.mkPen("#ffffff", width=1.5),
                brush=pg.mkBrush(30, 30, 30, 200))
            vb.addItem(dots)

            for i, (mx, my) in enumerate(_KF2_POS):
                ti = pg.TextItem(str(i), color="#cccccc", anchor=(0.5, 0.5))
                ti.setFont(QtGui.QFont("monospace", 6))
                ti.setPos(mx, my)
                vb.addItem(ti)

            col_box.addWidget(gv)
            topo_row.addLayout(col_box)
            self._topo_imgs.append(img)
            self._topo_dots.append(dots)

        # ── Channel quality ───────────────────────────────────────────────────
        q_row = QtWidgets.QHBoxLayout()
        ql = QtWidgets.QLabel("Channel Quality")
        ql.setStyleSheet("color:#888;font-family:monospace;font-size:10px;")
        q_row.addWidget(ql)
        q_row.addStretch()
        self._q_count = QtWidgets.QLabel("0/48 active")
        self._q_count.setStyleSheet(
            "color:#aaa;font-family:monospace;font-size:10px;")
        q_row.addWidget(self._q_count)
        left.addLayout(q_row)

        self._q_plot = pg.PlotWidget()
        self._q_plot.setMaximumHeight(85)
        self._q_plot.setMinimumHeight(60)
        self._q_plot.setXRange(-0.5, N_MODULES - 0.5, padding=0)
        self._q_plot.setYRange(0, 100, padding=0)
        self._q_plot.getAxis("bottom").setStyle(showValues=False)
        self._q_plot.setLabel("left", "%", color="#666", size="8pt")
        self._q_plot.showGrid(y=True, alpha=0.12)
        self._q_bars = pg.BarGraphItem(
            x=np.arange(N_MODULES, dtype=float),
            height=np.zeros(N_MODULES),
            width=0.85, brush=pg.mkBrush(0, 200, 110, 200))
        self._q_plot.addItem(
            pg.InfiniteLine(pos=80, angle=0,
                            pen=pg.mkPen("#888", width=1,
                                         style=QtCore.Qt.DashLine)))
        self._q_plot.addItem(self._q_bars)
        left.addWidget(self._q_plot)

        # ============================
        # RIGHT COLUMN
        # ============================

        # ── Gaze scatter ──────────────────────────────────────────────────────
        glbl = QtWidgets.QLabel("Gaze Position  (BPOG)")
        glbl.setStyleSheet(
            "color:#ffcc44;font-family:monospace;font-size:10px;")
        right.addWidget(glbl)

        self._gaze_plot = pg.PlotWidget()
        self._gaze_plot.setMinimumHeight(220)
        self._gaze_plot.setMaximumHeight(300)
        self._gaze_plot.setXRange(0.0, 1.0, padding=0.04)
        self._gaze_plot.setYRange(0.0, 1.0, padding=0.04)
        self._gaze_plot.disableAutoRange()
        self._gaze_plot.showGrid(x=True, y=True, alpha=0.12)
        self._gaze_plot.setLabel("bottom", "X (left → right)", color="#888", size="8pt")
        self._gaze_plot.setLabel("left",   "Y (bottom → top)", color="#888", size="8pt")
        self._gaze_plot.plot([0,1,1,0,0], [0,0,1,1,0],
                             pen=pg.mkPen("#333", width=1.5))
        self._gaze_scatter = pg.ScatterPlotItem(
            size=6, pen=None, brush=pg.mkBrush(255, 200, 0, 200))
        self._gaze_plot.addItem(self._gaze_scatter)
        self._gaze_cross_h = pg.InfiniteLine(
            angle=0,  pen=pg.mkPen("#ffffff55", width=1))
        self._gaze_cross_v = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#ffffff55", width=1))
        self._gaze_plot.addItem(self._gaze_cross_h)
        self._gaze_plot.addItem(self._gaze_cross_v)
        right.addWidget(self._gaze_plot)

        # ── Pi Cameras (side by side) ────────────────────────────────────────
        cams_row = QtWidgets.QHBoxLayout()
        cams_row.setSpacing(4)
        right.addLayout(cams_row)

        # ── Camera 1 ──
        cam1_col = QtWidgets.QVBoxLayout()
        cam1_col.setSpacing(2)

        pclbl = QtWidgets.QLabel("Pi Camera 1")
        pclbl.setStyleSheet(
            "color:#88ccff;font-family:monospace;font-size:10px;")
        cam1_col.addWidget(pclbl)

        self._pc_view = pg.GraphicsView()
        self._pc_view.setBackground("#111")
        self._pc_view.setMinimumHeight(100)
        pc_vb = pg.ViewBox()
        pc_vb.setAspectLocked(True)
        self._pc_view.setCentralItem(pc_vb)
        self._pc_img = pg.ImageItem()
        pc_vb.addItem(self._pc_img)
        self._pc_view.hide()
        cam1_col.addWidget(self._pc_view)

        pc_panel = QtWidgets.QFrame()
        pc_panel.setStyleSheet(
            "QFrame{background:#111;border:1px solid #222;border-radius:3px;}")
        pc_pl = QtWidgets.QVBoxLayout(pc_panel)
        pc_pl.setContentsMargins(6, 4, 6, 4)
        pc_pl.setSpacing(3)

        self._picam_tel_lbl = QtWidgets.QLabel(
            "● LSL: waiting...   Frame ---   fps ---")
        self._picam_tel_lbl.setStyleSheet(
            "color:#555;font-family:monospace;font-size:10px;"
            "background:transparent;border:none;")
        pc_pl.addWidget(self._picam_tel_lbl)

        ip_row = QtWidgets.QHBoxLayout()
        ip_lbl = QtWidgets.QLabel("Pi IP:")
        ip_lbl.setStyleSheet(
            "color:#888;font-family:monospace;font-size:10px;"
            "background:transparent;border:none;")
        ip_row.addWidget(ip_lbl)

        self._pi_ip_edit = QtWidgets.QLineEdit("192.168.1.20")
        self._pi_ip_edit.setPlaceholderText("e.g. 192.168.1.42")
        self._pi_ip_edit.setStyleSheet(
            "QLineEdit{background:#1a1a1a;color:#aaa;border:1px solid #333;"
            "font-family:monospace;font-size:10px;padding:1px 5px;border-radius:2px;}")
        self._pi_ip_edit.setMaximumHeight(20)
        ip_row.addWidget(self._pi_ip_edit)

        self._pc_btn = QtWidgets.QPushButton("Connect video")
        self._pc_btn.setFixedHeight(20)
        self._pc_btn.setStyleSheet(
            "QPushButton{background:#1a2a3a;color:#4488cc;border:1px solid #2a4a6a;"
            "font-family:monospace;font-size:10px;padding:0 8px;border-radius:2px;}"
            "QPushButton:hover{background:#1f3a4a;}")
        self._pc_btn.clicked.connect(self._connect_pi_video)
        ip_row.addWidget(self._pc_btn)
        pc_pl.addLayout(ip_row)

        hint = QtWidgets.QLabel(
            "MJPEG via libcamera-vid\n  http://IP:8080/stream")
        hint.setStyleSheet(
            "color:#444;font-family:monospace;font-size:8px;"
            "background:transparent;border:none;")
        hint.setWordWrap(True)
        pc_pl.addWidget(hint)

        cam1_col.addWidget(pc_panel)
        cams_row.addLayout(cam1_col)

        # ── Camera 2 ──
        cam2_col = QtWidgets.QVBoxLayout()
        cam2_col.setSpacing(2)

        pc2lbl = QtWidgets.QLabel("Pi Camera 2")
        pc2lbl.setStyleSheet(
            "color:#88ccff;font-family:monospace;font-size:10px;")
        cam2_col.addWidget(pc2lbl)

        self._pc2_view = pg.GraphicsView()
        self._pc2_view.setBackground("#111")
        self._pc2_view.setMinimumHeight(100)
        pc2_vb = pg.ViewBox()
        pc2_vb.setAspectLocked(True)
        self._pc2_view.setCentralItem(pc2_vb)
        self._pc2_img = pg.ImageItem()
        pc2_vb.addItem(self._pc2_img)
        self._pc2_view.hide()
        cam2_col.addWidget(self._pc2_view)

        pc2_panel = QtWidgets.QFrame()
        pc2_panel.setStyleSheet(
            "QFrame{background:#111;border:1px solid #222;border-radius:3px;}")
        pc2_pl = QtWidgets.QVBoxLayout(pc2_panel)
        pc2_pl.setContentsMargins(6, 4, 6, 4)
        pc2_pl.setSpacing(3)

        self._picam2_tel_lbl = QtWidgets.QLabel(
            "● LSL: waiting...   Frame ---   fps ---")
        self._picam2_tel_lbl.setStyleSheet(
            "color:#555;font-family:monospace;font-size:10px;"
            "background:transparent;border:none;")
        pc2_pl.addWidget(self._picam2_tel_lbl)

        ip2_row = QtWidgets.QHBoxLayout()
        ip2_lbl = QtWidgets.QLabel("Pi IP:")
        ip2_lbl.setStyleSheet(
            "color:#888;font-family:monospace;font-size:10px;"
            "background:transparent;border:none;")
        ip2_row.addWidget(ip2_lbl)

        self._pi2_ip_edit = QtWidgets.QLineEdit("192.168.1.23")
        self._pi2_ip_edit.setStyleSheet(
            "QLineEdit{background:#1a1a1a;color:#aaa;border:1px solid #333;"
            "font-family:monospace;font-size:10px;padding:1px 5px;border-radius:2px;}")
        self._pi2_ip_edit.setMaximumHeight(20)
        ip2_row.addWidget(self._pi2_ip_edit)

        self._pc2_btn = QtWidgets.QPushButton("Connect video")
        self._pc2_btn.setFixedHeight(20)
        self._pc2_btn.setStyleSheet(
            "QPushButton{background:#1a2a3a;color:#4488cc;border:1px solid #2a4a6a;"
            "font-family:monospace;font-size:10px;padding:0 8px;border-radius:2px;}"
            "QPushButton:hover{background:#1f3a4a;}")
        self._pc2_btn.clicked.connect(self._connect_pi2_video)
        ip2_row.addWidget(self._pc2_btn)
        pc2_pl.addLayout(ip2_row)

        hint2 = QtWidgets.QLabel(
            "MJPEG via libcamera-vid\n  http://IP:8080/stream")
        hint2.setStyleSheet(
            "color:#444;font-family:monospace;font-size:8px;"
            "background:transparent;border:none;")
        hint2.setWordWrap(True)
        pc2_pl.addWidget(hint2)

        cam2_col.addWidget(pc2_panel)
        cams_row.addLayout(cam2_col)

        # ── USB Webcam ────────────────────────────────────────────────────────
        usb_col = QtWidgets.QVBoxLayout()
        usb_col.setSpacing(2)

        usblbl = QtWidgets.QLabel("USB Webcam")
        usblbl.setStyleSheet(
            "color:#88ffcc;font-family:monospace;font-size:10px;")
        right.addWidget(usblbl)

        self._usb_view = pg.GraphicsView()
        self._usb_view.setBackground("#111")
        self._usb_view.setMinimumHeight(100)
        self._usb_view.setMaximumHeight(180)
        usb_vb = pg.ViewBox()
        usb_vb.setAspectLocked(True)
        self._usb_view.setCentralItem(usb_vb)
        self._usb_img = pg.ImageItem()
        usb_vb.addItem(self._usb_img)
        self._usb_view.hide()
        right.addWidget(self._usb_view)

        usb_btn_row = QtWidgets.QHBoxLayout()
        self._usb_btn = QtWidgets.QPushButton("Connect webcam")
        self._usb_btn.setFixedHeight(20)
        self._usb_btn.setStyleSheet(
            "QPushButton{background:#1a3a2a;color:#44cc88;border:1px solid #2a6a4a;"
            "font-family:monospace;font-size:10px;padding:0 8px;border-radius:2px;}"
            "QPushButton:hover{background:#1f4a3a;}")
        self._usb_btn.clicked.connect(self._connect_usb_cam)
        usb_btn_row.addWidget(self._usb_btn)

        self._usb_status = QtWidgets.QLabel("not connected")
        self._usb_status.setStyleSheet(
            "color:#555;font-family:monospace;font-size:9px;"
            "background:transparent;border:none;")
        usb_btn_row.addWidget(self._usb_status)
        right.addLayout(usb_btn_row)

        # ── Microphone / Audio ────────────────────────────────────────────────
        miclbl = QtWidgets.QLabel("Microphone")
        miclbl.setStyleSheet(
            "color:#88aaff;font-family:monospace;font-size:10px;")
        right.addWidget(miclbl)

        self._audio_plot = pg.PlotWidget()
        self._audio_plot.setMaximumHeight(100)
        self._audio_plot.setMinimumHeight(65)
        self._audio_plot.setXRange(0, AUDIO_BUF_SECS, padding=0)
        self._audio_plot.setYRange(-1.05, 1.05, padding=0)
        self._audio_plot.disableAutoRange()
        self._audio_plot.hideAxis("bottom")
        self._audio_plot.getAxis("left").setStyle(showValues=False)
        self._audio_plot.showGrid(y=True, alpha=0.08)
        self._audio_plot.setBackground("#0d0d0d")
        self._audio_plot.addItem(
            pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#333", width=1)))
        self._audio_curve = self._audio_plot.plot(
            pen=pg.mkPen("#4488ff", width=1))
        right.addWidget(self._audio_plot)

        self._audio_level = QtWidgets.QProgressBar()
        self._audio_level.setMaximumHeight(12)
        self._audio_level.setRange(0, 100)
        self._audio_level.setValue(0)
        self._audio_level.setTextVisible(False)
        self._audio_level.setStyleSheet(
            "QProgressBar{background:#1a1a1a;border:none;border-radius:2px;}"
            "QProgressBar::chunk{background:qlineargradient("
            "x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #00aa44,stop:0.65 #aacc00,"
            "stop:0.85 #ffaa00,stop:1.0 #ff2200);}")
        right.addWidget(self._audio_level)

        self._audio_lbl = QtWidgets.QLabel("No audio stream")
        self._audio_lbl.setStyleSheet(
            "color:#555;font-family:monospace;font-size:9px;")
        right.addWidget(self._audio_lbl)

        self.setStyleSheet(
            "QMainWindow,QWidget{background:#0d0d0d;}"
            "QLabel{color:#ccc;background:transparent;}")

        # ── Timers ────────────────────────────────────────────────────────────
        self._disp_timer = QtCore.QTimer(self)
        self._disp_timer.setInterval(50)
        self._disp_timer.timeout.connect(self._refresh)
        self._disp_timer.start()

        self._clock_timer = QtCore.QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._tick)
        self._clock_timer.start()

        self._lr_timer = QtCore.QTimer(self)
        self._lr_timer.setInterval(3000)
        self._lr_timer.timeout.connect(self._check_lr)
        self._lr_timer.start()
        self._check_lr()   # immediate first check

    # ── Camera auto-connect ─────────────────────────────────────────────────

    def _auto_connect_cameras(self) -> None:
        """Connect to all cameras on startup."""
        self._connect_pi_video()
        self._connect_pi2_video()
        self._connect_usb_cam()

    # ── Pi Camera video ───────────────────────────────────────────────────────

    def _connect_pi_video(self) -> None:
        ip = self._pi_ip_edit.text().strip()
        if not ip:
            return
        url = f"http://{ip}:8080/stream"
        if self._picam_cap:
            self._picam_cap.stop()
        self._picam_cap = _PiCamCapture(url)
        self._picam_cap.start()
        self._pc_btn.setText("Reconnect")
        self._pc_view.show()
        print(f"[PiCam] Connecting to {url}")

    def _connect_pi2_video(self) -> None:
        ip = self._pi2_ip_edit.text().strip()
        if not ip:
            return
        url = f"http://{ip}:8080/stream"
        if self._picam2_cap:
            self._picam2_cap.stop()
        self._picam2_cap = _PiCamCapture(url)
        self._picam2_cap.start()
        self._pc2_btn.setText("Reconnect")
        self._pc2_view.show()
        print(f"[PiCam2] Connecting to {url}")

    # ── USB Webcam ──────────────────────────────────────────────────────────

    def _connect_usb_cam(self) -> None:
        if self._usb_cam_cap:
            self._usb_cam_cap.stop()
        self._usb_cam_cap = _CamCapture(0, name="USBCam",
                                         lsl_stream_name="Webcam_0")
        self._usb_cam_cap.start()
        self._usb_btn.setText("Reconnect")
        self._usb_view.show()
        self._usb_status.setText("connecting...")
        self._usb_status.setStyleSheet(
            "color:#ccaa00;font-family:monospace;font-size:9px;"
            "background:transparent;border:none;")
        print("[USBCam] Connecting to device 0")

    # ── LabRecorder helpers ───────────────────────────────────────────────────

    @staticmethod
    def _gen_filename() -> str:
        return datetime.datetime.now().strftime("session_%Y%m%d_%H%M%S.xdf")

    def _browse_save_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select recording folder",
            self._save_dir_edit.text() or DEFAULT_SAVE_DIR)
        if d:
            self._save_dir_edit.setText(d)

    def _open_recordings(self) -> None:
        path = self._save_dir_edit.text() or DEFAULT_SAVE_DIR
        os.makedirs(path, exist_ok=True)
        if platform.system() == "Windows":
            subprocess.Popen(["explorer", os.path.normpath(path)])
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def _check_lr(self) -> None:
        alive = self._lr.is_alive()
        if alive:
            self._lr_dot.setText("● LabRecorder  connected")
            self._lr_dot.setStyleSheet(
                "color:#00ff55;font-family:monospace;font-size:11px;font-weight:bold;")
        else:
            self._lr_dot.setText("● LabRecorder  not running")
            self._lr_dot.setStyleSheet(
                "color:#ff4444;font-family:monospace;font-size:11px;font-weight:bold;")

    # ── LSL ───────────────────────────────────────────────────────────────────

    def _start_lsl(self) -> None:
        self._worker = _LSLWorker()
        self._worker.sig_red.connect(self._on_red)
        self._worker.sig_ir.connect(self._on_ir)
        self._worker.sig_quality.connect(self._on_quality)
        self._worker.sig_gaze.connect(self._on_gaze)
        self._worker.sig_marker.connect(self._on_marker)
        self._worker.sig_audio.connect(self._on_audio)
        self._worker.sig_picam.connect(self._on_picam)
        self._worker.sig_picam2.connect(self._on_picam2)
        self._worker.sig_status.connect(self._on_status)
        self._worker.start()

    # ── Data slots ────────────────────────────────────────────────────────────

    def _active_mean(self, sample: list) -> float:
        a = np.array(sample, dtype=np.float32)
        mask = np.isfinite(a) & (a != 0.0)
        return float(a[mask].mean()) if mask.any() else 0.0

    def _on_red(self, sample: list) -> None:
        col = self._col % (WINDOW_SECS * FNIRS_HZ)
        self._buf_red[:, col] = sample
        self._avg_red.append(self._active_mean(sample))
        n   = len(self._latest_red)
        arr = np.array(sample[:n], dtype=np.float32)
        arr[~np.isfinite(arr)] = 0.0
        self._latest_red[:] = arr
        self._topo_baseline_red += 0.003 * (arr - self._topo_baseline_red)
        self._col += 1

    def _on_ir(self, sample: list) -> None:
        col = (self._col - 1) % (WINDOW_SECS * FNIRS_HZ)
        self._buf_ir[:, col] = sample
        self._avg_ir.append(self._active_mean(sample))
        n   = len(self._latest_ir)
        arr = np.array(sample[:n], dtype=np.float32)
        arr[~np.isfinite(arr)] = 0.0
        self._latest_ir[:] = arr
        self._topo_baseline_ir += 0.003 * (arr - self._topo_baseline_ir)

    def _on_quality(self, sample: list) -> None:
        vals = np.clip(sample, 0.0, 100.0)
        self._q_bars.setOpts(height=vals)
        active = int(np.sum(np.array(vals) >= 20))
        self._q_count.setText(f"{active}/{N_MODULES} active")

    def _on_gaze(self, sample: list) -> None:
        bx, by = sample[4], sample[5]
        if bx == 0.0 and by == 0.0:
            if sample[3]:
                bx, by = sample[0], sample[1]
            else:
                return
        self._gaze_x.append(float(bx))
        self._gaze_y.append(1.0 - float(by))

    def _on_marker(self, label: str) -> None:
        self._marker_events.append((self._col, label))
        cutoff = self._col - WINDOW_SECS * FNIRS_HZ
        self._marker_events = [
            (c, l) for c, l in self._marker_events if c > cutoff]

    def _on_audio(self, samples: list) -> None:
        arr = np.clip(np.array(samples, dtype=np.float32), -1.0, 1.0)
        self._audio_buf.extend(arr.tolist())
        self._audio_rms = float(np.sqrt(np.mean(arr ** 2)))

    def _on_picam(self, wall_ts: float, frame_num: int) -> None:
        self._picam_frames = frame_num
        if self._picam_last_ts > 0:
            dt = wall_ts - self._picam_last_ts
            if 0 < dt < 1.0:
                self._picam_fps_buf.append(1.0 / dt)
        self._picam_last_ts = wall_ts

    def _on_picam2(self, wall_ts: float, frame_num: int) -> None:
        self._picam2_frames = frame_num
        if self._picam2_last_ts > 0:
            dt = wall_ts - self._picam2_last_ts
            if 0 < dt < 1.0:
                self._picam2_fps_buf.append(1.0 / dt)
        self._picam2_last_ts = wall_ts

    def _on_status(self, status: dict) -> None:
        key_map = {
            LSL_RED:         LSL_RED,
            LSL_GAZE:        LSL_GAZE,
            LSL_MARKERS:     LSL_MARKERS,
            LSL_KF_MARKS:    LSL_MARKERS,
            "AudioCapture":  "mic",
            "Microphone":    "mic",
            LSL_PICAM:       LSL_PICAM,
            LSL_PICAM2:      LSL_PICAM2,
        }
        for name, ok in status.items():
            dot_key = key_map.get(name)
            if dot_key:
                self._set_dot(dot_key, ok)

    # ── Display refresh ───────────────────────────────────────────────────────

    def _refresh(self) -> None:
        N    = WINDOW_SECS * FNIRS_HZ
        x_ax = np.linspace(-WINDOW_SECS, 0, N)

        # Average time series
        red_vals = np.array(self._avg_red, dtype=np.float32)
        ir_vals  = np.array(self._avg_ir,  dtype=np.float32)
        red_vals -= np.nanmean(red_vals)
        ir_vals  -= np.nanmean(ir_vals)
        self._curve_red.setData(x_ax, red_vals)
        self._curve_ir.setData( x_ax, ir_vals)

        # Markers
        for line in self._avg_marker_lines:
            self._avg_plot.removeItem(line)
        self._avg_marker_lines.clear()
        for event_col, mlabel in self._marker_events:
            age = self._col - event_col
            if 0 <= age < N:
                color = self._marker_color(mlabel)
                line  = pg.InfiniteLine(
                    pos=-age / FNIRS_HZ, angle=90,
                    pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine),
                    label=mlabel[:18],
                    labelOpts={"color": color, "fill": (0,0,0,130),
                               "position": 0.95})
                self._avg_plot.addItem(line)
                self._avg_marker_lines.append(line)

        # Scalp topomaps
        for img_item, dot_item, latest, baseline in (
            (self._topo_imgs[0], self._topo_dots[0],
             self._latest_red, self._topo_baseline_red),
            (self._topo_imgs[1], self._topo_dots[1],
             self._latest_ir,  self._topo_baseline_ir),
        ):
            delta  = latest - baseline
            active = latest != 0.0
            if active.any():
                vals = np.where(active, delta, np.nan)
                std  = max(float(np.nanstd(vals[active]))
                           if active.sum() > 1 else 1.0, 1e-9)
                vmin, vmax = -2 * std, 2 * std
                rgba = self._topo_interp.to_rgba(
                    np.nan_to_num(vals, nan=0.0), vmin, vmax)
                img_item.setImage(rgba.transpose(1, 0, 2), autoLevels=False)
                nv  = np.clip((np.nan_to_num(vals) - vmin) / (vmax - vmin), 0, 1)
                lut = _TOPO_CMAP.getLookupTable(nPts=256, alpha=True)
                spots = [{"pos": (mx, my),
                          "brush": pg.mkBrush(
                              int(lut[int(nv[i]*255)][0]),
                              int(lut[int(nv[i]*255)][1]),
                              int(lut[int(nv[i]*255)][2]), 230),
                          "pen": pg.mkPen("#ffffff", width=1.2),
                          "size": 11 if active[i] else 7}
                         for i, (mx, my) in enumerate(_KF2_POS)]
                dot_item.setData(spots=spots)

        # Gaze
        n = len(self._gaze_x)
        if n > 0:
            alphas = np.linspace(15, 230, n, dtype=int)
            self._gaze_scatter.setData(
                spots=[{"pos": (self._gaze_x[i], self._gaze_y[i]),
                        "brush": pg.mkBrush(255, 200, 0, int(alphas[i]))}
                       for i in range(n)])
            self._gaze_cross_h.setValue(self._gaze_y[-1])
            self._gaze_cross_v.setValue(self._gaze_x[-1])

        # Pi Camera LSL telemetry
        fps_vals = list(self._picam_fps_buf)
        fps      = float(np.mean(fps_vals)) if fps_vals else 0.0
        if self._picam_frames > 0:
            self._picam_tel_lbl.setText(
                f"● LSL: connected   Frame {self._picam_frames:,}   {fps:.1f} fps")
            self._picam_tel_lbl.setStyleSheet(
                "color:#00ff55;font-family:monospace;font-size:10px;"
                "background:transparent;border:none;")
        # Pi Camera live video (flip 180 -- Pi cameras mounted upside-down)
        if self._picam_cap:
            frame = self._picam_cap.get_frame()
            if frame is not None:
                frame = frame[::-1, ::-1]
                self._pc_img.setImage(
                    np.transpose(frame, (1, 0, 2)),
                    autoLevels=False, levels=(0, 255))

        # Pi Camera 2 LSL telemetry
        fps2_vals = list(self._picam2_fps_buf)
        fps2      = float(np.mean(fps2_vals)) if fps2_vals else 0.0
        if self._picam2_frames > 0:
            self._picam2_tel_lbl.setText(
                f"● LSL: connected   Frame {self._picam2_frames:,}   {fps2:.1f} fps")
            self._picam2_tel_lbl.setStyleSheet(
                "color:#00ff55;font-family:monospace;font-size:10px;"
                "background:transparent;border:none;")
        # Pi Camera 2 live video (flip 180)
        if self._picam2_cap:
            frame2 = self._picam2_cap.get_frame()
            if frame2 is not None:
                frame2 = frame2[::-1, ::-1]
                self._pc2_img.setImage(
                    np.transpose(frame2, (1, 0, 2)),
                    autoLevels=False, levels=(0, 255))

        # USB Webcam live video (flip 180)
        if self._usb_cam_cap:
            usb_frame = self._usb_cam_cap.get_frame()
            if usb_frame is not None:
                usb_frame = usb_frame[::-1, ::-1]
                self._usb_img.setImage(
                    np.transpose(usb_frame, (1, 0, 2)),
                    autoLevels=False, levels=(0, 255))
                self._usb_status.setText("connected")
                self._usb_status.setStyleSheet(
                    "color:#00ff55;font-family:monospace;font-size:9px;"
                    "background:transparent;border:none;")
                self._set_dot("usb", True)
            elif not self._usb_cam_cap.connected:
                self._set_dot("usb", False)

        # Audio
        n_audio = len(self._audio_buf)
        if n_audio > 64:
            arr   = np.array(self._audio_buf, dtype=np.float32)
            step  = max(1, len(arr) // 1500)
            arr_d = arr[::step]
            self._audio_curve.setData(
                np.linspace(0, AUDIO_BUF_SECS, len(arr_d)), arr_d)
            rms_db = 20.0 * np.log10(max(self._audio_rms, 1e-9))
            self._audio_level.setValue(
                max(0, min(100, int((rms_db + 60.0) / 60.0 * 100))))
            self._audio_lbl.setText(
                f"RMS  {rms_db:+.1f} dBFS  |  "
                f"{n_audio / AUDIO_BUF_SECS / 1000:.0f} kHz")

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _marker_color(label: str) -> tuple:
        for key, c in MARKER_PALETTE.items():
            if key in label:
                return c
        return MARKER_DEFAULT

    def _set_dot(self, key: str, active: bool) -> None:
        if key not in self._dots:
            return
        self._dots[key].setStyleSheet(
            f"color:{'#00ff55' if active else '#444444'};"
            "font-size:12px;font-family:monospace;margin:0 6px;")

    def _on_rec_toggle(self) -> None:
        if not self._recording:
            save_dir = self._save_dir_edit.text().strip() or DEFAULT_SAVE_DIR
            filename = self._fname_edit.text().strip() or self._gen_filename()
            ok = self._lr.start(save_dir, filename)
            if ok:
                self._recording = True
                self._rec_t0    = time.time()
                self._rec_xdf_path = os.path.join(save_dir, filename)
                self._xdf_dog.arm(self._rec_xdf_path)
                self._marker_outlet.push_sample(["session_start"])
                self._rec_btn.setText("  ■  STOP RECORDING  ")
                self._rec_btn.setStyleSheet(
                    "QPushButton{background:#3a0000;color:#ff4444;"
                    "border:2px solid #ff1111;font-family:monospace;"
                    "font-size:12px;font-weight:bold;padding:0 18px;"
                    "border-radius:4px;}QPushButton:hover{background:#4a0000;}")
                self._xdf_status.setText("XDF: waiting for file...")
                self._xdf_status.setStyleSheet(
                    "color:#cccc00;font-family:monospace;font-size:10px;"
                    "min-width:200px;padding-left:10px;")
                print(f"[Recording] Started -> {self._rec_xdf_path}")
                # Start screen recording alongside LSL recording
                screen_name = filename.rsplit(".", 1)[0] + "_screen.mp4"
                screen_path = os.path.join(save_dir, screen_name)
                os.makedirs(save_dir, exist_ok=True)
                self._screen_rec = _ScreenRecorder(screen_path, fps=15.0)
                self._screen_rec.start()
                # Start USB webcam recording if connected
                if self._usb_cam_cap and self._usb_cam_cap.connected:
                    webcam_name = filename.rsplit(".", 1)[0] + "_webcam.avi"
                    webcam_path = os.path.join(save_dir, webcam_name)
                    self._usb_cam_cap.start_recording(webcam_path, fps=15.0)
                    print(f"[Recording] Webcam recording -> {webcam_path}")
            else:
                QtWidgets.QMessageBox.warning(
                    self, "LabRecorder not responding",
                    "Could not contact LabRecorder on port 22345.\n\n"
                    "Make sure LabRecorder is open (start.bat launches it),\n"
                    "then click START RECORDING again.")
        else:
            elapsed = int(time.time() - self._rec_t0)
            self._lr.stop()
            self._recording = False
            self._marker_outlet.push_sample(["session_end"])
            if self._screen_rec:
                self._screen_rec.stop()
                self._screen_rec = None
            if self._usb_cam_cap:
                self._usb_cam_cap.stop_recording()
            self._rec_btn.setText("  ⬤  START RECORDING  ")
            self._rec_btn.setStyleSheet(
                "QPushButton{background:#1a3a1a;color:#00cc44;"
                "border:2px solid #007722;font-family:monospace;"
                "font-size:12px;font-weight:bold;padding:0 18px;"
                "border-radius:4px;}QPushButton:hover{background:#1f4a1f;}")
            self._rec_dur.setStyleSheet(
                "color:#444;font-family:monospace;font-size:14px;"
                "font-weight:bold;min-width:80px;")
            m, s = elapsed // 60, elapsed % 60
            print(f"[Recording] Stopped  ({m:02d}:{s:02d})")
            # Verify the XDF file was actually saved
            ok, detail = self._xdf_dog.verify_final()
            self._xdf_dog.disarm()
            if ok:
                self._xdf_status.setText("XDF saved OK")
                self._xdf_status.setStyleSheet(
                    "color:#00ff55;font-family:monospace;font-size:10px;"
                    "min-width:200px;padding-left:10px;")
                print(f"[Recording] {detail}")
            else:
                self._xdf_status.setText("XDF MISSING!")
                self._xdf_status.setStyleSheet(
                    "color:#ff0000;font-family:monospace;font-size:10px;"
                    "font-weight:bold;min-width:200px;padding-left:10px;")
                print(f"[Recording] CRITICAL: {detail}")
                QtWidgets.QMessageBox.critical(
                    self, "RECORDING DATA LOST",
                    f"The XDF data file was NOT saved!\n\n{detail}\n\n"
                    f"The screen/webcam videos were saved, but LSL data is MISSING.\n"
                    f"Check LabRecorder for errors and try recording again.")
            self._rec_xdf_path = None
            self._fname_edit.setText(self._gen_filename())   # ready for next session

    def _tick(self) -> None:
        s = int(time.time() - self._t0)
        self._time_lbl.setText(
            f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}")
        if self._recording:
            rs = int(time.time() - self._rec_t0)
            self._rec_dur.setText(
                f"{rs//3600:02d}:{(rs%3600)//60:02d}:{rs%60:02d}")
            self._rec_dur.setStyleSheet(
                "color:#ff4444;font-family:monospace;font-size:14px;"
                "font-weight:bold;min-width:80px;")
            # XDF watchdog -- check every ~5 seconds (tick is 1 Hz)
            if rs % _XdfWatchdog.CHECK_INTERVAL_S == 0 and rs > 0:
                status, detail = self._xdf_dog.check()
                if status == "ok":
                    self._xdf_status.setText(detail)
                    self._xdf_status.setStyleSheet(
                        "color:#00ff55;font-family:monospace;font-size:10px;"
                        "min-width:200px;padding-left:10px;")
                elif status == "warning":
                    self._xdf_status.setText(detail)
                    self._xdf_status.setStyleSheet(
                        "color:#cccc00;font-family:monospace;font-size:10px;"
                        "min-width:200px;padding-left:10px;")
                    print(f"[XDF Watchdog] WARNING: {detail}")
                elif status == "critical":
                    self._xdf_status.setText(detail)
                    self._xdf_status.setStyleSheet(
                        "color:#ff0000;font-family:monospace;font-size:10px;"
                        "font-weight:bold;min-width:200px;padding-left:10px;")
                    print(f"[XDF Watchdog] CRITICAL: {detail}")
                    QtWidgets.QMessageBox.critical(
                        self, "XDF RECORDING PROBLEM",
                        f"{detail}\n\n"
                        f"Expected file: {self._rec_xdf_path}\n\n"
                        f"LabRecorder may have crashed or failed.\n"
                        f"Consider stopping and restarting the recording.")

    def closeEvent(self, ev: QtGui.QCloseEvent) -> None:
        if self._recording:
            # Warn user they're closing during an active recording
            reply = QtWidgets.QMessageBox.warning(
                self, "Recording in progress",
                "A recording is still active!\n\n"
                "Click OK to stop recording and close, or Cancel to keep recording.",
                QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Cancel)
            if reply == QtWidgets.QMessageBox.Cancel:
                ev.ignore()
                return
            self._lr.stop()
            if self._screen_rec:
                self._screen_rec.stop()
                self._screen_rec = None
            if self._usb_cam_cap:
                self._usb_cam_cap.stop_recording()
            # Verify XDF before exiting
            ok, detail = self._xdf_dog.verify_final()
            self._xdf_dog.disarm()
            if not ok:
                print(f"[Recording] CRITICAL on close: {detail}")
                QtWidgets.QMessageBox.critical(
                    self, "RECORDING DATA LOST",
                    f"The XDF data file was NOT saved!\n\n{detail}\n\n"
                    f"Check LabRecorder for errors.")
            else:
                print(f"[Recording] Verified on close: {detail}")
        self._worker.requestInterruption()
        self._worker.wait(3000)
        if self._picam_cap:
            self._picam_cap.stop()
        if self._picam2_cap:
            self._picam2_cap.stop()
        if self._usb_cam_cap:
            self._usb_cam_cap.stop()
        if self._screen_rec:
            self._screen_rec.stop()
        ev.accept()


# ── Entry ────────────────────────────────────────────────────────────────────

def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in (
        (QtGui.QPalette.Window,     (13, 13, 13)),
        (QtGui.QPalette.WindowText, (200, 200, 200)),
        (QtGui.QPalette.Base,       (20, 20, 20)),
        (QtGui.QPalette.Text,       (200, 200, 200)),
        (QtGui.QPalette.Button,     (40, 40, 40)),
        (QtGui.QPalette.ButtonText, (200, 200, 200)),
    ):
        pal.setColor(role, QtGui.QColor(*col))
    app.setPalette(pal)
    win = Dashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
