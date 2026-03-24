# Netholabs Station — Stationary Lab Recording Stack

Multi-modal neuroscience recording dashboard for stationary lab setups.
Streams data from multiple biosensors via Lab Streaming Layer (LSL) and
records synchronized sessions with LabRecorder.

## Hardware

| Device               | Connection            | LSL Stream(s)                              |
|----------------------|-----------------------|--------------------------------------------|
| Kernel Flow 2 fNIRS  | USB via Kortex        | KernelFlow_Red, KernelFlow_IR, KernelFlow_Quality |
| Gazepoint GP3        | TCP 127.0.0.1:4242    | Gazepoint                                  |
| Microphone           | USB / system default  | Microphone                                 |
| USB Webcam           | USB (device 0)        | Webcam_0 (video timestamps)                |
| Raspberry Pi Cam 1   | WiFi / Ethernet       | PiCamera (LSL) + MJPEG video               |
| Raspberry Pi Cam 2   | WiFi / Ethernet       | PiCamera2 (LSL) + MJPEG video              |
| Screen capture       | Local (PIL ImageGrab) | — (saved as AVI alongside XDF)             |

## Software Prerequisites

- **Python 3.11+** (added to PATH)
- **Kortex** — Kernel Flow 2 desktop application
- **Gazepoint Control** — GP3 eye tracker software (calibration required)
- **LabRecorder** — LSL recording tool (TCP remote control on port 22345)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Windows — launch full stack
start.bat

# Linux/macOS — launch full stack
./start.sh

# Or just the dashboard
python dashboard.py
```

## Architecture

```
  Kernel Flow 2                Gazepoint GP3          Microphone
       |                            |                     |
  kernel_flow_lsl.py          gazepoint_lsl.py     microphone_lsl.py
       |                            |                     |
  KernelFlow_Red/IR/Quality    Gazepoint              Microphone
       |                            |                     |
       +----------------------------+---------------------+
                                    |
                        Lab Streaming Layer (LSL)
                                    |
                   +----------------+----------------+
                   |                |                |
              LabRecorder      dashboard.py     check_streams.py
              (XDF file)     (live display)    (stream verify)
                                    |
                   +----------------+----------------+
                   |                |                |
              USB Webcam     Pi Camera 1/2      Screen Recorder
              (OpenCV)       (MJPEG HTTP)       (PIL ImageGrab)
```

## LSL Streams

| Name               | Type   | Channels | Rate (Hz) | Source                |
|--------------------|--------|----------|-----------|-----------------------|
| KernelFlow_Red     | fNIRS  | 48       | ~5        | kernel_flow_lsl.py    |
| KernelFlow_IR      | fNIRS  | 48       | ~5        | kernel_flow_lsl.py    |
| KernelFlow_Quality | fNIRS  | 48       | ~5        | kernel_flow_lsl.py    |
| Gazepoint          | Gaze   | 6        | 60        | gazepoint_lsl.py      |
| Microphone         | Audio  | 1        | 44100     | microphone_lsl.py     |
| PiCamera           | Markers| 2        | 30        | pi_camera_lsl.py (Pi) |
| PiCamera2          | Markers| 2        | 30        | pi_camera2_lsl.py (Pi)|
| DashboardMarkers   | Markers| 1        | 0         | dashboard.py          |

## Dashboard Features

- **Hemodynamic response** — 30-second rolling average (Red 690nm + IR 850nm)
- **Scalp topomaps** — Real-time Red and IR interpolated head maps with module dots
- **Channel quality** — Bar chart of 48-module retained-channel percentage
- **Gaze scatter** — BPOG X/Y trail with crosshairs (250-sample trail)
- **Stimulus markers** — Vertical lines on the time series plot
- **Pi Camera feeds** — Live MJPEG video with LSL telemetry (frame count, FPS)
- **USB Webcam** — Live feed with optional recording
- **Microphone** — Waveform display with VU meter (RMS dBFS)
- **Screen recording** — Automatic screen capture during sessions (half-res MJPG AVI)
- **LabRecorder integration** — Start/stop via TCP, XDF file watchdog
- **Recording toolbar** — Save directory, timestamped filenames, XDF verification

## Pi Camera Setup

On each Raspberry Pi (Bookworm OS):

```bash
# Install dependencies
sudo apt install -y python3-picamera2 python3-libcamera
pip install pylsl

# Start LSL timestamp stream
python3 scripts/pi_camera_lsl.py   # Pi 1
python3 scripts/pi_camera2_lsl.py  # Pi 2

# Start MJPEG video stream (for dashboard live view)
libcamera-vid -t 0 --width 640 --height 480 \
  --framerate 30 --codec mjpeg --inline --listen \
  -o tcp://0.0.0.0:8080
```

Enter each Pi's IP address in the dashboard camera panel to connect.

## Directory Structure

```
neurolab-station/
├── README.md
├── requirements.txt
├── requirements-pi.txt
├── .gitignore
├── scripts/
│   ├── gazepoint_lsl.py
│   ├── kernel_flow_lsl.py
│   ├── microphone_lsl.py
│   ├── pi_camera_lsl.py
│   └── pi_camera2_lsl.py
├── dashboard.py
├── check_streams.py
├── start.bat
└── start.sh
```

## Troubleshooting

- **No LSL streams found** — Check Windows Firewall allows UDP port 16571.
  Ensure all devices are on the same network subnet.
- **LabRecorder not responding** — LabRecorder must be running with remote
  control enabled (TCP port 22345). Launch it before clicking START RECORDING.
- **Kortex connection failed** — Make sure Kortex.exe is running and the
  Kernel Flow 2 device is connected via USB and powered on.
- **Gazepoint connection refused** — Open Gazepoint Control, calibrate a
  participant, then start the LSL bridge.
- **Pi Camera not visible** — Verify the Pi is on the same subnet. Run
  `python3 scripts/pi_camera_lsl.py` on the Pi. Check that pylsl is installed.
- **XDF file missing after recording** — LabRecorder may have crashed silently.
  Check the LabRecorder window for error messages. The screen and webcam
  recordings are saved independently and should still be available.
