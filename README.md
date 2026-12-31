# Neo Autonomy Pi (`neo_autonomy_pi`)

Headless Raspberry Pi 4B autonomous subject-tracking server for DJI Neo that captures the DJI Fly feed over USB via `scrcpy 3.1+`, runs YOLOv8n NCNN on CPU, injects virtual joystick touch commands over ADB/scrcpy, and serves a token-protected LAN web dashboard with optional DualSense hardware override.

[![CI](https://github.com/GNYx9807/neo_autonomy_pi/actions/workflows/ci.yml/badge.svg)](https://github.com/GNYx9807/neo_autonomy_pi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Platform: Pi 4B ARM64](https://img.shields.io/badge/Platform-Raspberry%20Pi%204B%20ARM64-C51A4A?logo=raspberrypi&logoColor=white)](README_PI.md)
[![Inference: YOLOv8n NCNN](https://img.shields.io/badge/Inference-YOLOv8n%20NCNN-0A84FF)](engine/detector.py)
[![scrcpy: 3.1+](https://img.shields.io/badge/scrcpy-3.1%2B-30D158)](https://github.com/Genymobile/scrcpy)
[![Tests: 239 pytest / 186 unittest](https://img.shields.io/badge/Tests-239%20pytest%20%7C%20186%20unittest-30D158)](.github/workflows/ci.yml)

![Hardware-free mock mode Web UI demo](docs/assets/demo.gif)

*Recorded using `--mock` mode (synthetic moving target and `MockVisionTracker`, no drone or Android phone required).*

> **Scope note:** This repository targets headless Raspberry Pi 4B (`aarch64`) only. Desktop GUI (`PySide6`/`pygame` display), RTH, and `yolov8n-pose` are intentionally excluded.

---

## Problem & Architecture

DJI Neo does not expose a public onboard SDK for third-party autonomous control. `neo_autonomy_pi` closes the loop externally through an Android phone running **DJI Fly** over USB:

1. **`scrcpy 3.1+` + PyAV (`DirectStreamSource`):** Pulls raw H.264 video directly into memory over TCP with stale-frame dropping (`last_frame_is_stale`). Android 15 removed `SurfaceControl.createDisplay`, so `scrcpy 3.1+` is required.
2. **`InferenceWorker` (YOLOv8n NCNN + ByteTrack):** Runs CPU detection/tracking at `imgsz=320` on a single-slot latest-frame queue with `NEO_NCNN_THREADS=3` in headless mode, leaving one Cortex-A72 core for H.264 decode, ADB I/O, and WebSockets.
3. **`FlightEngine` (~60 Hz single-writer loop):** Computes smooth `FOLLOW`, `CIRCLE`, `MANUAL`, or `HOVER` commands via PD control, cubic expo, slew-rate/jerk limiting, and circular stick clamping.
4. **`ADBBridge` (`scrcpy-server` control socket / `sendevent`):** Injects single-touch or dual-touch (`ABS_MT_SLOT`) virtual joystick movements back into DJI Fly.
5. **`DualSenseGuard` (`evdev`):** Optional main-thread hardware override that takes priority over autonomy and issues emergency release on Circle/B press or controller disconnect.

```mermaid
flowchart LR
  Phone["Android Phone (DJI Fly)"] -->|"H.264 over USB (scrcpy 3.1+)"| Stream["DirectStreamSource (PyAV)"]
  Stream -->|"Latest frame only"| Infer["InferenceWorker (YOLOv8n NCNN + ByteTrack)"]
  Infer --> Engine["FlightEngine (60 Hz single-writer)"]
  Pad["DualSense (optional evdev)"] -->|"Override / E-Stop"| Engine
  Web["Phone / PC Browser (LAN :8000)"] <-->|"WS + MJPEG (Token / CSRF)"| Server["FastAPI Server"]
  Server <--> Engine
  Engine -->|"PD + Expo + Slew/Jerk"| ADB["ADBBridge (scrcpy / sendevent)"]
  ADB -->|"Virtual Sticks"| Phone
  Engine --> BlackBox["BlackBoxRecorder (logs/)"]
  Engine --> AiLog["AiLog (ai-log/diagnostics.jsonl)"]
```

---

## Safety & Reliability

All items below are verified directly against the current codebase and test suite:

- **Touch & Release Failsafes:** Independent 2-finger (`dual-touch`) release on `2→1` transitions and `release_touch(emergency=True)` on shutdown or controller disconnect (`core/adb_bridge.py`, `engine/flight_engine.py`).
- **Watchdogs & Pre-flight Health Checks:** UI watchdog (`ui_watchdog_timeout_sec = 0.30 s`), frame-freeze guard (`frame_freeze_timeout_sec = 0.50 s`), portrait orientation block, fail-closed screen-lock check (`adb shell dumpsys power`), and phone battery alerts (`15%` warning / `12%` critical) (`config.py`, `core/health_guard.py`).
- **Hardware Override (`DualSenseGuard`):** Polled on the main thread (Linux `evdev` preferred, `pygame` fallback, graceful gamepad-less operation). Circle/B triggers rising-edge E-Stop, stick deflection immediately overrides autonomy, and disconnect triggers failsafe release during both autonomous and `MANUAL` flight (`core/dualsense_guard.py`).
- **Control & Tracker Guards:** Circular stick vector clamping (`hypot <= max_lim`), cubic expo + slew-rate and jerk limiters, `NaN`/`Inf` input guards, Beginner Safe Mode (`safe_mode_speed_limit = 0.50` by default), and `VISUAL_FALLBACK` → `KALMAN_COAST` → `LOST` failover (`core/pd_controller.py`, `config.py`).
- **Concurrency & Bounded Logging:** Single-writer main-thread control loop, single-slot stale frame drop, non-blocking `AsyncProfileSaver` (atomic temp write + `fsync` + `os.replace` in `engine/profile_store.py`), bounded `BlackBoxRecorder` (`deque(maxlen=2000)`, max `30` incidents/session), and non-blocking rotating `AiLog` (`5 × 2 MB` in `ai-log/diagnostics.jsonl` with token/IP/path redaction in `engine/ai_log.py`).
- **Server & Lock Hardening:** POSIX `fcntl.flock` single-instance lock, random session token written to `.neo_access_url` (`0600`, `O_NOFOLLOW`), `HttpOnly`/`SameSite=lax` cookie, single-controller WebSocket lock (`1.5 s` disconnect timeout, `500 ms` send timeout, `50 cmd/s` rate limit exempting `emergency_stop`), same-origin CSRF checks (`403`), `/video` client cap (`4` clients, `429`), and header-only image decompression-bomb protection (`40 MP` max, `250 MB`/file, `500 MB` total, `5` files max) (`server/app.py`, `server/uploads.py`, `web_main.py`).
- **Automated Verification:** `186` `unittest` cases and `239` `pytest` tests, plus `bash -n setup_pi.sh` and `node --check` on Web UI JS modules, run on every push and pull request in [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Hardware Requirements & Quickstart

### Requirements
- **SBC:** Raspberry Pi 4 Model B (4 GB RAM) running **Raspberry Pi OS Lite 64-bit** (`aarch64`).
- **Runtime:** Python `3.11+`, `adb`, **`scrcpy 3.1+`** (required on Android 15+; older distro packages such as `1.25` are rejected by `setup_pi.sh`).
- **Phone & Aircraft:** Android phone with **DJI Fly** installed and **Developer Options → USB Debugging** enabled, connected to DJI Neo.
- **Optional:** DualSense controller connected over USB or Bluetooth (`evdev`).

### 1. Clone the Repo & Install `scrcpy 3.1+`
```bash
sudo apt update && sudo apt install -y git wget adb meson ninja-build pkg-config libsdl2-dev \
  libavcodec-dev libavdevice-dev libavformat-dev libavutil-dev libswresample-dev libusb-1.0-0-dev

git clone https://github.com/GNYx9807/neo_autonomy_pi.git ~/neo_autonomy_pi

git clone --branch v3.1 --depth 1 https://github.com/Genymobile/scrcpy.git /tmp/scrcpy-3.1
cd /tmp/scrcpy-3.1 && ./install_release.sh
scrcpy --version
```

### 2. Add Model Weights & Run `./setup_pi.sh`
Model weights are not committed to Git. Copy `yolov8n.pt` (or a pre-exported `yolov8n_ncnn_model/` folder) into `~/neo_autonomy_pi/models/`, then run:

```bash
cd ~/neo_autonomy_pi
chmod +x setup_pi.sh
./setup_pi.sh
```

`setup_pi.sh` installs required system packages, verifies `scrcpy >= 2.1` (warns if `< 3.1`), creates `venv/`, installs [requirements-pi.txt](requirements-pi.txt) (keeping `opencv-python-headless`), tries optional `evdev`, and exports/validates `models/yolov8n_ncnn_model` (`imgsz=320`).

### 3. Pre-Flight Check & Start
Plug in the Android phone, approve USB Debugging, and open **DJI Fly**:

```bash
cd ~/neo_autonomy_pi
./venv/bin/python scripts/pi_preflight.py
./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```

The token-protected URL is written to `.neo_access_url` (`0600`) instead of being printed to logs:

```bash
cat ~/neo_autonomy_pi/.neo_access_url
```

To use a fixed token, set `NEO_WEB_TOKEN` or pass `--token`.

---

## Run Without Hardware (Dry-Run & Demo Media Mode)

You do **not** need a DJI Neo, Android phone, or Raspberry Pi to run the test suite or launch the web dashboard locally:

1. **One-Line Synthetic Dry-Run (`--mock`):**
   Starts the full FastAPI/WebSocket dashboard and `FlightEngine` loop with a synthetic moving-target video stream (`MockFrameSource`), bypassing ADB and `scrcpy` completely:
   ```bash
   python web_main.py --mock --no-browser --host 127.0.0.1 --port 8000
   ```
   Open the URL saved in `.neo_access_url` to inspect live MJPEG video, virtual joystick rings, and WebSocket telemetry. You can also pass a local video or image file directly:
   ```bash
   python web_main.py --demo path/to/video.mp4 --no-browser --host 127.0.0.1 --port 8000
   ```
   Passing `--demo` without a file path automatically uses the synthetic mock stream.

2. **Offline Test Suite (Linux / macOS / CI):**
   Install the lightweight test dependencies matching [.github/workflows/ci.yml](.github/workflows/ci.yml) (no `ncnn`, `ultralytics`, or `av` required):
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install numpy opencv-python-headless fastapi uvicorn websockets httpx python-multipart pytest
   PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
   PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
   ```

3. **Browser UI Self-Tests:**
   Serve or open `web/selftest.html` (backed by `web/selftest.js`) to verify coordinate mapping (`clientToFrame`, `frameToCanvas`) and capture-phase keyboard handling.

---

## Run as a Background Service (`systemd`)

[deploy/neo-autonomy-pi.service](deploy/neo-autonomy-pi.service) defaults to user `pi` and `/home/pi/neo_autonomy_pi`. Edit `User`, `WorkingDirectory`, and `ExecStart` if your path or user differs.

```bash
sudo cp deploy/neo-autonomy-pi.service /etc/systemd/system/neo-autonomy-pi.service
sudo nano /etc/systemd/system/neo-autonomy-pi.service   # only if user/path != pi
sudo systemctl daemon-reload
sudo systemctl enable --now neo-autonomy-pi.service
sudo journalctl -u neo-autonomy-pi.service -f
```

In `--service` mode, closing your browser tab immediately stops tracking and sends a joystick release (`HOVER`), while keeping the server running for reconnection.

---

## Configuration

### CLI Flags (`web_main.py`)

| Flag | Default | Description |
|---|---|---|
| `--headless` | Auto if no `DISPLAY`/`WAYLAND_DISPLAY` | Headless mode; disables browser launch and window-capture fallback |
| `--service` / `--persistent` | `False` | Stops tracking & releases sticks on tab disconnect; keeps server running |
| `--host` | `0.0.0.0` | Bind address (`0.0.0.0` enables LAN access) |
| `--port` | `8000` | HTTP/WebSocket port (`0` picks a free port) |
| `--source` | `direct` | Video source: `direct` (PyAV H.264), `window`, or `mock` (synthetic dry-run feed) |
| `--mock` | `False` | Start with synthetic `MockFrameSource` (no ADB/`scrcpy` required) |
| `--demo [VIDEO_PATH]` | `None` | Start in hardware-free demo mode with a local video/image (falls back to mock stream if no path given) |
| `--token` | Random | Fixed session token (or use `NEO_WEB_TOKEN`) |
| `--no-browser` | `False` | Print URL info without launching a browser |
| `--browser` | `default` | Browser launch mode when not headless: `default` or `app` |

### Environment Variables

| Variable | Headless Default | Description |
|---|---|---|
| `NEO_NCNN_THREADS` | `3` | CPU threads for NCNN inference (`AppConfig` fallback is `4`) |
| `NEO_INFERENCE_IMGSZ` | `320` | Target YOLO/NCNN inference image size (`>= 160`) |
| `NEO_SCRCPY_MAX_SIZE` | `960` | Maximum video stream dimension (`>= 160`) |
| `NEO_SCRCPY_MAX_FPS` | `30` | Maximum `scrcpy` capture FPS (`>= 1`) |
| `NEO_WEB_TOKEN` | *(auto)* | Optional fixed session token for Web UI login |

---

## Pre-Flight Check, Diagnostics & Updates

### Pre-Flight CLI ([scripts/pi_preflight.py](scripts/pi_preflight.py))
Validates user groups (`input`, `plugdev`), `adb` device state/battery/screen lock, numeric `scrcpy` version, `models/` NCNN `imgsz`, DualSense `evdev`, CPU temperature/RAM/`vcgencmd` throttling, and `systemd` service + `.neo_access_url`. Exits `0` if no `FAIL` checks occur, `1` otherwise.

```bash
./venv/bin/python scripts/pi_preflight.py
./venv/bin/python scripts/pi_preflight.py --interactive-pad   # 5s live stick/button test
```

### Diagnostic Logs
- **`ai-log/diagnostics.jsonl`:** Rotating runtime health summaries (`5 × 2 MB`, no images, no tokens, redacted IPs/paths/secrets).
- **`logs/`:** Flight telemetry and incident snapshots recorded by `BlackBoxRecorder`.

### Update an Existing Pi Install
```bash
cd ~/neo_autonomy_pi
sudo systemctl stop neo-autonomy-pi.service
git switch main
git pull --ff-only origin main
./setup_pi.sh
sudo systemctl start neo-autonomy-pi.service
```

---

## Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `SurfaceControl.createDisplay` error | Android 15+ requires **`scrcpy 3.1+`**; rebuild from Step 1. |
| ADB shows `unauthorized` | Unlock the phone and tap **Allow USB debugging**. |
| DualSense not detected / permission denied | Add your user to `input` (`sudo usermod -aG input,plugdev $USER`) and re-login. Gamepad-less mode works without a controller. |
| NCNN `imgsz` mismatch warning | Re-export `models/yolov8n_ncnn_model` to match `NEO_INFERENCE_IMGSZ` (`320`). |
| `throttled=0x1` / under-voltage | Use an official 5V/3A+ Raspberry Pi 4 power supply. |
| Browser asks for token | Open the full URL from `cat .neo_access_url` (never commit or share it). |

See [CONTRIBUTING.md](CONTRIBUTING.md) for local development and contribution guidelines, and [README_PI.md](README_PI.md) for the field-test checklist.

---

## Safety Disclaimer

Always run initial stream, joystick calibration, disconnect, and `HOVER` release checks **with propellers removed** or in a controlled open area. Keep your hands on a physical controller (DualSense Circle / DJI RC) as the primary emergency stop.

## License

MIT License — see [LICENSE](LICENSE).
