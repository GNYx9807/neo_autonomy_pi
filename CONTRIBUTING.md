# Contributing to `neo_autonomy_pi`

Thanks for helping improve `neo_autonomy_pi`. This guide covers local setup, verification commands, and how to contribute even if you do not own a DJI Neo or Raspberry Pi 4B.

## Local Development Setup

You do not need `ncnn`, `ultralytics`, `av`, or an Android phone to run the test suite or work on core logic, server hardening, and the Web UI.

```bash
git clone https://github.com/GNYx9807/neo_autonomy_pi.git
cd neo_autonomy_pi
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --no-cache-dir numpy opencv-python-headless fastapi uvicorn websockets httpx python-multipart pytest
```

If you are developing on Raspberry Pi 4B with full inference dependencies, install [requirements-pi.txt](requirements-pi.txt) (or run `./setup_pi.sh`).

## Running Checks

Before opening a pull request, run the same checks configured in [.github/workflows/ci.yml](.github/workflows/ci.yml):

```bash
# 1. Shell script syntax
bash -n setup_pi.sh

# 2. Web UI JavaScript syntax
for f in web/app.js web/selftest.js web/modules/*.js web/modules/panels/*.js web/modules/util/*.js; do
  node --check "$f" || exit 1
done

# 3. Unit & integration tests
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q
```

Expected baseline on Python 3.11+: `186` `unittest` cases and `239` `pytest` tests passing.

## Contributing Without Hardware

Hardware-free contributions are welcome and make up most of the open roadmap:

- **Testing & mocks:** Expand unit/integration coverage in `tests/` (for example synthetic-frame tests for `engine/joystick_detector.py` or mock `FrameSource` implementations in `engine/frame_source.py`).
- **Control & tracking math:** Improve edge-case handling, clamping, or profiling in `core/pd_controller.py` and `core/vision_tracker.py`.
- **Server & security:** Strengthen FastAPI/WebSocket handling, upload validation, and CSRF/rate-limit tests in `server/`.
- **Web UI:** Improve accessibility, responsive layout, overlay rendering, and browser self-tests (`web/selftest.html`, `web/selftest.js`).
- **CLI & tooling:** Enhance `scripts/pi_preflight.py`, `web_main.py` flags, and documentation.
- **NCNN optimization & docs:** Document reproducible export commands, threading notes, or benchmark methodology (only report measured numbers with hardware/software versions).

You can also exercise the tracking and HUD pipeline locally using **Demo Media Mode**: start `python web_main.py --no-browser --host 127.0.0.1 --port 8000`, open the URL in `.neo_access_url`, and upload a local video or image from the top bar.

## Pull Request Guidelines

- Keep PRs small, focused, and easy to review.
- Add or update unit/integration tests for any behavior change or bug fix.
- Do **not** add blocking disk or network I/O to the 60 Hz main control loop (`engine/flight_engine.py`).
- Do **not** weaken existing safety checks, touch-release failsafes, rate limits, CSRF checks, or upload size/pixel caps.
- Do **not** re-introduce desktop GUI dependencies (`PySide6`, `pygame` display), RTH, or `yolov8n-pose`.
- Never commit secrets or local runtime artifacts (`.neo_access_url`, `models/`, `logs/`, `ai-log/`, `.web_uploads/`).
- Avoid speculative performance numbers; include exact commands, OS/Python version, and hardware if citing benchmarks.

## Reporting Bugs & Suggesting Features

Use the issue templates under `.github/ISSUE_TEMPLATE/`. Never paste `.neo_access_url` or session tokens into public issues.
