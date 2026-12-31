---
name: Bug Report
about: Report a reproducible bug, crash, or safety issue
title: "[Bug] "
labels: ["bug"]
assignees: ""
---

## Summary
A clear, concise description of what went wrong.

## Steps to Reproduce
1.
2.
3.

## Expected Behavior
What should have happened?

## Actual Behavior
What actually happened? Include exact error messages or tracebacks if available.

## Environment
- **Hardware / SBC:** (e.g., Raspberry Pi 4B 4 GB, macOS dev laptop, Linux VM)
- **OS / Kernel:** (`uname -a`)
- **Python version:** (`python --version`)
- **scrcpy version:** (`scrcpy --version`)
- **ADB version:** (`adb version`)
- **Android version / phone model:** (or `N/A — no hardware`)
- **Controller:** (e.g., DualSense USB, DualSense BT, none)
- **Flight / Run mode:** (e.g., `FOLLOW`, `CIRCLE`, `MANUAL`, `demo_start`, `--headless --service`)

## Pre-Flight Output (if running on Pi)
```text
Paste output of: ./venv/bin/python scripts/pi_preflight.py
```

## Diagnostics (`ai-log/diagnostics.jsonl`)
> **Security reminder:** Do **not** paste `.neo_access_url`, session tokens, `NEO_WEB_TOKEN`, or full `systemd` logs. Only share relevant redacted excerpts from `ai-log/diagnostics.jsonl`.

```json
```
