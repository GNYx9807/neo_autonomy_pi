"""Diagnostic tool to discover DualSense evdev device and button/axis codes on Pi."""

from __future__ import annotations

import time


def main() -> None:
    try:
        import evdev  # type: ignore
        from evdev import ecodes  # type: ignore
    except ImportError:
        raise SystemExit("evdev kurulu değil. Pi'de `.venv/bin/pip install evdev` çalıştırın.")

    devices = [evdev.InputDevice(p) for p in evdev.list_devices()]
    if not devices:
        raise SystemExit("Hiçbir evdev giriş aygıtı bulunamadı.")

    print("Bulunan giriş aygıtları:")
    for idx, d in enumerate(devices):
        print(f"  [{idx}] {d.path}: {d.name}")

    target = next(
        (d for d in devices if "dualsense" in (d.name or "").lower() or "wireless controller" in (d.name or "").lower()),
        devices[0],
    )
    print(f"\nDinleniyor: {target.path} ({target.name}) — çıkmak için Ctrl+C")
    while True:
        try:
            for ev in target.read():
                if ev.type == ecodes.EV_KEY:
                    print(f"[KEY] code={ev.code} value={ev.value}")
                elif ev.type == ecodes.EV_ABS:
                    print(f"[ABS] code={ev.code} value={ev.value}")
        except BlockingIOError:
            time.sleep(0.02)


if __name__ == "__main__":
    main()
