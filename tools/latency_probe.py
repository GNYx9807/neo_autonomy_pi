"""Per-stage pipeline latency probe (arrival -> decode -> vision -> control -> send)."""

from __future__ import annotations

import argparse
import time

from neo.actuator import RecordingActuator
from neo.capture import VideoFileSource
from neo.config import load_config
from neo.control import ControlStateMachine, PDController
from neo.safety import SafetyGuard
from neo.vision import FakeDetector, TargetTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama gecikmesi ölçüm aracı")
    parser.add_argument("--video", required=True, help="Test video veya görüntü yolu")
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    src = VideoFileSource(args.video, target_fps=30.0, max_width=cfg.scrcpy.max_size)
    if not src.start():
        raise SystemExit(f"Video açılamadı: {args.video}")

    det = FakeDetector()
    det.load()
    tracker = TargetTracker(cfg.vision, det)
    pd = PDController(cfg.control)
    act = RecordingActuator()
    guard = SafetyGuard(cfg)
    fsm = ControlStateMachine(cfg, pd, tracker, act, guard)

    decode_ms, vis_ms, ctrl_ms = [], [], []
    try:
        for _ in range(args.frames):
            ok, fd = src.get_latest_frame()
            if not ok or fd is None:
                time.sleep(0.01)
                continue
            decode_ms.append((fd.t_decoded - fd.t_arrival) * 1000.0)
            t_v0 = time.perf_counter()
            tr = tracker.update(fd.frame, frame_ts=fd.t_arrival)
            vis_ms.append((time.perf_counter() - t_v0) * 1000.0)
            if tracker.locked_track_id is None and tr.detections:
                tracker.select_auto_target(fd.frame.shape[1], fd.frame.shape[0])
                fsm.start_tracking()
            t_c0 = time.perf_counter()
            guard.heartbeat(time.monotonic())
            fsm.step(
                dt=0.033,
                now=time.monotonic(),
                frame_w=fd.frame.shape[1],
                frame_h=fd.frame.shape[0],
                track_res=tr,
                last_fresh_frame_ts=src.last_fresh_frame_ts,
            )
            ctrl_ms.append((time.perf_counter() - t_c0) * 1000.0)
            time.sleep(0.02)
    finally:
        fsm.stop_tracking(emergency=False)
        src.stop()

    def _avg(xs):
        return sum(xs) / max(1, len(xs))

    print(
        f"[LATENCY] samples={len(decode_ms)} | "
        f"decode={_avg(decode_ms):.2f}ms | vision={_avg(vis_ms):.2f}ms | control={_avg(ctrl_ms):.2f}ms"
    )


if __name__ == "__main__":
    main()
