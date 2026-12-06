"""Benchmark detector engines (ncnn / onnx / fake), input sizes (320 vs 416), ROI trackers, and 10-min thermal."""

from __future__ import annotations

import argparse
import platform
import subprocess
import time
from typing import List

import cv2
import numpy as np

from neo.vision import FakeDetector, create_roi_tracker


def _read_pi_temp() -> str:
    if platform.system() != "Linux":
        return "N/A"
    try:
        r = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=0.5)
        return r.stdout.strip()
    except Exception:
        return "N/A"


def benchmark_detector(engine: str, model_path: str, imgsz: int, iters: int, duration_sec: float) -> None:
    if engine == "ncnn":
        from neo.vision.detector_ncnn import NcnnDetector
        det = NcnnDetector(model_path, input_size=imgsz)
    elif engine == "onnx":
        from neo.vision.detector_onnx import OnnxDetector
        det = OnnxDetector(model_path, input_size=imgsz)
    else:
        det = FakeDetector()
    det.load()

    frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    # Warmup
    for _ in range(5):
        det.detect(frame)

    latencies: List[float] = []
    t_start = time.perf_counter()
    count = 0
    while True:
        t0 = time.perf_counter()
        det.detect(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        count += 1
        if duration_sec > 0:
            if (time.perf_counter() - t_start) >= duration_sec:
                break
        elif count >= iters:
            break

    total_s = max(1e-6, time.perf_counter() - t_start)
    latencies.sort()
    avg = sum(latencies) / len(latencies)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))]
    print(
        f"[BENCH] engine={engine} imgsz={imgsz} frames={count} "
        f"fps={count / total_s:.1f} avg={avg:.1f}ms p95={p95:.1f}ms temp={_read_pi_temp()}"
    )


def benchmark_roi(iters: int = 100) -> None:
    frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (260, 130), (340, 210), (0, 255, 255), -1)
    for kind in ("template", "kcf", "mosse", "csrt"):
        trk = create_roi_tracker(kind)
        t0 = time.perf_counter()
        trk.init(frame, (260, 130, 80, 80))
        for _ in range(iters):
            trk.update(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"[ROI-BENCH] tracker={kind} avg={elapsed_ms:.2f}ms ({1000.0 / max(1e-3, elapsed_ms):.0f} Hz)")


def main() -> None:
    p = argparse.ArgumentParser(description="Dedektör, ROI izleyici ve termal benchmark")
    p.add_argument("--engine", choices=["ncnn", "onnx", "fake"], default="fake")
    p.add_argument("--model", default="models/yolov8n_ncnn_model")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--duration-sec", type=float, default=0.0, help="Örn. 600 sn = 10 dk termal testi")
    p.add_argument("--roi", action="store_true", help="ROI izleyicileri kıyasla")
    args = p.parse_args()

    benchmark_detector(args.engine, args.model, args.imgsz, args.iters, args.duration_sec)
    if args.roi:
        benchmark_roi(args.iters)


if __name__ == "__main__":
    main()
