"""Export YOLOv8n / YOLO11n `.pt` weights to NCNN and ONNX on the dev machine.

Requires `ultralytics` ONLY on the development machine (not on Raspberry Pi).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n/YOLO11n NCNN & ONNX dışa aktarma")
    parser.add_argument("--weights", default="yolov8n.pt", help="Kaynak .pt ağırlık dosyası")
    parser.add_argument("--imgsz", type=int, default=320, help="Giriş boyutu (320 veya 416)")
    parser.add_argument("--format", choices=["ncnn", "onnx", "both"], default="both")
    parser.add_argument("--out-dir", default="models", help="Çıktı klasörü")
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    if args.format in ("ncnn", "both"):
        exported = model.export(format="ncnn", imgsz=args.imgsz, half=False)
        print(f"[EXPORT] NCNN hazır: {exported}")
    if args.format in ("onnx", "both"):
        exported = model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        print(f"[EXPORT] ONNX hazır: {exported}")


if __name__ == "__main__":
    main()
