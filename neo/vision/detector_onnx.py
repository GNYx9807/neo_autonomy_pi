"""ONNX Runtime fallback object detector (no torch/ultralytics runtime dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

from neo.vision.detector_base import Detection, Detector, decode_yolo_output, letterbox


class OnnxDetector(Detector):
    """Runs YOLOv8n/YOLO11n ONNX models via `onnxruntime` CPUExecutionProvider."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 320,
        num_threads: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = int(input_size)
        self.num_threads = int(num_threads)
        self._session = None
        self._input_name = "images"
        self._ready = False
        self._blob = np.empty((1, 3, self.input_size, self.input_size), dtype=np.float32)

    def load(self) -> None:
        import onnxruntime as ort  # type: ignore

        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model bulunamadı: {self.model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._ready = True

    @property
    def is_ready(self) -> bool:
        return self._ready and self._session is not None

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        classes: Sequence[int] = (0, 2, 3, 5, 7),
    ) -> List[Detection]:
        if not self.is_ready:
            return []
        orig_h, orig_w = frame.shape[:2]
        padded, ratio, pad = letterbox(frame, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        np.multiply(chw, 1.0 / 255.0, out=self._blob[0], casting="unsafe")
        outputs = self._session.run(None, {self._input_name: self._blob})
        return decode_yolo_output(outputs[0], (orig_h, orig_w), ratio, pad, conf_threshold, classes)
