"""NCNN object detector (no torch/ultralytics runtime dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from neo.vision.detector_base import Detection, Detector, decode_yolo_output, letterbox


class NcnnDetector(Detector):
    """Runs YOLOv8n/YOLO11n NCNN models directly via the `ncnn` Python package."""

    def __init__(
        self,
        model_dir: str | Path,
        input_size: int = 320,
        num_threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.input_size = int(input_size)
        self.num_threads = int(num_threads)
        self._net = None
        self._ready = False
        self._input_name = "in0"
        self._output_name = "out0"

    def load(self) -> None:
        import ncnn  # type: ignore

        param_files = sorted(self.model_dir.glob("*.param"))
        bin_files = sorted(self.model_dir.glob("*.bin"))
        if not param_files or not bin_files:
            raise FileNotFoundError(f"NCNN model dosyaları bulunamadı: {self.model_dir}")

        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        net.opt.num_threads = self.num_threads
        net.load_param(str(param_files[0]))
        net.load_model(str(bin_files[0]))

        in_names = net.input_names()
        out_names = net.output_names()
        if in_names:
            self._input_name = in_names[0]
        if out_names:
            self._output_name = out_names[0]

        self._net = net
        self._ready = True

    @property
    def is_ready(self) -> bool:
        return self._ready and self._net is not None

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        classes: Sequence[int] = (0, 2, 3, 5, 7),
    ) -> List[Detection]:
        if not self.is_ready:
            return []
        import ncnn  # type: ignore

        orig_h, orig_w = frame.shape[:2]
        padded, ratio, pad = letterbox(frame, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        mat_in = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, self.input_size, self.input_size)
        mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0, 1 / 255.0, 1 / 255.0])

        ex = self._net.create_extractor()
        ex.input(self._input_name, mat_in)
        _ret, mat_out = ex.extract(self._output_name)
        raw = np.array(mat_out)
        return decode_yolo_output(raw, (orig_h, orig_w), ratio, pad, conf_threshold, classes)
