"""Unit and CLI tests for hardware-free --mock and --demo modes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from core.vision_tracker import MockVisionTracker
from engine.frame_source import MockFrameSource
import web_main


class TestMockAndDemoCLI(unittest.TestCase):
    def test_mock_frame_source_lifecycle_and_frames(self) -> None:
        src = MockFrameSource(width=640, height=360, fps=30)
        self.assertFalse(src.is_running)
        self.assertFalse(src.is_demo_mode)
        self.assertTrue(src.last_frame_is_stale)

        self.assertTrue(src.start())
        self.assertTrue(src.is_running)
        self.assertTrue(src.is_demo_mode)
        self.assertFalse(src.last_frame_is_stale)

        ok, frame, ts = src.get_latest_frame_with_ts()
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape, (360, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(ts, 0.0)
        self.assertEqual(src.decoded_frames, 1)

        src.stop()
        self.assertFalse(src.is_running)
        self.assertFalse(src.is_demo_mode)
        self.assertTrue(src.last_frame_is_stale)
        ok_after, frame_after, _ = src.get_latest_frame_with_ts()
        self.assertFalse(ok_after)
        self.assertIsNone(frame_after)

    def _run_web_main_stubbed(self, argv: list[str]):
        captured: dict[str, object] = {}

        class _FakeServer:
            def __init__(self, _config) -> None:
                self.should_exit = False

            def run(self) -> None:
                return None

        def _fake_create_app(engine, **_kwargs):
            captured["engine"] = engine
            app = MagicMock()
            app.state = MagicMock()
            return app

        with (
            patch.object(web_main, "acquire_process_lock", return_value=Path("/tmp/fake.lock")),
            patch.object(web_main, "release_process_lock") as mock_release,
            patch.object(web_main, "_wait_for_health", return_value=True),
            patch.object(web_main, "create_app", side_effect=_fake_create_app),
            patch.object(web_main.uvicorn, "Server", _FakeServer),
            patch.object(web_main, "DirectStreamSource") as mock_direct,
            patch.object(web_main, "AiLog") as mock_ai_log,
            patch.object(web_main.FlightEngine, "run_loop", return_value=None),
            patch.object(web_main.FlightEngine, "shutdown", return_value=None),
            patch.object(web_main.FlightEngine, "_start_model_loader_async", return_value=None),
            patch.object(web_main.signal, "signal"),
        ):
            mock_ai_log.return_value = MagicMock()
            rc = web_main.main(argv)
            captured["direct_called"] = mock_direct.called
            captured["release_called"] = mock_release.called
            return rc, captured

    def test_web_main_mock_flag_starts_without_direct_stream(self) -> None:
        rc, captured = self._run_web_main_stubbed(["--mock", "--no-browser", "--port", "0"])
        self.assertEqual(rc, 0)
        self.assertFalse(captured["direct_called"])
        self.assertTrue(captured["release_called"])
        engine = captured["engine"]
        self.assertIsInstance(engine.frame_source, MockFrameSource)
        self.assertTrue(engine.demo_source.is_demo_mode)

    def test_web_main_demo_without_path_uses_mock(self) -> None:
        rc, captured = self._run_web_main_stubbed(["--demo", "--no-browser", "--port", "0"])
        self.assertEqual(rc, 0)
        self.assertFalse(captured["direct_called"])
        engine = captured["engine"]
        self.assertIsInstance(engine.frame_source, MockFrameSource)
        self.assertTrue(engine.demo_source.is_demo_mode)

    def test_web_main_demo_missing_file_returns_nonzero(self) -> None:
        with (
            patch.object(web_main, "acquire_process_lock", return_value=Path("/tmp/fake.lock")),
            patch.object(web_main, "release_process_lock") as mock_release,
            patch.object(web_main, "DirectStreamSource") as mock_direct,
        ):
            rc = web_main.main(["--demo", "/nonexistent/clip_12345.mp4", "--no-browser", "--port", "0"])
        self.assertEqual(rc, 1)
        self.assertFalse(mock_direct.called)
        self.assertTrue(mock_release.called)

    def test_web_main_demo_with_valid_image_starts_demo_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.png"
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(img_path), blank))
            rc, captured = self._run_web_main_stubbed(
                ["--demo", str(img_path), "--no-browser", "--port", "0"]
            )
        self.assertEqual(rc, 0)
        self.assertFalse(captured["direct_called"])
        engine = captured["engine"]
        self.assertTrue(engine.demo_source.is_demo_mode)
        self.assertIs(engine.frame_source, engine.demo_source)
        engine.demo_source.stop()

    def test_mock_vision_tracker_detects_and_locks_mock_target(self) -> None:
        src = MockFrameSource(width=960, height=540, fps=30)
        self.assertTrue(src.start())
        ok, frame, ts = src.get_latest_frame_with_ts()
        self.assertTrue(ok)
        assert frame is not None
        tracker = MockVisionTracker()
        self.assertTrue(tracker.models_ready)
        res = tracker.update(frame, frame_ts=ts)
        self.assertEqual(len(res.detections), 1)
        det = res.detections[0]
        self.assertEqual(det.track_id, 1)
        self.assertEqual(det.label, "target")
        self.assertIsNone(res.locked_target)

        # Lock onto target and verify LOCKED state
        tracker.locked_track_id = 1
        res_locked = tracker.update(frame, frame_ts=ts + 0.03)
        self.assertEqual(res_locked.track_state, "LOCKED")
        self.assertIsNotNone(res_locked.locked_target)
        src.stop()


if __name__ == "__main__":
    unittest.main()
