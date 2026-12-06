"""Frame capture interfaces and demo/stream sources."""

from neo.capture.frame_source import FrameData, FrameSource, is_frame_stale
from neo.capture.demo_source import VideoFileSource

__all__ = ["FrameData", "FrameSource", "VideoFileSource", "is_frame_stale"]
