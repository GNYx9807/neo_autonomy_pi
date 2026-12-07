"""Single-session scrcpy-server v3.1 manager (video=true, control=true) and PyAV H.264 decoder."""

from __future__ import annotations

import random
import shutil
import socket
import struct
import subprocess
import threading
import time
from typing import Optional, Tuple

import av
import numpy as np

from neo.capture.frame_source import (
    FrameData,
    FrameSource,
    compute_gray_64x36,
    is_frame_stale,
)
from neo.config import ScrcpyConfig


class ScrcpySession:
    """Manages a single `scrcpy-server` v3.1 ADB forward session for both video and control."""

    def __init__(self, config: Optional[ScrcpyConfig] = None) -> None:
        self.config = config or ScrcpyConfig()
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._forward_port: Optional[int] = None
        self._video_sock: Optional[socket.socket] = None
        self._ctrl_sock: Optional[socket.socket] = None
        self._phys_long: int = 2800
        self._phys_short: int = 1260
        self._screen_rotation: int = 1
        self._codec_w: int = 0
        self._codec_h: int = 0

    def _adb_cmd(self, *args: str) -> list[str]:
        if self.config.adb_device_serial:
            return ["adb", "-s", self.config.adb_device_serial.strip(), *args]
        return ["adb", *args]

    @property
    def control_socket(self) -> Optional[socket.socket]:
        with self._lock:
            return self._ctrl_sock

    @property
    def video_socket(self) -> Optional[socket.socket]:
        with self._lock:
            return self._video_sock

    @property
    def device_dimensions(self) -> Tuple[int, int]:
        with self._lock:
            return (self._phys_long, self._phys_short)

    @property
    def screen_rotation(self) -> int:
        with self._lock:
            return self._screen_rotation

    def set_device_dimensions(self, width: int, height: int, rotation: int = 1) -> None:
        if width > 0 and height > 0:
            with self._lock:
                self._phys_long = max(width, height)
                self._phys_short = min(width, height)
                self._screen_rotation = 3 if rotation in (3, 270) else 1

    def start(self) -> bool:
        """Push pinned scrcpy-server jar, forward TCP port, and open video + control sockets."""
        with self._lock:
            if self._video_sock is not None and self._ctrl_sock is not None:
                return True
            if shutil.which("adb") is None:
                return False

            jar = self.config.server_jar_path
            push_res = subprocess.run(
                self._adb_cmd("push", jar, "/data/local/tmp/scrcpy-server.jar"),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if push_res.returncode != 0:
                return False

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tmp_s:
                tmp_s.bind(("127.0.0.1", 0))
                port = int(tmp_s.getsockname()[1])

            scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
            fwd = subprocess.run(
                self._adb_cmd("forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if fwd.returncode != 0:
                return False

            cmd = self._adb_cmd(
                "shell",
                "CLASSPATH=/data/local/tmp/scrcpy-server.jar",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                self.config.server_version,
                f"scid={scid}",
                "log_level=error",
                "video=true",
                "audio=false",
                "control=true",
                f"max_size={int(self.config.max_size)}",
                f"max_fps={int(self.config.max_fps)}",
                f"video_bit_rate={self.config.bitrate}",
                f"stay_awake={'true' if self.config.stay_awake else 'false'}",
                "tunnel_forward=true",
                "send_device_meta=true",
                "send_codec_meta=true",
                "send_frame_meta=true",
                "send_dummy_byte=true",
                "cleanup=true",
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            self._proc = proc
            self._forward_port = port
            threading.Thread(
                target=self._drain_stderr, args=(proc.stderr,), daemon=True
            ).start()

            # scrcpy v3.1 tunnel_forward socket order: 1) video, 2) control
            video_sock: Optional[socket.socket] = None
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    s = socket.create_connection(("127.0.0.1", port), timeout=0.6)
                    dummy = s.recv(1)
                    if len(dummy) == 1:
                        video_sock = s
                        break
                    s.close()
                except OSError:
                    time.sleep(0.08)

            if video_sock is None:
                self.stop()
                return False

            try:
                # 64-byte device name + 12-byte codec meta (codec_id, width, height)
                _dev_meta = self._recv_exact(video_sock, 64)
                codec_meta = self._recv_exact(video_sock, 12)
                _codec_id, cw, ch = struct.unpack(">III", codec_meta)
                self._codec_w, self._codec_h = int(cw), int(ch)
                video_sock.settimeout(1.0)

                ctrl_sock = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                ctrl_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                ctrl_sock.settimeout(0.4)
            except OSError:
                video_sock.close()
                self.stop()
                return False

            self._video_sock = video_sock
            self._ctrl_sock = ctrl_sock
            self._query_device_geometry()
            return True

    @staticmethod
    def _drain_stderr(pipe) -> None:
        if pipe is None:
            return
        try:
            for _line in iter(pipe.readline, ""):
                pass
        except Exception:
            pass

    def _query_device_geometry(self) -> None:
        """Query physical screen size and rotation once at session start."""
        import re
        try:
            wm = subprocess.run(
                self._adb_cmd("shell", "wm", "size"),
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            matches = re.findall(r"(\d+)\s*x\s*(\d+)", wm.stdout or "")
            if matches:
                w, h = int(matches[-1][0]), int(matches[-1][1])
                if w > 0 and h > 0:
                    self._phys_long = max(w, h)
                    self._phys_short = min(w, h)
        except Exception:
            pass
        try:
            inp = subprocess.run(
                self._adb_cmd("shell", "dumpsys", "input"),
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            m = re.search(r"SurfaceOrientation:\s*(\d+)", inp.stdout or "")
            if m:
                self._screen_rotation = 3 if int(m.group(1)) == 3 else 1
        except Exception:
            pass

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise OSError("scrcpy socket EOF")
            buf.extend(chunk)
        return bytes(buf)

    def stop(self) -> None:
        with self._lock:
            for s in (self._ctrl_sock, self._video_sock):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
            self._ctrl_sock = None
            self._video_sock = None
            if self._forward_port is not None:
                try:
                    subprocess.run(
                        self._adb_cmd("forward", "--remove", f"tcp:{self._forward_port}"),
                        capture_output=True,
                        timeout=1.5,
                        check=False,
                    )
                except Exception:
                    pass
                self._forward_port = None
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except OSError:
                        pass
                self._proc = None


class ScrcpyStreamSource(FrameSource):
    """Decodes H.264 stream from ScrcpySession using PyAV ('latest frame wins')."""

    def __init__(self, session: ScrcpySession) -> None:
        self.session = session
        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[FrameData] = None
        self._consumed_seq: int = 0
        self._seq: int = 0
        self._dropped: int = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._last_fresh_ts: float = 0.0

    def start(self) -> bool:
        if self._running:
            return True
        if not self.session.start():
            return False
        self._stop_event.clear()
        self._running = True
        self._last_fresh_ts = time.monotonic()
        self._thread = threading.Thread(
            target=self._decode_loop, name="ScrcpyDecodeThread", daemon=True
        )
        self._thread.start()
        return True

    def _decode_loop(self) -> None:
        codec = av.CodecContext.create("h264", "r")
        try:
            codec.thread_count = 2
        except Exception:
            pass
        vsock = self.session.video_socket
        if vsock is None:
            self._running = False
            return

        reconnect_attempts = 0
        max_reconnects = 5

        while not self._stop_event.is_set():
            try:
                hdr = ScrcpySession._recv_exact(vsock, 12)
                _pts_flags, pkt_size = struct.unpack(">QI", hdr)
                if pkt_size <= 0 or pkt_size > 16 * 1024 * 1024:
                    continue
                payload = ScrcpySession._recv_exact(vsock, pkt_size)
                t_arr = time.monotonic()
                reconnect_attempts = 0
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                reconnect_attempts += 1
                if reconnect_attempts > max_reconnects or self._stop_event.is_set():
                    break
                self.session.stop()
                if self._stop_event.wait(0.5):
                    break
                if not self.session.start():
                    continue
                new_vsock = self.session.video_socket
                if new_vsock is None:
                    continue
                vsock = new_vsock
                codec = av.CodecContext.create("h264", "r")
                try:
                    codec.thread_count = 2
                except Exception:
                    pass
                continue

            try:
                packets = codec.parse(payload)
                for pkt in packets:
                    frames = codec.decode(pkt)
                    for av_frame in frames:
                        bgr = av_frame.to_ndarray(format="bgr24")
                        t_dec = time.monotonic()
                        gray = compute_gray_64x36(bgr)
                        stale = is_frame_stale(self._prev_gray, gray)
                        self._prev_gray = gray
                        if not stale:
                            self._last_fresh_ts = t_dec
                        with self._lock:
                            if self._latest is not None and self._seq > self._consumed_seq:
                                self._dropped += 1
                            self._seq += 1
                            self._latest = FrameData(
                                frame=bgr,
                                seq=self._seq,
                                t_arrival=t_arr,
                                t_decoded=t_dec,
                                is_stale=stale,
                            )
            except av.AVError:
                continue

        self._running = False

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.session.stop()

    def get_latest_frame(self) -> Tuple[bool, Optional[FrameData]]:
        with self._lock:
            if self._latest is None:
                return (False, None)
            self._consumed_seq = self._latest.seq
            return (True, self._latest)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_frames(self) -> int:
        return self._dropped

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._last_fresh_ts
