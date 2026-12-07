"""FastAPI + WebSocket + zero-cost-idle MJPEG server for Neo Autonomy Pi."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Protocol

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from neo.config import NeoConfig


class RuntimeBackend(Protocol):
    """Protocol implemented by both in-process test runtime and 4-process NeoApp."""

    def get_snapshot(self) -> Dict[str, Any]: ...
    def get_latest_frame(self) -> Optional[np.ndarray]: ...
    def submit_command(self, name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]: ...
    def on_controller_connected(self) -> None: ...
    def on_controller_disconnected(self) -> None: ...


def create_app(runtime: RuntimeBackend, config: Optional[NeoConfig] = None) -> FastAPI:
    cfg = config or NeoConfig()
    app = FastAPI(title="Neo Autonomy Pi")
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    lock = threading.Lock()
    state: Dict[str, Any] = {
        "controller_ws": None,
        "mjpeg_viewers": 0,
    }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = static_dir / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/media")
    async def list_media() -> JSONResponse:
        media_dir = Path(cfg.web.media_dir)
        files: List[str] = []
        if media_dir.is_dir():
            exts = {".mp4", ".mov", ".avi", ".mkv", ".jpg", ".jpeg", ".png"}
            for p in sorted(media_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    files.append(str(p))
        return JSONResponse({"files": files})

    @app.get("/report", response_class=HTMLResponse)
    async def latest_report() -> HTMLResponse:
        logs_dir = Path(cfg.blackbox.logs_dir)
        reports = sorted(logs_dir.glob("flight_*/flight_report.html"), reverse=True) if logs_dir.is_dir() else []
        if not reports:
            return HTMLResponse(
                "<!DOCTYPE html><html lang='tr'><meta charset='utf-8'>"
                "<body style='background:#020617;color:#e2e8f0;font-family:sans-serif;padding:24px'>"
                "<h2>Henüz uçuş raporu yok</h2>"
                "<p>Bir takip oturumu başlatıp durdurduğunuzda rapor burada görünecektir.</p>"
                "<a href='/' style='color:#38bdf8'>Kontrol Paneli</a></body></html>"
            )
        return HTMLResponse(reports[0].read_text(encoding="utf-8"))

    @app.get("/api/stream.mjpeg")
    async def mjpeg_stream():
        fps = max(1, min(15, int(cfg.web.preview_fps)))
        period = 1.0 / fps
        quality = int(cfg.web.preview_jpeg_quality)

        def _encode_placeholder() -> bytes:
            canvas = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                canvas, "Goruntu bekleniyor...", (190, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2, cv2.LINE_AA,
            )
            _ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            return buf.tobytes()

        def _encode_frame(img: np.ndarray) -> Optional[bytes]:
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            return buf.tobytes() if ok else None

        async def _gen():
            with lock:
                state["mjpeg_viewers"] += 1
            last_frame_seq: Optional[int] = None
            cached_jpg: Optional[bytes] = None
            placeholder_jpg: Optional[bytes] = None
            get_with_seq = getattr(runtime, "get_latest_frame_with_seq", None)
            try:
                while True:
                    t0 = time.monotonic()
                    with lock:
                        viewers = state["mjpeg_viewers"]
                    if viewers <= 0:
                        break
                    if callable(get_with_seq):
                        frame, fseq = get_with_seq()
                    else:
                        frame = runtime.get_latest_frame()
                        fseq = id(frame) if frame is not None else 0
                    jpg: Optional[bytes] = None
                    if frame is not None:
                        if fseq == last_frame_seq and cached_jpg is not None:
                            jpg = cached_jpg
                        else:
                            jpg = await asyncio.to_thread(_encode_frame, frame)
                            if jpg is not None:
                                last_frame_seq = fseq
                                cached_jpg = jpg
                    else:
                        if placeholder_jpg is None:
                            placeholder_jpg = await asyncio.to_thread(_encode_placeholder)
                        jpg = placeholder_jpg

                    if jpg is not None:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                    remain = period - (time.monotonic() - t0)
                    await asyncio.sleep(max(0.02, remain))
            finally:
                with lock:
                    state["mjpeg_viewers"] = max(0, state["mjpeg_viewers"] - 1)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        pin = ws.query_params.get("pin", "")
        if pin != cfg.web.pin_code:
            await ws.send_json({"type": "auth_error", "message": "Geçersiz PIN kodu."})
            await ws.close(code=4001)
            return

        role = "viewer"
        with lock:
            if state["controller_ws"] is None:
                state["controller_ws"] = ws
                role = "controller"

        if role == "controller":
            runtime.on_controller_connected()

        await ws.send_json({"type": "welcome", "role": role})

        async def _sender() -> None:
            while True:
                snap = runtime.get_snapshot()
                snap["role"] = role
                await ws.send_json({"type": "state", "data": snap})
                await asyncio.sleep(0.066)

        sender_task = asyncio.create_task(_sender())
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                cmd_name = str(msg.get("cmd", ""))
                args = msg.get("args") or {}
                if role != "controller" and cmd_name != "emergency_stop":
                    await ws.send_json({"type": "ack", "ok": False, "reason": "viewer_only"})
                    continue
                res = runtime.submit_command(cmd_name, args)
                await ws.send_json({"type": "ack", **res})
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            sender_task.cancel()
            with lock:
                if state["controller_ws"] is ws:
                    state["controller_ws"] = None
                    was_ctrl = True
                else:
                    was_ctrl = False
            if was_ctrl:
                runtime.on_controller_disconnected()

    return app
