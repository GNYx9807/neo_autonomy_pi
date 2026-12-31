"""Safe streaming demo media upload & validation for .web_uploads/."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import secrets
import struct
import tempfile
import threading
import time
from typing import Iterable, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

ALLOWED_DEMO_EXTS = {".mp4", ".mov", ".avi", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_TOTAL_BYTES = 500 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
STALE_TEMP_UPLOAD_AGE_SEC = 600.0
_PRUNE_LOCK = threading.Lock()
_UPLOAD_SEMAPHORE: Optional[asyncio.Semaphore] = None
_UPLOAD_SEMAPHORE_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _get_upload_semaphore() -> asyncio.Semaphore:
    global _UPLOAD_SEMAPHORE, _UPLOAD_SEMAPHORE_LOOP
    loop = asyncio.get_running_loop()
    if _UPLOAD_SEMAPHORE is None or _UPLOAD_SEMAPHORE_LOOP is not loop:
        _UPLOAD_SEMAPHORE = asyncio.Semaphore(2)
        _UPLOAD_SEMAPHORE_LOOP = loop
    return _UPLOAD_SEMAPHORE


def resolve_safe_upload_path(upload_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside upload_dir; raises ValueError on traversal."""
    base = upload_dir.resolve()
    clean_name = Path(filename).name
    if not clean_name or clean_name != filename:
        raise ValueError("path_rejected")
    target = (base / clean_name).resolve()
    target.relative_to(base)
    return target


def _prune_uploads_dir(upload_dir: Path) -> None:
    """Keep at most MAX_UPLOAD_FILES and MAX_UPLOAD_TOTAL_BYTES and remove stale temp files."""
    with _PRUNE_LOCK:
        try:
            now = time.time()
            for tmp_p in upload_dir.glob(".upload-*"):
                if not tmp_p.is_file():
                    continue
                try:
                    if (now - tmp_p.stat().st_mtime) > STALE_TEMP_UPLOAD_AGE_SEC:
                        tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
            files = [p for p in upload_dir.glob("demo_*") if p.is_file()]
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            total = 0
            for idx, p in enumerate(files):
                sz = p.stat().st_size
                if idx >= MAX_UPLOAD_FILES or (total + sz) > MAX_UPLOAD_TOTAL_BYTES:
                    p.unlink(missing_ok=True)
                else:
                    total += sz
        except OSError:
            pass


def _probe_image_dimensions(path: Path) -> Optional[Tuple[int, int]]:
    """Lightweight header-only dimension check for PNG, JPEG, BMP, and WebP."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(32)
            if len(hdr) < 10:
                return None
            # PNG
            if hdr.startswith(b"\x89PNG\r\n\x1a\n") and len(hdr) >= 24 and hdr[12:16] == b"IHDR":
                w, h = struct.unpack(">II", hdr[16:24])
                return (int(w), int(h))
            # BMP
            if hdr[:2] == b"BM" and len(hdr) >= 22:
                dib_size = struct.unpack("<I", hdr[14:18])[0]
                if dib_size == 12:
                    w, h = struct.unpack("<HH", hdr[18:22])
                    return (int(w), int(h))
                if dib_size >= 40 and len(hdr) >= 26:
                    w, h = struct.unpack("<ii", hdr[18:26])
                    return (abs(int(w)), abs(int(h)))
                return None
            # WebP
            if hdr[:4] == b"RIFF" and hdr[8:12] == b"WEBP" and len(hdr) >= 30:
                chunk = hdr[12:16]
                if chunk == b"VP8 " and hdr[23:26] == b"\x9d\x01\x2a":
                    w, h = struct.unpack("<HH", hdr[26:30])
                    return (int(w & 0x3FFF), int(h & 0x3FFF))
                if chunk == b"VP8L" and hdr[20:21] == b"\x2f":
                    bits = struct.unpack("<I", hdr[21:25])[0]
                    w = (bits & 0x3FFF) + 1
                    h = ((bits >> 14) & 0x3FFF) + 1
                    return (int(w), int(h))
                if chunk == b"VP8X":
                    w = int.from_bytes(hdr[24:27], "little") + 1
                    h = int.from_bytes(hdr[27:30], "little") + 1
                    return (int(w), int(h))
                return None
            # JPEG
            if hdr[:2] == b"\xff\xd8":
                fh.seek(2)
                sof_markers = {
                    0xC0, 0xC1, 0xC2, 0xC3,
                    0xC5, 0xC6, 0xC7,
                    0xC9, 0xCA, 0xCB,
                    0xCD, 0xCE, 0xCF,
                }
                while True:
                    b = fh.read(1)
                    if not b:
                        return None
                    if b != b"\xff":
                        continue
                    while b == b"\xff":
                        b = fh.read(1)
                        if not b:
                            return None
                    marker = b[0]
                    if marker in (0xD8, 0xD9, 0xDA):
                        return None
                    if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                        continue
                    len_bytes = fh.read(2)
                    if len(len_bytes) < 2:
                        return None
                    seg_len = struct.unpack(">H", len_bytes)[0]
                    if seg_len < 2:
                        return None
                    if marker in sof_markers:
                        data = fh.read(5)
                        if len(data) < 5:
                            return None
                        h, w = struct.unpack(">HH", data[1:5])
                        return (int(w), int(h))
                    fh.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None
    return None


def validate_media_file(path: Path) -> bool:
    """Verify uploaded file is a readable image or video using cv2 (fail-closed if unavailable)."""
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if cv2 is None:
        return False
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        dims = _probe_image_dimensions(path)
        if dims is None:
            return False
        pw, ph = dims
        if pw <= 0 or ph <= 0 or (pw * ph) > MAX_IMAGE_PIXELS:
            return False
        img = cv2.imread(str(path))
        if img is None or img.size <= 0:
            return False
        h, w = img.shape[:2]
        return (w * h) <= MAX_IMAGE_PIXELS
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fw > 0 and fh > 0 and (fw * fh) > MAX_IMAGE_PIXELS:
            return False
        ok, frame = cap.read()
        if not ok or frame is None or frame.size <= 0:
            return False
        h, w = frame.shape[:2]
        return (w * h) <= MAX_IMAGE_PIXELS
    finally:
        cap.release()


def save_streamed_upload(
    upload_dir: Path, original_name: str, chunks: Iterable[bytes]
) -> Tuple[bool, str, str]:
    """Stream chunks into a temp file inside upload_dir, validate, and atomically publish."""
    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")

    tmp_path: Optional[Path] = None
    try:
        upload_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".upload-", suffix=ext, dir=upload_dir)
        tmp_path = Path(name)
        total = 0
        with os.fdopen(fd, "wb") as fh:
            for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("file_too_large")
                fh.write(chunk)
        if total <= 0 or not validate_media_file(tmp_path):
            return (False, "", "invalid_media")
        rand_name = f"demo_{secrets.token_hex(12)}{ext}"
        os.replace(tmp_path, upload_dir / rand_name)
        tmp_path = None
        _prune_uploads_dir(upload_dir)
        return (True, rand_name, "ok")
    except ValueError as exc:
        return (False, "", str(exc))
    except OSError:
        return (False, "", "write_failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


async def save_async_streamed_upload(upload_dir: Path, original_name: str, chunks) -> Tuple[bool, str, str]:
    """Stream an asynchronous request to a temporary file, validate and atomically publish it."""
    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")
    sem = _get_upload_semaphore()
    async with sem:
        tmp_path: Optional[Path] = None
        try:
            upload_dir.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".upload-", suffix=ext, dir=upload_dir)
            tmp_path = Path(name)
            total = 0
            with os.fdopen(fd, "wb") as fh:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        return (False, "", "file_too_large")
                    # Wait for the write even during cancellation before closing the file.
                    def write_chunk() -> None:
                        fh.write(chunk)

                    task = asyncio.create_task(asyncio.to_thread(write_chunk))
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        await task
                        raise
            if total <= 0 or not await asyncio.to_thread(validate_media_file, tmp_path):
                return (False, "", "invalid_media")
            rand_name = f"demo_{secrets.token_hex(12)}{ext}"
            os.replace(tmp_path, upload_dir / rand_name)
            tmp_path = None
            _prune_uploads_dir(upload_dir)
            return (True, rand_name, "ok")
        except OSError:
            return (False, "", "write_failed")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
