"""Frame sources for offline video files and live camera/directory/URL streams (§4.8)."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _iter_video_file(path: str) -> Iterator[tuple[np.ndarray, float]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0 or fps > 240.0:
        fps = 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_ms <= 0.0 and idx > 0:
                pos_ms = idx * (1000.0 / fps)
            yield frame, pos_ms
            idx += 1
    finally:
        cap.release()


def _iter_frame_dir(dir_path: Path, live_fps: float | None = None) -> Iterator[tuple[np.ndarray, float]]:
    files = sorted(
        p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not files:
        raise RuntimeError(f"No image files found in directory: {dir_path}")
    t0 = time.monotonic()
    period = (1.0 / live_fps) if (live_fps is not None and live_fps > 0) else 0.0
    for i, img_path in enumerate(files):
        if period > 0.0 and i > 0:
            target = t0 + i * period
            now = time.monotonic()
            if target > now:
                time.sleep(target - now)
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        ts_ms = (time.monotonic() - t0) * 1000.0
        yield frame, ts_ms


def _open_camera_capture(idx: int) -> cv2.VideoCapture:
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
    elif sys.platform == "darwin":
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap.release()
        perm_os = "Windows" if sys.platform.startswith("win") else "OS"
        print(
            f"camera {idx} not available; try --live 1 or check {perm_os} camera permission",
            file=sys.stderr,
        )
        raise SystemExit(1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _iter_live_capture(src: int | str) -> Iterator[tuple[np.ndarray, float]]:
    """Read from camera index or URL stream, always yielding the newest frame."""
    if isinstance(src, int):
        cap = _open_camera_capture(src)
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open live capture source: {src}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    lock = threading.Lock()
    latest: dict[str, object] = {"frame": None, "done": False}

    def _reader() -> None:
        while not latest["done"]:
            ok, frame = cap.read()
            if not ok:
                latest["done"] = True
                break
            with lock:
                latest["frame"] = frame

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    t0 = time.monotonic()
    try:
        while True:
            frame = None
            with lock:
                if latest["frame"] is not None:
                    frame = latest["frame"]
                    latest["frame"] = None
                done = bool(latest["done"])
            if frame is not None:
                yield frame, (time.monotonic() - t0) * 1000.0
            elif done:
                break
            else:
                time.sleep(0.002)
    finally:
        latest["done"] = True
        thread.join(timeout=1.0)
        cap.release()


def open_source(
    video: str | None = None,
    live: str | None = None,
    live_fps: float | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Open either an offline video file or a live stream (camera, dir, or URL)."""
    if video is not None and live is not None:
        raise ValueError("Specify either video or live, not both.")
    if video is None and live is None:
        raise ValueError("Must specify either video or live.")

    if video is not None:
        return _iter_video_file(video)

    assert live is not None
    if live.isdigit():
        return _iter_live_capture(int(live))
    if live.startswith(("http://", "https://", "rtsp://")):
        return _iter_live_capture(live)
    p = Path(live)
    if p.is_dir():
        return _iter_frame_dir(p, live_fps=live_fps)
    if os.path.exists(live):
        return _iter_video_file(live)
    raise RuntimeError(f"Unsupported or missing live source: {live}")
