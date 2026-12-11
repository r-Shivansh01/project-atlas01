"""Asynchronous plain-English visual grounder with OpenAI, Gemini, and mock providers."""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import MIN_AREA_FRAC, load_env

GROUNDING_PROMPT = """You are a precise visual grounding system. Find the single object that best matches this description:
"<DESCRIPTION>"
Respond with ONLY a JSON object, no markdown, no extra text:
{"found": true|false, "bbox": [x0, y0, x1, y1], "confidence": 0.0-1.0, "label": "<short name>"}
bbox uses normalized image coordinates in [0, 1]: x0,y0 = top-left, x1,y1 = bottom-right, x to the right, y downward.
The box must tightly enclose only the described object. If the object is not clearly visible, return {"found": false}.
Never guess a location for an object that is not visible."""

# HSV ranges for mock-color grounding: (lower_hsv, upper_hsv) pairs
_COLOR_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 70, 50), (10, 255, 255)), ((170, 70, 50), (180, 255, 255))],
    "orange": [((11, 80, 60), (24, 255, 255))],
    "yellow": [((25, 70, 60), (35, 255, 255))],
    "green": [((36, 50, 40), (85, 255, 255))],
    "blue": [((95, 60, 40), (130, 255, 255))],
    "purple": [((131, 50, 40), (155, 255, 255))],
    "pink": [((156, 40, 80), (169, 255, 255))],
    "white": [((0, 0, 200), (180, 35, 255))],
    "black": [((0, 0, 0), (180, 255, 45))],
    "gray": [((0, 0, 46), (180, 45, 199))],
    "grey": [((0, 0, 46), (180, 45, 199))],
    "silver": [((0, 0, 100), (180, 40, 220))],
}


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    label: str = ""
    frame_ts_ms: float = 0.0
    completed_at_ms: float = 0.0
    source: str = ""
    error: str | None = None


def parse_grounding_text(
    text: str,
    source: str = "",
    frame_ts_ms: float = 0.0,
    completed_at_ms: float = 0.0,
) -> GroundingResult:
    """Parse VLM/LLM grounding text into a validated GroundingResult."""
    if not isinstance(text, str) or not text.strip():
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    start_idx = cleaned.find("{")
    if start_idx == -1:
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    try:
        data, _ = json.JSONDecoder().raw_decode(cleaned, start_idx)
    except json.JSONDecodeError:
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    if not isinstance(data, dict):
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    if data.get("found") is False:
        return GroundingResult(
            found=False,
            confidence=float(data.get("confidence", 0.0) or 0.0),
            label=str(data.get("label", "")),
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error=None,
        )

    raw_box = None
    is_box_2d = False
    if "bbox" in data and data["bbox"] is not None:
        raw_box = data["bbox"]
    elif "box" in data and data["box"] is not None:
        raw_box = data["box"]
    elif "box_2d" in data and data["box_2d"] is not None:
        raw_box = data["box_2d"]
        is_box_2d = True

    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    try:
        coords = [float(v) for v in raw_box]
    except (TypeError, ValueError):
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    if any(v > 1.5 for v in coords):
        coords = [v / 1000.0 for v in coords]

    if is_box_2d:
        # Gemini native box_2d is [ymin, xmin, ymax, xmax]
        ymin, xmin, ymax, xmax = coords
        x0, y0, x1, y1 = xmin, ymin, xmax, ymax
    else:
        x0, y0, x1, y1 = coords

    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))

    if x0 >= x1 or y0 >= y1 or (x1 - x0) * (y1 - y0) < 0.0001:
        return GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_at_ms,
            source=source,
            error="parse",
        )

    conf_raw = data.get("confidence", 1.0)
    try:
        confidence = max(0.0, min(1.0, float(conf_raw)))
    except (TypeError, ValueError):
        confidence = 1.0

    label = str(data.get("label", ""))
    return GroundingResult(
        found=True,
        bbox_norm=(x0, y0, x1, y1),
        confidence=confidence,
        label=label,
        frame_ts_ms=frame_ts_ms,
        completed_at_ms=completed_at_ms,
        source=source,
        error=None,
    )


def _encode_jpeg_b64(frame_bgr: np.ndarray, max_side: int = 768) -> str:
    """Resize frame so longest side <= max_side and return base64-encoded JPEG."""
    h, w = frame_bgr.shape[:2]
    long_side = max(h, w)
    if long_side > max_side:
        scale = max_side / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = frame_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class VisionGrounder:
    """Asynchronous visual grounding client with OpenAI, Gemini, and offline mock modes."""

    def __init__(
        self,
        provider: str = "auto",
        mock: str | None = None,
        mock_delay_ms: int = 400,
    ) -> None:
        load_env()
        self.mock_delay_ms = max(0, int(mock_delay_ms))
        self._mock_file: Path | None = None

        if mock is not None:
            if mock == "color":
                self.mode = "mock-color"
            else:
                self.mode = "mock-file"
                self._mock_file = Path(mock)
        else:
            api_key = os.environ.get("VISION_API_KEY", "").strip()
            env_provider = os.environ.get("VISION_PROVIDER", "").strip().lower()
            api_url = os.environ.get("VISION_API_URL", "").strip()

            chosen = provider.lower() if provider else "auto"
            if chosen == "auto":
                if env_provider in ("openai", "gemini"):
                    chosen = env_provider
                elif "generativelanguage.googleapis.com" in api_url:
                    chosen = "gemini"
                else:
                    chosen = "openai"

            if not api_key:
                print(
                    "[VisionGrounder] WARNING: VISION_API_KEY not set; falling back to mock-color mode.",
                    file=sys.stderr,
                )
                self.mode = "mock-color"
            else:
                self.mode = chosen

        self._api_url = os.environ.get("VISION_API_URL", "").strip()
        self._api_key = os.environ.get("VISION_API_KEY", "").strip()
        self._model = os.environ.get("VISION_MODEL", "").strip()

        self._queue: queue.Queue[tuple[np.ndarray, str, float] | None] = queue.Queue(
            maxsize=1
        )
        self._lock = threading.Lock()
        self._latest_result: GroundingResult | None = None
        self._in_flight = False
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def submit(self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float) -> bool:
        """Submit a frame for background grounding. Non-blocking; returns False if busy."""
        if self._closed or self.busy():
            return False
        try:
            self._queue.put_nowait((frame_bgr.copy(), description, float(frame_ts_ms)))
            return True
        except queue.Full:
            return False

    def latest(self) -> GroundingResult | None:
        """Return the newest completed GroundingResult without blocking."""
        with self._lock:
            return self._latest_result

    def busy(self) -> bool:
        """Return True if a grounding request is queued or in flight."""
        with self._lock:
            in_flight = self._in_flight
        return in_flight or not self._queue.empty()

    def close(self) -> None:
        """Stop the background worker thread cleanly."""
        self._closed = True
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

    def _worker_loop(self) -> None:
        while not self._closed:
            item = self._queue.get()
            if item is None:
                break
            frame_bgr, description, frame_ts_ms = item
            with self._lock:
                self._in_flight = True
            try:
                result = self._run_grounding(frame_bgr, description, frame_ts_ms)
            except Exception as exc:
                result = GroundingResult(
                    found=False,
                    frame_ts_ms=frame_ts_ms,
                    completed_at_ms=time.time() * 1000.0,
                    source=self.mode,
                    error=str(exc),
                )
            finally:
                with self._lock:
                    self._latest_result = result
                    self._in_flight = False

    def _run_grounding(
        self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float
    ) -> GroundingResult:
        if self.mode == "mock-color":
            return self._ground_mock_color(frame_bgr, description, frame_ts_ms)
        if self.mode == "mock-file":
            return self._ground_mock_file(frame_ts_ms)
        if self.mode == "gemini":
            return self._ground_gemini(frame_bgr, description, frame_ts_ms)
        return self._ground_openai(frame_bgr, description, frame_ts_ms)

    def _ground_mock_color(
        self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float
    ) -> GroundingResult:
        if self.mock_delay_ms > 0:
            time.sleep(self.mock_delay_ms / 1000.0)
        completed_ms = time.time() * 1000.0

        words = re.findall(r"[a-z]+", description.lower())
        matched_color = None
        for word in words:
            if word in _COLOR_HSV_RANGES:
                matched_color = word
                break

        if matched_color is None:
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="mock-color",
                error=None,
            )

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        for lower, upper in _COLOR_HSV_RANGES[matched_color]:
            part = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
            mask = cv2.bitwise_or(mask, part)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="mock-color",
            )

        h, w = frame_bgr.shape[:2]
        min_area = MIN_AREA_FRAC * (w * h)
        best_label = -1
        best_area = 0
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= min_area and area > best_area:
                best_area = area
                best_label = label

        if best_label == -1:
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="mock-color",
            )

        bx = int(stats[best_label, cv2.CC_STAT_LEFT])
        by = int(stats[best_label, cv2.CC_STAT_TOP])
        bw = int(stats[best_label, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_label, cv2.CC_STAT_HEIGHT])
        bbox_norm = (
            max(0.0, bx / float(w)),
            max(0.0, by / float(h)),
            min(1.0, (bx + bw) / float(w)),
            min(1.0, (by + bh) / float(h)),
        )
        return GroundingResult(
            found=True,
            bbox_norm=bbox_norm,
            confidence=0.9,
            label=f"{matched_color} object",
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_ms,
            source="mock-color",
        )

    def _ground_mock_file(self, frame_ts_ms: float) -> GroundingResult:
        if self.mock_delay_ms > 0:
            time.sleep(self.mock_delay_ms / 1000.0)
        completed_ms = time.time() * 1000.0
        if self._mock_file is None or not self._mock_file.is_file():
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="mock-file",
                error=f"mock file not found: {self._mock_file}",
            )
        text = self._mock_file.read_text(encoding="utf-8")
        return parse_grounding_text(
            text,
            source="mock-file",
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_ms,
        )

    def _post_json_with_retry(
        self,
        url: str,
        payload: dict,
        headers: dict[str, str],
        frame_ts_ms: float,
        source: str,
    ) -> tuple[dict | None, GroundingResult | None]:
        """POST JSON with up to 3 retries on HTTP 429/503 using exponential backoff."""
        data = json.dumps(payload).encode("utf-8")
        backoffs = (1.0, 2.0, 4.0)
        max_attempts = len(backoffs) + 1  # 1 initial + up to 3 retries

        for attempt in range(max_attempts):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    return json.loads(resp.read().decode("utf-8")), None
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    body = str(exc.reason)[:200]

                if status in (429, 503) and attempt < len(backoffs) and not self._closed:
                    delay = backoffs[attempt]
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if retry_after:
                        try:
                            delay = max(0.0, float(retry_after.strip()))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    continue

                return None, GroundingResult(
                    found=False,
                    frame_ts_ms=frame_ts_ms,
                    completed_at_ms=time.time() * 1000.0,
                    source=source,
                    error=f"HTTP {status}: {body}",
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                return None, GroundingResult(
                    found=False,
                    frame_ts_ms=frame_ts_ms,
                    completed_at_ms=time.time() * 1000.0,
                    source=source,
                    error=str(exc)[:200],
                )

        return None, GroundingResult(
            found=False,
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=time.time() * 1000.0,
            source=source,
            error="HTTP retry exhausted",
        )

    def _ground_openai(
        self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float
    ) -> GroundingResult:
        url = self._api_url or "https://api.openai.com/v1/chat/completions"
        if not url.rstrip("/").endswith("/chat/completions"):
            url = url.rstrip("/") + "/chat/completions"
        model = self._model or "gpt-4o-mini"
        prompt = GROUNDING_PROMPT.replace("<DESCRIPTION>", description)
        b64 = _encode_jpeg_b64(frame_bgr, max_side=768)

        payload = {
            "model": model,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        raw, err_res = self._post_json_with_retry(url, payload, headers, frame_ts_ms, "openai")
        if err_res is not None:
            return err_res

        completed_ms = time.time() * 1000.0
        try:
            text = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="openai",
                error="unexpected response schema",
            )
        return parse_grounding_text(
            text,
            source="openai",
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_ms,
        )

    def _ground_gemini(
        self, frame_bgr: np.ndarray, description: str, frame_ts_ms: float
    ) -> GroundingResult:
        base = self._api_url or "https://generativelanguage.googleapis.com/v1beta"
        model = self._model or "gemini-2.0-flash"
        if ":generateContent" in base:
            url = base
        else:
            url = f"{base.rstrip('/')}/models/{model}:generateContent"

        prompt = GROUNDING_PROMPT.replace("<DESCRIPTION>", description)
        b64 = _encode_jpeg_b64(frame_bgr, max_side=768)

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        raw, err_res = self._post_json_with_retry(url, payload, headers, frame_ts_ms, "gemini")
        if err_res is not None:
            return err_res

        completed_ms = time.time() * 1000.0
        try:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            return GroundingResult(
                found=False,
                frame_ts_ms=frame_ts_ms,
                completed_at_ms=completed_ms,
                source="gemini",
                error="unexpected response schema",
            )
        return parse_grounding_text(
            text,
            source="gemini",
            frame_ts_ms=frame_ts_ms,
            completed_at_ms=completed_ms,
        )
