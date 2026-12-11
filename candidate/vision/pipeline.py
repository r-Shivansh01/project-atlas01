"""Core non-blocking frame-processing pipeline (§4.7) emitting §5 records."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from config import REGROUND_INTERVAL_S, WORK_WIDTH
from grounder import GroundingResult, VisionGrounder
from segmenter_tracker import SegmenterTracker


class Pipeline:
    """Combines async VisionGrounder with fast local SegmenterTracker."""

    def __init__(
        self,
        grounder: VisionGrounder,
        work_width: int = WORK_WIDTH,
        reground_interval_s: float = REGROUND_INTERVAL_S,
        debug_grounding: bool = False,
    ) -> None:
        self.grounder = grounder
        self.work_width = max(64, int(work_width))
        self.reground_interval_s = float(reground_interval_s)
        self.debug_grounding = bool(debug_grounding)
        self.tracker = SegmenterTracker()

        self._frame_idx: int = 0
        self._last_description: str | None = None
        self._last_applied_completed_ms: float = -1.0
        self._last_applied_ts_ms: float | None = None
        self._last_grounding_source: str = ""
        self._last_submit_ts_ms: float = -1e9
        self._submitted_once: bool = False
        self._pending_keyframe: np.ndarray | None = None
        self.grounding_calls_made: int = 0
        self.grounding_calls_failed: int = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> dict[str, Any]:
        """Process one BGR frame without blocking on VLM/LLM grounding."""
        t0 = time.perf_counter()

        # Reset if target description changes between calls
        if self._last_description is not None and description != self._last_description:
            self.tracker.reset()
            self._submitted_once = False
            self._last_submit_ts_ms = -1e9
            self._last_applied_ts_ms = None
        self._last_description = description

        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w > self.work_width:
            scale = self.work_width / float(orig_w)
            work_h = max(1, int(round(orig_h * scale)))
            work_bgr = cv2.resize(
                frame_bgr, (self.work_width, work_h), interpolation=cv2.INTER_AREA
            )
            scale_x = orig_w / float(self.work_width)
            scale_y = orig_h / float(work_h)
        else:
            work_bgr = frame_bgr
            scale_x = 1.0
            scale_y = 1.0

        # Non-blocking poll of latest grounding result
        new_bbox: tuple[float, float, float, float] | None = None
        init_frame: np.ndarray | None = None
        latest: GroundingResult | None = self.grounder.latest()
        if latest is not None and latest.completed_at_ms > self._last_applied_completed_ms:
            self._last_applied_completed_ms = latest.completed_at_ms
            self._last_grounding_source = latest.source
            if latest.error is not None:
                self.grounding_calls_failed += 1

            applied = False
            reason = ""
            keyframe = self._pending_keyframe if self._pending_keyframe is not None else work_bgr
            plausible = False
            if latest.found and latest.bbox_norm is not None:
                x0, y0, x1, y1 = latest.bbox_norm
                plausible = (
                    0.0 <= x0 < x1 <= 1.0
                    and 0.0 <= y0 < y1 <= 1.0
                    and (x1 - x0) * (y1 - y0) >= 0.0001
                )

            if latest.error is not None:
                reason = f"error:{latest.error}"
            elif not latest.found:
                reason = "found=false"
                if self.tracker.status == "TRACKING":
                    self.tracker.check_periodic_grounding(
                        keyframe, False, None, scale_x, scale_y
                    )
            elif not plausible:
                reason = "implausible_bbox"
            elif self.tracker.status == "TRACKING":
                reinit = self.tracker.check_periodic_grounding(
                    keyframe, latest.found, latest.bbox_norm, scale_x, scale_y
                )
                self._last_applied_ts_ms = timestamp_ms
                applied = True
                reason = "periodic_reinit" if reinit else "periodic_ok"
            else:
                new_bbox = latest.bbox_norm
                init_frame = keyframe
                self._last_applied_ts_ms = timestamp_ms
                applied = True
                reason = "init_from_grounding"

            if self.debug_grounding:
                print(
                    f"[grounding] frame_ts={latest.frame_ts_ms:.1f} found={latest.found} "
                    f"bbox={latest.bbox_norm} conf={latest.confidence:.2f} "
                    f"err={latest.error} applied={'yes' if applied else 'no'} "
                    f"reason={reason}"
                )

        # Decide whether to submit a new async grounding request (never blocks)
        should_submit = False
        if not self._submitted_once:
            should_submit = True
        elif self.tracker.status == "LOST":
            if (timestamp_ms - self._last_submit_ts_ms) >= 1000.0:
                should_submit = True
        elif self.tracker.status == "TRACKING":
            ref_ts = (
                self._last_applied_ts_ms
                if self._last_applied_ts_ms is not None
                else self._last_submit_ts_ms
            )
            interval_s = (
                min(self.reground_interval_s, 1.0)
                if self.tracker.is_weak
                else self.reground_interval_s
            )
            if (timestamp_ms - ref_ts) >= (interval_s * 1000.0):
                should_submit = True

        if should_submit and not self.grounder.busy():
            if self.grounder.submit(work_bgr, description, timestamp_ms):
                self._submitted_once = True
                self._last_submit_ts_ms = timestamp_ms
                self._pending_keyframe = work_bgr.copy()
                self.grounding_calls_made += 1

        # Fast local tracking step
        use_ref_check = (
            self.tracker.status == "LOST" and self._last_grounding_source == "mock-color"
        )
        step_out = self.tracker.step(
            work_bgr,
            timestamp_ms=timestamp_ms,
            scale_x=scale_x,
            scale_y=scale_y,
            new_grounding_bbox=new_bbox,
            init_frame_bgr=init_frame,
            check_ref_area=use_ref_check,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps_instant = round(1000.0 / max(elapsed_ms, 1e-3), 2)
        vlm_sync_age_ms = (
            round(max(0.0, timestamp_ms - self._last_applied_ts_ms), 2)
            if self._last_applied_ts_ms is not None
            else None
        )

        record: dict[str, Any] = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 3),
            "status": step_out["status"],
            "centroid_px": step_out["centroid_px"],
            "centroid_norm": step_out["centroid_norm"],
            "bbox": step_out["bbox"],
            "orientation_deg": step_out["orientation_deg"],
            "area_px": step_out["area_px"],
            "area_pct": step_out["area_pct"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
            # Extras (§5)
            "obb": step_out["obb"],
            "displacement_px": step_out["displacement_px"],
            "velocity_px_s": step_out["velocity_px_s"],
            "centroid_raw_px": step_out["centroid_raw_px"],
            "latency_ms": round(elapsed_ms, 3),
            "grounding_source": self._last_grounding_source,
            "_mask": self.tracker.last_mask,
        }

        self._frame_idx += 1
        return record
