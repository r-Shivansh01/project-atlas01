"""Local segmentation, morphological mask cleaning, spatial geometry, and tracking."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from config import (
    BACKPROJ_THRESH,
    CONFIRM_FRAMES,
    LOST_AFTER_MISSES,
    MAX_AREA_FRAC,
    MAX_AREA_RATIO_STEP,
    MAX_JUMP_FRAC,
    MIN_AREA_FRAC,
)

# Reusable morphological structuring elements (§4.4)
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_CAMSHIFT_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)


def clean_mask(
    mask: np.ndarray,
    prev_centroid: tuple[float, float] | None = None,
) -> np.ndarray:
    """Clean a binary mask using morphological open/close, CC selection, and hole fill.

    1. MORPH_OPEN with 5x5 ellipse (removes speckle) then MORPH_CLOSE with 7x7 ellipse.
    2. Keep one connected component: largest area, or if prev_centroid is given,
       the component maximising area / (1 + dist / (diag * 0.1)).
    3. Fill internal holes using external contour filling.
    Returns a uint8 0/255 mask.
    """
    if mask is None or mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    binary = np.where(mask > 0, np.uint8(255), np.uint8(0))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLOSE_KERNEL)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary)

    h, w = binary.shape[:2]
    diag = math.hypot(w, h)
    best_label = 1
    best_score = -1.0

    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        if prev_centroid is not None and diag > 0:
            cx, cy = float(centroids[label][0]), float(centroids[label][1])
            dist = math.hypot(cx - prev_centroid[0], cy - prev_centroid[1])
            score = area / (1.0 + dist / (diag * 0.1))
        else:
            score = area
        if score > best_score:
            best_score = score
            best_label = label

    if best_score <= 0:
        return np.zeros_like(binary)

    comp_mask = np.where(labels == best_label, np.uint8(255), np.uint8(0))

    # Fill internal holes by drawing external contours filled
    contours, _ = cv2.findContours(
        comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(comp_mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def mask_geometry(
    mask: np.ndarray,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> dict[str, Any]:
    """Extract exact spatial geometry directly from a binary segmentation mask.

    All pixel coordinates are scaled by (scale_x, scale_y) to report in original frame
    pixels. Orientation angle is in (-90, 90] degrees, measured from the +x image axis
    with positive = clockwise on screen (y points down).
    """
    h, w = mask.shape[:2]
    orig_w = w * scale_x
    orig_h = h * scale_y

    binary = np.where(mask > 0, np.uint8(255), np.uint8(0))
    moments = cv2.moments(binary, binaryImage=True)
    m00 = float(moments["m00"])

    if m00 <= 0.0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "obb": None,
        }

    cx_work = moments["m10"] / m00
    cy_work = moments["m01"] / m00
    cx = cx_work * scale_x
    cy = cy_work * scale_y

    area_px = int(round(m00 * scale_x * scale_y))
    area_pct = round(100.0 * m00 / float(w * h), 4)

    centroid_px = [round(float(cx), 3), round(float(cy), 3)]
    centroid_norm = [
        round(float(cx / orig_w), 6) if orig_w > 0 else 0.0,
        round(float(cy / orig_h), 6) if orig_h > 0 else 0.0,
    ]

    # Principal axis orientation from central moments
    mu20 = moments["mu20"] * (scale_x ** 2)
    mu02 = moments["mu02"] * (scale_y ** 2)
    mu11 = moments["mu11"] * (scale_x * scale_y)
    theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(theta_rad)
    # Normalize strictly to (-90, 90]
    while orientation_deg <= -90.0:
        orientation_deg += 180.0
    while orientation_deg > 90.0:
        orientation_deg -= 180.0

    bx, by, bw, bh = cv2.boundingRect(binary)
    bbox = [
        int(round(bx * scale_x)),
        int(round(by * scale_y)),
        int(round(bw * scale_x)),
        int(round(bh * scale_y)),
    ]

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    obb = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        (rcx, rcy), (rw, rh), rangle = cv2.minAreaRect(largest)
        obb = [
            [round(float(rcx * scale_x), 2), round(float(rcy * scale_y), 2)],
            [round(float(rw * scale_x), 2), round(float(rh * scale_y), 2)],
            round(float(rangle), 2),
        ]

    return {
        "area_px": area_px,
        "area_pct": area_pct,
        "centroid_px": centroid_px,
        "centroid_norm": centroid_norm,
        "bbox": bbox,
        "orientation_deg": round(float(orientation_deg), 3),
        "obb": obb,
    }


def _bbox_iou(a: list[int] | tuple[int, int, int, int], b: list[int] | tuple[int, int, int, int]) -> float:
    """Compute IoU between two [x, y, w, h] boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0 else 0.0


class SegmenterTracker:
    """Fast local segmentation, appearance modeling, propagation, and state machine."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all tracking state and appearance model."""
        self.status: str = "LOST"
        self.hist: np.ndarray | None = None
        self.color_mode: str = "hs"
        self.channels: list[int] = [0, 1]
        self.hist_size: list[int] = [30, 32]
        self.ranges: list[float] = [0, 180, 0, 256]

        self.last_mask: np.ndarray | None = None
        self.last_bbox_work: list[int] | None = None  # [x, y, w, h] in working coords
        self.ref_area_work: float | None = None
        self.last_good_area_work: float | None = None

        # Temporal state in original frame pixels
        self.last_raw_centroid: tuple[float, float] | None = None
        self.ema_centroid: tuple[float, float] | None = None
        self.velocity_px_s: list[float] = [0.0, 0.0]
        self.last_good_ts_ms: float | None = None
        self.last_bbox_orig: list[int] | None = None

        self.miss_count: int = 0
        self.confirm_count: int = 0
        self.consecutive_reground_not_found: int = 0
        self._frame_counter: int = 0

        self.is_weak: bool = False
        self._mil_tracker: Any = None
        self._weak_template_mask: np.ndarray | None = None
        self._ncc_template: np.ndarray | None = None

    def init_from_bbox(
        self,
        work_bgr: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        check_ref_area: bool = False,
    ) -> bool:
        """Initialize GrabCut mask and ratio-histogram appearance model from a normalized bbox."""
        h, w = work_bgr.shape[:2]
        nx0, ny0, nx1, ny1 = bbox_norm

        # Convert to working pixels and expand by 5%
        bw_raw = max(4.0, (nx1 - nx0) * w)
        bh_raw = max(4.0, (ny1 - ny0) * h)
        pad_x = 0.05 * bw_raw
        pad_y = 0.05 * bh_raw

        bx0 = max(0, int(math.floor(nx0 * w - pad_x)))
        by0 = max(0, int(math.floor(ny0 * h - pad_y)))
        bx1 = min(w, int(math.ceil(nx1 * w + pad_x)))
        by1 = min(h, int(math.ceil(ny1 * h + pad_y)))
        bw = max(4, bx1 - bx0)
        bh = max(4, by1 - by0)
        bx1 = min(w, bx0 + bw)
        by1 = min(h, by0 + bh)
        bw = bx1 - bx0
        bh = by1 - by0

        # Crop with 20% margin for fast GrabCut
        mx = max(6, int(round(0.2 * bw)))
        my = max(6, int(round(0.2 * bh)))
        cx0 = max(0, bx0 - mx)
        cy0 = max(0, by0 - my)
        cx1 = min(w, bx1 + mx)
        cy1 = min(h, by1 + my)

        crop = work_bgr[cy0:cy1, cx0:cx1]
        ch, cw = crop.shape[:2]

        rx = bx0 - cx0
        ry = by0 - cy0
        rw = bw
        rh = bh
        # Ensure at least 1px background border for GrabCut rect initialization
        if rx == 0:
            rx = 1
            rw = max(2, rw - 1)
        if ry == 0:
            ry = 1
            rh = max(2, rh - 1)
        if rx + rw >= cw:
            rw = max(2, cw - rx - 1)
        if ry + rh >= ch:
            rh = max(2, ch - ry - 1)

        full_mask = np.zeros((h, w), dtype=np.uint8)
        if cw >= 6 and ch >= 6 and rw >= 2 and rh >= 2:
            gc_mask = np.zeros((ch, cw), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    crop,
                    gc_mask,
                    (rx, ry, rw, rh),
                    bgd_model,
                    fgd_model,
                    3,
                    cv2.GC_INIT_WITH_RECT,
                )
                fg_crop = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                    np.uint8(255),
                    np.uint8(0),
                )
                full_mask[cy0:cy1, cx0:cx1] = fg_crop
            except cv2.error:
                pass

        cleaned = clean_mask(full_mask)
        area = cv2.countNonZero(cleaned)
        if area == 0 or area < 0.10 * (bw * bh):
            # Fallback to inscribed ellipse in the bbox
            cleaned = np.zeros((h, w), dtype=np.uint8)
            center = (bx0 + bw // 2, by0 + bh // 2)
            axes = (max(1, bw // 2), max(1, bh // 2))
            cv2.ellipse(cleaned, center, axes, 0, 0, 360, 255, -1)
            area = cv2.countNonZero(cleaned)

        if check_ref_area and self.ref_area_work is not None:
            if area < self.ref_area_work / 3.0 or area > self.ref_area_work * 3.0:
                return False

        # Build ratio-histogram appearance model (§4.3)
        hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
        s_vals = hsv[:, :, 1][cleaned > 0]
        median_s = float(np.median(s_vals)) if s_vals.size > 0 else 255.0

        if median_s < 40.0:
            self.color_mode = "hsv"
            self.channels = [0, 1, 2]
            self.hist_size = [18, 8, 8]
            self.ranges = [0, 180, 0, 256, 0, 256]
        else:
            self.color_mode = "hs"
            self.channels = [0, 1]
            self.hist_size = [30, 32]
            self.ranges = [0, 180, 0, 256]

        # Background ring around bbox minus dilated foreground mask
        ring_mx = max(8, int(round(0.35 * bw)))
        ring_my = max(8, int(round(0.35 * bh)))
        rx0 = max(0, bx0 - ring_mx)
        ry0 = max(0, by0 - ring_my)
        rx1 = min(w, bx1 + ring_mx)
        ry1 = min(h, by1 + ring_my)
        bg_mask = np.zeros((h, w), dtype=np.uint8)
        bg_mask[ry0:ry1, rx0:rx1] = 255
        dilated_fg = cv2.dilate(cleaned, _DILATE_KERNEL)
        bg_mask[dilated_fg > 0] = 0

        hist_fg = cv2.calcHist([hsv], self.channels, cleaned, self.hist_size, self.ranges)
        fg_sum = float(hist_fg.sum())
        if fg_sum > 0:
            hist_fg = hist_fg / fg_sum

        if cv2.countNonZero(bg_mask) > 0:
            hist_bg = cv2.calcHist([hsv], self.channels, bg_mask, self.hist_size, self.ranges)
            bg_sum = float(hist_bg.sum())
            if bg_sum > 0:
                hist_bg = hist_bg / bg_sum
            ratio = hist_fg / (hist_bg + 1e-4)
        else:
            ratio = hist_fg

        self.hist = cv2.normalize(ratio, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)

        # Detect weak appearance (low saturation, low backproj, or weak ratio-hist signal)
        init_backproj = cv2.calcBackProject([hsv], self.channels, self.hist, self.ranges, 1)
        init_bp_score = (
            float(np.mean(init_backproj[cleaned > 0])) / 255.0 if area > 0 else 0.0
        )
        ratio_peak = float(np.max(ratio)) if ratio.size > 0 else 0.0
        self.is_weak = bool(
            median_s < 40.0
            or init_bp_score < 0.25
            or fg_sum <= 0.0
            or ratio_peak < 1.5
        )

        self.last_mask = cleaned
        bx, by, b_w, b_h = cv2.boundingRect(cleaned)
        self.last_bbox_work = [bx, by, b_w, b_h]
        self.ref_area_work = float(area)
        self.last_good_area_work = float(area)

        if self.is_weak:
            self._weak_template_mask = cleaned[by : by + b_h, bx : bx + b_w].copy()
            self._ncc_template = work_bgr[by : by + b_h, bx : bx + b_w].copy()
            self._mil_tracker = None
            if hasattr(cv2, "TrackerMIL_create"):
                try:
                    tracker = cv2.TrackerMIL_create()
                    tracker.init(work_bgr, (int(bx), int(by), int(b_w), int(b_h)))
                    self._mil_tracker = tracker
                except cv2.error:
                    self._mil_tracker = None
        else:
            self._mil_tracker = None
            self._weak_template_mask = None
            self._ncc_template = None

        # Reset velocity/teleport anchor when re-initializing from grounding
        geom = mask_geometry(cleaned, scale_x=scale_x, scale_y=scale_y)
        if geom["centroid_px"] is not None:
            c = (float(geom["centroid_px"][0]), float(geom["centroid_px"][1]))
            self.last_raw_centroid = c
            self.ema_centroid = c
            self.velocity_px_s = [0.0, 0.0]
            self.last_bbox_orig = geom["bbox"]
        return True

    def check_periodic_grounding(
        self,
        work_bgr: np.ndarray,
        found: bool,
        bbox_norm: tuple[float, float, float, float] | None,
        scale_x: float,
        scale_y: float,
    ) -> bool:
        """Handle periodic re-grounding while TRACKING (§4.6).

        Returns True if tracker re-initialized or forced LOST.
        """
        if self.status != "TRACKING":
            self.consecutive_reground_not_found = 0
            return False

        if not found or bbox_norm is None:
            self.consecutive_reground_not_found += 1
            if self.consecutive_reground_not_found >= 2:
                self._enter_lost()
                return True
            return False

        self.consecutive_reground_not_found = 0
        if self.is_weak:
            self.init_from_bbox(work_bgr, bbox_norm, scale_x=scale_x, scale_y=scale_y)
            return True
        if self.last_bbox_work is not None:
            h, w = work_bgr.shape[:2]
            x0, y0, x1, y1 = bbox_norm
            g_box = [
                int(round(x0 * w)),
                int(round(y0 * h)),
                max(1, int(round((x1 - x0) * w))),
                max(1, int(round((y1 - y0) * h))),
            ]
            if _bbox_iou(g_box, self.last_bbox_work) < 0.2:
                self.init_from_bbox(work_bgr, bbox_norm, scale_x=scale_x, scale_y=scale_y)
                return True
        return False

    def _enter_lost(self) -> None:
        self.status = "LOST"
        self.miss_count = 0
        self.confirm_count = 0
        self.last_raw_centroid = None
        self.ema_centroid = None
        self.velocity_px_s = [0.0, 0.0]
        self.last_good_ts_ms = None
        self.last_good_area_work = None
        self.is_weak = False
        self._mil_tracker = None
        self._weak_template_mask = None
        self._ncc_template = None

    def _predict_centroid_orig(self, dt_s: float) -> tuple[float, float] | None:
        if self.last_raw_centroid is None:
            return None
        return (
            self.last_raw_centroid[0] + self.velocity_px_s[0] * dt_s,
            self.last_raw_centroid[1] + self.velocity_px_s[1] * dt_s,
        )

    def _propagate(
        self,
        work_bgr: np.ndarray,
        hsv: np.ndarray,
        backproj: np.ndarray,
        timestamp_ms: float,
        scale_x: float,
        scale_y: float,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Run one CamShift + back-projection propagation step and validate gates."""
        if self.is_weak:
            return self._propagate_weak(
                work_bgr, hsv, backproj, timestamp_ms, scale_x, scale_y
            )
        if self.last_bbox_work is None or self.hist is None:
            return False, None

        h, w = work_bgr.shape[:2]
        orig_w = w * scale_x
        orig_h = h * scale_y
        orig_diag = math.hypot(orig_w, orig_h)

        dt_s = 0.0
        if self.last_good_ts_ms is not None and timestamp_ms > self.last_good_ts_ms:
            dt_s = (timestamp_ms - self.last_good_ts_ms) / 1000.0

        pred_orig = self._predict_centroid_orig(dt_s)
        pred_work: tuple[float, float] | None = None
        if pred_orig is not None:
            pred_work = (pred_orig[0] / scale_x, pred_orig[1] / scale_y)

        # Build search window = last bbox shifted by velocity prediction + 50%
        bx, by, bw, bh = self.last_bbox_work
        if pred_work is not None:
            cx_win, cy_win = pred_work
        else:
            cx_win = bx + bw * 0.5
            cy_win = by + bh * 0.5

        win_scale = 2.2 if self.last_good_ts_ms is None else 1.5
        win_w = max(24, int(round(bw * win_scale)))
        win_h = max(24, int(round(bh * win_scale)))
        wx0 = max(0, min(w - 1, int(round(cx_win - win_w * 0.5))))
        wy0 = max(0, min(h - 1, int(round(cy_win - win_h * 0.5))))
        wx1 = min(w, wx0 + win_w)
        wy1 = min(h, wy0 + win_h)
        search_win = (wx0, wy0, max(1, wx1 - wx0), max(1, wy1 - wy0))

        rot_rect, new_win = cv2.CamShift(backproj, search_win, _CAMSHIFT_CRIT)

        roi_mask = np.zeros((h, w), dtype=np.uint8)
        (_, _), (rw, rh), rangle = rot_rect
        if rw > 1.0 and rh > 1.0:
            dilated_rect = (rot_rect[0], (rw * 1.35, rh * 1.35), rangle)
            pts = np.round(cv2.boxPoints(dilated_rect)).astype(np.int32)
            cv2.fillPoly(roi_mask, [pts], 255)
        else:
            nx, ny, nw, nh = new_win
            if nw > 0 and nh > 0:
                roi_mask[ny : ny + nh, nx : nx + nw] = 255
            else:
                roi_mask[wy0:wy1, wx0:wx1] = 255

        raw_cand = np.where(
            (backproj > BACKPROJ_THRESH) & (roi_mask > 0), np.uint8(255), np.uint8(0)
        )
        cleaned = clean_mask(raw_cand, prev_centroid=pred_work)
        area_work = float(cv2.countNonZero(cleaned))

        if area_work <= 0.0:
            return False, None

        frame_area_work = float(w * h)
        if not (MIN_AREA_FRAC * frame_area_work <= area_work <= MAX_AREA_FRAC * frame_area_work):
            return False, None

        if self.last_good_area_work is not None and self.last_good_area_work > 0:
            ratio = area_work / self.last_good_area_work
            if ratio > MAX_AREA_RATIO_STEP or ratio < (1.0 / MAX_AREA_RATIO_STEP):
                return False, None

        score = float(np.mean(backproj[cleaned > 0])) / 255.0
        if score < 0.25:
            return False, None

        geom = mask_geometry(cleaned, scale_x=scale_x, scale_y=scale_y)
        if geom["centroid_px"] is None:
            return False, None

        raw_cx, raw_cy = float(geom["centroid_px"][0]), float(geom["centroid_px"][1])
        if pred_orig is not None and orig_diag > 0:
            jump = math.hypot(raw_cx - pred_orig[0], raw_cy - pred_orig[1])
            if jump > MAX_JUMP_FRAC * orig_diag:
                return False, None

        return self._finalize_good_step(
            cleaned=cleaned,
            area_work=area_work,
            geom=geom,
            hsv=hsv,
            raw_cx=raw_cx,
            raw_cy=raw_cy,
            dt_s=dt_s,
            orig_w=orig_w,
            orig_h=orig_h,
            timestamp_ms=timestamp_ms,
            update_hist=True,
        )

    def _finalize_good_step(
        self,
        cleaned: np.ndarray,
        area_work: float,
        geom: dict[str, Any],
        hsv: np.ndarray,
        raw_cx: float,
        raw_cy: float,
        dt_s: float,
        orig_w: float,
        orig_h: float,
        timestamp_ms: float,
        update_hist: bool,
    ) -> tuple[bool, dict[str, Any]]:
        """Update model, mask, bbox, and kinematics for a validated propagation step."""
        if update_hist and self.hist is not None:
            hist_new = cv2.calcHist([hsv], self.channels, cleaned, self.hist_size, self.ranges)
            hist_new = cv2.normalize(hist_new, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)
            self.hist = cv2.normalize(
                0.9 * self.hist + 0.1 * hist_new, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.float32)

        self.last_mask = cleaned
        nbx, nby, nbw, nbh = cv2.boundingRect(cleaned)
        self.last_bbox_work = [nbx, nby, nbw, nbh]
        self.last_good_area_work = area_work

        if self.last_raw_centroid is not None:
            disp = math.hypot(
                raw_cx - self.last_raw_centroid[0], raw_cy - self.last_raw_centroid[1]
            )
            if dt_s > 1e-4:
                vx_inst = (raw_cx - self.last_raw_centroid[0]) / dt_s
                vy_inst = (raw_cy - self.last_raw_centroid[1]) / dt_s
                self.velocity_px_s = [
                    0.5 * vx_inst + 0.5 * self.velocity_px_s[0],
                    0.5 * vy_inst + 0.5 * self.velocity_px_s[1],
                ]
        else:
            disp = 0.0

        if self.ema_centroid is not None:
            ema_cx = 0.6 * raw_cx + 0.4 * self.ema_centroid[0]
            ema_cy = 0.6 * raw_cy + 0.4 * self.ema_centroid[1]
        else:
            ema_cx, ema_cy = raw_cx, raw_cy

        self.last_raw_centroid = (raw_cx, raw_cy)
        self.ema_centroid = (ema_cx, ema_cy)
        self.last_good_ts_ms = timestamp_ms
        self.last_bbox_orig = geom["bbox"]

        geom["centroid_raw_px"] = [round(raw_cx, 3), round(raw_cy, 3)]
        geom["centroid_px"] = [round(ema_cx, 3), round(ema_cy, 3)]
        geom["centroid_norm"] = [
            round(ema_cx / orig_w, 6) if orig_w > 0 else 0.0,
            round(ema_cy / orig_h, 6) if orig_h > 0 else 0.0,
        ]
        geom["displacement_px"] = round(disp, 3)
        geom["velocity_px_s"] = [
            round(self.velocity_px_s[0], 2),
            round(self.velocity_px_s[1], 2),
        ]
        return True, geom

    def _propagate_weak(
        self,
        work_bgr: np.ndarray,
        hsv: np.ndarray,
        backproj: np.ndarray,
        timestamp_ms: float,
        scale_x: float,
        scale_y: float,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Propagate weak-appearance track via TrackerMIL (or NCC fallback) without GrabCut."""
        if self.last_bbox_work is None or self._weak_template_mask is None:
            return False, None

        h, w = work_bgr.shape[:2]
        orig_w = w * scale_x
        orig_h = h * scale_y
        orig_diag = math.hypot(orig_w, orig_h)

        dt_s = 0.0
        if self.last_good_ts_ms is not None and timestamp_ms > self.last_good_ts_ms:
            dt_s = (timestamp_ms - self.last_good_ts_ms) / 1000.0

        pred_orig = self._predict_centroid_orig(dt_s)
        pred_work: tuple[float, float] | None = None
        if pred_orig is not None:
            pred_work = (pred_orig[0] / scale_x, pred_orig[1] / scale_y)

        nbx, nby, nbw, nbh = self.last_bbox_work
        if self._mil_tracker is not None:
            try:
                ok, box = self._mil_tracker.update(work_bgr)
            except cv2.error:
                ok, box = False, (0, 0, 0, 0)
            if not ok:
                return False, None
            nbx, nby, nbw, nbh = (
                int(round(box[0])),
                int(round(box[1])),
                int(round(box[2])),
                int(round(box[3])),
            )
        elif self._ncc_template is not None and self._ncc_template.size > 0:
            th, tw = self._ncc_template.shape[:2]
            bx, by, bw, bh = self.last_bbox_work
            cx_win = pred_work[0] if pred_work is not None else bx + bw * 0.5
            cy_win = pred_work[1] if pred_work is not None else by + bh * 0.5
            win_w = max(tw + 8, int(round(bw * 1.8)))
            win_h = max(th + 8, int(round(bh * 1.8)))
            wx0 = max(0, int(round(cx_win - win_w * 0.5)))
            wy0 = max(0, int(round(cy_win - win_h * 0.5)))
            wx1 = min(w, wx0 + win_w)
            wy1 = min(h, wy0 + win_h)
            roi = work_bgr[wy0:wy1, wx0:wx1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                return False, None
            res = cv2.matchTemplate(roi, self._ncc_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.2:
                return False, None
            nbx = wx0 + int(max_loc[0])
            nby = wy0 + int(max_loc[1])
            nbw, nbh = tw, th
        else:
            return False, None

        # Clamp box to frame bounds
        nbx = max(0, min(w - 2, nbx))
        nby = max(0, min(h - 2, nby))
        nbw = max(2, min(w - nbx, nbw))
        nbh = max(2, min(h - nby, nbh))

        # Shift/scale last cleaned mask into the tracked box and run clean_mask
        scaled_mask = cv2.resize(
            self._weak_template_mask, (nbw, nbh), interpolation=cv2.INTER_NEAREST
        )
        raw_cand = np.zeros((h, w), dtype=np.uint8)
        raw_cand[nby : nby + nbh, nbx : nbx + nbw] = scaled_mask
        cleaned = clean_mask(raw_cand, prev_centroid=pred_work)
        area_work = float(cv2.countNonZero(cleaned))

        if area_work <= 0.0:
            return False, None

        frame_area_work = float(w * h)
        if not (MIN_AREA_FRAC * frame_area_work <= area_work <= MAX_AREA_FRAC * frame_area_work):
            return False, None

        if self.last_good_area_work is not None and self.last_good_area_work > 0:
            ratio = area_work / self.last_good_area_work
            if ratio > MAX_AREA_RATIO_STEP or ratio < (1.0 / MAX_AREA_RATIO_STEP):
                return False, None

        iou = _bbox_iou([nbx, nby, nbw, nbh], self.last_bbox_work)
        if iou < 0.5:
            score = float(np.mean(backproj[cleaned > 0])) / 255.0
            if score < 0.10:
                return False, None

        geom = mask_geometry(cleaned, scale_x=scale_x, scale_y=scale_y)
        if geom["centroid_px"] is None:
            return False, None

        raw_cx, raw_cy = float(geom["centroid_px"][0]), float(geom["centroid_px"][1])
        if pred_orig is not None and orig_diag > 0:
            jump = math.hypot(raw_cx - pred_orig[0], raw_cy - pred_orig[1])
            if jump > MAX_JUMP_FRAC * orig_diag:
                return False, None

        return self._finalize_good_step(
            cleaned=cleaned,
            area_work=area_work,
            geom=geom,
            hsv=hsv,
            raw_cx=raw_cx,
            raw_cy=raw_cy,
            dt_s=dt_s,
            orig_w=orig_w,
            orig_h=orig_h,
            timestamp_ms=timestamp_ms,
            update_hist=False,
        )

    def _global_search(
        self,
        work_bgr: np.ndarray,
        backproj: np.ndarray,
        scale_x: float,
        scale_y: float,
    ) -> list[int] | None:
        """Search whole frame for a component matching reference area and high score."""
        if self.hist is None or self.ref_area_work is None:
            return None

        h, w = work_bgr.shape[:2]
        frame_area = float(w * h)
        thresh = np.where(backproj > BACKPROJ_THRESH, np.uint8(255), np.uint8(0))
        opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, _OPEN_KERNEL)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLOSE_KERNEL)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        if num_labels <= 1:
            return None

        best_bbox = None
        best_rank = -1.0
        for label in range(1, num_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if not (MIN_AREA_FRAC * frame_area <= area <= MAX_AREA_FRAC * frame_area):
                continue
            if area < self.ref_area_work / 3.0 or area > self.ref_area_work * 3.0:
                continue
            comp_mask = labels == label
            score = float(np.mean(backproj[comp_mask])) / 255.0
            if score < 0.25:
                continue
            area_ratio = min(area, self.ref_area_work) / max(area, self.ref_area_work)
            rank = score * area_ratio
            if rank > best_rank:
                best_rank = rank
                bx = int(stats[label, cv2.CC_STAT_LEFT])
                by = int(stats[label, cv2.CC_STAT_TOP])
                bw = int(stats[label, cv2.CC_STAT_WIDTH])
                bh = int(stats[label, cv2.CC_STAT_HEIGHT])
                best_bbox = [bx, by, bw, bh]

        return best_bbox

    def step(
        self,
        work_bgr: np.ndarray,
        timestamp_ms: float,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        new_grounding_bbox: tuple[float, float, float, float] | None = None,
        init_frame_bgr: np.ndarray | None = None,
        check_ref_area: bool | None = None,
    ) -> dict[str, Any]:
        """Advance tracking by one frame and return spatial metrics + status."""
        self._frame_counter += 1

        just_grounded = False
        if new_grounding_bbox is not None:
            src_frame = init_frame_bgr if init_frame_bgr is not None else work_bgr
            do_ref_check = (self.status == "LOST") if check_ref_area is None else check_ref_area
            ok_init = self.init_from_bbox(
                src_frame,
                new_grounding_bbox,
                scale_x=scale_x,
                scale_y=scale_y,
                check_ref_area=do_ref_check,
            )
            if ok_init:
                just_grounded = True
                if self.status in ("LOST", "REACQUIRING"):
                    self.status = "REACQUIRING"
                    self.confirm_count = 0
                    self.miss_count = 0

        if self.hist is None:
            return self._empty_result()

        hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], self.channels, self.hist, self.ranges, 1)

        if self.status == "LOST":
            # Global search every 3rd frame when LOST
            if self._frame_counter % 3 == 0:
                cand_box = self._global_search(work_bgr, backproj, scale_x, scale_y)
                if cand_box is not None:
                    self.last_bbox_work = cand_box
                    self.status = "REACQUIRING"
                    self.confirm_count = 0
                    self.miss_count = 0
                else:
                    return self._empty_result()
            else:
                return self._empty_result()

        good, geom = self._propagate(work_bgr, hsv, backproj, timestamp_ms, scale_x, scale_y)

        if self.status == "REACQUIRING":
            if good and geom is not None:
                self.confirm_count += 1
                self.miss_count = 0
                if self.confirm_count >= CONFIRM_FRAMES:
                    self.status = "TRACKING"
                geom["status"] = self.status
                return geom
            if just_grounded and self.last_mask is not None:
                init_geom = mask_geometry(self.last_mask, scale_x=scale_x, scale_y=scale_y)
                init_geom["status"] = "REACQUIRING"
                init_geom["displacement_px"] = 0.0
                init_geom["velocity_px_s"] = [0.0, 0.0]
                init_geom["centroid_raw_px"] = init_geom["centroid_px"]
                return init_geom
            self.miss_count += 1
            if self.miss_count >= LOST_AFTER_MISSES:
                self._enter_lost()
            return self._empty_result()

        # TRACKING
        if good and geom is not None:
            self.miss_count = 0
            geom["status"] = "TRACKING"
            return geom
        else:
            self.miss_count += 1
            if self.miss_count >= LOST_AFTER_MISSES:
                self._enter_lost()
            return self._empty_result()

    def _empty_result(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
            "obb": None,
            "displacement_px": 0.0,
            "velocity_px_s": [0.0, 0.0],
            "centroid_raw_px": None,
        }
