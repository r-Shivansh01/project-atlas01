"""Visual overlay rendering for annotated video and live preview (§4.9)."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

_STATUS_COLORS = {
    "TRACKING": (40, 200, 60),      # Green
    "REACQUIRING": (0, 200, 240),   # Yellow
    "LOST": (40, 40, 220),          # Red
}


def draw_overlay(
    frame_bgr: np.ndarray,
    record: dict[str, Any],
    description: str,
) -> np.ndarray:
    """Draw mask fill, contour, bbox, OBB, centroid, orientation arrow, status, and FPS."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    status = str(record.get("status", "LOST"))
    badge_color = _STATUS_COLORS.get(status, (180, 180, 180))

    mask = record.get("_mask")
    if status != "LOST" and mask is not None and record.get("area_px", 0) > 0:
        if mask.shape[:2] != (h, w):
            full_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            full_mask = mask

        fg = full_mask > 0
        if np.any(fg):
            fill_color = np.array([0, 200, 80], dtype=np.float32)
            vis_fg = vis[fg].astype(np.float32)
            vis[fg] = np.clip(0.6 * vis_fg + 0.4 * fill_color, 0, 255).astype(np.uint8)

            contours, _ = cv2.findContours(
                np.where(fg, np.uint8(255), np.uint8(0)),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if contours:
                cv2.drawContours(vis, contours, -1, (0, 255, 120), 2)

    bbox = record.get("bbox")
    if bbox is not None:
        bx, by, bw, bh = [int(v) for v in bbox]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)

    obb = record.get("obb")
    if obb is not None:
        (rcx, rcy), (rw, rh), rangle = obb
        pts = np.round(cv2.boxPoints(((rcx, rcy), (rw, rh), rangle))).astype(np.int32)
        cv2.polylines(vis, [pts], True, (255, 120, 220), 2)

    centroid = record.get("centroid_px")
    area_px = int(record.get("area_px") or 0)
    angle_deg = record.get("orientation_deg")
    if centroid is not None:
        cx = int(round(centroid[0]))
        cy = int(round(centroid[1]))
        # Crosshair
        cv2.line(vis, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 2)
        cv2.line(vis, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 2)
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

        # Principal-axis arrow (length proportional to sqrt(area))
        if angle_deg is not None and area_px > 0:
            length = max(24.0, 0.85 * math.sqrt(float(area_px)))
            rad = math.radians(float(angle_deg))
            ex = int(round(cx + length * math.cos(rad)))
            ey = int(round(cy + length * math.sin(rad)))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    # Status badge
    cv2.rectangle(vis, (10, 10), (175, 42), badge_color, -1)
    cv2.putText(
        vis,
        status,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0) if status == "REACQUIRING" else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # FPS and VLM sync age
    fps_val = record.get("fps_instant", 0.0)
    sync_age = record.get("vlm_sync_age_ms")
    sync_str = f"{int(round(sync_age))}ms" if sync_age is not None else "none"
    hud = f"FPS: {fps_val:.1f} | VLM age: {sync_str}"
    cv2.putText(
        vis, hud, (188, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA
    )

    # Prompt text truncated to 60 chars
    prompt_disp = description[:60] + ("..." if len(description) > 60 else "")
    cv2.putText(
        vis,
        f"Prompt: {prompt_disp}",
        (10, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    return vis
