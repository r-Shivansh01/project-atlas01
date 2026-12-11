"""Generate deterministic synthetic sample video and ground truth for Level 3 tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

WIDTH = 640
HEIGHT = 480
FPS = 30
NUM_FRAMES = 300  # 10 seconds at 30 fps
ABSENCE_START = 150
ABSENCE_END = 209  # inclusive
OCCLUSION_START = 80
OCCLUSION_END = 85  # inclusive (~6 frames)


def _rotated_rect_pts(cx: float, cy: float, w: float, h: float, angle_deg: float) -> np.ndarray:
    """Return 4x2 float32 vertices of a rectangle centered at (cx, cy) rotated by angle_deg."""
    rect = ((float(cx), float(cy)), (float(w), float(h)), float(angle_deg))
    return cv2.boxPoints(rect)


def generate_sample(out_dir: Path | None = None) -> int:
    """Generate out/sample_main.mp4 and out/sample_ground_truth.json.

    Returns the number of frames written.
    """
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_dir / "sample_main.mp4"
    gt_path = out_dir / "sample_ground_truth.json"

    rng = np.random.default_rng(42)

    # Static textured background gradient
    xs = np.linspace(40, 120, WIDTH, dtype=np.float32)[None, :]
    ys = np.linspace(50, 140, HEIGHT, dtype=np.float32)[:, None]
    base_bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    base_bg[:, :, 0] = 0.6 * xs + 0.4 * ys  # B
    base_bg[:, :, 1] = 0.5 * xs + 0.5 * ys  # G
    base_bg[:, :, 2] = 0.3 * xs + 0.3 * ys  # R
    base_bg = np.clip(base_bg, 0, 255).astype(np.uint8)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(FPS), (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {video_path}")

    ground_truth = []

    try:
        for i in range(NUM_FRAMES):
            # Add subtle deterministic Gaussian noise per frame
            noise = rng.normal(0.0, 5.0, (HEIGHT, WIDTH, 3))
            frame = np.clip(base_bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            # Static grey and blue distractor shapes
            cv2.rectangle(frame, (50, 340), (140, 420), (130, 130, 130), -1)
            cv2.circle(frame, (520, 100), 38, (200, 90, 40), -1)
            cv2.ellipse(frame, (480, 380), (45, 22), 20, 0, 360, (180, 110, 60), -1)

            # Small red distractor patch in top-left corner (different size: 22x22)
            cv2.rectangle(frame, (24, 24), (46, 46), (30, 30, 215), -1)

            visible = not (ABSENCE_START <= i <= ABSENCE_END)
            occluded = OCCLUSION_START <= i <= OCCLUSION_END

            if visible:
                if i < ABSENCE_START:
                    # Smooth curve left-to-right
                    t = i / float(ABSENCE_START - 1)
                    cx = 110.0 + 410.0 * t
                    cy = 240.0 + 95.0 * math.sin(2.0 * math.pi * t)
                    angle_deg = -40.0 + 85.0 * t
                else:
                    # Re-enter from the opposite side (right-to-left)
                    t = (i - (ABSENCE_END + 1)) / float(NUM_FRAMES - 1 - (ABSENCE_END + 1))
                    cx = 540.0 - 380.0 * t
                    cy = 220.0 - 70.0 * math.sin(1.5 * math.pi * t)
                    angle_deg = 30.0 - 60.0 * t

                pts = _rotated_rect_pts(cx, cy, 90.0, 35.0, angle_deg)
                pts_fixed = np.round(pts * 16.0).astype(np.int32)
                cv2.fillPoly(frame, [pts_fixed], (25, 25, 225), shift=4)
            else:
                cx = None
                cy = None
                angle_deg = None

            # Brief occlusion: grey bar passes over the object for ~6 frames
            if occluded:
                t_occ = (i - OCCLUSION_START) / float(max(1, OCCLUSION_END - OCCLUSION_START))
                bar_x = int(round(290 + 60 * t_occ))
                cv2.rectangle(frame, (bar_x - 35, 110), (bar_x + 35, 370), (140, 140, 140), -1)

            writer.write(frame)
            ground_truth.append(
                {
                    "frame_idx": i,
                    "timestamp_ms": round(i * 1000.0 / FPS, 3),
                    "visible": visible,
                    "occluded": occluded,
                    "centroid_px": [round(cx, 3), round(cy, 3)] if visible else None,
                    "orientation_deg": round(angle_deg, 3) if visible else None,
                }
            )
    finally:
        writer.release()

    gt_path.write_text(json.dumps({"fps": FPS, "width": WIDTH, "height": HEIGHT, "frames": ground_truth}, indent=2), encoding="utf-8")
    return NUM_FRAMES


if __name__ == "__main__":
    count = generate_sample()
    print(f"Generated sample_main.mp4 with {count} frames")
