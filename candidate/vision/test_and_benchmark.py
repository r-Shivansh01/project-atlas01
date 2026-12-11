"""Unit tests and benchmarks for Level 3 vision pipeline (items 1-4)."""

from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure candidate/vision is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import LOST_AFTER_MISSES
from grounder import VisionGrounder, parse_grounding_text
from make_sample import generate_sample
from pipeline import Pipeline
from segmenter_tracker import clean_mask, mask_geometry


def _angle_diff_mod180(a: float, b: float) -> float:
    """Smallest angular difference in degrees modulo 180."""
    diff = (a - b) % 180.0
    if diff > 90.0:
        diff -= 180.0
    return abs(diff)


def test_geometry() -> tuple[bool, str]:
    """§7 item 1: synthetic rotated rectangle, ellipse, and clean_mask speckle/hole test."""
    w, h = 640, 480
    cx_true, cy_true = 321.5, 240.25
    rect_w, rect_h = 200.0, 60.0
    true_area = rect_w * rect_h  # 12000
    angles = [-60.0, -30.0, 0.0, 25.0, 45.0, 80.0]

    max_centroid_err = 0.0
    max_area_err_pct = 0.0
    max_angle_err = 0.0

    for angle in angles:
        ss = 8
        hi_res = np.zeros((h * ss, w * ss), dtype=np.uint8)
        pts = cv2.boxPoints(((cx_true * ss, cy_true * ss), (rect_w * ss, rect_h * ss), angle))
        pts_sub = np.round(pts * 16.0).astype(np.int32)
        cv2.fillPoly(hi_res, [pts_sub], 255, shift=4)
        down = cv2.resize(hi_res, (w, h), interpolation=cv2.INTER_AREA)
        canvas = np.where(down > 128, np.uint8(255), np.uint8(0))

        geom = mask_geometry(canvas)
        cx, cy = geom["centroid_px"]
        centroid_err = math.hypot(cx - cx_true, cy - cy_true)
        area_err_pct = 100.0 * abs(geom["area_px"] - true_area) / true_area
        angle_err = _angle_diff_mod180(geom["orientation_deg"], angle)

        max_centroid_err = max(max_centroid_err, centroid_err)
        max_area_err_pct = max(max_area_err_pct, area_err_pct)
        max_angle_err = max(max_angle_err, angle_err)

        if centroid_err >= 1.0:
            return False, f"rect angle={angle}: centroid_err={centroid_err:.3f} >= 1.0"
        if area_err_pct >= 2.0:
            return False, f"rect angle={angle}: area_err_pct={area_err_pct:.3f}% >= 2%"
        if angle_err >= 1.0:
            return False, f"rect angle={angle}: angle_err={angle_err:.3f} >= 1.0"

    # Filled ellipse test
    ellipse_canvas = np.zeros((h, w), dtype=np.uint8)
    ellipse_angle = 35.0
    cv2.ellipse(
        ellipse_canvas,
        (320, 240),
        (100, 35),
        ellipse_angle,
        0,
        360,
        255,
        thickness=-1,
    )
    e_geom = mask_geometry(ellipse_canvas)
    e_centroid_err = math.hypot(e_geom["centroid_px"][0] - 320.0, e_geom["centroid_px"][1] - 240.0)
    e_angle_err = _angle_diff_mod180(e_geom["orientation_deg"], ellipse_angle)
    e_true_area = math.pi * 100.0 * 35.0
    e_area_err_pct = 100.0 * abs(e_geom["area_px"] - e_true_area) / e_true_area
    if e_centroid_err >= 1.0 or e_angle_err >= 1.0 or e_area_err_pct >= 2.0:
        return (
            False,
            f"ellipse: centroid_err={e_centroid_err:.3f}, angle_err={e_angle_err:.3f}, area_err={e_area_err_pct:.3f}%",
        )

    # clean_mask speckle + hole test
    rng = np.random.default_rng(123)
    base = np.zeros((h, w), dtype=np.uint8)
    pts = cv2.boxPoints(((320.0, 240.0), (160.0, 60.0), 20.0))
    cv2.fillPoly(base, [np.round(pts).astype(np.int32)], 255)
    base_geom = mask_geometry(base)

    noisy = base.copy()
    # Add 50 random 1-3 px speckles outside the shape
    for _ in range(50):
        sx = int(rng.integers(5, w - 5))
        sy = int(rng.integers(5, h - 5))
        sz = int(rng.integers(1, 4))
        cv2.rectangle(noisy, (sx, sy), (sx + sz - 1, sy + sz - 1), 255, -1)
    # Punch a 10 px hole inside the shape
    cv2.circle(noisy, (320, 240), 5, 0, -1)

    cleaned = clean_mask(noisy)
    cleaned_geom = mask_geometry(cleaned)
    shift_err = math.hypot(
        cleaned_geom["centroid_px"][0] - base_geom["centroid_px"][0],
        cleaned_geom["centroid_px"][1] - base_geom["centroid_px"][1],
    )
    if shift_err >= 1.0:
        return False, f"clean_mask shifted centroid by {shift_err:.3f} px >= 1.0"
    if cleaned[240, 320] != 255:
        return False, "clean_mask did not fill 10 px internal hole"

    return (
        True,
        f"max_centroid_err={max_centroid_err:.3f}px, max_area_err={max_area_err_pct:.2f}%, "
        f"max_angle_err={max_angle_err:.3f}deg, clean_shift={shift_err:.3f}px",
    )


def test_parser() -> tuple[bool, str]:
    """§7 item 2: parse_grounding_text across all required formats and edge cases."""
    # 1. Plain JSON
    r1 = parse_grounding_text(
        '{"found": true, "bbox": [0.1, 0.2, 0.5, 0.6], "confidence": 0.95, "label": "mug"}'
    )
    if not (r1.found and r1.bbox_norm == (0.1, 0.2, 0.5, 0.6) and r1.label == "mug"):
        return False, f"plain JSON failed: {r1}"

    # 2. Fenced ```json
    r2 = parse_grounding_text(
        'Here it is:\n```json\n{"found": true, "bbox": [0.2, 0.3, 0.6, 0.7], "confidence": 0.8}\n```\n'
    )
    if not (r2.found and r2.bbox_norm == (0.2, 0.3, 0.6, 0.7)):
        return False, f"fenced json failed: {r2}"

    # 3. 0-1000 scale
    r3 = parse_grounding_text('{"found": true, "bbox": [100, 200, 400, 800]}')
    if not (r3.found and r3.bbox_norm == (0.1, 0.2, 0.4, 0.8)):
        return False, f"0-1000 scale failed: {r3}"

    # 4. Gemini box_2d [ymin, xmin, ymax, xmax]
    r4 = parse_grounding_text('{"box_2d": [200, 100, 800, 400], "label": "wrench"}')
    if not (r4.found and r4.bbox_norm == (0.1, 0.2, 0.4, 0.8) and r4.label == "wrench"):
        return False, f"Gemini box_2d failed: {r4}"

    # 5. {"found": false}
    r5 = parse_grounding_text('{"found": false}')
    if r5.found or r5.error is not None:
        return False, f"found=false failed: {r5}"

    # 6. Garbage text -> found=False
    r6 = parse_grounding_text("not json at all <<<>>>")
    if r6.found or r6.error != "parse":
        return False, f"garbage text failed: {r6}"

    return True, "all 6 parser cases passed"


def test_end_to_end() -> tuple[bool, str]:
    """§7 item 3: end-to-end pipeline on sample_main.mp4 with mock-color (400 ms delay)."""
    out_dir = Path(__file__).resolve().parent / "out"
    video_path = out_dir / "sample_main.mp4"
    gt_path = out_dir / "sample_ground_truth.json"
    if not video_path.is_file() or not gt_path.is_file():
        generate_sample(out_dir)

    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_frames = gt_data["frames"]
    fps = float(gt_data.get("fps", 30.0))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"could not open {video_path}"

    grounder = VisionGrounder(mock="color", mock_delay_ms=400)
    pipeline = Pipeline(grounder=grounder)
    records = []

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = idx * (1000.0 / fps)
            rec = pipeline.process_frame(frame, ts_ms, "the red rectangle")
            records.append(rec)
            idx += 1
            # Pace frame arrival at ~30 fps so the 400ms async worker finishes in realistic frame count
            time.sleep(1.0 / fps)
    finally:
        cap.release()
        grounder.close()

    if len(records) < 250:
        return False, f"expected >=250 frames, got {len(records)}"

    # 1. Starts LOST, reaches TRACKING within first 30 frames
    if records[0]["status"] != "LOST":
        return False, f"frame 0 status={records[0]['status']}, expected LOST"
    first_tracking = next(
        (r["frame_idx"] for r in records[:30] if r["status"] == "TRACKING"), None
    )
    if first_tracking is None:
        statuses_30 = [r["status"] for r in records[:30]]
        return False, f"did not reach TRACKING within first 30 frames: {statuses_30}"

    # 2. Never blocks: max per-frame latency < 200 ms
    max_latency = max(r["latency_ms"] for r in records)
    if max_latency >= 200.0:
        return False, f"max per-frame latency {max_latency:.2f} ms >= 200 ms"

    # 3. LOST frames must have area_px == 0
    for r in records:
        if r["status"] == "LOST" and r["area_px"] != 0:
            return False, f"frame {r['frame_idx']} LOST but area_px={r['area_px']}"

    # Identify transition boundaries from ground truth
    absence_indices = [f["frame_idx"] for f in gt_frames if not f["visible"]]
    abs_start, abs_end = min(absence_indices), max(absence_indices)

    # 4. During absence: LOST within LOST_AFTER_MISSES + 2 frames
    lost_in_abs = next(
        (
            r["frame_idx"]
            for r in records[abs_start : abs_end + 1]
            if r["status"] == "LOST"
        ),
        None,
    )
    if lost_in_abs is None or (lost_in_abs - abs_start) > (LOST_AFTER_MISSES + 2):
        return (
            False,
            f"did not reach LOST within {LOST_AFTER_MISSES + 2} frames of absence "
            f"(abs_start={abs_start}, lost_in_abs={lost_in_abs})",
        )

    # 5. After re-entry: LOST -> REACQUIRING -> TRACKING appears within 45 frames
    reentry_start = abs_end + 1
    reentry_window = records[reentry_start : reentry_start + 45]
    reentry_statuses = [r["status"] for r in reentry_window]
    seen_lost = any(r["status"] == "LOST" for r in records[abs_start : reentry_start + 1])
    seen_reacq = "REACQUIRING" in reentry_statuses
    seen_track = "TRACKING" in reentry_statuses
    if not (seen_lost and seen_reacq and seen_track):
        return (
            False,
            f"re-entry sequence LOST->REACQUIRING->TRACKING missing within 45 frames: {reentry_statuses}",
        )
    idx_reacq = reentry_statuses.index("REACQUIRING")
    if "TRACKING" not in reentry_statuses[idx_reacq:]:
        return False, f"TRACKING did not follow REACQUIRING after re-entry: {reentry_statuses}"

    # 6. Visible frames (excluding +-10 around transitions and startup): TRACKING >= 90% and median err < 8 px
    visible_eval = []
    errors = []
    for r, gt in zip(records, gt_frames):
        fi = r["frame_idx"]
        if not gt["visible"]:
            continue
        if fi < 30:
            continue
        if abs(fi - abs_start) <= 10 or abs(fi - (abs_end + 1)) <= 10:
            continue
        visible_eval.append(r)
        if r["centroid_px"] is not None and gt["centroid_px"] is not None:
            err = math.hypot(
                r["centroid_px"][0] - gt["centroid_px"][0],
                r["centroid_px"][1] - gt["centroid_px"][1],
            )
            errors.append(err)

    tracking_pct = (
        100.0 * sum(1 for r in visible_eval if r["status"] == "TRACKING") / len(visible_eval)
        if visible_eval
        else 0.0
    )
    median_err = statistics.median(errors) if errors else float("inf")

    if tracking_pct < 90.0:
        return False, f"visible TRACKING={tracking_pct:.1f}% < 90%"
    if median_err >= 8.0:
        return False, f"median centroid error={median_err:.2f}px >= 8.0px"

    return (
        True,
        f"first_track={first_tracking}, lost_at={lost_in_abs}, tracking={tracking_pct:.1f}%, "
        f"median_err={median_err:.2f}px, max_lat={max_latency:.2f}ms",
    )


def _get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def test_fps_benchmark() -> tuple[bool, str]:
    """§7 item 4: sustained FPS benchmark over 600 frames of 640x480 input."""
    out_dir = Path(__file__).resolve().parent / "out"
    video_path = out_dir / "sample_main.mp4"
    if not video_path.is_file():
        generate_sample(out_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"could not open {video_path}"

    base_frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            base_frames.append(frame)
    finally:
        cap.release()

    if not base_frames:
        return False, "sample_main.mp4 yielded 0 frames"

    target_frames = 600
    # Use visible frames so the benchmark measures active per-frame tracking/segmentation
    visible_frames = base_frames[:140]
    grounder = VisionGrounder(mock="color", mock_delay_ms=0)
    pipeline = Pipeline(grounder=grounder)
    latencies: list[float] = []

    try:
        for i in range(target_frames):
            frame = visible_frames[i % len(visible_frames)]
            rec = pipeline.process_frame(frame, i * (1000.0 / 30.0), "the red rectangle")
            latencies.append(float(rec["latency_ms"]))
            if i == 0:
                # Let the initial mock-color grounding finish so frames 1..599 exercise the tracker
                time.sleep(0.05)
    finally:
        grounder.close()

    avg_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    avg_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0
    cpu_model = _get_cpu_model()

    bench = {
        "frames": target_frames,
        "resolution": "640x480",
        "avg_latency_ms": round(avg_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "avg_fps": round(avg_fps, 2),
        "cpu_model": cpu_model,
        "passed": bool(avg_fps >= 15.0 and p95_lat <= 66.0),
    }
    (out_dir / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    ok = avg_fps >= 15.0 and p95_lat <= 66.0
    return (
        ok,
        f"frames={target_frames}, avg_fps={avg_fps:.2f}, avg_lat={avg_lat:.2f}ms, "
        f"p95_lat={p95_lat:.2f}ms, cpu={cpu_model}",
    )


def test_weak_appearance() -> tuple[bool, str]:
    """Weak-appearance test: pale grey rotated rectangle on similar grey noisy background."""
    w, h = 640, 480
    n_frames = 120
    fps = 30.0
    rng = np.random.default_rng(42)

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    mock_path = out_dir / "mock_weak_rect.json"

    # Compute frame 0 bbox for the pale grey rotated rectangle
    cx0, cy0 = 320.0, 240.0
    rw, rh, angle = 140.0, 50.0, 25.0
    pts0 = cv2.boxPoints(((cx0, cy0), (rw, rh), angle))
    rx, ry, rbw, rbh = cv2.boundingRect(np.round(pts0).astype(np.int32))
    bbox_norm = [
        round(rx / float(w), 6),
        round(ry / float(h), 6),
        round((rx + rbw) / float(w), 6),
        round((ry + rbh) / float(h), 6),
    ]
    mock_path.write_text(
        json.dumps(
            {
                "found": True,
                "bbox": bbox_norm,
                "confidence": 0.95,
                "label": "pale grey rectangle",
            }
        ),
        encoding="utf-8",
    )

    grounder = VisionGrounder(mock=str(mock_path), mock_delay_ms=0)
    pipeline = Pipeline(grounder=grounder)
    records = []

    try:
        for i in range(n_frames):
            bg = np.clip(128 + rng.integers(-14, 15, size=(h, w, 3)), 0, 255).astype(np.uint8)
            cx = cx0 + 8.0 * math.sin(i * 0.1)
            cy = cy0 + 6.0 * math.cos(i * 0.1)
            pts = np.round(cv2.boxPoints(((cx, cy), (rw, rh), angle))).astype(np.int32)
            cv2.fillPoly(bg, [pts], (162, 162, 162))
            frame = bg

            rec = pipeline.process_frame(frame, i * (1000.0 / fps), "the pale grey rectangle")
            records.append(rec)
            if i == 0:
                time.sleep(0.05)
    finally:
        grounder.close()
        try:
            mock_path.unlink()
        except OSError:
            pass

    tracking_count = sum(1 for r in records if r["status"] == "TRACKING")
    tracking_pct = 100.0 * tracking_count / len(records)
    reacq_count = sum(1 for r in records if r["status"] == "REACQUIRING")
    lost_count = sum(1 for r in records if r["status"] == "LOST")

    if tracking_pct < 80.0:
        return (
            False,
            f"TRACKING={tracking_pct:.1f}% < 80% (TRACKING={tracking_count}, REACQUIRING={reacq_count}, LOST={lost_count})",
        )
    return (
        True,
        f"tracking={tracking_pct:.1f}% ({tracking_count}/{len(records)}), reacq={reacq_count}, lost={lost_count}",
    )


def main() -> int:
    tests = [
        ("geometry_unit_test", test_geometry),
        ("parser_unit_test", test_parser),
        ("end_to_end_test", test_end_to_end),
        ("weak_appearance_test", test_weak_appearance),
        ("fps_benchmark", test_fps_benchmark),
    ]
    all_ok = True
    for name, fn in tests:
        ok, detail = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
