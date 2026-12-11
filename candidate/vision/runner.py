"""CLI entry point for Level 3 live/video prompt-driven segmentation & tracking (§4.10)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Ensure candidate/vision is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import REGROUND_INTERVAL_S, WORK_WIDTH
from grounder import VisionGrounder
from overlay import draw_overlay
from pipeline import Pipeline
from sources import open_source


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Level 3 Live Prompt-Driven Object Segmentation & Localization"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", help="Path to input video file")
    src_group.add_argument("--live", help="Camera index, frame directory, or stream URL")
    parser.add_argument("--mock", default=None, help="Mock mode: 'color' or path/to/file.json")
    parser.add_argument("--mock-delay-ms", type=int, default=400, help="Artificial mock delay (ms)")
    parser.add_argument("--provider", default="auto", choices=["auto", "openai", "gemini"])
    parser.add_argument("--out", default="candidate/vision/out", help="Output directory")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated.mp4")
    parser.add_argument("--preview", action="store_true", help="Show live cv2.imshow preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = all)")
    parser.add_argument("--work-width", type=int, default=WORK_WIDTH, help="Working resolution width")
    parser.add_argument(
        "--reground-interval",
        type=float,
        default=REGROUND_INTERVAL_S,
        help="Periodic VLM re-check interval (seconds)",
    )
    parser.add_argument(
        "--live-fps",
        type=float,
        default=None,
        help="Optional pacing FPS when --live points to a directory of images (default: no pacing)",
    )
    parser.add_argument(
        "--pace",
        default="auto",
        choices=["auto", "realtime", "off"],
        help="Video pacing mode: auto (realtime for real providers, off for mocks)",
    )
    parser.add_argument(
        "--debug-grounding",
        action="store_true",
        help="Print one diagnostic line per grounding result",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    grounder = VisionGrounder(
        provider=args.provider,
        mock=args.mock,
        mock_delay_ms=args.mock_delay_ms,
    )
    pipeline = Pipeline(
        grounder=grounder,
        work_width=args.work_width,
        reground_interval_s=args.reground_interval,
        debug_grounding=args.debug_grounding,
    )

    writer: cv2.VideoWriter | None = None
    latencies: list[float] = []
    status_counts: Counter[str] = Counter()
    frames_processed = 0

    use_realtime_pace = False
    if args.video is not None:
        if args.pace == "realtime":
            use_realtime_pace = True
        elif args.pace == "auto":
            use_realtime_pace = not grounder.mode.startswith("mock-")

    pace_t0: float | None = None
    video_t0_ms: float | None = None
    preview_active = bool(args.preview)

    try:
        source = open_source(video=args.video, live=args.live, live_fps=args.live_fps)
        with tracks_path.open("w", encoding="utf-8") as f_jsonl:
            for frame_bgr, ts_ms in source:
                if args.max_frames > 0 and frames_processed >= args.max_frames:
                    break

                if use_realtime_pace and pace_t0 is not None and video_t0_ms is not None:
                    target_wall = pace_t0 + (ts_ms - video_t0_ms) / 1000.0
                    sleep_s = target_wall - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                record = pipeline.process_frame(frame_bgr, ts_ms, args.prompt)

                # Offline --video warm-up on frame 0 only (live sources never hold)
                if args.video is not None and frames_processed == 0:
                    wait_start = time.monotonic()
                    while grounder.latest() is None and (time.monotonic() - wait_start) < 20.0:
                        time.sleep(0.01)
                    waited_ms = (time.monotonic() - wait_start) * 1000.0
                    print(f"warm-up: waited {waited_ms:.1f} ms for first grounding")
                    pace_t0 = time.monotonic()
                    video_t0_ms = ts_ms

                frames_processed += 1
                latencies.append(float(record["latency_ms"]))
                status_counts[str(record["status"])] += 1

                if not args.no_video or preview_active:
                    vis = draw_overlay(frame_bgr, record, args.prompt)
                    if not args.no_video:
                        if writer is None:
                            h, w = vis.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_out_path), fourcc, 30.0, (w, h))
                        writer.write(vis)
                    if preview_active:
                        try:
                            cv2.imshow("ATLAS Level 3 Vision", vis)
                            key = cv2.waitKey(1) & 0xFF
                            if key in (ord("q"), 27):
                                clean_rec = {k: v for k, v in record.items() if not k.startswith("_")}
                                f_jsonl.write(json.dumps(clean_rec) + "\n")
                                break
                        except cv2.error:
                            print(
                                "preview unavailable: install opencv-python (not -headless)",
                                file=sys.stderr,
                            )
                            preview_active = False

                clean_rec = {k: v for k, v in record.items() if not k.startswith("_")}
                f_jsonl.write(json.dumps(clean_rec) + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if preview_active:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        grounder.close()

    if latencies:
        avg_lat = float(np.mean(latencies))
        p95_lat = float(np.percentile(latencies, 95))
        avg_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0
    else:
        avg_lat = 0.0
        p95_lat = 0.0
        avg_fps = 0.0

    print(
        f"Frames: {frames_processed} | Avg FPS: {avg_fps:.2f} | "
        f"Avg latency: {avg_lat:.2f} ms | p95 latency: {p95_lat:.2f} ms"
    )
    print(f"Status counts: {dict(status_counts)}")
    print(
        f"Grounding calls: made={pipeline.grounding_calls_made}, "
        f"failed={pipeline.grounding_calls_failed}, source={grounder.mode}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
