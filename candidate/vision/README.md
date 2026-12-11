# Level 3 — Live Prompt-Driven Object Segmentation & Localization

CPU-only hybrid vision pipeline combining asynchronous plain-English VLM/LLM grounding with a fast local GrabCut + ratio-histogram back-projection + CamShift segmentation & tracking loop.

## 1. Install

```bash
pip install -r candidate/vision/requirements.txt
```

## 2. Configure Live API (Zero Code Edits)

Copy the template and fill in your credentials, or export the environment variables directly:

```bash
cp candidate/vision/.env.example candidate/vision/.env
```

```bash
# OpenAI-compatible
VISION_API_URL=https://api.openai.com/v1/chat/completions
VISION_API_KEY=<YOUR_API_KEY>
VISION_MODEL=gpt-4o-mini

# Gemini REST
VISION_API_URL=https://generativelanguage.googleapis.com/v1beta
VISION_API_KEY=<YOUR_API_KEY>
VISION_MODEL=gemini-2.0-flash
```

Optional override: `VISION_PROVIDER=openai|gemini`. If `VISION_API_KEY` is unset and no `--mock` flag is passed, `VisionGrounder` automatically falls back to `mock-color` with a warning.

## 3. Run on a Video File

```bash
python candidate/vision/runner.py --prompt "the silver wrench" --video /path/to/clip.mp4
```

## 4. Run on a Live Stream

> Note: Local webcam capture (`--live 0`) and live GUI `--preview` require the non-headless `opencv-python` package locally (`pip install opencv-python`).

```bash
# Webcam index
python candidate/vision/runner.py --prompt "the red coffee mug" --live 0

# Directory of sequential frames
python candidate/vision/runner.py --prompt "the red coffee mug" --live /path/to/frames_dir

# HTTP / RTSP stream
python candidate/vision/runner.py --prompt "the red coffee mug" --live http://host:port/stream
```

## 5. Offline / No-Key Mode

```bash
# Color-based offline mock (with simulated async delay)
python candidate/vision/runner.py --prompt "the red rectangle" --video candidate/vision/out/sample_main.mp4 --mock color

# Pasted JSON grounding file
python candidate/vision/runner.py --prompt "the target object" --video /path/to/clip.mp4 --mock candidate/vision/mocks/example_grounding.json
```

## 6. Tests & FPS Benchmark

```bash
python candidate/vision/test_and_benchmark.py
```

Measured benchmark (`candidate/vision/out/benchmark.json`, 600 frames at `640x480`, CPU `AMD EPYC 7763 64-Core Processor`):
- **Avg FPS:** `114.58 FPS`
- **Avg latency:** `8.73 ms`
- **p95 latency:** `13.11 ms`
- **End-to-end (`sample_main.mp4`, 400 ms mock delay):** `97.4%` visible tracking, `3.16 px` median centroid error
- **Live Gemini API (`--max-frames 120`):** `2163.7 ms` (~2.2 s) warm-up, `112/120` frames `TRACKING`, `0` failed grounding calls

## 7. Architecture

```text
            ┌──────────────── background thread (slow, async) ────────────────┐
            │ VisionGrounder: frame + prompt → VLM/LLM or mock → bbox (or     │
            │ found=false). Triggered on startup, every K seconds, and on LOST│
            └───────────────▲───────────────────────────────┬─────────────────┘
                            │ submit(keyframe)              │ latest result (non-blocking poll)
frames ──► runner ──► Pipeline.process_frame(frame, ts, description) ──► result dict
 (video / camera /          │ fast loop, every frame, never waits:              │
  frame dir / URL)          │ 1. downscale to working res (640 wide)            ├─► tracks.jsonl
                            │ 2. if new grounding bbox → init/refresh mask      ├─► annotated.mp4
                            │    (GrabCut in bbox) + appearance model           └─► stdout summary
                            │ 3. propagate: back-projection + CamShift in ROI   │
                            │ 4. mask cleaning (morph open/close, best CC)      │
                            │ 5. geometry from mask (moments, rects, area)      │
                            │ 6. temporal gating + state machine               │
```

## 8. Output Field Reference (`out/tracks.jsonl`) & Orientation Convention

- **Required fields:** `frame_idx`, `timestamp_ms`, `status` (`TRACKING` | `REACQUIRING` | `LOST`), `centroid_px` (`[cx, cy]`), `centroid_norm` (`[cx/W, cy/H]`), `bbox` (`[x, y, w, h]`), `orientation_deg`, `area_px`, `area_pct`, `fps_instant`, `vlm_sync_age_ms`.
- **Extra fields:** `obb` (`[[cx, cy], [w, h], angle]`), `displacement_px`, `velocity_px_s`, `centroid_raw_px`, `latency_ms`, `grounding_source`.
- **LOST frames:** `area_px: 0`, `area_pct: 0.0`, and `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `obb` are `null`.
- **Orientation convention:** `orientation_deg` is the angle of the mask's major principal axis in `(-90, 90]` degrees, measured from the `+x` image axis with **positive = clockwise on screen** (because image `y` points downward).

## 9. Known Limitations

- Colour-ambiguous scenes where the target shares its H-S/H-S-V distribution with large background regions or adjacent identical objects can cause back-projection bleed between VLM re-grounding intervals.
- Very low-texture grey/achromatic objects rely on 3D H-S-V histograms, which are more sensitive to sudden lighting shifts.
- Rapid motion exceeding the `MAX_JUMP_FRAC` teleport gate or severe motion blur may trigger `REACQUIRING`/`LOST` until the next VLM or global-search lock.
