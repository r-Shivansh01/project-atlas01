# Level 3 Build Spec — Live Prompt-Driven Object Segmentation & Localization

> Put this file at `candidate/vision/LEVEL3_SPEC.md` and give it to the coding agent.
> Source of truth for requirements: `assessment/level-03/TASK.md` and `assessment/level-03/QUESTIONNAIRE.md`.
> If anything here conflicts with TASK.md, TASK.md wins.

---

## 0. Instructions to the Agent (read first)

1. Read `assessment/level-03/TASK.md`, `assessment/level-03/QUESTIONNAIRE.md`, then this file fully before writing code.
2. Work **only** inside `candidate/vision/` (plus `candidate/notes/level-03-answers.md` at the end). Never touch `packages/`, `cli/`, `scenarios/`, `assessment/`, or Level 1–2 files.
3. Python 3, CPU only. Allowed dependencies: `numpy`, `opencv-python-headless`. Use only the standard library for everything else (`urllib.request`, `json`, `threading`, `queue`, `base64`, `argparse`). No PyTorch, no model downloads.
4. Environment is GitHub Codespaces: **no webcam, no display**. Never call `cv2.imshow` unless `--preview` is passed. Write video with `cv2.VideoWriter` (`mp4v`).
5. Never commit API keys. `.env` is already gitignored; only commit `.env.example`.
6. Build in the order in §9. After each step, run its check command and show the real output. Never claim something works without running it.
7. Keep code readable and commented: the candidate must explain it live in a review.
8. Do not run `git commit` / `git push`. The candidate does git.

---

## 1. What the Evaluator Will Do at the Demo

- Run `pip install -r candidate/vision/requirements.txt`.
- Export `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL` (OpenAI-compatible **or** Gemini REST), with **zero code edits**.
- Run the runner with an unseen video file **or** a live frame stream and a plain-English prompt, e.g.
  `python candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video clip.mp4`
- Look at `out/tracks.jsonl`, `out/annotated.mp4`, the FPS numbers, and how it handles the object leaving and re-entering the frame.

Everything below exists to make that demo work in under 2 minutes.

---

## 2. Architecture

```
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

**Key rule:** the frame loop only ever *polls* the grounder (`grounder.latest()`); it never waits on it.

---

## 3. File Layout

```
candidate/vision/
├── LEVEL3_SPEC.md            # this file
├── README.md                 # setup + exact run commands (rewrite the existing one)
├── requirements.txt          # numpy, opencv-python-headless
├── .env.example              # VISION_API_URL / VISION_API_KEY / VISION_MODEL / VISION_PROVIDER
├── config.py                 # constants + tiny .env loader (stdlib only)
├── grounder.py               # VisionGrounder (async), providers, mock modes, prompt, JSON parsing
├── segmenter_tracker.py      # mask init, propagation, cleaning, geometry, state machine
├── pipeline.py               # Pipeline class with process_frame(frame, timestamp, description)
├── sources.py                # frame sources: video file, camera index, frame directory, URL stream
├── overlay.py                # drawing: mask, contour, centroid, orientation arrow, status, FPS
├── runner.py                 # CLI entry point
├── make_sample.py            # generates the synthetic sample clip(s) used by tests
├── test_and_benchmark.py     # geometry unit test + end-to-end test + FPS benchmark
├── mocks/
│   └── example_grounding.json  # example of a pasted/mock grounding response
└── out/
    ├── tracks.jsonl          # sample output (committed, small)
    ├── annotated.mp4         # sample output (committed, keep < 5 MB)
    └── benchmark.json        # benchmark results (committed)
```

---

## 4. Module Specs

### 4.1 `config.py`

- `load_env(path=".env")`: minimal parser for `KEY=VALUE` lines; also checks `candidate/vision/.env` and the repo root `.env`. Never overrides variables already set in the environment.
- Constants (all overridable by CLI flags where sensible):
  - `WORK_WIDTH = 640`
  - `REGROUND_INTERVAL_S = 3.0` (periodic VLM re-check while tracking)
  - `LOST_AFTER_MISSES = 5` (consecutive bad frames → LOST)
  - `CONFIRM_FRAMES = 3` (consecutive good frames in REACQUIRING → TRACKING)
  - `MIN_AREA_FRAC = 0.0005`, `MAX_AREA_FRAC = 0.6`
  - `MAX_AREA_RATIO_STEP = 2.5` (area may not change by more than ×2.5 / ÷2.5 in one frame)
  - `MAX_JUMP_FRAC = 0.25` (centroid jump > 25 % of the frame diagonal, beyond predicted velocity → reject as teleport)
  - `BACKPROJ_THRESH = 40` (0–255)

### 4.2 `grounder.py` — `VisionGrounder`

**Public API**
```python
class VisionGrounder:
    def __init__(self, provider: str = "auto", mock: str | None = None): ...
    def submit(self, frame_bgr, description: str, frame_ts_ms: float) -> bool  # non-blocking; False if busy
    def latest(self) -> GroundingResult | None    # newest finished result, non-blocking
    def busy(self) -> bool
    def close(self): ...

@dataclass
class GroundingResult:
    found: bool
    bbox_norm: tuple[float, float, float, float] | None  # x0, y0, x1, y1 in [0, 1]
    confidence: float
    label: str
    frame_ts_ms: float          # timestamp of the frame that was sent
    completed_at_ms: float      # wall time the answer arrived
    source: str                 # "openai" | "gemini" | "mock-color" | "mock-file"
    error: str | None
```

- One daemon worker thread plus a `queue.Queue(maxsize=1)`. If a request is in flight, `submit()` returns False (drop, never queue up stale frames).
- Send a **JPEG at ≤ 768 px on the long side** (base64) to keep the API call fast.
- Timeout 20 s per request; on error, store a `GroundingResult(found=False, error=...)` and do not crash.

**Provider selection** (`provider="auto"`):
- If `mock` is set → mock mode.
- Else if `VISION_PROVIDER` is set (`openai` | `gemini`) → use it.
- Else if `VISION_API_URL` contains `generativelanguage.googleapis.com` → Gemini, otherwise OpenAI-compatible.
- If no `VISION_API_KEY` is present and no mock is given → automatically fall back to `mock-color` and print a clear warning.

**OpenAI-compatible request** (`POST {VISION_API_URL}`, e.g. `https://api.openai.com/v1/chat/completions`):
```json
{ "model": "<VISION_MODEL>", "temperature": 0,
  "messages": [{ "role": "user", "content": [
     {"type": "text", "text": "<GROUNDING_PROMPT>"},
     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<...>"}} ]}] }
```
Header: `Authorization: Bearer <VISION_API_KEY>`. If the URL does not end in `/chat/completions`, append it.

**Gemini REST request** (`POST {VISION_API_URL}` = `https://generativelanguage.googleapis.com/v1beta`):
URL = `{base}/models/{VISION_MODEL}:generateContent`; header `x-goog-api-key: <VISION_API_KEY>`.
```json
{ "contents": [{ "parts": [
    {"text": "<GROUNDING_PROMPT>"},
    {"inline_data": {"mime_type": "image/jpeg", "data": "<base64>"}} ]}],
  "generationConfig": {"temperature": 0, "responseMimeType": "application/json"} }
```
If `VISION_API_URL` already contains `:generateContent`, use it as-is.

**Grounding prompt** (constant `GROUNDING_PROMPT`, with the description inserted):
```
You are a precise visual grounding system. Find the single object that best matches this description:
"<DESCRIPTION>"
Respond with ONLY a JSON object, no markdown, no extra text:
{"found": true|false, "bbox": [x0, y0, x1, y1], "confidence": 0.0-1.0, "label": "<short name>"}
bbox uses normalized image coordinates in [0, 1]: x0,y0 = top-left, x1,y1 = bottom-right, x to the right, y downward.
The box must tightly enclose only the described object. If the object is not clearly visible, return {"found": false}.
Never guess a location for an object that is not visible.
```

**Robust parsing** (`parse_grounding_text(text) -> GroundingResult`, unit-tested):
- Strip ```` ```json ```` fences; take the first `{...}` block.
- Accept `bbox` or `box` or `box_2d`. If any value is > 1.5, treat the box as a 0–1000 scale and divide by 1000.
- If the key is `box_2d` (Gemini native format), interpret it as `[ymin, xmin, ymax, xmax]`.
- Clamp to [0, 1], ensure x0 < x1 and y0 < y1, reject boxes with area < 0.0001.
- Anything unparseable → `found=False, error="parse"`.

**Mock modes** (for offline development, tests and demos without a key):
- `--mock color` (`mock-color`): parse colour words from the description (`red, orange, yellow, green, blue, purple, pink, white, black, gray/grey/silver`) → HSV range(s) → threshold the frame → largest connected component → bbox. No colour word or no blob → `found=False`. Add an artificial delay (`--mock-delay-ms`, default 400) so the async design is actually exercised.
- `--mock path/to/file.json` (`mock-file`): return the JSON in that file (same schema as the prompt output). This supports the "paste a web-chat grounding answer" workflow. Provide `mocks/example_grounding.json`.

### 4.3 `segmenter_tracker.py`

**Appearance model + mask initialisation** (on each new successful grounding):
1. Convert the normalized bbox to working-resolution pixels; expand by 5 %.
2. Run `cv2.grabCut` with `GC_INIT_WITH_RECT` (3 iterations) **on a crop of the bbox plus a 20 % margin** (keeps it fast). Mask = `GC_FGD | GC_PR_FGD`.
3. Clean the mask (§4.4). If the result is empty or < 10 % of the bbox area, fall back to an ellipse inscribed in the bbox.
4. Build the appearance model as a **ratio histogram**: 2D H-S histogram of the object pixels divided by the H-S histogram of a background ring around the bbox (+ epsilon), normalized to 0–255. This suppresses colours that are also common in the background. For low-saturation objects (median S < 40, e.g. silver or grey items), switch to an H-S-V 3D histogram with V included.
5. Store: object histogram, last mask, last bbox, reference area, colour mode.

**Per-frame propagation** (fast path, every frame):
1. HSV of the working frame → `cv2.calcBackProject` with the model.
2. Search window = last bbox expanded by velocity prediction + 50 %. Run `cv2.CamShift` on the back-projection inside the window (`TERM_CRITERIA` 10 iterations / 1 px).
3. Candidate mask = (back-projection > `BACKPROJ_THRESH`) ∧ (dilated CamShift rotated rect region), then clean (§4.4).
4. Score = mean back-projection inside the mask / 255. A frame is a **good frame** only if: mask area within `[MIN_AREA_FRAC, MAX_AREA_FRAC]` of the frame, area ratio vs. the last good area within `MAX_AREA_RATIO_STEP`, the centroid jump passes the teleport gate (§4.5), and score ≥ 0.25.
5. On a good frame, update the model slowly: `hist = 0.9·hist + 0.1·hist_new` (only from mask pixels) to follow lighting changes without drifting.

**Global search** (only in LOST / REACQUIRING, every 3rd frame to save time):
back-project the whole frame, threshold, clean, choose the connected component whose area is closest to the reference area (within ×3) and whose score is highest. That becomes a REACQUIRING candidate.

### 4.4 Mask cleaning (`clean_mask(mask) -> mask`)

1. `MORPH_OPEN` with a 5×5 ellipse (removes speckle), then `MORPH_CLOSE` with a 7×7 ellipse (fills holes).
2. `cv2.connectedComponentsWithStats` → keep **one** component: the largest one, or when a previous centroid exists, the component maximising `area / (1 + distance_to_predicted_centroid / diag·0.1)`.
3. Fill internal holes (flood-fill from the border and invert, or `findContours` with `RETR_EXTERNAL` + `drawContours(..., FILLED)`).
4. Returns a uint8 0/255 mask. All geometry is computed from this mask, **never** from the VLM bbox.

### 4.5 Geometry (`mask_geometry(mask) -> dict`), pure and unit-tested

From `cv2.moments(mask, binaryImage=True)`:
- `area_px = m00`; `area_pct = 100 · area_px / (W·H)`.
- `centroid_px = (m10/m00, m01/m00)`; `centroid_norm = (cx/W, cy/H)`.
- Orientation from central moments: `θ = 0.5 · atan2(2·mu11, mu20 − mu02)`, converted to degrees in `(-90, 90]`. **Convention (document it in the README):** angle of the major principal axis, measured from the +x image axis, positive = clockwise on screen (because image y points down).
- `bbox = [x, y, w, h]` from `cv2.boundingRect` of the mask's non-zero pixels.
- `obb = cv2.minAreaRect(largest contour)` → `[[cx, cy], [w, h], angle]`, included as `obb` in the output (extra field).
- All coordinates reported in **original frame pixels** (scale back from working resolution).

**Temporal gate & smoothing:**
- Predicted centroid = last centroid + velocity·dt (constant-velocity model).
- Reject as a teleport if `|centroid − predicted| > MAX_JUMP_FRAC · frame_diagonal`. A rejected frame counts as a miss; its mask is not reported (the last good geometry is not repeated either).
- `velocity_px_s` = EMA (α = 0.5) of the frame-to-frame centroid displacement / dt; `displacement_px` = raw displacement since the last good frame.
- Jitter filtering: report the centroid as an EMA (α = 0.6) of the raw centroids; keep the raw value in `centroid_raw_px`.

### 4.6 Tracking state machine

```
         grounding found + good mask                  CONFIRM_FRAMES good frames
  LOST ───────────────────────────────► REACQUIRING ───────────────────────────► TRACKING
   ▲   (or global-search candidate)          │  bad frame / grounding says not found    │
   │                                         ▼                                          │
   └────────── LOST_AFTER_MISSES consecutive bad frames ◄───────────────────────────────┘
```
- Start in `LOST` with a grounding request submitted on frame 0.
- `TRACKING`: good frames. Miss counter resets on every good frame.
- One or more misses while TRACKING → still `TRACKING` until `LOST_AFTER_MISSES` consecutive misses (tolerates brief occlusion), but the geometry is **not** reported for missed frames (`area_px` = 0, `status` stays TRACKING only within the tolerance window; after it, LOST).
- `LOST`: `area_px = 0`, centroid/bbox/orientation = `null`. Submit a grounding request whenever the grounder is idle (rate-limited to one per second).
- `REACQUIRING`: candidate exists (from new grounding or global search) but not yet confirmed; geometry is reported, `status = "REACQUIRING"`.
- If a periodic re-grounding while TRACKING returns `found=false` twice in a row → force `LOST` (drift detection). If it returns a bbox with IoU < 0.2 against the current mask bbox → re-initialise from the grounding bbox (drift correction).

### 4.7 `pipeline.py` — the core API required by TASK.md

```python
class Pipeline:
    def __init__(self, grounder: VisionGrounder, work_width: int = 640, reground_interval_s: float = 3.0): ...
    def process_frame(self, frame_bgr, timestamp_ms: float, description: str) -> dict: ...
```
- **Never blocks**: it polls `grounder.latest()`, decides whether to `submit()` (startup, LOST, periodic interval), and runs the fast path.
- A new grounding result applies only if it is newer than the last applied one. Because it describes an older frame, initialise from its bbox and then immediately run one propagation step on the current frame.
- If the description changes between calls, reset the state and re-ground.
- Returns exactly the record in §5 (plus internal fields prefixed with `_` that the runner strips).

### 4.8 `sources.py`

`open_source(video=None, live=None)` → iterator of `(frame_bgr, timestamp_ms)`:
- `--video path`: `cv2.VideoCapture`; timestamp = `CAP_PROP_POS_MSEC` (fallback: frame_idx / fps × 1000). Processes **every** frame (offline mode).
- `--live <int>`: camera index. `--live <dir>`: sorted image files read one by one (simulated stream, optional `--live-fps` pacing). `--live <url>` (`http(s)://`, `rtsp://`): `cv2.VideoCapture(url)`.
- Live sources use wall-clock timestamps. If processing is slower than the input, always take the newest frame (drop old ones) so latency doesn't grow.

### 4.9 `overlay.py`

Draw on the original-resolution frame: semi-transparent mask fill (alpha 0.4), the cleaned contour, the axis-aligned bbox, the OBB, a centroid crosshair, a principal-axis arrow (length ∝ √area, at angle θ), a status badge (green TRACKING / yellow REACQUIRING / red LOST), the instantaneous FPS and `vlm_sync_age_ms`, and the prompt text truncated to 60 characters.

### 4.10 `runner.py` — CLI

```
python candidate/vision/runner.py --prompt "<plain English>" (--video FILE | --live SRC)
       [--mock color|FILE.json] [--mock-delay-ms 400] [--provider auto|openai|gemini]
       [--out candidate/vision/out] [--no-video] [--preview] [--max-frames N]
       [--work-width 640] [--reground-interval 3.0]
```
- Writes `out/tracks.jsonl` (one line per processed frame) and `out/annotated.mp4` (unless `--no-video`).
- At the end, prints: frames processed, avg FPS, p95 latency (ms), counts per status, and grounding calls made/failed.
- Exit code 0 on success. Ctrl-C stops cleanly and still flushes outputs.

---

## 5. Per-Frame Output Record (`tracks.jsonl`)

Exactly these required keys (TASK.md) — plus the extras listed below:
```json
{"frame_idx": 42, "timestamp_ms": 1400.0, "status": "TRACKING",
 "centroid_px": [312.4, 201.7], "centroid_norm": [0.4881, 0.4202],
 "bbox": [270, 160, 85, 83], "orientation_deg": -27.3,
 "area_px": 5021, "area_pct": 1.63,
 "fps_instant": 48.2, "vlm_sync_age_ms": 1350}
```
Extras: `obb`, `displacement_px`, `velocity_px_s`, `centroid_raw_px`, `latency_ms`, `grounding_source`.
When LOST: `area_px: 0`, `area_pct: 0`, and `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `obb` = `null`.
`vlm_sync_age_ms` = time since the last applied grounding result (`null` if none yet).
`fps_instant` = 1000 / processing latency of this frame (pipeline compute time, excluding I/O and video writing).

---

## 6. Sample Data (`make_sample.py`)

Generate deterministic synthetic clips with `numpy`/OpenCV (fixed RNG seed), 640×480 at 30 fps, ~10 s:
- `out/sample_main.mp4`: textured noisy background (gradient + Gaussian noise + a few static grey and blue shapes as distractors); a **red elongated rectangle (≈ 90×35 px)** moving along a smooth curve while rotating; a **red distractor patch** of different size in a corner (tests component selection); **brief occlusion** (a grey bar passes over the object for ~6 frames); **absence segment** frames 150–209 (object removed entirely); it re-enters from the opposite side afterwards.
- Also write `out/sample_ground_truth.json` with the true centroid / visibility per frame (for the end-to-end test).
- Sample clips are regenerated by tests; commit only the small outputs listed in §3 (not large intermediates). Add `candidate/vision/out/sample_*.mp4` to a `candidate/vision/.gitignore` if larger than 5 MB.

---

## 7. Tests & Benchmark (`test_and_benchmark.py`)

Run: `python candidate/vision/test_and_benchmark.py` → prints PASS/FAIL per test and writes `out/benchmark.json`. Exit code ≠ 0 if any test fails.

1. **Geometry unit test (exact ground truth):** draw a filled rectangle 200×60 px rotated by each angle in {−60°, −30°, 0°, 25°, 45°, 80°} centred at (321.5, 240.25) on a 640×480 canvas with `cv2.fillPoly` (sub-pixel via `shift=4`). Assert: centroid error < 1.0 px; area within 2 % of 12 000; orientation error < 1.0° (handle the 180° ambiguity: compare modulo 180°). Also test a filled ellipse. Also test that `clean_mask` removes 50 random 1–3 px speckles and fills a 10 px hole without moving the centroid > 1 px.
2. **Parser unit test:** `parse_grounding_text` on: plain JSON; fenced ```json; 0–1000 scale; Gemini `box_2d` [ymin, xmin, ymax, xmax]; `{"found": false}`; garbage text → found=False.
3. **End-to-end test (offline, mock-color, real async delay 400 ms):** run the pipeline on `sample_main.mp4` with prompt `"the red rectangle"`. Assert:
   - Starts LOST, reaches TRACKING within the first 30 frames.
   - During visible frames (excluding ±10 frames around transitions): TRACKING ≥ 90 % and median centroid error vs ground truth < 8 px.
   - During the absence segment: `LOST` within `LOST_AFTER_MISSES + 2` frames of the object leaving, `area_px == 0` for all LOST frames (no hallucinated mask).
   - After re-entry: the sequence `LOST → REACQUIRING → TRACKING` appears, within 45 frames.
   - The distractor patch is never selected while tracking (centroid error check covers this).
   - The frame loop never blocks: max per-frame latency < 200 ms even though the mock grounder takes 400 ms.
4. **FPS benchmark:** run the full pipeline (no video writing) on 600 frames of 640×480 input; report average latency, p95 latency, avg FPS, and the CPU model (`platform.processor()` / `/proc/cpuinfo`). Assert avg FPS ≥ 15 and p95 latency ≤ 66 ms. Save it all to `out/benchmark.json`.

Finally run the runner on the sample to produce the committed `out/tracks.jsonl` and `out/annotated.mp4`.

---

## 8. README.md Content (`candidate/vision/README.md`)

Must let the evaluator run it in under 2 minutes:
1. Install: `pip install -r candidate/vision/requirements.txt`
2. Configure the live API (no code edits): `cp candidate/vision/.env.example candidate/vision/.env`, fill it in, or export the variables. Show both provider examples:
   ```
   # OpenAI-compatible
   VISION_API_URL=https://api.openai.com/v1/chat/completions
   VISION_API_KEY=sk-...
   VISION_MODEL=gpt-4o-mini
   # Gemini
   VISION_API_URL=https://generativelanguage.googleapis.com/v1beta
   VISION_API_KEY=...
   VISION_MODEL=gemini-2.0-flash
   ```
   (`VISION_PROVIDER=openai|gemini` optional override.)
3. Run on a video: `python candidate/vision/runner.py --prompt "the silver wrench" --video /path/clip.mp4`
4. Run on a live stream: `--live 0` (webcam), `--live /path/frames_dir`, `--live http://host:port/stream`
5. Offline / no key: add `--mock color` or `--mock candidate/vision/mocks/example_grounding.json`
6. Tests + benchmark: `python candidate/vision/test_and_benchmark.py`
7. Output field reference (§5), the orientation convention, the architecture diagram (§2), measured FPS / p95 from `out/benchmark.json`, and known limitations.

---

## 9. Build Order & Checks (stop after each step and show the output)

| Step | Build | Check |
|---|---|---|
| 1 | `requirements.txt`, `config.py`, `.env.example`, `pip install` | `python -c "import cv2, numpy; print(cv2.__version__)"` |
| 2 | `segmenter_tracker.py`: `clean_mask` + `mask_geometry` | geometry unit test passes |
| 3 | `grounder.py` with parser + mock modes + both providers | parser test passes; mock-color finds the red object in one frame |
| 4 | `make_sample.py` | produces `sample_main.mp4` + ground truth; print frame count |
| 5 | Mask init, propagation, global search, state machine, `pipeline.py` | end-to-end test passes |
| 6 | `sources.py`, `overlay.py`, `runner.py` | runner on sample writes `tracks.jsonl` + `annotated.mp4`; first 3 JSONL lines printed |
| 7 | FPS benchmark | avg FPS ≥ 15 and p95 ≤ 66 ms printed and saved |
| 8 | Live-mode smoke test | `--live out/frames_dir` (dump 100 sample frames to a directory first) runs end to end |
| 9 | Real API smoke test (only if the candidate provides a key) | one real grounding call returns a parsed bbox; otherwise skip and say so |
| 10 | `README.md`, `candidate/notes/level-03-answers.md` | answers to all 4 questions using **measured** numbers |

If a check fails, fix it before moving on. If FPS is under 15: lower `--work-width` to 480, run global search less often, and make sure GrabCut only runs on grounding updates (never per frame).

---

## 10. `level-03-answers.md` Guidance

2–4 sentences per question, using real measured numbers from `out/benchmark.json` and the test output:
1. Hybrid architecture: background grounder thread + non-blocking poll; GrabCut initialisation only on grounding; back-projection + CamShift per frame; measured avg FPS / p95.
2. Mask processing: open/close, best connected component, hole fill; moments for centroid/area/θ, `boundingRect`, `minAreaRect`, EMA jitter filter, teleport gate; verified with the synthetic rotated-rectangle test (state the errors).
3. Failure handling: score + area + teleport gates → misses → LOST after N; `area_px = 0`, no geometry; re-grounding on LOST plus global search → REACQUIRING → TRACKING after confirmation; periodic VLM re-check for drift.
4. Live readiness: exact env vars + command; edge cases: colour-ambiguous scenes (object with the same colours as the background or several identical objects), very low-texture grey objects, fast motion blur, VLM rate limits/latency (mitigated by the async design and the last-good-model fallback).

---

## 11. Definition of Done

- [ ] `python candidate/vision/test_and_benchmark.py` → all PASS, `out/benchmark.json` shows ≥ 15 FPS avg and p95 ≤ 66 ms.
- [ ] `runner.py` works with `--video` and `--live`, with `--mock` and with real env vars, with zero code edits.
- [ ] `out/tracks.jsonl` has all required keys on every line; LOST lines have `area_px: 0` and null geometry.
- [ ] `out/annotated.mp4` shows mask, contour, centroid, orientation arrow, status badge and FPS.
- [ ] No API key in any committed file (`git grep -n "sk-\|AIza"` returns nothing).
- [ ] `README.md` and `candidate/notes/level-03-answers.md` are complete.
