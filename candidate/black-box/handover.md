# ATLAS-6R Shift Handover — Black Box Summary

> Generated from `assessment/level-02/shift-records/` and verified against `packages/`, `scenarios/public/`, `docs/API_AND_ROBOT.md`, `candidate/`, and simulation runs. Machine-readable entries live in `candidate/black-box/handover.json` and are queryable via `candidate/black-box/store.js`.

## Current verified truth

- **Tool geometry (`dTool`)**: `dTool = 0.14 m` from wrist center to TCP (`C-01`, `01_shift_alpha_log.md`, `packages/robot-model/index.js#L34`).
- **Carried module clearance**: `EM-01` is `0.07 × 0.07 × 0.08 m`; `packages/collision-engine/index.js#L559-L608` sweeps the carried module OBB (`buildCarriedObjectOBB`), so TCP must clear obstacle tops by `>= 0.04 m` plus safety margin (`C-02`, `01_shift_alpha_log.md`).
- **Release height safety**: Releasing `EM-01` more than `45 mm` above the supporting surface triggers `UNSAFE_DROP_HEIGHT` and increments `constraintViolationCount` (`C-04`, `01_shift_alpha_log.md`, `packages/simulation-engine/index.js#L1015-L1029`).
- **Speed limit**: `speedScale = 1.2` fails with `SPEED_LIMIT_EXCEEDED`; valid range is `[0.05, 1.0]` (`C-05`, `REC-02`, `packages/robot-model/index.js#L112-L113`, `packages/simulation-engine/index.js#L557`).
- **IK branch sorting & `seedJoints`**: Without `seedJoints`, `solveIK` defaults to `ROBOT_MODEL.homeJoints` and sorts branches by `jointSpaceDistance(branch, seedJoints)` (`C-07`, `REC-03`, `packages/kinematics/index.js#L393-L395,L537`). Passing `{ seedJoints: prevJoints }` prevents unforced ~180° J4/J6 flips when the primary branch is collision-free (`C-08`, `REC-03` — note `REC-03`'s `~1.1 rad` figure on `obstacle_pillar_shifted` seed 42 is reported, not locally reproduced).
- **Sensor uncertainty bounds & grasp envelope**: `ROBOT_MODEL.gripper.graspRadiusXY = 0.032 m` (`packages/robot-model/index.js#L97`); engine noise is a fixed per-object, per-seed offset applied only when `!obj.held`, with actual bounds `<= 0.010 m` XY + `<= 0.0025 m` Z (`packages/simulation-engine/index.js#L178-L191,L391-L397`, `scenarios/public/soak_test_fault.json`). `MC-412`'s `<= 0.012 m` is a loose upper bound (`C-10`, `C-11`, `MC-412`).
- **Slip fault behavior**: `GRIPPER_SLIP_FAULT` triggers deterministically for `graspAttempts <= gripperSlipAttempts` (`1` in `soak_test_fault.json`); opening jaws and retrying `closeGripper()` succeeds without touching `packages/kinematics/index.js` (`C-12`, `C-16`, `MC-412`, `REC-06`, `packages/simulation-engine/index.js#L917-L959` — consistent with engine logic; local `soak_test_fault` seed 77 also slipped on attempt #1 and grasped on attempt #2 at `dXY=2.1mm`, `dZ=1.0mm`).
- **Resolved questions (`REC-07`)**:
  - `C-17` (`resolved`): `candidate/controller/missionController.js#L131-L139` + `candidate/strategies/grasp.js` detect `GRIPPER_SLIP_FAULT` / `inspectGripper()` and retry (`soak_test_fault` seed 77 and seeds 100–102 pass with `graspAttempts=2`).
  - `C-18` (`resolved`): Naive TCP placement without offset correction errs by up to `~10 mm` XY; `computeCorrectedPlacePoses` (`candidate/controller/missionController.js#L48-L83`) subtracts exact held `localOffset` (noise disabled while held per `packages/simulation-engine/index.js#L393-L396`), achieving `placementError.xy = 0.00 mm` across seed 77 and seeds 100–102.

## Outdated claims

- **`C-03` (`01_shift_alpha_log.md`)**: Claim that `baffle_main` top height is `0.28 m` and `z = 0.36 m` TCP clearance always clears any central barrier is **outdated** (superseded by `MC-412`: `0.42 m` barriers in `scenarios/public/obstacle_barrier.json` and `scenarios/public/soak_test_fault.json`, plus `0.48 m` rack in `obstacle_inner_block.json` and `0.88 m` column in `obstacle_pillar_shifted.json`).
- **`C-13` (`04_maintenance_change_order.txt` / `MC-412`)**: Claim that `GRIPPER_SLIP_FAULT` recovery is `NOT YET IMPLEMENTED in candidate/controller/missionController.js` is **outdated** (superseded by Level 1 implementation in `candidate/controller/missionController.js#L131-L139` and `candidate/strategies/grasp.js`).

## False/contradicted claims

- **`C-06` (`02_experiment_speed_cap.json` / `REC-02`) & `C-15` (`05_shift_beta_contradiction.md`)**: Claim that safe maximum `speedScale` is `0.80` is **false** — contradicted by `ROBOT_MODEL.timing.maxSpeedScale = 1.0` (`packages/robot-model/index.js#L112`), `packages/simulation-engine/index.js#L557`, `docs/API_AND_ROBOT.md` (`[0.05, 1.0]`), and sim test (`speedScale=1.0 -> OK`).
- **`C-14` (`05_shift_beta_contradiction.md`)**: Claim that Station A `closeGripper()` failure came from IK inaccuracy or out-of-envelope pose requiring a rewrite of `packages/kinematics/index.js` is **false** — contradicted by `06_raw_fault_trace.json` (`REC-06`: `GRIPPER_SLIP_FAULT`, retry `dXY=9.4 mm`) and `packages/simulation-engine/index.js#L917-L935`; also `packages/` must not be modified (`AGENTS.md`).
- **`F-01` (own experiment, `efficiency_corridor` seed 100)**: **`contradicted/incomplete`** qualification to `03_experiment_ik_flip.md` (`REC-03`): passing `seedJoints` alone does NOT prevent a 180° J4 wrist flip when the nearest IK branch collides. On `efficiency_corridor` seed 100 transfer step 6, `front/up/positive` collided with `lower_baffle` (`minClearance = -0.00506 m` at `margin = 0.02`), so `validateSegment` (`candidate/strategies/routePlanner.js`) fell back via `allSolutions` to `front/up/negative`, flipping J4 by `3.1416 rad` (`8.2122 rad` total on step 6). **Fixed** in `candidate/strategies/routePlanner.js` by running a flip-free first planning pass (`allowFlip = false`, enforcing branch continuity and `MAX_LOADED_WRIST_DELTA`) with a flip fallback (`allowFlip = true`).

## Workcell changes

- Central partition replaced by `0.42 m` barrier (`MC-412`, `scenarios/public/obstacle_barrier.json`, `scenarios/public/soak_test_fault.json`).
- Processing Station B shifted `+40 mm` along `+Y` (`0.34 -> 0.38 m`) with bounded unheld sensor uncertainty enabled (`MC-412`, `scenarios/public/soak_test_fault.json`).
- Level 2 added `scenarios/public/efficiency_corridor.json`: `lower_baffle` (`z ∈ [0, 0.28]`) + `overhead_duct` (`z ∈ [0.62, 0.74]`) creating a mid-height corridor (`z ∈ [0.28, 0.62]`) and side arc routes.

## Relevant code files

- `candidate/controller/missionController.js` — main mission pipeline, `computeCorrectedPlacePoses` (`#L48-L83`), slip recovery integration (`#L131-L139`).
- `candidate/strategies/routePlanner.js` — deterministic candidate generation (`direct`, `overhead`, `arc`) and `validateSegment` (`#L189-L232`).
- `candidate/strategies/grasp.js` — `graspWithRetry` (`GRIPPER_SLIP_FAULT` / `inspectGripper()` retry).
- `candidate/strategies/poses.js`, `candidate/strategies/geometry.js`, `candidate/strategies/executor.js` — target poses, math helpers, collision-checked move wrappers.
- `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js` — read-only canonical robot limits, IK, collision OBB, and fault/noise physics.

## Open items & next actions

1. **Unverified (`C-19`, `REC-07` Q3)**: Test simultaneous combination of tall/raised obstacles, shifted source & destination stations, bounded sensor noise, and `GRIPPER_SLIP_FAULT` by creating `candidate/experiments/custom_combined_faults.json` and running `npm run sim`.
2. **Capture 6-scenario baseline [DONE]**: Saved in `candidate/experiments/baseline_metrics.json` across all 6 scenarios (frozen; do not re-run `--save-baseline`).
3. **Efficiency optimization (Part B)**: Wrist-flip fallback in `efficiency_corridor` (`F-01`) fixed via flip-free first pass (`allowFlip = false`) with flip fallback (`allowFlip = true`), alongside corridor-aware heights and `speedScale = 1.0` on free-space segments (`--compare-baseline` verified).
4. **Segment `minClearance` [RESOLVED]**: `minObservedClearance` for the carried box comes from the SAT first-separating-axis gap (`packages/collision-engine/index.js` `obbToOBBOverlap`), which underestimates true distance; `0.2 mm` / `1.8 mm` readings are artifacts; `colliding` is exact. No threshold added.

## How to resume

1. Read `candidate/black-box/handover.md` (this file) or query `candidate/black-box/store.js` (`listEntries()`, `queryEntries(...)`, `exportHandover()`).
2. Run `npm run sim -- --scenario efficiency_corridor --seed 100` and `npm run sim -- --scenario soak_test_fault --seed 77` to confirm current pass state.
3. Proceed with the next actions above (`baseline_metrics.json`, `custom_combined_faults.json`, efficiency loop, then `npm run validate -- --level 2`).
