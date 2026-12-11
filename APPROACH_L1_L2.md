# Project ATLAS — Approach for Level 1 & Level 2

> Suggested location in repo: `candidate/notes/APPROACH_L1_L2.md`
> Owner: Shivansh Rao · Branch: `shivansh-rao` · Tooling: GitHub Codespaces + Antigravity CLI
> Scope: Level 1 then Level 2, in sequence. Level 3 (CV) is out of scope for this document.

---

## 0. The Challenge in One Paragraph

ATLAS-6R is a simulated 6-axis arm. The controller stub in `candidate/controller/` does nothing.
**Level 1** = write one generic controller that picks `EM-01` from Station A and places it on Station B
across 5 public scenarios (obstacles, shifted stations, rotated module, sensor noise, gripper slip) with
zero collisions and deterministic results, then validate to unlock Level 2.
**Level 2** = (a) build a persistent "Black Box" shift handover from 7 messy shift logs that separates
verified facts from outdated/false claims with citations, and (b) measurably make the controller faster /
leaner across 6 scenarios (adds `efficiency_corridor`) without breaking safety.

---

## 1. Ground Rules (from README / AGENTS.md / TASK.md)

| Rule | Consequence for us |
|---|---|
| Work only inside `candidate/` | Never edit `packages/` or `scenarios/public/` — grading uses a canonical copy |
| No hardcoded coordinates or waypoints | Everything derived from `scanEnvironment()` at runtime; unseen layouts are tested |
| Deterministic | No `Math.random()`, no `Date.now()` in decisions; fixed iteration order |
| JS `js-module` mode runs in browser too | No `fs`/Node-only imports inside the controller or `candidate/strategies/` |
| `speedScale` in `[0.05, 1.0]` | Clamp every call |
| Release ≤ 45 mm above surface, ≤ 25 mm XY from B centre | Place the **object**, not the TCP, on target |
| Commit `candidate/` + `assessment/results.json` to named branch | Never push to `main`, never open a PR upstream |
| Level 2 files are sealed until L1 passes | Unlock only via `npm run validate -- --level 1` — do not try to decrypt |

---

## 2. Environment Setup (Codespaces)

```bash
node --version            # must be >= 20
git checkout -b shivansh-rao
npm install
npm run diagnostic        # sanity check: 1 IK + collision check + move
npm run test
npm run dev               # Codespaces forwards port 5173 → open in browser for the 3D view
```

**Language choice: JavaScript (`js-module`, the default).** Reasons: same process as the simulator (no
HTTP hop, no 15 s command timeout), works directly in the 3D dashboard, and the planner needs many
cheap `solveIK` / `checkCollision` calls.

---

## 3. Level 1 — Problem Breakdown

### 3.1 Scenarios and what each one is really testing

| Scenario | Obstacle(s) | What breaks a naive controller | Required behaviour |
|---|---|---|---|
| `baseline` | none | Non-determinism | Same metrics on two clean runs |
| `obstacle_barrier` | Box wall 0.42 m tall at `y=0` between A and B | Low straight transfer | Lift **object bottom** above wall top + margin, or route around |
| `obstacle_pillar_shifted` | Cylinder r=0.068, h=0.88 at `(0.54, 0)`; stations shifted; module yaw 30° | "Just go higher" (too tall), hardcoded station coords | Route **around** the column (inner or outer arc), use measured poses/yaw |
| `obstacle_inner_block` | Rack near base `(0.26, 0)` h=0.48 + mid guard `(0.44, 0)` h=0.32; module yaw −0.35 | Hardcoded inner pull-back detours | Pick outer or overhead route automatically |
| `soak_test_fault` | 0.42 m barrier; B shifted +40 mm Y; ±10 mm sensor noise; first grasp slips | Ignoring `closeGripper` result; placing TCP instead of object | Retry on `GRIPPER_SLIP_FAULT`; correct placement using held-object pose |

### 3.2 Facts verified by reading the engine (not guessed)

1. **Sensor noise is a fixed per-object, per-seed offset**, not fresh noise per call
   (`packages/simulation-engine/index.js`, `_sensorOffsets`). Re-reading and averaging does **not** help.
2. Noise is applied **only when the object is not held**. Once grasped, `getObjectPose('EM-01')` is exact.
3. ±10 mm XY error is well inside the 32 mm grasp radius → grasping at the measured centre still succeeds.
4. The slip fault fires on grasp attempt numbers `<= gripperSlipAttempts` (1 in soak). Attempt 2 succeeds.
5. Grasp locks a rigid TCP→object transform. So after grasping, `offset = objectPos − tcpPos` is constant →
   **release TCP target = destination − offset** removes the sensor bias from placement.
6. `checkCollision({fromJoints, toJoints})` sweeps all links, gripper **and the carried box**, and costs no sim time.
7. Custom scenarios in `candidate/experiments/*.json` are loadable by id with `npm run sim -- --scenario <id>`.

### 3.3 Geometry cheat-sheet

- Box: 0.07 × 0.07 × 0.08 m → centre is 0.04 m above its surface.
- Grasp: TCP pointing down, within 32 mm XY / 28 mm Z of box centre → target TCP z = object centre z.
- Release: box bottom ≤ 45 mm above platform `surfaceZ` → target object centre z ≈ `surfaceZ + 0.04 + 0.005`.
- Carrying: box hangs ~0.04 m below TCP → **clearance height for TCP = obstacleTop + 0.04 + margin**.
- Box is square → module yaw is symmetric every π/2; pick grasp yaw = module yaw wrapped to `[−π/4, π/4]`.
- Reach: shoulder at `(0,0,0.32)`, max wrist reach 0.80 m.

---

## 4. Level 1 — Architecture

```
candidate/
├── controller/missionController.js   # orchestration only: sense → plan → execute → verify
├── strategies/
│   ├── geometry.js        # pure math: yaw wrap, polar <-> cartesian, obstacle top heights, distances
│   ├── poses.js           # pre-grasp / grasp / lift / pre-place / place targets from env
│   ├── routePlanner.js    # generate candidate routes, validate with IK + swept collision, rank
│   ├── executor.js        # moveJoints / linear moves with checks, speed clamp, error surfacing
│   └── grasp.js           # close → inspect → slip recovery → retry (bounded)
├── experiments/
│   ├── custom_twin_pillars.json   # our custom scenario (example name)
│   └── baseline_metrics.json      # written by benchmark --save-baseline (before L2 optimisation)
└── notes/
    ├── APPROACH_L1_L2.md
    ├── level-01-answers.md
    └── level-02-answers.md
```

All `strategies/` files are pure ES modules (no `fs`), deterministic, and receive `tools` as an argument.

---

## 5. Level 1 — Algorithm

### 5.1 Mission pipeline

```
1. SENSE      env = scanEnvironment(); obj = getObjectPose('EM-01'); dest = env.destination
2. TARGETS    graspYaw = wrap(obj.yaw, π/2) ; preGrasp = obj.xy @ safeZ ; grasp = obj.xyz
3. PLAN+GO    home → preGrasp  (route planner, empty gripper)
4. DESCEND    linear move down to grasp pose (collision-checked first)
5. GRASP      closeGripper(); verify inspectGripper().holdingObjectId === 'EM-01'
              on GRIPPER_SLIP_FAULT: openGripper(), small lift, re-descend, retry (max 3)
6. CORRECT    held = getObjectPose('EM-01') (exact now) ; offset = held.pos − tcp.pos
              placeTcp = [dest.x − offset.x, dest.y − offset.y, releaseZ − offset.z]
7. LIFT       linear lift to transfer height
8. PLAN+GO    lift pose → prePlace (route planner, WITH carried box)
9. DESCEND    linear down to placeTcp
10. RELEASE   openGripper(); retreat straight up
11. VERIFY    getMissionStatus() → return { success, placementError, metrics, routeUsed }
```

### 5.2 Route planner (the core of Level 1)

Generic sampling over a small, ordered set of route families — every candidate is fully validated
before any motion happens.

1. **Candidate generation** (deterministic order):
   - `direct`: straight transfer at `safeZ` (just above stations).
   - `overhead`: transfer at `z = max(obstacle tops in the corridor) + boxHang + margin`, if reachable.
   - `arc(r, z)`: rotate around the base along a circular arc of radius `r` at height `z`, for
     `r ∈ {inner…outer}` (e.g. 0.30 → 0.75 in steps) and a few heights. This naturally goes around
     columns and racks because the stations sit at ±Y and the base sweep is the arm's cheapest motion.
   - Every route = list of TCP waypoints: `start → (lift) → via points → (lower) → goal`.
2. **Validation** per candidate:
   - `solveIK` each waypoint with `seedJoints = previous waypoint's joints`; try `allSolutions`
     branches in order and keep the first branch whose segment from the previous joints passes
     `checkCollision({fromJoints, toJoints}, { safetyMargin })`.
   - Reject the route on any `UNREACHABLE_POSE`, joint-limit issue, or collision.
3. **Ranking**: lowest estimated cost = Σ max-joint-delta / joint-speed (+0.15 s per move) — this
   approximates sim time and becomes the Level 2 optimisation objective.
4. **Execution**: use `moveJoints(validatedJoints)` (not `moveToPose`) so the **exact branch that was
   collision-checked** is the one executed. Use `moveToPose(..., {mode:'linear'})` only for short vertical
   approach/retreat segments, after checking them.
5. Densify long joint-space segments into 2–4 sub-steps if a swept check fails only because of a
   large wrist/elbow swing.

### 5.3 Safety margins (start conservative, tune in L2)

| Parameter | Start value |
|---|---|
| `safetyMargin` in `checkCollision` | 0.02 m |
| vertical clearance above obstacle top (box bottom) | 0.04 m |
| `speedScale` | 0.7 (≤ 1.0, clamp) |
| release height above surface (box bottom) | 0.005 m |
| grasp retries | 3 |

### 5.4 Milestones (60 min budget)

| # | Milestone | Done when |
|---|---|---|
| M1 | Setup + read API, run diagnostic | `npm run diagnostic` OK |
| M2 | `geometry.js` + `poses.js` + straight pick-and-place | `baseline` passes twice with identical metrics |
| M3 | `routePlanner.js` (direct + overhead) | `obstacle_barrier` passes |
| M4 | arc family + branch selection via `moveJoints` | `obstacle_pillar_shifted`, `obstacle_inner_block` pass |
| M5 | `grasp.js` slip retry + held-offset placement correction | `soak_test_fault --seed 77` passes |
| M6 | Custom scenario in `candidate/experiments/` | passes with `npm run sim` |
| M7 | `npm run validate -- --level 1` → results.json, L2 unlocks | all checks PASS |
| M8 | `npm run benchmark … --save-baseline` (**before any optimisation**) | `baseline_metrics.json` exists |
| M9 | `level-01-answers.md`, commit, push | branch pushed |

### 5.5 Commands

```bash
npm run sim -- --scenario baseline --seed 42
npm run sim -- --scenario obstacle_barrier --seed 42
npm run sim -- --scenario obstacle_pillar_shifted --seed 42
npm run sim -- --scenario obstacle_inner_block --seed 42
npm run sim -- --scenario soak_test_fault --seed 77
npm run sim -- --scenario custom_twin_pillars --seed 42
npm run validate -- --level 1

# Freeze the Level 1 baseline BEFORE touching performance (needed for Level 2 comparison)
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,soak_test_fault --runs 3 --save-baseline

git add candidate/ assessment/results.json
git commit -m "L1: dynamic route planner, slip recovery, noise-safe placement"
git push -u origin shivansh-rao
```

### 5.6 Custom scenario idea

`custom_twin_pillars.json` (copied from `obstacle_pillar_shifted.json`): two tall cylinders, one at
`(0.40, 0.0)` and one at `(0.66, 0.0)`, stations shifted to `x = 0.52`, module yaw `−0.6`. Forces the
planner to find a gap/arc radius that works rather than a single fixed detour.
Also worth trying a layout that **should** break us (e.g. a full-height wall spanning all radii) and noting
it in the questionnaire.

---

## 6. Level 2 — Problem Breakdown (provisional until unlocked)

`assessment/level-02/TASK.md` is sealed. Everything below comes from public sources only
(`cli/validate.js`, `assessment/progress.js`, `candidate/black-box/README.md`). **Re-read the real
TASK.md after unlocking and update this section first.**

### 6.1 What the validator checks for Level 2

1. **100 % pass** on 6 scenarios: `baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`,
   `obstacle_inner_block`, `efficiency_corridor` (new), `soak_test_fault` (seed 100; soak uses 77).
2. **Baseline comparison** (informational): avg `simTime` / `totalJointMovement` vs
   `candidate/experiments/baseline_metrics.json`.
3. **Black Box** under `candidate/black-box/`: persisted handover (`store.js` with
   `BLACK_BOX_STATUS.implemented = true`, and/or ≥ 80-byte files like `handover.json` / `handover.md`)
   that clearly marks **verified** facts vs **outdated / false / contradicted** claims, with **citations**
   to shift records (record IDs) or source files (e.g. `packages/...`).

### 6.2 Part A — The Black Box (shift handover)

Input: 7 messy shift records in `assessment/level-02/shift-records/` (unlocks with L2).

Approach:
1. Read every record; extract each **claim** as one row.
2. For each claim, **verify against ground truth**: the simulator source (`packages/`), scenario JSONs,
   `docs/API_AND_ROBOT.md`, or a quick experiment (`npm run sim`). Never trust a log line on faith.
3. Classify: `verified` · `outdated` (was true, superseded by later record) · `false` (contradicted by
   code/experiment) · `unverified` (cannot check yet).
4. Persist in two forms:
   - `handover.json` — machine-readable entries:
     ```json
     { "id": "C-07", "claim": "...", "status": "verified|outdated|false|unverified",
       "evidence": "what we checked", "citations": ["<record-id>", "packages/robot-model/index.js"],
       "supersededBy": null, "lastChecked": "<date>", "tags": ["gripper", "limits"] }
     ```
   - `handover.md` — human summary for a fresh engineer/agent: current truth first, then known
     falsehoods, open questions, and "how to resume".
5. Implement `store.js` (`saveEntry`, `listEntries`, `queryEntries` by tag/file/scenario,
   `exportHandover`) reading from `handover.json`, and set `BLACK_BOX_STATUS.implemented = true`.

### 6.3 Part B — Efficiency optimisation

Objective: lower avg `simTime` and `totalJointMovement` vs the frozen L1 baseline, **zero new failures**.

Levers, in order of expected payoff:
1. **Fewer moves**: each command costs 0.15 s overhead → merge waypoints, skip `lift`/`via` when the
   direct candidate is collision-free.
2. **Shorter joint travel**: planner already ranks by estimated time — choose IK branches minimising the
   slowest joint's travel; avoid unnecessary J4/J6 flips (use the π/2 yaw symmetry).
3. **Lower transfer heights**: clearance computed from obstacles actually **in the corridor**, not global max.
4. **Speed**: `speedScale` → 1.0 on validated free-space segments; keep slower only near grasp/release if needed.
5. **Tighter margins**: reduce `safetyMargin` stepwise, re-running the full suite each time.

Loop: change one lever → `npm run benchmark -- --scenario <all 6> --runs 3 --compare-baseline` → keep
only if pass rate stays 100 %. Record each experiment (lever, Δtime, Δjoint, risk) in
`level-02-answers.md` as the trade-off log.

### 6.4 Level 2 milestones (55 min budget)

| # | Milestone |
|---|---|
| N1 | Read unlocked TASK.md, QUESTIONNAIRE.md, shift-records; update §6 of this doc |
| N2 | Run all 6 scenarios with the L1 controller; fix `efficiency_corridor` if it fails |
| N3 | Black Box claim table → `handover.json` + `handover.md` + `store.js` |
| N4 | Efficiency loop (levers 1→5) with benchmark compare |
| N5 | `npm run validate -- --level 2` all PASS |
| N6 | `level-02-answers.md`, commit, push |

---

## 7. Antigravity CLI Prompts

Use them in order. Each prompt is self-contained; paste the **Context Prompt** at the start of every new
session (or keep it in the session), then the phase prompt.

### 7.0 Context Prompt (paste first, every session)

```
You are helping me complete Project ATLAS Level 1 and Level 2 in this repo.
Read these files before doing anything: AGENTS.md, README.md, docs/API_AND_ROBOT.md,
assessment/level-01/TASK.md, candidate/notes/APPROACH_L1_L2.md (this is my plan — follow it).

Hard rules:
- Only create/edit files under candidate/. Never modify packages/, scenarios/public/, cli/, or assessment/ (except results.json written by the validator).
- Never attempt to decrypt or read sealed Level 2 files; Level 2 unlocks only via `npm run validate -- --level 1`.
- JavaScript, js-module mode. Controller and candidate/strategies/ must be pure ES modules: no fs, no Math.random, no Date.now in decision logic. Deterministic iteration order.
- No hardcoded scenario coordinates or fixed waypoints; derive everything from tools.scanEnvironment() / getObjectPose().
- speedScale always clamped to [0.05, 1.0].
- After every change, run the relevant `npm run sim -- --scenario <id> --seed <n>` and show me the result line. Do not claim something passes without running it.
- Keep code small, commented, and easy for me to explain in a live review. Work in small steps and stop after each milestone for my review.
```

### 7.1 Prompt — Setup & recon (M1)

```
Milestone M1. Create branch `shivansh-rao` if not already on it, run npm install, npm run diagnostic and npm run test.
Then read packages/robot-tools/index.js and packages/simulation-engine/index.js (read-only) and give me a short
summary of: exact return shapes of solveIK (joints, allSolutions), checkCollision (colliding, contacts, minClearance),
moveJoints, moveToPose linear mode, closeGripper/inspectGripper, getMissionStatus; and confirm whether sensor noise is a
fixed per-seed offset applied only to unheld objects. Do not write controller code yet.
```

### 7.2 Prompt — Baseline pick-and-place (M2)

```
Milestone M2. Create candidate/strategies/geometry.js (yaw wrap to [-π/4, π/4] using the box's π/2 symmetry,
helpers for obstacle top height, polar/cartesian around the base) and candidate/strategies/poses.js
(pre-grasp, grasp, lift, pre-place, place targets computed from env, object pose and destination.surfaceZ,
using box height 0.08 and release with box bottom ~5 mm above surface).
Create candidate/strategies/executor.js: moveTo(jointsTarget) that runs checkCollision on the segment first, then
moveJoints; linearTo(pose) for short vertical moves; every call returns {ok, code, message} and logs failures.
Update candidate/controller/missionController.js to do a simple pick-and-place for baseline using these modules,
and return { success, placementError, metrics } from getMissionStatus.
Run baseline seed 42 twice and confirm identical simTime and totalJointMovement.
```

### 7.3 Prompt — Route planner (M3–M4)

```
Milestones M3–M4. Create candidate/strategies/routePlanner.js following section 5.2 of APPROACH_L1_L2.md:
- generate candidate routes in deterministic order: direct, overhead (height from obstacles in the corridor + 0.04 box hang + margin), and arc(r, z) families around the robot base for a range of radii and heights;
- validate each waypoint with solveIK using seedJoints = previous joints, trying allSolutions branches in order, and checkCollision on each segment with safetyMargin 0.02 (pass carrying=true context only for awareness — the engine already includes the held box);
- densify a segment into sub-steps if needed;
- rank valid routes by estimated time = Σ (0.15 + max_i |Δq_i| / vmax_i), using the joint speed limits from docs/API_AND_ROBOT.md;
- return the chosen route as a list of validated joint vectors plus a label (e.g. "arc r=0.70 z=0.30").
Use it in the controller for both the empty move to pre-grasp and the loaded transfer to pre-place, executing with moveJoints so the checked branch is the executed branch. Call setPlannedPath for the dashboard preview.
Run obstacle_barrier, obstacle_pillar_shifted, obstacle_inner_block (seed 42) and baseline. Report which route label each used.
```

### 7.4 Prompt — Faults & noise (M5)

```
Milestone M5. Create candidate/strategies/grasp.js: closeGripper(); if code is GRIPPER_SLIP_FAULT or
inspectGripper().holdingObjectId !== target, then openGripper(), lift 2–3 cm linearly, re-descend to the grasp pose and
retry, max 3 attempts; surface a clear error if all fail.
In the controller, after a successful grasp read getObjectPose('EM-01') (exact while held), compute
offset = objectPos − tcpPos, and set the release TCP target = destination − offset (z from surfaceZ + 0.04 + 0.005),
so the OBJECT lands on the target despite the ±10 mm sensor offset.
Run soak_test_fault seed 77 and print placementError.xy in mm. Then re-run all five public scenarios to confirm nothing regressed.
```

### 7.5 Prompt — Custom scenario, validate, freeze baseline (M6–M8)

```
Milestones M6–M8. Copy scenarios/public/obstacle_pillar_shifted.json to candidate/experiments/custom_twin_pillars.json,
change id/name, add a second tall cylinder so there are pillars near (0.40, 0) and (0.66, 0), shift stations to x=0.52 and set
module yaw to -0.6. Run it with npm run sim and fix the planner if needed WITHOUT special-casing this scenario.
Then run `npm run validate -- --level 1` and show the full output.
If everything passes, run:
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,soak_test_fault --runs 3 --save-baseline
and confirm candidate/experiments/baseline_metrics.json was written. Do not optimise anything yet.
```

### 7.6 Prompt — Level 1 notes & commit (M9)

```
Milestone M9. Draft candidate/notes/level-01-answers.md answering the 4 questions in assessment/level-01/QUESTIONNAIRE.md,
2–4 sentences each, based ONLY on what the code actually does (cite file names). For question 4 leave a placeholder line
"Verified myself: ___" for me to fill in. Then show me `git status` and the commit command — do not push until I confirm.
```

### 7.7 Prompt — Level 2 recon (N1–N2)

```
Level 2 is now unlocked. Read assessment/level-02/TASK.md, assessment/level-02/QUESTIONNAIRE.md, every file in
assessment/level-02/shift-records/, and scenarios/public/efficiency_corridor.json.
1) Summarise the exact Level 2 requirements and deliverables and list any differences from section 6 of
candidate/notes/APPROACH_L1_L2.md; update that section accordingly.
2) Run efficiency_corridor (seed 100) and all other scenarios with the current controller and report pass/fail and metrics.
Do not change controller code in this step.
```

### 7.8 Prompt — Black Box (N3)

```
Milestone N3. Build the Black Box in candidate/black-box/.
For every shift record, extract each distinct claim. For each claim, check it against ground truth (packages/ source,
scenario JSONs, docs/API_AND_ROBOT.md, or a quick npm run sim experiment) and classify it as verified, outdated
(superseded by a later record — say which), false (contradicted — say by what), or unverified.
Write:
- handover.json: array of { id, claim, status, evidence, citations: [record ids and/or file paths], supersededBy, tags }.
- handover.md: a handover for a fresh engineer/agent: "Current verified truth", "Outdated claims", "False claims",
  "Open questions", "How to resume work", each line with citations.
- store.js: implement saveEntry, listEntries, queryEntries({tag, file, scenario, status}), exportHandover using the
  JSON data (store.js runs only in Node, fs is fine here), and set BLACK_BOX_STATUS.implemented = true.
Show me the claims table before writing the files so I can review the classifications.
```

### 7.9 Prompt — Efficiency loop (N4)

```
Milestone N4. Optimise the controller for lower simTime and totalJointMovement without any loss of pass rate.
Apply ONE lever at a time, in this order: (1) skip unnecessary waypoints/moves, (2) IK branch choice minimising slowest-joint
travel and avoiding J4/J6 flips, (3) obstacle-aware lower transfer heights, (4) speedScale up to 1.0 on validated
free-space segments, (5) reduce safetyMargin stepwise.
After each lever run:
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 3 --compare-baseline
Keep the change only if all scenarios still pass. Append a row per experiment to a table in
candidate/notes/level-02-answers.md: lever, Δ simTime %, Δ joint %, risk/trade-off, kept?
```

### 7.10 Prompt — Validate Level 2 & wrap up (N5–N6)

```
Milestones N5–N6. Run `npm run validate -- --level 2` and show the output. Fix any failing check.
Then complete candidate/notes/level-02-answers.md for assessment/level-02/QUESTIONNAIRE.md based only on what the
code and handover actually contain. Show git status and the commit command; wait for my confirmation before pushing.
```

---

## 8. Personal Checklist Before the Live Review

- [ ] I can explain why `moveJoints` with pre-checked joints is used instead of `moveToPose` for transfers.
- [ ] I can explain why averaging sensor readings does not help, and how held-pose offset correction fixes placement.
- [ ] I can name one obstacle layout that would still break the planner.
- [ ] I personally checked at least one engine detail (e.g. slip fires on attempt ≤ N; noise off when held).
- [ ] `assessment/results.json`, `candidate/`, notes all committed on `shivansh-rao`; no `.env` committed.
