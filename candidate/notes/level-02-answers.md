# Level 2 Engineering Questionnaire Answers

1. **Black Box Design**
   I built a dual-format persistent handover under `candidate/black-box/`: a structured JSON knowledge base (`handover.json`), a human- and LLM-readable summary (`handover.md`), and a queryable Node.js store (`store.js`) supporting `listEntries()`, `queryEntries()`, and `exportHandover()`. Each entry tracks `id`, `source`, `claim`, `status` (`verified`, `outdated`, `false`, `contradicted/incomplete`, `resolved`, `unverified`), `evidence`, `citations`, `supersededBy`, `scenarios`, and `tags` so any fresh session can immediately distinguish verified limits from debunked assumptions without re-reading the raw shift logs.

2. **Contradictions Caught**
   - **Speed cap (`C-06` / `C-15`)**: `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `speedScale` is capped at `0.80`, whereas `packages/robot-model/index.js` (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`), `packages/simulation-engine/index.js`, `docs/API_AND_ROBOT.md`, and direct simulation tests prove `[0.05, 1.0]` is valid (`1.2` fails with `SPEED_LIMIT_EXCEEDED`, `1.0` succeeds).
   - **Station A grasp failure (`C-14`)**: `05_shift_beta_contradiction.md` blamed IK inaccuracy and proposed rewriting `packages/kinematics/index.js`, which is contradicted by `06_raw_fault_trace.json` (`REC-06`: `GRIPPER_SLIP_FAULT` on attempt 1, then `dXY = 9.4 mm` success on attempt 2) and `packages/simulation-engine/index.js` (`graspAttempts <= gripperSlipAttempts`).
   - Also caught `C-03` (outdated `0.28 m` barrier / `z = 0.36 m` clearance assumption superseded by `0.42 m` barriers in `MC-412`) and `F-01` (`seedJoints` alone did not prevent a 180° J4 wrist flip in `efficiency_corridor` when `validateSegment` fell back through `allSolutions`).

3. **Optimization Hypothesis & Result**
   **Hypothesis #1:** Eliminating the 180° J4 wrist-flip fallback via a flip-free first planning pass (`allowFlip = false`, enforcing IK branch continuity and `MAX_LOADED_WRIST_DELTA`) with an `allowFlip = true` fallback, combined with corridor-aware mid-gap heights and `speedScale = 1.0` on free-space transfers, would reduce wasted joint motion and cycle time across the 6-scenario suite while maintaining 100% reliability (`0` collisions, `0` violations).

   | Metric (6 scenarios × 2 runs) | Level 1 Baseline | Current Optimized | Change |
   |---|---:|---:|---:|
   | `avgSimTime` | `8.3554 s` | `8.1065 s` | `-0.2489 s` (`+2.98%` faster) |
   | `avgJointMovement` | `11.0921 rad` (`11.09 rad`) | `9.8576 rad` | `-1.2345 rad` (`+11.13%` less) |
   | `avgPathLength` | `2.2499 m` | `2.2378 m` | `-0.0121 m` (`+0.54%` shorter) |
   | `avgCommandCount` | `11.50` | `11.33` | `-0.17` (`+1.48%` fewer) |
   | Pass rate / collisions | `12/12` / `0` | `12/12` / `0` | Maintained |

4. **Trade-Offs & Continuity**
   Enforcing the flip-free first pass made `efficiency_corridor` ~`1 s` slower (`7.6507 s` → `8.6167 s`, `+0.966 s`) because the arm takes a slightly longer corridor height (`corridor z=0.36`, `13` commands vs `10`), but it cut joint travel in that scenario by `3.59 rad` (`13.7718 rad` → `10.181 rad`, ~`3.6 rad` saved) and produced a net gain across all 6 scenarios (`+2.98%` time, `+11.13%` joint movement). A known risk in `candidate/strategies/routePlanner.js` is the `8 mm` (`0.008 m`) fallback `safetyMargin` in `marginSchedule`: if the strict `0.02 m` pass fails, routes are allowed down to `8 mm` margin, which leaves less buffer against unmodeled geometry or pose uncertainty. Using only `candidate/black-box/handover.md` and `handover.json` (queried via `store.js`), a fresh AI chat immediately recovered the exact robot limits, debunked shift claims, and open/resolved items without re-reading `assessment/level-02/shift-records/`.
