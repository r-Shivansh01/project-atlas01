/**
 * Collision-checked motion execution helpers for ATLAS-6R.
 * Pre-validates segments with checkCollision before committing motion,
 * clamps speedScale to [0.05, 1.0], and returns uniform { ok, code, message } results.
 */

import { clampSpeedScale, distance3D } from './geometry.js';

const DEFAULT_SAFETY_MARGIN = 0.02;
const LINEAR_STEP_SIZE = 0.015; // matches SimulationEngine linear discretization

/**
 * Create an executor bound to `tools` with shared safety defaults and failure logging.
 */
export function createExecutor(tools, options = {}) {
  const defaultSpeedScale = clampSpeedScale(options.speedScale);
  const defaultSafetyMargin = options.safetyMargin ?? DEFAULT_SAFETY_MARGIN;
  const logs = [];

  function recordFailure(action, code, message, details = null) {
    const entry = { action, ok: false, code, message, ...(details ? { details } : {}) };
    logs.push(entry);
    return entry;
  }

  /**
   * Collision-check a joint-space segment from current joints to `jointsTarget`,
   * then execute via tools.moveJoints.
   */
  function moveTo(jointsTarget, moveOptions = {}) {
    const speedScale = clampSpeedScale(moveOptions.speedScale ?? defaultSpeedScale);
    const safetyMargin = moveOptions.safetyMargin ?? defaultSafetyMargin;

    const fromJoints = tools.getJointPositions().data;
    const col = tools.checkCollision(
      { fromJoints, toJoints: jointsTarget },
      { safetyMargin }
    );
    if (!col.ok) {
      return recordFailure('moveTo', col.code, col.message, col.details);
    }
    if (col.data.colliding) {
      const c0 = col.data.firstCollision?.contacts?.[0];
      const msg = c0
        ? `Pre-check blocked move: "${c0.link}" near "${c0.obstacle}" (clearance=${c0.clearance.toFixed(4)}m).`
        : 'Pre-check detected collision on joint segment.';
      return recordFailure('moveTo', 'COLLISION_DETECTED', msg, col.data.firstCollision);
    }

    const res = tools.moveJoints(jointsTarget, { speedScale });
    if (!res.ok) {
      return recordFailure('moveTo', res.code, res.message, res.details);
    }
    return { ok: true, code: 'OK', message: 'OK', data: res.data };
  }

  /**
   * Pre-validate a Cartesian straight-line path using IK + swept collision checks,
   * then execute via tools.moveToPose(..., { mode: 'linear' }).
   */
  function linearTo(targetPose, moveOptions = {}) {
    const speedScale = clampSpeedScale(moveOptions.speedScale ?? defaultSpeedScale);
    // Vertical approach/lift/place moves start or end within mm of a station surface,
    // so pre-check with 0 safetyMargin (the engine still enforces exact non-penetration).
    const safetyMargin = moveOptions.safetyMargin ?? 0;

    const startPose = tools.getEndEffectorPose().data;
    const pStart = startPose.position;
    const pEnd = targetPose.position;
    const dist = distance3D(pStart, pEnd);
    const steps = Math.max(2, Math.ceil(dist / LINEAR_STEP_SIZE));

    let prevQ = tools.getJointPositions().data;
    for (let k = 1; k <= steps; k++) {
      const u = k / steps;
      const interpPos = [
        pStart[0] + (pEnd[0] - pStart[0]) * u,
        pStart[1] + (pEnd[1] - pStart[1]) * u,
        pStart[2] + (pEnd[2] - pStart[2]) * u,
      ];
      const ik = tools.solveIK(
        { ...targetPose, position: interpPos },
        { seedJoints: prevQ }
      );
      if (!ik.ok) {
        return recordFailure('linearTo', ik.code, ik.message, ik.details);
      }
      const col = tools.checkCollision(
        { fromJoints: prevQ, toJoints: ik.data.joints },
        { safetyMargin }
      );
      if (!col.ok) {
        return recordFailure('linearTo', col.code, col.message, col.details);
      }
      if (col.data.colliding) {
        const c0 = col.data.firstCollision?.contacts?.[0];
        const msg = c0
          ? `Pre-check blocked linear move at step ${k}/${steps}: "${c0.link}" near "${c0.obstacle}".`
          : `Pre-check detected collision during linear move at step ${k}/${steps}.`;
        return recordFailure('linearTo', 'COLLISION_DETECTED', msg, col.data.firstCollision);
      }
      prevQ = ik.data.joints;
    }

    const res = tools.moveToPose(targetPose, { mode: 'linear', speedScale });
    if (!res.ok) {
      return recordFailure('linearTo', res.code, res.message, res.details);
    }
    return { ok: true, code: 'OK', message: 'OK', data: res.data };
  }

  return {
    moveTo,
    linearTo,
    getFailureLogs: () => [...logs],
  };
}
