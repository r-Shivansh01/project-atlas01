/**
 * Fault-resilient grasping helper for ATLAS-6R.
 * Verifies closeGripper() and inspectGripper() and recovers from transient GRIPPER_SLIP_FAULT.
 */

const DEFAULT_MAX_ATTEMPTS = 3;
const DEFAULT_RETRY_LIFT = 0.025; // 2.5 cm vertical lift before re-descending

/**
 * Attempt to grasp `targetObjectId` at `graspPose`, retrying up to `maxAttempts` times
 * on GRIPPER_SLIP_FAULT or failed grasp verification.
 */
export function graspWithRetry(tools, exec, options = {}) {
  const {
    targetObjectId,
    graspPose,
    maxAttempts = DEFAULT_MAX_ATTEMPTS,
    retryLift = DEFAULT_RETRY_LIFT,
  } = options;

  let lastRes = { ok: false, code: 'GRASP_FAILED', message: 'No grasp attempted.' };

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const graspRes = tools.closeGripper();
    const gripper = tools.inspectGripper().data;

    if (graspRes.ok && gripper.holdingObjectId === targetObjectId) {
      return {
        ok: true,
        code: 'OK',
        message: 'OK',
        attempts: attempt,
        data: graspRes.data,
      };
    }

    lastRes = graspRes.ok
      ? {
          ok: false,
          code: 'OBJECT_NOT_HELD',
          message: `closeGripper returned OK but holdingObjectId is "${gripper.holdingObjectId}" instead of "${targetObjectId}".`,
        }
      : graspRes;

    if (attempt < maxAttempts) {
      const openRes = tools.openGripper();
      if (!openRes.ok) {
        return {
          ok: false,
          code: openRes.code,
          message: `Failed to reopen gripper during slip recovery (attempt ${attempt}): ${openRes.message}`,
          attempts: attempt,
          details: openRes.details || null,
        };
      }

      const liftPose = {
        ...graspPose,
        position: [
          graspPose.position[0],
          graspPose.position[1],
          graspPose.position[2] + retryLift,
        ],
      };
      const liftRes = exec.linearTo(liftPose);
      if (!liftRes.ok) {
        return {
          ok: false,
          code: liftRes.code,
          message: `Failed recovery lift on attempt ${attempt}: ${liftRes.message}`,
          attempts: attempt,
          details: liftRes.details || null,
        };
      }

      const descendRes = exec.linearTo(graspPose);
      if (!descendRes.ok) {
        return {
          ok: false,
          code: descendRes.code,
          message: `Failed recovery re-descent on attempt ${attempt}: ${descendRes.message}`,
          attempts: attempt,
          details: descendRes.details || null,
        };
      }
    }
  }

  return {
    ok: false,
    code: lastRes.code || 'GRASP_FAILED',
    message: `Grasp failed for "${targetObjectId}" after ${maxAttempts} attempts (${lastRes.code}): ${lastRes.message}`,
    attempts: maxAttempts,
    details: lastRes.details || null,
  };
}
