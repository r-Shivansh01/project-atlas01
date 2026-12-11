/**
 * Derive pick-and-place target TCP poses dynamically from environment scan and object pose.
 * No hardcoded scenario coordinates.
 */

import { wrapBoxYaw } from './geometry.js';

export const DEFAULT_BOX_HEIGHT = 0.08;
export const DEFAULT_APPROACH_HEIGHT = 0.18;
export const DEFAULT_RELEASE_CLEARANCE = 0.005; // 5 mm above surface (limit is 45 mm)

/**
 * Compute preGrasp, grasp, lift, prePlace, and place TCP targets for a target object.
 *
 * @param {object} env - Result of tools.scanEnvironment().data
 * @param {object} obj - Result of tools.getObjectPose(id).data
 * @param {{ approachHeight?: number, releaseClearance?: number, transferZ?: number }} [options]
 */
export function computePickAndPlacePoses(env, obj, options = {}) {
  const dest = env.destination;
  const boxHeight = obj.size?.[2] ?? DEFAULT_BOX_HEIGHT;
  const approachHeight = options.approachHeight ?? DEFAULT_APPROACH_HEIGHT;
  const releaseClearance = options.releaseClearance ?? DEFAULT_RELEASE_CLEARANCE;

  // Use square-box pi/2 symmetry to minimize wrist twist
  const graspYaw = wrapBoxYaw(obj.yaw || 0);
  const placeYaw = dest.yawTolerance != null
    ? wrapBoxYaw(dest.yaw || 0)
    : graspYaw;

  const [ox, oy, oz] = obj.position;
  const [dx, dy] = dest.position;

  // Target object center height on release: surfaceZ + boxHeight/2 + 5 mm clearance
  const surfaceZ = dest.surfaceZ ?? (dest.position[2] - boxHeight * 0.5);
  const releaseCenterZ = surfaceZ + boxHeight * 0.5 + releaseClearance;

  const preGraspZ = oz + approachHeight;
  const prePlaceZ = releaseCenterZ + approachHeight;
  const liftZ = options.transferZ ?? Math.max(preGraspZ, prePlaceZ);

  return {
    graspYaw,
    placeYaw,
    boxHeight,
    releaseCenterZ,
    preGrasp: { position: [ox, oy, preGraspZ], yaw: graspYaw },
    grasp: { position: [ox, oy, oz], yaw: graspYaw },
    lift: { position: [ox, oy, liftZ], yaw: graspYaw },
    prePlace: { position: [dx, dy, prePlaceZ], yaw: placeYaw },
    place: { position: [dx, dy, releaseCenterZ], yaw: placeYaw },
  };
}
