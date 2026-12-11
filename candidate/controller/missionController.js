/**
 * PROJECT ATLAS — Candidate Mission Controller (Milestone M5: Slip Recovery & Offset Placement)
 *
 * Pure ES module (no fs, no Math.random, no Date.now).
 * Derives all poses and routes dynamically from tools.scanEnvironment() and tools.getObjectPose().
 */

import { computePickAndPlacePoses } from '../strategies/poses.js';
import { createExecutor } from '../strategies/executor.js';
import { planRoute } from '../strategies/routePlanner.js';
import { graspWithRetry } from '../strategies/grasp.js';

const DEFAULT_SPEED_SCALE = 0.7;
const DEFAULT_SAFETY_MARGIN = 0.02;

function failResult(env, context, stage, res, tools, exec, routesUsed) {
  const status = tools.getMissionStatus().data;
  return {
    controller: 'atlas-l1-m5',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    failedStage: stage,
    routesUsed,
    error: { code: res.code, message: res.message, details: res.details || null },
    executorFailures: exec.getFailureLogs(),
    success: status.success,
    placementError: status.placementError,
    metrics: status.metrics,
    missionStatus: status,
  };
}

/**
 * Execute an already-validated joint path via moveJoints so the exact checked IK branch runs.
 */
function executeJointRoute(exec, route) {
  for (const joints of route.jointsPath) {
    const res = exec.moveTo(joints, { safetyMargin: route.safetyMarginUsed });
    if (!res.ok) return res;
  }
  return { ok: true, code: 'OK', message: 'OK' };
}

/**
 * Compute release TCP targets so the HELD OBJECT center lands on destination,
 * eliminating bounded sensor uncertainty captured during the initial pick.
 */
function computeCorrectedPlacePoses(env, poses, heldObj, tcpPose) {
  const rawOffset = [
    heldObj.position[0] - tcpPose.position[0],
    heldObj.position[1] - tcpPose.position[1],
    heldObj.position[2] - tcpPose.position[2],
  ];

  // Rotate XY offset if wrist yaw changes between grasp and release
  const dyaw = poses.placeYaw - poses.graspYaw;
  const c = Math.cos(dyaw);
  const s = Math.sin(dyaw);
  const offset = [
    rawOffset[0] * c - rawOffset[1] * s,
    rawOffset[0] * s + rawOffset[1] * c,
    rawOffset[2],
  ];

  const destPos = env.destination.position;
  const approachDeltaZ = poses.prePlace.position[2] - poses.place.position[2];
  const placePos = [
    destPos[0] - offset[0],
    destPos[1] - offset[1],
    poses.releaseCenterZ - offset[2],
  ];
  const prePlacePos = [
    placePos[0],
    placePos[1],
    placePos[2] + approachDeltaZ,
  ];

  return {
    offset,
    place: { position: placePos, yaw: poses.placeYaw },
    prePlace: { position: prePlacePos, yaw: poses.placeYaw },
  };
}

/**
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetId = env.destination.targetObjectId;
  const objRes = tools.getObjectPose(targetId);
  const exec = createExecutor(tools, {
    speedScale: DEFAULT_SPEED_SCALE,
    safetyMargin: DEFAULT_SAFETY_MARGIN,
  });
  const routesUsed = { approach: null, transfer: null };

  if (!objRes.ok) {
    return failResult(env, context, 'sense_object', objRes, tools, exec, routesUsed);
  }

  const obj = objRes.data;
  const poses = computePickAndPlacePoses(env, obj);
  const initPose = tools.getEndEffectorPose().data;

  // 1. Plan & execute empty approach route: home -> preGrasp
  const approachRoute = planRoute(tools, {
    startJoints: tools.getJointPositions().data,
    startPose: { position: initPose.position, yaw: poses.graspYaw },
    goalPose: poses.preGrasp,
    obstacles: env.obstacles,
    carrying: false,
    safetyMargin: DEFAULT_SAFETY_MARGIN,
    speedScale: DEFAULT_SPEED_SCALE,
    boxHeight: poses.boxHeight,
  });
  if (!approachRoute.ok) {
    return failResult(env, context, 'plan_approach', approachRoute, tools, exec, routesUsed);
  }
  routesUsed.approach = approachRoute.label;
  tools.setPlannedPath([...approachRoute.waypoints, poses.grasp.position]);

  let res = executeJointRoute(exec, approachRoute);
  if (!res.ok) return failResult(env, context, 'move_pre_grasp', res, tools, exec, routesUsed);

  // 2. Linearly descend to grasp pose and grasp with slip recovery
  res = exec.linearTo(poses.grasp);
  if (!res.ok) return failResult(env, context, 'descend_grasp', res, tools, exec, routesUsed);

  const graspRes = graspWithRetry(tools, exec, {
    targetObjectId: targetId,
    graspPose: poses.grasp,
    maxAttempts: 3,
    retryLift: 0.025,
  });
  if (!graspRes.ok) {
    return failResult(env, context, 'close_gripper', graspRes, tools, exec, routesUsed);
  }

  // 3. Read exact held-object pose to compensate for any pre-grasp sensor offset
  const heldObj = tools.getObjectPose(targetId).data;
  const graspTcp = tools.getEndEffectorPose().data;
  const corrected = computeCorrectedPlacePoses(env, poses, heldObj, graspTcp);

  // 4. Linearly lift to transfer height
  res = exec.linearTo(poses.lift);
  if (!res.ok) return failResult(env, context, 'lift_after_grasp', res, tools, exec, routesUsed);

  // 5. Plan & execute loaded transfer route: lift -> corrected prePlace
  const liftPose = tools.getEndEffectorPose().data;
  const transferRoute = planRoute(tools, {
    startJoints: tools.getJointPositions().data,
    startPose: { position: liftPose.position, yaw: poses.graspYaw },
    goalPose: corrected.prePlace,
    obstacles: env.obstacles,
    carrying: true,
    safetyMargin: DEFAULT_SAFETY_MARGIN,
    speedScale: DEFAULT_SPEED_SCALE,
    boxHeight: poses.boxHeight,
  });
  if (!transferRoute.ok) {
    return failResult(env, context, 'plan_transfer', transferRoute, tools, exec, routesUsed);
  }
  routesUsed.transfer = transferRoute.label;
  tools.setPlannedPath([
    ...approachRoute.waypoints,
    poses.grasp.position,
    ...transferRoute.waypoints,
    corrected.place.position,
  ]);

  res = executeJointRoute(exec, transferRoute);
  if (!res.ok) return failResult(env, context, 'move_pre_place', res, tools, exec, routesUsed);

  // 6. Linearly descend to corrected release pose, open gripper, and retreat vertically
  res = exec.linearTo(corrected.place);
  if (!res.ok) return failResult(env, context, 'descend_place', res, tools, exec, routesUsed);

  res = tools.openGripper();
  if (!res.ok) return failResult(env, context, 'open_gripper', res, tools, exec, routesUsed);

  res = exec.linearTo(corrected.prePlace);
  if (!res.ok) return failResult(env, context, 'retreat_after_place', res, tools, exec, routesUsed);

  const status = tools.getMissionStatus().data;
  console.log(
    `Routes: approach="${routesUsed.approach}", transfer="${routesUsed.transfer}" | graspAttempts=${graspRes.attempts} | placementError.xy=${(status.placementError.xy * 1000).toFixed(2)}mm`
  );

  return {
    controller: 'atlas-l1-m5',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    routesUsed,
    graspAttempts: graspRes.attempts,
    success: status.success,
    placementError: status.placementError,
    metrics: status.metrics,
    missionStatus: status,
  };
}

export default runMission;
