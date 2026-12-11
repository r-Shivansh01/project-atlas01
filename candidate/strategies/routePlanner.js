/**
 * Deterministic collision-free route planner for ATLAS-6R.
 *
 * Generates candidate routes in fixed order:
 *   1. direct
 *   2. overhead (computed from obstacles in the transfer corridor + box hang + margin)
 *   3. arc(r, z) around the robot base across deterministic radii & heights
 *
 * Every waypoint is solved with solveIK(seedJoints = prevJoints) trying allSolutions
 * branches in order and validated with swept checkCollision before any motion executes.
 */

import {
  cartesianToPolar,
  clampSpeedScale,
  distance3D,
  getCorridorObstacleTop,
  getObstacleBounds,
  polarToCartesian,
} from './geometry.js';

const DEFAULT_JOINT_VELOCITIES = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const MOVE_COMMAND_OVERHEAD = 0.15;
const BASE_RADII = [0.25, 0.31, 0.37, 0.43, 0.49, 0.54, 0.60, 0.66, 0.72];
const BASE_HEIGHTS = [0.24, 0.34, 0.46, 0.58];

function normalizeAngle(theta) {
  let a = ((theta + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (a <= -Math.PI) a += 2 * Math.PI;
  return a;
}

function getJointMaxVelocities(tools) {
  const spec = typeof tools.getRobotSpec === 'function' ? tools.getRobotSpec() : null;
  if (spec && Array.isArray(spec.joints) && spec.joints.length === 6) {
    return spec.joints.map((j) => j.maxVelocity);
  }
  return DEFAULT_JOINT_VELOCITIES;
}

/**
 * Estimate execution time for a joint trajectory: sum of (0.15 + max_i |dq_i| / (vmax_i * speedScale)).
 */
function estimateJointPathTime(startJoints, jointsPath, vmax, speedScale) {
  let total = 0;
  let prev = startJoints;
  for (const next of jointsPath) {
    let maxRatio = 0;
    for (let i = 0; i < 6; i++) {
      const dq = Math.abs(next[i] - prev[i]);
      const ratio = dq / (vmax[i] * speedScale);
      if (ratio > maxRatio) maxRatio = ratio;
    }
    total += MOVE_COMMAND_OVERHEAD + maxRatio;
    prev = next;
  }
  return total;
}

/**
 * Build deterministic, deduplicated candidate radii combining base grid and obstacle gaps.
 */
function buildCandidateRadii(obstacles = []) {
  const raw = [...BASE_RADII];
  const obsRadii = [];
  for (const obs of obstacles) {
    const b = getObstacleBounds(obs);
    const r = Math.hypot(b.center[0], b.center[1]);
    obsRadii.push(r);
    raw.push(r - b.radiusXY - 0.08, r + b.radiusXY + 0.08);
  }
  obsRadii.sort((a, b) => a - b);
  for (let i = 1; i < obsRadii.length; i++) {
    raw.push((obsRadii[i - 1] + obsRadii[i]) * 0.5);
  }

  const filtered = raw
    .filter((r) => Number.isFinite(r) && r >= 0.22 && r <= 0.76)
    .sort((a, b) => a - b);

  const unique = [];
  for (const r of filtered) {
    if (unique.length === 0 || Math.abs(r - unique[unique.length - 1]) >= 0.025) {
      unique.push(Number(r.toFixed(3)));
    }
  }
  return unique;
}

/**
 * Build deterministic, deduplicated candidate heights.
 */
function buildCandidateHeights(startZ, goalZ, extraZ = []) {
  const raw = [Math.max(startZ, goalZ), startZ, goalZ, ...BASE_HEIGHTS, ...extraZ]
    .filter((z) => Number.isFinite(z) && z >= 0.12 && z <= 0.92)
    .sort((a, b) => a - b);

  const unique = [];
  for (const z of raw) {
    if (unique.length === 0 || Math.abs(z - unique[unique.length - 1]) >= 0.03) {
      unique.push(Number(z.toFixed(3)));
    }
  }
  return unique;
}

/**
 * Generate candidate routes in deterministic order: direct, overhead, and arc(r, z).
 */
function generateCandidates({ startPos, startYaw, goalPose, obstacles, carrying, safetyMargin, boxHeight }) {
  const candidates = [];
  const goalPos = goalPose.position;
  const goalYaw = goalPose.yaw ?? startYaw;

  // 1. Direct route
  candidates.push({
    label: 'direct',
    waypoints: [goalPose],
  });

  // 2. Overhead route(s) derived from corridor obstacle heights
  const corridorTop = getCorridorObstacleTop(obstacles, startPos, goalPos, 0.18);
  const boxHang = carrying ? boxHeight * 0.5 : 0;
  if (corridorTop > 0) {
    const clearances = [0.04, 0.08, 0.12];
    const midX = (startPos[0] + goalPos[0]) * 0.5;
    const midY = (startPos[1] + goalPos[1]) * 0.5;
    const midYaw = (startYaw + goalYaw) * 0.5;

    for (const extraMargin of clearances) {
      const zOver = Number((corridorTop + boxHang + safetyMargin + extraMargin).toFixed(3));
      if (zOver > 0.95) continue;
      const wps = [];
      if (zOver > startPos[2] + 0.02) {
        wps.push({ position: [startPos[0], startPos[1], zOver], yaw: startYaw });
      }
      wps.push({ position: [midX, midY, zOver], yaw: midYaw });
      if (zOver > goalPos[2] + 0.02) {
        wps.push({ position: [goalPos[0], goalPos[1], zOver], yaw: goalYaw });
      }
      wps.push(goalPose);
      candidates.push({
        label: `overhead z=${zOver.toFixed(2)}`,
        waypoints: wps,
      });
    }
  }

  // 3. Polar arc(r, z) routes around the robot base
  const pStart = cartesianToPolar(startPos);
  const pGoal = cartesianToPolar(goalPos);
  const deltaTheta = normalizeAngle(pGoal.theta - pStart.theta);

  if (Math.abs(deltaTheta) > 0.15) {
    const radii = buildCandidateRadii(obstacles);
    const heights = buildCandidateHeights(startPos[2], goalPos[2]);
    const arcSteps = 4; // u = 0, 1/3, 2/3, 1 along constant-radius arc

    for (const r of radii) {
      for (const z of heights) {
        const wps = [];
        let prevPos = startPos;
        for (let k = 0; k < arcSteps; k++) {
          const u = k / (arcSteps - 1);
          const theta = pStart.theta + deltaTheta * u;
          const pos = polarToCartesian(r, theta, z);
          const yaw = startYaw + (goalYaw - startYaw) * u;
          if (distance3D(pos, prevPos) >= 0.02 && distance3D(pos, goalPos) >= 0.02) {
            wps.push({ position: pos, yaw });
            prevPos = pos;
          }
        }
        wps.push(goalPose);
        candidates.push({
          label: `arc r=${r.toFixed(2)} z=${z.toFixed(2)}`,
          waypoints: wps,
        });
      }
    }
  }

  return candidates;
}

/**
 * Try to connect `prevJoints` (at `prevPos`) to `targetPose` using IK branch selection,
 * recursively subdividing once or twice in Cartesian space if a long segment sweeps into an obstacle.
 */
function validateSegment(tools, prevJoints, prevPos, targetPose, safetyMargin, depth = 0) {
  const ik = tools.solveIK(targetPose, { seedJoints: prevJoints });
  if (ik.ok) {
    for (const sol of ik.data.allSolutions) {
      const col = tools.checkCollision(
        { fromJoints: prevJoints, toJoints: sol.joints },
        { safetyMargin }
      );
      if (col.ok && !col.data.colliding) {
        return {
          ok: true,
          joints: [sol.joints],
          positions: [targetPose.position],
          minClearance: col.data.minClearance,
        };
      }
    }
  }

  // Subdivide long segments up to depth 2 if swept check failed due to elbow/wrist swing
  if (depth < 2 && distance3D(prevPos, targetPose.position) > 0.08) {
    const midPos = [
      (prevPos[0] + targetPose.position[0]) * 0.5,
      (prevPos[1] + targetPose.position[1]) * 0.5,
      (prevPos[2] + targetPose.position[2]) * 0.5,
    ];
    const midPose = { position: midPos, yaw: targetPose.yaw ?? 0 };
    const firstHalf = validateSegment(tools, prevJoints, prevPos, midPose, safetyMargin, depth + 1);
    if (!firstHalf.ok) return firstHalf;

    const midJoints = firstHalf.joints[firstHalf.joints.length - 1];
    const secondHalf = validateSegment(tools, midJoints, midPos, targetPose, safetyMargin, depth + 1);
    if (!secondHalf.ok) return secondHalf;

    return {
      ok: true,
      joints: [...firstHalf.joints, ...secondHalf.joints],
      positions: [...firstHalf.positions, ...secondHalf.positions],
      minClearance: Math.min(firstHalf.minClearance, secondHalf.minClearance),
    };
  }

  return { ok: false };
}

/**
 * Plan and rank collision-free routes from `startPose`/`startJoints` to `goalPose`.
 *
 * @returns {{ ok: boolean, code: string, label?: string, jointsPath?: number[][], waypoints?: number[][], estimatedTime?: number, minClearance?: number, message?: string }}
 */
export function planRoute(tools, options = {}) {
  const startJoints = options.startJoints ?? tools.getJointPositions().data;
  const startPose = options.startPose ?? tools.getEndEffectorPose().data;
  const goalPose = options.goalPose;
  const obstacles = options.obstacles ?? [];
  const carrying = Boolean(options.carrying);
  const safetyMargin = options.safetyMargin ?? 0.02;
  const speedScale = clampSpeedScale(options.speedScale);
  const boxHeight = options.boxHeight ?? 0.08;

  const startYaw = startPose.yaw ?? goalPose.yaw ?? 0;
  const vmax = getJointMaxVelocities(tools);

  const candidates = generateCandidates({
    startPos: startPose.position,
    startYaw,
    goalPose,
    obstacles,
    carrying,
    safetyMargin,
    boxHeight,
  });

  // Try strict requested safetyMargin first; if goal pose itself is tighter than safetyMargin,
  // fall back to a smaller positive clearance margin so tight corridors remain solvable.
  const marginSchedule = safetyMargin > 0.008 ? [safetyMargin, 0.008] : [safetyMargin];

  for (const activeMargin of marginSchedule) {
    const validRoutes = [];

    for (let idx = 0; idx < candidates.length; idx++) {
      const candidate = candidates[idx];
      let prevJoints = startJoints;
      let prevPos = startPose.position;
      const jointsPath = [];
      const waypoints = [startPose.position];
      let minClearance = Infinity;
      let valid = true;

      for (const wp of candidate.waypoints) {
        const seg = validateSegment(tools, prevJoints, prevPos, wp, activeMargin, 0);
        if (!seg.ok) {
          valid = false;
          break;
        }
        jointsPath.push(...seg.joints);
        waypoints.push(...seg.positions);
        prevJoints = seg.joints[seg.joints.length - 1];
        prevPos = wp.position;
        if (seg.minClearance < minClearance) minClearance = seg.minClearance;
      }

      if (valid && jointsPath.length > 0) {
        const estimatedTime = estimateJointPathTime(startJoints, jointsPath, vmax, speedScale);
        validRoutes.push({
          orderIndex: idx,
          label: candidate.label,
          jointsPath,
          waypoints,
          estimatedTime,
          minClearance,
        });
      }
    }

    if (validRoutes.length > 0) {
      // Deterministic ranking: lowest estimated time, tie-broken by candidate generation order
      validRoutes.sort((a, b) => {
        const diff = a.estimatedTime - b.estimatedTime;
        if (Math.abs(diff) > 1e-9) return diff;
        return a.orderIndex - b.orderIndex;
      });

      const best = validRoutes[0];
      return {
        ok: true,
        code: 'OK',
        label: best.label,
        jointsPath: best.jointsPath,
        waypoints: best.waypoints,
        estimatedTime: Number(best.estimatedTime.toFixed(4)),
        minClearance: Number(best.minClearance.toFixed(4)),
        safetyMarginUsed: activeMargin,
      };
    }
  }

  return {
    ok: false,
    code: 'NO_VALID_ROUTE',
    message: `No collision-free route found among ${candidates.length} candidates (carrying=${carrying}).`,
  };
}
