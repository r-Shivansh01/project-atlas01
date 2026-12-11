/**
 * Pure deterministic 3D geometry and kinematics math helpers for ATLAS-6R.
 * No filesystem access, no Math.random(), no Date.now().
 */

export const SPEED_SCALE_MIN = 0.05;
export const SPEED_SCALE_MAX = 1.0;
export const DEFAULT_SPEED_SCALE = 0.7;

/**
 * Clamp a numeric value to [min, max].
 */
export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

/**
 * Clamp speedScale to the simulator's allowed [0.05, 1.0] range.
 */
export function clampSpeedScale(speedScale = DEFAULT_SPEED_SCALE) {
  const val = typeof speedScale === 'number' && Number.isFinite(speedScale)
    ? speedScale
    : DEFAULT_SPEED_SCALE;
  return clamp(val, SPEED_SCALE_MIN, SPEED_SCALE_MAX);
}

/**
 * Wrap a square box's yaw angle into [-pi/4, pi/4] using its pi/2 rotational symmetry.
 * This keeps wrist joint J6 rotations small regardless of how the module is oriented.
 */
export function wrapBoxYaw(yaw = 0) {
  const halfPi = Math.PI / 2;
  const quarterPi = Math.PI / 4;
  let wrapped = ((yaw + quarterPi) % halfPi + halfPi) % halfPi - quarterPi;
  // Normalize -pi/4 boundary cleanly
  if (wrapped <= -quarterPi - 1e-12) wrapped += halfPi;
  return wrapped;
}

/**
 * Compute bounding top/bottom Z and XY bounding radius for a box or cylinder obstacle.
 */
export function getObstacleBounds(obstacle) {
  const [x, y, z] = obstacle.position;
  if (obstacle.type === 'cylinder') {
    const halfH = (obstacle.height || 0) * 0.5;
    return {
      center: [x, y, z],
      bottomZ: z - halfH,
      topZ: z + halfH,
      radiusXY: obstacle.radius || 0,
    };
  }
  const size = obstacle.size || [0, 0, 0];
  const halfH = size[2] * 0.5;
  return {
    center: [x, y, z],
    bottomZ: z - halfH,
    topZ: z + halfH,
    radiusXY: Math.hypot(size[0] * 0.5, size[1] * 0.5),
  };
}

/**
 * Return the highest top Z across a list of obstacles (0 if empty).
 */
export function getMaxObstacleTop(obstacles = []) {
  let maxTop = 0;
  for (const obs of obstacles) {
    const { topZ } = getObstacleBounds(obs);
    if (topZ > maxTop) maxTop = topZ;
  }
  return maxTop;
}

/**
 * Convert Cartesian [x, y, z] to cylindrical/polar coordinates around the robot base (0, 0).
 */
export function cartesianToPolar(position) {
  const [x, y, z] = position;
  return {
    r: Math.hypot(x, y),
    theta: Math.atan2(y, x),
    z,
  };
}

/**
 * Convert cylindrical/polar coordinates (r, theta, z) around the robot base to Cartesian [x, y, z].
 */
export function polarToCartesian(r, theta, z) {
  return [r * Math.cos(theta), r * Math.sin(theta), z];
}

/**
 * Euclidean distance in the horizontal XY plane.
 */
export function distanceXY(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/**
 * Euclidean distance in 3D space.
 */
export function distance3D(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/**
 * Shortest distance in XY from point P to line segment AB.
 */
export function pointToSegmentDistanceXY(p, a, b) {
  const vx = b[0] - a[0];
  const vy = b[1] - a[1];
  const wx = p[0] - a[0];
  const wy = p[1] - a[1];
  const lenSq = vx * vx + vy * vy;
  if (lenSq <= 1e-12) return Math.hypot(wx, wy);
  const t = clamp((wx * vx + wy * vy) / lenSq, 0, 1);
  const projX = a[0] + t * vx;
  const projY = a[1] + t * vy;
  return Math.hypot(p[0] - projX, p[1] - projY);
}

/**
 * Return the highest obstacle topZ whose XY footprint lies within `corridorHalfWidth`
 * of the straight XY segment between `startPos` and `goalPos`.
 */
export function getCorridorObstacleTop(obstacles = [], startPos, goalPos, corridorHalfWidth = 0.18) {
  let maxTop = 0;
  for (const obs of obstacles) {
    const bounds = getObstacleBounds(obs);
    const dist = pointToSegmentDistanceXY(bounds.center, startPos, goalPos);
    if (dist - bounds.radiusXY <= corridorHalfWidth) {
      if (bounds.topZ > maxTop) maxTop = bounds.topZ;
    }
  }
  return maxTop;
}

