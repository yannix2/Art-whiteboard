// MediaPipe numbering. For each finger: base, middle joint, tip.
const FINGERS = { index: [5, 6, 8], middle: [9, 10, 12], ring: [13, 14, 16], pinky: [17, 18, 20] }

export const BOARD = { width: 1600, height: 900 }

/** Angle at the middle joint, in degrees: 180 = straight finger. */
function bend(hand, [base, joint, tip]) {
  const v = (a, b) => [hand[a].x - hand[b].x, hand[a].y - hand[b].y, hand[a].z - hand[b].z]
  const u = v(base, joint)
  const w = v(tip, joint)
  const dot = u[0] * w[0] + u[1] * w[1] + u[2] * w[2]
  return (Math.acos(Math.max(-1, Math.min(1, dot / (Math.hypot(...u) * Math.hypot(...w))))) * 180) / Math.PI
}

/**
 * Reads 'write' (1 finger), 'move' (2), 'space' (3), 'open' (whole hand) or
 * 'rest' from the 3D hand points, so the hand may tilt or point at the camera.
 *
 * Protections against flicker, which would cut a stroke in half: a finger must
 * bend clearly to change state (150 up, 125 down), a new gesture must last a few
 * pictures, and leaving 'write' takes longer than entering it. While writing, the
 * middle finger often relaxes, so it must be really straight (165) to mean pause.
 * `sure` is false during a change; `next` is the gesture that may be starting.
 */
export function gestureReader(enter = 3, leave = 5) {
  const up = { index: false, middle: false, ring: false, pinky: false }
  let current = 'rest'
  let candidate = 'rest'
  let seen = 0
  return (world) => {
    for (const name in FINGERS) {
      const raise = current === 'write' && name === 'middle' ? 165 : 150
      up[name] = bend(world, FINGERS[name]) > (up[name] ? 125 : raise)
    }
    const gesture = !up.index
      ? 'rest'
      : !up.middle
        ? 'write'
        : !up.ring
          ? 'move'
          : up.pinky
            ? 'open'
            : 'space'
    seen = gesture === candidate ? seen + 1 : 1
    candidate = gesture
    if (seen >= (current === 'write' ? leave : enter)) current = candidate
    return { gesture: current, sure: gesture === current, next: gesture }
  }
}

/** Index tip to board position. The central 70% of the picture covers the whole
 * board, so the hand never has to leave the frame. x is flipped: mirror view. */
export function toBoard(tip, videoRatio) {
  const w = 0.7
  const h = (w * videoRatio) / (BOARD.width / BOARD.height)
  const clamp = (v) => Math.min(1, Math.max(0, v))
  return [
    clamp((1 - tip.x - (1 - w) / 2) / w) * BOARD.width,
    clamp((tip.y - (1 - h) * 0.35) / h) * BOARD.height,
  ]
}
