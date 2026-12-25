// MediaPipe numbering: 0 wrist, then 4 points per finger. 8 = index tip.
const FINGERS = { index: [8, 6], middle: [12, 10], ring: [16, 14], pinky: [20, 18] }

export const BOARD = { width: 1600, height: 900 }

/** 'write' (1 finger), 'move' (2), 'space' (3), 'open' (whole hand) or 'rest'. */
export function readGesture(hand) {
  const wrist = hand[0]
  const reach = (i) => Math.hypot(hand[i].x - wrist.x, hand[i].y - wrist.y)
  const up = {}
  for (const [name, [tip, joint]] of Object.entries(FINGERS)) up[name] = reach(tip) > reach(joint) * 1.1
  if (!up.index) return 'rest'
  if (!up.middle) return 'write'
  if (!up.ring) return 'move'
  return up.pinky ? 'open' : 'space'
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

/** A gesture counts only after a few identical frames, which hides flicker. */
export function steady(frames = 3) {
  let current = 'rest'
  let candidate = 'rest'
  let seen = 0
  return (gesture) => {
    seen = gesture === candidate ? seen + 1 : 1
    candidate = gesture
    if (seen >= frames) current = candidate
    return current
  }
}
