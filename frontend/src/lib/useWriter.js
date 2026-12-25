import { useCallback, useEffect, useRef, useState } from 'react'
import { createStore } from './store'

export function bounds(strokes) {
  const xs = strokes.flat().map((p) => p[0])
  const ys = strokes.flat().map((p) => p[1])
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
}

/**
 * Collects strokes from the finger or the mouse into the `ink` store. After
 * `pause` ms without writing, `onDone(smooth, raw)` receives the character.
 */
export function useWriter({ pause, onDone }) {
  const [ink] = useState(() => createStore([]))
  const data = useRef({ raw: [], down: false, last: 0 })
  const latest = useRef({ pause, onDone })
  useEffect(() => {
    latest.current = { pause, onDone }
  })

  const pen = useCallback(
    (point, rawPoint = point) => {
      const d = data.current
      const now = performance.now()
      const strokes = ink.get()
      // The hand was lost for an instant: continue the same stroke.
      const end = strokes.at(-1)?.at(-1)
      if (!d.down && end && now - d.last < 350 && Math.hypot(point[0] - end[0], point[1] - end[1]) < 90) {
        d.down = true
      }
      d.last = now
      if (!d.down) {
        d.down = true
        if (strokes.length >= 50) return // limits of the API: 50 strokes of 2000 points
        d.raw.push([rawPoint])
        ink.set([...strokes, [point]])
        return
      }
      const stroke = strokes.at(-1)
      const [x, y] = stroke.at(-1)
      // Tiny steps are shaking, not writing.
      if (stroke.length >= 2000 || Math.hypot(point[0] - x, point[1] - y) < 3) return
      stroke.push(point)
      d.raw.at(-1).push(rawPoint)
      ink.set([...strokes])
    },
    [ink],
  )

  const lift = useCallback(() => {
    data.current.down = false
  }, [])

  useEffect(() => {
    const timer = setInterval(() => {
      const d = data.current
      const smooth = ink.get()
      if (d.down || !smooth.length || performance.now() - d.last < latest.current.pause) return
      const { raw } = d
      data.current = { raw: [], down: false, last: 0 }
      ink.set([])
      const size = bounds(smooth)
      if (Math.max(size.w, size.h) < 25) return // a twitch, not a character
      latest.current.onDone(smooth, raw)
    }, 60)
    return () => clearInterval(timer)
  }, [ink])

  return { ink, pen, lift }
}
