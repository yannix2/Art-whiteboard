import { useCallback, useEffect, useRef, useState } from 'react'

export function bounds(strokes) {
  const xs = strokes.flat().map((p) => p[0])
  const ys = strokes.flat().map((p) => p[1])
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
}

/**
 * Collects strokes from the finger or the mouse. After `pause` ms without
 * writing, `onDone(smooth, raw)` receives the finished character.
 */
export function useWriter({ pause, onDone }) {
  const [strokes, setStrokes] = useState([])
  const data = useRef({ smooth: [], raw: [], down: false, last: 0 })
  const latest = useRef({ pause, onDone })
  useEffect(() => {
    latest.current = { pause, onDone }
  })

  const pen = useCallback((point, rawPoint = point) => {
    const d = data.current
    if (!d.down) {
      d.smooth.push([])
      d.raw.push([])
      d.down = true
    }
    // Limits of the API: 50 strokes of 2000 points.
    if (d.smooth.length <= 50 && d.smooth.at(-1).length < 2000) {
      d.smooth.at(-1).push(point)
      d.raw.at(-1).push(rawPoint)
    }
    d.last = performance.now()
    setStrokes(d.smooth.map((s) => s.slice()))
  }, [])

  const lift = useCallback(() => {
    data.current.down = false
  }, [])

  const reset = useCallback(() => {
    data.current = { smooth: [], raw: [], down: false, last: 0 }
    setStrokes([])
  }, [])

  useEffect(() => {
    const timer = setInterval(() => {
      const d = data.current
      if (d.down || !d.smooth.length || performance.now() - d.last < latest.current.pause) return
      const { smooth, raw } = d
      reset()
      const size = bounds(smooth)
      if (Math.max(size.w, size.h) < 25) return // a twitch, not a character
      latest.current.onDone(smooth.slice(0, 50), raw.slice(0, 50))
    }, 60)
    return () => clearInterval(timer)
  }, [reset])

  return { strokes, pen, lift, reset }
}
