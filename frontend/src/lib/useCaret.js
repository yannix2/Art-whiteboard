import { useCallback, useEffect, useRef, useState } from 'react'
import { BOARD } from './gesture'

export const LINE = { w: 92, h: 64, step: 104, margin: 60 }

/** Text cursor: big letters written in the air line up like typed text.
 * Every step is remembered so that undo also moves the cursor back. */
export function useCaret(items, send) {
  const [caret, setCaret] = useState(null)
  const now = useRef(null)
  const steps = useRef([]) // { id?, from }
  const board = useRef(items)
  useEffect(() => {
    board.current = items
  }, [items])

  const move = useCallback((next) => {
    now.current = next
    setCaret(next)
  }, [])

  // Someone cleared the board: start again at the top.
  const empty = items.length === 0
  useEffect(() => {
    if (!empty) return
    steps.current = []
    move(null)
  }, [empty, move])

  /** Where the text continues: below what is already there, for a first letter. */
  const start = useCallback(() => {
    if (now.current) return now.current
    const bottom = Math.max(0, ...board.current.map((i) => i.y + i.h))
    return { x: LINE.margin, y: bottom ? bottom + 40 : LINE.margin }
  }, [])

  const advance = useCallback(
    (from) => {
      const x = from.x + LINE.w
      const full = x + LINE.w > BOARD.width - LINE.margin
      move(full ? { x: LINE.margin, y: from.y + LINE.step } : { x, y: from.y })
    },
    [move],
  )

  /** Reserve a place for a new item. Returns nothing if it stays where it was drawn. */
  const place = useCallback(
    (id, inLine) => {
      const from = start()
      const fits = from.y + LINE.h <= BOARD.height
      steps.current.push({ id, from: now.current })
      if (!inLine || !fits) return {}
      advance(from)
      return { x: from.x, y: from.y, w: LINE.w * 0.8, h: LINE.h }
    },
    [advance, start],
  )

  const space = useCallback(() => {
    steps.current.push({ from: now.current })
    advance(start())
  }, [advance, start])

  const newLine = useCallback(() => {
    const from = start()
    steps.current.push({ from: now.current })
    move({ x: LINE.margin, y: from.y + LINE.step })
  }, [move, start])

  const undo = useCallback(() => {
    const ids = new Set(board.current.map((i) => i.id))
    while (steps.current.length) {
      const { id, from } = steps.current.pop()
      if (id && !ids.has(id)) continue // already removed by someone else
      move(from)
      if (id) send({ type: 'remove', id })
      return
    }
  }, [move, send])

  return { caret, place, space, newLine, undo }
}
