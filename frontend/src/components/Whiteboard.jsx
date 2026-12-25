import { memo, useEffect, useRef, useState } from 'react'
import { Circle, Layer, Rect, Shape, Stage } from 'react-konva'
import { BOARD } from '../lib/gesture'
import { useStore } from '../lib/store'
import { LINE } from '../lib/useCaret'

const CAP_HEIGHT = 0.668 // capitals of Atkinson Hyperlegible, relative to font size

/** Curves through the middle of each segment: no visible corners between points. */
const Ink = memo(({ strokes, color, opacity = 1 }) => (
  <Shape
    listening={false}
    opacity={opacity}
    sceneFunc={(context) => {
      const c = context._context
      c.strokeStyle = color
      c.lineWidth = 9
      c.lineCap = c.lineJoin = 'round'
      for (const s of strokes) {
        c.beginPath()
        c.moveTo(...s[0])
        for (let i = 1; i < s.length - 1; i++) {
          c.quadraticCurveTo(...s[i], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2)
        }
        c.lineTo(...s.at(-1))
        c.stroke()
      }
    }}
  />
))

const LiveInk = ({ ink, color }) => <Ink strokes={useStore(ink)} color={color} />

const Cursor = ({ store, color }) => {
  const cursor = useStore(store)
  const writing = cursor?.gesture === 'write'
  return (
    cursor && (
      <Circle
        x={cursor.point[0]}
        y={cursor.point[1]}
        radius={writing ? 9 : 16}
        fill={writing ? color : undefined}
        stroke={color}
        strokeWidth={4}
      />
    )
  )
}

const Character = memo(({ item }) => {
  const height = Math.max(item.h, item.w * 0.8, 30)
  return (
    <Shape
      listening={false}
      sceneFunc={(context) => {
        const c = context._context
        c.font = `700 ${height / CAP_HEIGHT}px "Atkinson Hyperlegible"`
        c.textAlign = 'center'
        c.fillStyle = item.color
        c.fillText(item.text, item.x + item.w / 2, item.y + item.h / 2 + height / 2)
      }}
    />
  )
})

/** The board always measures 1600 x 900 units, whatever the screen. */
export default function Whiteboard({ ref, items, ink, pending, live, color, cursor, caret, onPen, onLift }) {
  const box = useRef(null)
  const [width, setWidth] = useState(800)
  const [, fontReady] = useState(false)
  const drawing = useRef(false)
  useEffect(() => {
    document.fonts.load('700 20px "Atkinson Hyperlegible"').then(() => fontReady(true))
    const observer = new ResizeObserver(([e]) => setWidth(e.contentRect.width))
    observer.observe(box.current)
    return () => observer.disconnect()
  }, [])
  const scale = width / BOARD.width

  const point = (event) => {
    const { x, y } = event.target.getStage().getPointerPosition()
    return [x / scale, y / scale]
  }
  const stop = () => {
    if (drawing.current) onLift()
    drawing.current = false
  }

  return (
    <div ref={box} className="touch-none overflow-hidden rounded-t-xl bg-enamel shadow-[0_0_0_6px_#e4eaf1]">
      <Stage
        ref={ref}
        width={width}
        height={(width * BOARD.height) / BOARD.width}
        scaleX={scale}
        scaleY={scale}
        onPointerDown={(e) => {
          drawing.current = true
          onPen(point(e))
        }}
        onPointerMove={(e) => drawing.current && onPen(point(e))}
        onPointerUp={stop}
        onPointerLeave={stop}
      >
        <Layer>
          <Rect width={BOARD.width} height={BOARD.height} fill="#fbfdff" />
          {items.map((i) =>
            i.kind === 'char' ? (
              <Character key={i.id} item={i} />
            ) : (
              <Ink key={i.id} strokes={i.strokes} color={i.color} />
            ),
          )}
        </Layer>
        <Layer listening={false}>
          {caret && <Rect x={caret.x} y={caret.y} width={4} height={LINE.h} fill={color} opacity={0.6} />}
          <Ink strokes={live} color="#51607a" opacity={0.5} />
          {pending.map((p) => (
            <Ink key={p.id} strokes={p.strokes} color={color} opacity={0.4} />
          ))}
          <LiveInk ink={ink} color={color} />
          {cursor && <Cursor store={cursor} color={color} />}
        </Layer>
      </Stage>
    </div>
  )
}
