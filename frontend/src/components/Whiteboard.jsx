import { useEffect, useRef, useState } from 'react'
import { Circle, Layer, Line, Rect, Shape, Stage } from 'react-konva'
import { BOARD } from '../lib/gesture'
import { LINE } from '../lib/useCaret'

const CAP_HEIGHT = 0.668 // capitals of Atkinson Hyperlegible, relative to font size

const Ink = ({ strokes, color, opacity = 1 }) =>
  strokes.map((s, i) => (
    <Line
      key={i}
      points={s.length > 1 ? s.flat() : [...s[0], s[0][0] + 0.1, s[0][1]]}
      stroke={color}
      strokeWidth={9}
      opacity={opacity}
      lineCap="round"
      lineJoin="round"
      listening={false}
    />
  ))

const Character = ({ item }) => {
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
}

/** The board always measures 1600 x 900 units, whatever the screen. */
export default function Whiteboard({ ref, items, strokes, pending, live, color, cursor, caret, onPen, onLift }) {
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
          <Ink strokes={strokes} color={color} />
          {cursor && (
            <Circle
              x={cursor.point[0]}
              y={cursor.point[1]}
              radius={cursor.gesture === 'write' ? 9 : 16}
              fill={cursor.gesture === 'write' ? color : undefined}
              stroke={color}
              strokeWidth={4}
            />
          )}
        </Layer>
      </Stage>
    </div>
  )
}
