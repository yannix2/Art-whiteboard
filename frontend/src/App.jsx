import { useEffect, useRef, useState } from 'react'
import BoardPage from './components/BoardPage'
import RecordPage from './components/RecordPage'
import Whiteboard from './components/Whiteboard'
import { useWriter } from './lib/useWriter'
import { createRoom, predictStrokes } from './services/api'

const link = (hash) => hash.match(/#\/r\/([\w-]{8,40})$/)?.[1]

/** The first screen is already a board: write something to try it. */
function HomePage() {
  const [notice, setNotice] = useState('')
  const [text, setText] = useState([])
  const count = useRef(0)
  const { strokes, pen, lift } = useWriter({
    pause: 700,
    onDone: async (s) => {
      try {
        const { label } = await predictStrokes({ strokes: s, mode: 'auto' })
        const xs = s.flat().map((p) => p[0])
        const ys = s.flat().map((p) => p[1])
        const [x, y] = [Math.min(...xs), Math.min(...ys)]
        const item = { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
        setText((t) => [...t, { ...item, id: count.current++, kind: 'char', text: label, color: '#1f4fd8' }])
      } catch (error) {
        setNotice(error.message)
      }
    },
  })
  const open = async () => {
    try {
      location.hash = `#/r/${await createRoom()}`
    } catch (error) {
      setNotice(error.message)
    }
  }
  return (
    <main className="mx-auto max-w-5xl p-6 lg:pt-12">
      <h1 className="text-5xl leading-tight font-bold">Écrivez en l’air, tout le monde lit</h1>
      <p className="mt-4 max-w-[60ch] text-lg">
        La caméra suit votre index, le modèle reconnaît la lettre, et elle apparaît sur un tableau partagé.
        Envoyez le lien dans Meet, Zoom ou Teams.
      </p>
      <button onClick={open} className="mt-6 rounded-md bg-marker px-6 py-3 text-lg font-bold text-white">
        Créer un tableau
      </button>
      {notice && <p role="alert" className="mt-3 font-bold">{notice}</p>}
      <p className="mt-10 mb-3">Essayez ici à la souris : tracez une lettre ou un chiffre.</p>
      <Whiteboard
        items={text}
        strokes={strokes}
        {...{ pending: [], live: [], color: '#1f4fd8', cursor: null }}
        onPen={(p) => pen(p)}
        onLift={lift}
      />
      <div className="tray h-5" />
    </main>
  )
}

export default function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const update = () => setHash(location.hash)
    addEventListener('hashchange', update)
    return () => removeEventListener('hashchange', update)
  }, [])
  if (hash === '#/record') return <RecordPage />
  const roomId = link(hash)
  return roomId ? <BoardPage key={roomId} roomId={roomId} /> : <HomePage />
}
