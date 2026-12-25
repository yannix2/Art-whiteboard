import { useState } from 'react'
import { createStore } from '../lib/store'
import { useWriter } from '../lib/useWriter'
import { saveRecording } from '../services/api'
import HandTracker from './HandTracker'
import Whiteboard from './Whiteboard'

const CLASSES = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789']
const PLAN = [...CLASSES, ...CLASSES]

/** Collects the air test set: every character, twice. */
export default function RecordPage() {
  const [writer, setWriter] = useState('')
  const [index, setIndex] = useState(0)
  const [sample, setSample] = useState(null)
  const [cursor] = useState(() => createStore(null))
  const [notice, setNotice] = useState('')
  const label = PLAN[index]
  const ready = /^[\w-]{1,20}$/.test(writer)
  const { ink, pen, lift } = useWriter({
    pause: 1000,
    onDone: (smooth, raw) => setSample({ smooth, raw }),
  })
  const write = (point, raw) => {
    if (sample || !ready || !label) return
    pen(point, raw)
  }
  const save = async () => {
    try {
      await saveRecording({ writer, label, ...sample })
      setSample(null)
      setNotice('')
      setIndex(index + 1)
    } catch (error) {
      setNotice(error.message)
    }
  }
  return (
    <main className="mx-auto grid max-w-[1500px] gap-6 p-4 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_300px] lg:p-6">
      <Whiteboard
        items={sample ? [{ id: 'sample', kind: 'ink', strokes: sample.smooth, color: '#1f4fd8' }] : []}
        ink={ink}
        {...{ pending: [], live: [], color: '#1f4fd8', cursor }}
        onPen={write}
        onLift={lift}
      />
      <aside className="space-y-5">
        <h1 className="text-2xl font-bold">Enregistrer le jeu de test</h1>
        <label className="block">
          Pseudonyme (lettres et chiffres, sans votre nom)
          <input
            value={writer}
            onChange={(e) => {
              setWriter(e.target.value)
              setIndex(0)
            }}
            placeholder="p1"
            className="mt-1 w-full rounded-md bg-white px-3 py-2"
          />
        </label>
        {label ? (
          <p>
            Écrivez <b className="mx-2 text-7xl text-marker">{label}</b>
            <span className="block text-quiet">{index + 1} sur {PLAN.length}</span>
          </p>
        ) : (
          <p className="font-bold">Terminé, merci. Changez de pseudonyme pour la personne suivante.</p>
        )}
        {sample && (
          <div className="flex gap-2">
            <button onClick={save} className="rounded-md bg-marker px-4 py-2 font-bold text-white">
              Garder
            </button>
            <button onClick={() => setSample(null)} className="rounded-md bg-white px-4 py-2">
              Recommencer
            </button>
          </div>
        )}
        {notice && <p role="alert" className="font-bold">{notice}</p>}
        <HandTracker
          onFrame={({ gesture, points, cursor: point }) => {
            cursor.set(point && { point, gesture })
            if (gesture !== 'write') lift()
            points.forEach((p) => write(...p))
          }}
        />
        <p>Seuls les tracés sont enregistrés, jamais la vidéo.</p>
      </aside>
    </main>
  )
}
