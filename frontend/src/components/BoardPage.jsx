import { useEffect, useRef, useState } from 'react'
import { createStore } from '../lib/store'
import { useCaret } from '../lib/useCaret'
import { useRoom } from '../lib/useRoom'
import { bounds, useWriter } from '../lib/useWriter'
import { explainImage, explainStrokes, predictImage, predictStrokes } from '../services/api'
import HandTracker from './HandTracker'
import ImageTest from './ImageTest'
import ScoreBars from './ScoreBars'
import Whiteboard from './Whiteboard'

const COLORS = { '#1d2a44': 'Noir', '#1f4fd8': 'Bleu', '#d6283b': 'Rouge', '#0b7a45': 'Vert' }
const MODES = { letters: 'Lettres', digits: 'Chiffres', auto: 'Auto', ink: 'Dessin' }
const newId = () => crypto.getRandomValues(new Uint32Array(2)).join('-')

const Choice = ({ label, options, value, onChange }) => (
  <fieldset>
    <legend className="mb-1 font-bold">{label}</legend>
    <div className="flex gap-1 rounded-lg bg-metal/40 p-1">
      {Object.entries(options).map(([key, text]) => (
        <button
          key={key}
          aria-pressed={key === value}
          onClick={() => onChange(key)}
          className={`flex-1 rounded-md px-2 py-1 ${key === value ? 'bg-white font-bold' : ''}`}
        >
          {text}
        </button>
      ))}
    </div>
  </fieldset>
)

export default function BoardPage({ roomId }) {
  const { items, live, people, online, send } = useRoom(roomId)
  const [mode, setMode] = useState('letters')
  const [model, setModel] = useState('both')
  const [color, setColor] = useState('#1f4fd8')
  const [inLine, setInLine] = useState(true)
  const [pause, setPause] = useState(800)
  const [explain, setExplain] = useState(false)
  const [result, setResult] = useState(null) // last prediction, with its item id
  const [heat, setHeat] = useState(null)
  const [pending, setPending] = useState([])
  const [cursor] = useState(() => createStore(null))
  const [notice, setNotice] = useState('')
  const [copied, setCopied] = useState(false)
  const stage = useRef(null)
  const { caret, place, space, newLine, undo } = useCaret(items, send)
  const held = useRef({ gesture: 'rest', since: 0 })
  const lastLive = useRef(0)

  const add = (item) => send({ type: 'put', item })

  const showHeat = async (request) => {
    try {
      setHeat(await request)
    } catch (error) {
      setNotice(error.message)
    }
  }
  useEffect(() => () => heat && URL.revokeObjectURL(heat), [heat])

  const writer = useWriter({
    pause,
    onDone: async (strokes) => {
      const item = { id: newId(), kind: 'ink', color, ...bounds(strokes), strokes }
      const spot = place(item.id, mode !== 'ink' && inLine)
      if (mode === 'ink') {
        add(item)
        send({ type: 'live', strokes: [] })
        return
      }
      setPending((p) => [...p, { id: item.id, strokes }])
      try {
        const body = { strokes, mode, model }
        const prediction = await predictStrokes(body)
        add({ ...item, ...spot, kind: 'char', text: prediction.label, strokes: [] })
        setResult({ ...prediction, itemId: item.id })
        setNotice('')
        setHeat(null)
        if (explain) showHeat(explainStrokes(body))
      } catch (error) {
        add(item) // keep the handwriting: nothing is lost
        setNotice(error.message)
      }
      setPending((p) => p.filter((x) => x.id !== item.id))
      send({ type: 'live', strokes: [] })
    },
  })
  const { ink, pen, lift } = writer

  // Others see the stroke while it is being written.
  useEffect(
    () =>
      ink.subscribe(() => {
        if (!ink.get().length || performance.now() - lastLive.current < 60) return
        lastLive.current = performance.now()
        send({ type: 'live', strokes: ink.get() })
      }),
    [ink, send],
  )

  useEffect(() => {
    const onKey = (e) => {
      if (e.target !== document.body) return
      const action = { ' ': space, Enter: newLine, Backspace: undo }[e.key]
      if (!action) return
      e.preventDefault()
      action()
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [space, newLine, undo])

  const onFrame = ({ gesture, points, cursor: point }) => {
    cursor.set(point && { point, gesture })
    if (gesture !== 'write') lift()
    points.forEach((p) => pen(...p))
    // Commands need a gesture held for a moment, and run once per gesture.
    const now = performance.now()
    if (gesture !== held.current.gesture) held.current = { gesture, since: now }
    const command = { open: [undo, 1000], space: [space, 600] }[gesture]
    if (command && now - held.current.since > command[1]) {
      command[0]()
      held.current.since = Infinity
    }
  }

  const testImage = async (file) => {
    const options = { mode: mode === 'ink' ? 'auto' : mode, model }
    try {
      setResult({ ...(await predictImage(file, options)), itemId: null })
      setNotice('')
      showHeat(explainImage(file, options))
    } catch (error) {
      setNotice(error.message)
    }
  }

  const share = async () => {
    try {
      await navigator.clipboard.writeText(location.href)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      setNotice(`Copiez ce lien : ${location.href}`)
    }
  }

  const save = () => {
    const link = document.createElement('a')
    link.download = 'tableau.png'
    link.href = stage.current.toDataURL({ pixelRatio: 2 })
    link.click()
  }

  const chosen = items.find((i) => i.id === result?.itemId)
  const correct = (text) => send({ type: 'put', item: { ...chosen, text } })

  return (
    <main className="mx-auto grid max-w-[1700px] gap-6 p-4 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_300px] lg:p-6">
      <div>
        <header className="mb-4 flex flex-wrap items-center gap-x-5 gap-y-2">
          <a href="#/" className="mr-auto text-2xl font-bold">Tableau aérien</a>
          <span role="status">
            {!online ? 'Connexion…' : people > 1 ? `${people} personnes connectées` : 'Vous êtes seul ici'}
          </span>
          <button onClick={share} className="rounded-md bg-ink px-4 py-2 font-bold text-white">
            {copied ? 'Lien copié' : 'Copier le lien'}
          </button>
        </header>

        <Whiteboard
          ref={stage}
          {...{ items, ink, pending, live, color, cursor }}
          caret={inLine && mode !== 'ink' ? caret : null}
          onPen={pen}
          onLift={lift}
        />
        <div className="tray flex flex-wrap items-end gap-x-6 gap-y-3 px-6 pt-3 pb-3">
          <div role="radiogroup" aria-label="Couleur du feutre" className="flex gap-4">
            {Object.entries(COLORS).map(([value, name]) => (
              <button
                key={value}
                role="radio"
                aria-checked={value === color}
                aria-label={name}
                title={name}
                onClick={() => setColor(value)}
                className="marker"
                style={{ '--pen': value }}
              />
            ))}
          </div>
          <div className="ml-auto flex flex-wrap gap-2">
            <button onClick={newLine} className="rounded-md bg-white px-3 py-2">Nouvelle ligne</button>
            <button onClick={undo} className="rounded-md bg-white px-3 py-2">Effacer le dernier</button>
            <button
              onClick={() => confirm('Effacer le tableau pour tout le monde ?') && send({ type: 'clear' })}
              className="rounded-md bg-white px-3 py-2"
            >
              Tout effacer
            </button>
            <button onClick={save} className="rounded-md bg-white px-3 py-2">Enregistrer en PNG</button>
          </div>
        </div>
        {notice && <p role="alert" className="mt-3 rounded-md bg-white p-3 font-bold">{notice}</p>}
      </div>

      <aside className="space-y-5">
        <HandTracker onFrame={onFrame} />
        <p>
          <b>Un doigt</b> : écrire. <b>Deux doigts</b> : pause. <b>Trois doigts</b> : espace.{' '}
          <b>Main ouverte</b> une seconde : effacer le dernier. La souris fonctionne aussi.
        </p>
        <Choice label="J’écris" options={MODES} value={mode} onChange={setMode} />
        <Choice
          label="Placer la lettre"
          options={{ line: 'À la suite', here: 'Où je l’écris' }}
          value={inLine ? 'line' : 'here'}
          onChange={(v) => setInLine(v === 'line')}
        />
        <Choice label="Modèle" options={{ both: 'Les deux', cnn: 'CNN', vit: 'ViT' }} value={model} onChange={setModel} />
        <label className="block">
          <b>Pause avant lecture</b> : {(pause / 1000).toFixed(1)} s
          <input
            type="range"
            min="400"
            max="2000"
            step="100"
            value={pause}
            onChange={(e) => setPause(+e.target.value)}
            className="mt-1 w-full accent-marker"
          />
        </label>
        <section aria-live="polite">
          <h2 className="mb-1 font-bold">Réponse du modèle</h2>
          <ScoreBars result={result} chosen={chosen?.text ?? result?.label} onChoose={chosen && correct} />
          <label className="mt-2 flex items-center gap-2">
            <input
              type="checkbox"
              checked={explain}
              onChange={(e) => setExplain(e.target.checked)}
              className="size-4 accent-marker"
            />
            Montrer où le modèle regarde
          </label>
          {heat && (
            <figure className="mt-2">
              <img src={heat} alt="Carte de chaleur du modèle" className="w-36 rounded-lg" />
              <figcaption className="mt-1 text-quiet">Rouge : zone importante. Bleu : zone ignorée.</figcaption>
            </figure>
          )}
        </section>
        <section>
          <h2 className="mb-1 font-bold">Tester une image</h2>
          <ImageTest onFile={testImage} />
        </section>
      </aside>
    </main>
  )
}
