import { useEffect, useRef, useState } from 'react'
import { gestureReader, toBoard } from '../lib/gesture'
import HandWorker from '../lib/hand.worker.js?worker'
import { pointFilter } from '../lib/oneEuro'

const LABELS = { write: 'Écriture', move: 'Pause', space: 'Espace', open: 'Main ouverte', rest: 'Au repos' }
const LOST_AFTER = 200 // ms without a hand before the stroke ends

const cameraError = (error) => {
  if (!navigator.mediaDevices) return 'La caméra exige une adresse https ou localhost.'
  if (error.name === 'NotAllowedError') return 'Autorisez la caméra dans le navigateur, puis réessayez.'
  if (error.name === 'NotFoundError') return 'Aucune caméra trouvée. Vous pouvez écrire à la souris.'
  if (error.name === 'NotReadableError') return 'La caméra est utilisée par une autre application (Meet, Zoom…).'
  return `La caméra n’a pas démarré : ${error.message}`
}

/** Sends a message to the worker and waits for its answer. */
const ask = (worker, message, transfer = []) =>
  new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data))
    worker.onerror = (e) => reject(new Error(e.message))
    worker.postMessage(message, transfer)
  })

async function createWorker() {
  for (const delegate of ['GPU', 'CPU']) {
    const worker = new HandWorker()
    try {
      await ask(worker, { start: delegate })
      return worker
    } catch (error) {
      worker.terminate()
      if (delegate === 'CPU') throw error
    }
  }
}

/** Webcam preview. Calls onFrame({ gesture, points, cursor }) for every picture.
 * `points` holds the [smooth, raw] positions to write, `cursor` is null without a hand. The video stays in the browser. */
export default function HandTracker({ onFrame }) {
  const [on, setOn] = useState(false)
  const [status, setStatus] = useState('')
  const [gesture, setGesture] = useState(null)
  const [rate, setRate] = useState(0)
  const video = useRef(null)
  const canvas = useRef(null)
  const callback = useRef(onFrame)
  useEffect(() => {
    callback.current = onFrame
  })

  useEffect(() => {
    if (!on) return
    let stopped = false
    let stream
    let worker
    let filter = pointFilter()
    let read = gestureReader()
    let lastHand = 0
    let early = [] // positions seen while the writing gesture was being confirmed
    const element = video.current
    const nextPicture = () => new Promise((done) => element.requestVideoFrameCallback(done))

    const show = ({ time, hand, world }) => {
      const { videoWidth: w, videoHeight: h } = element
      const c = canvas.current
      if (c.width !== w) Object.assign(c, { width: w, height: h })
      const g = c.getContext('2d')
      g.clearRect(0, 0, w, h)
      if (!hand) {
        if (time - lastHand < LOST_AFTER) return // often back in the next picture
        filter = pointFilter()
        read = gestureReader()
        setGesture(null)
        early = []
        callback.current({ gesture: 'rest', points: [], cursor: null })
        return
      }
      lastHand = time
      const state = read(world)
      g.fillStyle = '#ffffff'
      hand.forEach((p) => g.fillRect(p.x * w - 2, p.y * h - 2, 4, 4))
      g.fillStyle = state.gesture === 'write' ? '#d6283b' : '#1f4fd8'
      g.beginPath()
      g.arc(hand[8].x * w, hand[8].y * h, 9, 0, 7)
      g.fill()
      const raw = toBoard(hand[8], w / h)
      setGesture(state.gesture)
      const point = filter(...raw, time)
      const writes = state.next === 'write'
      if (writes) early.push([point, raw])
      else early = []
      // The first points are written too, or the start of the letter would be missing.
      const points = writes && state.gesture === 'write' ? early.splice(0) : []
      callback.current({ gesture: state.gesture, points, cursor: point })
    }

    const run = async () => {
      try {
        setStatus('Démarrage de la caméra…')
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 360 }, frameRate: { ideal: 60 } },
        })
        if (stopped) return
        element.srcObject = stream
        await element.play()
        setStatus('Chargement du suivi de la main…')
        worker = await createWorker()
        if (stopped) return
        setStatus('')
        let count = 0
        let since = performance.now()
        while (!stopped) {
          await nextPicture()
          if (stopped) return
          const frame = await createImageBitmap(element)
          const found = await ask(worker, { frame, time: performance.now() }, [frame])
          if (stopped) return
          show(found)
          count += 1
          const now = performance.now()
          if (now - since > 1000) {
            setRate(Math.round((count * 1000) / (now - since)))
            count = 0
            since = now
          }
        }
      } catch (error) {
        if (stopped) return
        setStatus(cameraError(error))
        setOn(false)
      } finally {
        if (stopped) {
          stream?.getTracks().forEach((t) => t.stop())
          worker?.terminate()
        }
      }
    }
    run()
    return () => {
      stopped = true
      stream?.getTracks().forEach((t) => t.stop())
      worker?.terminate()
      callback.current({ gesture: 'rest', points: [], cursor: null })
      setGesture(null)
      setRate(0)
    }
  }, [on])

  return (
    <section aria-label="Caméra">
      <div className={`relative aspect-video overflow-hidden rounded-lg bg-ink ${on ? '' : 'hidden'}`}>
        <video ref={video} muted playsInline className="h-full w-full -scale-x-100 object-cover" />
        <canvas ref={canvas} className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
      </div>
      <div className="mt-2 flex items-center justify-between gap-3">
        <button
          onClick={() => {
            setStatus('')
            setOn(!on)
          }}
          className={`rounded-md px-4 py-2 font-bold ${on ? 'bg-white text-ink' : 'bg-marker text-white'}`}
        >
          {on ? 'Arrêter la caméra' : 'Écrire avec la main'}
        </button>
        {on && !status && <span>{gesture ? LABELS[gesture] : 'Montrez votre main'}</span>}
      </div>
      {status && <p role="status" className="mt-2">{status}</p>}
      {rate > 0 && <p className="mt-1 text-quiet">Suivi : {rate} images par seconde</p>}
    </section>
  )
}
