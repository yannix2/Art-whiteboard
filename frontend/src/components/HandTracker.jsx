import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import { useEffect, useRef, useState } from 'react'
import { readGesture, steady, toBoard } from '../lib/gesture'
import { pointFilter } from '../lib/oneEuro'

const LABELS = { write: 'Écriture', move: 'Pause', space: 'Espace', open: 'Main ouverte', rest: 'Au repos' }

async function createLandmarker() {
  const files = await FilesetResolver.forVisionTasks('/mediapipe/wasm')
  const make = (delegate) =>
    HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: '/mediapipe/hand_landmarker.task', delegate },
      runningMode: 'VIDEO',
      numHands: 1,
    })
  return make('GPU').catch(() => make('CPU'))
}

const cameraError = (error) => {
  if (!navigator.mediaDevices) return 'La caméra exige une adresse https ou localhost.'
  if (error.name === 'NotAllowedError') return 'Autorisez la caméra dans le navigateur, puis réessayez.'
  if (error.name === 'NotFoundError') return 'Aucune caméra trouvée. Vous pouvez écrire à la souris.'
  if (error.name === 'NotReadableError') return 'La caméra est utilisée par une autre application (Meet, Zoom…).'
  return `La caméra n’a pas démarré : ${error.message}`
}

/** Webcam preview. Calls onFrame({ gesture, point, raw }) for every picture;
 * point is null when no hand is visible. The video stays in the browser. */
export default function HandTracker({ onFrame }) {
  const [on, setOn] = useState(false)
  const [status, setStatus] = useState('')
  const [gesture, setGesture] = useState(null)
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
    let landmarker
    let frame
    let filter = pointFilter()
    let settle = steady()
    const element = video.current

    const loop = () => {
      if (stopped) return
      frame = requestAnimationFrame(loop)
      if (element.readyState < 2 || element.currentTime === loop.seen) return
      loop.seen = element.currentTime
      const now = performance.now()
      const hand = landmarker.detectForVideo(element, now).landmarks[0]
      const { videoWidth: w, videoHeight: h } = element
      const c = canvas.current
      if (c.width !== w) Object.assign(c, { width: w, height: h })
      const g = c.getContext('2d')
      g.clearRect(0, 0, w, h)
      if (!hand) {
        filter = pointFilter()
        settle = steady()
        setGesture(null)
        callback.current({ gesture: 'rest', point: null })
        return
      }
      const now_ = settle(readGesture(hand))
      g.fillStyle = '#ffffff'
      hand.forEach((p) => g.fillRect(p.x * w - 2, p.y * h - 2, 4, 4))
      g.fillStyle = now_ === 'write' ? '#d6283b' : '#1f4fd8'
      g.beginPath()
      g.arc(hand[8].x * w, hand[8].y * h, 9, 0, 7)
      g.fill()
      const raw = toBoard(hand[8], w / h)
      setGesture(now_)
      callback.current({ gesture: now_, raw, point: filter(...raw, now) })
    }

    const start = async () => {
      try {
        setStatus('Démarrage de la caméra…')
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 360 }, frameRate: { ideal: 30 } },
        })
        if (stopped) return stream.getTracks().forEach((t) => t.stop())
        element.srcObject = stream
        await element.play()
        setStatus('Chargement du suivi de la main…')
        landmarker = await createLandmarker()
        if (stopped) return landmarker.close()
        setStatus('')
        loop()
      } catch (error) {
        if (stopped) return
        stream?.getTracks().forEach((t) => t.stop())
        setStatus(cameraError(error))
        setOn(false)
      }
    }
    start()
    return () => {
      stopped = true
      cancelAnimationFrame(frame)
      stream?.getTracks().forEach((t) => t.stop())
      landmarker?.close()
      callback.current({ gesture: 'rest', point: null })
      setGesture(null)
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
    </section>
  )
}
