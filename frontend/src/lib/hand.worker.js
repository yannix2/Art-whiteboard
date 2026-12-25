// Finger tracking runs here, away from the page: the model takes longer than a
// screen refresh, and would otherwise freeze the drawing.
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'

let landmarker

async function start(delegate) {
  const files = await FilesetResolver.forVisionTasks(`${location.origin}/mediapipe/wasm`, true)
  landmarker = await HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/mediapipe/hand_landmarker.task', delegate },
    runningMode: 'VIDEO',
    numHands: 1,
  })
}

onmessage = async ({ data }) => {
  if (data.start) {
    try {
      await start(data.start)
      postMessage({ ready: true })
    } catch (error) {
      postMessage({ error: String(error?.message ?? error) })
    }
    return
  }
  const { frame, time } = data
  const began = performance.now()
  try {
    const found = landmarker.detectForVideo(frame, time)
    postMessage({
      time,
      hand: found.landmarks[0],
      world: found.worldLandmarks[0],
      cost: performance.now() - began,
    })
  } catch (error) {
    postMessage({ error: String(error?.message ?? error) })
  } finally {
    frame.close()
  }
}
