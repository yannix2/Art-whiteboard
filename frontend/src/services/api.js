async function call(path, options) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('Le serveur ne répond pas. Vérifiez qu’il est lancé.')
  }
  if (response.ok) return response
  const messages = {
    400: 'Aucun caractère trouvé dans cette image.',
    403: 'L’enregistrement est désactivé sur ce serveur.',
    413: 'Image trop grande : 5 Mo maximum.',
    503: 'Le modèle n’est pas encore chargé.',
  }
  throw new Error(messages[response.status] ?? `Erreur du serveur (${response.status}).`)
}

const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

async function timed(path, options) {
  const start = performance.now()
  const result = await (await call(path, options)).json()
  return { ...result, client_ms: performance.now() - start }
}

const form = (file) => {
  const body = new FormData()
  body.append('file', file)
  return { method: 'POST', body }
}

const picture = async (path, options) => URL.createObjectURL(await (await call(path, options)).blob())

export const predictStrokes = (body) => timed('/predict/strokes', json(body))
export const explainStrokes = (body) => picture('/predict/strokes/visualize', json(body))
export const predictImage = (file, q) => timed(`/predict?${new URLSearchParams(q)}`, form(file))
export const explainImage = (file, q) =>
  picture(`/predict/visualize?${new URLSearchParams(q)}`, form(file))
export const createRoom = async () => (await (await call('/rooms', { method: 'POST' })).json()).id
export const saveRecording = (body) => call('/recordings', json(body))
