import { useState } from 'react'

const EXAMPLES = ['A', 'B', 'G', 'K', 'R', '2', '5', '8']

/** Drag and drop, file picker and one-click examples. */
export default function ImageTest({ onFile }) {
  const [over, setOver] = useState(false)
  const example = async (name) => {
    const blob = await (await fetch(`/examples/${name}.png`)).blob()
    onFile(new File([blob], `${name}.png`, { type: 'image/png' }))
  }
  return (
    <div>
      <label
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0])
        }}
        className={`block cursor-pointer rounded-lg border-2 border-dashed p-3 text-center focus-within:border-marker ${over ? 'border-marker bg-white' : 'border-quiet'}`}
      >
        Déposez une image, ou choisissez un fichier
        <input
          type="file"
          accept="image/*"
          className="sr-only"
          onChange={(e) => {
            if (e.target.files[0]) onFile(e.target.files[0])
            e.target.value = ''
          }}
        />
      </label>
      <div className="mt-2 grid grid-cols-8 gap-1">
        {EXAMPLES.map((name) => (
          <button key={name} onClick={() => example(name)} aria-label={`Exemple ${name}`}>
            <img src={`/examples/${name}.png`} alt="" className="w-full rounded" />
          </button>
        ))}
      </div>
    </div>
  )
}
