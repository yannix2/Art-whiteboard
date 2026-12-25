/** Top answers. Clicking one corrects the character on the board. */
export default function ScoreBars({ result, chosen, onChoose }) {
  if (!result) return <p className="text-quiet">Écrivez un caractère : les scores du modèle s’affichent ici.</p>
  return (
    <>
      <ul className="space-y-1">
        {result.scores.map((s) => (
          <li key={s.label}>
            <button
              onClick={() => onChoose(s.label)}
              disabled={!onChoose}
              aria-pressed={s.label === chosen}
              title={onChoose && `Remplacer par ${s.label}`}
              className="flex w-full items-center gap-3 rounded-md px-1 py-0.5 text-left enabled:hover:bg-white"
            >
              <span className={`w-5 text-xl ${s.label === chosen ? 'font-bold text-marker' : ''}`}>{s.label}</span>
              <span className="h-3 flex-1 overflow-hidden rounded-full bg-metal/50">
                <span
                  className="block h-full origin-left rounded-full bg-marker transition-transform duration-300"
                  style={{ transform: `scaleX(${s.probability})` }}
                />
              </span>
              <span className="w-12 text-right tabular-nums">{Math.round(s.probability * 100)} %</span>
            </button>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-quiet">
        Calcul {{ both: 'CNN + ViT', cnn: 'CNN', vit: 'ViT' }[result.model]} : {result.inference_ms.toFixed(1)} ms. Aller-retour :{' '}
        {Math.round(result.client_ms)} ms.
      </p>
    </>
  )
}
