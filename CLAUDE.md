# CLAUDE.md

Air whiteboard: write letters and digits in the air in front of the webcam; our CNN and ViT read them; the board is shared by link. Module project "Deep Learning Avancé", axis 4 (Vision Transformers), teacher Nadjib Bendaoud. **Defence: Tuesday 29 December 2026. No new features after Monday 28 at noon.**

Phases and their status: [ROADMAP.md](ROADMAP.md). How to run and train: [README.md](README.md).

## How to work here

- When the user says "continue", take the next open phase in ROADMAP.md and go on, phase by phase, until the app is ready for production.
- **Checkpoint at the end of each phase:** tests, lint and build green, ROADMAP.md and the section below updated, then one local commit. No push.
- Reply in Tunisian dialect in Latin letters. App, README, ROADMAP and report are in French.
- No MLOps (DVC, MLflow, Docker, CI/CD). Ask before putting anything online.
- Everything stays on `E:` (`C:` is nearly full). Caches: `UV_CACHE_DIR=E:/.cache/uv`, `npm_config_cache=E:/.cache/npm`.
- Never delete `data/air/*.jsonl` (people's recordings) and never commit them.

## Where we stopped (25 December 2026, evening)

Nothing is running. Data is generated in `data/processed/`, `models/cnn_air.pt` is trained. **`models/*.onnx` are still the old models**, so the app does not use the new CNN yet.

Next steps, in order:

1. Train the ViT, from the start (about 32 s per epoch, 20 to 25 minutes):
   `.venv/Scripts/python.exe -u -m src.models.train --model vit --air --epochs 40 --lr 1e-3`
2. `.venv/Scripts/python.exe -m src.models.evaluate`: writes the metrics and exports the new ONNX files. Not yet run since it was rewritten.
3. Score cnn_air, vit_air and their vote on the development recording. If the vote is not better than the CNN, reconsider the default "both".
4. Tests, then start the app: `AIR_RECORD=1 .venv/Scripts/python.exe -m uvicorn backend.app.main:app --port 8010`, board at http://localhost:8010, recording at `#/record`.
5. Retrain `cnn`, `cnn --no-augment`, `vit`, `vit --no-augment` on the new data. In `results/`, all current files except `train_cnn_air.csv` come from the old data and must be replaced; so do the weights in `models/old/`.
6. Phases 4 to 7 of the roadmap, then phase 8.

Waiting on the user: new recordings (own, under a new pseudonym, plus 2 or 3 other people) once the new models are in the app; a try with a real webcam and on two computers; the teacher's written confirmation (axis 4, no MLOps).

## Results on real air writing (first recording, 72 characters, one person)

| Model | Auto | With Letters/Digits mode |
|---|---|---|
| old cnn_air | 69.4% | 73.6% |
| new cnn_air | 77.8% | 84.7% |

With the mode, the new CNN gets 97% on round 1 (mostly capitals) and 72% on round 2 (cursive lowercase). The model was improved after looking at these errors, so this is a **development set**. The final test needs new recordings, with `evaluate --final` run once.

## Gotchas

- fp32 only: fp16 gives NaN on this GTX 16xx.
- Run `src.data.air_style` with `OPENBLAS_NUM_THREADS=1`, or its workers run out of memory.
- `src/data/preprocess.py` is shared by training and the API: a change there means retraining.
- MediaPipe runs in a Web Worker (`frontend/src/lib/hand.worker.js`); on the page itself it blocked drawing. It is pretrained: say so in the report.
- Boards live in memory: one server process only.
- The lint warning in `useCaret.js:27` is known and accepted.
- Browser test tools with a simulated hand video: `E:\aw-test`.
