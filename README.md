# Tableau aérien

Écrire en l'air devant la webcam, voir la lettre reconnue apparaître sur un tableau partagé par lien
(à ouvrir pendant un appel Meet, Zoom ou Teams).

Projet du module Deep Learning Avancé, axe 4 : Vision Transformers, comparés à une base CNN.

## Fonctionnement

1. **MediaPipe Hands** (modèle pré-entraîné de Google) trouve 21 points de la main dans le navigateur.
   La vidéo ne quitte jamais l'ordinateur.
2. Un filtre One Euro stabilise le tracé de l'index.
3. Le tracé (écriture : un doigt, pause : deux, espace : trois, effacer : main ouverte) part vers l'API FastAPI, qui le dessine en image 28×28 au format EMNIST.
4. **Nos modèles**, un CNN et un ViT entraînés de zéro, reconnaissent le caractère (A–Z, 0–9).
5. Un WebSocket envoie le résultat à toutes les personnes connectées au tableau.

## Lancer l'application

Prérequis : [uv](https://docs.astral.sh/uv/) et Node 20 ou plus. Les modèles ONNX sont dans `models/`.

```bash
uv venv --python 3.12
uv pip install -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
uv run --no-project uvicorn backend.app.main:app
```

Ouvrir http://localhost:8000 (documentation de l'API : http://localhost:8000/docs).

- La caméra exige `localhost` ou une adresse https.
- Garder l'onglet du tableau visible : un navigateur met en pause le suivi de la main dans un onglet caché.
- Lancer **un seul** processus serveur : les tableaux sont en mémoire et disparaissent à l'arrêt.

## Entraîner et évaluer

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-train.txt
# Placer gzip.zip (https://www.nist.gov/itl/products-and-services/emnist-dataset) dans data/EMNIST/raw/
# Placer des polices d'écriture libres (Google Fonts, licence OFL) au format .ttf dans data/fonts/
OPENBLAS_NUM_THREADS=1 python -m src.data.air_style   # tracés au doigt simulés, environ 6 minutes
python -m src.models.train --model cnn --air
python -m src.models.train --model vit --air --epochs 40 --lr 1e-3
python -m src.models.evaluate          # validation, export ONNX
python -m src.models.evaluate --final  # test EMNIST et tracés en l'air
```

## Enregistrer le jeu de test « en l'air »

Lancer le serveur avec `AIR_RECORD=1`, puis ouvrir http://localhost:8000/#/record. Chaque personne écrit
les 36 caractères deux fois. Seuls les tracés sont gardés, sous un pseudonyme, dans `data/air/`.

## Tests

```bash
python -m pytest backend
cd frontend && npm run lint
```
