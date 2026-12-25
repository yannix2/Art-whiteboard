# Feuille de route

Soutenance : **mardi 29 décembre 2026**. Plus de nouvelle fonction après lundi 28 à midi.

État au vendredi 25 décembre au soir : `[x]` fait et vérifié, `[ ]` à faire.

| Phase | Module | Quand | État |
|---|---|---|---|
| 1 | Données | Ven. 25 | Terminé |
| 2 | Modèles CNN et ViT | Ven. 25 | En cours |
| 3 | API de reconnaissance | Ven. 25 | À revérifier avec le ViT |
| 4 | Suivi de la main | Sam. 26 | À tester avec une vraie main |
| 5 | Tableau partagé | Sam. 26 | À tester sur deux ordinateurs |
| 6 | Jeu de test « en l'air » et évaluation | Dim. 27 | À faire |
| 7 | Rapport et préparation orale | Lun. 28 | À faire |
| 8 | Mise en ligne (facultatif) | Lun. 28 | À décider |

## Phase 1 : données (`src/data/`)

- [x] EMNIST Balanced réduit à 36 classes : 77 760 images d'entraînement, 8 640 de validation, 14 400 de test
- [x] Prétraitement unique, partagé par l'entraînement et l'API
- [x] Augmentation : rotation, échelle, décalage, épaisseur, déformation

**Terminé quand :** les images sont droites et les tracés dessinés ressemblent à EMNIST.

## Phase 2 : modèles (`src/models/`)

- [x] CNN de référence : 92,3 % en validation
- [ ] ViT entraîné de zéro
- [ ] Les deux modèles sans augmentation, pour mesurer son effet
- [ ] Export ONNX des versions finales, sorties identiques à PyTorch

**Terminé quand :** `results/metrics_val.json` contient les quatre modèles.

## Phase 3 : API (`backend/`)

- [x] `/health`, `/model/metadata`, `/predict`, `/predict/visualize`, et les versions par tracé
- [x] Erreurs 400, 413 et 503
- [ ] Les 14 tests passent (9 aujourd'hui, les 5 autres attendent le ViT)

**Terminé quand :** `python -m pytest backend` est entièrement vert.

## Phase 4 : suivi de la main (`frontend/src/components/HandTracker.jsx`)

- [x] MediaPipe dans le navigateur, filtre One Euro, gestes
- [x] Essai avec une vidéo simulée : `L` reconnu
- [ ] Essai avec une vraie webcam : A–Z et 0–9, lumière normale et faible
- [ ] Réglage des gestes et de la pause selon les essais

**Terminé quand :** chaque membre écrit son prénom sans toucher la souris.

## Phase 5 : tableau partagé (`backend/app/rooms.py`, `frontend/src/`)

- [x] Lien partagé, mise à jour en direct, rattrapage pour les retardataires
- [x] Texte à la suite, espace, nouvelle ligne, effacer, dessin libre, export PNG
- [ ] Correction d'une lettre en un clic et reconnexion après coupure : à tester
- [ ] Essai sur deux ordinateurs pendant un appel Meet

**Terminé quand :** une deuxième personne lit le tableau pendant un appel.

## Phase 6 : test « en l'air » et évaluation

- [ ] Enregistrer les 36 caractères, deux fois par personne (page `#/record`)
- [ ] Évaluation finale, une seule fois : `python -m src.models.evaluate --final`
- [ ] CNN contre ViT, avec et sans augmentation, avec et sans filtre
- [ ] Cartes d'attention et analyse des erreurs

**Terminé quand :** `results/metrics_test.json` contient les résultats EMNIST et « en l'air ».

## Phase 7 : rapport et oral

- [ ] Rapport LaTeX en français, chaque chiffre venant de `results/`
- [ ] README suivi pas à pas sur un autre ordinateur
- [ ] Chaque membre explique le CNN, le ViT, l'API et le WebSocket
- [ ] Deux répétitions complètes, dont une sans internet

**Terminé quand :** la démonstration tient en 5 minutes.

## Phase 8 : mise en ligne (facultatif)

- [ ] Hébergeur avec HTTPS et WebSocket, un seul processus
- [ ] Limite de requêtes avant l'ouverture au public
- [ ] Même parcours de test sur l'adresse publique

**Seulement si** les phases 1 à 7 sont terminées.

## À confirmer avec l'enseignant

- [ ] Sujet accepté dans l'axe 4 (Vision Transformers)
- [ ] Partie MLOps (DVC, MLflow, Docker, CI/CD) non exigée

## Après la soutenance

Mots entiers, lettres arabes, module Google Meet, tableaux sauvegardés, comptes utilisateurs.
