"""Loads the ONNX models and turns an ink map into a prediction."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from backend.app.schemas import Prediction, Score
from src.data.preprocess import CLASSES, class_mask, normalize
from src.utils.attention import heatmap, overlay_png

NAMES = ("cnn", "vit")


class Recognizer:
    def __init__(self, folder: Path):
        info = folder / "metadata.json"
        self.metadata = json.loads(info.read_text("utf-8")) if info.exists() else {}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.sessions = {
            name: ort.InferenceSession(
                str(folder / f"{name}.onnx"), options, providers=["CPUExecutionProvider"]
            )
            for name in NAMES
            if (folder / f"{name}.onnx").exists()
        }

    @property
    def default(self) -> str:
        chosen = self.metadata.get("default")
        return chosen if chosen and self.has(chosen) else next(iter(self.sessions), "")

    def has(self, model: str | None) -> bool:
        needed = NAMES if model == "both" else [model] if model else []
        return all(name in self.sessions for name in needed)

    def _run(self, ink: np.ndarray, mode: str, model: str | None):
        """With "both", the two models vote: their probabilities are averaged."""
        model = model or self.default
        character = normalize(ink)
        start = time.perf_counter()
        votes = []
        for name in NAMES if model == "both" else [model]:
            logits, maps = self.sessions[name].run(None, {"image": character[None, None]})
            scores = np.where(class_mask(mode), logits[0], -np.inf)
            scores = np.exp(scores - scores.max())
            votes.append(scores / scores.sum())
        elapsed = (time.perf_counter() - start) * 1000
        return model, character, np.mean(votes, axis=0), maps[0], elapsed

    def predict(self, ink: np.ndarray, mode: str = "auto", model: str | None = None) -> Prediction:
        name, _, p, _, elapsed = self._run(ink, mode, model)
        top = np.argsort(-p)[:5]
        return Prediction(
            label=CLASSES[top[0]],
            scores=[Score(label=CLASSES[i], probability=min(1.0, float(p[i]))) for i in top],
            model=name,
            inference_ms=round(elapsed, 2),
        )

    def explain(self, ink: np.ndarray, mode: str = "auto", model: str | None = None) -> bytes:
        _, character, p, maps, _ = self._run(ink, mode, model)
        return overlay_png(character, heatmap(maps, int(p.argmax())))
