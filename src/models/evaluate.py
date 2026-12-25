"""Measure the trained models and export them to ONNX.

python -m src.models.evaluate            validation set (use this while tuning)
python -m src.models.evaluate --final    EMNIST test set + air recordings
"""

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import confusion_matrix, f1_score

from src.data.dataset import ROOT, load, load_air_style
from src.data.preprocess import CLASSES, class_mask, normalize, render_strokes
from src.models.architecture import MODELS

AIR = ROOT / "data/air"
TRAINED = [m + style for m in MODELS for style in ("_noaug", "", "_air")]
ARCHITECTURES = {
    "cnn": "CNN, 4 couches de convolution",
    "vit": "Vision Transformer, patchs 4x4, 6 blocs, 4 têtes",
}


def restore(name: str):
    saved = torch.load(ROOT / f"models/{name}.pt", map_location="cpu", weights_only=True)
    model = MODELS[name.split("_")[0]]()
    model.load_state_dict(saved["state"])
    return model.eval()


@torch.no_grad()
def logits_of(model, x) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    out = torch.cat([model(b.to(device))[0].cpu() for b in x.split(1000)]).numpy()
    model.cpu()
    return out


def vote(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Log of the average probability of two models, as in the API ('both')."""
    p = [np.exp(x - x.max(1, keepdims=True)) for x in (a, b)]
    return np.log(sum(x / x.sum(1, keepdims=True) for x in p) / 2 + 1e-12)


def score(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Quality in Auto mode, and when the user says 'letters' or 'digits'."""
    guess = logits.argmax(1)
    digits = class_mask("digits")
    known = np.where(digits[y][:, None], digits, ~digits)
    return {
        "accuracy": round(float((guess == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, guess, average="macro")), 4),
        "accuracy_with_mode": round(
            float((np.where(known, logits, -np.inf).argmax(1) == y).mean()), 4
        ),
    }


def confusion(logits, y, name):
    matrix = confusion_matrix(y, logits.argmax(1), labels=range(len(CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7.2))
    shown = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(36), CLASSES)
    ax.set_yticks(range(36), CLASSES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    fig.colorbar(shown, label="Proportion de la classe réelle")
    fig.tight_layout()
    fig.savefig(ROOT / f"results/confusion_{name}.png", dpi=150)
    plt.close(fig)


def air_set(kind: str):
    """Air recordings, `raw` or `smooth`, drawn exactly as the API draws them."""
    rows = [json.loads(line) for f in sorted(AIR.glob("*.jsonl")) for line in open(f, "rb")]
    if not rows:
        return None
    x = np.stack([normalize(render_strokes(r[kind])) for r in rows])
    return torch.from_numpy(x).unsqueeze(1), np.array([CLASSES.index(r["label"]) for r in rows])


def export(name: str, model, x) -> dict[str, float]:
    path = ROOT / f"models/{name}.onnx"
    torch.onnx.export(
        model, (x[:1],), str(path), input_names=["image"], output_names=["logits", "maps"],
        opset_version=18, dynamo=True, external_data=False,
    )  # fmt: skip
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    sample = x[:200]
    with torch.no_grad():
        expected = torch.cat([model(i[None])[0] for i in sample]).numpy()
    times, got = [], []
    for image in sample.numpy():
        start = time.perf_counter()
        got.append(session.run(None, {"image": image[None]})[0])
        times.append((time.perf_counter() - start) * 1000)
    gap = float(np.abs(np.concatenate(got) - expected).max())
    assert gap < 1e-3, f"ONNX and PyTorch disagree ({gap})"
    return {
        "onnx_ms_median": round(float(np.median(times)), 2),
        "onnx_mb": round(path.stat().st_size / 1e6, 2),
        "onnx_max_gap": float(f"{gap:.1e}"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    final = p.parse_args().final
    split = "test" if final else "val"
    x, y = load(split)
    y = y.numpy()
    # Three kinds of images: paper, simulated finger strokes, real recordings.
    sets = {split: (x, y), f"{split}_air_style": (load_air_style(split)[0].float() / 255, y)}
    for kind in ("smooth", "raw"):
        if final and (air := air_set(kind)) is not None:
            sets[f"air_{kind}"] = air

    report, logits = {}, {}
    for name in TRAINED:
        if (ROOT / f"models/{name}.pt").exists():
            model = restore(name)
            logits[name] = {key: logits_of(model, data[0]) for key, data in sets.items()}
            report[name] = {key: score(logits[name][key], data[1]) for key, data in sets.items()}

    # The app serves the version trained on finger strokes, once it exists.
    served = {m: next(n for n in (m + "_air", m) if n in report) for m in MODELS}
    logits["both"] = {
        key: vote(logits[served["cnn"]][key], logits[served["vit"]][key]) for key in sets
    }
    report["both"] = {key: score(logits["both"][key], data[1]) for key, data in sets.items()}
    for name in (*served.values(), "both"):
        for key, data in sets.items():
            if key != "air_raw":
                confusion(logits[name][key], data[1], f"{name}_{key}")
    for m, name in served.items():
        model = restore(name)
        report[name] |= export(m, model, x)
        report[name]["parameters"] = sum(q.numel() for q in model.parameters())
    if final and "air_smooth" in sets:
        report["air_recordings"] = len(sets["air_smooth"][1])
    (ROOT / f"results/metrics_{split}.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))

    metadata = {
        "default": "both",
        "models": [
            {
                "name": m,
                "architecture": ARCHITECTURES[m],
                "parameters": report[name]["parameters"],
                "metrics": {
                    f"{key}_{k}": v for key in sets for k, v in report[name][key].items()
                },
            }
            for m, name in served.items()
        ],
    }
    text = json.dumps(metadata, indent=2, ensure_ascii=False)
    (ROOT / "models/metadata.json").write_text(text, "utf-8")


if __name__ == "__main__":
    main()
