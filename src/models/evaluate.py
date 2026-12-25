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

from src.data.dataset import ROOT, load
from src.data.preprocess import CLASSES, class_mask, normalize, render_strokes
from src.models.architecture import MODELS

AIR = ROOT / "data/air"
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
    report = {}
    for name in ("cnn", "cnn_noaug", "vit", "vit_noaug"):
        if not (ROOT / f"models/{name}.pt").exists():
            continue
        model = restore(name)
        logits = logits_of(model, x)
        report[name] = {split: score(logits, y)}
        for kind in ("smooth", "raw") if final else ():
            if (air := air_set(kind)) is not None:
                air_logits = logits_of(model, air[0])
                report[name][f"air_{kind}"] = score(air_logits, air[1]) | {"samples": len(air[1])}
                if kind == "smooth":
                    confusion(air_logits, air[1], f"{name}_air")
        if name in MODELS:
            confusion(logits, y, f"{name}_{split}")
            report[name] |= export(name, model, x)
            report[name]["parameters"] = sum(q.numel() for q in model.parameters())
    (ROOT / f"results/metrics_{split}.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))

    served = [n for n in MODELS if n in report]
    quality = lambda n: {  # noqa: E731
        f"{part}_{k}": v
        for part, values in report[n].items() if isinstance(values, dict)
        for k, v in values.items()
    }  # fmt: skip
    # The default is chosen on validation, never on the test set.
    validation = {n: torch.load(ROOT / f"models/{n}.pt", weights_only=True)["val"] for n in served}
    metadata = {
        "default": max(validation, key=validation.get),
        "models": [
            {
                "name": n,
                "architecture": ARCHITECTURES[n],
                "parameters": report[n]["parameters"],
                "metrics": quality(n),
            }
            for n in served
        ],
    }
    (ROOT / "models/metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
