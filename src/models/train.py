"""Train one model: python -m src.models.train --model cnn|vit [--no-augment]"""

import argparse
import csv
import time

import torch
import torch.nn.functional as F

from src.data.dataset import ROOT, augment, load
from src.models.architecture import MODELS


@torch.no_grad()
def accuracy(model, x, y) -> float:
    model.eval()
    hits = sum((model(a)[0].argmax(1) == b).sum() for a, b in zip(x.split(2000), y.split(2000)))
    return hits.item() / len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--overfit", action="store_true", help="smoke test on one small batch")
    a = p.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = load("train", device)
    vx, vy = load("val", device)
    if a.overfit:
        pick = torch.randperm(len(y), device=device)[:128]
        x, y = x[pick], y[pick]
        vx, vy, a.no_augment, a.batch, a.epochs = x, y, True, 128, 150

    model = MODELS[a.model]().to(device)
    # fp32 on purpose: half precision gives NaN on GTX 16xx cards.
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = max(1, len(y) // a.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=a.epochs * steps)
    name = a.model + ("_noaug" if a.no_augment else "")
    best, rows, start = 0.0, [], time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order, total = torch.randperm(len(y), device=device), 0.0
        for i in range(steps):
            rows_i = order[i * a.batch : (i + 1) * a.batch]
            batch = x[rows_i] if a.no_augment else augment(x[rows_i])
            loss = F.cross_entropy(model(batch)[0], y[rows_i], label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach()
        val = accuracy(model, vx, vy)
        rows.append([epoch, round(float(total) / steps, 4), round(val, 4), round(time.time() - start)])
        if not a.overfit or epoch % 50 == 0:
            print(name, *rows[-1], flush=True)
        if val > best and not a.overfit:
            best = val
            torch.save({"state": model.state_dict(), "val": val, "args": vars(a)}, ROOT / f"models/{name}.pt")
    if not a.overfit:
        with open(ROOT / f"results/train_{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows([["epoch", "loss", "val_accuracy", "seconds"], *rows])


if __name__ == "__main__":
    main()
