"""EMNIST Balanced, reduced to 0-9 and A-Z, with a stratified validation split."""

import gzip
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.preprocess import CLASSES, normalize

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/EMNIST/raw/gzip.zip"
CACHE = ROOT / "data/processed"


def _read(name: str, offset: int) -> np.ndarray:
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw = gzip.decompress(archive.read(f"gzip/emnist-balanced-{name}.gz"))
    return np.frombuffer(raw, np.uint8, offset=offset)


def raw_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Original images (upright) and labels for `train` or `test`."""
    images = _read(f"{split}-images-idx3-ubyte", 16).reshape(-1, 28, 28)
    labels = _read(f"{split}-labels-idx1-ubyte", 8)
    keep = labels < len(CLASSES)  # 36-46 are extra lowercase classes
    return images[keep].transpose(0, 2, 1), labels[keep]  # stored transposed


def _prepared(split: str) -> tuple[np.ndarray, np.ndarray]:
    path = CACHE / f"{split}.npz"
    if not path.exists():
        images, labels = raw_split(split)
        out = np.stack([normalize(i.astype(np.float32) / 255) for i in images])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, x=(out * 255).round().astype(np.uint8), y=labels)
    data = np.load(path)
    return data["x"], data["y"]


def load(split: str, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """`train`, `val` (10% of the official training set) or `test`."""
    x, y = _prepared("test" if split == "test" else "train")
    if split != "test":
        rng = np.random.default_rng(0)
        val = np.zeros(len(y), bool)
        for c in range(len(CLASSES)):
            rows = np.flatnonzero(y == c)
            val[rng.choice(rows, len(rows) // 10, replace=False)] = True
        chosen = val if split == "val" else ~val
        x, y = x[chosen], y[chosen]
    images = torch.from_numpy(x.copy()).to(device).float().div_(255).unsqueeze(1)
    return images, torch.from_numpy(y.astype(np.int64)).to(device)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random geometry and pen width, computed on the GPU for a whole batch."""
    n, device = len(x), x.device

    def uniform(low, high, *shape):
        return torch.rand(n, *shape, device=device) * (high - low) + low

    angle = uniform(-0.3, 0.3)  # about 17 degrees
    sx, sy, shear = uniform(0.85, 1.25), uniform(0.85, 1.25), uniform(-0.25, 0.25)
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack(
        [
            torch.stack([sx * cos, sx * (shear * cos - sin), uniform(-0.12, 0.12)], 1),
            torch.stack([sy * sin, sy * (shear * sin + cos), uniform(-0.12, 0.12)], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # Smooth random displacement: imitates an unsteady hand.
    wobble = F.interpolate(torch.randn(n, 2, 5, 5, device=device), 28, mode="bicubic")
    grid = grid + wobble.permute(0, 2, 3, 1) * uniform(0, 0.07, 1, 1, 1)
    x = F.grid_sample(x, grid, align_corners=False)
    pick = uniform(0, 1, 1, 1, 1)
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 2, 1, 1)[..., :28, :28]
    x = torch.where(pick < 0.2, thick, x)
    return torch.where(pick > 0.85, thin, x).clamp(0, 1)
