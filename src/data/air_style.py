"""Redraw EMNIST characters the way the app draws a finger stroke.

Paper characters have a varying pen width and clean ends. In the air the pen
width is constant and strokes often start or end with a small unwanted tail.

Run once before training with --air: python -m src.data.air_style
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import convolve
from skimage.morphology import skeletonize

from src.data.preprocess import normalize

ZOOM = 6
SIDE = 28 * ZOOM
TAIL_CHANCE = 0.35


def redraw(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """`image` is a prepared 28x28 character in [0, 1]."""
    big = Image.fromarray(image.astype(np.float32)).resize((SIDE, SIDE), Image.Resampling.BICUBIC)
    line = skeletonize(np.asarray(big) > 0.45)
    ys, xs = np.nonzero(line)
    if len(ys) < 5:
        return image
    # Same proportion as render_strokes, with some variation.
    radius = 24 * ZOOM / 8 / 2 * rng.uniform(0.75, 1.3)
    margin = SIDE // 2
    canvas = Image.new("L", (SIDE + 2 * margin,) * 2)
    draw = ImageDraw.Draw(canvas)

    def dot(x, y):
        x, y = x + margin, y + margin
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    for y, x in zip(ys, xs):
        dot(x, y)
    neighbours = convolve(line.astype(int), np.ones((3, 3), int), mode="constant") - 1
    for y, x in np.argwhere(line & (neighbours == 1)):
        if rng.random() > TAIL_CHANCE:
            continue
        near = (np.abs(ys - y) < 12) & (np.abs(xs - x) < 12)
        away = np.arctan2(y - ys[near].mean(), x - xs[near].mean())  # stroke direction
        angle, length = away + rng.normal(0, 0.8), rng.uniform(0.05, 0.22) * SIDE
        turn = rng.normal(0, 0.03)
        for _ in range(int(length)):
            x, y, angle = x + np.cos(angle), y + np.sin(angle), angle + turn
            dot(x, y)
    return normalize(np.asarray(canvas, np.float32) / 255)


def _chunk(job):
    images, seed = job
    rng = np.random.default_rng(seed)
    out = np.stack([redraw(i.astype(np.float32) / 255, rng) for i in images])
    return (out * 255).round().astype(np.uint8)


def redraw_all(images: np.ndarray, seed: int, workers: int = 5) -> np.ndarray:
    jobs = [(part, [seed, i]) for i, part in enumerate(np.array_split(images, 48))]
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(_chunk, jobs)))


if __name__ == "__main__":
    # Imported here so that the worker processes do not each load PyTorch.
    from src.data.dataset import CACHE, load
    from src.data.handwriting import glyphs, long_ones

    x, y = glyphs()
    ones = long_ones(150, np.random.default_rng(5))
    x, y = np.concatenate([x, ones]), np.concatenate([y, np.ones(len(ones), y.dtype)])
    order = np.random.default_rng(6).permutation(len(y))  # share the work evenly
    x, y = (x[order] * 255).round().astype(np.uint8), y[order]
    styles = np.concatenate([redraw_all(x, 3000 + c) for c in range(14)])
    np.savez(CACHE / "handwriting.npz", x=styles, y=np.tile(y, 14))
    print("handwriting", styles.shape, flush=True)

    for split, copies, seed in (("train", 2, 1), ("val", 1, 1000), ("test", 1, 2000)):
        source = (load(split)[0].squeeze(1).numpy() * 255).round().astype(np.uint8)
        drawn = np.stack([redraw_all(source, seed + c) for c in range(copies)])
        np.save(CACHE / f"air_style_{split}.npy", drawn)
        print(split, drawn.shape, flush=True)
