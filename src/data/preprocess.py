"""Image preparation shared by training, evaluation and the API.

Only numpy and Pillow are used, so the API does not need PyTorch.
"""

import numpy as np
from PIL import Image, ImageDraw

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SIZE = 28  # model input
INNER = 24  # longest side of the character inside the input
INK = 0.25  # a pixel above this level counts as ink


class BlankImageError(ValueError):
    """The image contains no visible character."""


def normalize(ink: np.ndarray) -> np.ndarray:
    """Crop, scale and centre a character. `ink` is 2D in [0, 1], 1 = ink."""
    ys, xs = np.where(ink > INK)
    if len(ys) == 0:
        raise BlankImageError("No character found in the image")
    crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = INNER / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(crop.astype(np.float32)).resize(
        (new_w, new_h), Image.Resampling.BILINEAR
    )
    out = np.zeros((SIZE, SIZE), np.float32)
    top, left = (SIZE - new_h) // 2, (SIZE - new_w) // 2
    out[top : top + new_h, left : left + new_w] = np.clip(np.asarray(small), 0, 1)
    peak = out.max()
    return out / peak if peak > 0 else out


def ink_from_image(image: Image.Image) -> np.ndarray:
    """Turn an uploaded picture into an ink map, whatever its polarity."""
    if "A" in image.getbands():
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image.convert("RGBA"))
    grey = np.asarray(image.convert("L"), np.float32) / 255
    border = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    ink = np.abs(grey - np.median(border))
    peak = ink.max()
    if peak < 0.15:
        raise BlankImageError("No character found in the image")
    return ink / peak


def steady_path(stroke: np.ndarray, extent: float) -> np.ndarray:
    """Evenly spaced points, lightly averaged: removes what is left of the shaking."""
    lengths = np.hypot(*np.diff(stroke, axis=0).T)
    along = np.concatenate([[0], np.cumsum(lengths)])
    step = extent / 60
    if along[-1] < 4 * step:
        return stroke
    at = np.linspace(0, along[-1], int(along[-1] / step) + 1)
    even = np.stack([np.interp(at, along, stroke[:, k]) for k in (0, 1)], 1)
    padded = np.pad(even, ((2, 2), (0, 0)), "edge")
    weights = np.array([1, 4, 6, 4, 1]) / 16
    return np.stack([np.convolve(padded[:, k], weights, "valid") for k in (0, 1)], 1)


def render_strokes(strokes: list[list[tuple[float, float]]], canvas: int = 224) -> np.ndarray:
    """Draw finger strokes with a pen width close to EMNIST handwriting."""
    points = np.array([p for stroke in strokes for p in stroke], np.float32)
    if len(points) == 0:
        raise BlankImageError("The stroke is empty")
    low = points.min(axis=0)
    extent = float((points.max(axis=0) - low).max())
    pen = canvas // 9
    scale = (canvas - 2 * pen) / max(extent, 1e-6)
    image = Image.new("L", (canvas, canvas), 0)
    draw = ImageDraw.Draw(image)
    r = pen / 2
    for stroke in strokes:
        smooth = steady_path(np.array(stroke, np.float32), extent)
        path = [tuple(p) for p in (smooth - low) * scale + pen]
        if len(path) > 1:
            draw.line(path, fill=255, width=pen, joint="curve")
        for x, y in path:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(image, np.float32) / 255


def class_mask(mode: str) -> np.ndarray:
    """Classes allowed in a writing mode: auto, letters or digits."""
    is_digit = np.array([c.isdigit() for c in CLASSES])
    return {"auto": np.ones(len(CLASSES), bool), "letters": ~is_digit, "digits": is_digit}[mode]
