"""Extra handwriting styles from open-licence fonts (Google Fonts, OFL).

EMNIST was collected in the United States. It lacks habits that are common here:
the 1 with a long upstroke, and the cursive small letters taught at school.
Each glyph is reduced to its centre line and redrawn as a finger stroke.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.preprocess import CLASSES, BlankImageError, normalize, render_strokes

FOLDER = Path(__file__).resolve().parents[2] / "data/fonts"


def glyphs() -> tuple[np.ndarray, np.ndarray]:
    """Every digit, capital and small letter of every font, as 28x28 images."""
    images, labels = [], []
    for path in sorted(FOLDER.glob("*.ttf")):
        font = ImageFont.truetype(str(path), 120)
        for index, name in enumerate(CLASSES):
            for text in dict.fromkeys((name, name.lower())):
                page = Image.new("L", (400, 400))
                ImageDraw.Draw(page).text((130, 100), text, font=font, fill=255)
                try:
                    images.append(normalize(np.asarray(page, np.float32) / 255))
                    labels.append(index)
                except BlankImageError:
                    pass  # the font has no such character
    return np.stack(images), np.array(labels)


def long_ones(count: int, rng: np.random.Generator) -> np.ndarray:
    """The French 1: a long upstroke, a straight line down, sometimes a base."""
    images = []
    for _ in range(count):
        width, start, lean = rng.uniform(0.2, 0.75), rng.uniform(0.35, 1.0), rng.normal(0.05, 0.08)
        corners = [(0, start), (width, 0), (width + lean, 1)]
        strokes = [[(p + (q - p) * t, r + (s - r) * t) for t in np.linspace(0, 1, 15)]
                   for (p, r), (q, s) in zip(corners, corners[1:])]  # fmt: skip
        strokes = [strokes[0] + strokes[1]]
        if rng.random() < 0.3:
            foot = width + lean
            strokes.append([(foot + d, 1) for d in np.linspace(-0.25, 0.25, 10)])
        images.append(normalize(render_strokes(strokes)))
    return np.stack(images)
