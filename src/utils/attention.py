"""Heatmaps that show where a model looked (numpy only, used by the API)."""

import io

import numpy as np
from PIL import Image


def rollout(attention: np.ndarray) -> np.ndarray:
    """Attention rollout (Abnar & Zuidema, 2020). Input: layers, heads, 50, 50."""
    tokens = attention.shape[-1]
    result = np.eye(tokens)
    for layer in attention.mean(axis=1):
        step = layer + np.eye(tokens)  # the identity stands for the skip connection
        result = step / step.sum(-1, keepdims=True) @ result
    return result[0, 1:].reshape(7, 7)  # class token -> the 49 patches


def heatmap(maps: np.ndarray, class_index: int) -> np.ndarray:
    """7x7 map in [0, 1]. CNN maps are (classes, 7, 7), ViT maps (layers, heads, 50, 50)."""
    heat = np.maximum(maps[class_index], 0) if maps.ndim == 3 else rollout(maps)
    heat = heat - heat.min()
    return heat / max(float(heat.max()), 1e-9)


def overlay_png(character: np.ndarray, heat: np.ndarray, size: int = 280) -> bytes:
    """Blend the heatmap (blue = ignored, red = important) with the character."""
    h = np.asarray(
        Image.fromarray(heat.astype(np.float32)).resize((size, size), Image.Resampling.BICUBIC)
    ).clip(0, 1)
    c = np.asarray(
        Image.fromarray(character.astype(np.float32)).resize((size, size), Image.Resampling.BICUBIC)
    ).clip(0, 1)
    colour = np.stack([h, 1 - np.abs(2 * h - 1), 1 - h], -1)
    rgb = colour * 0.55 + c[..., None] * 0.45
    buffer = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()
