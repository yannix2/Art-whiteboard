"""The two networks we compare. Both return (logits, maps).

`maps` explains the decision: class activation maps for the CNN, attention
matrices for the ViT. Exporting it lets the API draw explanations without PyTorch.
"""

import torch
from torch import nn

from src.data.preprocess import CLASSES

N = len(CLASSES)


class CNN(nn.Module):
    """Baseline: four convolutions, then global average pooling."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]

        self.features = nn.Sequential(
            *block(1, 32), *block(32, 64), nn.MaxPool2d(2),
            *block(64, 128), nn.MaxPool2d(2), *block(128, 256),
        )  # fmt: skip
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, N)

    def forward(self, x):
        f = self.features(x)  # B, 256, 7, 7
        logits = self.fc(self.dropout(f.mean((2, 3))))
        cam = torch.einsum("bchw,kc->bkhw", f, self.fc.weight)
        return logits, cam


class Block(nn.Module):
    """Pre-norm Transformer block, written out so that attention stays visible."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each: B, heads, T, d/heads
        attention = (q @ k.transpose(-2, -1) * self.scale).softmax(-1)
        x = x + self.dropout(self.proj((attention @ v).transpose(1, 2).reshape(b, t, d)))
        return x + self.dropout(self.mlp(self.norm2(x))), attention


class ViT(nn.Module):
    """28x28 image -> 49 patches of 4x4 + a class token -> Transformer."""

    def __init__(self, dim: int = 128, depth: int = 6, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.patches = nn.Conv2d(1, dim, kernel_size=4, stride=4)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(torch.randn(1, 50, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, N)

    def forward(self, x):
        x = self.patches(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.position
        maps = []
        for block in self.blocks:
            x, attention = block(x)
            maps.append(attention)
        return self.fc(self.norm(x[:, 0])), torch.stack(maps, 1)  # B, L, heads, 50, 50


MODELS = {"cnn": CNN, "vit": ViT}
