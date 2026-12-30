"""In-plane SR model registry. All models receive an already lifted image."""

from functools import partial

from torch import nn

from .controls import Direct, Haar, Progressive, ThreeHeads
from .ip001 import Relay

MODELS = {
    "plain": partial(Direct, matched=False),
    "direct": partial(Direct, matched=True),
    "three": ThreeHeads,
    "haar": Haar,
    "progressive": Progressive,
    "ip001": Relay,
    "xy": partial(Relay, fusion="xy"),
    "yx": partial(Relay, fusion="yx"),
    "adaptive": partial(Relay, fusion="adaptive"),
}


def build_model(name: str, width: int = 32, depth: int = 4, **params) -> nn.Module:
    return MODELS[name](width, depth, **params)
