"""In-plane SR model registry. All models receive an already lifted image."""

from torch import nn

from .controls import Direct, Haar, Progressive, ThreeHeads
from .ip001 import Relay

MODELS = {
    "plain": lambda w, d: Direct(w, d, matched=False),
    "direct": lambda w, d: Direct(w, d, matched=True),
    "three": ThreeHeads,
    "haar": Haar,
    "progressive": Progressive,
    "ip001": Relay,
    "xy": lambda w, d: Relay(w, d, "xy"),
    "yx": lambda w, d: Relay(w, d, "yx"),
    "adaptive": lambda w, d: Relay(w, d, "adaptive"),
}


def build_model(name: str, width: int = 32, depth: int = 4) -> nn.Module:
    return MODELS[name](width, depth)
