"""JSON experiment settings and the adapter to the existing training API."""

from .loader import LoadedConfig, load_config
from .settings import ExperimentConfig

__all__ = ["ExperimentConfig", "LoadedConfig", "load_config"]
