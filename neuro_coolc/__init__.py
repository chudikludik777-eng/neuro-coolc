"""Neuro-CoolC sparse continual fine-tuning toolkit."""

from .optimizer import NeuroCoolC
from .sparse_4bit import Sparse4BitLinear, merge_model_adapters
from .trainer import NeuroTrainer

__version__ = "2.1.0"
__all__ = [
    "NeuroCoolC",
    "NeuroTrainer",
    "Sparse4BitLinear",
    "merge_model_adapters",
    "__version__",
]
