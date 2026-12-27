import importlib
from .base import Prediction, PredictionModel
from .detect import Detect
from .mean import MeanPosition

MODELS = {"mean": MeanPosition, "detect": Detect}


def load_model(spec):
    if spec in MODELS:
        return MODELS[spec]
    module, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"model {spec!r} is not one of {sorted(MODELS)} or module:Class")
    return getattr(importlib.import_module(module), cls)

