"""Shared training framework. Importing the registry must not load models or trainers."""

from .core.registry import BACKBONES, DATASETS, FLOWS, MODELS, TRANSFORMS, Registry

__all__ = ["BACKBONES", "DATASETS", "FLOWS", "MODELS", "TRANSFORMS", "Registry"]
