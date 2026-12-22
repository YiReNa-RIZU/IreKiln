"""Register audio tasks without importing the AuK network for denoising."""

from trainframework import MODELS

from .denoiser import AudioDenoiser
from .spectrogram_unet import AudioSpectrogramUNet

MODELS.register_lazy("AuKModel", "pkgaudio.models.auk.model:AuKModel")

__all__ = ["AudioDenoiser", "AudioSpectrogramUNet"]
