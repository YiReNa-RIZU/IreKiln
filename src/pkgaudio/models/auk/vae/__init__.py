"""AuK の BigVGANFlowVAE（そのまま移植し、import パスだけを変更）。"""

import logging

from safetensors.torch import load_file

from pkgaudio.models.auk.vae.bigvgan_flow_vae import (
    BigVGANFlowVAE,
    BigVGANFlowVAEConfig,
)

logger = logging.getLogger(__name__)


def load_vae(path, latent_dim=64):
    """AuK の config.yaml の model.vae に従って VAE を作り、重みを読み込む（ほかの構造パラメータは公開版と同じ既定値）。"""
    vae = BigVGANFlowVAE(BigVGANFlowVAEConfig(latent_dim=latent_dim))
    missing, unexpected = vae.load_state_dict(
        load_file(str(path), device="cpu"), strict=False
    )
    if missing or unexpected:
        logger.warning(
            f"VAE の重み {path} | 不足 {missing[:5]} | 余分 {unexpected[:5]}"
        )
    return vae.eval()


__all__ = ["BigVGANFlowVAE", "BigVGANFlowVAEConfig", "load_vae"]
