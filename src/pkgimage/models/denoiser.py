"""RGB のピクセル空間で条件付き RF / iMF を行う画像復元モデル。"""

from dataclasses import dataclass

import torch

from trainframework import MODELS
from trainframework.models.conv_field import ConvFieldConfig
from trainframework.models.flow_denoiser import DenoiserConfig, FlowDenoiser

from ..io import load_rgb


@dataclass
class ImageConvFieldConfig(ConvFieldConfig):
    hidden_channels: int = 48
    num_layers: int = 6


@dataclass
class ImageDenoiserConfig(DenoiserConfig):
    @classmethod
    def get_component_config_cls(cls, group, component):
        if component.config_cls is ConvFieldConfig:
            return ImageConvFieldConfig
        return super().get_component_config_cls(group, component)


@MODELS.register()
class ImageDenoiser(FlowDenoiser):
    config_cls = ImageDenoiserConfig
    in_channels = 3

    def __init__(self, config: ImageDenoiserConfig | None = None):
        super().__init__(config or ImageDenoiserConfig())

    def prepare_flow_inputs(self, batch):
        return batch["target"], batch["source"], batch.get("mask")

    def predict(self, item, inference_config, seed):
        """画像を 1 枚推理し、[3, H, W] を返す。"""
        x = load_rgb(item).to(next(self.backbone.parameters()).device)[None]
        noise = self.flow.make_noise(x.shape, x.device, x.dtype, seed)
        out = self.generate(
            x,
            noise,
            inference_config.num_steps,
            inference_config.guidance_scale,
            inference_config.guidance_start_time,
            inference_config.guidance_end_time,
        )
        return out[0].float().cpu()

    @torch.no_grad()
    def generate_validation_samples(self, batch):
        source, target = batch["source"][:1], batch["target"][:1]
        out = self.generate(
            source,
            self.flow.make_noise(source.shape, source.device, source.dtype, seed=0),
        )
        return {"source": source[0], "target": target[0], "output": out[0]}
