"""Conditional denoising of a target given a same-shaped source."""

from dataclasses import dataclass, field

import torch

from ..core.base_model import BaseModel
from ..core.lora import LoRAConfig
from ..core.registry import BACKBONES, FLOWS
from ..diffusion import broadcast_to_input


@dataclass
class DenoiserConfig(LoRAConfig):
    flow_type: str = "imf"
    backbone_type: str = "ConvField"
    gradient_checkpointing: bool = False
    flow: object = field(default=None, metadata={"registry": FLOWS})
    backbone: object = field(default=None, metadata={"registry": BACKBONES})

    @classmethod
    def get_component_config_cls(cls, group, component):
        return component.config_cls

    def __post_init__(self):
        super().__post_init__()
        for name, registry in (("flow", FLOWS), ("backbone", BACKBONES)):
            if getattr(self, name) is None:
                component = registry.get(getattr(self, f"{name}_type"))
                setattr(self, name, self.get_component_config_cls(name, component)())
        if self.gradient_checkpointing:
            self.validate_gradient_checkpointing()

    def validate_gradient_checkpointing(self):
        if FLOWS.get(self.flow_type).requires_jvp:
            raise ValueError(
                f"Flow '{self.flow_type}' は JVP を必要とし、gradient checkpointing には対応していません。"
                "model.gradient_checkpointing: false にしてください。"
            )
        backbone_cls = BACKBONES.get(self.backbone_type)
        if not callable(getattr(backbone_cls, "enable_gradient_checkpointing", None)):
            raise ValueError(
                f"Backbone '{self.backbone_type}' は gradient checkpointing に対応していません。"
                "model.gradient_checkpointing: false にしてください。"
            )


@dataclass
class DenoiserInferenceConfig:
    num_steps: int | None = None
    guidance_scale: float | None = None
    guidance_start_time: float = 0.0
    guidance_end_time: float = 1.0

    def __post_init__(self):
        if self.num_steps is not None and self.num_steps < 1:
            raise ValueError("num_steps must be positive")


class FlowDenoiser(BaseModel):
    in_channels = None
    inference_config_cls = DenoiserInferenceConfig
    supports_ema = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.flow = FLOWS.get(config.flow_type).from_config(config.flow)
        backbone_cls = BACKBONES.get(config.backbone_type)
        if self.flow.requires_jvp and not getattr(backbone_cls, "supports_jvp", False):
            raise ValueError(
                f"{config.flow_type} requires a JVP-compatible backbone: {config.backbone_type}"
            )
        self.backbone = backbone_cls.build(config.backbone, self.in_channels, self.flow)
        if config.gradient_checkpointing:
            self.backbone.enable_gradient_checkpointing()

    def lora_target(self):
        return self.backbone

    @property
    def supports_fixed_time_validation(self):
        return self.flow.supports_fixed_time_validation

    def prepare_flow_inputs(self, batch):
        raise NotImplementedError

    def build_flow_fn(self, condition):
        def get_condition(condition_drop_mask):
            return (
                condition
                if condition_drop_mask is None
                else condition.masked_fill(
                    broadcast_to_input(condition_drop_mask, condition), 0
                )
            )

        return self.flow.bind_backbone(self.backbone, get_condition)

    def forward(self, batch):
        target, condition, valid_mask = self.prepare_flow_inputs(batch)
        return self.flow.compute_loss(
            self.build_flow_fn(condition), target, valid_mask, training=self.training
        )

    def get_metric_weight(self, batch):
        if self.flow.reduction == "samples":
            return batch["target"].shape[0]
        mask = batch.get("mask")
        return (
            mask.sum()
            if mask is not None
            else batch["target"].numel() / self.in_channels
        )

    def compute_fixed_time_losses(self, batch, times, seed):
        if not self.supports_fixed_time_validation:
            raise ValueError(
                f"{self.config.flow_type} does not support validation_timesteps"
            )
        target, condition, valid_mask = self.prepare_flow_inputs(batch)
        return self.flow.compute_fixed_time_losses(
            self.build_flow_fn(condition), target, valid_mask, times, seed
        )

    @torch.no_grad()
    def generate(
        self,
        condition,
        noise,
        num_steps=None,
        guidance_scale=None,
        guidance_start_time=0.0,
        guidance_end_time=1.0,
    ):
        scale = 1.0 if guidance_scale is None else guidance_scale
        return self.flow.generate(
            self.build_flow_fn(condition),
            noise,
            num_steps,
            scale,
            guidance_start_time,
            guidance_end_time,
        )
