"""Low-rank residuals for flow backbones."""

import hashlib
import math
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass(kw_only=True)
class LoRAConfig:
    use_lora: bool = field(default=False, metadata={"help": "Train only LoRA adapters"})
    lora_rank: int = 8
    lora_alpha: float = 8.0

    def __post_init__(self):
        if (
            self.lora_rank < 1
            or not math.isfinite(self.lora_alpha)
            or self.lora_alpha <= 0
        ):
            raise ValueError("lora_rank and lora_alpha must be positive and finite")


class LoRAResidual(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        options = {
            "device": base.weight.device,
            "dtype": base.weight.dtype,
            "bias": False,
        }
        if isinstance(base, nn.Linear):
            self.lora_down = nn.Linear(base.in_features, rank, **options)
            self.lora_up = nn.Linear(rank, base.out_features, **options)
        else:
            self.lora_down = nn.Conv2d(
                base.in_channels,
                rank,
                base.kernel_size,
                stride=base.stride,
                padding=base.padding,
                dilation=base.dilation,
                padding_mode=base.padding_mode,
                **options,
            )
            self.lora_up = nn.Conv2d(rank, base.out_channels, 1, **options)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def inject_lora(model, target, rank, alpha):
    layers = [
        (module, name, child)
        for module in target.modules()
        for name, child in module.named_children()
        if isinstance(child, nn.Linear)
        or (isinstance(child, nn.Conv2d) and child.groups == 1)
    ]
    if not layers:
        raise ValueError("No compatible Linear or Conv2d layers found for LoRA")
    model.requires_grad_(False)
    devices = sorted(
        {child.weight.device.index for _, _, child in layers if child.weight.is_cuda}
    )
    with torch.random.fork_rng(devices=devices):
        for module, name, child in layers:
            adapter = LoRAResidual(child, rank, alpha)
            setattr(module, name, adapter.train(child.training))


def state_fingerprint(state):
    """Identify the actual base tensors, including separately loaded frozen modules."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(repr((name, tuple(value.shape), str(value.dtype))).encode())
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(data.numpy()))
    return digest.hexdigest()
