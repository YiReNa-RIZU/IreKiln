from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..core.registry import BACKBONES


@dataclass
class ConvFieldConfig:
    hidden_channels: int = 32
    num_layers: int = 4
    kernel_size: int = 3

    def __post_init__(self):
        if (
            min(self.hidden_channels, self.num_layers, self.kernel_size) < 1
            or self.kernel_size % 2 == 0
        ):
            raise ValueError(
                "hidden_channels and num_layers must be positive, kernel_size positive and odd"
            )


@BACKBONES.register()
class ConvField(nn.Module):
    """[z, c] を連結して残差畳み込みブロックに通す。時刻ベクトルは MLP で特徴に加え、各ヘッドが z と同じ形のテンソルを出す。"""

    config_cls = ConvFieldConfig
    supports_jvp = True

    @classmethod
    def build(cls, config, in_channels, flow):
        return cls(
            in_channels=in_channels,
            hidden_channels=config.hidden_channels,
            num_layers=config.num_layers,
            kernel_size=config.kernel_size,
            time_feature_dim=flow.time_feature_dim,
            num_output_heads=flow.num_output_heads,
        )

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_layers,
        kernel_size,
        time_feature_dim,
        num_output_heads,
    ):
        super().__init__()
        self.gradient_checkpointing = False
        pad = kernel_size // 2
        self.stem = nn.Conv2d(
            2 * in_channels, hidden_channels, kernel_size, padding=pad
        )
        self.time = nn.Sequential(
            nn.Linear(time_feature_dim, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=pad),
                nn.SiLU(),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=pad),
            )
            for _ in range(num_layers)
        )
        self.heads = nn.ModuleList(
            nn.Conv2d(hidden_channels, in_channels, 1) for _ in range(num_output_heads)
        )
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, z, condition, time_features):
        h = (
            self.stem(torch.cat((z, condition), dim=1))
            + self.time(time_features)[:, :, None, None]
        )
        should_checkpoint = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )
        for block in self.blocks:
            block_input = F.silu(h)
            residual = (
                checkpoint(block, block_input, use_reentrant=False)
                if should_checkpoint
                else block(block_input)
            )
            h = h + residual
        h = F.silu(h)
        return [head(h) for head in self.heads]
