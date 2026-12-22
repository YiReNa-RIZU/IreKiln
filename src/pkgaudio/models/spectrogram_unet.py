"""NCSN++ を参考にした、音声スペクトログラム用の多解像度 U-Net。"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from trainframework import BACKBONES


def _group_norm(channels):
    num_groups = math.gcd(32, channels)
    if channels == num_groups:
        num_groups = max(1, num_groups // 2)
    return nn.GroupNorm(num_groups, channels)


class _TimeResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, embedding_dim, dropout):
        super().__init__()
        self.norm_in = _group_norm(in_channels)
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(embedding_dim, out_channels)
        self.norm_out = _group_norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv_out = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, hidden, time_embedding):
        residual = self.conv_in(F.silu(self.norm_in(hidden)))
        residual = residual + self.time_projection(time_embedding)[:, :, None, None]
        residual = self.conv_out(self.dropout(F.silu(self.norm_out(residual))))
        return (self.skip(hidden) + residual) * math.sqrt(0.5)


class _BottleneckAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.projection = nn.Conv2d(channels, channels, 1)
        self.scale = channels**-0.5

    def forward(self, hidden):
        # SDPA の融合カーネルは forward AD をサポートしない場合がある。
        query, key, value = self.qkv(self.norm(hidden)).flatten(2).chunk(3, dim=1)
        weights = ((query.transpose(1, 2) * self.scale) @ key).softmax(dim=-1)
        output = (value @ weights.transpose(1, 2)).reshape_as(hidden)
        return (hidden + self.projection(output)) * math.sqrt(0.5)


@dataclass
class AudioSpectrogramUNetConfig:
    base_channels: int = 64
    channel_multipliers: list[int] = field(default_factory=lambda: [1, 1, 2, 2, 2])
    num_res_blocks: int = 2
    dropout: float = 0.0
    fourier_scale: float = 16.0

    def __post_init__(self):
        if self.base_channels < 2 or self.num_res_blocks < 1:
            raise ValueError(
                "base_channels は 2 以上、num_res_blocks は 1 以上にしてください"
            )
        if not self.channel_multipliers or min(self.channel_multipliers) < 1:
            raise ValueError(
                "channel_multipliers は正の整数を含む空でないリストにしてください"
            )
        if (
            not 0 <= self.dropout < 1
            or not math.isfinite(self.fourier_scale)
            or self.fourier_scale <= 0
        ):
            raise ValueError(
                "dropout は [0, 1)、fourier_scale は有限の正数にしてください"
            )


@BACKBONES.register()
class AudioSpectrogramUNet(nn.Module):
    config_cls = AudioSpectrogramUNetConfig
    supports_jvp = True

    @classmethod
    def build(cls, config, in_channels, flow):
        return cls(config, in_channels, flow.time_feature_dim, flow.num_output_heads)

    def __init__(self, config, in_channels, time_feature_dim, num_output_heads):
        super().__init__()
        channels_by_level = [
            config.base_channels * multiplier
            for multiplier in config.channel_multipliers
        ]
        embedding_dim = 4 * config.base_channels
        num_frequencies = config.base_channels // 2
        self.register_buffer(
            "time_frequencies", torch.randn(num_frequencies) * config.fourier_scale
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * num_frequencies * time_feature_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
        )
        self.stem = nn.Conv2d(2 * in_channels, channels_by_level[0], 3, padding=1)
        self.encoder = nn.ModuleList(
            self._make_stage(channels, channels, config)
            for channels in channels_by_level
        )
        self.downsample = nn.ModuleList(
            nn.Conv2d(in_width, out_width, 3, stride=2, padding=1)
            for in_width, out_width in zip(channels_by_level, channels_by_level[1:])
        )
        deepest_channels = channels_by_level[-1]
        self.middle_in = _TimeResidualBlock(
            deepest_channels, deepest_channels, embedding_dim, config.dropout
        )
        self.attention = _BottleneckAttention(deepest_channels)
        self.middle_out = _TimeResidualBlock(
            deepest_channels, deepest_channels, embedding_dim, config.dropout
        )
        self.decoder = nn.ModuleList(
            self._make_stage(in_width + out_width, out_width, config)
            for in_width, out_width in zip(
                reversed(channels_by_level[1:]), reversed(channels_by_level[:-1])
            )
        )
        self.output_norm = _group_norm(channels_by_level[0])
        self.heads = nn.ModuleList(
            nn.Conv2d(channels_by_level[0], in_channels, 3, padding=1)
            for _ in range(num_output_heads)
        )
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _make_stage(in_channels, out_channels, config):
        return nn.ModuleList(
            _TimeResidualBlock(
                in_channels if block_idx == 0 else out_channels,
                out_channels,
                4 * config.base_channels,
                config.dropout,
            )
            for block_idx in range(config.num_res_blocks)
        )

    def forward(self, z, condition, time_features):
        phases = (2 * math.pi * time_features[..., None]) * self.time_frequencies
        time_embedding = self.time_mlp(
            torch.cat((phases.sin(), phases.cos()), dim=-1).flatten(1)
        )
        hidden = self.stem(torch.cat((z, condition), dim=1))
        skips = []
        for level, blocks in enumerate(self.encoder):
            for block in blocks:
                hidden = block(hidden, time_embedding)
            if level < len(self.downsample):
                skips.append(hidden)
                hidden = self.downsample[level](hidden)
        hidden = self.middle_out(
            self.attention(self.middle_in(hidden, time_embedding)), time_embedding
        )
        for skip, blocks in zip(reversed(skips), self.decoder):
            hidden = torch.cat(
                (F.interpolate(hidden, size=skip.shape[-2:], mode="nearest"), skip),
                dim=1,
            )
            for block in blocks:
                hidden = block(hidden, time_embedding)
        hidden = F.silu(self.output_norm(hidden))
        return [head(hidden) for head in self.heads]
