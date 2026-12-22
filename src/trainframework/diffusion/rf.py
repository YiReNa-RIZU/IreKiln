"""Rectified Flow（条件付き flow matching）。"""

from dataclasses import dataclass

import torch

from ..core.registry import FLOWS
from ..losses import masked_mse
from .base import BaseDiffusion, broadcast_to_input


@dataclass
class RectifiedFlowConfig:
    time_distribution: str = "uniform"
    time_mean: float = -0.4
    time_std: float = 1.0
    condition_drop_prob: float = 0.0


@FLOWS.register("rf")
class RectifiedFlow(BaseDiffusion):
    """学習: z_t 上で net(z, t) を v = eps - x に回帰する。サンプリング: Euler 法で t=1 から t=0 まで積分する。

    net の呼び出し方:
        v = net(z, t)              条件付きの予測
        v = net(z, t, condition_drop_mask=condition_drop_mask)   condition_drop_mask は [B] の bool。True のサンプルは条件を外す（CFG 用）

    time_distribution: uniform（一様）または logit_normal（sigmoid(N(time_mean, time_std))）。
    condition_drop_prob > 0 で学習中にランダムに条件を外すと、推理で guidance_scale > 1 が使える。
    """

    config_cls = RectifiedFlowConfig
    supports_fixed_time_validation = True
    time_feature_dim = 1
    num_output_heads = 1
    reduction = "elements"
    num_steps = 16

    @staticmethod
    def bind_backbone(backbone, condition):
        def net(z, t, condition_drop_mask=None):
            return backbone(z, condition(condition_drop_mask), t[:, None])[0]

        return net

    def generate(
        self,
        net,
        noise,
        num_steps,
        guidance_scale,
        guidance_start_time,
        guidance_end_time,
    ):
        if guidance_scale != 1 and self.condition_drop_prob == 0:
            raise ValueError(
                "RF guidance requires nonzero condition_drop_prob during training"
            )
        return self.sample(net, noise, num_steps, guidance_scale=guidance_scale)

    def compute_fixed_time_losses(self, net, x, mask, times, seed):
        noise = self.make_noise(x.shape, x.device, x.dtype, seed)
        return [
            self.compute_loss(net, x, mask, t=t, noise=noise, training=False)["loss"]
            for t in times
        ]

    def __init__(
        self,
        time_distribution="uniform",
        time_mean=0.0,
        time_std=1.0,
        condition_drop_prob=0.0,
    ):
        if time_distribution not in ("uniform", "logit_normal"):
            raise ValueError("time_distribution は uniform か logit_normal のみです")
        if time_std <= 0 or not 0 <= condition_drop_prob < 1:
            raise ValueError(
                "time_std は正、condition_drop_prob は [0, 1) の範囲にしてください"
            )
        self.time_distribution = time_distribution
        self.time_mean = time_mean
        self.time_std = time_std
        self.condition_drop_prob = condition_drop_prob

    def sample_timesteps(self, x):
        batch_size = x.shape[0]
        if self.time_distribution == "uniform":
            return torch.rand(batch_size, device=x.device)
        return torch.sigmoid(
            torch.randn(batch_size, device=x.device) * self.time_std + self.time_mean
        )

    def compute_loss(self, net, x, mask=None, t=None, noise=None, training=True):
        """t / noise は外から指定できる（固定 t での検証など）。t は float でもよい。"""
        batch_size = x.shape[0]
        if t is None:
            t = self.sample_timesteps(x)
        elif not torch.is_tensor(t):
            t = torch.full((batch_size,), float(t), device=x.device)
        noise = torch.randn_like(x) if noise is None else noise
        z = self.add_noise(x, noise, t)
        if mask is not None:
            z = z.masked_fill(~mask, 0)
        if training and self.condition_drop_prob > 0:
            v = net(
                z,
                t,
                condition_drop_mask=torch.rand(batch_size, device=x.device)
                < self.condition_drop_prob,
            )
        else:
            v = net(z, t)
        loss = masked_mse(v, noise - x, mask)
        return {"loss": loss, "velocity_loss": loss.detach()}

    def step(self, net, z, t, r, guidance_scale=1.0):
        v = net(z, t)
        if guidance_scale != 1:
            v_uncond = net(
                z,
                t,
                condition_drop_mask=torch.ones(
                    z.shape[0], dtype=torch.bool, device=z.device
                ),
            )
            v = v_uncond + guidance_scale * (v - v_uncond)
        return z - broadcast_to_input(t - r, z).to(z.dtype) * v.to(z.dtype)
