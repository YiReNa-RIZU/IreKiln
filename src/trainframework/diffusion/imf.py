"""Improved MeanFlow（iMF）。

論文 https://arxiv.org/abs/2512.02012 、参考実装 https://github.com/Lyy-iiis/imeanflow 。

RF の直線経路上で平均速度 u(z, r, t) を学習する。t から r へは z_r = z_t - (t - r) * u で一気に進む。
学習目標: corrected_velocity = u + (t - r) * du/dt が瞬時速度 v に一致すること。du/dt は JVP で計算する。
あわせて 2 つ目のヘッドで v を直接回帰する（補助損失、重みは velocity_loss_weight）。

net の呼び出し方（平均速度 u と瞬時速度 v の 2 つのヘッドを返す）:
    u, v = net(z, r, t, guidance_scale, guidance_start_time, guidance_end_time, condition_drop_mask)
    guidance_scale       [B] CFG の強さ。1 はガイダンスなし
    guidance_start_time, guidance_end_time  [B] guidance_start_time <= t <= guidance_end_time の区間だけガイダンスを使う
    condition_drop_mask    [B] の bool。True のサンプルは条件を外す
"""

import math
from dataclasses import dataclass

import torch
from torch.func import jvp

from ..core.registry import FLOWS
from .base import broadcast_to_input
from .rf import RectifiedFlow


@dataclass
class ImprovedMeanFlowConfig:
    time_mean: float = -0.4
    time_std: float = 1.0
    fm_ratio: float = 0.5
    velocity_loss_weight: float = 1.0
    loss_reduction: str = "mean"
    adaptive_loss_power: float = 1.0
    adaptive_loss_eps: float = 0.01
    max_guidance_scale: float = 1.0
    guidance_sampling_beta: float = 1.0
    condition_drop_prob: float = 0.0


@FLOWS.register("imf")
class ImprovedMeanFlow(RectifiedFlow):
    config_cls = ImprovedMeanFlowConfig
    supports_fixed_time_validation = False
    requires_jvp = True
    time_feature_dim = 5
    num_output_heads = 2
    reduction = "samples"

    @staticmethod
    def bind_backbone(backbone, condition):
        def net(
            z,
            r,
            t,
            guidance_scale,
            guidance_start_time,
            guidance_end_time,
            condition_drop_mask=None,
        ):
            features = torch.stack(
                (t, t - r, guidance_scale - 1, guidance_start_time, guidance_end_time),
                dim=1,
            )
            return tuple(backbone(z, condition(condition_drop_mask), features))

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
        return self.sample(
            net,
            noise,
            num_steps,
            guidance_scale=guidance_scale,
            guidance_start_time=guidance_start_time,
            guidance_end_time=guidance_end_time,
        )

    num_steps = 1

    def __init__(
        self,
        time_mean=-0.4,
        time_std=1.0,
        fm_ratio=0.5,
        velocity_loss_weight=1.0,
        loss_reduction="mean",
        adaptive_loss_power=1.0,
        adaptive_loss_eps=0.01,
        max_guidance_scale=1.0,
        guidance_sampling_beta=1.0,
        condition_drop_prob=0.1,
    ):
        super().__init__("logit_normal", time_mean, time_std, condition_drop_prob)
        if (
            not 0 <= fm_ratio <= 1
            or velocity_loss_weight <= 0
            or adaptive_loss_power < 0
            or adaptive_loss_eps <= 0
        ):
            raise ValueError(
                "fm_ratio / velocity_loss_weight / adaptive_loss_power / adaptive_loss_eps が範囲外です"
            )
        if loss_reduction not in ("mean", "sum"):
            raise ValueError("loss_reduction は mean か sum のみです")
        if max_guidance_scale < 1 or guidance_sampling_beta <= 0:
            raise ValueError(
                "max_guidance_scale は 1 以上、guidance_sampling_beta は正にしてください"
            )
        if max_guidance_scale > 1 and not 0 < condition_drop_prob < 1:
            raise ValueError(
                "CFG を学習する（max_guidance_scale > 1）ときは condition_drop_prob を (0, 1) にしてください"
            )
        self.fm_ratio = fm_ratio
        self.velocity_loss_weight = velocity_loss_weight
        self.loss_reduction = loss_reduction
        self.adaptive_loss_power = adaptive_loss_power
        self.adaptive_loss_eps = adaptive_loss_eps
        self.max_guidance_scale = max_guidance_scale
        self.guidance_sampling_beta = guidance_sampling_beta

    def sample_time_pairs(self, x):
        """logit-normal の時刻を 2 つ取り、大きい方を t、小さい方を r にする。fm_ratio の割合のサンプルは r = t。"""
        batch_size = x.shape[0]
        times = torch.sigmoid(
            torch.randn(2, batch_size, device=x.device) * self.time_std + self.time_mean
        )
        t, r = times.amax(0), times.amin(0)
        fm_mask = torch.rand(batch_size, device=x.device) < self.fm_ratio
        return torch.where(fm_mask, t, r), t, fm_mask

    def sample_guidance_scale(self, t):
        """CFG の強さ guidance_scale ∈ [1, max_guidance_scale]。guidance_sampling_beta で分布の形を決める（1 のとき log guidance_scale が一様）。"""
        p = torch.rand_like(t)
        log_max = math.log(self.max_guidance_scale)
        beta = 1.0 - self.guidance_sampling_beta
        if abs(beta) < 1e-6:
            return (p * log_max).exp()
        return (torch.log1p(p * math.expm1(beta * log_max)) / beta).exp()

    def compute_loss(self, net, x, mask=None, t=None, noise=None, training=True):
        if t is not None:
            raise ValueError(
                "iMF は (r, t) を組で取るので、固定 t の検証には対応していません"
            )
        r, t, fm_mask = self.sample_time_pairs(x)
        eps = torch.randn_like(x) if noise is None else noise
        if mask is not None:
            eps = eps.masked_fill(~mask, 0)
            x = x.masked_fill(~mask, 0)
        z = self.add_noise(x, eps, t)
        target_velocity = eps - x
        one, zero = torch.ones_like(t), torch.zeros_like(t)
        guidance_scale, guidance_start_time, guidance_end_time = one, zero, one
        condition_drop_mask = torch.zeros_like(fm_mask)

        with torch.no_grad():
            if self.max_guidance_scale > 1:
                guidance_scale = self.sample_guidance_scale(t)
                guidance_start_time = torch.where(
                    fm_mask, zero, torch.rand_like(t) * 0.5
                )
                guidance_end_time = torch.where(
                    fm_mask, one, 0.5 + torch.rand_like(t) * 0.5
                )
                active_guidance_scale = torch.where(
                    (t >= guidance_start_time) & (t <= guidance_end_time),
                    guidance_scale,
                    one,
                )  # 現在の t で実際に使うガイダンスの強さ
                v_cond = net(
                    z, t, t, active_guidance_scale, zero, one, condition_drop_mask
                )[1]
                v_uncond = net(z, t, t, one, zero, one, ~condition_drop_mask)[1]
                v_cfg = target_velocity + broadcast_to_input(
                    1.0 - 1.0 / active_guidance_scale, z
                ) * (v_cond - v_uncond)
                if training:
                    condition_drop_mask = torch.rand_like(t) < self.condition_drop_prob
                guidance_scale = torch.where(condition_drop_mask, one, guidance_scale)
                target_velocity = torch.where(
                    broadcast_to_input(condition_drop_mask, z), target_velocity, v_cfg
                )
                v_t = torch.where(
                    broadcast_to_input(condition_drop_mask, z), v_uncond, v_cond
                )
            else:
                v_t = net(
                    z,
                    t,
                    t,
                    guidance_scale,
                    guidance_start_time,
                    guidance_end_time,
                    condition_drop_mask,
                )[1]
            if mask is not None:
                v_t = v_t.masked_fill(~mask, 0)

        def jvp_fn(z, r, t):
            return net(
                z,
                r,
                t,
                guidance_scale,
                guidance_start_time,
                guidance_end_time,
                condition_drop_mask,
            )

        # r を固定し、(z, r, t) を (v_t, 0, 1) 方向に微分して du/dt を得る
        u, du_dt, v = jvp(
            jvp_fn, (z, r, t), (v_t.to(z.dtype), torch.zeros_like(r), one), has_aux=True
        )
        corrected_velocity = (
            u.float() + broadcast_to_input(t - r, u) * du_dt.detach().float()
        )
        target_velocity = target_velocity.detach().float()
        valid_element_count = (
            target_velocity[0].numel()
            if mask is None
            else mask.expand_as(target_velocity).flatten(1).sum(1).clamp_min(1)
        )
        loss_u, mse_u = self.compute_adaptive_loss(
            corrected_velocity, target_velocity, mask, valid_element_count
        )
        loss_v, mse_v = self.compute_adaptive_loss(
            v, target_velocity, mask, valid_element_count
        )
        return {
            "loss": loss_u + self.velocity_loss_weight * loss_v,
            "imf_loss": mse_u,
            "velocity_loss": mse_v,
        }

    def compute_adaptive_loss(self, pred, target, mask, valid_element_count):
        """サンプルごとの誤差を自身の大きさで割り（適応的な重み）、(学習用の損失, ログ用の MSE) を返す。"""
        squared_error = (pred.float() - target).square()
        if mask is not None:
            squared_error = squared_error.masked_fill(~mask, 0)
        total = squared_error.flatten(1).sum(1)
        mse = total / valid_element_count
        value = mse if self.loss_reduction == "mean" else total
        weight = (value.detach() + self.adaptive_loss_eps).pow(self.adaptive_loss_power)
        return (value / weight).mean(), mse.detach().mean()

    def step(
        self, net, z, t, r, guidance_scale, guidance_start_time, guidance_end_time
    ):
        condition_drop_mask = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
        u = net(
            z,
            r,
            t,
            guidance_scale,
            guidance_start_time,
            guidance_end_time,
            condition_drop_mask,
        )[0]
        return z - broadcast_to_input(t - r, z).to(z.dtype) * u.to(z.dtype)

    @torch.no_grad()
    def sample(
        self,
        net,
        noise,
        num_steps=None,
        timesteps=None,
        guidance_scale=1.0,
        guidance_start_time=0.0,
        guidance_end_time=1.0,
    ):
        """1 ステップにつき net を 1 回だけ呼ぶ。guidance_scale は学習した範囲 [1, max_guidance_scale] に収める。"""
        if not 1 <= guidance_scale <= self.max_guidance_scale:
            raise ValueError(
                f"guidance_scale は [1, {self.max_guidance_scale}] の範囲にしてください"
            )
        if not 0 <= guidance_start_time <= guidance_end_time <= 1:
            raise ValueError(
                "0 <= guidance_start_time <= guidance_end_time <= 1 を満たしてください"
            )
        batch_size = noise.shape[0]
        scales = torch.full((batch_size,), guidance_scale, device=noise.device)
        start_times = torch.full_like(scales, guidance_start_time)
        end_times = torch.full_like(scales, guidance_end_time)
        return super().sample(
            net,
            noise,
            num_steps,
            timesteps,
            guidance_scale=scales,
            guidance_start_time=start_times,
            guidance_end_time=end_times,
        )
