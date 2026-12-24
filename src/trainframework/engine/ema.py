"""学習パラメータの EMA。"""

import os

import torch

from ..core.config import legacy_ema_uses_cpu


EMA_CUDA_INDEX = "TRAINFRAMEWORK_EMA_CUDA_INDEX"
_GPU_EMA_HELP = "Use scripts/train.sh with at least two visible CUDA GPUs, --ema_on_cpu true, or --use_ema false."


def ema_enabled(config, model):
    return config.use_ema and getattr(model, "supports_ema", False)


def ema_on_cpu(config):
    return config.ema_on_cpu or legacy_ema_uses_cpu(config.ema_device)


def resolve_ema_device(config, model, accelerator=None):
    if not ema_enabled(config, model):
        return None
    if ema_on_cpu(config):
        return torch.device("cpu")
    ordinal = os.environ.get(EMA_CUDA_INDEX, "")
    if not ordinal.isdecimal():
        raise RuntimeError(f"GPU EMA requires a dedicated CUDA device. {_GPU_EMA_HELP}")
    index = int(ordinal)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not 1 <= world_size <= index or torch.cuda.device_count() != index + 1:
        raise RuntimeError(f"Invalid dedicated CUDA device for EMA. {_GPU_EMA_HELP}")
    if accelerator is not None:
        device = accelerator.device
        local_rank = accelerator.local_process_index
        device_index = device.index
        if device.type == "cuda" and device_index is None:
            device_index = torch.cuda.current_device()
        if (
            device.type != "cuda"
            or accelerator.num_processes != world_size
            or not 0 <= local_rank < world_size
            or device_index != local_rank
        ):
            raise RuntimeError(
                f"学習 rank {local_rank} のデバイス {device} が割り当てと一致しません。"
                f" {_GPU_EMA_HELP}"
            )
    return torch.device("cuda", index)


class ParamEMA:
    """requires_grad=True のパラメータだけを fp32 で保持する。別のデバイス（CPU、空いている GPU）にも置ける。

    power > 0 のとき、減衰率を 0 から decay まで徐々に上げる（ema-pytorch の既定は 2/3）。
    """

    def __init__(
        self,
        model,
        decay=0.999,
        update_every=1,
        update_after_step=0,
        power=0.0,
        device=None,
    ):
        self.decay = decay
        self.update_every = update_every
        self.update_after_step = update_after_step
        self.power = power
        self.step = 0
        self.shadow = {
            name: p.detach().to(
                device=device or p.device, dtype=torch.float32, copy=True
            )
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def current_decay(self):
        if self.power <= 0:
            return self.decay
        n = self.step - self.update_after_step - 1
        return 0.0 if n <= 0 else min(self.decay, 1 - (1 + n) ** -self.power)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        if self.step % self.update_every:
            return
        params = dict(model.named_parameters())
        decay = self.current_decay()
        for name, shadow in self.shadow.items():
            now = params[name].detach().to(shadow.device, torch.float32)
            if self.step <= self.update_after_step:
                shadow.copy_(now)
            else:
                shadow.lerp_(now, 1.0 - decay)

    def state_dict(self):
        return {name: value.cpu() for name, value in self.shadow.items()}

    @torch.no_grad()
    def load_state_dict(self, state, step):
        if set(self.shadow) != set(state):
            raise KeyError("EMA のキーが現在の学習パラメータと一致しません")
        for name, shadow in self.shadow.items():
            if shadow.shape != state[name].shape:
                raise ValueError(f"EMA tensor shape mismatch for {name}")
        for name, shadow in self.shadow.items():
            shadow.copy_(state[name])
        self.step = step
