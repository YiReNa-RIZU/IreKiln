"""学習パラメータの EMA。"""

import torch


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
            shadow.copy_(state[name])
        self.step = step
