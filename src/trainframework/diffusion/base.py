"""すべての flow / diffusion の基底クラス。

フレームワーク全体の約束:
    t = 0 がデータ x、t = 1 が標準正規ノイズ eps
    z_t = (1 - t) * x + t * eps
    速度 v = dz/dt = eps - x
    サンプリングは t = 1 から t = 0 へ進む

インターフェースは diffusers の scheduler に倣う: add_noise / build_time_grid / step / sample。
flow 自体は学習パラメータを持たない。ネットワークはモデル側でクロージャ net に包んで渡す。
flow は条件の中身を知らず、サブクラスの compute_loss / step は net の呼び出し方だけを決める（rf.py、imf.py を参照）。
"""

import inspect
from dataclasses import asdict, is_dataclass
from itertools import pairwise

import torch


def broadcast_to_input(t, x):
    """[B] -> [B, 1, 1, ...]。x とサンプルごとに掛け合わせるため。"""
    return t.reshape(-1, *([1] * (x.ndim - 1)))


class BaseDiffusion:
    """サブクラスは compute_loss / step を実装する。共通部分はここにある。"""

    supports_fixed_time_validation = False
    requires_jvp = False
    num_steps = 16  # 既定のサンプリングステップ数

    @classmethod
    def from_config(cls, config):
        """任意の設定オブジェクトから __init__ の引数と同名のフィールドを取り出す（diffusers の from_config と同様）。"""
        names = set(inspect.signature(cls.__init__).parameters) - {"self"}
        values = asdict(config) if is_dataclass(config) else dict(config)
        return cls(**{k: v for k, v in values.items() if k in names})

    # ------------------------------------------------------------------ サブクラスで実装
    def compute_loss(self, net, x, mask=None, **kwargs) -> dict:
        raise NotImplementedError

    def step(self, net, z, t, r, **kwargs):
        """時刻 t から時刻 r（r < t）へ進め、新しい z を返す。"""
        raise NotImplementedError

    # ------------------------------------------------------------------ 共通部分
    @staticmethod
    def add_noise(x, noise, t):
        return torch.lerp(x, noise, broadcast_to_input(t, x).to(x.dtype))

    @staticmethod
    def make_noise(shape, device, dtype=torch.float32, seed=None):
        gen = None if seed is None else torch.Generator(device=device).manual_seed(seed)
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)

    def build_time_grid(self, num_steps, device):
        """既定の時刻グリッド: 1 -> 0 を num_steps 等分する。"""
        if num_steps < 1:
            raise ValueError("num_steps は 1 以上にしてください")
        return torch.linspace(1, 0, num_steps + 1, device=device)

    @torch.no_grad()
    def sample(self, net, noise, num_steps=None, timesteps=None, **kwargs):
        """ノイズから時刻グリッドに沿って step を繰り返す。timesteps を渡すと num_steps は無視する。"""
        if timesteps is None:
            timesteps = self.build_time_grid(
                self.num_steps if num_steps is None else num_steps, noise.device
            )
        z, batch_size = noise, noise.shape[0]
        for t, r in pairwise(timesteps):
            z = self.step(net, z, t.expand(batch_size), r.expand(batch_size), **kwargs)
        return z
