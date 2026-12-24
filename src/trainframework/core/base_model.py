"""すべての登録モデルの基底クラス。

モデルが用意するもの（エンジンと推理スクリプトが呼ぶ）:
    forward(batch)                       -> Mapping（スカラーの loss を持つ）
    predict(item, args, seed)            -> 入力 1 つを推理し、CPU 上のテンソルを返す
    compute_fixed_time_losses(batch, times, seed)       -> 任意。固定 t での検証損失のリスト
    generate_validation_samples(batch)                  -> 任意。検証時に生成したサンプル {名前: テンソル}
"""

import logging
from pathlib import Path

import torch
from torch import nn

from .lora import inject_lora, state_fingerprint

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    sample_rate = None  # 音声モデルの出力サンプリングレート
    supports_ema = False
    lora_base = None

    @property
    def lora_enabled(self):
        return getattr(getattr(self, "config", None), "use_lora", False)

    @staticmethod
    def read_weights(path):
        if Path(path).suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(path), device="cpu")
        return torch.load(path, map_location="cpu", weights_only=True)

    def read_state(self, path, use_ema=False):
        """safetensors、本フレームワークの checkpoint（model / ema）、普通の state_dict に対応する。"""
        checkpoint = self.read_weights(path)
        if Path(path).suffix == ".safetensors":
            return checkpoint, "safetensors"
        return self.extract_state(checkpoint, use_ema)

    def extract_state(self, checkpoint, use_ema=False):
        if "lora" in checkpoint:
            raise ValueError(
                "LoRA checkpoint requires model.use_lora and LoRA checkpoint loading"
            )
        if "model" not in checkpoint:
            return checkpoint, "state_dict"
        if use_ema and checkpoint.get("ema") is not None:
            return {**checkpoint["model"], **checkpoint["ema"]}, "model + EMA"
        return checkpoint["model"], "model"

    def load_pretrained(self, path, use_ema=False, strict=False):
        """strict=False: 新規学習での部分的な初期化。strict=True: 推理時、すべての学習パラメータが重みにあることを要求する。"""
        state, source = self.read_state(path, use_ema)
        if any(self._is_adapter_key(name) for name in state):
            raise ValueError(
                "Load adapter weights via the LoRA adapter or checkpoint interface"
            )
        known = self.state_dict().keys()
        if not known & state.keys():
            raise RuntimeError(f"{path} に現在のモデルと一致するキーがありません")
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        missing = sorted(trainable - state.keys())
        unexpected = sorted(state.keys() - known)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"重みとモデル構造が一致しません | 不足 {missing[:5]} | 余分 {unexpected[:5]}"
            )
        self.load_state_dict(state, strict=False)
        logger.info(
            f"{path} を読み込み（{source}）| 不足している学習パラメータ {len(missing)} | 余分 {len(unexpected)}"
        )
        if missing:
            logger.warning(f"不足している学習パラメータ（例）: {missing[:5]}")
        if unexpected:
            logger.warning(f"余分なキー（例）: {unexpected[:5]}")

    def lora_target(self):
        return None

    def install_lora(self):
        """Install zero-initialized residuals after the base weights have been loaded."""
        if not self.lora_enabled:
            return
        target = self.lora_target()
        if target is None:
            raise ValueError(f"{type(self).__name__} does not support LoRA")
        if self.lora_adapter_keys():
            raise RuntimeError("LoRA is already installed")
        inject_lora(self, target, self.config.lora_rank, self.config.lora_alpha)

    @staticmethod
    def _is_adapter_key(name):
        return name.endswith((".lora_down.weight", ".lora_up.weight"))

    def lora_adapter_keys(self):
        return {
            name for name, _ in self.named_parameters() if self._is_adapter_key(name)
        }

    def _lora_settings(self):
        return {"rank": self.config.lora_rank, "alpha": self.config.lora_alpha}

    def lora_checkpoint_metadata(self):
        return {**self._lora_settings(), "base": self.lora_base}

    def _validate_lora_settings(self, metadata):
        if any(
            metadata.get(key) != value for key, value in self._lora_settings().items()
        ):
            raise ValueError(
                "LoRA checkpoint rank or alpha differs from the resolved model config"
            )

    @staticmethod
    def _require_lora_base_fingerprint(base):
        fingerprint = base.get("fingerprint") if isinstance(base, dict) else None
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Compact LoRA checkpoints require recorded base weights")
        return fingerprint

    def _required_lora_base_keys(self, keys):
        prefixes = getattr(self, "checkpoint_exclude_prefixes", ())
        return {name for name in keys if not name.startswith(prefixes)}

    def _load_lora_base(self, path, expected=None):
        if not path:
            raise ValueError("LoRA requires a base checkpoint via --init_checkpoint")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"LoRA base checkpoint is missing: {path}")
        state, _ = self.read_state(path)
        known = self.state_dict().keys()
        required = self._required_lora_base_keys(known)
        missing = sorted(required - state.keys())
        unexpected = sorted(state.keys() - known)
        if missing or unexpected:
            raise RuntimeError(
                f"LoRA base checkpoint {path}: missing {missing[:5]}, unexpected {unexpected[:5]}"
            )
        self.load_state_dict(state, strict=False)
        fingerprint = state_fingerprint(self.state_dict())
        if expected is not None and fingerprint != expected:
            raise RuntimeError(
                f"LoRA base weights differ from the saved checkpoint: {path}"
            )
        self.lora_base = {"path": str(path), "fingerprint": fingerprint}

    def initialize_lora(self, base_path, adapter_path=None):
        if not self.lora_enabled:
            raise ValueError("LoRA initialization requires model.use_lora=true")
        self._load_lora_base(base_path)
        self.install_lora()
        if adapter_path:
            self.load_lora_adapter(adapter_path)

    def _load_adapter_state(self, state):
        adapter_keys = self.lora_adapter_keys()
        missing = sorted(adapter_keys - state.keys())
        unexpected = sorted(state.keys() - adapter_keys)
        if not adapter_keys or missing or unexpected:
            raise RuntimeError(
                f"LoRA adapter keys mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}"
            )
        for name, value in state.items():
            expected = self.get_parameter(name).shape
            if not torch.is_tensor(value) or value.shape != expected:
                raise RuntimeError(
                    f"LoRA adapter size mismatch for {name}: expected {tuple(expected)}"
                )
        self.load_state_dict(state, strict=False)

    def load_lora_adapter(self, path):
        """Initialize a new task from raw adapter weights, without restoring training state."""
        state = self.read_weights(Path(path).expanduser())
        if "lora" in state:
            metadata = state["lora"]
            self._validate_lora_settings(metadata)
            base = metadata.get("base")
            full = state["save_full_state_dict"]
            if not full or base:
                fingerprint = self._require_lora_base_fingerprint(base)
                if fingerprint != (self.lora_base or {}).get("fingerprint"):
                    raise RuntimeError(
                        "LoRA adapter base weights differ from the initialized base"
                    )
            state = state["model"]
            if full:
                unexpected = state.keys() - self.state_dict().keys()
                if unexpected:
                    raise RuntimeError(
                        f"Unexpected LoRA checkpoint keys: {sorted(unexpected)[:5]}"
                    )
                state = {
                    name: value
                    for name, value in state.items()
                    if self._is_adapter_key(name)
                }
        self._load_adapter_state(state)

    def prepare_lora_checkpoint(self, checkpoint, base_path=None, require_base=False):
        """Rebuild the model layout and verify the base before applying a LoRA checkpoint."""
        if not self.lora_enabled or "lora" not in checkpoint:
            raise ValueError("Checkpoint and resolved config must both enable LoRA")
        metadata = checkpoint["lora"]
        self._validate_lora_settings(metadata)
        self.lora_base = metadata.get("base")
        if require_base or not checkpoint["save_full_state_dict"]:
            fingerprint = self._require_lora_base_fingerprint(self.lora_base)
            self._load_lora_base(
                base_path or self.lora_base["path"], fingerprint
            )
        self.install_lora()

    def apply_lora_checkpoint(self, checkpoint, use_ema=False):
        if checkpoint["save_full_state_dict"]:
            self.load_state_dict(checkpoint["model"], strict=True)
        else:
            self._load_adapter_state(checkpoint["model"])
        if use_ema and checkpoint.get("ema") is not None:
            self._load_adapter_state(checkpoint["ema"])
