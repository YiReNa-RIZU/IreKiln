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

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    sample_rate = None  # 音声モデルの出力サンプリングレート

    def read_state(self, path, use_ema=False):
        """safetensors、本フレームワークの checkpoint（model / ema）、普通の state_dict に対応する。"""
        if Path(path).suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(path), device="cpu"), "safetensors"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return self.extract_state(checkpoint, use_ema)

    def extract_state(self, checkpoint, use_ema=False):
        if "model" not in checkpoint:
            return checkpoint, "state_dict"
        if use_ema and checkpoint.get("ema") is not None:
            return {**checkpoint["model"], **checkpoint["ema"]}, "model + EMA"
        return checkpoint["model"], "model"

    def load_pretrained(self, path, use_ema=False, strict=False):
        """strict=False: 新規学習での部分的な初期化。strict=True: 推理時、すべての学習パラメータが重みにあることを要求する。"""
        state, source = self.read_state(path, use_ema)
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
