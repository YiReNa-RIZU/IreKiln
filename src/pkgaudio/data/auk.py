"""AuK の指示による音声生成 / 編集のデータセット（AuK src/auk/train/train.py の AukJsonlDataset に対応）。

JSONL の各行:
    {"duration": 目標音声の秒数, "task": 任意, "messages": [
        {"role": "user", "content": [{"type": "text", "text": 指示}, {"type": "audio", "audio_url": 参照音声（任意）}]},
        {"role": "assistant", "content": [{"type": "audio", "audio_url": 目標音声}]}]}
音声のパスは JSONL があるディレクトリからの相対パスでもよい。
"""

import logging
from dataclasses import dataclass

import torch

from trainframework.core.registry import DATASETS
from trainframework.data.base_dataset import BaseDataset
from trainframework.data.manifest import read_jsonl
from trainframework.data.samplers import LengthBatchSampler
from trainframework.data.transforms import estimate_length

from ..io import load_mono
from ..processing.auk import resolve_row, split_messages

logger = logging.getLogger(__name__)


@dataclass
class AuKDatasetConfig:
    sample_rate: int = 24000
    max_batch_seconds: float = 54.0  # GPU 1 枚・1 batch あたりの目標音声の合計秒数（AuK の frames_threshold=2700 フレーム × 480 / 24000）
    max_batch_size: int = 8  # 1 batch のサンプル数の上限
    min_seconds: float = 0.3  # 目標音声の長さがこの範囲外のサンプルは捨てる
    max_seconds: float = 30.0


@DATASETS.register()
class AuKDataset(BaseDataset):
    config_cls = AuKDatasetConfig

    def __init__(self, jsonl_path, config=None, transform=None):
        super().__init__(transform)
        self.config = dataset_config = config or AuKDatasetConfig()
        if (
            not 0
            <= dataset_config.min_seconds
            < dataset_config.max_seconds
            <= dataset_config.max_batch_seconds
            or dataset_config.max_batch_size < 1
        ):
            raise ValueError(
                "0 <= min_seconds < max_seconds <= max_batch_seconds かつ max_batch_size >= 1 にしてください"
            )
        manifest_dir, records = read_jsonl(jsonl_path)
        if any(
            not isinstance(record.get("duration"), (int, float)) for record in records
        ):
            raise ValueError("すべてのレコードに duration（目標音声の秒数）が必要です")
        keep = [
            record
            for record in records
            if dataset_config.min_seconds
            <= record["duration"]
            <= dataset_config.max_seconds
        ]
        if len(keep) < len(records):
            logger.info(
                f"{jsonl_path}: 長さが [{dataset_config.min_seconds}, {dataset_config.max_seconds}] 秒の範囲外の {len(records) - len(keep)} 件を捨てました"
            )
        if not keep:
            raise ValueError(f"{jsonl_path} に使えるデータがありません")
        self.records = [resolve_row(record, manifest_dir) for record in keep]
        self.durations_seconds = [float(record["duration"]) for record in self.records]

    def __len__(self):
        return len(self.records)

    def load_sample(self, index):
        record = self.records[index]
        messages, ref, target = split_messages(record["messages"])
        if target is None:
            raise ValueError(f"{index} 件目に assistant の目標音声がありません")
        sample_rate = self.config.sample_rate
        return {
            "audio": load_mono(target, sample_rate),
            "ref_audio": load_mono(ref, sample_rate) if ref else torch.empty(1, 0),
            "messages": messages,
            "task": record.get("task"),
        }

    def build_batch_sampler(self, train_config, seed):
        dataset_config = self.config
        durations_seconds = [
            estimate_length(self.transform, duration)
            for duration in self.durations_seconds
        ]
        return LengthBatchSampler(
            durations_seconds,
            dataset_config.max_batch_seconds,
            dataset_config.max_batch_size,
            seed,
            count_padding=False,
        )
