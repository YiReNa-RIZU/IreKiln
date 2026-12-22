"""noisy / clean の波形ペアを読むデータセット。"""

import math
from dataclasses import dataclass, field

from trainframework import DATASETS, TRANSFORMS
from trainframework.data.base_dataset import BaseDataset
from trainframework.data.manifest import read_jsonl, resolve_path
from trainframework.data.samplers import LengthBatchSampler
from trainframework.data.transforms import estimate_length

from ..collators.paired_audio import PairedAudioCollator
from ..io import load_mono
from ..transforms import AudioDenoisePipeline


@dataclass
class PairedAudioDatasetConfig:
    sample_rate: int = 24000
    max_length_offset_samples: int = 0  # source / target の長さの差として許すサンプル数
    max_batch_seconds: float = 0.0  # >0 のとき jsonl の duration で動的 batch にする
    max_batch_size: int = 8  # 動的 batch のサンプル数の上限

    transform_type: str = AudioDenoisePipeline.__name__
    transform: object = field(default=None, metadata={"registry": TRANSFORMS})


@DATASETS.register()
class PairedAudioDataset(BaseDataset):
    config_cls = PairedAudioDatasetConfig
    collator = PairedAudioCollator()

    def __init__(self, jsonl_path, config=None, transform=None):
        super().__init__(transform)
        self.config = dataset_config = config or PairedAudioDatasetConfig()
        if (
            dataset_config.sample_rate <= 0
            or dataset_config.max_length_offset_samples < 0
            or dataset_config.max_batch_seconds < 0
            or dataset_config.max_batch_size < 1
        ):
            raise ValueError("音声データセットの設定が範囲外です")
        self.audio_pairs, self.durations_seconds = self._read_pairs(jsonl_path)

    def _read_pairs(self, jsonl_path):
        manifest_dir, records = read_jsonl(jsonl_path)
        audio_pairs = [
            (
                resolve_path(manifest_dir, record.get("source")),
                resolve_path(manifest_dir, record.get("target")),
            )
            for record in records
        ]
        return audio_pairs, [record.get("duration") for record in records]

    def __len__(self):
        return len(self.audio_pairs)

    def load_sample(self, index):
        source_path, target_path = self.audio_pairs[index]
        dataset_config = self.config
        source = load_mono(source_path, dataset_config.sample_rate)
        target = load_mono(target_path, dataset_config.sample_rate)
        if (
            abs(source.shape[-1] - target.shape[-1])
            > dataset_config.max_length_offset_samples
        ):
            raise ValueError(
                f"ペアの音声の長さが一致しません: {source_path} / {target_path}"
            )
        length = min(source.shape[-1], target.shape[-1])
        return {"source": source[:, :length], "target": target[:, :length]}

    def build_batch_sampler(self, train_config, seed) -> LengthBatchSampler | None:
        dataset_config = self.config
        if dataset_config.max_batch_seconds == 0:
            return None
        if any(
            not isinstance(d, (int, float)) or not math.isfinite(d) or d <= 0
            for d in self.durations_seconds
        ):
            raise ValueError(
                "動的 batch には、すべてのレコードに正の duration（秒）が必要です"
            )
        durations_seconds = [
            estimate_length(self.transform, duration)
            for duration in self.durations_seconds
        ]
        return LengthBatchSampler(
            durations_seconds,
            dataset_config.max_batch_seconds,
            dataset_config.max_batch_size,
            seed,
            count_padding=True,
        )
