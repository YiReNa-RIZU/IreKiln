"""推理用: 1 本の波形を時間領域で等長のチャンクに切ってまとめて処理し、重なりをクロスフェードして元の長さに戻す。

AudioDenoiser のように入出力で STFT / iSTFT するモデルでは、チャンクごとに STFT -> モデル -> iSTFT(num_samples=チャンク長)
となるので、各チャンクの出力はそのチャンクと同じ長さ・同じ時刻に揃う。それを開始位置どおりに足し合わせるので、
出力は入力と同じ長さで、波形もずれない。

- 最後のチャンクは音声の末尾に揃える。すべてのチャンクが同じ長さになり、極端に短いチャンクは生じない
  （音声が chunk_seconds より短いときは全体を 1 チャンクにする）。
- 隣り合うチャンクの重なり全体を線形にクロスフェードする。重なり部分の 2 つの重みの和はちょうど 1。
- チャンクの両端はゼロ埋めの STFT になるので、chunk_overlap_seconds は STFT の窓より十分長くする（既定 0.25 秒）。
"""

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class AudioChunkConfig:
    chunk_seconds: float = 4.0  # 0 は全体を一度に処理
    chunk_overlap_seconds: float = 0.25
    chunk_batch_size: int = 4


def build_fade_ramp(n, device):
    """長さ n のフェードイン（0 と 1 は含まない）。build_fade_ramp + build_fade_ramp.flip(0) はすべて 1 になる。"""
    return torch.arange(1, n + 1, device=device, dtype=torch.float32) / (n + 1)


class AudioChunkDataset(Dataset):
    config_cls = AudioChunkConfig

    def __init__(self, waveform, sample_rate, config=None):
        self.config = chunk_config = config or AudioChunkConfig()
        if waveform.ndim != 2 or waveform.size(0) != 1 or waveform.size(-1) == 0:
            raise ValueError("波形は空でない [1, T] にしてください")
        if (
            sample_rate < 1
            or chunk_config.chunk_batch_size < 1
            or min(chunk_config.chunk_seconds, chunk_config.chunk_overlap_seconds) < 0
        ):
            raise ValueError(
                "サンプリングレート、チャンク長、重なり、batch サイズを確認してください"
            )
        self.waveform = waveform
        self.num_samples = num_samples = waveform.size(-1)
        chunk_samples = (
            round(chunk_config.chunk_seconds * sample_rate)
            if chunk_config.chunk_seconds
            else num_samples
        )
        overlap_samples = (
            round(chunk_config.chunk_overlap_seconds * sample_rate)
            if chunk_config.chunk_seconds
            else 0
        )
        if not 0 <= overlap_samples < chunk_samples:
            raise ValueError(
                "サンプル数に換算して 0 <= 重なり < チャンク長 にしてください"
            )
        self.chunk_samples = min(chunk_samples, num_samples)
        last = num_samples - self.chunk_samples
        self.chunk_starts = list(range(0, last, chunk_samples - overlap_samples)) + [
            last
        ]

    def __len__(self):
        return len(self.chunk_starts)

    def __getitem__(self, index):
        start_sample = self.chunk_starts[index]
        return start_sample, self.waveform[
            :, start_sample : start_sample + self.chunk_samples
        ]

    def compute_crossfade_weights(self, index, device):
        """チャンク index の重み [1, chunk_samples]。前後のチャンクと重なる部分だけをフェードする。"""
        crossfade_weights = torch.ones(1, self.chunk_samples, device=device)
        start_sample = self.chunk_starts[index]
        left_overlap = (
            self.chunk_starts[index - 1] + self.chunk_samples - start_sample
            if index > 0
            else 0
        )
        right_overlap = (
            start_sample + self.chunk_samples - self.chunk_starts[index + 1]
            if index + 1 < len(self.chunk_starts)
            else 0
        )
        if left_overlap > 0:
            crossfade_weights[:, :left_overlap] *= build_fade_ramp(left_overlap, device)
        if right_overlap > 0:
            crossfade_weights[:, self.chunk_samples - right_overlap :] *= (
                build_fade_ramp(right_overlap, device).flip(0)
            )
        return crossfade_weights

    def iter_chunk_batches(self):
        """チャンクを chunk_batch_size 個ずつ [B, 1, chunk_samples] にまとめ、(チャンク番号のリスト, batch) を返す。"""
        size = self.config.chunk_batch_size
        for first in range(0, len(self), size):
            indices = list(range(first, min(first + size, len(self))))
            yield indices, torch.stack([self[i][1] for i in indices])

    def process_and_merge(self, infer_batch):
        """infer_batch([B, 1, chunk_samples]) -> [B, 1, chunk_samples]。重みを掛けて足し合わせ、重みの和で割る。"""
        output_waveform = torch.zeros_like(self.waveform, dtype=torch.float32)
        weight_sum = torch.zeros_like(output_waveform)
        for indices, chunks in self.iter_chunk_batches():
            predicted_chunks = infer_batch(chunks).to(output_waveform)
            if predicted_chunks.shape != chunks.shape:
                raise ValueError(
                    "チャンクの推理は入力と同じ形の [B, 1, T] を返してください"
                )
            for i, part in zip(indices, predicted_chunks):
                start_sample = self.chunk_starts[i]
                crossfade_weights = self.compute_crossfade_weights(
                    i, output_waveform.device
                )
                output_waveform[
                    :, start_sample : start_sample + self.chunk_samples
                ] += part * crossfade_weights
                weight_sum[:, start_sample : start_sample + self.chunk_samples] += (
                    crossfade_weights
                )
        return output_waveform / weight_sum
