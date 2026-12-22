"""複素 STFT 上で条件付き RF / iMF を行う音声強調モデル。"""

import math
from dataclasses import dataclass

import torch

from trainframework import MODELS
from trainframework.models.flow_denoiser import (
    DenoiserConfig,
    DenoiserInferenceConfig,
    FlowDenoiser,
)

from ..io import load_mono
from ..processing.chunks import AudioChunkConfig, AudioChunkDataset


@dataclass
class AudioDenoiserConfig(DenoiserConfig):
    n_fft: int = 512
    win_length: int = 480
    hop_length: int = 120
    stft_normalized: bool = True
    normalize_by_source_peak: bool = False
    spec_factor: float = 1.0
    spec_abs_exponent: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if (
            self.n_fft < 2
            or self.n_fft % 2
            or not 0 < self.hop_length < self.win_length <= self.n_fft
        ):
            raise ValueError(
                "n_fft は正の偶数、かつ 0 < hop_length < win_length <= n_fft にしてください"
            )
        if 2 * self.hop_length > self.win_length:
            raise ValueError(
                "Hann 窓では hop_length を win_length の半分以下にしてください"
            )
        if not math.isfinite(self.spec_factor) or self.spec_factor <= 0:
            raise ValueError("spec_factor は有限の正数にしてください")
        if not 0 < self.spec_abs_exponent <= 1:
            raise ValueError("spec_abs_exponent は (0, 1] にしてください")


@dataclass
class AudioDenoiserInferenceConfig(DenoiserInferenceConfig):
    sample_rate: int = 24000
    chunk_seconds: float = AudioChunkConfig.chunk_seconds
    chunk_overlap_seconds: float = AudioChunkConfig.chunk_overlap_seconds
    chunk_batch_size: int = AudioChunkConfig.chunk_batch_size

    def __post_init__(self):
        super().__post_init__()
        if self.sample_rate < 1:
            raise ValueError("sample_rate must be positive")
        if (
            self.chunk_batch_size < 1
            or min(self.chunk_seconds, self.chunk_overlap_seconds) < 0
        ):
            raise ValueError("Invalid chunk sizes")
        if self.chunk_seconds and self.chunk_overlap_seconds >= self.chunk_seconds:
            raise ValueError("chunk_overlap_seconds must be smaller than chunk_seconds")


@MODELS.register()
class AudioDenoiser(FlowDenoiser):
    config_cls = AudioDenoiserConfig
    inference_config_cls = AudioDenoiserInferenceConfig
    in_channels = 2  # 実部 + 虚部

    def __init__(self, config: AudioDenoiserConfig | None = None):
        super().__init__(config or AudioDenoiserConfig())
        self.register_buffer(
            "window", torch.hann_window(self.config.win_length), persistent=False
        )

    def encode(self, waveform):
        """[B, 1, T] -> [B, 2, F, N]"""
        model_config = self.config
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            spec = torch.stft(
                waveform[:, 0].float(),
                model_config.n_fft,
                model_config.hop_length,
                model_config.win_length,
                self.window.float(),
                center=True,
                pad_mode="constant",
                normalized=model_config.stft_normalized,
                return_complex=True,
            )
            if model_config.spec_abs_exponent != 1:
                spec = spec * spec.abs().clamp_min(
                    torch.finfo(spec.real.dtype).tiny
                ).pow(model_config.spec_abs_exponent - 1)
            if model_config.spec_factor != 1:
                spec = spec * model_config.spec_factor
        return torch.view_as_real(spec).permute(0, 3, 1, 2).contiguous()

    def decode(self, spec, length):
        """[B, 2, F, N] -> [B, 1, length]"""
        model_config = self.config
        with torch.autocast(device_type=spec.device.type, enabled=False):
            spec = torch.view_as_complex(spec.float().permute(0, 2, 3, 1).contiguous())
            if model_config.spec_factor != 1:
                spec = spec / model_config.spec_factor
            if model_config.spec_abs_exponent != 1:
                spec = spec * spec.abs().pow(1 / model_config.spec_abs_exponent - 1)
            waveform = torch.istft(
                spec,
                model_config.n_fft,
                model_config.hop_length,
                model_config.win_length,
                self.window.float(),
                center=True,
                normalized=model_config.stft_normalized,
                length=length,
            )
        return waveform.unsqueeze(1)

    def get_metric_weight(self, batch):
        if self.flow.reduction == "samples":
            return batch["lengths"].numel()
        return (batch["lengths"] // self.config.hop_length + 1).sum()

    def _get_source_scale(self, source):
        if not self.config.normalize_by_source_peak:
            return 1.0
        peak = source.float().abs().amax(dim=-1, keepdim=True)
        return torch.where(peak > 1e-8, peak, 1.0)

    def prepare_flow_inputs(self, batch):
        source_scale = self._get_source_scale(batch["source"])
        source = self.encode(batch["source"] / source_scale)
        target = self.encode(batch["target"] / source_scale)
        num_stft_frames = batch["lengths"] // self.config.hop_length + 1
        mask = (
            torch.arange(target.shape[-1], device=target.device)[None, :]
            < num_stft_frames[:, None]
        )[:, None, None, :]
        return target, source.masked_fill(~mask, 0), mask

    @torch.no_grad()
    def enhance(
        self,
        waveform,
        sample_rate,
        seed=None,
        num_steps=None,
        guidance_scale=None,
        guidance_start_time=0.0,
        guidance_end_time=1.0,
        chunk_config=None,
    ):
        """[1, T] -> [1, T]。長い音声は チャンクごとに切る。ノイズはチャンクごとに順番に引くので、結果は batch の分け方に依存しない。"""
        device = self.window.device
        generator = (
            None if seed is None else torch.Generator(device=device).manual_seed(seed)
        )

        def enhance_batch(waves):
            waves = waves.to(device)
            source_scale = self._get_source_scale(waves)
            condition = self.encode(waves / source_scale)
            noise = torch.stack(
                [
                    torch.randn(condition.shape[1:], device=device, generator=generator)
                    for _ in waves
                ]
            ).to(condition.dtype)
            z = self.generate(
                condition,
                noise,
                num_steps,
                guidance_scale,
                guidance_start_time,
                guidance_end_time,
            )
            return self.decode(z, waves.size(-1)) * source_scale

        return AudioChunkDataset(waveform, sample_rate, chunk_config).process_and_merge(
            enhance_batch
        )

    def predict(self, item, inference_config, seed):
        """wav ファイルを 1 つ推理する。"""
        waveform = load_mono(item, inference_config.sample_rate)
        chunk_config = AudioChunkConfig(
            inference_config.chunk_seconds,
            inference_config.chunk_overlap_seconds,
            inference_config.chunk_batch_size,
        )
        out = (
            self.enhance(
                waveform,
                inference_config.sample_rate,
                seed,
                inference_config.num_steps,
                inference_config.guidance_scale,
                inference_config.guidance_start_time,
                inference_config.guidance_end_time,
                chunk_config,
            )
            .float()
            .cpu()
        )
        if out.shape != waveform.shape:
            raise ValueError(
                f"出力の形 {tuple(out.shape)} が入力 {tuple(waveform.shape)} と異なります"
            )
        return out

    @torch.no_grad()
    def generate_validation_samples(self, batch):
        """検証時に最初のデータで 1 回生成し、[1, T] の波形を返す。"""
        num_samples = int(batch["lengths"][0])
        source, target = (
            batch["source"][:1, :, :num_samples],
            batch["target"][:1, :, :num_samples],
        )
        source_scale = self._get_source_scale(source)
        condition = self.encode(source / source_scale)
        z = self.generate(
            condition,
            self.flow.make_noise(
                condition.shape, condition.device, condition.dtype, seed=0
            ),
        )
        return {
            "source": source[0],
            "target": target[0],
            "output": (self.decode(z, num_samples) * source_scale)[0],
        }
