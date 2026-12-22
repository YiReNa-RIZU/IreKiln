import math
from dataclasses import dataclass

import torch

from trainframework import TRANSFORMS
from trainframework.data.transforms import Compose


class PairedAudioCrop:
    def __init__(self, segment_seconds, sample_rate, *, random_start):
        if (
            sample_rate <= 0
            or not math.isfinite(segment_seconds)
            or segment_seconds < 0
        ):
            raise ValueError("Invalid sample_rate or segment_seconds")
        self.segment_samples = round(segment_seconds * sample_rate)
        if segment_seconds and not self.segment_samples:
            raise ValueError("segment_seconds must cover at least one sample")
        self.sample_rate = sample_rate
        self.random_start = random_start

    def estimate_length(self, duration_seconds):
        if not self.segment_samples:
            return duration_seconds
        return min(duration_seconds, self.segment_samples / self.sample_rate)

    def __call__(self, sample):
        num_samples = sample["source"].size(-1)
        if not self.segment_samples or num_samples <= self.segment_samples:
            return sample
        start = (
            torch.randint(num_samples - self.segment_samples + 1, ()).item()
            if self.random_start
            else 0
        )
        segment = slice(start, start + self.segment_samples)
        return {
            **sample,
            **{
                key: sample[key][..., segment]
                for key in ("source", "target", "mask")
                if key in sample
            },
        }


class RandomGain:
    def __init__(self, gain_db_range):
        if not math.isfinite(gain_db_range) or gain_db_range < 0:
            raise ValueError("gain_db_range must be finite and non-negative")
        self.gain_db_range = gain_db_range

    def __call__(self, sample):
        if not self.gain_db_range:
            return sample
        gain_db = torch.empty(()).uniform_(-self.gain_db_range, self.gain_db_range)
        gain = 10.0 ** (gain_db / 20.0)
        return {
            **sample,
            "source": sample["source"] * gain,
            "target": sample["target"] * gain,
        }


@dataclass
class AudioDenoisePipelineConfig:
    segment_seconds: float = 1.0
    gain_db_range: float = 0.0


@TRANSFORMS.register()
class AudioDenoisePipeline(Compose):
    config_cls = AudioDenoisePipelineConfig

    def __init__(self, config, training, dataset_config):
        transforms = [
            PairedAudioCrop(
                config.segment_seconds,
                dataset_config.sample_rate,
                random_start=training,
            )
        ]
        if training:
            transforms.append(RandomGain(config.gain_db_range))
        super().__init__(transforms)
