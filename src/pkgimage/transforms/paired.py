from dataclasses import dataclass

import torch
import torch.nn.functional as F

from trainframework import TRANSFORMS
from trainframework.data.transforms import Compose, RandomApply


class PadToSize:
    def __init__(self, height, width):
        self.height, self.width = height, width

    def __call__(self, sample):
        height, width = sample["source"].shape[-2:]
        padding = (0, max(self.width - width, 0), 0, max(self.height - height, 0))
        result = sample.copy()
        if "mask" not in result:
            result["mask"] = torch.ones(1, height, width, dtype=torch.bool)
        if any(padding):
            for key in ("source", "target"):
                result[key] = F.pad(result[key], padding, mode="replicate")
            result["mask"] = F.pad(result["mask"], padding, value=False)
        return result


class PairedImageCrop:
    def __init__(self, height, width, *, random_start):
        if min(height, width) < 1:
            raise ValueError("Crop dimensions must be positive")
        self.height, self.width = height, width
        self.random_start = random_start

    def __call__(self, sample):
        height, width = sample["source"].shape[-2:]
        if self.random_start:
            top = torch.randint(height - self.height + 1, ()).item()
            left = torch.randint(width - self.width + 1, ()).item()
        else:
            top, left = (height - self.height) // 2, (width - self.width) // 2
        region = (..., slice(top, top + self.height), slice(left, left + self.width))
        return {
            **sample,
            **{key: sample[key][region] for key in ("source", "target", "mask")},
        }


class HorizontalFlip:
    def __call__(self, sample):
        return {
            **sample,
            **{key: sample[key].flip(-1) for key in ("source", "target", "mask")},
        }


@dataclass
class ImageDenoisePipelineConfig:
    crop_height: int = 128
    crop_width: int = 128
    horizontal_flip_prob: float = 0.5


@TRANSFORMS.register()
class ImageDenoisePipeline(Compose):
    config_cls = ImageDenoisePipelineConfig

    def __init__(self, config, training, dataset_config):
        size = (config.crop_height, config.crop_width)
        transforms = [PadToSize(*size), PairedImageCrop(*size, random_start=training)]
        if training:
            transforms.append(
                RandomApply(HorizontalFlip(), p=config.horizontal_flip_prob)
            )
        super().__init__(transforms)
