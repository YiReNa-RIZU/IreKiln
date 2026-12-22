"""Image training defaults and component registration."""

from dataclasses import dataclass

from trainframework.engine.train import BaseTrainArgs, run_training

from . import data, models  # noqa: F401
from .engine import ImageEngine


@dataclass
class ImageTrainArgs(BaseTrainArgs):
    model_type: str = "ImageDenoiser"
    dataset_type: str = "PairedImageDataset"
    output_dir: str = "outputs/image_imf"


def main():
    run_training(ImageTrainArgs, ImageEngine)


if __name__ == "__main__":
    main()
