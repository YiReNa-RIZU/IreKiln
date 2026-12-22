"""Audio training defaults and component registration."""

from dataclasses import dataclass

from trainframework.engine.train import BaseTrainArgs, run_training

from . import data, models  # noqa: F401
from .engine import AudioEngine


@dataclass
class AudioTrainArgs(BaseTrainArgs):
    model_type: str = "AudioDenoiser"
    dataset_type: str = "PairedAudioDataset"
    output_dir: str = "outputs/audio_imf"
    train_jsonl: str | None = None
    train_dir: str | None = None
    val_dir: str | None = None

    def get_dataset_paths(self, dataset_cls):
        if getattr(dataset_cls, "input_format", None) == "directory":
            if self.train_jsonl or self.val_jsonl:
                raise ValueError(
                    "ディレクトリ型 Dataset では script.train_jsonl と script.val_jsonl を null にしてください"
                )
            if not self.train_dir:
                raise ValueError("script.train_dir を指定してください")
            return self.train_dir, self.val_dir
        if self.train_dir or self.val_dir:
            raise ValueError(
                "script.train_dir と script.val_dir はディレクトリ型 Dataset 専用です"
            )
        return super().get_dataset_paths(dataset_cls)


def main():
    run_training(AudioTrainArgs, AudioEngine)


if __name__ == "__main__":
    main()
