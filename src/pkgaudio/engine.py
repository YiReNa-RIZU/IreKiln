"""音声の学習エンジン: BaseEngine に検証サンプルの保存（wav ファイル + TensorBoard の音声）を加える。"""

from trainframework.engine.base import BaseEngine

from .io import save_wav


class AudioEngine(BaseEngine):
    @property
    def sample_rate(self):
        model = self.accelerator.unwrap_model(self.model)
        return model.sample_rate or self.train_dataset.config.sample_rate

    def save_samples(self, samples, step):
        folder = self.output_dir / "samples"
        sample_rate = self.sample_rate
        for name, wave in samples.items():
            save_wav(folder / f"step_{step}_{name}.wav", wave, sample_rate)
            if self.tb_writer is not None:
                wave = wave.detach().float().cpu().clamp(-1, 1)
                self.tb_writer.add_audio(
                    f"samples/{name}", wave, step, sample_rate=sample_rate
                )
