"""画像の学習エンジン: BaseEngine に検証サンプルの保存（png ファイル + TensorBoard の画像）を加える。"""

from trainframework.engine.base import BaseEngine

from .io import save_png, to_uint8


class ImageEngine(BaseEngine):
    def save_samples(self, samples, step):
        folder = self.output_dir / "samples"
        for name, image in samples.items():
            save_png(folder / f"step_{step}_{name}.png", image)
            if self.tb_writer is not None:
                self.tb_writer.add_image(
                    f"samples/{name}", to_uint8(image), step, dataformats="HWC"
                )
