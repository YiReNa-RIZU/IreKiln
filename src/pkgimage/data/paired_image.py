"""位置が対応する画像ペアを読むデータセット。"""

from dataclasses import dataclass, field

from trainframework import DATASETS, TRANSFORMS
from trainframework.data.base_dataset import BaseDataset
from trainframework.data.manifest import read_jsonl, resolve_path

from ..io import load_rgb
from ..transforms import ImageDenoisePipeline


@dataclass
class PairedImageDatasetConfig:
    transform_type: str = ImageDenoisePipeline.__name__
    transform: object = field(default=None, metadata={"registry": TRANSFORMS})


@DATASETS.register()
class PairedImageDataset(BaseDataset):
    config_cls = PairedImageDatasetConfig

    def __init__(self, jsonl_path, config=None, transform=None):
        super().__init__(transform)
        self.config = config or PairedImageDatasetConfig()
        manifest_dir, records = read_jsonl(jsonl_path)
        self.image_pairs = [
            (
                resolve_path(manifest_dir, record.get("source")),
                resolve_path(manifest_dir, record.get("target")),
            )
            for record in records
        ]

    def __len__(self):
        return len(self.image_pairs)

    def load_sample(self, index):
        source_path, target_path = self.image_pairs[index]
        source, target = load_rgb(source_path), load_rgb(target_path)
        if source.shape != target.shape:
            raise ValueError(
                f"ペアの画像サイズが一致しません: {source_path} / {target_path}"
            )
        return {"source": source, "target": target}
