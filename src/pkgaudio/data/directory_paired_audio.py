"""同じディレクトリ内の入力・正解 WAV をファイル名で対応付ける。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torchaudio

from trainframework import DATASETS

from .paired_audio import PairedAudioDataset, PairedAudioDatasetConfig


@dataclass
class DirectoryPairedAudioDatasetConfig(PairedAudioDatasetConfig):
    input_keyword: str = "_input_"
    gt_keyword: str = "_gt_"

    def __post_init__(self):
        for keyword in (self.input_keyword, self.gt_keyword):
            if not keyword.strip() or "/" in keyword or "\\" in keyword:
                raise ValueError(
                    "input_keyword と gt_keyword はパス区切りを含まない非空の文字列にしてください"
                )
        if (
            self.input_keyword in self.gt_keyword
            or self.gt_keyword in self.input_keyword
        ):
            raise ValueError(
                "input_keyword と gt_keyword は互いを含まない別々の文字列にしてください"
            )


@DATASETS.register()
class DirectoryPairedAudioDataset(PairedAudioDataset):
    config_cls = DirectoryPairedAudioDatasetConfig
    input_format = "directory"

    def __init__(self, directory, config=None, transform=None):
        self.directory = Path(directory).expanduser().resolve(strict=True)
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        super().__init__(self.directory, config or self.config_cls(), transform)

    def _read_pairs(self, directory):
        keywords = {
            "source": self.config.input_keyword,
            "target": self.config.gt_keyword,
        }
        paths_by_key = {}
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() != ".wav" or not path.is_file():
                continue
            matches = [
                (role, keyword)
                for role, keyword in keywords.items()
                if keyword in path.stem
            ]
            if not matches:
                continue
            role, keyword = matches[0]
            start = path.stem.index(keyword)
            if len(matches) != 1 or path.stem.find(keyword, start + 1) != -1:
                raise ValueError(f"ペアのキーワードが曖昧なファイル名です: {path.name}")
            key = path.stem[:start], path.stem[start + len(keyword) :]
            paths = paths_by_key.setdefault(key, {})
            if role in paths:
                raise ValueError(
                    f"同じ役割の WAV が重複しています: {paths[role].name} / {path.name}"
                )
            paths[role] = path
        if not paths_by_key:
            raise ValueError(
                f"ペアの WAV が見つかりません: {directory} (keywords: {tuple(keywords.values())})"
            )

        audio_pairs = []
        for key, paths in sorted(paths_by_key.items()):
            if len(paths) != 2:
                item = next(iter(paths))
                missing_keyword = keywords["target" if item == "source" else "source"]
                missing_path = key[0] + missing_keyword + key[1] + ".wav"
                raise ValueError(
                    f"対応する WAV がありません: {paths[item].name} / {missing_path}"
                )
            audio_pairs.append((paths["source"], paths["target"]))

        durations = []
        if self.config.max_batch_seconds > 0:
            sample_rate = self.config.sample_rate
            for pair in audio_pairs:
                resampled_lengths = []
                for path in pair:
                    info = torchaudio.info(path)
                    if info.sample_rate <= 0 or info.num_frames <= 0:
                        raise ValueError(f"WAV の長さを取得できません: {path}")
                    num_samples = (
                        info.num_frames * sample_rate + info.sample_rate - 1
                    ) // info.sample_rate
                    resampled_lengths.append(num_samples)
                durations.append(min(resampled_lengths) / sample_rate)
        return audio_pairs, durations

    def compute_source_hash(self):
        digest = hashlib.sha256()
        digest.update(
            str(self.directory).encode("utf-8", errors="surrogateescape") + b"\n"
        )
        for pair in self.audio_pairs:
            files = []
            for path in pair:
                stat = path.stat()
                files.append((path.name, stat.st_size, stat.st_mtime_ns))
            digest.update(json.dumps(files).encode("ascii") + b"\n")
        return digest.hexdigest()
