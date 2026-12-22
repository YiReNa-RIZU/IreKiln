"""音声データセットを登録する。"""

from .auk import AuKDataset
from .directory_paired_audio import DirectoryPairedAudioDataset
from .paired_audio import PairedAudioDataset

__all__ = ["AuKDataset", "DirectoryPairedAudioDataset", "PairedAudioDataset"]
