from ..io import pad_waves
from ..processing.auk import build_text_inputs


class AuKCollator:
    """音声をゼロ埋めし、条件の対話を Qwen の入力に変換する。"""

    def __init__(self, processor):
        if processor is None:
            raise ValueError("AuKCollator には Qwen の processor が必要です")
        self.processor = processor

    def __call__(self, batch):
        audio, audio_lengths = pad_waves([item["audio"] for item in batch])
        ref_audio, ref_lengths = pad_waves([item["ref_audio"] for item in batch])
        messages = [item["messages"] for item in batch]
        return {
            "audio": audio,
            "audio_lengths": audio_lengths,
            "ref_audio": ref_audio,
            "ref_audio_lengths": ref_lengths,
            "messages": messages,
            "text_inputs": build_text_inputs(messages, self.processor),
            "tasks": [item["task"] for item in batch],
        }
