"""モノラル波形の読み込み、バッチ化、保存。"""

import torch
import torch.nn.functional as F
import torchaudio

from trainframework.utils.file import save_atomic


def load_mono(path, sample_rate):
    """モノラル [1, T] として読み、sample_rate にリサンプルする。"""
    wave, rate = torchaudio.load(str(path), backend="soundfile")
    wave = wave.mean(dim=0, keepdim=True)
    if wave.shape[-1] == 0 or not torch.isfinite(wave).all():
        raise ValueError(f"音声が空、または NaN/Inf を含みます: {path}")
    if rate != sample_rate:
        wave = torchaudio.functional.resample(wave, rate, sample_rate)
    return wave


def pad_waves(waves):
    """[1, T] の波形を右側ゼロ埋めし、バッチと元の長さを返す。"""
    lengths = torch.tensor([w.shape[-1] for w in waves], dtype=torch.long)
    longest = int(lengths.max())
    return torch.stack([F.pad(w, (0, longest - w.shape[-1])) for w in waves]), lengths


def save_wav(path, wave, sample_rate):
    """有限なモノラル波形 [1, T] をクリップし、WAV としてアトミックに保存する。"""
    wave = wave.detach().float().cpu()
    if (
        wave.ndim != 2
        or wave.shape[0] != 1
        or wave.shape[-1] == 0
        or not torch.isfinite(wave).all()
    ):
        raise ValueError("波形は空でない有限値の [1, T] にしてください")
    wave = wave.clamp(-1, 1)
    save_atomic(
        path,
        ".wav",
        lambda temp: torchaudio.save(
            str(temp), wave, sample_rate, format="wav", backend="soundfile"
        ),
    )
