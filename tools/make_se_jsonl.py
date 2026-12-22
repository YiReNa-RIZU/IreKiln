"""相対パスが同じ noisy / clean の WAV から学習用のマニフェストを作る。

--format pair: {"source", "target", "duration"}。PairedAudioDataset 用
--format auk : AuK の messages 形式（user に指示と noisy、assistant に clean）。AuKDataset 用
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torchaudio

from trainframework.core.config import ConfigParser
from trainframework.data.manifest import list_files


@dataclass
class ManifestArgs:
    source_dir: str
    target_dir: str
    output: str
    format: str = "pair"
    # モデルに渡す指示文（--format auk のとき）。AuK は主に中国語 / 英語の指示で学習されている
    instruction: str = "请保留所有说话人，去除噪声和混响，输出等长的纯净语音。"


def main():
    args = ConfigParser({"script": ManifestArgs}).groups["script"]
    if args.format not in ("pair", "auk"):
        raise ValueError("format は pair か auk のみです")
    source_dir, target_dir = (
        Path(args.source_dir).resolve(),
        Path(args.target_dir).resolve(),
    )
    rows = []
    for source in list_files(source_dir, {".wav"}):
        target = target_dir / source.relative_to(source_dir)
        if not target.is_file():
            raise FileNotFoundError(f"対応する clean の WAV が見つかりません: {target}")
        info = torchaudio.info(str(target), backend="soundfile")
        if info.sample_rate <= 0 or info.num_frames <= 0:
            raise ValueError(f"長さを読み取れません: {target}")
        duration = info.num_frames / info.sample_rate
        if args.format == "pair":
            row = {"source": str(source), "target": str(target), "duration": duration}
        else:
            row = {
                "duration": duration,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": args.instruction},
                            {"type": "audio", "audio_url": str(source)},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "audio", "audio_url": str(target)}],
                    },
                ],
            }
        rows.append(row)
    if not rows:
        raise ValueError("音声ペアがありません")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"音声ペア {len(rows)} 組を書き込みました: {output}")


if __name__ == "__main__":
    main()
