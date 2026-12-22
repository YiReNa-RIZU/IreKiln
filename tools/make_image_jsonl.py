"""相対パスが同じ劣化画像 / 正解画像から学習用のマニフェストを作る。"""

import json
from dataclasses import dataclass
from pathlib import Path

from pkgimage.io import IMAGE_EXTENSIONS
from trainframework.core.config import ConfigParser
from trainframework.data.manifest import list_files


@dataclass
class ManifestArgs:
    source_dir: str
    target_dir: str
    output: str


def main():
    args = ConfigParser({"script": ManifestArgs}).groups["script"]
    source_dir, target_dir = (
        Path(args.source_dir).resolve(),
        Path(args.target_dir).resolve(),
    )
    rows = []
    for source in list_files(source_dir, IMAGE_EXTENSIONS):
        target = target_dir / source.relative_to(source_dir)
        if not target.is_file():
            raise FileNotFoundError(f"対応する正解画像が見つかりません: {target}")
        rows.append({"source": str(source), "target": str(target)})
    if not rows:
        raise ValueError("画像ペアがありません")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"画像ペア {len(rows)} 組を書き込みました: {output}")


if __name__ == "__main__":
    main()
