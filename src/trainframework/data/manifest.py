"""JSONL のマニフェストとディレクトリの走査。JSONL 内の相対パスは JSONL があるディレクトリを基準にする。"""

import json
from pathlib import Path


def read_jsonl(jsonl_path):
    """(JSONL のディレクトリ, レコードのリスト) を返す。"""
    path = Path(jsonl_path).expanduser().resolve()
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("各行は JSON オブジェクトにしてください")
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"{path}:{number} のレコードが不正です: {exc}"
                ) from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"データが空です: {path}")
    return path.parent, rows


def resolve_path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"不正なファイルパス: {value!r}")
    return root / Path(value).expanduser()


def list_files(root, extensions):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"入力ディレクトリが見つかりません: {root}")
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )
