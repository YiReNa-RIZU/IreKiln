import os
import tempfile
from pathlib import Path


def save_atomic(dst, suffix, write):
    """同じディレクトリの一時ファイルに書いてから名前を変える。中断しても書きかけのファイルが残らない。write(一時パス) が実際に書く。"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dst.parent, suffix=suffix, delete=False
    ) as handle:
        temp = Path(handle.name)
    try:
        write(temp)
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)
