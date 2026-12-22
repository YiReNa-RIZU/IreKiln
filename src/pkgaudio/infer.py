"""Audio directory and JSONL adapters for the shared inference runner."""

from dataclasses import dataclass
from pathlib import Path

from trainframework.data.manifest import list_files, read_jsonl, resolve_path
from trainframework.engine.inference import (
    BaseInferenceArgs,
    run_inference,
)

from . import models  # noqa: F401
from .io import save_wav
from .processing.auk import resolve_row


@dataclass
class AudioInferenceArgs(BaseInferenceArgs):
    model_type: str = "AudioDenoiser"


def make_jobs(source, output, model_cls):
    messages = getattr(model_cls, "input_format", None) == "messages"
    if source.suffix == ".jsonl":
        root, rows = read_jsonl(source)
        jobs = []
        for index, row in enumerate(rows):
            key = str(row.get("id", f"{index:06d}"))
            if not key or Path(key).name != key or key in (".", "..") or "\\" in key:
                raise ValueError(f"Invalid output id: {key!r}")
            if messages:
                if "messages" not in row:
                    raise ValueError(f"{key}: expected messages for this model")
                item = resolve_row(row, root)
            else:
                item = resolve_path(root, row.get("source"))
            jobs.append((key, item, output / f"{key}.wav"))
        return jobs
    if messages:
        raise ValueError(
            "This model requires a JSONL file with messages, not an audio directory"
        )
    if source.is_relative_to(output):
        raise ValueError("Output must not contain the input directory")
    return [
        (p.relative_to(source).as_posix(), p, output / p.relative_to(source))
        for p in list_files(source, {".wav"})
        if not p.is_relative_to(output)
    ]


def save_output(path, wave, model, options):
    save_wav(path, wave, model.sample_rate or options.sample_rate)


def main():
    run_inference(AudioInferenceArgs, make_jobs, save_output)


if __name__ == "__main__":
    main()
