"""Image directory adapter for the shared inference runner."""

from dataclasses import dataclass

from trainframework.data.manifest import list_files
from trainframework.engine.inference import (
    BaseInferenceArgs,
    run_inference,
)

from . import models  # noqa: F401
from .io import IMAGE_EXTENSIONS, save_png


@dataclass
class ImageInferenceArgs(BaseInferenceArgs):
    model_type: str = "ImageDenoiser"


def make_jobs(source, output, model_cls):
    if source.is_relative_to(output):
        raise ValueError("Output must not contain the input directory")
    jobs = []
    for path in list_files(source, IMAGE_EXTENSIONS):
        if path.is_relative_to(output):
            continue
        relative = path.relative_to(source)
        dst = (
            relative
            if relative.suffix == ".png"
            else relative.with_name(relative.name + ".png")
        )
        jobs.append((relative.as_posix(), path, output / dst))
    return jobs


def save_output(path, image, model, options):
    save_png(path, image)


def main():
    run_inference(ImageInferenceArgs, make_jobs, save_output)


if __name__ == "__main__":
    main()
