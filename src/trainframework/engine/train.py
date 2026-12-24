"""Shared training entry point; modality packages register their own components."""

import hashlib
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from ..core.config import ConfigParser
from ..core.registry import DATASETS, MODELS
from .base import TrainConfig
from .ema import resolve_ema_device
from .zero import build_deepspeed_plugin, training_precision

logger = logging.getLogger(__name__)


@dataclass
class BaseTrainArgs:
    train_jsonl: str
    model_type: str
    dataset_type: str
    output_dir: str
    val_jsonl: str | None = None
    init_checkpoint: str | None = None
    init_adapter: str | None = field(
        default=None,
        metadata={"help": "Initialize a new LoRA run from raw adapter weights"},
    )

    def get_dataset_paths(self, dataset_cls):
        if not self.train_jsonl:
            raise ValueError("script.train_jsonl を指定してください")
        return self.train_jsonl, self.val_jsonl


def parse_training_config(script_args_cls, argv=None):
    return ConfigParser(
        {"script": script_args_cls, "train": TrainConfig},
        argv=argv,
        components={"dataset_type": DATASETS, "model_type": MODELS},
    )


def _compute_manifest_hash(path):
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_training(script_args_cls, engine_cls, argv=None):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    config_parser = parse_training_config(script_args_cls, argv)
    script_args, train_config = (
        config_parser.groups["script"],
        config_parser.groups["train"],
    )
    dataset_cls = config_parser.component_classes["dataset"]
    train_path, validation_path = script_args.get_dataset_paths(dataset_cls)
    dataset_config, model_config = (
        config_parser.groups["dataset"],
        config_parser.groups["model"],
    )
    model_cls = config_parser.component_classes["model"]
    deepspeed_plugin = build_deepspeed_plugin(train_config)
    resolve_ema_device(train_config, model_cls)
    ddp = DistributedDataParallelKwargs(
        find_unused_parameters=train_config.find_unused_parameters
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=train_config.gradient_accumulation_steps,
        kwargs_handlers=[ddp],
        deepspeed_plugin=deepspeed_plugin,
    )
    set_seed(train_config.seed, device_specific=True)
    output_dir = Path(script_args.output_dir)
    resuming = (output_dir / "last.pt").is_file()
    if resuming:
        resolved = output_dir / "resolved_config.yaml"
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Missing {resolved} for resume. Use init_checkpoint in a new output_dir for weights only."
            )
        config_parser.validate_resume_config(
            parse_training_config(script_args_cls, ["--exp_config", str(resolved)])
        )

    if (
        model_cls.sample_rate
        and getattr(dataset_config, "sample_rate", None) != model_cls.sample_rate
    ):
        raise ValueError(
            f"{script_args.model_type} requires dataset.sample_rate={model_cls.sample_rate}"
        )
    model = model_cls(config=model_config)
    if train_config.validation_timesteps and (
        not getattr(model, "supports_fixed_time_validation", True)
        or not any(
            callable(getattr(model, name, None))
            for name in ("validation_step", "compute_fixed_time_losses")
        )
    ):
        raise ValueError(
            f"{script_args.model_type} does not support the configured validation_timesteps; set train.validation_timesteps: []"
        )
    if not resuming:
        if model.lora_enabled:
            model.initialize_lora(script_args.init_checkpoint, script_args.init_adapter)
        elif script_args.init_adapter:
            raise ValueError("--init_adapter requires --use_lora true")
        elif script_args.init_checkpoint:
            model.load_pretrained(script_args.init_checkpoint)

    collator = model.build_collator() if hasattr(model, "build_collator") else None

    transform_cls = config_parser.component_classes.get("transform")

    def build_dataset(path, training):
        transform = None
        if transform_cls is not None:
            transform = transform_cls(
                config=dataset_config.transform,
                training=training,
                dataset_config=dataset_config,
            )
        dataset = dataset_cls(path, config=dataset_config, transform=transform)
        if collator is not None:
            dataset.collator = collator
        return dataset

    train_dataset = build_dataset(train_path, True)
    compute_source_hash = getattr(train_dataset, "compute_source_hash", None)
    manifest_hash = (
        compute_source_hash()
        if compute_source_hash
        else _compute_manifest_hash(train_path)
    )
    validation_dataset = (
        build_dataset(validation_path, False) if validation_path else None
    )
    if accelerator.is_main_process and not resuming:
        config_parser.save(output_dir)
        launch = os.environ.get("TRAIN_LAUNCH_SCRIPT")
        if launch and os.path.isfile(launch):
            shutil.copy2(launch, output_dir / "launch.sh")
    if accelerator.is_main_process:
        logger.info(
            "学習 %d | 検証 %d | プロセス数 %d | 精度 %s | zero_stage %d",
            len(train_dataset),
            len(validation_dataset) if validation_dataset else 0,
            accelerator.num_processes,
            training_precision(accelerator),
            train_config.zero_stage,
        )
    accelerator.wait_for_everyone()
    engine = engine_cls(
        accelerator, model, train_dataset, validation_dataset, train_config, output_dir
    )
    engine.train_manifest_sha256 = manifest_hash
    engine.fit()
