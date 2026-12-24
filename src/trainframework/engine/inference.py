"""推理スクリプトの共通部分: ファイル単位で各 rank に割り振る、乱数シードを固定する、1 件ずつ処理して失敗を数える。"""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import Accelerator

from ..core.config import ConfigParser
from ..core.registry import MODELS

logger = logging.getLogger(__name__)


def stable_seed(seed, key):
    """同じ入力（相対パスや id）には常に同じシードを返す。rank 数には依存しない。"""
    digest = hashlib.blake2b(str(key).encode(), digest_size=8).digest()
    return (seed + int.from_bytes(digest, "little")) % (2**63)


def split_jobs(accelerator, jobs, overwrite):
    """jobs は [(key, item, output_path), ...]。rank ごとに割り振り、既存の出力は既定でスキップする。"""
    if len({output_path for _, _, output_path in jobs}) != len(jobs):
        raise ValueError(
            "複数の入力が同じ出力パスに対応しています。ファイル名や id を確認してください"
        )
    with accelerator.split_between_processes(jobs) as local_jobs:
        local_jobs = list(local_jobs)
    if not overwrite:
        local_jobs = [job for job in local_jobs if not Path(job[2]).is_file()]
    logger.info(
        f"[rank {accelerator.process_index}] 担当 {len(local_jobs)} / 全 {len(jobs)} 件"
    )
    return local_jobs


def run_jobs(accelerator, jobs, run_job):
    """run_job(key, item, output_path) を 1 件ずつ呼ぶ。個々の失敗は記録だけして、最後にまとめて報告する。"""
    rank, failed = accelerator.process_index, 0
    for index, (key, item, output_path) in enumerate(jobs, 1):
        try:
            run_job(key, item, output_path)
        except Exception as exc:  # noqa: BLE001  1 ファイルの失敗がほかのファイルに影響しないように
            logger.error(f"推理に失敗 {key}: {exc!r}")
            failed += 1
        if index % 50 == 0:
            logger.info(f"[rank {rank}] 処理済み {index}/{len(jobs)}")
    logger.info(f"[rank {rank}] 完了 | 成功 {len(jobs) - failed} | 失敗 {failed}")
    return failed


@dataclass
class BaseInferenceArgs:
    checkpoint_path: str
    input: str
    inference_output_dir: str
    model_type: str
    use_ema: bool = True
    overwrite: bool = False
    seed: int = 42
    lora_base_checkpoint: str | None = None


def parse_inference_config(script_args_cls, argv=None):
    return ConfigParser(
        {"script": script_args_cls},
        argv=argv,
        components={"model_type": MODELS},
        inference=True,
    )


def load_inference_weights(model, script_args):
    if model.lora_enabled:
        checkpoint = model.read_weights(script_args.checkpoint_path)
        model.prepare_lora_checkpoint(
            checkpoint, base_path=script_args.lora_base_checkpoint
        )
        model.apply_lora_checkpoint(checkpoint, use_ema=script_args.use_ema)
    else:
        model.load_pretrained(
            script_args.checkpoint_path, use_ema=script_args.use_ema, strict=True
        )


def run_inference(script_args_cls, make_jobs, save_output, argv=None):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    config_parser = parse_inference_config(script_args_cls, argv)
    script_args, model_config = (
        config_parser.groups["script"],
        config_parser.groups["model"],
    )
    inference_config = config_parser.groups.get("infer", script_args)
    model_cls = config_parser.component_classes["model"]
    accelerator = Accelerator()
    try:
        source, output = (
            Path(script_args.input).resolve(),
            Path(script_args.inference_output_dir).resolve(),
        )
        jobs = split_jobs(
            accelerator, make_jobs(source, output, model_cls), script_args.overwrite
        )
        if not jobs:
            return
        model = model_cls(config=model_config)
        load_inference_weights(model, script_args)
        model.to(accelerator.device).eval()

        def run_job(key, item, output_path):
            with torch.inference_mode(), accelerator.autocast():
                result = model.predict(
                    item, inference_config, stable_seed(script_args.seed, key)
                )
            save_output(output_path, result, model, inference_config)

        failed = run_jobs(accelerator, jobs, run_job)
        if failed:
            raise RuntimeError(
                f"{failed} inference jobs failed on rank {accelerator.process_index}"
            )
    finally:
        accelerator.end_training()
