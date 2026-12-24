"""DDP / ZeRO のアトミックな学習チェックポイントと rank 別乱数状態。"""

import logging
import math
import os
import random
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from accelerate.utils import broadcast_object_list, gather_object

logger = logging.getLogger(__name__)
FORMAT_VERSION = 1


def get_rng_state(device):
    """Use only weights_only-compatible types, including for the NumPy state."""
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, torch.tensor(keys.astype(np.int64)), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def set_rng_state(state, device):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def seed_random_generators(seed, device):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _get_checkpoint_keys(model, state, full):
    if full:
        return state.keys()
    if getattr(model, "lora_enabled", False):
        adapter_keys = model.lora_adapter_keys()
        if not adapter_keys or not adapter_keys <= state.keys():
            raise RuntimeError("LoRA アダプタのキーがモデルの状態と一致しません")
        return adapter_keys
    prefixes = getattr(model, "checkpoint_exclude_prefixes", ())
    if not isinstance(prefixes, tuple) or any(
        not isinstance(p, str) or not p for p in prefixes
    ):
        raise ValueError(
            "checkpoint_exclude_prefixes must be a tuple of nonempty strings"
        )
    trainable = {
        k for k, p in model.named_parameters(remove_duplicate=False) if p.requires_grad
    }
    if any(k.startswith(prefixes) for k in trainable):
        raise ValueError(
            "checkpoint_exclude_prefixes must not exclude trainable parameters"
        )
    buffers = {k for k, _ in model.named_buffers(remove_duplicate=False)}
    return {
        k
        for k in state
        if k in trainable or (k in buffers and not k.startswith(prefixes))
    }


def _collect_model_state(model, full):
    state = model.state_dict()
    checkpoint_keys = _get_checkpoint_keys(model, state, full)
    result = OrderedDict(
        (k, v.detach().cpu() if torch.is_tensor(v) else v)
        for k, v in state.items()
        if k in checkpoint_keys
    )
    result._metadata = state._metadata
    return result


def read_last_checkpoint(output_dir):
    path = Path(output_dir) / "last.pt"
    if not path.is_file():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


class CheckpointManager:
    def __init__(self, accelerator, output_dir, train_config, batch_layout):
        self.accelerator = accelerator
        self.output_dir = Path(output_dir)
        self.train_config = train_config
        self.batch_layout = batch_layout
        self._last_deepspeed_tag = None

    @property
    def _deepspeed_dir(self):
        return self.output_dir / "deepspeed_last"

    def _validate_deepspeed_shards(self, tag):
        tag_dir = self._deepspeed_dir / tag
        # ネイティブ bf16 を無効にした ZeRO-1/2 のファイル名。
        expected = ["mp_rank_00_model_states.pt"] + [
            f"zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
            for rank in range(self.accelerator.num_processes)
        ]
        for name in expected:
            path = tag_dir / name
            if not path.is_file():
                raise FileNotFoundError(
                    f"ZeRO のチェックポイント分片がありません: {path}"
                )
            if not path.stat().st_size:
                raise ValueError(f"ZeRO のチェックポイント分片が空です: {path}")

    def _remove_deepspeed_tag(self, tag):
        try:
            shutil.rmtree(self._deepspeed_dir / tag)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("不要な ZeRO 分片 %s を削除できません: %s", tag, exc)

    def _save_deepspeed_shards(self, engine):
        tag = [uuid4().hex if self.accelerator.is_main_process else None]
        broadcast_object_list(tag)
        error = None
        try:
            if not engine.save_checkpoint(
                str(self._deepspeed_dir),
                tag=tag[0],
                save_latest=False,
                exclude_frozen_parameters=True,
            ):
                raise RuntimeError("DeepSpeed が分片の保存失敗を返しました")
        # 例外の種類にかかわらず全 rank に伝えてから送出する。
        except Exception as exc:  # noqa: BLE001
            error = exc
        errors = gather_object([repr(error) if error is not None else None])
        if self.accelerator.is_main_process and any(errors):
            self._remove_deepspeed_tag(tag[0])
        if error is not None:
            raise error
        for rank, message in enumerate(errors):
            if message is not None:
                raise RuntimeError(
                    f"rank {rank} の ZeRO 分片を保存できません: {message}"
                )
        return tag[0]

    def _build_checkpoint_metadata(self, batches_per_epoch):
        return {
            "world_size": self.accelerator.num_processes,
            "batches_per_epoch": batches_per_epoch,
            "accumulation_steps": self.train_config.gradient_accumulation_steps,
            "optimizer_name": self.train_config.optimizer,
            "seed": self.train_config.seed,
            "batch_layout": self.batch_layout,
        }

    def _validate_resume_position(self, step, epoch, offset, batches_per_epoch):
        grad_accum_steps = self.train_config.gradient_accumulation_steps
        if (
            any(type(n) is not int for n in (step, epoch, offset))
            or step < 0
            or epoch < 0
            or not 0 <= offset < batches_per_epoch
            or offset % grad_accum_steps
            or step
            > epoch * math.ceil(batches_per_epoch / grad_accum_steps)
            + offset // grad_accum_steps
        ):
            raise ValueError("Invalid checkpoint step/epoch/batch position")

    def save(
        self,
        model,
        optimizer,
        scheduler,
        ema,
        step,
        position,
        name,
        *,
        deepspeed_engine=None,
    ):
        accelerator = self.accelerator
        epoch, offset, batches_per_epoch = position
        self._validate_resume_position(step, epoch, offset, batches_per_epoch)
        rng_states_by_rank = gather_object([get_rng_state(accelerator.device)])
        zero_stage = self.train_config.zero_stage
        tag = None
        if zero_stage and name == "last.pt":
            if deepspeed_engine is None:
                raise ValueError(
                    "ZeRO の last.pt の保存には DeepSpeed Engine が必要です"
                )
            tag = self._save_deepspeed_shards(deepspeed_engine)
        error = None
        checkpoint_path = self.output_dir / name
        if accelerator.is_main_process:
            temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            try:
                if tag is not None:
                    self._validate_deepspeed_shards(tag)
                checkpoint = {
                    "format_version": FORMAT_VERSION,
                    "model": _collect_model_state(
                        model, self.train_config.save_full_state_dict
                    ),
                    "save_full_state_dict": self.train_config.save_full_state_dict,
                    "ema": ema.state_dict() if ema is not None else None,
                    "scheduler": scheduler.state_dict(),
                    "scaler": accelerator.scaler.state_dict()
                    if accelerator.scaler is not None
                    else None,
                    "step": step,
                    "epoch": epoch,
                    "batch_in_epoch": offset,
                    "rng_by_rank": rng_states_by_rank,
                    **self._build_checkpoint_metadata(batches_per_epoch),
                }
                if zero_stage:
                    checkpoint["zero_stage"] = zero_stage
                    if tag is not None:
                        checkpoint["deepspeed_tag"] = tag
                else:
                    checkpoint["optimizer"] = optimizer.state_dict()
                if getattr(model, "lora_enabled", False):
                    checkpoint["lora"] = model.lora_checkpoint_metadata()
                    if (
                        not self.train_config.save_full_state_dict
                        and not model.lora_base
                    ):
                        raise RuntimeError(
                            "Compact LoRA checkpoints require a verified base"
                        )
                self.output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, temp_path)
                os.replace(temp_path, checkpoint_path)
            except Exception as exc:
                error = exc
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning(
                        "一時チェックポイント %s を削除できません: %s", temp_path, exc
                    )
        if accelerator.num_processes > 1:
            status = [repr(error) if error is not None else None]
            broadcast_object_list(status)
            if status[0] is not None and error is None:
                raise RuntimeError(
                    f"Rank 0 could not save {checkpoint_path}: {status[0]}"
                )
        if error is not None:
            if tag is not None:
                self._remove_deepspeed_tag(tag)
            raise error
        if accelerator.is_main_process:
            logger.info("[step %s] 保存 %s", step, checkpoint_path)
            if tag is not None:
                old_tag, self._last_deepspeed_tag = self._last_deepspeed_tag, tag
                if old_tag is not None:
                    self._remove_deepspeed_tag(old_tag)

    def resume(
        self,
        model,
        optimizer,
        scheduler,
        batches_per_epoch,
        checkpoint=None,
        *,
        deepspeed_engine=None,
    ):
        """Return step, epoch, consumed local batches, rank-0 EMA state and local RNG state."""
        accelerator = self.accelerator
        last_checkpoint_path = self.output_dir / "last.pt"
        if checkpoint is None:
            checkpoint = read_last_checkpoint(self.output_dir)
        if checkpoint is None:
            return 0, 0, 0, None, None
        if checkpoint.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version: {checkpoint.get('format_version')!r}"
            )
        zero_stage = self.train_config.zero_stage
        saved_stage = checkpoint.get("zero_stage", 0)
        if type(saved_stage) is not int or saved_stage != zero_stage:
            raise ValueError(
                f"Checkpoint zero_stage mismatch: 保存値 {saved_stage!r}, 現在値 {zero_stage!r}"
            )
        tag = None
        if zero_stage:
            tag = checkpoint.get("deepspeed_tag")
            if not isinstance(tag, str) or re.fullmatch(r"[a-f0-9]{32}", tag) is None:
                raise ValueError(
                    "ZeRO の再開には分片タグ付きの last.pt が必要です。"
                    "step_N.pt は推論または init_checkpoint に使用してください"
                )
            if deepspeed_engine is None:
                raise ValueError("ZeRO の再開には DeepSpeed Engine が必要です")
        for key, expected in self._build_checkpoint_metadata(batches_per_epoch).items():
            if key not in checkpoint or checkpoint[key] != expected:
                raise ValueError(
                    f"Checkpoint {key} mismatch: saved {checkpoint.get(key)!r}, current {expected!r}"
                )
        step, epoch, offset = (
            checkpoint[k] for k in ("step", "epoch", "batch_in_epoch")
        )
        self._validate_resume_position(step, epoch, offset, batches_per_epoch)
        rng_states_by_rank = checkpoint.get("rng_by_rank")
        if (
            not isinstance(rng_states_by_rank, list)
            or len(rng_states_by_rank) != accelerator.num_processes
        ):
            raise ValueError("Checkpoint must contain RNG state for each rank")
        rng = rng_states_by_rank[accelerator.process_index]
        if tag is not None:
            self._validate_deepspeed_shards(tag)
        if "lora" in checkpoint:
            if not getattr(model, "lora_enabled", False):
                raise ValueError("LoRA checkpoint requires model.use_lora=true")
            model.apply_lora_checkpoint(checkpoint)
        else:
            required = _get_checkpoint_keys(
                model, model.state_dict(), checkpoint["save_full_state_dict"]
            )
            missing = sorted(required - checkpoint["model"].keys())
            unexpected = model.load_state_dict(
                checkpoint["model"], strict=False
            ).unexpected_keys
            if missing or unexpected:
                raise RuntimeError(
                    f"{last_checkpoint_path} does not match the current model: missing {missing[:5]}, unexpected {unexpected[:5]}"
                )
        if tag is None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            load_path, _ = deepspeed_engine.load_checkpoint(
                str(self._deepspeed_dir),
                tag=tag,
                load_module_strict=False,
                load_lr_scheduler_states=False,
            )
            if not load_path:
                raise RuntimeError(f"ZeRO チェックポイントを読み込めません: {tag}")
            self._last_deepspeed_tag = tag
        scheduler.load_state_dict(checkpoint["scheduler"])
        if tag is not None:
            for group, lr in zip(
                optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                group["lr"] = lr
        if checkpoint.get("scaler") is not None and accelerator.scaler is not None:
            accelerator.scaler.load_state_dict(checkpoint["scaler"])
        if accelerator.is_main_process:
            logger.info(
                "%s から再開 | step=%s epoch=%s 消化済み batch=%s",
                last_checkpoint_path,
                step,
                epoch,
                offset,
            )
        return (
            step,
            epoch,
            offset,
            checkpoint.get("ema") if accelerator.is_main_process else None,
            rng,
        )
