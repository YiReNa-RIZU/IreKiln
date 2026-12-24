"""汎用の学習エンジン。各パッケージの engine.py は BaseEngine を継承し、モダリティに関わる部分（サンプルの保存など）だけを上書きする。

forward(batch) はスカラーの loss を持つ Mapping を返し、ほかの 0 次元テンソルはログとして記録される。
"""

import hashlib
import itertools
import logging
import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
from accelerate import DistributedType
from accelerate.data_loader import BatchSamplerShard
from accelerate.utils import gather_object, send_to_device
from torch._dynamo import OptimizedModule
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset

from ..data.samplers import EpochRandomSampler, EvenRankBatchSampler
from .checkpoint import (
    CheckpointManager,
    get_rng_state,
    read_last_checkpoint,
    seed_random_generators,
    set_rng_state,
)
from .ema import ParamEMA, resolve_ema_device
from .evaluator import Evaluator, ValidationBatchSampler
from .metrics import MetricAccumulator, extract_loss, resolve_metric_weight
from .zero import broadcast_buffers

logger = logging.getLogger(__name__)


def _unwrap_training_model(model, *, deepspeed=False):
    """学習用のラッパーを変更せず、元のパラメータ名を持つモデルを返す。"""
    if deepspeed:
        model = model.module
    while isinstance(model, (OptimizedModule, DistributedDataParallel, DataParallel)):
        model = model._orig_mod if isinstance(model, OptimizedModule) else model.module
    return model


def _check_compiled_children(model):
    if any(isinstance(child, OptimizedModule) for child in model.modules()):
        raise RuntimeError(
            "LoRA / EMA ではサブモジュール単位の torch.compile に対応していません"
        )


@dataclass
class TrainConfig:
    learning_rate: float = field(default=1e-4, metadata={"aliases": ["--lr"]})
    num_train_epochs: int = field(default=100, metadata={"aliases": ["--epochs"]})
    batch_size: int = 8
    validation_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    optimizer: str = "adamw"  # adamw / adamw8bit
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.0
    warmup_steps: int = 500
    lr_scheduler_type: str = "linear"  # linear / cosine / constant
    use_ema: bool = field(
        default=True, metadata={"help": "Track EMA for flow/diffusion models"}
    )
    ema_on_cpu: bool = field(
        default=False,
        metadata={
            "help": "Store EMA on CPU. GPU EMA reserves the first visible GPU and requires at least two CUDA GPUs."
        },
    )
    ema_decay: float = 0.999
    ema_update_every_steps: int = 1
    ema_update_after_step: int = 0
    ema_power: float = field(
        default=0.0,
        metadata={
            "help": ">0 のとき減衰率を 0 から ema_decay まで徐々に上げる（ema-pytorch の既定は 2/3）"
        },
    )
    ema_device: str | None = field(
        default=None,
        metadata={
            "help": "旧設定。cpu または cpu:0 などで CPU EMA を有効にします。CUDA の配置は自動です。"
        },
    )
    save_checkpoint_every_steps: int = 5000
    save_last_every_steps: int = 1000
    save_full_state_dict: bool = False
    log_every_steps: int = 50
    validate_every_steps: int = 1000
    validation_timesteps: list[float] = field(
        default_factory=list,
        metadata={"help": "空でなければ、これらの t ごとに検証損失を計算する"},
    )
    num_workers: int = 4
    seed: int = 42
    find_unused_parameters: bool = False
    max_train_steps: int = 0
    zero_stage: int = 0

    def __post_init__(self):
        if type(self.zero_stage) is not int or self.zero_stage not in (0, 1, 2):
            raise ValueError("zero_stage は 0 / 1 / 2 のみです")
        if self.zero_stage and self.optimizer not in ("adam", "adamw"):
            raise ValueError(
                f"ZeRO の optimizer は adam / adamw のみです: {self.optimizer}"
            )
        if (
            min(
                self.batch_size,
                self.validation_batch_size,
                self.num_train_epochs,
                self.gradient_accumulation_steps,
            )
            < 1
        ):
            raise ValueError(
                "batch_size / validation_batch_size / num_train_epochs / gradient_accumulation_steps は 1 以上にしてください"
            )
        if (
            min(
                self.learning_rate,
                self.max_grad_norm,
                self.weight_decay,
                self.warmup_steps,
                self.num_workers,
            )
            < 0
        ):
            raise ValueError(
                "learning_rate / max_grad_norm / weight_decay / warmup_steps / num_workers は負にできません"
            )
        if (
            self.ema_update_every_steps < 1
            or self.ema_update_after_step < 0
            or not 0 <= self.ema_decay <= 1
            or self.ema_power < 0
        ):
            raise ValueError("EMA の設定が範囲外です")
        if (
            min(
                self.log_every_steps,
                self.validate_every_steps,
                self.save_checkpoint_every_steps,
                self.save_last_every_steps,
                self.max_train_steps,
            )
            < 0
        ):
            raise ValueError(
                "ログ・検証・保存の間隔と max_train_steps は負にできません"
            )
        if any(not 0 <= t <= 1 for t in self.validation_timesteps):
            raise ValueError("validation_timesteps は [0, 1] の範囲にしてください")


def is_step_due(global_step, interval):
    return interval > 0 and global_step % interval == 0


@dataclass
class _CollatorWithBatchSize:
    collate: object

    def __call__(self, samples):
        return self.collate(samples), len(samples)


def _build_loader_with_batch_size(loader, batches):
    """Keep a custom loader's data settings while sharding indices before collation."""
    options = {
        name: getattr(loader, name)
        for name in (
            "num_workers",
            "pin_memory",
            "timeout",
            "worker_init_fn",
            "multiprocessing_context",
            "prefetch_factor",
            "persistent_workers",
            "pin_memory_device",
        )
    }
    return DataLoader(
        loader.dataset,
        batch_sampler=batches,
        collate_fn=_CollatorWithBatchSize(loader.collate_fn),
        generator=loader.generator or torch.Generator(),
        **options,
    )


def _require_batched_loader(loader):
    if (
        not isinstance(loader, DataLoader)
        or isinstance(loader.dataset, IterableDataset)
        or loader.batch_sampler is None
    ):
        raise ValueError(
            "BaseEngine requires a batched DataLoader over a map-style dataset"
        )


class _ResumableBatchSampler:
    def __init__(self, sampler):
        self.sampler = sampler
        self.resume_batch_offset = 0

    def __iter__(self):
        return itertools.islice(self.sampler, self.resume_batch_offset, None)

    def __len__(self):
        return len(self.sampler) - self.resume_batch_offset

    def compute_batch_layout_hash(self):
        digest = hashlib.sha256()
        count = 0
        for batch in self.sampler:
            digest.update(repr(tuple(batch)).encode())
            digest.update(b"\n")
            count += 1
        if count != len(self.sampler):
            raise ValueError(
                "Training batch sampler yielded a different number of batches than its length"
            )
        return digest.hexdigest()


class BaseEngine:
    """学習の流れ: 準備 -> 再開 -> ループ（順伝播 / 逆伝播 / ログ / 検証 / 保存）。サブクラスは build_* と save_samples を上書きできる。"""

    def __init__(
        self,
        accelerator,
        model,
        train_dataset,
        validation_dataset,
        train_config: TrainConfig,
        output_dir,
    ):
        self.accelerator = accelerator
        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.train_config = train_config
        self.output_dir = Path(output_dir)
        self.ema = None
        self.tb_writer = None
        self.validation_dataloader = None
        self.evaluator = None
        self._resume_rng = None

    # ------------------------------------------------------------------ 上書き可能
    def build_dataloader(self, dataset, train):
        train_config = self.train_config
        common = {
            "collate_fn": getattr(dataset, "collator", None),
            "num_workers": train_config.num_workers,
            "pin_memory": self.accelerator.device.type == "cuda",
            "persistent_workers": train_config.num_workers > 0,
        }
        sampler_factory = getattr(dataset, "build_batch_sampler", None)
        if train and callable(sampler_factory):
            sampler = sampler_factory(train_config, train_config.seed)
            if sampler is not None:
                return DataLoader(
                    dataset,
                    batch_sampler=EvenRankBatchSampler(
                        sampler, self.accelerator.num_processes
                    ),
                    **common,
                )
        sampler = EpochRandomSampler(dataset, train_config.seed) if train else None
        size = train_config.batch_size if train else train_config.validation_batch_size
        return DataLoader(
            dataset, batch_size=size, sampler=sampler, drop_last=train, **common
        )

    def build_optimizer(self, params):
        train_config = self.train_config
        options = dict(
            lr=train_config.learning_rate,
            betas=(train_config.adam_beta1, train_config.adam_beta2),
            weight_decay=train_config.weight_decay,
        )
        if train_config.optimizer == "adam":
            return torch.optim.Adam(params, **options)
        if train_config.optimizer == "adamw":
            return torch.optim.AdamW(params, **options)
        if train_config.optimizer == "adamw8bit":
            try:
                import bitsandbytes as bnb
            except ImportError as exc:
                raise ImportError(
                    "optimizer=adamw8bit には bitsandbytes が必要です"
                ) from exc
            return bnb.optim.AdamW8bit(params, **options)
        raise ValueError(
            f"未対応の optimizer: {train_config.optimizer}（adam / adamw / adamw8bit）"
        )

    def build_lr_scheduler(self, optimizer, total_training_steps):
        train_config = self.train_config
        if train_config.lr_scheduler_type not in ("linear", "cosine", "constant"):
            raise ValueError("lr_scheduler_type は linear / cosine / constant のみです")

        def factor(global_step):
            if global_step < train_config.warmup_steps:
                return (global_step + 1) / train_config.warmup_steps
            progress = min(
                (global_step - train_config.warmup_steps)
                / max(total_training_steps - train_config.warmup_steps, 1),
                1.0,
            )
            if train_config.lr_scheduler_type == "cosine":
                return (1.0 + math.cos(math.pi * progress)) / 2
            if train_config.lr_scheduler_type == "constant":
                return 1.0
            return 1.0 - progress

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def save_samples(self, samples, global_step):
        """検証サンプルを保存する。基底クラスでは何もしない。サブクラスがモダリティに合わせて実装する（wav / png）。"""

    def evaluate(self, global_step):
        model = self.model
        if isinstance(model, OptimizedModule) and isinstance(
            model._orig_mod, DistributedDataParallel
        ):
            # 検証時の DDP buffer 同期に、コンパイル前の DDP を渡す。
            model = model._orig_mod
        return self.evaluator.evaluate(model, global_step)

    def save_checkpoint(self, global_step, checkpoint_position, name):
        is_zero = self.train_config.zero_stage > 0
        self.checkpoints.save(
            _unwrap_training_model(self.model, deepspeed=is_zero),
            self.optimizer,
            self.scheduler,
            self.ema,
            global_step,
            checkpoint_position,
            name,
            deepspeed_engine=self.model if is_zero else None,
        )

    def resume_from_checkpoint(self, batches_per_epoch, checkpoint=None):
        is_zero = self.train_config.zero_stage > 0
        global_step, epoch, resume_batch_offset, ema, self._resume_rng = (
            self.checkpoints.resume(
                _unwrap_training_model(self.model, deepspeed=is_zero),
                self.optimizer,
                self.scheduler,
                batches_per_epoch,
                checkpoint,
                deepspeed_engine=self.model if is_zero else None,
            )
        )
        return global_step, epoch, resume_batch_offset, ema

    def log_metrics(self, prefix, values, global_step):
        if self.tb_writer is not None:
            for key, value in values.items():
                self.tb_writer.add_scalar(f"{prefix}/{key}", value, global_step)

    def _set_dataloader_epoch(self, loader, epoch):
        for obj in (loader.dataset, loader.sampler, loader.batch_sampler):
            set_epoch = getattr(obj, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)

    def _prepare_dataloaders(self):
        accelerator, train_config = self.accelerator, self.train_config
        base_dataloader = self.build_dataloader(self.train_dataset, train=True)
        _require_batched_loader(base_dataloader)
        sampler = base_dataloader.batch_sampler
        if accelerator.num_processes > 1:
            sampler = BatchSamplerShard(
                sampler,
                num_processes=accelerator.num_processes,
                process_index=accelerator.process_index,
                split_batches=accelerator.split_batches,
                even_batches=not isinstance(sampler, EvenRankBatchSampler),
            )
        train_batch_sampler = _ResumableBatchSampler(sampler)
        if not len(train_batch_sampler):
            raise ValueError("Not enough training batches for the number of processes")

        # Detect changes to the batch layout even when the number of batches is unchanged.
        # Built-in samplers reconstruct their order from seed + epoch without reading samples.
        saved_rng_state = get_rng_state(accelerator.device)
        try:
            seed_random_generators(train_config.seed, accelerator.device)
            self._set_dataloader_epoch(base_dataloader, 0)
            layout = gather_object([train_batch_sampler.compute_batch_layout_hash()])
        finally:
            set_rng_state(saved_rng_state, accelerator.device)
        self.checkpoints = CheckpointManager(
            accelerator,
            self.output_dir,
            train_config,
            {
                "dataset_size": len(base_dataloader.dataset),
                "batch_size": train_config.batch_size,
                "rank_batch_order": layout,
                "train_manifest_sha256": getattr(self, "train_manifest_sha256", None),
            },
        )
        self.validation_dataloader = self.evaluator = None
        if self.validation_dataset is not None:
            validation = self.build_dataloader(self.validation_dataset, train=False)
            _require_batched_loader(validation)
            self.validation_dataloader = _build_loader_with_batch_size(
                validation,
                ValidationBatchSampler(
                    validation.batch_sampler,
                    accelerator.process_index,
                    accelerator.num_processes,
                ),
            )
            self.evaluator = Evaluator(
                accelerator, self.validation_dataloader, train_config, self.save_samples
            )
        return (
            base_dataloader,
            _build_loader_with_batch_size(base_dataloader, train_batch_sampler),
            train_batch_sampler,
        )

    def _initialize_main_process(
        self, unwrapped_model, global_step, ema_state, ema_device
    ):
        train_config = self.train_config
        if ema_device is not None:
            self.ema = ParamEMA(
                unwrapped_model,
                train_config.ema_decay,
                train_config.ema_update_every_steps,
                train_config.ema_update_after_step,
                train_config.ema_power,
                ema_device,
            )
            if ema_state is not None:
                self.ema.load_state_dict(ema_state, global_step)
            else:
                self.ema.step = global_step
        if self.tb_writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(str(self.output_dir / "tensorboard"))
            except ImportError:
                logger.info(
                    "TensorBoard が未インストールなので、テキストログだけを出力します"
                )

    def fit(self):
        accelerator, train_config = self.accelerator, self.train_config
        is_zero = accelerator.distributed_type == DistributedType.DEEPSPEED
        if is_zero != (train_config.zero_stage > 0):
            raise ValueError(
                "zero_stage の設定と Accelerator の DeepSpeed 設定が一致しません"
            )
        if is_zero:
            config = accelerator.state.deepspeed_plugin.deepspeed_config
            if config["zero_optimization"]["stage"] != train_config.zero_stage:
                raise ValueError("zero_stage が DeepSpeed の stage 設定と一致しません")
            if accelerator.device.type != "cuda" or accelerator.num_processes < 2:
                raise ValueError("ZeRO には学習用 CUDA GPU が 2 枚以上必要です")
            if train_config.find_unused_parameters and accelerator.is_main_process:
                logger.warning("ZeRO では find_unused_parameters は無視されます")
        if accelerator.distributed_type not in (
            DistributedType.NO,
            DistributedType.MULTI_CPU,
            DistributedType.MULTI_GPU,
            DistributedType.DEEPSPEED,
        ):
            raise ValueError(
                f"未対応の分散方式 {accelerator.distributed_type}: 単一プロセス / DDP / ZeRO に対応しています"
            )
        grad_accum_steps = train_config.gradient_accumulation_steps
        if accelerator.gradient_accumulation_steps != grad_accum_steps:
            raise ValueError(
                "TrainConfig and Accelerator gradient_accumulation_steps must match"
            )
        if accelerator.dispatch_batches or accelerator.use_stateful_dataloader:
            raise ValueError(
                "BaseEngine does not support Accelerate dispatch_batches or use_stateful_dataloader"
            )
        # Setup (including lazy imports in writers/optimizers) must not perturb the
        # training RNG or make an uninterrupted run differ from a resumed one.
        initial_rng = get_rng_state(accelerator.device)
        unwrapped_model = _unwrap_training_model(self.model)
        ema_device = resolve_ema_device(train_config, unwrapped_model, accelerator)
        checkpoint = None
        lora_enabled = getattr(unwrapped_model, "lora_enabled", False)
        if lora_enabled or ema_device is not None:
            _check_compiled_children(unwrapped_model)
        if lora_enabled:
            checkpoint = read_last_checkpoint(self.output_dir)
            if checkpoint is not None:
                unwrapped_model.prepare_lora_checkpoint(
                    checkpoint, require_base=not train_config.save_full_state_dict
                )
            adapter_keys = unwrapped_model.lora_adapter_keys()
            trainable_keys = {
                name
                for name, p in unwrapped_model.named_parameters()
                if p.requires_grad
            }
            if not adapter_keys or trainable_keys != adapter_keys:
                raise RuntimeError(
                    "Install LoRA before training and freeze all base parameters"
                )
            if not train_config.save_full_state_dict and not unwrapped_model.lora_base:
                raise RuntimeError("Compact LoRA checkpoints require a verified base")
        trainable_params = [p for p in unwrapped_model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("requires_grad=True のパラメータがありません")
        get_optimizer_groups = getattr(unwrapped_model, "get_optimizer_groups", None)
        optimizer = self.build_optimizer(
            get_optimizer_groups(train_config)
            if callable(get_optimizer_groups) and not lora_enabled
            else trainable_params
        )
        base_dataloader, train_dataloader, train_batch_sampler = (
            self._prepare_dataloaders()
        )
        if self.evaluator is not None and train_config.validate_every_steps:
            self.evaluator.validate_model_interface(unwrapped_model)
        self.model, self.optimizer = accelerator.prepare(self.model, optimizer)
        unwrapped_model = _unwrap_training_model(self.model, deepspeed=is_zero)
        if is_zero:
            broadcast_buffers(unwrapped_model)
        if lora_enabled or ema_device is not None:
            _check_compiled_children(unwrapped_model)
        batches_per_epoch = len(train_dataloader)
        total_training_steps = (
            math.ceil(batches_per_epoch / grad_accum_steps)
            * train_config.num_train_epochs
        )
        # Don't wrap the scheduler: advance it only after a successful optimizer step.
        self.scheduler = self.build_lr_scheduler(optimizer, total_training_steps)
        global_step, start_epoch, resume_batch_offset, ema_state = (
            self.resume_from_checkpoint(batches_per_epoch, checkpoint)
            if checkpoint is not None
            else self.resume_from_checkpoint(batches_per_epoch)
        )
        del checkpoint
        try:
            if accelerator.is_main_process:
                self._initialize_main_process(
                    unwrapped_model, global_step, ema_state, ema_device
                )
            del ema_state
            self.model.train()
            set_rng_state(
                self._resume_rng if self._resume_rng is not None else initial_rng,
                accelerator.device,
            )
            self._resume_rng = None
            del initial_rng
            self._run_training_loop(
                unwrapped_model,
                trainable_params,
                base_dataloader,
                train_dataloader,
                train_batch_sampler,
                total_training_steps,
                global_step,
                start_epoch,
                resume_batch_offset,
            )
        finally:
            if self.tb_writer is not None:
                self.tb_writer.close()
        accelerator.end_training()

    def _run_training_loop(
        self,
        unwrapped_model,
        trainable_params,
        base_dataloader,
        train_dataloader,
        train_batch_sampler,
        total_training_steps,
        global_step,
        start_epoch,
        resume_batch_offset,
    ):
        accelerator, train_config = self.accelerator, self.train_config
        grad_accum_steps = train_config.gradient_accumulation_steps
        zero_engine = self.model if train_config.zero_stage else None
        batches_per_epoch = len(train_dataloader)
        checkpoint_position = (start_epoch, resume_batch_offset, batches_per_epoch)
        metrics = MetricAccumulator(accelerator)
        for epoch in range(start_epoch, train_config.num_train_epochs):
            if (
                train_config.max_train_steps
                and global_step >= train_config.max_train_steps
            ):
                break
            batch_offset = resume_batch_offset if epoch == start_epoch else 0
            train_batch_sampler.resume_batch_offset = batch_offset
            self._set_dataloader_epoch(base_dataloader, epoch)
            if base_dataloader.generator is None:
                train_dataloader.generator.manual_seed(
                    train_config.seed
                    + epoch * accelerator.num_processes
                    + accelerator.process_index
                )
            for batch_idx, (batch, batch_size) in enumerate(
                train_dataloader, batch_offset
            ):
                if accelerator.device_placement:
                    batch = send_to_device(
                        batch,
                        accelerator.device,
                        non_blocking=train_dataloader.pin_memory,
                    )
                is_last_batch = batch_idx + 1 == batches_per_epoch
                should_step_optimizer = (
                    is_last_batch or (batch_idx + 1) % grad_accum_steps == 0
                )
                should_log = is_step_due(global_step + 1, train_config.log_every_steps)
                # Explicit accumulation boundaries avoid a train_dataloader lookahead consuming the
                # next batch's process RNG before a checkpoint is written.
                if zero_engine is not None:
                    zero_engine.set_gradient_accumulation_boundary(
                        should_step_optimizer
                    )
                sync_context = (
                    nullcontext()
                    if zero_engine is not None or should_step_optimizer
                    else accelerator.no_sync(self.model)
                )
                # ZeRO はエンジンの forward 内で autocast を適用する。
                with sync_context:
                    autocast = (
                        nullcontext()
                        if zero_engine is not None
                        else accelerator.autocast()
                    )
                    with autocast:
                        model_output = self.model(batch)
                    loss = extract_loss(model_output)
                    window_start = batch_idx // grad_accum_steps * grad_accum_steps
                    accumulation_window_size = min(
                        grad_accum_steps, batches_per_epoch - window_start
                    )
                    scaled_loss = loss * (grad_accum_steps / accumulation_window_size)
                    if zero_engine is not None:
                        zero_engine.backward(scaled_loss)
                    else:
                        accelerator.backward(scaled_loss)
                if should_log:
                    metrics.update(
                        model_output,
                        resolve_metric_weight(unwrapped_model, batch, batch_size),
                    )
                if not should_step_optimizer:
                    continue
                checkpoint_position = (
                    (epoch + 1, 0, batches_per_epoch)
                    if is_last_batch
                    else (epoch, batch_idx + 1, batches_per_epoch)
                )
                if zero_engine is not None:
                    zero_engine.step()
                    step_was_skipped = not zero_engine.was_step_applied()
                else:
                    if train_config.max_grad_norm > 0:
                        accelerator.clip_grad_norm_(
                            trainable_params, train_config.max_grad_norm
                        )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    step_was_skipped = accelerator.optimizer_step_was_skipped
                if step_was_skipped:
                    metrics.reset()
                    if accelerator.is_main_process:
                        if zero_engine is not None:
                            logger.warning("ZeRO のパラメータ更新がスキップされました")
                        else:
                            logger.warning(
                                "混合精度の scaler がこのパラメータ更新をスキップしました"
                            )
                    continue
                self.scheduler.step()
                global_step += 1
                if self.ema is not None:
                    self.ema.update(unwrapped_model)
                if should_log:
                    train_metrics = metrics.compute()
                    metrics.reset()
                    if accelerator.is_main_process:
                        train_metrics["lr"] = self.scheduler.get_last_lr()[0]
                        logger.info(
                            f"[epoch {epoch + 1}/{train_config.num_train_epochs} step {global_step}/{total_training_steps}] "
                            + " ".join(f"{k}={v:.4g}" for k, v in train_metrics.items())
                        )
                        self.log_metrics("train", train_metrics, global_step)
                if self.evaluator is not None and is_step_due(
                    global_step, train_config.validate_every_steps
                ):
                    validation_metrics = self.evaluate(global_step)
                    if accelerator.is_main_process:
                        logger.info(
                            f"[step {global_step}] 検証 "
                            + " ".join(
                                f"{k}={v:.4f}" for k, v in validation_metrics.items()
                            )
                        )
                        self.log_metrics("val", validation_metrics, global_step)
                if is_step_due(global_step, train_config.save_last_every_steps):
                    self.save_checkpoint(global_step, checkpoint_position, "last.pt")
                if is_step_due(global_step, train_config.save_checkpoint_every_steps):
                    self.save_checkpoint(
                        global_step, checkpoint_position, f"step_{global_step}.pt"
                    )
                if (
                    train_config.max_train_steps
                    and global_step >= train_config.max_train_steps
                ):
                    break
        self.save_checkpoint(global_step, checkpoint_position, "last.pt")
