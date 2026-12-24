"""DDP-safe evaluation: each batch is assigned to exactly one rank."""

import itertools
from dataclasses import dataclass

import torch
from accelerate import DistributedType
from accelerate.utils import send_to_device
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import get_rng_state, seed_random_generators, set_rng_state
from .metrics import MetricAccumulator, extract_loss, resolve_metric_weight
from .zero import broadcast_buffers, training_autocast


class ValidationBatchSampler:
    """Shard whole batches without padding; some ranks may receive no batches."""

    def __init__(self, sampler, rank, world_size):
        self.sampler = sampler
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return itertools.islice(self.sampler, self.rank, None, self.world_size)

    def __len__(self):
        return (len(self.sampler) + self.world_size - 1 - self.rank) // self.world_size


@dataclass(frozen=True)
class ValidationContext:
    step: int
    batch_index: int  # Before rank sharding
    seed: int
    times: tuple[float, ...]
    rank: int
    world_size: int


class Evaluator:
    def __init__(self, accelerator, validation_dataloader, train_config, save_samples):
        self.accelerator = accelerator
        self.validation_dataloader = validation_dataloader
        self.times = tuple(train_config.validation_timesteps)
        self.seed = train_config.seed
        self.save_samples = save_samples

    def validate_model_interface(self, unwrapped_model):
        if self.times and not any(
            callable(getattr(unwrapped_model, name, None))
            for name in ("validation_step", "compute_fixed_time_losses")
        ):
            raise ValueError(
                "validation_timesteps requires model.validation_step or model.compute_fixed_time_losses"
            )

    def _compute_validation_output(self, unwrapped_model, batch, context):
        hook = getattr(unwrapped_model, "validation_step", None)
        if callable(hook):
            return hook(batch, context)
        if context.times:
            losses = list(
                unwrapped_model.compute_fixed_time_losses(
                    batch, list(context.times), seed=context.seed
                )
            )
            if len(losses) != len(context.times):
                raise ValueError(
                    "model.compute_fixed_time_losses must return one scalar tensor per val_time"
                )
            for loss in losses:
                extract_loss({"loss": loss})
            return {
                "loss": torch.stack(losses).mean(),
                **{f"loss_t{t:g}": loss for t, loss in zip(context.times, losses)},
            }
        return unwrapped_model(batch)

    @torch.no_grad()
    def evaluate(self, model, step):
        accelerator = self.accelerator
        unwrapped_model = accelerator.unwrap_model(model)
        training_modes = [(module, module.training) for module in model.modules()]
        saved_rng_state = get_rng_state(accelerator.device)
        metrics = MetricAccumulator(accelerator)
        generate_validation_samples = getattr(
            unwrapped_model, "generate_validation_samples", None
        )
        first_validation_batch = None
        try:
            seed_random_generators(
                self.seed + accelerator.process_index, accelerator.device
            )
            model.eval()
            # The unwrapped forward does not do DDP's buffer broadcast. Sync once,
            # before rank iteration counts may diverge, to evaluate a common model.
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                broadcast_buffers(unwrapped_model)
            elif isinstance(model, DistributedDataParallel) and model.broadcast_buffers:
                for name, buffer in unwrapped_model.named_buffers():
                    if name not in model.parameters_to_ignore:
                        torch.distributed.broadcast(
                            buffer, src=0, group=model.process_group
                        )
            for local_batch_idx, (batch, batch_size) in enumerate(
                self.validation_dataloader
            ):
                batch = send_to_device(
                    batch,
                    accelerator.device,
                    non_blocking=self.validation_dataloader.pin_memory,
                )
                if (
                    first_validation_batch is None
                    and accelerator.is_main_process
                    and callable(generate_validation_samples)
                ):
                    first_validation_batch = batch
                global_batch_idx = (
                    local_batch_idx * accelerator.num_processes
                    + accelerator.process_index
                )
                context = ValidationContext(
                    step,
                    global_batch_idx,
                    self.seed + global_batch_idx,
                    self.times,
                    accelerator.process_index,
                    accelerator.num_processes,
                )
                with training_autocast(accelerator):
                    output = self._compute_validation_output(
                        unwrapped_model, batch, context
                    )
                    extract_loss(output)
                    metrics.update(
                        output,
                        resolve_metric_weight(unwrapped_model, batch, batch_size),
                    )
            validation_metrics = metrics.compute()
            if not validation_metrics:
                validation_metrics = {"loss": 0.0}
                if self.times and not callable(
                    getattr(unwrapped_model, "validation_step", None)
                ):
                    validation_metrics.update({f"loss_t{t:g}": 0.0 for t in self.times})
            if first_validation_batch is not None:
                with training_autocast(accelerator):
                    self.save_samples(
                        generate_validation_samples(first_validation_batch), step
                    )
            accelerator.wait_for_everyone()
            return validation_metrics
        finally:
            try:
                model.train(training_modes[0][1])
                for module, mode in training_modes:
                    module.training = mode
            finally:
                set_rng_state(saved_rng_state, accelerator.device)
