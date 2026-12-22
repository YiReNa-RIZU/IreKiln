"""Sample-weighted scalar metrics, independent of the backward loss."""

import math
from collections.abc import Mapping
from numbers import Real

import torch
from accelerate.utils import gather_object


def extract_loss(output):
    loss = output.get("loss") if isinstance(output, Mapping) else None
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise RuntimeError("forward の戻り値にはスカラーテンソルの loss が必要です")
    return loss


def resolve_metric_weight(model, batch, batch_size):
    """Use the number of examples unless the model supplies a different denominator."""
    hook = getattr(model, "get_metric_weight", None)
    if hook is None:
        return batch_size
    with torch.no_grad():
        weight = hook(batch)
    if (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 0
        and not weight.is_complex()
    ):
        weight = weight.item()
    if not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError(
            "get_metric_weight(batch) must return a finite, nonnegative scalar"
        )
    return float(weight)


class MetricAccumulator:
    """Reduce numerator and denominator per key, including keys not seen on every rank."""

    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.metric_totals = {}

    def update(self, output, weight):
        for key, value in output.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim == 0
                and not value.is_complex()
            ):
                dtype = (
                    torch.float32
                    if self.accelerator.device.type == "mps"
                    else torch.float64
                )
                if key not in self.metric_totals:
                    self.metric_totals[key] = torch.zeros(
                        2, dtype=dtype, device=self.accelerator.device
                    )
                if weight:
                    total = self.metric_totals[key]
                    total[0].add_(value.detach().to(total), alpha=weight)
                    total[1].add_(weight)

    def compute(self):
        local_keys = sorted(self.metric_totals)
        keys = (
            sorted(set(gather_object(local_keys)))
            if self.accelerator.num_processes > 1
            else local_keys
        )
        if not keys:
            return {}
        dtype = (
            torch.float32 if self.accelerator.device.type == "mps" else torch.float64
        )
        zero = torch.zeros(2, dtype=dtype, device=self.accelerator.device)
        totals = torch.stack([self.metric_totals.get(k, zero) for k in keys])
        return {
            k: value / weight if weight else 0.0
            for k, (value, weight) in zip(
                keys, self.accelerator.reduce(totals, reduction="sum").tolist()
            )
        }

    def reset(self):
        self.metric_totals.clear()
