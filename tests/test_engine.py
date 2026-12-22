"""CPU tests for the shared engine and its model/dataset hooks."""

import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import nn
from torch.utils.data import Dataset

from trainframework.engine.base import BaseEngine, TrainConfig


def config(**kwargs):
    defaults = dict(
        num_train_epochs=2,
        batch_size=2,
        validation_batch_size=2,
        num_workers=0,
        gradient_accumulation_steps=2,
        warmup_steps=0,
        max_grad_norm=0,
        log_every_steps=1,
        validate_every_steps=1,
        save_checkpoint_every_steps=0,
        save_last_every_steps=0,
    )
    return TrainConfig(**(defaults | kwargs))


def draw():
    return torch.rand(()) + random.random() + np.random.random()


class StochasticData(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, index):
        return index + draw()


class StochasticModel(nn.Module):
    checkpoint_exclude_prefixes = ("vae.",)

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.frozen = nn.Parameter(torch.tensor(9.0), requires_grad=False)
        self.register_buffer("seen", torch.tensor(0))
        self.register_buffer("temporary", torch.tensor(3), persistent=False)
        self.vae = nn.BatchNorm1d(1).requires_grad_(False)
        self.vae.running_mean.fill_(4)
        self.group_calls = 0
        self.fixed_times = []

    def get_optimizer_groups(self, train_config):
        self.group_calls += 1
        return [{"params": [self.weight], "lr": train_config.learning_rate / 2}]

    def forward(self, batch):
        if self.training:
            self.seen += batch.shape[0]
        return {"loss": (self.weight * batch + draw()).square().mean()}

    def compute_fixed_time_losses(self, batch, times, seed):
        self.fixed_times.append((times, seed))
        return [batch.mean() + t + draw() * 0 for t in times]

    def generate_validation_samples(self, batch):
        return draw()


class RecordingEngine(BaseEngine):
    def __init__(self, *args):
        super().__init__(*args)
        self.logs = []
        self.samples = []

    def log_metrics(self, prefix, values, step):
        self.logs.append((prefix, values, step))

    def save_samples(self, samples, step):
        self.samples.append((samples, step))


def load_last(path):
    return torch.load(Path(path) / "last.pt", map_location="cpu", weights_only=True)


def fit(path, train_config, model=None, train=None, val=None, seed=321, manifest=None):
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=train_config.gradient_accumulation_steps
    )
    set_seed(seed)
    engine = RecordingEngine(
        accelerator,
        model if model is not None else StochasticModel(),
        train if train is not None else StochasticData(),
        val,
        train_config,
        path,
    )
    engine.train_manifest_sha256 = manifest
    engine.fit()
    return engine


class FixedBatches:
    batch_size = None
    drop_last = True

    def __init__(self, order):
        self.order = order

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


class CollatedData(Dataset):
    def __init__(self, values, order=None):
        self.values = values
        self.order = order

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def build_batch_sampler(self, train_config, seed):
        return FixedBatches(self.order) if self.order is not None else None

    @staticmethod
    def collator(items):
        return torch.tensor(items, dtype=torch.float32)


class WeightedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("marker", torch.tensor(0.0))
        self.contexts = []

    def forward(self, batch):
        self.marker += batch.sum()
        output = {"loss": self.weight * batch.mean(), "extra": batch.mean()}
        if batch[0] == 0:
            output["once"] = torch.tensor(123.0)
        return output

    def validation_step(self, batch, context):
        self.contexts.append((context.batch_index, context.seed, context.times))
        draw()
        return {"loss": batch.mean(), "marker": self.marker.clone()}

    def generate_validation_samples(self, batch):
        return batch.tolist()


class SGDRecordingEngine(RecordingEngine):
    def build_optimizer(self, params):
        return torch.optim.SGD(params, lr=0.1)


def ddp_worker(path):
    train_config = config(
        num_train_epochs=1, lr_scheduler_type="constant", validation_timesteps=[0.25]
    )
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=train_config.gradient_accumulation_steps
    )
    rank = accelerator.process_index
    set_seed(233, device_specific=True)
    model = WeightedModel()
    train = CollatedData(list(range(7)), [[0], [1, 2], [3, 4, 5], [6]])
    val = CollatedData([1, 3, 5, 7, 9])
    engine = SGDRecordingEngine(accelerator, model, train, val, train_config, path)
    engine.fit()
    torch.save(
        {
            "logs": engine.logs,
            "samples": engine.samples,
            "contexts": model.contexts,
            "ema": engine.ema is not None,
            "weight": model.weight.detach(),
        },
        Path(path) / f"rank{rank}.pt",
    )


class EngineTest(unittest.TestCase):
    def test_cpu_resume_matches_uninterrupted_and_isolates_validation_rng(self):
        train_config = config(validation_timesteps=[0.25, 0.75])
        with (
            tempfile.TemporaryDirectory() as full,
            tempfile.TemporaryDirectory() as split,
        ):
            # No validation in the reference run, including sample generation.
            fit(full, train_config)
            first = fit(
                split,
                replace(train_config, max_train_steps=1),
                val=torch.arange(5, dtype=torch.float32),
            )
            checkpoint = load_last(split)
            self.assertEqual(
                (checkpoint["step"], checkpoint["epoch"], checkpoint["batch_in_epoch"]),
                (1, 0, 2),
            )
            self.assertEqual(set(checkpoint["model"]), {"weight", "seen"})
            self.assertEqual(set(checkpoint["ema"]), {"weight"})
            self.assertEqual(first.model.group_calls, 1)
            self.assertEqual(
                first.model.fixed_times,
                [([0.25, 0.75], train_config.seed + i) for i in range(3)],
            )
            self.assertEqual(len(first.samples), 1)
            val = next(values for prefix, values, _ in first.logs if prefix == "val")
            self.assertEqual(val, {"loss": 2.5, "loss_t0.25": 2.25, "loss_t0.75": 2.75})
            resumed = fit(
                split, train_config, val=torch.arange(5, dtype=torch.float32), seed=987
            )
            self.assertTrue(resumed.model.training)
            expected, actual = load_last(full), load_last(split)
            self.assertEqual(
                (actual["step"], actual["epoch"], actual["batch_in_epoch"]), (6, 2, 0)
            )
            self.assertEqual(actual["model"]["seen"].item(), 20)
            for key in ("model", "ema"):
                for name, tensor in expected[key].items():
                    torch.testing.assert_close(
                        tensor, actual[key][name], rtol=0, atol=0
                    )
            rng_a, rng_b = expected["rng_by_rank"][0], actual["rng_by_rank"][0]
            self.assertEqual(rng_a["python"], rng_b["python"])
            self.assertTrue(torch.equal(rng_a["torch"], rng_b["torch"]))
            self.assertEqual(rng_a["numpy"][0], rng_b["numpy"][0])
            self.assertTrue(torch.equal(rng_a["numpy"][1], rng_b["numpy"][1]))
            self.assertEqual(rng_a["numpy"][2:], rng_b["numpy"][2:])
            self.assertEqual(expected["scheduler"], actual["scheduler"])

    def test_resume_checks_seed_layout_manifest_and_position(self):
        train_config = config(max_train_steps=1, num_train_epochs=1)
        order = [[0, 1], [2, 3], [4, 5], [6, 7]]
        train = CollatedData(list(range(8)), order)
        with tempfile.TemporaryDirectory() as out:
            fit(out, train_config, train=train, manifest="abc")
            with self.assertRaisesRegex(ValueError, "seed mismatch"):
                fit(
                    out,
                    replace(train_config, seed=train_config.seed + 1),
                    train=train,
                    manifest="abc",
                )
            with self.assertRaisesRegex(ValueError, "batch_layout mismatch"):
                fit(
                    out,
                    train_config,
                    train=CollatedData(list(range(8)), list(reversed(order))),
                    manifest="abc",
                )
            with self.assertRaisesRegex(ValueError, "batch_layout mismatch"):
                fit(out, train_config, train=train, manifest="xyz")
            checkpoint = load_last(out)
            checkpoint["batch_in_epoch"] = 1
            torch.save(checkpoint, Path(out) / "last.pt")
            with self.assertRaisesRegex(ValueError, "step/epoch/batch position"):
                fit(out, train_config, train=train, manifest="abc")

    def test_full_checkpoint_and_strict_resume(self):
        train_config = config(max_train_steps=1, save_full_state_dict=True)
        with tempfile.TemporaryDirectory() as out:
            fit(out, train_config)
            checkpoint = load_last(out)
            self.assertIn("vae.running_mean", checkpoint["model"])
            self.assertIn("frozen", checkpoint["model"])
            self.assertNotIn("temporary", checkpoint["model"])
            fit(out, replace(train_config, max_train_steps=2))
            self.assertEqual(load_last(out)["model"]["seen"].item(), 8)
            for key in ("format_version", "rng_by_rank", "batch_layout"):
                with self.subTest(key=key):
                    incomplete = checkpoint.copy()
                    del incomplete[key]
                    torch.save(incomplete, Path(out) / "last.pt")
                    with self.assertRaisesRegex(
                        ValueError, "format_version|RNG state|batch_layout"
                    ):
                        fit(out, train_config)
            del checkpoint["model"]["seen"]
            torch.save(checkpoint, Path(out) / "last.pt")
            with self.assertRaisesRegex(RuntimeError, "missing.*seen"):
                fit(out, train_config)

    def test_loss_weight_hook_for_metrics(self):
        class Weighted(WeightedModel):
            def get_metric_weight(self, batch):
                return (batch.numel() + 1) * torch.tensor(1.0)

        train_config = config(num_train_epochs=1, validation_timesteps=[0.5])
        train = CollatedData([2, 2, 8], [[0, 1], [2]])
        with tempfile.TemporaryDirectory() as out:
            engine = fit(
                out,
                train_config,
                model=Weighted(),
                train=train,
                val=CollatedData([2, 2, 8]),
            )
            self.assertEqual(
                [values["loss"] for _, values, _ in engine.logs], [4.4, 4.4]
            )
            self.assertEqual(
                engine.model.contexts,
                [(0, train_config.seed, (0.5,)), (1, train_config.seed + 1, (0.5,))],
            )

    @unittest.skipUnless(
        torch.distributed.is_available() and torch.distributed.is_gloo_available(),
        "Gloo required",
    )
    def test_ddp_aggregates_ragged_batches_without_validation_padding(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(Path(__file__).resolve()),
                    "--ddp-worker",
                    out,
                ],
                check=True,
                timeout=90,
            )
            rank0, rank1 = (
                torch.load(Path(out) / f"rank{i}.pt", weights_only=True)
                for i in range(2)
            )
            for rank in (rank0, rank1):
                self.assertAlmostEqual(rank["weight"].item(), 0.7125, places=6)
            self.assertTrue(rank0["ema"])
            self.assertFalse(rank1["ema"])
            self.assertEqual(rank1["logs"], [])
            self.assertEqual(rank1["samples"], [])
            (_, train, _), (_, val, _) = rank0["logs"]
            self.assertEqual(
                train, {"loss": 3.0, "extra": 3.0, "once": 123.0, "lr": 0.1}
            )
            self.assertEqual(val, {"loss": 5.0, "marker": 12.0})
            self.assertEqual(rank0["samples"], [([1.0, 3.0], 1)])
            self.assertEqual(rank0["contexts"], [(0, 42, (0.25,)), (2, 44, (0.25,))])
            self.assertEqual(rank1["contexts"], [(1, 43, (0.25,))])
            rng = load_last(out)["rng_by_rank"]
            self.assertEqual(len(rng), 2)
            self.assertFalse(torch.equal(rng[0]["torch"], rng[1]["torch"]))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--ddp-worker":
        ddp_worker(sys.argv[2])
    else:
        unittest.main()
