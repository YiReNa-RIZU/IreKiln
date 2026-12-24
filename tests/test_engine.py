"""CPU tests for the shared engine and its model/dataset hooks."""

import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from accelerate.utils import set_seed
from torch import nn
from torch.utils.data import Dataset

from trainframework.core.base_model import BaseModel
from trainframework.engine.base import BaseEngine, TrainConfig
from trainframework.engine.checkpoint import CheckpointManager
from trainframework.engine.ema import EMA_CUDA_INDEX, ParamEMA, resolve_ema_device
from trainframework.engine.zero import broadcast_buffers, training_autocast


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
        ema_on_cpu=True,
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
    supports_ema = True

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
    supports_ema = True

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
    def test_zero_accumulation_tail_and_skipped_updates(self):
        class FakeEngine(nn.Module):
            def __init__(self, module, optimizer):
                super().__init__()
                self.module, self.optimizer = module, optimizer
                self.events = []
                self.steps = 0

            def set_gradient_accumulation_boundary(self, boundary):
                self.events.append(("boundary", boundary))

            def forward(self, batch):
                self.events.append(("forward", batch.item()))
                return self.module(batch)

            def backward(self, loss):
                self.events.append(("backward", loss.item()))
                (loss / 2).backward()

            def step(self):
                self.events.append(("step",))
                self.steps += 1
                if self.was_step_applied():
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            def was_step_applied(self):
                return self.steps > 1

        train_config = config(
            zero_stage=2,
            num_train_epochs=1,
            max_grad_norm=1.0,
            lr_scheduler_type="constant",
        )
        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        model = WeightedModel()
        train = CollatedData([2, 3, 7], [[0], [1], [2]])
        with tempfile.TemporaryDirectory() as out:
            engine = SGDRecordingEngine(
                accelerator, model, train, None, train_config, out
            )
            optimizer = engine.build_optimizer(model.parameters())
            engine.model = FakeEngine(model, optimizer)
            engine.scheduler = engine.build_lr_scheduler(optimizer, 2)
            engine.ema = ParamEMA(model, decay=0)
            loaders = engine._prepare_dataloaders()
            with (
                patch.object(engine, "save_checkpoint") as save,
                patch.multiple(
                    accelerator,
                    backward=Mock(),
                    no_sync=Mock(),
                    autocast=Mock(),
                    clip_grad_norm_=Mock(),
                ),
            ):
                engine._run_training_loop(
                    model, list(model.parameters()), *loaders, 2, 0, 0, 0
                )
                save.assert_called_once_with(1, (1, 0, 3), "last.pt")
                for method in ("backward", "no_sync", "autocast", "clip_grad_norm_"):
                    getattr(accelerator, method).assert_not_called()
        self.assertEqual(
            engine.model.events,
            [
                ("boundary", False),
                ("forward", 2),
                ("backward", 2),
                ("boundary", True),
                ("forward", 3),
                ("backward", 3),
                ("step",),
                ("boundary", True),
                ("forward", 7),
                ("backward", 14),
                ("step",),
            ],
        )
        self.assertEqual(engine.scheduler.last_epoch, 1)
        self.assertEqual(engine.ema.step, 1)
        torch.testing.assert_close(engine.ema.shadow["weight"], torch.tensor(0.3))
        self.assertEqual(
            engine.logs, [("train", {"loss": 7.0, "extra": 7.0, "lr": 0.1}, 1)]
        )

    def test_zero_broadcast_includes_nested_and_nonpersistent_buffers(self):
        model = StochasticModel()
        model.register_buffer("strided", torch.zeros(2, 3).T)

        def fake_broadcast(tensor, *, src):
            self.assertEqual(src, 0)
            self.assertTrue(tensor.is_contiguous())
            tensor.fill_(5)

        with patch(
            "torch.distributed.broadcast", side_effect=fake_broadcast
        ) as broadcast:
            broadcast_buffers(model)
        self.assertEqual(broadcast.call_count, len(list(model.buffers())))
        for value in (model.temporary, model.strided, model.vae.running_mean):
            torch.testing.assert_close(value, torch.full_like(value, 5))

    def test_zero_validation_uses_torch_autocast_for_bf16(self):
        torch_autocast = {"enabled": True}
        accelerator = SimpleNamespace(
            distributed_type=DistributedType.DEEPSPEED,
            mixed_precision="no",
            autocast=Mock(),
            state=SimpleNamespace(
                deepspeed_plugin=SimpleNamespace(
                    deepspeed_config={"torch_autocast": torch_autocast}
                )
            ),
        )
        with patch("torch.autocast") as autocast:
            self.assertIs(training_autocast(accelerator), autocast.return_value)
            autocast.assert_called_once_with(device_type="cuda", dtype=torch.bfloat16)
        accelerator.autocast.assert_not_called()
        torch_autocast["enabled"] = False
        self.assertIs(training_autocast(accelerator), accelerator.autocast.return_value)

    def test_zero_checkpoint_format_and_atomic_shard_replacement(self):
        accelerator = Accelerator(cpu=True)
        train_config = config(zero_stage=1)
        model = WeightedModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        fake = Mock()

        def save_shards(directory, *, tag, save_latest, exclude_frozen_parameters):
            self.assertFalse(save_latest)
            self.assertTrue(exclude_frozen_parameters)
            folder = Path(directory) / tag
            folder.mkdir(parents=True)
            (folder / "mp_rank_00_model_states.pt").write_bytes(b"model")
            (folder / "zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"optimizer")
            return True

        def load_shards(
            directory, *, tag, load_module_strict, load_lr_scheduler_states
        ):
            self.assertFalse(load_module_strict)
            self.assertFalse(load_lr_scheduler_states)
            self.assertEqual(model.weight.item(), 1)
            optimizer.param_groups[0]["lr"] = 10
            return Path(directory) / tag, {}

        fake.save_checkpoint.side_effect = save_shards
        fake.load_checkpoint.side_effect = load_shards
        with tempfile.TemporaryDirectory() as out:
            manager = CheckpointManager(accelerator, out, train_config, {})

            def save(name="last.pt"):
                manager.save(
                    model,
                    optimizer,
                    scheduler,
                    None,
                    1,
                    (0, 2, 3),
                    name,
                    deepspeed_engine=fake,
                )

            save("step_1.pt")
            fake.save_checkpoint.assert_not_called()
            snapshot = torch.load(Path(out) / "step_1.pt", weights_only=True)
            self.assertNotIn("optimizer", snapshot)
            with self.assertRaisesRegex(ValueError, "step_N.pt"):
                manager.resume(
                    model, optimizer, scheduler, 3, snapshot, deepspeed_engine=fake
                )
            save()
            initial = load_last(out)
            self.assertNotIn("optimizer", initial)
            first = Path(out) / "deepspeed_last" / initial["deepspeed_tag"]
            fake.save_checkpoint.side_effect = OSError("shard failure")
            with self.assertRaisesRegex(OSError, "shard failure"):
                save()
            self.assertEqual(load_last(out)["deepspeed_tag"], first.name)
            fake.save_checkpoint.side_effect = save_shards
            with (
                patch(
                    "trainframework.engine.checkpoint.os.replace",
                    side_effect=OSError("replace failure"),
                ),
                self.assertRaisesRegex(OSError, "replace failure"),
            ):
                save()
            self.assertEqual(load_last(out)["deepspeed_tag"], first.name)
            self.assertTrue(first.is_dir())
            self.assertEqual(list(first.parent.iterdir()), [first])
            ddp = CheckpointManager(accelerator, out, config(), {})
            with self.assertRaisesRegex(ValueError, "zero_stage mismatch"):
                ddp.resume(model, optimizer, scheduler, 3, initial)
            with self.assertRaisesRegex(ValueError, "zero_stage mismatch"):
                manager.resume(
                    model,
                    optimizer,
                    scheduler,
                    3,
                    {k: v for k, v in initial.items() if k != "zero_stage"},
                )
            manager = CheckpointManager(accelerator, out, train_config, {})
            with torch.no_grad():
                model.weight.zero_()
            fake.load_checkpoint.side_effect = None
            fake.load_checkpoint.return_value = (None, None)
            with self.assertRaisesRegex(RuntimeError, "読み込めません"):
                manager.resume(model, optimizer, scheduler, 3, deepspeed_engine=fake)
            fake.load_checkpoint.side_effect = load_shards
            step, _, _, _, _ = manager.resume(
                model, optimizer, scheduler, 3, deepspeed_engine=fake
            )
            self.assertEqual(step, 1)
            self.assertEqual(
                optimizer.param_groups[0]["lr"], scheduler.get_last_lr()[0]
            )
            save()
            self.assertFalse(first.exists())
            last = load_last(out)
            shard = (
                Path(out)
                / "deepspeed_last"
                / last["deepspeed_tag"]
                / "zero_pp_rank_0_mp_rank_00_optim_states.pt"
            )
            shard.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "空です"):
                manager.resume(model, optimizer, scheduler, 3, deepspeed_engine=fake)
            shard.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "optim_states"):
                manager.resume(model, optimizer, scheduler, 3, deepspeed_engine=fake)

    def test_next_token_base_does_not_allocate_or_save_ema(self):
        class NextToken(BaseModel):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

            def forward(self, batch):
                return {"loss": (self.weight * batch).square().mean()}

        with (
            tempfile.TemporaryDirectory() as out,
            patch("trainframework.engine.base.ParamEMA") as ema,
        ):
            engine = fit(out, config(ema_on_cpu=False), model=NextToken())
            ema.assert_not_called()
            self.assertIsNone(engine.ema)
            self.assertIsNone(load_last(out)["ema"])

    def test_gpu_ema_reservation(self):
        with (
            patch.dict(
                "os.environ", {EMA_CUDA_INDEX: "3", "WORLD_SIZE": "3"}, clear=True
            ),
            patch("torch.cuda.device_count", return_value=4),
        ):
            self.assertEqual(
                resolve_ema_device(TrainConfig(), StochasticModel),
                torch.device("cuda", 3),
            )
            for rank in range(3):
                accelerator = SimpleNamespace(
                    device=torch.device(f"cuda:{rank}"),
                    num_processes=3,
                    local_process_index=rank,
                )
                self.assertEqual(
                    resolve_ema_device(TrainConfig(), StochasticModel, accelerator),
                    torch.device("cuda", 3),
                )
            accelerator.device = torch.device("cuda:0")
            with self.assertRaisesRegex(RuntimeError, "rank"):
                resolve_ema_device(TrainConfig(), StochasticModel, accelerator)
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("torch.cuda.device_count") as cuda_count,
        ):
            with self.assertRaisesRegex(RuntimeError, "dedicated CUDA"):
                resolve_ema_device(TrainConfig(), StochasticModel)
            self.assertEqual(resolve_ema_device(config(), StochasticModel).type, "cpu")
            self.assertEqual(
                resolve_ema_device(TrainConfig(ema_device="cpu:0"), StochasticModel).type,
                "cpu",
            )
            self.assertIsNone(resolve_ema_device(TrainConfig(), BaseModel))
            cuda_count.assert_not_called()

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
