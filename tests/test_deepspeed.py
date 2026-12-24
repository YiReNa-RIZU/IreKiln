"""単一ノード 2 GPU で実行する ZeRO-1 / ZeRO-2 統合テスト。"""

import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate import Accelerator
from accelerate.utils import is_deepspeed_available, set_seed
from test_engine import CollatedData, RecordingEngine, config, load_last
from torch import nn

from trainframework.core.base_model import BaseModel
from trainframework.engine.inference import load_inference_weights
from trainframework.engine.zero import build_deepspeed_plugin


class ToyModel(BaseModel):
    supports_ema = True

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, 2)
        self.frozen = nn.Linear(1, 1, dtype=torch.float16).requires_grad_(False)
        self.register_buffer("time_frequencies", torch.rand(3))
        self.register_buffer("validation_marker", torch.tensor(0))
        self.forward_dtypes = set()
        self.validation_dtypes = set()

    def forward(self, batch):
        projected = self.proj(batch.reshape(-1, 1))
        self.forward_dtypes.add(projected.dtype)
        prediction = projected + self.time_frequencies[0]
        return {"loss": (prediction - torch.rand_like(prediction)).square().mean()}

    def validation_step(self, batch, context):
        output = self.proj(batch.reshape(-1, 1))
        self.validation_dtypes.add(output.dtype)
        return {"loss": output.float().square().mean()}


class ToyEngine(RecordingEngine):
    def evaluate(self, global_step):
        model = self.accelerator.unwrap_model(self.model)
        model.validation_marker.fill_(self.accelerator.process_index + 42)
        return super().evaluate(global_step)


def build_audio_lora(accelerator, dirname):
    from pkgaudio.models.denoiser import AudioDenoiser, AudioDenoiserConfig
    from pkgaudio.models.spectrogram_unet import AudioSpectrogramUNetConfig
    from trainframework.diffusion.imf import ImprovedMeanFlowConfig

    options = {
        "n_fft": 32,
        "win_length": 32,
        "hop_length": 8,
        "backbone_type": "AudioSpectrogramUNet",
        "backbone": AudioSpectrogramUNetConfig(
            base_channels=4, channel_multipliers=[1, 2], num_res_blocks=1
        ),
        "flow": ImprovedMeanFlowConfig(fm_ratio=0.0),
    }
    base = dirname / "base.pt"
    if accelerator.is_main_process:
        dirname.mkdir(parents=True)
        torch.save(AudioDenoiser(AudioDenoiserConfig(**options)).state_dict(), base)
    accelerator.wait_for_everyone()
    model = AudioDenoiser(AudioDenoiserConfig(**options, use_lora=True, lora_rank=2))
    model.initialize_lora(base)
    wav = torch.linspace(-1, 1, 96).reshape(1, -1)
    sample = {"source": wav.flip(-1), "target": wav, "lengths": 96}
    return model, [sample] * 4


def build_auk(rank):
    from test_media import FakeProcessor, FakeTextEncoder, FakeVAE, TextInputs

    from pkgaudio.models.auk.model import AuKModel, AuKModelConfig

    model = AuKModel(
        AuKModelConfig(
            dim=16,
            heads=2,
            dim_head=8,
            text_hidden_dim=2,
            latent_dim=2,
            vae_hop_size=4,
            num_layers=1,
            num_single_layers=1,
            dropout=0,
            audio_drop_prob=0,
            cond_drop_prob=0,
        ),
        text_encoder=FakeTextEncoder(),
        processor=FakeProcessor(),
        vae=FakeVAE(),
    )
    ref_length = 12 if rank == 0 else 0
    sample = {
        "audio": torch.zeros(1, 1, 12),
        "audio_lengths": torch.tensor([12]),
        "ref_audio": torch.zeros(1, 1, ref_length),
        "ref_audio_lengths": torch.tensor([ref_length]),
        "text_inputs": TextInputs(attention_mask=torch.ones(1, 2, dtype=torch.long)),
    }

    class AuKData(list):
        @staticmethod
        def collator(items):
            return items[0]

    return model, AuKData([sample] * 4)


def worker(dirname, stage, precision, mode):
    os.environ["ACCELERATE_MIXED_PRECISION"] = precision
    is_toy = mode not in ("imf_lora", "auk")
    train_config = config(
        zero_stage=stage,
        batch_size=1,
        validation_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=2 if is_toy else 1,
        max_train_steps=1 if mode == "split" else 0 if is_toy else 1,
        save_checkpoint_every_steps=1,
        max_grad_norm=0.05,
        learning_rate=0.015,
        log_every_steps=0,
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=train_config.gradient_accumulation_steps,
        deepspeed_plugin=build_deepspeed_plugin(train_config),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = accelerator.process_index
    set_seed(117, device_specific=True)
    val = None
    if is_toy:
        model = ToyModel()
        train = CollatedData(
            [0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0, 1.1],
            [[0], [1, 2], [3], [4, 5], [6], [7]],
        )
        val = torch.tensor([0.5, 0.7, 0.9], dtype=torch.float32)
    elif mode == "imf_lora":
        model, train = build_audio_lora(accelerator, dirname)
    else:
        model, train = build_auk(rank)
    cls = ToyEngine if is_toy else RecordingEngine
    engine = cls(accelerator, model, train, val, train_config, dirname)

    if mode == "fail":
        replace = os.replace

        def fail_last(src, dst):
            if Path(dst).name == "last.pt":
                raise OSError("injected checkpoint publication failure")
            return replace(src, dst)

        with patch(
            "trainframework.engine.checkpoint.os.replace", side_effect=fail_last
        ):
            try:
                engine.fit()
            except (OSError, RuntimeError) as exc:
                if "injected checkpoint publication failure" not in str(exc):
                    raise
            else:
                raise AssertionError("last.pt の保存失敗が通知されませんでした")
        accelerator.end_training()
        return

    engine.fit()
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    if is_toy:
        assert model.frozen.weight.dtype == torch.float16
        expected = torch.bfloat16 if precision == "bf16" else torch.float32
        assert model.forward_dtypes == model.validation_dtypes == {expected}
        torch.save(
            (model.time_frequencies.cpu(), model.validation_marker.cpu()),
            dirname / f"buffers-{rank}.pt",
        )


@unittest.skipUnless(
    is_deepspeed_available() and torch.cuda.device_count() >= 2,
    "DeepSpeed and 2 CUDA GPUs required",
)
class DeepSpeedTest(unittest.TestCase):
    def launch(self, dirname, stage, precision="no", mode="full"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                str(Path(__file__).resolve()),
                "--worker",
                str(dirname),
                str(stage),
                precision,
                mode,
            ],
            env=os.environ
            | {
                "OMP_NUM_THREADS": "1",
                "ACCELERATE_USE_DEEPSPEED": "false",
                "ACCELERATE_USE_CPU": "false",
            },
            check=True,
            timeout=180,
        )

    def assert_buffers_synced(self, dirname):
        rank0, rank1 = (
            torch.load(dirname / f"buffers-{rank}.pt", weights_only=True)
            for rank in (0, 1)
        )
        for expected, actual in zip(rank0, rank1, strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertEqual(rank1[1].item(), 42)

    def test_fp32_matches_ddp_and_resume_survives_failed_publication(self):
        with tempfile.TemporaryDirectory() as out:
            root = Path(out)
            self.launch(root / "ddp", 0)
            reference = load_last(root / "ddp")
            self.assertEqual(reference["step"], 4)
            for stage in (1, 2):
                with self.subTest(stage=stage):
                    full = root / f"zero-{stage}"
                    split = root / f"split-{stage}"
                    self.launch(full, stage)
                    actual = load_last(full)
                    self.assertEqual(actual["step"], reference["step"])
                    for name in ("proj.weight", "proj.bias"):
                        torch.testing.assert_close(
                            actual["model"][name],
                            reference["model"][name],
                            rtol=1e-4,
                            atol=1e-7,
                        )
                    self.assert_buffers_synced(full)
                    self.launch(split, stage, mode="split")
                    old_checkpoint = load_last(split)
                    old_tag = split / "deepspeed_last" / old_checkpoint["deepspeed_tag"]
                    self.launch(split, stage, mode="fail")
                    self.assertTrue(old_tag.is_dir())
                    self.assertEqual(load_last(split)["deepspeed_tag"], old_tag.name)
                    self.launch(split, stage)
                    self.assertFalse(old_tag.exists())
                    resumed = load_last(split)
                    self.assertEqual(resumed["step"], actual["step"])
                    self.assertEqual(resumed["scheduler"], actual["scheduler"])
                    for group in ("model", "ema"):
                        torch.testing.assert_close(
                            resumed[group], actual[group], rtol=0, atol=0
                        )
                    for use_ema in (False, True):
                        model = ToyModel()
                        load_inference_weights(
                            model,
                            SimpleNamespace(
                                checkpoint_path=full / "last.pt", use_ema=use_ema
                            ),
                        )
                        torch.testing.assert_close(
                            model.proj.weight,
                            actual["ema" if use_ema else "model"]["proj.weight"],
                        )

    def test_bf16_retain_fp32_trainable_parameters_and_ema(self):
        if any(torch.cuda.get_device_capability(i)[0] < 8 for i in (0, 1)):
            self.skipTest("Native CUDA BF16 required on both GPUs")
        with tempfile.TemporaryDirectory() as out:
            for stage in (1, 2):
                with self.subTest(stage=stage):
                    dirname = Path(out) / str(stage)
                    self.launch(dirname, stage, precision="bf16")
                    self.assert_buffers_synced(dirname)
                    checkpoint = load_last(dirname)
                    self.assertEqual(
                        checkpoint["model"]["proj.weight"].dtype, torch.float32
                    )
                    self.assertTrue(
                        all(
                            x.dtype == torch.float32 for x in checkpoint["ema"].values()
                        )
                    )

    def test_imf_jvp_and_lora(self):
        with tempfile.TemporaryDirectory() as out:
            for stage in (1, 2):
                with self.subTest(stage=stage):
                    dirname = Path(out) / str(stage)
                    self.launch(dirname, stage, mode="imf_lora")
                    checkpoint = load_last(dirname)
                    self.assertEqual(checkpoint["step"], 1)
                    self.assertTrue(checkpoint["model"])
                    self.assertTrue(all(".lora_" in k for k in checkpoint["model"]))

    @unittest.skipUnless(find_spec("x_transformers"), "AuK extra required")
    def test_auk_with_reference_on_only_one_rank(self):
        with tempfile.TemporaryDirectory() as out:
            for stage in (1, 2):
                with self.subTest(stage=stage):
                    dirname = Path(out) / str(stage)
                    self.launch(dirname, stage, mode="auk")
                    checkpoint = load_last(dirname)
                    self.assertEqual(checkpoint["step"], 1)
                    self.assertGreater(
                        checkpoint["model"]["transformer.proj_out.weight"]
                        .abs()
                        .sum()
                        .item(),
                        0,
                    )


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
    else:
        unittest.main()
