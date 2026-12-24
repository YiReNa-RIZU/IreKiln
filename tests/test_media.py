import json
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from pkgaudio import io as audio_io
from pkgaudio.collators.auk import AuKCollator
from pkgaudio.data import PairedAudioDataset
from pkgaudio.engine import AudioEngine
from pkgaudio.infer import make_jobs
from pkgaudio.models import AudioDenoiser
from pkgaudio.models.auk.model import AuKInferenceConfig, AuKModel, AuKModelConfig
from pkgaudio.processing import auk, chunks
from pkgimage import io as image_io
from pkgimage.data import PairedImageDataset
from pkgimage.engine import ImageEngine
from pkgimage.transforms.paired import ImageDenoisePipeline, ImageDenoisePipelineConfig
from trainframework.core.registry import DATASETS, MODELS
from trainframework.engine.base import TrainConfig


def write_manifest(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_messages(target=None, ref=None):
    user = [{"type": "text", "text": "Make a sound"}]
    if ref is not None:
        user.append({"type": "audio", "audio_url": str(ref)})
    messages = [{"role": "user", "content": user}]
    if target is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "audio", "audio": str(target)}]}
        )
    return messages


class FakeProcessor:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return [msgs[0]["content"][0]["text"] for msgs in messages]

    def __call__(self, *, text, **kwargs):
        return TextInputs(attention_mask=torch.ones(len(text), 2, dtype=torch.long))


class TextInputs(dict):
    def to(self, device):
        return TextInputs({k: v.to(device) for k, v in self.items()})


class FakeTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=1))
        self.anchor = nn.Parameter(torch.tensor([1.0, -1.0]))

    def forward(self, attention_mask, output_hidden_states):
        hidden = self.anchor.expand(*attention_mask.shape, -1)
        return SimpleNamespace(hidden_states=(hidden, hidden))


class FakeVAE(nn.Module):
    hop_size = 4

    def __init__(self):
        super().__init__()
        self.register_buffer("bias", torch.zeros(()))

    def encoding_and_normalization(self, wave, sample_lengths):
        latents = torch.randn(
            wave.size(0), wave.size(-1) // self.hop_size, 2, device=wave.device
        )
        return latents + self.bias, sample_lengths // self.hop_size

    def denormalize(self, z):
        return z

    def inference_from_latents(self, z):
        return z[:, :1].repeat_interleave(self.hop_size, dim=-1)


class FakeFlux(nn.Module):
    def __init__(self, *, checkpoint_activations, checkpoint_every_n_layers, **kwargs):
        super().__init__()
        self.checkpoint_activations = checkpoint_activations
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        self.projection = nn.Linear(2, 2, bias=False)
        nn.init.eye_(self.projection.weight)

    def forward(self, x, ref, **kwargs):
        condition = (
            ref.mean(1, keepdim=True).expand_as(x)
            if ref.size(1)
            else torch.zeros_like(x)
        )
        if self.checkpoint_activations and self.training:
            return torch.utils.checkpoint.checkpoint(
                self.projection, condition, use_reentrant=False
            )
        return self.projection(condition)


class MediaTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.accelerator = SimpleNamespace(device=torch.device("cpu"))

    def test_audio_round_trip_and_padding(self):
        dst = self.root / "new" / "audio.wav"
        wave = torch.tensor([[-2.0, -0.5, 0.25, 0.5, 2.0]], requires_grad=True)
        audio_io.save_wav(dst, wave, 24000)
        loaded = audio_io.load_mono(dst, 24000)
        torch.testing.assert_close(
            loaded, wave.detach().clamp(-1, 1), atol=1 / 32768, rtol=0
        )
        self.assertEqual(audio_io.load_mono(dst, 48000).shape, (1, 10))
        with self.assertRaises(ValueError):
            audio_io.save_wav(dst, torch.tensor([[float("nan")]]), 24000)
        self.assertEqual(list(dst.parent.iterdir()), [dst])
        torch.testing.assert_close(audio_io.load_mono(dst, 24000), loaded)
        batch, lengths = audio_io.pad_waves([loaded[:, :0], loaded[:, :3], loaded])
        self.assertEqual(batch.shape, (3, 1, 5))
        self.assertEqual(lengths.tolist(), [0, 3, 5])
        self.assertFalse(batch[0].any())
        self.assertFalse(batch[1, :, 3:].any())

    def test_audio_pair_loader_and_inference_jobs(self):
        path = self.root / "clip.wav"
        audio_io.save_wav(path, torch.ones(1, 1200), 24000)
        manifest = self.root / "data.jsonl"
        write_manifest(
            manifest, {"id": "pair", "source": path.name, "target": path.name}
        )
        dataset = PairedAudioDataset(manifest)
        engine = AudioEngine(
            self.accelerator,
            None,
            dataset,
            dataset,
            TrainConfig(num_workers=0),
            self.root,
        )
        batch = next(iter(engine.build_dataloader(dataset, train=False)))
        self.assertEqual(batch["lengths"].tolist(), [1200])
        torch.testing.assert_close(batch["source"], batch["target"])
        output = self.root / "out"
        self.assertEqual(
            make_jobs(manifest, output, AudioDenoiser),
            [("pair", path, output / "pair.wav")],
        )
        with self.assertRaisesRegex(ValueError, "messages"):
            make_jobs(manifest, output, AuKModel)

    def test_image_round_trip_and_pair_mask(self):
        dst = self.root / "images" / "source.png"
        image = torch.tensor([[[1.0, -1.0]], [[-3.0, 0.0]], [[0.0, 3.0]]])
        image_io.save_png(dst, image)
        rgb = image_io.to_uint8(image)
        self.assertEqual(rgb.tolist(), [[[255, 0, 128], [0, 128, 255]]])
        torch.testing.assert_close(
            image_io.load_rgb(dst), image.clamp(-1, 1), atol=0.004, rtol=0
        )
        with self.assertRaises(ValueError):
            image_io.save_png(dst, torch.zeros(1, 2, 2))
        self.assertEqual(list(dst.parent.iterdir()), [dst])

        manifest = self.root / "images.jsonl"
        write_manifest(
            manifest, {"source": "images/source.png", "target": "images/source.png"}
        )
        dataset_cls = PairedImageDataset
        dataset = dataset_cls(
            manifest,
            transform=ImageDenoisePipeline(
                ImageDenoisePipelineConfig(crop_height=2, crop_width=3),
                training=False,
                dataset_config=None,
            ),
        )
        engine = ImageEngine(
            self.accelerator,
            None,
            dataset,
            dataset,
            TrainConfig(num_workers=0),
            self.root,
        )
        batch = next(iter(engine.build_dataloader(dataset, train=False)))
        self.assertEqual(batch["source"].shape, (1, 3, 2, 3))
        self.assertEqual(batch["mask"].sum().item(), 2)
        torch.testing.assert_close(batch["source"], batch["target"])

    def test_chunk_tail_restore(self):
        config = chunks.AudioChunkConfig(
            chunk_seconds=0.5, chunk_overlap_seconds=0.15, chunk_batch_size=2
        )
        wave = torch.arange(23, dtype=torch.float32).unsqueeze(0)
        dataset = chunks.AudioChunkDataset(wave, 20, config)
        self.assertEqual(dataset.chunk_starts, [0, 7, 13])
        self.assertEqual(
            [indices for indices, _ in dataset.iter_chunk_batches()], [[0, 1], [2]]
        )
        torch.testing.assert_close(dataset.process_and_merge(lambda x: x), wave)

    def test_dataset_and_independent_collator(self):
        audio_io.save_wav(self.root / "target.wav", torch.zeros(1, 9600), 24000)
        row = {
            "messages": make_messages(target="target.wav"),
            "duration": 0.4,
            "task": "generate",
        }
        manifest = self.root / "audio.jsonl"
        write_manifest(manifest, row)
        resolved = auk.resolve_row(
            {**row, "messages": json.dumps(row["messages"])}, self.root
        )
        self.assertEqual(
            resolved["messages"][1]["content"][0]["audio"],
            str(self.root / "target.wav"),
        )
        self.assertEqual(row["messages"][1]["content"][0]["audio"], "target.wav")
        dataset_cls = DATASETS.get("AuKDataset")
        dataset = dataset_cls(manifest)
        item = dataset[0]
        self.assertEqual(item["ref_audio"].shape, (1, 0))
        self.assertEqual(len(item["messages"]), 1)
        self.assertTrue(
            item["messages"][0]["content"][0]["text"].endswith(auk.NO_PROMPT)
        )
        self.assertEqual(auk.split_messages(item["messages"])[0], item["messages"])
        processor = FakeProcessor()
        dataset.collator = AuKCollator(processor)
        engine = AudioEngine(
            self.accelerator,
            None,
            dataset,
            dataset,
            TrainConfig(num_workers=0),
            self.root,
        )
        batch = next(iter(engine.build_dataloader(dataset, train=False)))
        self.assertEqual(batch["audio_lengths"].tolist(), [9600])
        self.assertEqual(batch["ref_audio"].shape, (1, 1, 0))
        self.assertEqual(batch["tasks"], ["generate"])
        self.assertEqual(batch["ref_audio_lengths"].tolist(), [0])

    def make_model(self, hop=4, *, external_vae=False, **settings):
        flux = ModuleType("pkgaudio.models.auk.flux2_edit")
        flux.Flux2Edit = FakeFlux
        with patch.dict(sys.modules, {flux.__name__: flux}):
            return AuKModel(
                AuKModelConfig(
                    vae_hop_size=hop,
                    latent_dim=2,
                    sample_steps=2,
                    sample_guidance=1,
                    **settings,
                ),
                text_encoder=FakeTextEncoder(),
                processor=FakeProcessor(),
                vae=None if external_vae else FakeVAE(),
            )

    def test_auk_gradient_checkpointing_settings_reach_flux(self):
        default = self.make_model().transformer
        self.assertTrue(default.checkpoint_activations)
        self.assertEqual(default.checkpoint_every_n_layers, 4)
        overridden = self.make_model(
            gradient_checkpointing=False, checkpoint_every_n_layers=2
        ).transformer
        self.assertFalse(overridden.checkpoint_activations)
        self.assertEqual(overridden.checkpoint_every_n_layers, 2)

    def test_auk_lora_only_adapts_flux_with_activation_checkpointing(self):
        base = self.make_model()
        path = self.root / "auk_base.pt"
        torch.save(
            {
                "ema_model_state_dict": {
                    f"ema_model.{name}": value
                    for name, value in base.state_dict().items()
                    if not name.startswith(base.checkpoint_exclude_prefixes)
                },
            },
            path,
        )
        model = self.make_model(use_lora=True, lora_rank=1)
        model.initialize_lora(path)
        x, ref = torch.randn(1, 3, 2), torch.randn(1, 2, 2)
        expected = base.transformer(x, ref)
        output = model.transformer(x, ref)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        output.square().sum().backward()
        self.assertEqual(
            model.lora_adapter_keys(),
            {
                "transformer.projection.lora_down.weight",
                "transformer.projection.lora_up.weight",
            },
        )
        self.assertGreater(
            model.transformer.projection.lora_up.weight.grad.abs().sum().item(), 0
        )
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name in model.lora_adapter_keys())
            self.assertEqual(parameter.grad is not None, parameter.requires_grad)
        torch.testing.assert_close(model.text_encoder.anchor, base.text_encoder.anchor)
        torch.testing.assert_close(model.vae.bias, base.vae.bias)
        self.assertFalse(model.text_encoder.training)
        self.assertFalse(model.vae.training)

    def test_auk_lora_requires_external_vae_parameters_or_checkpoint_coverage(self):
        class ExternalVAE(FakeVAE):
            def __init__(self, config):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(()))

        path = self.root / "auk_base.pt"
        with (
            patch("pkgaudio.models.auk.vae.BigVGANFlowVAE", ExternalVAE),
            patch(
                "pkgaudio.models.auk.vae.load_file", return_value={"bias": torch.zeros(())}
            ),
            self.assertLogs("pkgaudio.models.auk.vae", level="WARNING") as logs,
        ):
            ordinary = self.make_model(external_vae=True)
            self.assertFalse(ordinary.vae.weight.requires_grad)
            state = ordinary.state_dict()
            state["vae.weight"] = torch.tensor(7.0)
            torch.save(
                {name: value for name, value in state.items() if name != "vae.weight"},
                path,
            )
            model = self.make_model(external_vae=True, use_lora=True)
            with self.assertRaisesRegex(RuntimeError, r"missing.*vae\.weight"):
                model.initialize_lora(path)

            torch.save(state, path)
            model.initialize_lora(path)
            torch.testing.assert_close(model.vae.weight, state["vae.weight"])
            full = {
                "lora": model.lora_checkpoint_metadata(),
                "save_full_state_dict": True,
                "model": model.state_dict(),
            }
            path.unlink()
            restored = self.make_model(external_vae=True, use_lora=True)
            restored.prepare_lora_checkpoint(full)
            restored.apply_lora_checkpoint(full)
            torch.testing.assert_close(restored.vae.weight, state["vae.weight"])
        self.assertIn("不足 ['weight']", logs.output[0])

    def test_auk_infer_contract_and_checkpoint_loading(self):
        self.assertIs(MODELS.get("AuKModel"), AuKModel)
        self.assertEqual(AuKModel.input_format, "messages")
        self.assertTrue(AuKModel.supports_fixed_time_validation)
        self.assertIs(AuKModel.inference_config_cls, AuKInferenceConfig)
        self.assertEqual(
            [f.name for f in fields(AuKInferenceConfig)],
            ["num_steps", "guidance_scale", "generation_seconds", "sway"],
        )
        for kwargs in (
            {"num_steps": 0},
            {"guidance_scale": -1},
            {"generation_seconds": 0},
            {"sway": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AuKInferenceConfig(**kwargs)
        with self.assertRaisesRegex(ValueError, "hop_size"):
            self.make_model(hop=8)
        model = self.make_model()
        self.assertIsInstance(model.build_collator(), AuKCollator)
        self.assertIn("vae.bias", model.state_dict())
        self.assertIn("text_encoder.anchor", model.state_dict())
        self.assertEqual(model.checkpoint_exclude_prefixes, ("vae.", "text_encoder."))
        dst = self.root / "weights.pt"
        weights = torch.tensor([2.0])
        torch.save(
            {
                "model": {"layer_weights": torch.zeros(1)},
                "ema": {"layer_weights": weights},
            },
            dst,
        )
        with patch.object(torch, "load", wraps=torch.load) as load:
            state, source = model.read_state(dst, use_ema=True)
            load.assert_called_once()
        self.assertEqual(source, "model + EMA")
        torch.testing.assert_close(state["layer_weights"], weights)
        torch.save(
            {
                "ema_model_state_dict": {
                    "ema_model.layer_weights": weights,
                    "step": torch.tensor(3),
                }
            },
            dst,
        )
        state, source = model.read_state(dst)
        self.assertEqual(source, "AuK EMA")
        self.assertEqual(list(state), ["layer_weights"])
        torch.testing.assert_close(state["layer_weights"], weights)

    def test_auk_seed_covers_reference_and_fixed_validation_latents(self):
        model = self.make_model().eval()
        ref_path = self.root / "ref.wav"
        ref = torch.zeros(1, 12)
        audio_io.save_wav(ref_path, ref, model.sample_rate)
        messages = make_messages(ref=ref_path)
        item = {"messages": messages}
        qwen = ModuleType("qwen_omni_utils")
        qwen.process_mm_info = lambda messages, use_audio_in_video: ([ref], None, None)
        with patch.dict(sys.modules, {qwen.__name__: qwen}):
            batch = model.build_collator()(
                [
                    {
                        "audio": torch.zeros(1, 9),
                        "ref_audio": ref,
                        "messages": messages,
                        "task": None,
                    }
                ]
            )
            rng_state = torch.random.get_rng_state()
            pred = model.predict(item, AuKInferenceConfig(), seed=17)
            loss = model.compute_fixed_time_losses(batch, [0.0, 0.5], seed=17)
            sample = model.generate_validation_samples(batch)["gen"]
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
            _ = torch.rand(10)
            torch.testing.assert_close(
                model.predict(item, AuKInferenceConfig(), seed=17), pred
            )
            self.assertFalse(
                torch.equal(model.predict(item, AuKInferenceConfig(), seed=18), pred)
            )
            torch.testing.assert_close(
                model.compute_fixed_time_losses(batch, [0.0, 0.5], seed=17), loss
            )
            torch.testing.assert_close(
                model.generate_validation_samples(batch)["gen"], sample
            )
        self.assertEqual(pred.shape, (1, 12))
        self.assertEqual(model.get_metric_weight(batch).item(), 2)
        model.train()
        self.assertFalse(model.text_encoder.training)
        self.assertFalse(model.vae.training)
        first, _ = model.encode_audio(batch["audio"], batch["audio_lengths"])
        second, _ = model.encode_audio(batch["audio"], batch["audio_lengths"])
        self.assertFalse(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
