import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from pkgaudio.models.denoiser import AudioDenoiser, AudioDenoiserConfig
from pkgaudio.models.spectrogram_unet import AudioSpectrogramUNetConfig
from pkgimage.models.denoiser import ImageDenoiser, ImageDenoiserConfig
from test_engine import config, fit, load_last
from trainframework.core.base_model import BaseModel
from trainframework.core.lora import LoRAConfig
from trainframework.diffusion.imf import ImprovedMeanFlowConfig
from trainframework.engine.base import BaseEngine
from trainframework.engine.inference import load_inference_weights
from trainframework.models.conv_field import ConvFieldConfig


def image_config(**kwargs):
    return ImageDenoiserConfig(
        backbone=ConvFieldConfig(hidden_channels=4, num_layers=1),
        **kwargs,
    )


class LoRATest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base.pt"

    def assert_adapter_gradients(self, model):
        keys = model.lora_adapter_keys()
        self.assertTrue(keys)
        for name, param in model.named_parameters():
            self.assertEqual(param.requires_grad, name in keys)
            if name in keys:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            else:
                self.assertIsNone(param.grad, name)

    def test_zero_residual_and_forward_mode_jvp_for_both_denoisers(self):
        for cls, settings, batch in [
            (
                ImageDenoiser,
                image_config,
                {"target": torch.randn(2, 3, 8, 8)},
            ),
            (
                AudioDenoiser,
                lambda **kwargs: AudioDenoiserConfig(
                    n_fft=32,
                    win_length=32,
                    hop_length=8,
                    backbone_type="AudioSpectrogramUNet",
                    backbone=AudioSpectrogramUNetConfig(
                        base_channels=4,
                        channel_multipliers=[1, 2],
                        num_res_blocks=1,
                    ),
                    **kwargs,
                ),
                {"target": torch.randn(2, 1, 96), "lengths": torch.tensor([96, 80])},
            ),
        ]:
            with self.subTest(model=cls.__name__):
                batch["source"] = torch.randn_like(batch["target"])
                flow = ImprovedMeanFlowConfig(fm_ratio=0.0)
                reference = cls(settings(flow=flow))
                with torch.no_grad():
                    for head in reference.backbone.heads:
                        head.weight.normal_(std=0.1)
                self.assertFalse(reference.lora_adapter_keys())
                self.assertTrue(all(p.requires_grad for p in reference.parameters()))
                torch.save(reference.state_dict(), self.base)
                model = cls(settings(flow=flow, use_lora=True, lora_rank=2))
                model.initialize_lora(self.base)
                self.assertEqual(model.backbone.stem.lora_down.kernel_size, (3, 3))
                torch.manual_seed(617)
                expected = reference(batch)["loss"]
                torch.manual_seed(617)
                loss = model(batch)["loss"]
                torch.testing.assert_close(loss, expected, atol=0, rtol=0)
                loss.backward()
                self.assert_adapter_gradients(model)
                self.assertGreater(
                    model.backbone.stem.lora_up.weight.grad.abs().sum().item(), 0
                )

    def test_rf_activation_checkpoint_recomputes_adapters(self):
        settings = dict(flow_type="rf", gradient_checkpointing=True)
        reference = ImageDenoiser(image_config(**settings))
        with torch.no_grad():
            reference.backbone.heads[0].weight.normal_(std=0.1)
        torch.save(reference.state_dict(), self.base)
        model = ImageDenoiser(image_config(**settings, use_lora=True))
        model.initialize_lora(self.base)
        batch = {"source": torch.randn(2, 3, 8, 8), "target": torch.randn(2, 3, 8, 8)}
        model(batch)["loss"].backward()
        self.assert_adapter_gradients(model)
        grad = model.backbone.blocks[0][0].lora_up.weight.grad
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_raw_and_ema_resume_and_inference_for_compact_and_full(self):
        base = ImageDenoiser(image_config(flow_type="rf"))
        torch.save(base.state_dict(), self.base)
        settings = image_config(flow_type="rf", use_lora=True, lora_rank=2)
        sample = {"source": torch.randn(3, 4, 4), "target": torch.randn(3, 4, 4)}
        for full in (False, True):
            with self.subTest(full=full):
                out = self.root / str(full)
                torch.manual_seed(88)
                first = ImageDenoiser(settings)
                first.initialize_lora(self.base)
                train = [sample] * 4
                fit(
                    out,
                    config(max_train_steps=1, save_full_state_dict=full),
                    model=first,
                    train=train,
                )
                checkpoint = load_last(out)
                keys = first.lora_adapter_keys()
                self.assertEqual(set(checkpoint["ema"]), keys)
                self.assertEqual(
                    set(checkpoint["model"]), set(first.state_dict()) if full else keys
                )
                self.assertEqual(
                    len(checkpoint["optimizer"]["param_groups"][0]["params"]), len(keys)
                )
                self.assertTrue(
                    any(
                        not torch.equal(
                            checkpoint["model"][name], checkpoint["ema"][name]
                        )
                        for name in keys
                    )
                )
                self.assertEqual(
                    checkpoint["lora"]["base"]["path"], str(self.base.resolve())
                )
                fresh = ImageDenoiser(settings)
                fresh.initialize_lora(self.base, out / "last.pt")
                for name in keys:
                    torch.testing.assert_close(
                        fresh.get_parameter(name), checkpoint["model"][name]
                    )
                torch.manual_seed(88)
                direct = ImageDenoiser(settings)
                direct.initialize_lora(self.base)
                direct_out = self.root / f"direct-{full}"
                whole_run = config(max_train_steps=2, save_full_state_dict=full)
                fit(direct_out, whole_run, model=direct, train=train)

                if full:
                    self.base.unlink()
                for use_ema in (False, True):
                    model = ImageDenoiser(settings)
                    load_inference_weights(
                        model,
                        SimpleNamespace(
                            checkpoint_path=out / "last.pt",
                            use_ema=use_ema,
                            lora_base_checkpoint=None,
                        ),
                    )
                    expected = checkpoint["ema"] if use_ema else checkpoint["model"]
                    for name in keys:
                        torch.testing.assert_close(
                            model.get_parameter(name), expected[name]
                        )
                    torch.testing.assert_close(
                        model.backbone.stem.base.weight, base.backbone.stem.weight
                    )
                resumed = ImageDenoiser(settings)
                fit(out, whole_run, model=resumed, train=train)
                expected, restored = load_last(direct_out), load_last(out)
                self.assertEqual(restored["step"], 2)
                for group in ("model", "ema"):
                    for name in keys:
                        torch.testing.assert_close(
                            expected[group][name],
                            restored[group][name],
                            rtol=0,
                            atol=0,
                        )
                torch.testing.assert_close(
                    resumed.backbone.stem.base.weight, base.backbone.stem.weight
                )
                if not full:
                    moved = self.root / "relocated.pt"
                    self.base.rename(moved)
                    args = SimpleNamespace(
                        checkpoint_path=out / "last.pt",
                        use_ema=True,
                        lora_base_checkpoint=None,
                    )
                    with self.assertRaisesRegex(
                        FileNotFoundError, "LoRA base checkpoint"
                    ):
                        load_inference_weights(ImageDenoiser(settings), args)
                    args.lora_base_checkpoint = moved
                    load_inference_weights(ImageDenoiser(settings), args)
                    args.lora_base_checkpoint = None
                    replacement = ImageDenoiser(image_config(flow_type="rf"))
                    torch.save(replacement.state_dict(), self.base)
                    with self.assertRaisesRegex(RuntimeError, "base weights differ"):
                        load_inference_weights(ImageDenoiser(settings), args)
                    torch.save(base.state_dict(), self.base)

    def test_adapter_initialization_rejects_wrong_keys_shapes_and_incomplete_base(self):
        torch.save(ImageDenoiser(image_config()).state_dict(), self.base)
        settings = image_config(use_lora=True, lora_rank=2)
        model = ImageDenoiser(settings)
        model.initialize_lora(self.base)
        state = {
            name: model.get_parameter(name).detach()
            for name in model.lora_adapter_keys()
        }
        adapter = self.root / "adapter.pt"
        key = sorted(state)[0]
        for invalid, message in [
            (
                {name: tensor for name, tensor in state.items() if name != key},
                "adapter keys mismatch",
            ),
            (state | {key: torch.zeros(1)}, "size mismatch"),
        ]:
            torch.save(invalid, adapter)
            with self.assertRaisesRegex(RuntimeError, message):
                ImageDenoiser(settings).initialize_lora(self.base, adapter)
        torch.save(state, adapter)
        ImageDenoiser(settings).initialize_lora(self.base, adapter)
        metadata = model.lora_checkpoint_metadata()
        compact = {"save_full_state_dict": False, "model": state}
        for invalid in (
            {"rank": metadata["rank"], "alpha": metadata["alpha"]},
            metadata | {"base": None},
            metadata | {"base": {}},
            metadata | {"base": metadata["base"] | {"fingerprint": ""}},
        ):
            with self.subTest(metadata=invalid):
                torch.save(compact | {"lora": invalid}, adapter)
                with self.assertRaisesRegex(ValueError, "recorded base weights"):
                    ImageDenoiser(settings).initialize_lora(self.base, adapter)
        metadata["base"] = metadata["base"] | {"fingerprint": "0" * 64}
        torch.save(compact | {"lora": metadata}, adapter)
        with self.assertRaisesRegex(RuntimeError, "base weights differ"):
            ImageDenoiser(settings).initialize_lora(self.base, adapter)
        torch.save({}, self.base)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            ImageDenoiser(settings).initialize_lora(self.base)

    def test_compiled_lora_resume_releases_loaded_model_and_ema_tensors(self):
        class TinyLoRA(BaseModel):
            supports_ema = True

            def __init__(self):
                super().__init__()
                self.config = LoRAConfig(use_lora=True, lora_rank=1)
                self.projection = nn.Linear(1, 1)

            def lora_target(self):
                return self

            def forward(self, batch):
                return {"loss": self.projection(batch).square().mean()}

        torch.save(TinyLoRA().state_dict(), self.base)
        train = list(torch.arange(8, dtype=torch.float32).reshape(8, 1))
        original_loop = BaseEngine._run_training_loop
        for full in (False, True):
            with self.subTest(full=full):
                model = TinyLoRA()
                model.initialize_lora(self.base)
                adapter_keys = model.lora_adapter_keys()
                model_keys = set(model.state_dict()) if full else adapter_keys
                compiled = torch.compile(model, backend="eager")
                out = self.root / str(full)
                engine = fit(
                    out,
                    config(max_train_steps=1, save_full_state_dict=full),
                    model=compiled,
                    train=train,
                )
                self.assertIs(engine.model, compiled)
                first = load_last(out)
                self.assertEqual(set(first["model"]), model_keys)
                self.assertEqual(set(first["ema"]), adapter_keys)

                refs = []

                def read_checkpoint(path):
                    checkpoint = load_last(path)
                    key = "projection.base.weight" if full else min(adapter_keys)
                    refs.append(weakref.ref(checkpoint["model"][key]))
                    refs.append(weakref.ref(checkpoint["ema"][min(adapter_keys)]))
                    return checkpoint

                def check_training_loop(engine, restored, *args):
                    self.assertEqual(len(refs), 2)
                    self.assertTrue(all(ref() is None for ref in refs))
                    restored_state = restored.state_dict()
                    for name in model_keys:
                        torch.testing.assert_close(restored_state[name], first["model"][name])
                    for name in adapter_keys:
                        torch.testing.assert_close(engine.ema.shadow[name], first["ema"][name])
                    return original_loop(engine, restored, *args)

                fresh = TinyLoRA()
                compiled = torch.compile(fresh, backend="eager")
                with (
                    patch(
                        "trainframework.engine.base.read_last_checkpoint", new=read_checkpoint
                    ),
                    patch.object(BaseEngine, "_run_training_loop", new=check_training_loop),
                ):
                    engine = fit(
                        out,
                        config(max_train_steps=2, save_full_state_dict=full),
                        model=compiled,
                        train=train,
                    )
                self.assertIs(engine.model, compiled)
                self.assertIs(compiled._orig_mod, fresh)
                resumed = load_last(out)
                self.assertEqual(resumed["step"], 2)
                self.assertEqual(set(resumed["model"]), model_keys)
                self.assertEqual(set(resumed["ema"]), adapter_keys)

        regional = TinyLoRA()
        regional.initialize_lora(self.base)
        regional.projection = torch.compile(regional.projection, backend="eager")
        with self.assertRaisesRegex(RuntimeError, "サブモジュール単位"):
            fit(self.root / "regional", config(max_train_steps=1), model=regional, train=train)
