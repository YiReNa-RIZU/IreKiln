import unittest
from unittest.mock import patch

import torch

from pkgaudio.models.denoiser import AudioDenoiser, AudioDenoiserConfig
from pkgimage.models.denoiser import ImageDenoiser, ImageDenoiserConfig
from trainframework import BACKBONES, FLOWS
from trainframework.diffusion import RectifiedFlow
from trainframework.diffusion.imf import ImprovedMeanFlowConfig
from trainframework.losses import masked_l1, masked_mean, masked_mse
from trainframework.models import conv_field
from trainframework.models.conv_field import ConvField, ConvFieldConfig


class FlowTest(unittest.TestCase):
    def test_elementwise_mask_and_empty_batch_mask(self):
        x = torch.tensor([[[1.0, 100.0], [-3.0, 200.0]]], requires_grad=True)
        mask = torch.tensor([[[True, False]]])
        target = torch.zeros_like(x)
        self.assertEqual(masked_mean(x, mask).item(), -1)
        self.assertEqual(masked_mse(x, target, mask).item(), 5)
        self.assertEqual(masked_l1(x, target, mask).item(), 2)
        empty = masked_mse(x, target, torch.zeros_like(mask))
        self.assertEqual(empty.item(), 0)
        empty.backward()
        self.assertTrue(torch.equal(x.grad, target))

    def test_rf_fixed_noise_velocity_and_sampling_direction(self):
        flow = RectifiedFlow()
        x = torch.tensor([[1.0, 3.0]])
        eps = torch.tensor([[3.0, -1.0]])

        def zero(z, t):
            torch.testing.assert_close(z, torch.tensor([[1.5, 2.0]]))
            return torch.zeros_like(z)

        out = flow.compute_loss(zero, x, t=0.25, noise=eps, training=False)
        self.assertEqual(out["loss"].item(), 10)
        net = lambda z, t: eps - x
        torch.testing.assert_close(flow.sample(net, eps, num_steps=4), x)
        with self.assertRaisesRegex(ValueError, "num_steps"):
            flow.sample(net, eps, num_steps=0)

    def test_denoisers_train_and_sample_with_both_objectives(self):
        torch.manual_seed(43)
        for cls, config, batch in [
            (
                AudioDenoiser,
                AudioDenoiserConfig,
                {"target": torch.randn(2, 1, 720), "lengths": torch.tensor([720, 510])},
            ),
            (
                ImageDenoiser,
                ImageDenoiserConfig,
                {
                    "target": torch.randn(2, 3, 8, 8),
                    "mask": torch.ones(2, 1, 8, 8, dtype=torch.bool),
                },
            ),
        ]:
            batch["source"] = torch.randn_like(batch["target"])
            for flow in ("rf", "imf"):
                with self.subTest(model=cls.__name__, flow=flow):
                    settings = (
                        ImprovedMeanFlowConfig(fm_ratio=0.0) if flow == "imf" else None
                    )
                    model = cls(
                        config(
                            flow_type=flow,
                            flow=settings,
                            backbone=ConvFieldConfig(hidden_channels=4, num_layers=1),
                        )
                    )
                    self.assertIs(type(model.flow), FLOWS.get(flow))
                    loss = model(batch)["loss"]
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for param in model.parameters():
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(torch.isfinite(param.grad).all())
                    cond = model.prepare_flow_inputs(batch)[1]
                    sample = model.generate(cond, torch.randn_like(cond), num_steps=1)
                    self.assertEqual(cond.shape, sample.shape)
                    self.assertTrue(torch.isfinite(sample).all())
                    if flow == "imf":
                        with self.assertRaisesRegex(ValueError, "validation_timesteps"):
                            model.compute_fixed_time_losses(batch, [0.5], seed=3)
                    else:
                        a = model.compute_fixed_time_losses(batch, [0.5], seed=3)
                        b = model.compute_fixed_time_losses(batch, [0.5], seed=3)
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_rf_gradient_checkpointing_matches_loss_and_gradients(self):
        torch.manual_seed(43)
        for model_cls, config_cls, shape, extra_fields in [
            (
                AudioDenoiser,
                AudioDenoiserConfig,
                (2, 1, 720),
                {"lengths": torch.tensor([720, 510])},
            ),
            (
                ImageDenoiser,
                ImageDenoiserConfig,
                (2, 3, 8, 8),
                {"mask": torch.ones(2, 1, 8, 8, dtype=torch.bool)},
            ),
        ]:
            with self.subTest(model=model_cls.__name__):
                batch = {
                    "source": torch.randn(shape),
                    "target": torch.randn(shape),
                    **extra_fields,
                }
                settings = {
                    "flow_type": "rf",
                    "backbone": ConvFieldConfig(hidden_channels=4, num_layers=2),
                }
                reference = model_cls(config_cls(**settings))
                with torch.no_grad():
                    reference.backbone.heads[0].weight.normal_(std=0.1)
                model = model_cls(config_cls(**settings, gradient_checkpointing=True))
                model.load_state_dict(reference.state_dict(), strict=True)

                with patch.object(
                    conv_field, "checkpoint", wraps=conv_field.checkpoint
                ) as checkpoint:
                    torch.manual_seed(71)
                    expected_loss = reference(batch)["loss"]
                    expected_loss.backward()
                    checkpoint.assert_not_called()

                    torch.manual_seed(71)
                    loss = model(batch)["loss"]
                    self.assertEqual(checkpoint.call_count, len(model.backbone.blocks))
                    self.assertTrue(
                        all(
                            call.kwargs == {"use_reentrant": False}
                            for call in checkpoint.call_args_list
                        )
                    )
                    loss.backward()
                    torch.testing.assert_close(loss, expected_loss, atol=0, rtol=0)
                    self.assertGreater(
                        reference.backbone.blocks[0][0].weight.grad.abs().sum().item(),
                        0,
                    )
                    for name, parameter in model.named_parameters():
                        torch.testing.assert_close(
                            parameter.grad,
                            reference.get_parameter(name).grad,
                            atol=0,
                            rtol=0,
                        )

                    checkpoint.reset_mock()
                    model.eval()(batch)
                    with torch.no_grad():
                        model.train()(batch)
                    checkpoint.assert_not_called()

    def test_gradient_checkpointing_requires_supported_backbone(self):
        class NoCheckpointField(ConvField):
            enable_gradient_checkpointing = None

        with patch.dict(BACKBONES._items):
            BACKBONES.register()(NoCheckpointField)
            settings = {"backbone_type": "NoCheckpointField", "flow_type": "rf"}
            self.assertIsInstance(
                ImageDenoiser(ImageDenoiserConfig(**settings)).backbone,
                NoCheckpointField,
            )
            with self.assertRaisesRegex(
                ValueError, r"NoCheckpointField.*model\.gradient_checkpointing: false"
            ):
                ImageDenoiserConfig(**settings, gradient_checkpointing=True)

    def test_jvp_capability_is_checked_before_building(self):
        class CustomField(ConvField):
            supports_jvp = False

        with patch.dict(BACKBONES._items):
            BACKBONES.register()(CustomField)
            model = ImageDenoiser(
                ImageDenoiserConfig(backbone_type="CustomField", flow_type="rf")
            )
            self.assertIsInstance(model.backbone, CustomField)
            with self.assertRaisesRegex(ValueError, "JVP"):
                ImageDenoiser(
                    ImageDenoiserConfig(backbone_type="CustomField", flow_type="imf")
                )
