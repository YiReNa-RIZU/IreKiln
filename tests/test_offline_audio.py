import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from pkgaudio.data.directory_paired_audio import (
    DirectoryPairedAudioDataset,
    DirectoryPairedAudioDatasetConfig,
)
from pkgaudio.infer import AudioInferenceArgs
from pkgaudio.io import save_wav
from pkgaudio.models.denoiser import AudioDenoiser, AudioDenoiserConfig
from pkgaudio.models.spectrogram_unet import (
    AudioSpectrogramUNet,
    AudioSpectrogramUNetConfig,
)
from pkgaudio.train import AudioTrainArgs
from pkgaudio.transforms.paired import AudioDenoisePipeline, AudioDenoisePipelineConfig
from trainframework.engine.inference import parse_inference_config
from trainframework.engine.train import parse_training_config

EXPERIMENT = (
    Path(__file__).resolve().parents[1] / "configs/audio/exp/imf_se_offline.yaml"
)


class OfflineAudioTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_wave(self, name, amplitude, num_samples=1600):
        save_wav(self.root / name, torch.full((1, num_samples), amplitude), 16000)

    def test_pairing_direction_order_and_custom_keywords(self):
        for prefix in ("b", "a"):
            self.write_wave(f"{prefix}_degraded_00.wav", 0.1)
            self.write_wave(f"{prefix}_clean_00.wav", 0.2)
        self.write_wave("unrelated.wav", 0.5)
        (self.root / "subfolder").mkdir()
        (self.root / "subfolder/ignored_degraded_00.wav").touch()
        config = DirectoryPairedAudioDatasetConfig(
            sample_rate=16000, input_keyword="_degraded_", gt_keyword="_clean_"
        )
        dataset = DirectoryPairedAudioDataset(self.root, config)
        self.assertEqual(
            [pair[0].name for pair in dataset.audio_pairs],
            ["a_degraded_00.wav", "b_degraded_00.wav"],
        )
        batch = dataset.collator([dataset[0], dataset[1]])
        torch.testing.assert_close(
            batch["source"], torch.full((2, 1, 1600), 0.1), atol=1e-4, rtol=0
        )
        torch.testing.assert_close(
            batch["target"], torch.full((2, 1, 1600), 0.2), atol=1e-4, rtol=0
        )
        self.assertEqual(batch["lengths"].tolist(), [1600, 1600])

    def test_invalid_marker_and_pairing_errors(self):
        for input_keyword, gt_keyword in [
            ("_gt_", "_gt_"),
            ("", "_gt_"),
            ("/", "_gt_"),
            ("clean", "unclean"),
        ]:
            with (
                self.subTest(input_keyword=input_keyword, gt_keyword=gt_keyword),
                self.assertRaises(ValueError),
            ):
                DirectoryPairedAudioDatasetConfig(
                    input_keyword=input_keyword, gt_keyword=gt_keyword
                )
        with self.assertRaisesRegex(ValueError, "見つかりません"):
            DirectoryPairedAudioDataset(self.root)
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            directory = Path(folder)
            for names, pattern in [
                (["a_input_bc.wav", "ab_gt_c.wav"], "対応する WAV"),
                (["a_input_01_gt_02.wav"], "曖昧"),
                (["a_input_01_input_02.wav"], "曖昧"),
                (["a_input_01.WAV", "a_input_01.wav", "a_gt_01.wav"], "重複"),
            ]:
                for name in names:
                    (directory / name).touch()
                with (
                    self.subTest(names=names),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    DirectoryPairedAudioDataset(directory)
                for name in names:
                    (directory / name).unlink()

    def test_duration_estimate_and_directory_fingerprint(self):
        for i in range(2):
            self.write_wave(f"pair_input_{i}.wav", 0.1, 2400)
            self.write_wave(f"pair_gt_{i}.wav", 0.2, 2400)
        config = DirectoryPairedAudioDatasetConfig(
            sample_rate=16000, max_batch_seconds=0.2
        )
        transform = AudioDenoisePipeline(
            AudioDenoisePipelineConfig(segment_seconds=0.1), False, config
        )
        dataset = DirectoryPairedAudioDataset(self.root, config, transform)
        self.assertEqual(dataset.durations_seconds, [0.15, 0.15])
        self.assertEqual(list(dataset.build_batch_sampler(None, 42)), [[0, 1]])
        self.assertEqual(dataset[0]["source"].shape[-1], 1600)
        digest = dataset.compute_source_hash()
        self.assertEqual(
            DirectoryPairedAudioDataset(self.root, config).compute_source_hash(), digest
        )
        self.write_wave("unrelated.wav", 0.3)
        self.assertEqual(dataset.compute_source_hash(), digest)
        path = self.root / "pair_input_0.wav"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertNotEqual(dataset.compute_source_hash(), digest)

    def test_experiment_config_and_inference_snapshot(self):
        argv = [
            "--exp_config",
            str(EXPERIMENT),
            "--train_dir",
            str(self.root),
            "--dataset.gt_keyword",
            "_clean_",
        ]
        parsed = parse_training_config(AudioTrainArgs, argv)
        script_args = parsed.groups["script"]
        dataset_cls = parsed.component_classes["dataset"]
        self.assertIs(dataset_cls, DirectoryPairedAudioDataset)
        self.assertEqual(
            script_args.get_dataset_paths(dataset_cls), (str(self.root), None)
        )
        self.assertEqual(parsed.groups["dataset"].gt_keyword, "_clean_")
        self.assertIs(parsed.component_classes["backbone"], AudioSpectrogramUNet)
        self.assertEqual(parsed.groups["train"].optimizer, "adam")
        self.assertFalse(parsed.groups["model"].gradient_checkpointing)
        self.assertEqual(parsed.groups["model"].flow_type, "imf")
        parsed.save(self.root)
        snapshot = str(self.root / "resolved_config.yaml")
        inferred = parse_inference_config(
            AudioInferenceArgs,
            [
                "--exp_config",
                snapshot,
                "--checkpoint_path",
                "last.pt",
                "--input",
                "in",
                "--inference_output_dir",
                "out",
            ],
        )
        self.assertEqual(inferred.groups["model"], parsed.groups["model"])
        self.assertEqual(inferred.groups["infer"].sample_rate, 16000)
        changed = parse_training_config(
            AudioTrainArgs, argv + ["--train_dir", str(self.root / "other")]
        )
        with self.assertRaisesRegex(ValueError, r"script\.train_dir"):
            changed.validate_resume_config(parsed)

    def test_unet_supports_real_imf_loss_backward_and_inference(self):
        torch.manual_seed(20)
        config = AudioDenoiserConfig(
            flow_type="imf",
            backbone_type="AudioSpectrogramUNet",
            backbone=AudioSpectrogramUNetConfig(
                base_channels=4, channel_multipliers=[1, 2, 2], num_res_blocks=1
            ),
            n_fft=64,
            win_length=64,
            hop_length=16,
            stft_normalized=False,
            normalize_by_source_peak=True,
            spec_factor=0.15,
            spec_abs_exponent=0.5,
        )
        model = AudioDenoiser(config)
        with torch.no_grad():
            for head in model.backbone.heads:
                head.weight.normal_(std=0.02)
        source = torch.rand(2, 1, 191) * 0.3
        source[1, :, 150:] = 0
        batch = {
            "source": source,
            "target": source * 0.4,
            "lengths": torch.tensor([191, 150]),
        }
        loss = model(batch)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(model.backbone.stem.weight.grad.abs().sum().item(), 0)
        out = model.eval().enhance(source[0], sample_rate=16000, seed=27, num_steps=1)
        self.assertEqual(out.shape, source[0].shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_spectral_roundtrip_and_source_scale_recovery(self):
        model = AudioDenoiser(
            AudioDenoiserConfig(
                n_fft=510,
                win_length=510,
                hop_length=128,
                stft_normalized=False,
                normalize_by_source_peak=True,
                spec_factor=0.15,
                spec_abs_exponent=0.5,
            )
        ).eval()
        source = torch.rand(1, 777) * 0.08
        for waveform in (source, torch.zeros_like(source)):
            with patch.object(
                model, "generate", side_effect=lambda condition, *args: condition
            ):
                enhanced = model.enhance(waveform, sample_rate=16000)
            torch.testing.assert_close(enhanced, waveform, atol=1e-6, rtol=1e-4)
