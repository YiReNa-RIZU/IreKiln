import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from pkgaudio.collators.paired_audio import PairedAudioCollator
from pkgaudio.data.paired_audio import PairedAudioDataset, PairedAudioDatasetConfig
from pkgaudio.train import AudioTrainArgs
from pkgaudio.transforms.paired import (
    AudioDenoisePipeline,
    AudioDenoisePipelineConfig,
    PairedAudioCrop,
    RandomGain,
)
from pkgimage.transforms.paired import ImageDenoisePipeline, ImageDenoisePipelineConfig
from trainframework.data.base_dataset import BaseDataset
from trainframework.data.transforms import Compose, RandomApply
from trainframework.engine.train import parse_training_config


class TransformTests(unittest.TestCase):
    def test_dataset_composition(self):
        class Example(BaseDataset):
            def load_sample(self, index):
                return {"value": index}

        self.assertEqual(Example()[2], {"value": 2})

        def increment(sample):
            return {"value": sample["value"] + 1}

        transform = Compose(
            [
                RandomApply(increment, p=0),
                RandomApply(increment, p=1),
                lambda sample: sample["value"] * 3,
            ]
        )
        self.assertEqual(Example(transform)[2], 9)
        with self.assertRaises(ValueError):
            RandomApply(increment, p=-0.1)

    def test_audio_alignment_and_validation(self):
        sample = {
            "source": torch.arange(1.0, 21)[None],
            "target": torch.arange(1.0, 21)[None] * 2,
            "id": "pair",
        }
        config = AudioDenoisePipelineConfig(segment_seconds=0.5, gain_db_range=6)
        dataset_config = PairedAudioDatasetConfig(sample_rate=10)
        pipeline = AudioDenoisePipeline(config, True, dataset_config)
        train = pipeline(sample)
        self.assertEqual(train["id"], "pair")
        torch.testing.assert_close(train["target"], train["source"] * 2)
        self.assertEqual(train["source"].shape, (1, 5))
        rng = torch.get_rng_state()
        validation = AudioDenoisePipeline(config, False, dataset_config)(sample)
        torch.testing.assert_close(validation["source"], sample["source"][:, :5])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(PairedAudioCrop(0, 10, random_start=True)(sample), sample)
        self.assertIs(PairedAudioCrop(3, 10, random_start=True)(sample), sample)
        with self.assertRaises(ValueError):
            PairedAudioCrop(0.01, 10, random_start=True)
        with self.assertRaises(ValueError):
            RandomGain(-1)
        batch = PairedAudioCollator()([train, sample])
        self.assertEqual(batch["lengths"].tolist(), [5, 20])
        self.assertEqual(batch["source"].shape, (2, 1, 20))
        with self.assertRaises(ValueError):
            PairedAudioCollator()([dict(sample, target=train["target"])])

    def test_manifest_budget_and_pair_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "samples.jsonl"
            manifest.write_text(
                (json.dumps(dict(source="a", target="b", duration=3)) + "\n") * 3
            )
            config = PairedAudioDatasetConfig(
                sample_rate=10, max_batch_seconds=1, max_length_offset_samples=1
            )
            pipeline = AudioDenoisePipeline(
                AudioDenoisePipelineConfig(0.54), True, config
            )
            dataset = PairedAudioDataset(manifest, config, pipeline)
            rng = torch.get_rng_state()
            self.assertEqual(
                dataset.build_batch_sampler(None, 42).batches, [[0, 1], [2]]
            )
            self.assertEqual(RandomApply(pipeline, 0.5).estimate_length(3), 3)
            self.assertEqual(RandomApply(pipeline, 1).estimate_length(3), 0.5)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            with patch(
                "pkgaudio.data.paired_audio.load_mono",
                side_effect=[torch.ones(1, n) for n in [8, 7, 8, 6]],
            ):
                raw = dataset.load_sample(0)
                self.assertEqual(raw["source"].shape, (1, 7))
                with self.assertRaises(ValueError):
                    dataset[1]

    def test_image_mask_flip_and_center_crop(self):
        image = torch.arange(12.0).reshape(1, 3, 4).expand(3, -1, -1)
        sample = {"source": image, "target": image + 1, "id": 7}
        config = ImageDenoisePipelineConfig(4, 5, 1)
        train = ImageDenoisePipeline(config, True, None)(sample)
        self.assertEqual(train["id"], 7)
        self.assertFalse(train["mask"][:, :, 0].any())
        self.assertFalse(train["mask"][:, -1].any())
        self.assertEqual(train["mask"].sum().item(), 12)
        torch.testing.assert_close(train["source"][:, :3, 1:], image.flip(-1))
        torch.testing.assert_close(train["target"], train["source"] + 1)
        validation = ImageDenoisePipeline(
            ImageDenoisePipelineConfig(1, 2, 1), False, None
        )
        rng = torch.get_rng_state()
        torch.testing.assert_close(validation(sample)["source"], image[:, 1:2, 1:3])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_transform_selector_and_resume(self):
        args = ["--exp_config", "configs/audio/exp/rf_denoise.yaml"]
        parsed = parse_training_config(
            AudioTrainArgs, args + ["--transform.segment_seconds", "2"]
        )
        self.assertIs(parsed.component_classes["transform"], AudioDenoisePipeline)
        self.assertIs(parsed.groups["dataset"].transform, parsed.groups["transform"])
        self.assertEqual(parsed.groups["transform"].segment_seconds, 2)
        changed = parse_training_config(
            AudioTrainArgs, args + ["--segment_seconds", "3"]
        )
        with self.assertRaisesRegex(ValueError, "transform.segment_seconds"):
            parsed.validate_resume_config(changed)
