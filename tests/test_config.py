import os
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from pkgaudio import infer as audio_infer
from pkgaudio import train as audio_train
from pkgimage import infer as image_infer
from pkgimage import train as image_train
from trainframework.core.config import ConfigParser
from trainframework.engine.base import TrainConfig
from trainframework.engine.ema import EMA_CUDA_INDEX
from trainframework.engine.inference import parse_inference_config
from trainframework.engine.train import parse_training_config
from trainframework.engine.zero import build_deepspeed_plugin

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Data:
    dropout: float = 0.1
    max_length: int = 100


@dataclass
class Loss:
    weight: float = 1.0


@dataclass
class Model:
    dropout: float = 0.2
    max_length: int = 4096
    weight: float = 2.0
    loss: Loss = field(default_factory=Loss, metadata={"group": Loss})


class ConfigTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def yaml(self, text, name="config.yaml"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def parse(self, *argv):
        return ConfigParser(
            {"train": TrainConfig, "dataset": Data, "model": Model}, argv
        )

    def test_zero_stage_config_and_resume(self):
        baseline = self.parse("--exp_config", self.yaml("train: {batch_size: 4}"))
        self.assertEqual(baseline.groups["train"].zero_stage, 0)
        enabled = self.parse("--zero_stage", "2")
        enabled.save(self.root)
        restored = self.parse("--exp_config", str(self.root / "resolved_config.yaml"))
        self.assertEqual(restored.groups["train"].zero_stage, 2)
        with self.assertRaisesRegex(ValueError, "train.zero_stage"):
            enabled.validate_resume_config(baseline)
        for stage in (-1, 3, 1.5, True):
            with (
                self.subTest(stage=stage),
                self.assertRaisesRegex(ValueError, "zero_stage"),
            ):
                TrainConfig(zero_stage=stage)
        with self.assertRaisesRegex(ValueError, "adamw8bit"):
            TrainConfig(zero_stage=1, optimizer="adamw8bit")

    def test_zero_plugin_requirements_and_settings_without_deepspeed(self):
        self.assertIsNone(build_deepspeed_plugin(TrainConfig()))
        train = TrainConfig(
            zero_stage=2, batch_size=5, gradient_accumulation_steps=3, max_grad_norm=0
        )
        with (
            patch.dict(os.environ, {"WORLD_SIZE": "2"}, clear=True),
            patch("torch.cuda.is_available", return_value=True) as cuda,
            patch("torch.cuda.device_count", return_value=2) as devices,
            patch(
                "torch.cuda.get_device_capability", return_value=(8, 0)
            ) as capability,
            patch("torch.version.hip", None),
            patch("accelerate.utils.is_deepspeed_available", return_value=False) as ds,
        ):
            with (
                patch.dict(os.environ, {"ACCELERATE_MIXED_PRECISION": "fp16"}),
                self.assertRaisesRegex(ValueError, "fp16"),
            ):
                build_deepspeed_plugin(train)
            cuda.return_value = False
            with self.assertRaisesRegex(RuntimeError, "CPU"):
                build_deepspeed_plugin(train)
            cuda.return_value = True
            with (
                patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}),
                self.assertRaisesRegex(RuntimeError, "CPU"),
            ):
                build_deepspeed_plugin(train)
            with (
                patch.dict(os.environ, {"WORLD_SIZE": "1"}),
                self.assertRaisesRegex(RuntimeError, "--ema_on_cpu true"),
            ):
                build_deepspeed_plugin(train)
            devices.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                build_deepspeed_plugin(train)
            devices.return_value = 2
            with (
                patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"}),
                self.assertRaisesRegex(RuntimeError, "単一ノード"),
            ):
                build_deepspeed_plugin(train)
            with self.assertRaisesRegex(ImportError, "DeepSpeed"):
                build_deepspeed_plugin(train)
            ds.return_value = True
            capability.return_value = (7, 0)
            with (
                patch.dict(os.environ, {"ACCELERATE_MIXED_PRECISION": "bf16"}),
                self.assertRaisesRegex(ValueError, "MIXED_PRECISION=no"),
            ):
                build_deepspeed_plugin(train)
            capability.return_value = (8, 0)
            for precision in ("no", "bf16"):
                with (
                    self.subTest(precision=precision),
                    patch.dict(os.environ, {"ACCELERATE_MIXED_PRECISION": precision}),
                ):
                    settings = build_deepspeed_plugin(train).deepspeed_config
                    self.assertEqual(settings["train_micro_batch_size_per_gpu"], 5)
                    self.assertEqual(settings["gradient_accumulation_steps"], 3)
                    self.assertEqual(settings["gradient_clipping"], 0)
                    self.assertFalse(settings["fp16"]["enabled"])
                    self.assertFalse(settings["bf16"]["enabled"])
                    self.assertEqual(
                        settings["torch_autocast"]["enabled"], precision == "bf16"
                    )
                    self.assertEqual(
                        settings["torch_autocast"]["lower_precision_safe_modules"], []
                    )
                    self.assertEqual(settings["zero_optimization"]["stage"], 2)
                    self.assertFalse(settings["zero_optimization"]["overlap_comm"])

    def test_same_names_are_independent_in_yaml_cli_and_snapshot(self):
        path = self.yaml(
            "dataset: {dropout: 0.3, max_length: 10}\nmodel: {dropout: 0.6}\nloss: {weight: 4}\n"
        )
        parsed = self.parse(
            "--exp_config", path, "--model.max-length=256", "--dataset.dropout", "0.4"
        )
        data, model = parsed.groups["dataset"], parsed.groups["model"]
        self.assertEqual(
            (data.dropout, model.dropout, data.max_length, model.max_length),
            (0.4, 0.6, 10, 256),
        )
        self.assertIs(model.loss, parsed.groups["loss"])
        self.assertEqual((model.weight, model.loss.weight), (2.0, 4.0))
        self.assertNotIn("loss", parsed.to_dict()["model"])
        parsed.save(self.root)
        loaded = self.parse("--exp_config", str(self.root / "resolved_config.yaml"))
        self.assertEqual(parsed.to_dict(), loaded.to_dict())
        parsed.validate_resume_config(loaded)

    def test_ambiguous_keys_show_both_owners(self):
        for args in [("--dropout=0.1",), ("--exp_config", self.yaml("dropout: 0.1"))]:
            with (
                self.subTest(args=args),
                self.assertRaisesRegex(ValueError, "dataset.dropout.*model.dropout"),
            ):
                self.parse(*args)
        with self.assertRaisesRegex(ValueError, "model.weight.*loss.weight"):
            self.parse("--weight", "2")

    def test_nested_parents_later_roots_and_cli_override_each_other(self):
        self.yaml("batch_size: 1\nseed: 7\n", "a.yaml")
        self.yaml("train: {batch_size: 2, seed: 8}", "b.yaml")
        self.yaml("_base_: [../a.yaml, ../b.yaml]\nbatch_size: 3", "sub/c.yaml")
        child = self.yaml(
            '_base_: sub/c.yaml\ntrain: {validation_batch_size: "${batch_size}"}\nmodel.max_length: ${train.batch_size}'
        )
        overlay = self.yaml("train: {batch_size: 4}", "overlay.yaml")
        args = ["--exp_config", child]
        train = self.parse(*args).groups["train"]
        self.assertEqual((train.batch_size, train.seed), (3, 8))
        args.extend(["--exp_config", overlay])
        self.assertEqual(self.parse(*args).groups["train"].batch_size, 4)
        parsed = self.parse(
            *args,
            "--batch_size=5",
            "--no_use_ema",
            "--lr",
            "3e-5",
            "--epochs",
            "10",
            "--validation_timesteps",
            "0.9",
            "0.5",
            "0.1",
        )
        train, model = parsed.groups["train"], parsed.groups["model"]
        self.assertEqual(
            (train.batch_size, train.validation_batch_size, model.max_length), (5, 5, 5)
        )
        self.assertEqual(
            (train.learning_rate, train.num_train_epochs, train.use_ema),
            (3e-5, 10, False),
        )
        self.assertEqual(train.validation_timesteps, [0.9, 0.5, 0.1])

    def test_invalid_sources_are_rejected(self):
        for text, error, match in [
            (
                "batch_size: 1\ntrain: {batch_size: 3}",
                ValueError,
                "duplicate.*train.batch_size",
            ),
            ("train: {batch_siz: 3}", KeyError, "unknown.*batch_siz"),
            ("_base_: config.yaml", ValueError, "Circular"),
            ("seed: null", ValueError, "cannot be null"),
            ("seed: [1]", ValueError, "scalar"),
            ("validation_timesteps: 0.5", ValueError, "list"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(error, match):
                self.parse("--exp_config", self.yaml(text))

    def test_experiment_roundtrips_through_resume_and_inference(self):
        for name, train_args_cls, inference_args_cls in [
            ("audio", audio_train.AudioTrainArgs, audio_infer.AudioInferenceArgs),
            ("image", image_train.ImageTrainArgs, image_infer.ImageInferenceArgs),
        ]:
            experiments = sorted((ROOT / "configs" / name / "exp").glob("*.yaml"))
            self.assertTrue(experiments)
            for path in experiments:
                with self.subTest(path=path):
                    args = [
                        "--exp_config",
                        str(path),
                        "--train.seed",
                        "13",
                        "--no_use_ema",
                    ]
                    parsed = parse_training_config(train_args_cls, args)
                    parsed.save(self.root)
                    saved = ["--exp_config", str(self.root / "resolved_config.yaml")]
                    loaded = parse_training_config(
                        train_args_cls, saved + ["--max_train_steps", "42"]
                    )
                    loaded.validate_resume_config(parsed)
                    with self.assertRaisesRegex(ValueError, "train.seed"):
                        parse_training_config(
                            train_args_cls, saved + ["--seed", "14"]
                        ).validate_resume_config(parsed)
                    inferred = parse_inference_config(
                        inference_args_cls,
                        saved
                        + [
                            "--checkpoint_path",
                            "x",
                            "--input",
                            "y",
                            "--inference_output_dir",
                            "z",
                            "--infer.num_steps",
                            "2",
                        ],
                    )
                    script, model = inferred.groups["script"], inferred.groups["model"]
                    self.assertEqual(model, parsed.groups["model"])
                    self.assertEqual(
                        (
                            script.seed,
                            script.use_ema,
                            inferred.groups["infer"].num_steps,
                        ),
                        (13, False, 2),
                    )

    def test_launcher_uses_inherited_config_overlay_and_cli(self):
        self.yaml("train: {use_ema: false}", "parent.yaml")
        exp = self.yaml("_base_: parent.yaml")
        overlay = self.yaml("train: {use_ema: true, ema_on_cpu: true}", "overlay.yaml")
        env_file = self.root / "env.sh"
        env_file.write_text(
            'accelerate() { printf "%s\\n" "$CUDA_VISIBLE_DEVICES" '
            f'"${{{EMA_CUDA_INDEX}-}}" "${{ACCELERATE_TORCH_DEVICE-}}" '
            '"$ACCELERATE_USE_CPU" "$@"; }\n'
        )
        env = os.environ | {
            "ENV_FILE": str(env_file),
            "PYTHONPATH": str(ROOT / "src"),
            "CUDA_VISIBLE_DEVICES": "9,6,7,4",
            "NUM_GPUS": "4",
            "MIXED_PRECISION": "bf16",
            "EXP2": overlay,
            "ACCELERATE_USE_CPU": "true",
            "ACCELERATE_TORCH_DEVICE": "cuda:1",
            EMA_CUDA_INDEX: "99",
        }
        for overrides, devices, workers, ema_index in (
            (["--ema_on_cpu=false"], "6,7,4,9", "3", "3"),
            ([], "9,6,7,4", "4", ""),
            (["--ema_on_cpu=false", "--use_ema=false"], "9,6,7,4", "4", ""),
        ):
            with self.subTest(overrides=overrides):
                result = subprocess.run(
                    ["bash", "scripts/train.sh", "audio", exp, *overrides],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.splitlines(),
                    [
                        devices,
                        ema_index,
                        "",
                        "false",
                        "launch",
                        "--num_processes",
                        workers,
                        "--num_machines",
                        "1",
                        "--multi_gpu",
                        "--gpu_ids",
                        "all",
                        "--mixed_precision",
                        "bf16",
                        "-m",
                        "pkgaudio.train",
                        "--exp_config",
                        exp,
                        "--exp_config",
                        overlay,
                        *overrides,
                    ],
                )

    def test_lora_settings_and_cpu_ema_survive_snapshot(self):
        baseline = parse_training_config(audio_train.AudioTrainArgs, [])
        self.assertFalse(baseline.groups["model"].use_lora)
        self.assertTrue(baseline.groups["train"].use_ema)
        self.assertFalse(baseline.groups["train"].ema_on_cpu)
        legacy = self.yaml("train: {ema_device: cpu}", "legacy.yaml")
        self.assertTrue(
            parse_training_config(audio_train.AudioTrainArgs, ["--exp_config", legacy])
            .groups["train"]
            .ema_on_cpu
        )
        legacy_indexed = self.yaml("train: {ema_device: 'cpu:0'}", "legacy-indexed.yaml")
        self.assertTrue(
            parse_training_config(
                audio_train.AudioTrainArgs, ["--exp_config", legacy_indexed]
            ).groups["train"].ema_on_cpu
        )
        self.assertFalse(
            parse_training_config(
                audio_train.AudioTrainArgs,
                [
                    "--exp_config",
                    legacy,
                    "--ema_on_cpu=false",
                ],
            )
            .groups["train"]
            .ema_on_cpu
        )
        parsed = parse_training_config(
            audio_train.AudioTrainArgs,
            [
                "--use_lora",
                "--lora_rank",
                "3",
                "--lora_alpha",
                "6",
                "--ema_on_cpu",
                "true",
                "--init_checkpoint",
                "base.pt",
                "--init_adapter",
                "adapter.pt",
            ],
        )
        parsed.save(self.root)
        saved = ["--exp_config", str(self.root / "resolved_config.yaml")]
        restored = parse_training_config(audio_train.AudioTrainArgs, saved)
        self.assertEqual(restored.to_dict(), parsed.to_dict())
        inferred = parse_inference_config(
            audio_infer.AudioInferenceArgs,
            saved
            + [
                "--checkpoint_path",
                "x",
                "--input",
                "y",
                "--inference_output_dir",
                "z",
            ],
        )
        self.assertEqual(inferred.groups["model"], parsed.groups["model"])
        with self.assertRaisesRegex(ValueError, "model.lora_alpha"):
            parse_training_config(
                audio_train.AudioTrainArgs, saved + ["--lora_alpha", "7"]
            ).validate_resume_config(parsed)

    def test_gradient_checkpointing_config_and_inheritance(self):
        for modality, train_args_cls in [
            ("audio", audio_train.AudioTrainArgs),
            ("image", image_train.ImageTrainArgs),
        ]:
            with self.subTest(modality=modality):
                exp_dir = ROOT / "configs" / modality / "exp"
                rf_config = exp_dir / "rf_denoise.yaml"
                rf_args = ["--exp_config", str(rf_config)]
                self.assertFalse(
                    parse_training_config(train_args_cls, rf_args)
                    .groups["model"]
                    .gradient_checkpointing
                )

                parent = self.yaml(
                    f"_base_: {rf_config}\nmodel: {{gradient_checkpointing: true}}",
                    "parent.yaml",
                )
                parent_args = ["--exp_config", parent]
                enabled = parse_training_config(train_args_cls, parent_args)
                self.assertTrue(enabled.groups["model"].gradient_checkpointing)
                enabled.save(self.root)
                loaded = parse_training_config(
                    train_args_cls,
                    ["--exp_config", str(self.root / "resolved_config.yaml")],
                )
                self.assertEqual(enabled.to_dict(), loaded.to_dict())
                disabled = parse_training_config(
                    train_args_cls,
                    parent_args + ["--model.gradient_checkpointing", "false"],
                )
                with self.assertRaisesRegex(
                    ValueError, r"model\.gradient_checkpointing"
                ):
                    enabled.validate_resume_config(disabled)

                child = self.yaml(
                    "_base_: parent.yaml\nflow: {type: imf}\ntrain: {validation_timesteps: []}"
                )
                child_args = ["--exp_config", child]
                imf_args = [
                    "--exp_config",
                    str(exp_dir / "imf_denoise.yaml"),
                    "--model.gradient_checkpointing",
                    "true",
                ]
                for args in (child_args, imf_args):
                    with self.assertRaisesRegex(
                        ValueError, r"imf.*JVP.*model\.gradient_checkpointing: false"
                    ):
                        parse_training_config(train_args_cls, args)
                recovered = parse_training_config(
                    train_args_cls,
                    child_args + ["--model.gradient_checkpointing", "false"],
                )
                self.assertEqual(recovered.groups["model"].flow_type, "imf")
                self.assertFalse(recovered.groups["model"].gradient_checkpointing)

    def test_grouped_flow_override_and_inactive_field_rejection(self):
        parent = ROOT / "configs/audio/exp/imf_denoise.yaml"
        path = self.yaml(
            f"_base_: {parent}\nflow: {{type: rf, time_distribution: logit_normal}}"
        )
        parsed = parse_training_config(
            audio_train.AudioTrainArgs, ["--exp_config", path]
        )
        self.assertEqual(parsed.groups["model"].flow_type, "rf")
        self.assertEqual(parsed.groups["flow"].time_distribution, "logit_normal")
        self.assertNotIn("fm_ratio", parsed.to_dict()["flow"])
        for key in ("time_disst", "fm_ratio"):
            with self.subTest(key=key), self.assertRaisesRegex(KeyError, key):
                path = self.yaml(f"flow: {{type: rf, {key}: 0.7}}")
                parse_training_config(
                    audio_train.AudioTrainArgs, ["--exp_config", path]
                )

    def test_inference_rejects_unknown_model_fields(self):
        path = self.yaml("model: {n_ffft: 512}")
        with self.assertRaisesRegex(KeyError, "n_ffft"):
            parse_inference_config(
                audio_infer.AudioInferenceArgs, ["--exp_config", path]
            )
