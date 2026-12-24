"""AuK: 指示による音声生成 / 編集（AuK src/auk/model/cfm_edit.py の CFMEdit に対応）。

構成:
    text_encoder  Qwen2.5-Omni Thinker（凍結）。各層の隠れ状態を加重平均する（layer_weights / layer_scale は学習する）
    vae           BigVGANFlowVAE（凍結）。24 kHz の波形 <-> 50 Hz・64 次元の latent
    transformer   Flux2Edit（学習する）
    flow          trainframework.diffusion.RectifiedFlow

時間の向き: 本フレームワークは t=0 がデータ、t=1 がノイズで、速度は v = ノイズ - データ。AuK の元実装はちょうど逆。
build_flow_fn で変換する: v = -transformer(z, time=1 - t)。そのため元の重みをそのまま使える。
元の t_sampling=logistic_normal, P_mean=-0.8 はここでは time_mean=+0.8 に対応する。
"""

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from trainframework.core.base_model import BaseModel
from trainframework.core.lora import LoRAConfig
from trainframework.core.registry import MODELS
from trainframework.diffusion import RectifiedFlow

from ...collators.auk import AuKCollator
from ...io import load_mono
from ...processing.auk import build_text_inputs, split_messages

logger = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def lengths_to_mask(lengths, length):
    return torch.arange(length, device=lengths.device)[None, :] < lengths[:, None]


@dataclass
class AuKModelConfig(LoRAConfig):
    # 外部の重み
    text_encoder_path: str = "ckpts/Qwen2.5-Omni-3B"
    text_dtype: str = (
        "bf16"  # bf16 / fp16 / fp32（V100 は bf16 非対応なので fp16 か fp32）
    )
    vae_path: str = "ckpts/AuK/vae.safetensors"
    # Flux2Edit バックボーン（AuK 公開版 config.yaml の model.arch と同じ）
    dim: int = 1536
    heads: int = 24
    dim_head: int = 64
    ff_mult: float = 2.0
    dropout: float = 0.1
    text_hidden_dim: int = 2048
    num_layers: int = 10  # デュアルストリームの層数
    num_single_layers: int = 20  # シングルストリームの層数
    attention_backend: str = "torch"  # torch / flash_attn
    use_attention_mask: bool = True
    gradient_checkpointing: bool = True  # activation checkpoint
    checkpoint_every_n_layers: int = 4
    # VAE
    latent_dim: int = 64
    vae_hop_size: int = 480  # 24000 Hz / 480 = 50 Hz
    # flow の学習
    time_distribution: str = "logit_normal"
    time_mean: float = 0.8
    time_std: float = 0.8
    audio_drop_prob: float = 0.3  # 参照音声だけを外す確率
    cond_drop_prob: float = 0.2  # 参照音声とテキストを両方外す確率
    # サンプリング（検証サンプルと推理の既定値）
    sample_steps: int = 32
    sample_guidance: float = 3.0  # v = v_null + guidance_scale (v_cond - v_null)。AuK の cfg_strength=2.0 と同じ
    sample_sway: float = -1.0  # sway sampling の係数。0 は等分の時刻グリッド

    def __post_init__(self):
        super().__post_init__()
        if self.text_dtype not in DTYPES or self.attention_backend not in (
            "torch",
            "flash_attn",
        ):
            raise ValueError(
                "text_dtype は bf16/fp16/fp32、attention_backend は torch/flash_attn のみです"
            )
        if not 0 <= self.audio_drop_prob <= 1 or not 0 <= self.cond_drop_prob <= 1:
            raise ValueError(
                "audio_drop_prob / cond_drop_prob は [0, 1] の範囲にしてください"
            )
        if self.vae_hop_size < 1:
            raise ValueError("vae_hop_size は 1 以上にしてください")


@dataclass
class AuKInferenceConfig:
    num_steps: int | None = None
    guidance_scale: float | None = None
    generation_seconds: float | None = None
    sway: float | None = None

    def __post_init__(self):
        if self.num_steps is not None and (
            type(self.num_steps) is not int or self.num_steps < 1
        ):
            raise ValueError("num_steps は 1 以上の整数にしてください")
        if self.guidance_scale is not None and (
            not math.isfinite(self.guidance_scale) or self.guidance_scale < 0
        ):
            raise ValueError("guidance_scale は有限の非負数にしてください")
        if self.generation_seconds is not None and (
            not math.isfinite(self.generation_seconds) or self.generation_seconds <= 0
        ):
            raise ValueError("generation_seconds は有限の正数にしてください")
        if self.sway is not None and not math.isfinite(self.sway):
            raise ValueError("sway は有限値にしてください")


def load_text_encoder(path, dtype):
    from transformers import (
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    logger.info(f"Qwen テキストエンコーダを読み込み {path}")
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        path, torch_dtype=DTYPES[dtype]
    )
    if (
        getattr(thinker, "visual", None) is not None
    ):  # テキストと音声だけを使うので、視覚タワーは削除する
        del thinker.visual
        thinker.visual = None
    return thinker, Qwen2_5OmniProcessor.from_pretrained(path)


@MODELS.register()
class AuKModel(BaseModel):
    config_cls = AuKModelConfig
    inference_config_cls = AuKInferenceConfig
    input_format = "messages"
    supports_fixed_time_validation = True
    supports_ema = True
    checkpoint_exclude_prefixes = ("vae.", "text_encoder.")
    sample_rate = 24000

    def __init__(
        self,
        config: AuKModelConfig | None = None,
        text_encoder=None,
        processor=None,
        vae=None,
    ):
        """text_encoder / processor / vae を渡さなければ設定のパスから読み込む（テストでは小さなモデルを渡せる）。"""
        super().__init__()
        self.config = model_config = config or AuKModelConfig()
        try:
            from .flux2_edit import Flux2Edit
        except ModuleNotFoundError as exc:
            if exc.name != "x_transformers":
                raise
            raise ImportError(
                "AuKModel requires x_transformers; install TrainFramework with the 'auk' extra."
            ) from exc
        if text_encoder is None:
            text_encoder, processor = load_text_encoder(
                model_config.text_encoder_path, model_config.text_dtype
            )
        self.text_encoder = text_encoder.requires_grad_(False).eval()
        self.processor = processor
        if vae is None:
            from .vae import load_vae

            vae = load_vae(model_config.vae_path, model_config.latent_dim)
        self.vae = vae.requires_grad_(False).eval()
        self.vae_hop_size = getattr(self.vae, "hop_size", model_config.vae_hop_size)
        if self.vae_hop_size != model_config.vae_hop_size:
            raise ValueError(
                f"vae_hop_size={model_config.vae_hop_size} が VAE の hop_size={self.vae_hop_size} と一致しません"
            )
        self.transformer = Flux2Edit(
            dim=model_config.dim,
            heads=model_config.heads,
            dim_head=model_config.dim_head,
            ff_mult=model_config.ff_mult,
            dropout=model_config.dropout,
            latent_dim=model_config.latent_dim,
            text_hidden_dim=model_config.text_hidden_dim,
            num_layers=model_config.num_layers,
            num_single_layers=model_config.num_single_layers,
            attn_backend=model_config.attention_backend,
            attn_mask_enabled=model_config.use_attention_mask,
            checkpoint_activations=model_config.gradient_checkpointing,
            checkpoint_every_n_layers=model_config.checkpoint_every_n_layers,
        )
        num_text_layers = self.text_encoder.config.text_config.num_hidden_layers
        self.layer_weights = nn.Parameter(
            torch.zeros(num_text_layers)
        )  # 各層の重み（softmax 前）
        self.layer_scale = nn.Parameter(torch.ones(1))
        self.flow = RectifiedFlow.from_config(model_config)

    def train(self, mode=True):
        super().train(mode)
        self.text_encoder.eval()
        self.vae.eval()
        return self

    def build_collator(self):
        return AuKCollator(self.processor)

    def lora_target(self):
        return self.transformer

    def _required_lora_base_keys(self, keys):
        missing_vae = getattr(self.vae, "_missing_pretrained_parameters", ())
        return super()._required_lora_base_keys(keys) | {
            f"vae.{name}" for name in missing_vae
        }

    def extract_state(self, checkpoint, use_ema=False):
        """AuK 形式では use_ema にかかわらず保存済みの EMA モデルを使う。"""
        if "ema_model_state_dict" in checkpoint:
            ema = checkpoint["ema_model_state_dict"]
            state = {
                k.removeprefix("ema_model."): v
                for k, v in ema.items()
                if k not in ("initted", "step")
            }
            return state, "AuK EMA"
        return super().extract_state(checkpoint, use_ema)

    # ------------------------------------------------------------------ エンコード
    @property
    def device(self):
        return self.layer_scale.device

    @contextmanager
    def _latent_rng(self, seed):
        """Seed VAE posterior sampling separately from flow noise, without advancing the caller's RNG."""
        if seed is None:
            yield
            return
        latent_seed = seed ^ 0x5EED5EED
        device = self.device
        devices = [] if device.type == "cpu" else [device]
        with torch.random.fork_rng(
            devices=devices, device_type=device.type if devices else "cuda"
        ):
            torch.default_generator.manual_seed(latent_seed)
            if devices:
                generator = torch.Generator(device=device).manual_seed(latent_seed)
                getattr(torch, device.type).set_rng_state(generator.get_state(), device)
            yield

    @torch.no_grad()
    def encode_audio(self, wave, lengths):
        """[B, 1, T] -> latent [B, N, D] と有効フレーム数 [B]。空の入力には長さ 0 の latent を返す。"""
        batch_size = wave.shape[0]
        if wave.shape[-1] == 0:
            return torch.zeros(
                batch_size, 0, self.config.latent_dim, device=self.device
            ), torch.zeros(batch_size, dtype=torch.long, device=self.device)
        return self.vae.encoding_and_normalization(
            wave.to(self.device), sample_lengths=lengths.to(self.device)
        )

    def encode_text(self, inputs):
        """凍結した Qwen の全層の隠れ状態を、層ごとに LayerNorm してから softmax(layer_weights) で加重平均する。"""
        inputs = inputs.to(self.device)
        with torch.no_grad():
            hidden = self.text_encoder(
                **inputs, output_hidden_states=True
            ).hidden_states
        size = hidden[0].shape[-1]
        stacked = torch.stack([F.layer_norm(h, [size]) for h in hidden[1:]], dim=0)
        weights = F.softmax(self.layer_weights, dim=0)
        text = (stacked * weights[:, None, None, None]).sum(dim=0) * self.layer_scale
        return text, inputs["attention_mask"].bool()

    def encode_condition(self, ref_audio, ref_lengths, text_inputs):
        reference_latents, reference_lengths = self.encode_audio(ref_audio, ref_lengths)
        text, text_mask = self.encode_text(text_inputs)
        return {
            "text": text,
            "text_mask": text_mask,
            "ref": reference_latents,
            "ref_mask": lengths_to_mask(reference_lengths, reference_latents.shape[1]),
        }

    def build_flow_fn(self, condition, mask=None, drop_audio=None, drop_text=None):
        """flow が使う net(z, t, condition_drop_mask)。condition_drop_mask を渡すと（CFG の無条件側）参照音声とテキストを両方外す。"""

        def net(z, t, condition_drop_mask=None):
            audio = (
                condition_drop_mask if condition_drop_mask is not None else drop_audio
            )
            text = condition_drop_mask if condition_drop_mask is not None else drop_text
            v = self.transformer(
                x=z,
                text=condition["text"],
                time=1 - t,
                mask=mask,
                c_mask=condition["text_mask"],
                ref=condition["ref"],
                ref_mask=condition["ref_mask"],
                drop_audio_cond=False if audio is None else audio,
                drop_text=False if text is None else text,
            )
            return -v

        return net

    # ------------------------------------------------------------------ 学習
    def sample_condition_drop_masks(self, batch_size):
        """サンプルごとに: audio_drop_prob で参照音声を外し、cond_drop_prob で参照音声とテキストを両方外す（元実装は batch 単位で引く）。"""
        audio = torch.rand(batch_size, device=self.device) < self.config.audio_drop_prob
        both = torch.rand(batch_size, device=self.device) < self.config.cond_drop_prob
        return audio | both, both

    def prepare_flow_inputs(self, batch):
        x, lengths = self.encode_audio(batch["audio"], batch["audio_lengths"])
        condition = self.encode_condition(
            batch["ref_audio"], batch["ref_audio_lengths"], batch["text_inputs"]
        )
        return x, condition, lengths_to_mask(lengths, x.shape[1])

    def forward(self, batch):
        x, condition, mask = self.prepare_flow_inputs(batch)
        condition_drop_mask = (
            self.sample_condition_drop_masks(x.shape[0])
            if self.training
            else (None, None)
        )
        net = self.build_flow_fn(condition, mask, *condition_drop_mask)
        return self.flow.compute_loss(net, x, mask[..., None], training=self.training)

    def get_metric_weight(self, batch):
        """RF の検証・学習メトリクスを有効な目標 latent フレームの数で重み付けする。"""
        return (batch["audio_lengths"] // self.vae_hop_size).sum()

    @torch.no_grad()
    def compute_fixed_time_losses(self, batch, times, seed):
        """固定 t の検証損失。batch ごとにエンコードは 1 回だけで、各 t で同じノイズを使う。"""
        with self._latent_rng(seed):
            x, condition, mask = self.prepare_flow_inputs(batch)
        return self.flow.compute_fixed_time_losses(
            self.build_flow_fn(condition, mask), x, mask[..., None], times, seed
        )

    # ------------------------------------------------------------------ サンプリング
    def build_time_grid(self, num_steps, sway):
        """AuK の sway sampling の時刻グリッド（元は 0->1）を、本フレームワークの 1->0 に変換する。"""
        s = torch.linspace(0, 1, num_steps + 1, device=self.device)
        if sway:
            s = s + sway * (torch.cos(math.pi / 2 * s) - 1 + s)
        return 1 - s

    @torch.no_grad()
    def generate(
        self,
        condition,
        num_latent_frames,
        num_steps=None,
        guidance_scale=None,
        sway=None,
        seed=None,
    ):
        """条件 condition（batch=1）のもとで num_latent_frames フレームの latent を生成し、波形 [1, T] を返す。"""
        model_config = self.config
        num_steps = num_steps or model_config.sample_steps
        guidance_scale = (
            model_config.sample_guidance if guidance_scale is None else guidance_scale
        )
        noise = self.flow.make_noise(
            (1, num_latent_frames, model_config.latent_dim), self.device, seed=seed
        )
        z = self.flow.sample(
            self.build_flow_fn(condition),
            noise,
            timesteps=self.build_time_grid(
                num_steps, model_config.sample_sway if sway is None else sway
            ),
            guidance_scale=guidance_scale,
        )
        wave = self.vae.inference_from_latents(self.vae.denormalize(z).transpose(1, 2))
        if not torch.isfinite(wave).all():
            raise RuntimeError("生成した音声に NaN/Inf が含まれています")
        return wave[0].float()

    @torch.no_grad()
    def generate_validation_samples(self, batch):
        """検証時に最初のデータで生成し、{gen, target} の波形を返す。"""
        target_num_samples, reference_num_samples = (
            int(batch["audio_lengths"][0]),
            int(batch["ref_audio_lengths"][0]),
        )
        reference_audio = batch["ref_audio"][:1, :, :reference_num_samples]
        with self._latent_rng(0):
            condition = self.encode_condition(
                reference_audio,
                batch["ref_audio_lengths"][:1],
                build_text_inputs(batch["messages"][:1], self.processor),
            )
        generated_waveform = self.generate(
            condition, max(1, target_num_samples // self.vae_hop_size), seed=0
        )
        return {
            "gen": generated_waveform.cpu(),
            "target": batch["audio"][0, :, :target_num_samples].float().cpu(),
        }

    @torch.no_grad()
    def predict(self, item, inference_config, seed):
        """JSONL の 1 行を推理する（音声パスは絶対パスになっている）。

        生成する長さの優先順位: --generation_seconds > 行内の gen_seconds > 行内の duration > 参照音声の長さ。
        """
        if not isinstance(item, dict) or "messages" not in item:
            raise ValueError(
                "AuK の推理には messages を含む JSON オブジェクトが必要です"
            )
        messages, ref_path, _ = split_messages(item["messages"])
        vae_hop_size = self.vae_hop_size
        if ref_path:
            reference_audio = load_mono(ref_path, self.sample_rate)
            reference_audio = reference_audio[
                :, : reference_audio.shape[-1] // vae_hop_size * vae_hop_size
            ][None]
        else:
            reference_audio = torch.zeros(1, 1, 0)
        generation_seconds = next(
            (
                value
                for value in (
                    inference_config.generation_seconds,
                    item.get("gen_seconds"),
                    item.get("duration"),
                )
                if value is not None
            ),
            None,
        )
        if generation_seconds is not None and (
            not isinstance(generation_seconds, (int, float))
            or not math.isfinite(generation_seconds)
            or generation_seconds <= 0
        ):
            raise ValueError("gen_seconds / duration は有限の正数にしてください")
        num_latent_frames = (
            math.ceil(generation_seconds * self.sample_rate / vae_hop_size)
            if generation_seconds is not None
            else reference_audio.shape[-1] // vae_hop_size
        )
        if num_latent_frames < 1:
            raise ValueError(
                "生成する長さが決まりません。--generation_seconds を指定するか JSONL に duration を書いてください"
            )
        with self._latent_rng(seed):
            condition = self.encode_condition(
                reference_audio,
                torch.tensor([reference_audio.shape[-1]]),
                build_text_inputs([messages], self.processor),
            )
        return self.generate(
            condition,
            num_latent_frames,
            inference_config.num_steps,
            inference_config.guidance_scale,
            inference_config.sway,
            seed,
        ).cpu()
