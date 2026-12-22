"""
Flux2Edit バックボーン（AuK src/auk/model/flux2_edit.py より）。

2 段構成:
  1. デュアルストリームの MMDiTBlock（テキストと音声のジョイントアテンション）
  2. シングルストリームの DiTBlock（テキスト + 音声を連結）

移植時の変更点:
  - drop_audio_cond / drop_text は bool に加えて [B] の bool テンソルも受け付ける（サンプルごとに条件を外す）
  - 推理用の cfg_infer / cache 分岐を削除。CFG は RectifiedFlow.step が 2 回呼び出して行う
  - activation checkpoint は学習時のみ
  - 使われていない Flux2EditConfig とグローバルな logging 設定を削除
  パラメータ名は元のままなので、元の重みをそのまま読み込める。

ein notation:
b - batch
n - sequence
nt - text sequence
d - dimension
"""
# ruff: noqa: F821

from __future__ import annotations

import torch
from torch import nn
from x_transformers.x_transformers import RotaryEmbedding

from .modules import (
    AdaLayerNorm_Final,
    ConvPositionEmbedding,
    DiTBlock,
    MMDiTBlock,
    TimestepEmbedding,
)


def drop_cond(x, drop):
    """drop が bool なら batch 全体をゼロに、[B] テンソルなら True のサンプルだけをゼロにする。"""
    if torch.is_tensor(drop):
        return x.masked_fill(drop.reshape(-1, *([1] * (x.ndim - 1))), 0)
    return torch.zeros_like(x) if drop else x


class AudioPromptEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(out_dim)

    def _embed(self, x: float["b n d"], mask: bool["b n"] | None = None):
        x = self.linear(x)
        x = self.conv_pos_embed(x, mask=mask) + x
        return x

    def forward(
        self,
        x: float["b n d"],
        ref: float["b np d"] | None = None,
        drop_audio_cond=False,
        mask: bool["b n"] | None = None,
        ref_mask: bool["b np"] | None = None,
    ):
        x_emb = self._embed(x, mask=mask)
        if ref is None:
            return x_emb
        ref = drop_cond(ref, drop_audio_cond)
        ref_emb = self._embed(ref, mask=ref_mask)
        return x_emb, ref_emb


class Flux2Edit(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        dropout=0.1,
        ff_mult=4,
        latent_dim=100,
        text_hidden_dim=2048,
        checkpoint_activations=False,
        checkpoint_every_n_layers=1,
        attn_backend="torch",
        attn_mask_enabled=False,
        num_layers=8,
        num_single_layers=24,
    ):
        super().__init__()

        self.dim = dim
        self.depth = depth

        self.time_embed = TimestepEmbedding(dim)

        # text projection: Linear(text_hidden_dim, dim) -> RMSNorm(dim)
        self.txt_norm = nn.RMSNorm(dim, elementwise_affine=True)
        self.txt_proj = nn.Linear(text_hidden_dim, dim)

        self.audio_embed = AudioPromptEmbedding(latent_dim, dim)
        self.rotary_embed = RotaryEmbedding(dim_head)

        # Double Stream Transformer Blocks
        self.transformer_blocks = nn.ModuleList(
            [
                MMDiTBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    ff_mult=ff_mult,
                    attn_backend=attn_backend,
                    attn_mask_enabled=attn_mask_enabled,
                )
                for _ in range(num_layers)
            ]
        )

        # Single Stream Transformer Blocks
        self.single_transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    attn_backend=attn_backend,
                    attn_mask_enabled=attn_mask_enabled,
                )
                for _ in range(num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNorm_Final(dim)
        self.proj_out = nn.Linear(dim, latent_dim)

        self.checkpoint_activations = checkpoint_activations
        self.checkpoint_every_n_layers = max(1, checkpoint_every_n_layers)

        self.initialize_weights()

    def initialize_weights(self):
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm_x.linear.weight, 0)
            nn.init.constant_(block.attn_norm_x.linear.bias, 0)
            nn.init.constant_(block.attn_norm_c.linear.weight, 0)
            nn.init.constant_(block.attn_norm_c.linear.bias, 0)

        for block in self.single_transformer_blocks:
            nn.init.constant_(block.attn_norm.linear.weight, 0)
            nn.init.constant_(block.attn_norm.linear.bias, 0)

        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)

    def project_text(self, text: float["b nt h"], drop_text=False):
        """Project LLM hidden states to model dim: Linear -> RMSNorm."""
        return drop_cond(self.txt_norm(self.txt_proj(text)), drop_text)

    def _embed_audio(self, x, ref, drop_audio_cond, mask, ref_mask):
        if ref is not None and ref.shape[1] == 0:
            ref = None
        out = self.audio_embed(
            x, ref=ref, drop_audio_cond=drop_audio_cond, mask=mask, ref_mask=ref_mask
        )
        if isinstance(out, tuple):
            x_emb, ref_emb = out
            prompt_len = ref_emb.shape[1]
            audio = torch.cat(
                [ref_emb, x_emb], dim=1
            )  # 参照音声が前、ノイズを加えた目標が後ろ
            if mask is not None or ref_mask is not None:
                B, N = x_emb.shape[:2]
                if mask is None:
                    mask = torch.ones(B, N, dtype=torch.bool, device=x_emb.device)
                if ref_mask is None:
                    ref_mask = torch.ones(
                        B, prompt_len, dtype=torch.bool, device=ref_emb.device
                    )
                audio_mask = torch.cat([ref_mask, mask], dim=1)
            else:
                audio_mask = None
            return audio, audio_mask, prompt_len
        return out, mask, 0

    def forward(
        self,
        x: float["b n d"],  # noised input audio
        text: float["b nt h"] = None,  # pre-encoded text embeddings from LLM
        time: float[b]
        | float[""] = None,  # time step（AuK の約束: 0 がノイズ、1 がデータ）
        mask: bool["b n"] | None = None,
        c_mask: bool["b n"] | None = None,
        drop_audio_cond=False,
        drop_text=False,
        ref: float["b np d"] | None = None,  # prompt audio latent
        ref_mask: bool["b np"] | None = None,
    ):
        batch = x.shape[0]
        if time.ndim == 0:
            time = time.repeat(batch)

        t = self.time_embed(time)  # B * D

        # text mask: padding positions are all-zero in LLM output
        if c_mask is None:
            c_mask = text.abs().sum(-1) > 0  # [B, nt], True = valid

        c = self.project_text(text, drop_text=drop_text)  # b, seq, d
        x, audio_mask, prompt_len = self._embed_audio(
            x, ref, drop_audio_cond, mask, ref_mask
        )

        seq_len = x.shape[1]  # reference audio prompt | noised audio latent
        text_len = c.shape[1]  # nt

        rope_audio = self.rotary_embed.forward_from_seq_len(seq_len)
        rope_text = self.rotary_embed.forward_from_seq_len(text_len)

        # Phase 1: Double-stream MMDiTBlock
        for i, block in enumerate(self.transformer_blocks):
            if (
                self.checkpoint_activations
                and self.training
                and i % self.checkpoint_every_n_layers == 0
            ):
                c, x = torch.utils.checkpoint.checkpoint(
                    block,
                    x,
                    c,
                    t,
                    audio_mask,
                    rope_audio,
                    rope_text,
                    c_mask,
                    use_reentrant=False,
                )
            else:
                c, x = block(
                    x,
                    c,
                    t,
                    mask=audio_mask,
                    rope=rope_audio,
                    c_rope=rope_text,
                    c_mask=c_mask,
                )

        # Phase 2: Concatenate text+audio -> single-stream DiTBlock
        x = torch.cat([c, x], dim=1)
        rope = self.rotary_embed.forward_from_seq_len(text_len + seq_len)

        if audio_mask is not None:
            single_mask = torch.cat([c_mask, audio_mask], dim=1)
        else:
            single_mask = None

        for i, block in enumerate(self.single_transformer_blocks):
            if (
                self.checkpoint_activations
                and self.training
                and i % self.checkpoint_every_n_layers == 0
            ):
                x = torch.utils.checkpoint.checkpoint(
                    block, x, t, single_mask, rope, use_reentrant=False
                )
            else:
                x = block(x, t, mask=single_mask, rope=rope)

        # extract noised-target portion: drop text prefix and prompt prefix
        x = x[:, text_len + prompt_len :]
        x = self.norm_out(x, t)
        return self.proj_out(x)
