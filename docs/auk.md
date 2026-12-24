# AuK 移植の説明

元リポジトリ：[Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK)、重み：[tencent/AuK](https://huggingface.co/tencent/AuK)。
AuK は指示型の音声生成 / 編集モデルです。Qwen2.5-Omni が指示（参照音声を 1 つ付けられる）を理解し、Flux2Edit（MMDiT）が VAE の latent 上で CFM を行います。
ここで移植したのは**学習**と**通常の推論**だけで、蒸留（DMD / consistency）は移植していません。共通の移植規約は `docs/migration.md` を参照してください。

## ファイルの対応

| 元リポジトリ | 本フレームワーク | 説明 |
| --- | --- | --- |
| `src/auk/model/flux2_edit.py` | `src/pkgaudio/models/auk/flux2_edit.py` | パラメータ名は同じなので元の重みをそのまま読める。`drop_cond` はサンプルごとの `[B]` マスクに対応。推論用の `cfg_infer` / cache の分岐は削除。activation checkpoint は `training` 時のみ |
| `src/auk/model/modules.py` | `src/pkgaudio/models/auk/modules.py` | そのまま |
| `src/auk/model/vae/` | `src/pkgaudio/models/auk/vae/` | そのまま、import パスのみ変更。`load_vae()` は公開版の設定で作成 |
| `src/auk/model/cfm_edit.py`（`CFMEdit`） | `src/pkgaudio/models/auk/model.py`（`AuKModel`） | テキストエンコード、条件の除去、損失、サンプリングを `trainframework.diffusion.RectifiedFlow` で書き直し |
| `src/auk/train/train.py`（`AukJsonlDataset`、動的 batch） | `src/pkgaudio/data/auk.py`（`AuKDataset`）、`src/trainframework/data/samplers.py`（`LengthBatchSampler`） | |
| `src/auk/train/train.py`（学習ループ、EMA、保存） | `src/trainframework/engine/base.py`（`BaseEngine`） | 共通エンジン |
| `src/auk/infer/infer_auk.py` | `src/pkgaudio/infer.py` + `AuKModel.predict` | |
| `scripts/train.sh` + `ckpts/AuK/config.yaml` | `configs/audio/exp/auk_finetune.yaml` | すべてのハイパーパラメータに元の名前をコメント |
| `src/auk/train/distill/` | 未移植 | |

## 時間の向きの変換

元実装：t = 0 がノイズ、t = 1 がデータで、ネットワークは `x - eps` を予測します。本フレームワーク：t = 0 がデータ、t = 1 がノイズで、速度は `eps - x` です。
変換はすべて `AuKModel` の中に書いてあり、ネットワーク自体は変更していません：

| | 元実装 | 本フレームワーク |
| --- | --- | --- |
| ネットワーク呼び出し | `v' = transformer(z, time=t')` | `v = -transformer(z, time=1 - t)` |
| 時間のサンプリング | logistic-normal、`P_mean=-0.8`、`P_std=0.8` | `time_distribution=logit_normal`、`time_mean=0.8`、`time_std=0.8` |
| サンプリンググリッド | `s` は 0 から 1、sway：`s + c·(cos(πs/2) − 1 + s)` | `1 - s`（`AuKModel.build_time_grid`） |
| CFG | `v_c + cfg_strength · (v_c − v_null)`、`cfg_strength=2.0` | `v_null + w · (v_c − v_null)`、`w = 1 + 2.0 = 3.0`（`sample_guidance`） |
| 検証の固定 t | `0.0, 0.1, ..., 0.9` | `validation_timesteps: [1.0, 0.9, ..., 0.1]` |

## 準備

```bash
pip install -e '.[train,auk]'     # auk は transformers、x_transformers、qwen-omni-utils を追加でインストール（指示に参照音声を付けるときに使う）
huggingface-cli download tencent/AuK --local-dir ckpts/AuK            # auk_base.safetensors、vae.safetensors
huggingface-cli download Qwen/Qwen2.5-Omni-3B --local-dir ckpts/Qwen2.5-Omni-3B
```

Python 3.10 以上と `transformers>=4.52`（Qwen2.5-Omni）が必要です。`x_transformers` は最新版で構いません（1.31.14 と 2.31 で Flux2Edit の出力が完全に一致することを確認済み）。

## データ形式

元実装と同じく、1 行に 1 つの対話です。`duration` はターゲット音声の秒数で、フィルタリングと動的 batch に使います。パスは JSONL があるディレクトリからの相対パスでも構いません。

```jsonl
{"duration": 3.2, "task": "tts", "messages": [
  {"role": "user", "content": [{"type": "text", "text": "用温柔的女声读：今天天气很好。"}]},
  {"role": "assistant", "content": [{"type": "audio", "audio_url": "wavs/0001.wav"}]}]}
{"duration": 4.0, "task": "edit", "messages": [
  {"role": "user", "content": [{"type": "text", "text": "去掉背景噪声。"}, {"type": "audio", "audio_url": "wavs/noisy_0002.wav"}]},
  {"role": "assistant", "content": [{"type": "audio", "audio_url": "wavs/clean_0002.wav"}]}]}
```

（実際のファイルでは各レコードを 1 行に書きます。指示文の例が中国語なのは、AuK が主に中国語 / 英語の指示で学習されているためです。）

- user 側の音声は参照音声（編集の入力）、assistant 側の音声は学習のターゲットです。
- user 側に音声がないときは、指示の末尾に自動的に `|<no_prompt_audio>|` が付きます（元実装と同じ）。
- 長さが `[min_seconds, max_seconds]`（デフォルト 0.3–30 秒）に入らないレコードは除外されます。
- 音声強調のデータは `python tools/make_se_jsonl.py --source_dir ... --target_dir ... --output ... --format auk --instruction "..."` で生成できます。

## 学習

`AuKDataset` は processor なしで構築でき、`AuKModel.build_collator()` が `src/pkgaudio/collators/auk.py` の `AuKCollator` を返します。共通の入口が学習・検証の両方に設定します。[全体の流れ](architecture.md) も参照してください。

```bash
MIXED_PRECISION=bf16 bash scripts/train.sh configs/audio/exp/auk_finetune.yaml \
  --train_jsonl data/auk/train.jsonl --val_jsonl data/auk/val.jsonl --output_dir outputs/auk_finetune
```

- デフォルトでは `ckpts/AuK/auk_base.safetensors` からファインチューニングします（`init_checkpoint`）。元実装の学習で保存された `model_*.pt` を指定することもでき、その場合は中の `ema_model_state_dict` を読みます。ゼロから学習する場合：`--init_checkpoint ""`。
- GPU ごとの各 batch は、ターゲット音声の**合計時間**でまとめます（`max_batch_seconds: 54` = 元実装の `frames_threshold=2700` フレーム）。最大 `max_batch_size` 件です。
- Qwen と VAE は凍結し、Flux2Edit と `layer_weights` / `layer_scale`（約 1.53B パラメータ）だけを学習します。既定ではモデル部分に学習可能なパラメータと永続 buffer を保存し、`vae.` と `text_encoder.` は除外します。`--save_full_state_dict true` で凍結部分も含められます。
- `--use_lora true` を指定すると、`init_checkpoint` の読み込み後に Flux2Edit の Linear 層にアダプタを付け、アダプタだけを学習します。`--lora_rank` と `--lora_alpha` の既定値は 8 です。アダプタだけを保存した LoRA checkpoint では、再開・推論時に同じ `init_checkpoint`、Qwen、VAE の重みが必要です。
- `--save_full_state_dict true` の LoRA checkpoint からの再開・推論では、元の `init_checkpoint` ファイルを省略できます。モデル構築には `text_encoder_path` の Qwen 重みと processor ファイル、および `vae_path` の重みファイルが引き続き必要です。外部 VAE ファイルに不足するパラメータは、LoRA のベース checkpoint がすべて補う必要があります。全量 LoRA checkpoint からの復元時は、checkpoint 内の VAE の状態で厳密に上書きします。
- 既定の GPU EMA は元の可視 GPU の先頭を専用に確保します。単一 GPU では `--ema_on_cpu true` または `--use_ema false` を付けます。
- V100：bf16 がなく、flash-attn もインストールできません。`MIXED_PRECISION=fp16 --text_dtype fp16`（または fp32）を使い、`attention_backend` は `torch` のままにします。メモリが足りないときは `max_batch_seconds` を小さくし、`--checkpoint_every_n_layers 1` で全層に checkpoint をかけます。
- 登録名、データセット、モデル、optimizer とスケジュールを変更したあとは、同じ `output_dir` で学習を再開できません（理由付きでエラーになります）。

TensorBoard には `train/loss`、各 t の検証損失 `val/loss_t*`、検証セット 1 件目の生成結果（`samples/gen`、`samples/target`。`output_dir/samples/` にも保存）が記録されます。

## 推論

```bash
# 自分で学習した結果を使う
bash scripts/infer.sh audio outputs/auk_finetune data/auk/test.jsonl outputs/auk_gen

# 公開されている重みをそのまま使う（学習ディレクトリがないときは resolved_config.yaml の代わりに exp yaml を使う）
PYTHONPATH=src python -m pkgaudio.infer --exp_config configs/audio/exp/auk_finetune.yaml \
  --checkpoint_path ckpts/AuK/auk_base.safetensors --input data/auk/test.jsonl --inference_output_dir outputs/auk_gen
```

入力は学習と同じ JSONL（assistant 部分は省略可）、出力は `<id または行番号>.wav`（24 kHz）です。モデル固有のパラメータは `AuKInferenceConfig` で定義し、`--infer.generation_seconds` のような指定も可能です。

| パラメータ | デフォルト | 説明 |
| --- | --- | --- |
| `--num_steps` | 32（`sample_steps`） | サンプリングのステップ数 |
| `--guidance_scale` | 3.0（`sample_guidance`） | 元実装の `cfg_strength + 1` に等しい |
| `--sway` | -1.0（`sample_sway`） | sway sampling の係数。0 なら等間隔グリッド |
| `--generation_seconds` | なし | 生成する長さ。優先順位：`--generation_seconds` > 行内の `gen_seconds` > 行内の `duration` > 参照音声の長さ |
| `--use_ema` | true | EMA があれば EMA の重みを使う |
| `--seed` | 42 | 各レコードの乱数シードは seed と id で決まり、GPU 数に依存しない |

## 元実装との違い

1. **条件の除去をサンプルごとに抽選**：元実装は batch ごとに 1 回抽選します（batch 全体で参照音声 / テキストをまとめて外す）。ここではサンプルごとに個別に抽選し、確率は同じです（参照音声だけを外す 0.3、両方を外す 0.2）。
2. **学習率カーブ**：warmup のあと、実際の総更新ステップ数にわたって線形に減衰します。元実装では scheduler を accelerate の `prepare` に渡しているため、マルチ GPU では 1 ステップごとに `num_gpus` 回進められ、減衰が約 `num_gpus` 倍速くなっています（元実装のバグと思われます）。
3. **CFG は 2 回の forward**：元実装の推論は条件あり / なしを batch として倍にして 1 回で計算しますが、ここでは 2 回に分けて計算します。結果は同じで、メモリの使用量は少なくなります。
4. **ノイズは `torch.Generator` で生成**：推論と固定時刻の検証では VAE の事後分布のサンプリングにも専用の seed を使います。元実装で同じ seed を使った結果とは異なります。
5. **検証**：元実装は t ごとに PNG を描きますが、ここでは各 t の検証損失を TensorBoard に書き込み、サンプル音声を 1 件生成します。
6. **未移植**：蒸留（`src/auk/train/distill/`）。
