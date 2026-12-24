# 音声 / 画像 flow 学習フレームワーク

汎用の flow matching 学習フレームワークです。Rectified Flow（RF）と improved MeanFlow（iMF）は同じ `BaseDiffusion` 基底クラスの上に作られており、学習エンジン・設定・マルチ GPU 推論はすべて共通です。
モダリティごとに 1 パッケージ（`pkgaudio`、`pkgimage`）で、各パッケージのメインファイルは `train.py`、`engine.py`、`infer.py` の 3 つだけです。

外部の複雑なコードは `docs/migration.md` の規約どおりに移植すれば、そのまま学習できます。`docs/auk.md` は完全な実例で、[Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK) の学習を `pkgaudio` に移植しています。

| パッケージ | モデル（`model_type`） | データセット（`dataset_type`） | 説明 |
| --- | --- | --- | --- |
| `pkgaudio` | `AudioDenoiser` | `PairedAudioDataset` | 複素 STFT 上の条件付き RF / iMF 音声強調 |
| `pkgaudio` | `AudioDenoiser` | `DirectoryPairedAudioDataset` | [同一ディレクトリの WAV ペアによる iMF 音声強調](docs/imf_se_offline.md)（MeanFlowSE を参考にした構成） |
| `pkgaudio` | `AuKModel` | `AuKDataset` | AuK 指示型の音声生成 / 編集（Flux2Edit + Qwen2.5-Omni + BigVGAN VAE） |
| `pkgimage` | `ImageDenoiser` | `PairedImageDataset` | ピクセル空間の条件付き RF / iMF 画像復元 |

**開発者・AI 向け：[训练架构与扩展指南（中文）](docs/architecture.md)** — 学習の流れ、設定の継承、モデル・データ・損失の追加例、テスト手順。

## ディレクトリ

```
configs/base.yaml                全学習パラメータのデフォルト値
configs/{audio,image}/base.yaml  モダリティ共通（データパス。サンプリングレートはデータセットの config_cls）
configs/{audio,image}/exp/       実験ごとに 1 つの yaml
docs/                            移植ガイド、AuK の説明
scripts/                         train.sh / infer.sh / _env.sh（GPU、精度、キャッシュディレクトリ）
tools/                           JSONL マニフェストの生成
src/trainframework/core/         ConfigParser、Registry（DATASETS / MODELS / BACKBONES / FLOWS / TRANSFORMS）、BaseModel
src/trainframework/data/         BaseDataset、Compose、RandomApply、JSONL、固定・動的 batch のサンプラー
src/trainframework/diffusion/    BaseDiffusion、RectifiedFlow、ImprovedMeanFlow
src/trainframework/models/       FlowDenoiser、ConvField
src/trainframework/losses/       マスク対応の共通損失関数
src/trainframework/engine/       学習・推論の入口、最適化、検証、EMA、指標、checkpoint
src/trainframework/utils/        ファイルのアトミックな保存
src/pkgaudio/  src/pkgimage/     train.py / engine.py / infer.py + data/ + models/ + io.py
src/pkgaudio/processing/         音声チャンク、AuK の前処理と Collator
src/pkgllm/                      将来用の空パッケージ（未実装）
```

## インストール

Python 3.10 以上と、手元の CUDA に合った PyTorch / TorchAudio 2.6 または 2.7 が必要です。

```bash
pip install -e '.[train]'        # train：TensorBoard
pip install -e '.[train,auk]'    # AuK 用に transformers、x_transformers、qwen-omni-utils を追加
```

`optimizer: adamw8bit` を使うには bitsandbytes を別途インストールしてください。

## Flow の規約

フレームワーク全体で次の規約に統一しています：t = 0 がデータ、t = 1 がノイズ、`z = (1 - t) x + t ε`、速度 `v = ε - x`、サンプリングは t = 1 から t = 0 へ進みます。

- **RF**（`flow_type: rf`）：瞬時速度を回帰し、Euler 法でサンプリングします（デフォルト 16 ステップ）。`condition_drop_prob > 0` のときは推論時に `--guidance_scale` を使えます。
- **iMF**（`flow_type: imf`）：平均速度 u と瞬時速度 v を同時に学習し、JVP でターゲットを計算し、適応重み付き損失を使います（デフォルト 1 ステップサンプリング）。`max_guidance_scale > 1` のときは CFG の強度と区間も条件として一緒に学習します。ログの `imf_loss` / `velocity_loss` は重み付け前の MSE、`loss` は重み付け後の学習目的です。

参考：[iMF 論文](https://arxiv.org/abs/2512.02012)、[公式実装](https://github.com/Lyy-iiis/imeanflow)。

## 設定

優先順位：**コマンドライン > 後の yaml > 前の yaml（`_base_` による多段継承）> 入口 dataclass の既定値**。

`dataset_type` / `model_type` は先に解決され、選ばれたクラスの `config_cls` が解析対象に追加されます。モデルの dataclass にフィールドを 1 つ足すだけで、yaml とコマンドラインから指定でき、保存・再開・推論でも同じ値を使えます。同名フィールドはグループで区別します。たとえば `dataset: {dropout: 0.1}` と `model: {dropout: 0.3}` は別々の値です。CLI は `--dataset.dropout` と `--model.dropout` を使います。曖昧な `--dropout` や同一 yaml 内で同じ設定を二重に指定するとエラーになります。

```
configs/base.yaml  ←  configs/audio/base.yaml  ←  configs/audio/exp/imf_denoise.yaml
                                              ←  configs/audio/exp/rf_denoise.yaml
```

- `--train.batch_size 8` のようにグループを指定します。名前が一意ならフラットな yaml や `--batch_size 8` も使えます。リストは `--validation_timesteps 0.9 0.5 0.1` のように書きます。
- 複数の yaml を重ねられます：`--exp_config a.yaml --exp_config b.yaml`。スクリプトを使う場合は `EXP2=b.yaml` と書きます。
- 最終的な設定は `output_dir/resolved_config.yaml` に保存され、推論はこのファイルをそのまま読みます。`script`、`train`、`dataset`、`model`、選択された `transform` / `flow` / `backbone` ごとのマッピングです。新規学習では起動に使った `.sh` も `output_dir/launch.sh` にコピーされます。

### Gradient checkpointing（活性化の再計算）

音声・画像の RF（`ConvField`）では `model: {gradient_checkpointing: true}`、または CLI の `--model.gradient_checkpointing true` で有効にできます。既定値は `false` です。JVP を使う iMF や非対応の Backbone では設定の読み込み時にエラーになるため、`model.gradient_checkpointing: false` を指定してください。AuK は従来どおり既定で有効で、`model.checkpoint_every_n_layers` で間隔を指定します。この設定は `last.pt` の保存には影響しません。

## データ

`BaseDataset.load_sample` は読み込みとペア検査、`transforms/` はサンプル単位の変換、`pkgaudio/collators/` は音声のバッチ化を担当します。拡張は `transform` グループで設定します（例：音声 `--transform.segment_seconds 2`、画像 `--transform.horizontal_flip_prob 0.25`）。検証用パイプラインはランダムな変換を行いません。

音声 / 画像のペアデータはどちらも JSONL を使い、相対パスは JSONL があるディレクトリを基準にします。source と target は同じ相対パスでペアにします：

```bash
python tools/make_se_jsonl.py --source_dir data/audio/noisy --target_dir data/audio/clean \
  --output data/audio/train.jsonl                       # --format auk で AuK の messages 形式を出力
python tools/make_image_jsonl.py --source_dir data/image/noisy --target_dir data/image/clean \
  --output data/image/train.jsonl
```

```jsonl
{"source": "noisy/0001.wav", "target": "clean/0001.wav", "duration": 1.0}
{"source": "noisy/0001.png", "target": "clean/0001.png"}
```

- 音声はデフォルトで 24 kHz モノラル、学習時にランダムに 1 秒（`segment_seconds`）切り出します。`max_batch_seconds > 0` のときは `duration` に基づいて動的に batch を組みます。
- 画像の source と target は（EXIF の回転を適用した後で）同じサイズである必要があります。学習時は同じ位置でクロップして同時に反転し、検証時は中央クロップします。

## 学習と再開

```bash
bash scripts/train.sh configs/audio/exp/imf_denoise.yaml
bash scripts/train.sh configs/audio/exp/rf_denoise.yaml
bash scripts/train.sh configs/image/exp/imf_denoise.yaml --val_jsonl data/image/val.jsonl
MIXED_PRECISION=bf16 bash scripts/train.sh configs/audio/exp/auk_finetune.yaml --train_jsonl data/auk/train.jsonl
```

- 環境変数：`CUDA_VISIBLE_DEVICES`（デフォルト 0,1,2,3）、`NUM_GPUS`、`MIXED_PRECISION`（デフォルト `no`、V100 では `no` か `fp16` を推奨）、`CACHE_ROOT`（デフォルト `/cache/$USER`）。
- `output_dir` に `last.pt` があれば、同じコマンドで自動的に学習を再開します。モデル、オプティマイザ、学習率、EMA、読み込み済みの batch 位置がすべて復元されます。再開時に登録名、データセット、モデル、optimizer とスケジュール（学習率、warmup、epoch 数など）を変更していると、理由付きでエラーになります。ログ・保存間隔と `max_train_steps` の変更は許可されます。初回に保存した `resolved_config.yaml` と `launch.sh` は再開しても上書きされません。
- 再開には `resolved_config.yaml` と現行形式の `last.pt` が必要です。再開時は学習用 JSONL の内容、seed、batch の並びなどを照合し、各 rank の乱数状態も復元します。複数 worker の先読みや外部データの変更を含む完全な再現は保証しません。既定では学習可能なパラメータと永続 buffer を保存し、`--save_full_state_dict true` で凍結した重みも含めます。
- `--max_train_steps N` は N ステップ目で学習を止めます。学習率カーブは引き続き `num_train_epochs` に基づいて計算されます。
- `validation_timesteps` を設定すると、検証はそれぞれの固定 t で損失を計算します（RF と AuK の設定ではデフォルトで有効）。検証のたびに最初の検証データから 1 サンプルを生成し、`output_dir/samples/` に保存すると同時に TensorBoard にも書き込みます。
- Flow / diffusion の EMA は fp32 で、既定では `scripts/train.sh` が元の `CUDA_VISIBLE_DEVICES` の先頭の GPU を EMA 専用に確保します。学習 rank は残りの GPU に割り当てられ、`NUM_GPUS` でその上限を指定できます。単一 GPU または CPU で学習する場合は `--ema_on_cpu true` または `--use_ema false` を指定します。CPU EMA を選ぶと可視 GPU をすべて学習に使えます。
- LoRA は既定で無効です。`--use_lora true --lora_rank 8 --lora_alpha 8 --init_checkpoint BASE` でベースを読み込み、アダプタだけを学習・EMA の対象にします。別タスクからアダプタを初期化するには、新しい `output_dir` で `--init_adapter ADAPTER` を追加します。アダプタのみの state dict（PyTorch / safetensors）または LoRA 学習 checkpoint の raw アダプタを使えます。アダプタと学習状態だけを保存した checkpoint から初期化する場合は、記録されたベース重みのフィンガープリントが `BASE` から復元した重みと一致する必要があります。
- LoRA の既定の checkpoint はアダプタと学習状態を保存します。再開・推論には記録された同一のベース重みが必要です。ベースを移動した場合、推論では `--lora_base_checkpoint PATH` で指定できます。`--save_full_state_dict true` の LoRA checkpoint からの再開・推論では、元の `init_checkpoint` ファイルを省略できます。AuK のモデル構築には引き続き [Qwen・processor・VAE の外部ファイル](docs/auk.md#学習) が必要です。

### DeepSpeed ZeRO（オプション）

```bash
pip install '.[deepspeed]'
MIXED_PRECISION=bf16 bash scripts/train.sh configs/audio/exp/rf_denoise.yaml \
  --zero_stage 2 --ema_on_cpu true
```

`--zero_stage 0`（既定）は通常学習 / DDP、`1` はオプティマイザ状態、`2` はさらに勾配を分割します。ZeRO は単一ノード、学習用 CUDA GPU 2 枚以上、`MIXED_PRECISION=no` または `bf16`、`adam` / `adamw` に対応します。`bf16` は対応 GPU で使用してください。2 GPU 環境で EMA を使う場合は `--ema_on_cpu true` を指定します。fp16、adamw8bit、CPU、単一 GPU、複数ノード、ZeRO-3、offload には対応しません。

ZeRO の再開には `resolved_config.yaml`、`last.pt` と、そこから参照される `deepspeed_last/<tag>/` が必要です。再開時は ZeRO のステージと学習 GPU 数を変更できません。推論と新規学習の `--init_checkpoint` には `last.pt` / `step_N.pt` を引き続き使えます。`step_N.pt` に再開用の分片はありません。

## 推論

```bash
bash scripts/infer.sh audio outputs/audio_imf data/audio/noisy outputs/enhanced \
  --chunk_seconds 4 --chunk_overlap_seconds 0.25
bash scripts/infer.sh image outputs/image_imf data/image/noisy outputs/restored
bash scripts/infer.sh audio outputs/auk_finetune data/auk/test.jsonl outputs/auk_gen
```

- 引数は順に、モダリティ、学習の出力ディレクトリ、入力（ディレクトリまたは `.jsonl`）、出力ディレクトリです。デフォルトでは `last.pt` を読みます。別の重みを使うときは `CKPT=.../step_10000.pt` とします。
- 入力はファイル単位で各 GPU に分配されます。各ファイルの乱数シードは `--seed` とファイル名で決まり、GPU 数には依存しません。既存の出力はスキップされ、`--overwrite true` で再生成します。
- `--use_ema false` で EMA でない重みを使います。`--num_steps` / `--guidance_scale` を指定しない場合はモデルのデフォルト値を使います。
- 音声デノイズモデルは、まず時間領域で長い音声を等長のチャンクに分割し（最後のチャンクは音声の末尾に揃える）、チャンクごとに STFT → モデル → iSTFT を行い、重なり部分をクロスフェードしてつなぎ直します。出力は入力と同じ長さで、波形はずれません。`--chunk_overlap_seconds` は STFT の窓長より十分長くしてください（デフォルト 0.25 秒）。`--chunk_seconds 0` は全体を一度に処理します。
- AuK の推論パラメータ（`--generation_seconds`、`--sway` など）は `docs/auk.md` を参照してください。

## 小規模チェック

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -v

CUDA_VISIBLE_DEVICES=0 CACHE_ROOT=/tmp/cache bash scripts/train.sh configs/audio/exp/imf_denoise.yaml \
  --ema_on_cpu true --batch_size 2 --num_workers 0 --hidden_channels 4 --num_layers 1 --fm_ratio 0 \
  --max_train_steps 2 --log_every_steps 1 --output_dir outputs/smoke_audio
```

同じ出力ディレクトリで `--max_train_steps` を 4 に変えてもう一度実行すると、学習の再開を確認できます。`--fm_ratio 0` にすると、ほぼすべてのサンプルが JVP の分岐を通ります。

## 拡張

新しいモデルやデータセットを追加する詳しい手順は `docs/migration.md` を参照してください。概要：

1. `XxxConfig` dataclass を書き、クラスに `config_cls = XxxConfig` を書いてから、`@MODELS.register()` / `@DATASETS.register()` で登録します。
2. モデルは `BaseModel` を継承し、`forward(batch)` でスカラー Tensor の `loss` を含む辞書を返します。Flow は必須ではありません。推論用の `predict` と、モデル固有の `inference_config_cls` はモデル側に置きます。
3. `data/__init__.py` / `models/__init__.py` で import し、実験 yaml の `script` に `model_type` と `dataset_type`、各グループに設定値を書きます。
