# 外部リポジトリを本フレームワークに移植する

このドキュメントは「人 + AI アシスタント」が一緒に読むためのものです。外部の学習コード（論文リポジトリ、オープンソースモデルなど）を本フレームワークに移すとき、ここの規約どおりにファイルを置き、クラスを書き、設定を書けば、共通の学習 / 再開 / EMA / 検証 / マルチ GPU 推論をそのまま再利用できます。
`docs/auk.md` は完全な実例（Tencent-Hunyuan/AuK → `pkgaudio`）なので、移植のときに見比べてください。

全体の処理順と追加実装の例は [训练架构与扩展指南](architecture.md) を参照してください。

## 1. ディレクトリ構成

```
configs/
  base.yaml                     TrainConfig の全デフォルト値（第 1 層）
  audio/base.yaml               _base_: ../base.yaml、音声共通のデータパスなど（第 2 層）
  audio/exp/*.yaml              _base_: ../base.yaml、実験ごとに 1 ファイル（第 3 層、さらに別の exp を継承してもよい）
src/
  trainframework/               モダリティに依存しない共通部分
    core/                       ConfigParser、Registry、BaseModel
    diffusion/                  BaseDiffusion 基底クラス + RectifiedFlow + ImprovedMeanFlow
    models/                     FlowDenoiser、ConvField
    losses/                     汎用的な損失関数（masked_mse、masked_l1 など）
    engine/                     train、inference、base、checkpoint、ema、metrics、evaluator
    data/                       samplers、manifest
    utils/                      ファイルのアトミックな保存
  pkgaudio/                     モダリティごとに 1 パッケージ
    train.py                    エントリ：設定を解析し、モデルとデータセットを作り、エンジンを起動
    engine.py                   AudioEngine(BaseEngine)：モダリティ固有の部分だけを上書き（サンプル保存）
    infer.py                    エントリ：resolved_config.yaml + checkpoint を読み、ファイル単位で各 rank に分配
    data/                       Dataset（1 ファイルに 1 つ、config_cls 付き）
    models/                     モデル（単純なものは 1 ファイル、複雑なものはサブディレクトリ。例：models/auk/）
scripts/                        train.sh / infer.sh / _env.sh
tools/                          JSONL マニフェスト生成などの小さなツール
```

共通処理は `trainframework` に置き、モダリティ固有の I/O は `io.py`、前処理や独立した Collator は必要に応じて `processing/` に置きます。

## 2. 共通の規約

### 時間の向き

フレームワーク全体で統一：**t = 0 がデータ、t = 1 がノイズ**、`z = (1 - t) * x + t * eps`、速度 `v = eps - x`、サンプリングは 1 から 0 へ進みます。

多くのリポジトリ（F5-TTS / AuK / 一部の CFM コード）は逆向き（t = 0 がノイズ、t = 1 がデータ、`v = x - eps`）を使っています。その場合は**元のネットワークを変更せず**、モデルの `build_flow_fn` の中で変換します：

```python
def net(z, t, condition_drop_mask=None):
    return -self.transformer(z, time=1 - t, ...)   # 元実装の v' = x - eps、本フレームワークでは v = -v'
```

あわせて元実装の時間分布も変換します。元実装の logit-normal の平均 `m` はここでは `-m` に、元実装の時間グリッド `s`（0→1）はここでは `1 - s` に対応します。

### flow とネットワークのインターフェース

flow（`trainframework/diffusion`）はパラメータを持たず、ネットワークのクロージャ `net` の呼び出し方だけを決めています：

| flow | net のシグネチャ | 戻り値 |
| --- | --- | --- |
| `RectifiedFlow` | `net(z, t, condition_drop_mask=None)` | 速度 v |
| `ImprovedMeanFlow` | `net(z, r, t, w, lo, hi, condition_drop_mask=None)` | `(u, v)` 平均速度と瞬時速度 |

- `t` / `r` / `w` / `lo` / `hi` はすべて `[B]` テンソルです。
- `condition_drop_mask` は `[B]` の bool テンソル（または None）で、そのサンプルの条件を外すこと（CFG 用）を表します。どう「外す」か（ゼロにする、空の embedding に置き換えるなど）はモデルが決めます。
- 条件や mask などは、モデルが `build_flow_fn(...)` の中でクロージャ経由で渡します。flow はそれに関知しません。

よく使うメソッド：

```python
flow = RectifiedFlow.from_config(config)  # 設定 dataclass から同名のフィールドを取る
out = flow.compute_loss(net, x, mask)  # 学習：{"loss", "velocity_loss"}
out = flow.compute_loss(
    net, x, mask, t=0.5, noise=n, training=False
)  # 固定 t での検証損失
z = flow.sample(net, noise, num_steps=16, guidance_scale=2.0)
z = flow.sample(
    net, noise, timesteps=my_grid
)  # 独自の時間グリッド（sway sampling など）、1 -> 0
```

新しい flow（DDPM、consistency など）を追加するには、`BaseDiffusion` を継承して `sample_timesteps` / `sample_time_pairs` / `compute_loss` / `step` を実装し、`@FLOWS.register("名前")` で登録して `trainframework/diffusion/__init__.py` から import します。`FlowDenoiser` と組み合わせる場合は `config_cls`、`bind_backbone`、`generate`、時間特徴の次元とヘッド数なども定義してください。

### モデルのインターフェース

モデルは `trainframework.core.base_model.BaseModel` を継承し、`@MODELS.register()` で登録します：

| メソッド | 呼び出し元 | 説明 |
| --- | --- | --- |
| `forward(batch)` | 学習 / 検証 | スカラーの `loss` を持つ `Mapping`を返す。その他の 0 次元テンソルはログに記録される |
| `predict(item, args, seed)` | `infer.py` | 1 つの入力を推論し、CPU テンソルを返す（音声 `[1, T]`、画像 `[3, H, W]`） |
| `compute_fixed_time_losses(batch, times, seed)` | 任意 | `validation_timesteps` が設定されているとき、各 t の検証損失のリストを返す |
| `generate_validation_samples(batch)` | 任意 | 検証時にサンプルを生成し、`{名前: テンソル}` を返す。`engine.save_samples` が保存する |
| `build_collator()` | 学習の入口 | processor などを使う組み立て処理を独立した callable として返す。 |
| `extract_state(checkpoint, use_ema)` | 重みの読み込み | 外部の辞書形式を `(state_dict, 説明)` に変換する |
| `validation_step(batch, context)` | 任意 | `compute_fixed_time_losses` や通常の forward に優先して検証する |
| `get_metric_weight(batch)` | 任意 | 指標の集計に用いる重み。勾配累積には影響しない |
| `get_optimizer_groups(train_config)` | 任意 | 学習率などを分けたパラメータグループを返す |
| `sample_rate` | 音声 | クラス属性。モデルのサンプリングレートが固定のときに書くと、学習時にデータセットと一致するか確認される |

凍結するサブモジュール（テキストエンコーダ、VAE など）は `requires_grad_(False)` にします。既定では学習可能なパラメータと永続 buffer を保存します。再構築できる凍結モジュールは `checkpoint_exclude_prefixes` で buffer も除外できます。`save_full_state_dict: true` では凍結パラメータも含みます。常に eval モードのままにする必要がある場合（dropout を含むなど）は `train()` を上書きし、その中でそれらのサブモジュールを eval に戻します。`AuKModel.train` を参考にしてください。

### データセットのインターフェース

Dataset は `@DATASETS.register()` で登録し、コンストラクタは `(jsonl_path, config=None, transform=None)` です：

- `BaseDataset` を継承し、`__len__` と `load_sample(index)` を実装します。拡張は `TRANSFORMS` に登録したパイプラインに分離し、学習・検証で別々に構築します。
- `collator(batch)`：任意。モデルに渡す batch の辞書を返す
- `build_batch_sampler(train_config, seed)`：任意。動的 batch のサンプラーを返す（例：長さでまとめる場合は `trainframework.data.samplers.LengthBatchSampler` を使う）
- `durations_seconds`：任意。動的 batch と組み合わせて使う

JSONL 内の相対パスは JSONL があるディレクトリを基準にします（`trainframework.data.manifest.resolve_path`）。

## 3. 設定：dataclass → yaml → コマンドライン

優先順位（低い順）：

1. 入口 dataclass（`AudioTrainArgs` / `ImageTrainArgs` / `TrainConfig`）と、選ばれたクラスの `config_cls` の既定値
2. yaml：`_base_` を先に読み込み、後の `--exp_config` が前のものを上書きする
3. コマンドラインの `--key value`

まず `script.dataset_type` / `script.model_type` を解決し、選択した `config_cls` と必要な `transform` / `flow` / `backbone` の設定を解析します。異なるグループで同じ名前を使えます。例：`dataset: {dropout: 0.1}` と `model: {dropout: 0.3}`、CLI は `--dataset.dropout` と `--model.dropout`。名前が一意な場合だけフラットなキーを使えます。同一ファイルで同じ設定を二重に指定するとエラーになります。

新しいモデルを移植するときにやること：

1. モデルファイルに `@dataclass class XxxConfig` を書き、元リポジトリのハイパーパラメータをすべて移し（デフォルト値 = 元実装で公開されている設定）、クラスに `config_cls = XxxConfig` を書きます。入口側への転記は不要です。
2. `configs/<モダリティ>/exp/<実験>.yaml` を書き、`_base_: ../base.yaml` で継承し、`script.model_type` と `model` グループの各フィールドを書き込み、それぞれに元の名前をコメントします。

学習開始時に、最終的な完全な設定が `output_dir/resolved_config.yaml` に書き出されます（役割ごとのマッピング）。推論はこのファイルをそのまま読むので、推論時にモデルのパラメータを書く必要はありません。新規学習では起動に使った `.sh` も `output_dir/launch.sh` にコピーされます。再開時に登録名、データセット、モデル、optimizer とスケジュールを変更していると、エラーになります。

## 4. エンジン

`BaseEngine.fit()` が担当すること：

- AdamW（8bit も可）、warmup + 線形 / cosine / 定数スケジュール
- 勾配累積と勾配クリッピング
- 学習可能パラメータの EMA（`ParamEMA`、`ema_power` による減衰のウォームアップに対応）
- 動的 batch と、DDP での各 rank の batch 数の揃え
- 定期的な検証、`step_*.pt` / `last.pt` の保存。再開時は読み込み済みの batch 位置と各 rank の乱数状態も復元（現行形式の checkpoint が必要）
- TensorBoard ログ

通常は `pkgxxx/engine.py` で次のメソッドを上書きするだけで十分です：

| メソッド | 用途 |
| --- | --- |
| `save_samples(samples, step)` | `generate_validation_samples` の結果を wav / png として保存する |
| `build_optimizer(params)` | 別のパラメータグループやオプティマイザが必要なとき |
| `build_lr_scheduler(optimizer, total)` | 別の学習率カーブが必要なとき |
| `build_dataloader(dataset, train)` | 特殊な DataLoader が必要なとき |

元リポジトリの学習ループに特殊な処理（GAN の識別器、蒸留の teacher など）がある場合は、モデルの `forward` に書くか `fit` を上書きしてください。`trainframework/engine/base.py` は変更しないでください。

## 5. 推論

`pkgxxx/infer.py` の流れは固定です：`make_jobs` が `(key, item, 出力パス)` のリストを作り、`split_jobs` が各 rank に分配して既存の出力をスキップし、各ジョブに対して `model.predict(item, args, seed)` を呼びます。ジョブの `seed` は実行時の seed と `key` から決まり、GPU 数に依存しません。

新しいモデルに必要な推論パラメータ（生成時間、サンプリング方法など）は モデルの `inference_config_cls` として指定する dataclass に追加します。`predict` は `args` から読み、値が `None` のときはモデル設定のデフォルト値を使います。

## 6. 移植手順チェックリスト

1. **元リポジトリを読む**：ネットワーク、損失、時間のサンプリング、CFG の条件の外し方、サンプラー、データ形式、公開されているハイパーパラメータ、そして元実装の時間の向きを確認します。
2. **ネットワークをコピーする**：`models/<名前>/` の下に置き、元の LICENSE を残します。できるだけ import パスだけを変え、パラメータ名はそのままにすると、元の重みをそのまま読めます。推論高速化用の分岐（KV cache、batch を倍にする CFG など）は削除して構いません。flow の `step` に統一します。
3. **モデルクラスを書く**：`XxxConfig` + `XxxModel(BaseModel)`。`build_flow_fn` で元のネットワークを flow が必要とする `net` に包みます（時間の向きの変換はここで行います）。`forward` は `self.flow.compute_loss` を呼びます。
4. **データセットを書く**：`data/<名前>.py`。元実装の JSONL 形式を読み、`collator` でモデルが必要とするフィールドを出力します。
5. **登録する**：`models/__init__.py`、`data/__init__.py` で import します。入口側へのフィールド追加は不要です。
6. **yaml を書く**：`configs/<モダリティ>/exp/<名前>.yaml`。
7. **推論**：`predict` を実装し、必要ならモデルの `inference_config_cls` を定義します。
8. **一致の確認**（小さなモデルを CPU で動かす）：
   - 同じ入力に対して、新旧の実装の loss の値が一致する（t とノイズを固定）
   - 元の重みを読み込んだあと、欠けている / 余分なキーが 0 個
   - 学習 2 ステップ → 4 ステップまで再開 → 推論、の流れが通る
   - モデルの構成や学習率を変えて再開すると、理由付きでエラーになる
9. **ドキュメントを書く**：`docs/` に `<名前>.md` を書き、元リポジトリのファイルと本フレームワークのファイルの対応、ハイパーパラメータの対応、元実装との違いをまとめます。
