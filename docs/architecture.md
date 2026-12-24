# TrainFramework 训练架构与扩展指南

给维护者和 AI 助手：先确定需求改变的是**样本、网络、训练目标，还是更新策略**。新增模型通常只需改对应模态包、实验 YAML 和测试；不要在通用训练循环中判断具体模型名。本文路径相对仓库根目录。

## 1. 从哪里开始读

| 需求 | 优先查看 | 负责什么 |
| --- | --- | --- |
| 跟一遍训练 | `src/pkgaudio/train.py` 或 `src/pkgimage/train.py`，再看 `src/trainframework/engine/train.py` | 注册组件、入口默认值、创建运行环境与训练对象 |
| 改参数或组件选择 | `src/trainframework/core/{config,registry}.py` | `ConfigParser`、分组、继承、五个注册表 |
| 换数据和组批方式 | `src/<模态包>/data/`、`src/trainframework/data/{manifest,samplers}.py` | 单条样本、JSONL、采样顺序、动态 batch |
| 改输入表示或条件 | `src/<模态包>/models/`、`src/pkgaudio/processing/` | 编解码、条件构建、长音频切块 |
| 加增强或组批器 | `src/trainframework/data/{base_dataset,transforms}.py`、`src/<模态包>/transforms/`、`src/pkgaudio/collators/` | 单样本变换、同步裁剪、批量补齐 |
| 换去噪网络 | `src/trainframework/models/{flow_denoiser,conv_field}.py` | 组合目标与 Backbone；网络本身只预测张量 |
| 改时间、目标或采样 | `src/trainframework/diffusion/{base,rf,imf}.py` | Flow 数学、网络适配、验证能力、积分步骤 |
| 改误差函数 | `src/trainframework/losses/functional.py` | 跨模态的 `masked_mean`、`masked_mse`、`masked_l1` |
| 改优化、验证、恢复 | `src/trainframework/engine/{base,metrics,evaluator,ema,checkpoint}.py` | 更新边界、指标、验证、EMA、训练状态 |
| 加推理参数或输入格式 | 模型的 `inference_config_cls`、模态包 `infer.py`、`src/trainframework/engine/inference.py` | 按模型解析、分发任务、加载权重、保存结果 |

依赖方向：`pkgaudio` / `pkgimage` 使用 `trainframework`，公共包不反向导入模态包。模态 `io.py` 统一处理文件，`engine.py` 主要负责验证样本落盘。`src/pkgllm/__init__.py` **仅占位**，没有模型、数据集、训练或推理入口。

## 2. 一次训练实际如何运行

以 `configs/audio/exp/imf_denoise.yaml` 为例：

1. `scripts/train.sh` 调用 Accelerate 启动 `python -m pkgaudio.train`。也可以直接运行 Python 模块。模态入口导入 `data` 和 `models`，触发注册；`AudioTrainArgs` / `ImageTrainArgs` 提供默认模型、数据集、输出目录。
2. `parse_training_config()` 先读 `script.dataset_type` 和 `script.model_type`，找到注册类的 `config_cls`，再解析数据集和模型声明的子组。用 `parser.component_classes["model"]` 取模型类，`parser.groups["model"]` 取模型配置；入口、训练和数据集配置分别从 `script`、`train` 和 `dataset` 组读取。这个实验得到 `PairedAudioDataset`、`AudioDenoisePipeline`、`AudioDenoiser`、`ConvField` 和 `ImprovedMeanFlow`。
3. `run_training()` 解析数据路径并创建 Accelerator，按 rank 设置随机种子。若已有 `last.pt`，先对比 `resolved_config.yaml`。构建模型并检查固定采样率和 `validation_timesteps`。只有新实验才会加载 `init_checkpoint`。
4. 分别构建训练和验证的 Transform，再注入各自的 Dataset，必要时由模型的 `build_collator()` 提供独立组批器。训练入口计算数据源 SHA-256（默认读清单，目录型 Dataset 提供 `compute_source_hash()`）。新实验由主进程保存解析结果；用脚本启动时还备份 `launch.sh`。
5. `BaseEngine.fit()` 创建优化器、DataLoader 和验证器，检查 batch 布局，用 `accelerator.prepare` 包装模型和优化器，构造 scheduler，恢复训练状态。主进程按配置维护 EMA 和 TensorBoard。
6. `_run_training_loop()` 按 epoch 设置采样顺序，只跳过已消费的索引。每个 microbatch 移至设备，在 autocast 内执行 `output = model(batch)`，用 `output['loss']` 反传。DDP 在累积窗口中间用 `no_sync`，最后同步、裁剪、更新并清梯度；ZeRO 在前向前显式设置累积边界，并在窗口末调用 DeepSpeed 引擎的 `step()`。尾部不足一个窗口时都按实际 microbatch 数求平均。
7. 只有优化器成功更新后才推进 scheduler、全局 `step` 和 EMA。按间隔记录指标、验证、保存 `last.pt` / `step_N.pt`；正常结束也保存 `last.pt`。`max_train_steps` 是全局停止步数，不重新定义按 epoch 计算的学习率曲线。

公共 Engine 只要求可反传的标量损失，不假设模型一定是 Flow。支持单进程、常规 CPU/GPU DDP，以及 `train.zero_stage: 1` 或 `2` 启用的单机 CUDA ZeRO。ZeRO 至少需要两张训练卡，只支持 Adam/AdamW 和 `no` / `bf16`；bf16 使用 Torch autocast，保留 FP32 可训练权重和冻结模块原有的 dtype。DDP 的 `find_unused_parameters` 不适用于 ZeRO；未使用参数按零梯度处理，仍可能受权重衰减影响。不支持 FSDP、ZeRO-3、offload、流式 `IterableDataset` 和 Accelerate 的 dispatch/stateful loader。启动示例见 [README](../README.md#deepspeed-zeroオプション)。

## 3. 配置：继承顺序不变，重名按组消歧

优先级从低到高：**dataclass 默认值 → `_base_` 父文件 → 当前 YAML → 后一个 `--exp_config` 的完整继承链 → CLI**。`_base_` 可以是字符串或列表，路径相对声明它的 YAML；列表从左到右合并。循环引用报错。每一层先把名称映射到完整路径再覆盖，所以父文件的 `batch_size: 4` 和子文件的 `train: {batch_size: 8}` 指向同一字段，反向写法也可以。列表整体替换，不拼接。

```yaml
# 位于 configs/audio/exp/ 下的一个新实验
_base_: ../base.yaml
script:
  model_type: AudioDenoiser
  dataset_type: PairedAudioDataset
  output_dir: outputs/audio_small
train:
  batch_size: 2
  validation_batch_size: ${train.batch_size}
  validation_timesteps: []
dataset:
  sample_rate: 24000
transform:
  type: AudioDenoisePipeline
  segment_seconds: 1.0
  gain_db_range: 0.0
model:
  n_fft: 512
backbone:
  type: ConvField
  hidden_channels: 8
  num_layers: 2
flow:
  type: imf
  fm_ratio: 0.5
```

- `script` 管文件路径和顶层组件名，`train` 管优化与运行，`dataset` / `model` 分别对应所选类。`transform.type` 是 `dataset.transform_type` 的别名；`flow.type`、`backbone.type` 是 `model.flow_type`、`model.backbone_type` 的别名，快照只写一次。选择器建议写显式注册名；普通值的 `${train.batch_size}` 等插值在 CLI 覆盖后解析。
- 当前参与解析的字段仅有一个归属时，可以用扁平的 YAML 字段或 `--batch_size 2`、`--hidden_channels 8` 等 CLI 短名。`--lr`、`--epochs`、`--no_use_ema`、`--validation_timesteps 0.9 0.5 0.1` 也可用。
- **不同组允许同名**。假设新 Dataset 和 Model 均声明 `dropout`，写 `dataset: {dropout: 0.1}` 和 `model: {dropout: 0.3}`，或 `--dataset.dropout 0.1 --model.dropout 0.3`。单写 `dropout` 报错并列出候选；不需要给 dataclass 字段加前缀。这个例子不表示现有去噪数据集已有该参数。
- 同一 YAML 内用扁平和分组方式重复指定同一字段会报错，跨文件覆盖合法。训练拒绝未知字段。若父文件指定 `flow.type: imf`，子文件改为 `rf`，会继承两个算法共有的参数，不继承 iMF 专属的 `flow.fm_ratio`；在 RF 配置里直接写 `fm_ratio` 会报错。推理读取训练快照时跳过不相关的训练、数据、增强和脚本字段，仍检查模型和推理参数。
- `parser.to_dict()` 和 `resolved_config.yaml` 是分组结构。Python 直接构造去噪配置时写 `AudioDenoiserConfig(backbone=ConvFieldConfig(hidden_channels=8, num_layers=2))`。推理额外参数从 `parser.groups['infer']` 取。

可选的固定子配置无需注册表。例如模型有一组独立的损失权重，可在模型配置 dataclass 里声明 `loss: LossConfig = field(default_factory=LossConfig, metadata={'group': LossConfig})`，在 YAML 顶层写 `loss: {weight: 0.2}`，模型通过 `config.loss.weight` 读取。子组名必须唯一；目前解析一层子组，不是任意深度的对象工厂。

## 4. Dataset、Transform 和 Collator

`Sampler 选索引 → Dataset.load_sample 读一条 → Transform 处理整条样本 → Collator 组批 → Model 编码 → Flow 计算目标`。DataLoader 实际通过 `BaseDataset.__getitem__` 调用读取和变换，不要在 `load_sample` 中再调一次 Transform。

- **Dataset** 实现 `__len__` 和 `load_sample(index)`，通过 `read_jsonl`、`resolve_path` 读取清单和媒体，检查配对完整性。音频超过允许长度差时报错，否则截到共同长度；图片尺寸必须相同。直接用 Python 构造 Dataset 时，`transform=None` 表示取原样，不会自动读取配置构建增强。
- 离线音频增强可用 `DirectoryPairedAudioDataset`：按可配置的 `_input_` / `_gt_` 关键字在同一目录匹配 WAV，复用音频 Transform 和 Collator。使用 `--train_dir` / `--val_dir`，无需 JSONL。详见 [离线配对音频 iMF](imf_se_offline.md)。
- **Transform** 接收并返回整个样本字典，保留其他元数据。配对变换只抽一次随机数，同步处理 `source`、`target` 和对应的 `mask`。只想破坏输入的增强则只改 `source`。使用 worker 的 Torch CPU 随机数，不在这里做 GPU 操作、STFT、VAE/Qwen 编码、Flow 加噪或 CFG 条件丢弃。
- `AudioDenoisePipeline` 训练时随机裁剪并对两路施加相同增益，验证从开头截取且不加增益；`segment_seconds: 0` 保留全长。`ImageDenoisePipeline` 在右侧和底部复制边缘并标记无效区域，训练随机裁剪和水平翻转，验证居中裁剪。AuK 暂不配置增强。
- **Collator** 接收样本列表。`pkgaudio/collators/paired_audio.py` 按变换后的实际长度补齐并返回 `lengths`；图像使用默认堆叠。可给 Dataset 设置 `collator`；需要 tokenizer 或 processor 时，由模型的 `build_collator()` 返回独立对象覆盖它，不把模型传到 worker。
- 动态组批在读取前完成。改变长度的算子须实现 `estimate_length(length)`，按输入单位给出保守上界，不能读取媒体或消耗随机数。音频单位是秒，裁剪上限为 `round(segment_seconds * sample_rate) / sample_rate`。`Compose` 逐级推算；`RandomApply` 在两种结果都有可能时取较大值。清单的 `duration` 也必须准确。
- 固定 batch 训练使用 `EpochRandomSampler`，用 `seed + epoch` 生成顺序，并丢弃不完整的尾批。动态 batch 在 Dataset 实现 `build_batch_sampler(train_config, seed)`，返回可重复迭代、长度稳定的索引批次，或 `None`。`LengthBatchSampler` 支持按实际总长度或 padding 后的长度计预算。`EvenRankBatchSampler` 截去不能平均分配的尾批；不要在自定义 sampler 里重复按 rank 切分。
- 音频 batch：`source/target [B,1,T]`、`lengths [B]`。`AudioDenoiser.prepare_flow_inputs` 做 STFT，返回 `target, condition [B,2,F,N]` 和 `[B,1,1,N]` 布尔 mask。图像是 `[B,3,H,W]` 与 `[B,1,H,W]` mask。`True` 表示有效，padding 不应参与损失。
- AuK 是不同的路径：`AuKDataset` 解析 messages，`collators/auk.py` 的 `AuKCollator` 构建文本输入和补齐音频。`AuKModel` 组合冻结的 Qwen、VAE 和可训练 Flux2Edit；不强行复用同形状去噪 Backbone。详见 [AuK 说明](auk.md)。

## 5. 模型、训练目标和 Loss 各做什么

`forward(batch)` 返回 `Mapping`，其中 `loss` 必须是带梯度的零维 Tensor。其他零维 Tensor 用于日志。内置模型直接返回普通字典。不要在模型内调用 `backward()`、`optimizer.step()` 或手动除以累积步数。

| 要实现的内容 | 放置位置 |
| --- | --- |
| 通用、无模型语义的数学误差 | `trainframework/losses/`，如按有效元素归一化的 MSE / L1 |
| RF 速度目标、iMF 的 JVP 和自适应加权 | `trainframework/diffusion/<算法>.py` 的 `compute_loss()`，与采样约定一起维护 |
| 只在某一模态复用的频谱或感知损失 | 需要时创建 `pkgaudio/losses/` 或 `pkgimage/losses/` |
| 多项损失的组合、权重及分项日志 | 简单情况放在 `forward`，复杂情况放在 `models/<模型>/criterion.py` |
| 梯度同步、反向传播、裁剪、优化和日志聚合 | `trainframework/engine/`，不写具体损失公式 |

`get_metric_weight(batch)` 只改变日志和验证的加权分母。默认按样本数，RF 去噪按有效像素或帧数，iMF 按样本数，AuK 按有效目标 latent 帧数。每个标量分别汇总 `sum(value * weight) / sum(weight)`。训练日志对应被记录的那次更新的累积窗口；梯度仍按 microbatch 平均，**不是**跨 rank 的全局 token 加权训练。

## 6. 如何加模块

### A. 加 Dataset 和普通非 Flow 模型

下面两段是最小训练示例，分别放在 `src/pkgimage/data/scalar.py` 和 `src/pkgimage/models/scalar.py`。它们用标量演示接口，不是仓库内已注册的功能。JSONL 每行如 `{"x": 2.0, "y": 3.0}`。

```python
from dataclasses import dataclass
import torch
from trainframework.data.base_dataset import BaseDataset
from trainframework import DATASETS
from trainframework.data.manifest import read_jsonl


@dataclass
class ScalarDatasetConfig:
    scale: float = 1.0


@DATASETS.register()
class ScalarDataset(BaseDataset):
    config_cls = ScalarDatasetConfig

    def __init__(self, jsonl_path, config, transform=None):
        super().__init__(transform)
        _, self.rows = read_jsonl(jsonl_path)
        self.scale = config.scale

    def __len__(self):
        return len(self.rows)

    def load_sample(self, index):
        row = self.rows[index]
        return {k: torch.tensor([float(row[k]) * self.scale]) for k in ("x", "y")}
```

```python
from dataclasses import dataclass
from torch import nn
from trainframework import MODELS
from trainframework.core.base_model import BaseModel
from trainframework.losses import masked_l1


@dataclass
class ScalarConfig:
    scale: float = 1.0


@MODELS.register()
class ScalarModel(BaseModel):
    config_cls = ScalarConfig

    def __init__(self, config):
        super().__init__()
        self.scale = config.scale
        self.proj = nn.Linear(1, 1)

    def forward(self, batch):
        mae = masked_l1(self.proj(batch["x"]), batch["y"])
        return {"loss": self.scale * mae, "mae": mae.detach()}
```

在 `data/__init__.py` 和 `models/__init__.py` 分别导入这两个类，否则装饰器不会执行。重依赖模型可用 `MODELS.register_lazy('名称', '包.模块:类名')`，只在选中时加载。新建 `configs/image/exp/scalar.yaml`，继承 `../base.yaml`，而不是继承带有去噪专属字段的实验：

```yaml
_base_: ../base.yaml
script:
  train_jsonl: data/scalar/train.jsonl
  output_dir: outputs/scalar
  dataset_type: ScalarDataset
  model_type: ScalarModel
dataset: {scale: 2.0}
model: {scale: 0.5}
train: {batch_size: 2, validation_timesteps: []}
```

此例不需要改 Engine。若只想改优化器参数组，在模型实现 `get_optimizer_groups(train_config)`，返回 PyTorch 参数组列表，确保每个待训练参数只出现一次。只有新的更新规则（例如交替更新两个优化器）才考虑专用 Engine。

### B. 换 Backbone，保留已有 RF / iMF

1. 通用网络放 `trainframework/models/`，模态专属网络放入对应模态包。写配置 dataclass，类用 `@BACKBONES.register()` 和 `config_cls`，在解析前导入注册模块。
2. 实现 `build(cls, config, in_channels, flow)` 类方法。根据 `flow.time_feature_dim` 和 `flow.num_output_heads` 构建网络，不要判断 `flow` 的具体类。`forward(z, condition, time_features)` 接收 `[B,D]` 时间特征，返回按 head 排列的序列，每项与 `z` 同形状。
3. RF 用 1 维时间和一个速度头；iMF 用 `(t, t-r, w-1, lo, hi)` 和 `(u, v)` 两个头。确认网络算子支持 `torch.func.jvp` 后才声明 `supports_jvp = True`。只通过普通 backward 不代表支持 JVP。
4. 在 YAML 中写 `backbone: {type: MyField, ...}`。保留原网络时不要随意改 `self.backbone` 或其子模块名，否则已有 checkpoint 的参数键会改变。

**梯度检查点（激活重计算）。** 音频、图像的 RF + `ConvField` 默认关闭。在 YAML 写 `model: {gradient_checkpointing: true}`，或传 `--model.gradient_checkpointing true`，就会在有梯度的训练前向中对残差块启用非重入式 checkpoint；验证和推理不走这条路径。新 Backbone 可实现 `enable_gradient_checkpointing()`，在自己的网络块上管理重计算；没有实现的 Backbone，以及当前声明 `requires_jvp = True` 的 Flow（如 iMF），都在解析配置时拒绝开启。从 RF 配置继承切换到 iMF 时，如果父配置开启了该选项，须显式覆盖 `model.gradient_checkpointing: false`。AuK 保留已有实现和默认值（开启，每 4 层选一层），无需给 Qwen 或 VAE 加额外包装。这不是 `last.pt` 的保存开关；同目录续训需保持模型配置一致。

### C. 新增 Flow / MeanFlow 变体

从 `diffusion/rf.py` 或 `imf.py` 的接口开始，不要在 `FlowDenoiser` 里加模型名分支。当前只实现 `rf` 和 `imf`，未单独实现其他 MeanFlow 算法。

- `@FLOWS.register('my_flow')`，实现 `config_cls`、构造函数以及 `sample_timesteps` / `sample_time_pairs`、`compute_loss`、`step`；在 `diffusion/__init__.py` 导入。默认 `from_config` 只传递与构造函数同名的字段。
- 接入 `FlowDenoiser` 时声明 `time_feature_dim`、`num_output_heads`、`requires_jvp`、`supports_fixed_time_validation`、`reduction`（`samples` 或 `elements`），实现 `bind_backbone(backbone, condition)` 和 `generate(net, noise, num_steps, guidance_scale, guidance_start_time, guidance_end_time)`。支持固定时间才实现 `compute_fixed_time_losses(net, x, mask, times, seed)`。
- 统一约定：`t=0` 是数据，`t=1` 是噪声，`z=(1-t)x+tε`，`v=ε-x`，采样从 1 到 0。外部网络方向相反时，在模型适配层同时转换时间和速度符号，参考 `AuKModel.build_flow_fn`。
- RF 的 `net(z,t,condition_drop_mask=None)` 返回 `v`；iMF 的 `net(z,r,t,guidance_scale,guidance_start_time,guidance_end_time,condition_drop_mask=None)` 返回 `(u,v)`，用 JVP 求 `u+(t-r)du/dt`。iMF 的验证设 `train.validation_timesteps: []`；从 RF 实验继承时要显式清掉旧时间列表。

### D. 新增样本增强或替换完整 Pipeline

仅添加算子时，实现 `__call__(sample)`，直接放进相应模态的 `transforms/paired.py` 中的组合列表即可。只有需要通过配置切换的整条 Pipeline 才注册。以下例子在训练时以一定概率改变成对波形的增益，不做裁剪：

```python
from dataclasses import dataclass
from trainframework import TRANSFORMS
from trainframework.data.transforms import Compose, RandomApply
from pkgaudio.transforms.paired import RandomGain


@dataclass
class GainOnlyConfig:
    gain_db_range: float = 3.0
    gain_prob: float = 0.5


@TRANSFORMS.register()
class GainOnlyPipeline(Compose):
    config_cls = GainOnlyConfig

    def __init__(self, config, training, dataset_config):
        gain = RandomApply(RandomGain(config.gain_db_range), p=config.gain_prob)
        super().__init__([gain] if training else [])
```

在解析前导入注册模块。新 Dataset 的配置需要声明 `transform_type: str = "GainOnlyPipeline"` 和 `transform: object = field(default=None, metadata={"registry": TRANSFORMS})`（`field` 来自 `dataclasses`）。已有的 `PairedAudioDataset` 已声明这两个字段，直接在子 YAML 写 `transform: {type: GainOnlyPipeline, gain_prob: 0.8}` 即可。`dataset_config` 提供采样率等只读上下文，不要重复配置。训练入口分别传 `training=True` 和 `False`。

例如给原音频实验加 `--transform.segment_seconds 2 --transform.gain_db_range 3`，或在图像实验中加 `--transform.horizontal_flip_prob 0.25`。只在名称唯一时能省略组名。增强配置随快照保存，修改后不能在原目录直接续训；推理不会运行训练增强。参见 `tests/test_transforms.py`。

## 7. 验证、保存和推理

**验证。** 需提供 `script.val_jsonl`，并设置 `train.validate_every_steps > 0`。`Evaluator` 按完整 batch 分给各 rank，不补重复样本。先同步 DDP / ZeRO buffer，再用解包模型验证，所以自定义钩子不能假设各 rank 调用次数一致。ZeRO 也会在 `prepare` 后同步 buffer（DeepSpeed 只同步参数）。优先调用 `validation_step(batch, context)`，返回含标量 `loss` 的 Mapping；`context` 提供 `step, batch_index, seed, times, rank, world_size`。否则有 `validation_timesteps` 时调用 `compute_fixed_time_losses(batch, times, seed)`，每个时间返回一个标量；没有则执行普通 forward。验证用当前模型而非 EMA。主进程可对第一批调用 `generate_validation_samples`，交给模态 Engine 的 `save_samples`。验证后恢复训练模式和主进程/各 rank 的随机数状态。

**恢复或初始化。** 相同 `output_dir` 有 `last.pt` 时自动续训，要求存在 `resolved_config.yaml`。检查模型、数据、训练清单、种子、批次布局、进程数、累积、优化器和学习率计划等；可以改变日志/保存间隔和 `max_train_steps`。要换数据或学习率做新实验，用**新目录**和 `--init_checkpoint <权重>`，不恢复优化器。

`CheckpointManager` 原子保存模型、EMA（若有）、优化器、scheduler、scaler、步数、epoch、已消费 batch 和各 rank 的 Python / NumPy / Torch CPU / 当前 CUDA 随机状态。默认模型部分为可训练参数及持久 buffer；可用 `checkpoint_exclude_prefixes = ('vae.', 'text_encoder.')` 排除能从外部恢复的冻结模块，不可排除可训练参数。`--save_full_state_dict true` 包括冻结权重。续训需要当前版本的完整训练快照；缺少版本、各 rank 的 RNG 或必需的 buffer 时会报错。仅加载外部权重请使用 `init_checkpoint`。`num_workers=0` 的随机数据续训有精确对照测试；不能据此保证多 worker 预取、非确定性 GPU 算子或变化的媒体内容逐位重现。JSONL 数据源的摘要检查清单而非媒体内容；离线配对目录则检查配对文件名、大小和修改时间。

ZeRO 的各 rank 先把优化器及 FP32 主权重写入 `deepspeed_last/<唯一 tag>/`，rank 0 再原子替换包含模型、EMA、scheduler、位置、各 rank RNG 和 tag 的 `last.pt`。旧分片只在替换成功后删除；写入中断不会损坏上一份可用的训练快照。续训要求同一 ZeRO 阶段和进程数；旧 DDP 快照缺少 `zero_stage` 时按 0 处理，不支持 DDP 与 ZeRO 的优化器状态互转。`step_N.pt` 不带优化器分片，和 `last.pt` 一样可供推理或初始化，但不能用于 ZeRO 续训。

**推理。** `BaseModel.read_state` 读取 `.safetensors`、普通 state dict 或框架 `.pt`。需要适配外部字典时覆盖 `extract_state(checkpoint, use_ema)`，返回 `(state_dict, 来源描述)`，不要再次读取文件。`use_ema` 启用时以 EMA 覆盖对应模型参数，保留其余 buffer。

1. 模型设置 `inference_config_cls = MyInferenceConfig`，把生成步数等放在独立 dataclass，使用 `--infer.num_steps 4` 或唯一短名。不要把模型专属字段堆进入口 `BaseInferenceArgs`。
2. 模态 `make_jobs(source, output, model_cls)` 返回 `(key, item, dst)` 列表；`key` 要稳定，`dst` 要唯一且在输出目录内。普通音频接受目录或 JSONL，AuK 用 `input_format = 'messages'`，图片接受目录。
3. `run_inference` 分配任务、跳过已完成输出、每进程加载一次模型，调用 `predict(item, inference_config, seed)`。种子由运行种子与 `key` 得出；额外随机过程也要使用它。`save_output` 负责格式与原子保存。已有模态分别返回 CPU `[1,T]` 音频或 `[3,H,W]` 图像。全新模态还需提供自己的入口和脚本路由。

## 8. 最小验证与提交前检查

从仓库根目录执行。训练示例需要准备好对应 JSONL 和至少一个完整训练 batch；测试套件无需用户数据或 AuK 大权重。

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -v

# 需要 DeepSpeed 和两张 CUDA GPU；AuK 用例还需要 x_transformers（auk extra）
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_deepspeed.py -v

# 单进程小模型；改成 --max_train_steps 4 再执行一次以验证恢复
PYTHONPATH=src python -m pkgaudio.train \
  --exp_config configs/audio/exp/imf_denoise.yaml \
  --train_jsonl data/audio/train.jsonl --val_jsonl data/audio/val.jsonl \
  --train.batch_size 2 --num_workers 0 --backbone.hidden_channels 4 --num_layers 1 \
  --flow.fm_ratio 0 --log_every_steps 1 --validate_every_steps 1 --max_train_steps 2 \
  --output_dir outputs/smoke_audio

PYTHONPATH=src python -m pkgaudio.infer \
  --exp_config outputs/smoke_audio/resolved_config.yaml --checkpoint_path outputs/smoke_audio/last.pt \
  --input data/audio/noisy --inference_output_dir outputs/smoke_enhanced --infer.num_steps 1

# 已配置 GPU 和图像清单时
NUM_GPUS=1 bash scripts/train.sh configs/image/exp/rf_denoise.yaml
```

交给 AI 添加模块时，要求它说明并验证以下几点：

- [ ] 注册导入发生在解析前；可选依赖不会阻塞未选用该模型的实验；公共框架不导入模态包。
- [ ] 新配置能从父文件继承，用限定名覆盖，保存后重读一致；重名短键报错并提示归属。
- [ ] 用最小 batch 检查形状、mask、标量 loss、梯度和采样，iMF 需实际跑 JVP。迁移旧实现要同权重、同随机输入比较 loss 和梯度。
- [ ] 正常训练、验证、保存、续训、推理均能运行；错误的结构或数据不能静默续训。新增分布式逻辑时验证不等长验证集和尾批。
- [ ] 为新行为补 `tests/` 回归测试，标明实际跑过的设备、依赖与未覆盖边界。外部网络移植另见 [迁移指南](migration.md)。

## 9. 变量、函数与配置命名规范

**框架层写工程语义，模型层写深度学习语义，算法层保留论文符号。** 例如，引擎里写 `should_step_optimizer`，模型里写 `target, condition, valid_mask`，进入 iMF 公式后保留 `z, r, t, u, v, du_dt`。不要为了统一长度把数学公式改得难以对照论文。

| 场景 | 约定与示例 |
| --- | --- |
| 类、函数、常量 | 类用 `PascalCase`，变量和函数用 `snake_case`，常量和注册表用 `UPPER_CASE`，如 `BaseDataset`、`load_sample`、`TRANSFORMS`。 |
| 类与实例 | 用 `model_cls` / `model`、`config_cls` / `config`；多组配置并存时写 `train_config`、`dataset_config`。不要把配置缩成 `cfg`，避免与 Classifier-Free Guidance 混淆。 |
| 操作与返回值 | `build_` 构造，`load_` / `save_` 读写，`parse_` / `resolve_` 解析或消歧，`prepare_` 整理输入，`compute_` 计算，`sample_` 采样，`generate_` 生成，`validate_` 检查，`iter_` 迭代。 |
| 布尔量 | 优先 `is_`、`has_`、`should_`、`use_`、`supports_`、`requires_`，如 `is_last_batch`、`should_log`、`requires_jvp`。 |
| 数量、单位、映射 | `num_layers` 是数量，`batch_idx` 是索引，`global_step` 计成功的优化器更新。区分 `segment_seconds`、`segment_samples`、`num_latent_frames`、`gain_db`；映射按值和键命名，如 `parent_by_group`。 |
| 网络与算法 | 区分 `in_channels` 与 `hidden_channels`，区分 `guidance_scale` 与 `guidance_start_time` / `guidance_end_time`。`lr`、`ema`、`ddp`、`rng`、`jvp`、`stft`、`vae`、`eps`、`dim` 等通用缩写可以保留。 |

新增配置以 dataclass 字段为准，同步 YAML、CLI、脚本、快照检查、测试和文档。更新间隔写清单位，例如 `log_every_steps`。修改 `nn.Module` 属性会改变权重键；外部网络的关键字和权重路径以原接口为准，在适配层转换。
