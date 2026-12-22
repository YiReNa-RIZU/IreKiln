# 离线配对音频 iMF

使用 `configs/audio/exp/imf_se_offline.yaml` 训练单步音频增强。此任务直接读取离线波形对，不在线合成噪声，也不需要 JSONL。

## 准备数据

训练目录和可选的验证目录采用相同格式；每个目录内放齐该数据划分的输入和真值：

```text
train/
  speaker01_input_0001.wav
  speaker01_gt_0001.wav
  speaker02_input_0002.wav
  speaker02_gt_0002.wav
val/
  speaker03_input_0001.wav
  speaker03_gt_0001.wav
```

`DirectoryPairedAudioDataset` 只扫描当前层的 WAV（扩展名不区分大小写）。`_input_` 是模型条件，`_gt_` 是训练目标。关键字区分大小写，且必须只出现一次；替换关键字后，前缀和后缀都必须完全一致。没有关键字的文件会忽略；缺对、重复或同时含两个关键字会报错，不会静默漏掉样本。沿用现有单声道加载和重采样，默认要求重采样后长度相等；放宽时设置 `dataset.max_length_offset_samples`，允许范围内截到共同长度。模型不会自动做时间对齐。

## 启动训练和推理

从项目根目录执行训练，可省略 `--val_dir`。按实际设备调整 `NUM_GPUS` 和 `CUDA_VISIBLE_DEVICES`；下面以单卡为例：

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 MIXED_PRECISION=no bash scripts/train.sh configs/audio/exp/imf_se_offline.yaml \
  --train_dir /path/to/train --val_dir /path/to/val \
  --output_dir outputs/audio_imf_se
```

如文件名改为 `speaker01_degraded_0001.wav` 和 `speaker01_reference_0001.wav`，额外传入 `--dataset.input_keyword _degraded_ --dataset.gt_keyword _reference_`，或修改 YAML：

```yaml
dataset:
  input_keyword: _degraded_
  gt_keyword: _reference_
```

`train_dir` 和 `val_dir` 是该任务的目录入口，不与 `train_jsonl` / `val_jsonl` 混用。复用同一输出目录即可续训；训练目录和配对配置须一致。续训通过配对相对文件名、大小和纳秒修改时间检测数据变化，不逐个读取音频内容来计算哈希。`dataset.max_batch_seconds` 默认为 0（固定 batch）；设为正值后，通过 WAV 头信息与裁剪上限估算动态组批。

推理时给只含待增强音频的目录（不要把 GT 一并交给推理入口）：

```bash
PYTHONPATH=src python -m pkgaudio.infer \
  --exp_config outputs/audio_imf_se/resolved_config.yaml \
  --checkpoint_path outputs/audio_imf_se/last.pt \
  --input /path/to/input_wavs --inference_output_dir outputs/audio_imf_se/enhanced \
  --num_steps 1 --chunk_seconds 2.04 --chunk_overlap_seconds 0.25
```

## 与 MeanFlowSE 的关系

参考 [MeanFlowSE 论文](https://arxiv.org/abs/2509.14858)和[官方代码](https://github.com/liduojia1/MeanFlowSE/tree/6e0fe649e9916046ca1147343fb4a2fb69f87e19)：

- **输入与网络**：16 kHz，Hann 窗和 510 点 FFT，128 点 hop，长样本裁剪到 2.04 秒（256 个 STFT 帧）。用输入波形的峰值同时归一化输入和 GT，推理后恢复尺度。复数频谱用 `0.15 * |S|^0.5` 压缩振幅，保留相位。`AudioSpectrogramUNet` 是从头实现的 NCSN++ 风格 U-Net：多尺度残差块、Fourier 时间嵌入、跳连和瓶颈注意力。默认 64 通道、5 个尺度，比上游 128 通道、7 个尺度更小；输出头由现有 `imf` 决定。
- **训练参数**：参考官方脚本用 FP32、每设备 batch 2、150 epoch、梯度裁剪 1.0、8 个 DataLoader worker，并使用官方模型配置的 Adam、学习率 `1e-4`、EMA `0.999`。框架仍按步调度保存和验证。
- **并非论文复现**：使用本框架双头 iMF 的路径、采样和 `torch.func.jvp` 损失，未移植上游条件路径、有限差分 JVP 或 MeanFlow curriculum。因此不兼容上游权重，也不把它的指标视为本任务的预期值。`model.gradient_checkpointing` 保持关闭。
