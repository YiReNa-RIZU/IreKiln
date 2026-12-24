"""DeepSpeed ZeRO-1 / ZeRO-2 の設定と分散処理。"""

import os

import torch
from accelerate import DistributedType


def build_deepspeed_plugin(train_config):
    if not train_config.zero_stage:
        return None

    precision = os.environ.get("ACCELERATE_MIXED_PRECISION", "no").lower()
    if precision not in ("no", "bf16"):
        raise ValueError(f"ZeRO の精度は no / bf16 のみです: {precision}")
    if (
        os.environ.get("ACCELERATE_USE_CPU", "false").lower()
        in ("1", "true", "yes", "on")
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("ZeRO には CUDA が必要です。CPU には対応していません")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size))) != world_size:
        raise RuntimeError("ZeRO は単一ノードのみ対応しています")
    if not 2 <= world_size <= torch.cuda.device_count():
        raise RuntimeError(
            "ZeRO には学習用 CUDA GPU が 2 枚以上必要です。"
            "GPU EMA で学習用 GPU が不足する場合は --ema_on_cpu true を指定してください"
        )

    from accelerate.utils import DeepSpeedPlugin, is_deepspeed_available

    if not is_deepspeed_available():
        raise ImportError("ZeRO には DeepSpeed が必要です: pip install '.[deepspeed]'")
    if (
        precision == "bf16"
        and torch.version.hip is None
        and any(
            torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(world_size)
        )
    ):
        raise ValueError(
            "ZeRO の bf16 には全学習 GPU の bf16 対応が必要です。MIXED_PRECISION=no を指定してください"
        )

    return DeepSpeedPlugin(
        hf_ds_config={
            # 動的 batch でも、この値は DeepSpeed の統計にのみ使われる。
            "train_micro_batch_size_per_gpu": train_config.batch_size,
            "gradient_accumulation_steps": train_config.gradient_accumulation_steps,
            "gradient_clipping": train_config.max_grad_norm,
            "zero_optimization": {
                "stage": train_config.zero_stage,
                "overlap_comm": False,
                "reduce_bucket_size": 50_000_000,
                "allgather_bucket_size": 50_000_000,
            },
            "fp16": {"enabled": False},
            "bf16": {"enabled": False},
            "torch_autocast": {
                "enabled": precision == "bf16",
                "dtype": "bfloat16",
                "lower_precision_safe_modules": [],
            },
        },
        zero3_init_flag=False,
    )


def training_precision(accelerator):
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        # Accelerate は DeepSpeed のネイティブ精度のみを mixed_precision に反映する。
        config = accelerator.state.deepspeed_plugin.deepspeed_config
        if config["torch_autocast"]["enabled"]:
            return "bf16"
    return accelerator.mixed_precision


def training_autocast(accelerator):
    if (
        accelerator.distributed_type == DistributedType.DEEPSPEED
        and training_precision(accelerator) == "bf16"
    ):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return accelerator.autocast()


@torch.no_grad()
def broadcast_buffers(model):
    for buffer in model.buffers():
        contiguous = buffer.contiguous()
        torch.distributed.broadcast(contiguous, src=0)
        if contiguous is not buffer:
            buffer.copy_(contiguous)
