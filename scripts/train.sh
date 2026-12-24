#!/usr/bin/env bash
# 使い方: bash scripts/train.sh [audio|image] <exp.yaml> [--key value ...]
#   パスに /image/ が含まれれば自動で image、それ以外は audio。EXP2=差分.yaml で設定をもう 1 層重ねられる。
set -euo pipefail
# 実験別のラッパーを使うときは、ラッパー側で TRAIN_LAUNCH_SCRIPT に自身の絶対パスを入れてからこのスクリプトを呼ぶ
export TRAIN_LAUNCH_SCRIPT="$(realpath -- "${TRAIN_LAUNCH_SCRIPT:-${BASH_SOURCE[0]}}")"
cd "$(dirname "$0")/.."
env_file=${ENV_FILE:-scripts/_env.sh}
if [[ $env_file != /* ]]; then env_file=./$env_file; fi
if [[ ! -f $env_file || ! -r $env_file ]]; then
	printf 'Environment file is not a readable file: %s\n' "$env_file" >&2
	exit 1
fi
source "$env_file"

case "${1:-}" in
audio | image)
	modality=$1
	shift
	;;
*/image/*) modality=image ;;
*) modality=audio ;;
esac
EXP=${1:?"使い方: bash scripts/train.sh [audio|image] <exp.yaml> [--key value ...]"}
shift
EXP_ARGS=(--exp_config "$EXP")
if [[ -n "${EXP2:-}" ]]; then EXP_ARGS+=(--exp_config "$EXP2"); fi
GPU_EMA=$(python - "$modality" "${EXP_ARGS[@]}" "$@" <<'PY'
import sys
from contextlib import redirect_stdout
from importlib import import_module

from trainframework.engine.ema import ema_enabled, ema_on_cpu
from trainframework.engine.train import parse_training_config

modality = sys.argv[1]
with redirect_stdout(sys.stderr):
    entry = import_module(f"pkg{modality}.train")
    config = parse_training_config(getattr(entry, f"{modality.title()}TrainArgs"), sys.argv[2:])
train = config.groups["train"]
print(int(ema_enabled(train, config.component_classes["model"]) and not ema_on_cpu(train)))
PY
)
if [[ -z "$GPU_EMA" ]]; then exit 0; fi

unset TRAINFRAMEWORK_EMA_CUDA_INDEX ACCELERATE_TORCH_DEVICE
if ((GPU_EMA)); then
	IFS=, read -r -a visible_devices <<< "$CUDA_VISIBLE_DEVICES"
	ema_index=$((${#visible_devices[@]} - 1))
	if ((ema_index < 1)); then
		printf 'GPU EMA には 2 枚以上の CUDA GPU が必要です。--ema_on_cpu true または --use_ema false を指定してください。\n' >&2
		exit 1
	fi
	# Accelerate は先頭から rank を割り当てるため、EMA 専用 GPU を末尾へ移す。
	export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES#*,},${visible_devices[0]}"
	export TRAINFRAMEWORK_EMA_CUDA_INDEX=$ema_index ACCELERATE_USE_CPU=false
	if ((NUM_GPUS > ema_index)); then NUM_GPUS=$ema_index; fi
fi

MULTI_GPU=
if ((NUM_GPUS > 1)); then
	MULTI_GPU=--multi_gpu
	export ACCELERATE_USE_CPU=false
fi

accelerate launch --num_processes "$NUM_GPUS" --num_machines 1 ${MULTI_GPU:+$MULTI_GPU} --gpu_ids all --mixed_precision "$MIXED_PRECISION" \
	-m "pkg${modality}.train" "${EXP_ARGS[@]}" "$@"
