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
MULTI_GPU=
if ((NUM_GPUS > 1)); then MULTI_GPU=--multi_gpu; fi

accelerate launch --num_processes "$NUM_GPUS" --num_machines 1 ${MULTI_GPU:+$MULTI_GPU} --mixed_precision "$MIXED_PRECISION" \
	-m "pkg${modality}.train" "${EXP_ARGS[@]}" "$@"
