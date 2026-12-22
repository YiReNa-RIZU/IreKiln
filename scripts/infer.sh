#!/usr/bin/env bash
# 使い方: bash scripts/infer.sh {audio|image} 学習の出力ディレクトリ 入力(ディレクトリか .jsonl) 出力ディレクトリ [--key value ...]
#   既定では <学習の出力ディレクトリ>/last.pt を使う。ほかの重みは CKPT=.../step_10000.pt で指定する。
set -euo pipefail
cd "$(dirname "$0")/.."
env_file=${ENV_FILE:-scripts/_env.sh}
if [[ $env_file != /* ]]; then env_file=./$env_file; fi
if [[ ! -f $env_file || ! -r $env_file ]]; then
    printf 'Environment file is not a readable file: %s\n' "$env_file" >&2
    exit 1
fi
source "$env_file"

if [[ $# -lt 4 || ( $1 != audio && $1 != image ) ]]; then
    echo "使い方: bash scripts/infer.sh {audio|image} 学習の出力ディレクトリ 入力 出力ディレクトリ [--key value ...]" >&2
    exit 2
fi
modality=$1
run=$2
input=$3
output=$4
shift 4
CKPT=${CKPT:-$run/last.pt}
MULTI_GPU=
if (( NUM_GPUS > 1 )); then MULTI_GPU=--multi_gpu; fi

accelerate launch --num_processes "$NUM_GPUS" --num_machines 1 ${MULTI_GPU:+$MULTI_GPU} --mixed_precision "$MIXED_PRECISION" \
  -m "pkg${modality}.infer" --exp_config "$run/resolved_config.yaml" --checkpoint_path "$CKPT" \
  --input "$input" --inference_output_dir "$output" "$@"
