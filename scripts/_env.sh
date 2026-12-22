# train.sh / infer.sh で共通の環境変数（source して使う）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NUM_GPUS=${NUM_GPUS:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)}
MIXED_PRECISION=${MIXED_PRECISION:-no}  # V100 は fp32（no）か fp16。A100/H100 は bf16 も使える

# キャッシュと一時ファイルは容量に余裕のある場所に置く
CACHE_ROOT=${CACHE_ROOT:-/cache/$USER}
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/huggingface"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export TORCH_HOME="$CACHE_ROOT/torch"
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TORCH_HOME"

export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
