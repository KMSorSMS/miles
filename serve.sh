#!/bin/bash
set -eo pipefail

cd /src/miles

# 用法：bash serve.sh [权重目录 [Tinker 模型 ID [Miles 预设名]]]
model_dir=${1:-/mnt/qjh002/models/yzwliam/Qwen3.8-27B}
model_name=$(basename -- "$model_dir")
tinker_model=${2:-Qwen/$model_name}
model_type=${3:-${model_name,}}
run_dir=/service/seta-${model_name,,}

echo "model_dir=$model_dir"
echo "model_name=$model_name"
echo "tinker_model=$tinker_model"
echo "model_type=$model_type"
echo "run_dir=$run_dir"

mkdir -p "$run_dir/checkpoints"

export PYTHONPATH=/src/miles:/src/sglang/python:/src/sglang/radix_transfer_plugins:/root/Megatron-LM
export RAY_ADDRESS=172.31.32.2:6379
export MILES_RAY_GPU_ROLE_LABEL=miles-role
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/service/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled NO_PROXY='*' no_proxy='*'

model_args_text=$(/opt/sglang/bin/python miles/utils/external_utils/model_args_utils.py "$model_type")
read -r -a model_args <<< "$model_args_text"

/opt/sglang/bin/python -u /src/miles/serve_tinker.py \
  "${model_args[@]}" \
  --hf-checkpoint "$model_dir" --ref-load "$model_dir" \
  --megatron-to-hf-mode bridge --tinker-base-model "$tinker_model" \
  --tinker-server-host 0.0.0.0 --tinker-server-port 26917 \
  --tinker-checkpoint-root "$run_dir/checkpoints" \
  --num-gpus-per-node 8 --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 \
  --tensor-model-parallel-size 4 --sequence-parallel \
  --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --optimizer adam --lr 1e-4 \
  --lora-rank 16 --lora-alpha 32 --lora-dropout 0.0 \
  --multi-lora-n-adapters 2 --target-modules attn,mlp,unembed \
  --use-dynamic-batch-size --max-tokens-per-gpu 98304 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --qkv-format thd --log-probs-chunk-size 256 \
  --no-gradient-accumulation-fusion --accumulate-allreduce-grads-in-fp32 \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --attention-softmax-in-fp32 --attention-backend flash \
  --sglang-tokenizer-path "$model_dir" \
  --sglang-context-length 98304 --sglang-max-total-tokens 524288 \
  --sglang-mem-fraction-static 0.72 --sglang-max-running-requests 32 \
  --sglang-lora-backend triton \
  --sglang-cuda-graph-backend-prefill disabled \
  --deploy-component all \
  2>&1 | tee "$run_dir/miles-gateway.log"
