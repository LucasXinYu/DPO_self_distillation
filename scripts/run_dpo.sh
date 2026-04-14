#!/usr/bin/env bash
set -euo pipefail

# 1. 激活虚拟环境
echo "Activating virtual environment..." 
source /mnt/bn/pistis/xinyu/hf/opsd/bin/activate 

export TRL_EXPERIMENTAL_SILENCE=1

# 2. 环境变量及路径配置
REPO_DIR="/opt/tiger/pistis_private/OPSD"
MODEL_NAME_OR_PATH="/mnt/bn/pistis/xinyu/project_OPSD/merlin/OPSD/model/Qwen3-4B-Instruct-2507"
OUTPUT_DIR="/opt/tiger/pistis_private/OPSD/output/dpo_model/"
RUN_CONFIG="qwen34b_contextdpo_vllm_gen1024"

# 自动获取空闲端口
MAIN_PROCESS_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

mkdir -p "${OUTPUT_DIR}"

echo "[run_dpo] main_process_port=${MAIN_PROCESS_PORT}"

# 3. 使用 accelerate 启动训练 (默认使用 8 卡)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
  --config_file "${REPO_DIR}/accelerate.yaml" \
  --num_processes 8 \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  "${REPO_DIR}/context_dpo_train.py" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_config "${RUN_CONFIG}" \
  --torch_dtype bfloat16 \
  --attn_implementation flash_attention_2 \
  --use_peft \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --use_vllm True \
  --vllm_gpu_memory_utilization 0.4 \
  --vllm_mode "colocate" \
  --vllm_tensor_parallel_size 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-5 \
  --max_length 20000 \
  --teacher_generate_max_new_tokens 1024 \
  --student_generate_max_new_tokens 1024 \
  --temperature 1.1 \
  --top_p 0.95 \
  --top_k 20 \
  --beta 0.1 \
  --pairwise_loss_type "logistic_gap" \
  --remove_unused_columns False