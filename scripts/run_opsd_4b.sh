#!/usr/bin/env bash
set -euo pipefail

echo "Activating virtual environment..." 
source /mnt/bn/pistis/xinyu/hf/opsd/bin/activate 

cd /mnt/bn/pistis/xinyu/project_OPSD/merlin/OPSD/
REPO_DIR="${REPO_DIR:-/mnt/bn/pistis/xinyu/project_OPSD/merlin/OPSD/}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-/opt/tiger/pistis_private/OPSD/model/Qwen3-4B-Instruct-2507}"
OUTPUT_DIR="${OUTPUT_DIR:-/opt/tiger/pistis_private/OPSD/output/4b_model_opsd/}"
RUN_CONFIG="${RUN_CONFIG:-qwen34b_gen1024_fixteacher_temp11_forwardbeta0_clip005}"

echo "Setting up WandB..." 
export WANDB_API_KEY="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" 
wandb login $WANDB_API_KEY 


WANDB_PROJECT="${WANDB_PROJECT:-OPSD}"
WANDB_MODE="${WANDB_MODE:-online}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-True}"

NUM_PROCESSES="${NUM_PROCESSES:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"

MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-1024}"
MAX_LENGTH="${MAX_LENGTH:-20000}"
SAVE_STEPS="${SAVE_STEPS:-25}"
LOGGING_STEPS="${LOGGING_STEPS:-2}"

TEMPERATURE="${TEMPERATURE:-1.1}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"

MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-}"
if [[ -z "${MAIN_PROCESS_PORT}" ]]; then
  MAIN_PROCESS_PORT="$(python - <<'PY'
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)"
fi

mkdir -p "${OUTPUT_DIR}"

export WANDB_PROJECT="${WANDB_PROJECT}"
export WANDB_MODE="${WANDB_MODE}"
export PYTHONUNBUFFERED=1

DEBUG_DIST="${DEBUG_DIST:-0}"
if [[ "${DEBUG_DIST}" == "1" ]]; then
  export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
  export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
  export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
  export TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-info}"
  export ACCELERATE_LOG_LEVEL="${ACCELERATE_LOG_LEVEL:-info}"
fi

echo "[run_opsd] main_process_port=${MAIN_PROCESS_PORT} num_processes=${NUM_PROCESSES}" >&2

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
  --config_file "${REPO_DIR}/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES}" \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  "${REPO_DIR}/opsd_train.py" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --learning_rate 5e-6 \
  --max_grad_norm 0.1 \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_checkpointing \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_config "${RUN_CONFIG}" \
  --num_train_epochs 1 \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  --attn_implementation flash_attention_2 \
  --torch_dtype bfloat16 \
  --max_length "${MAX_LENGTH}" \
  --beta 0 \
  --use_vllm \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.6 \
  --vllm_tensor_parallel_size 1 \
  --use_peft \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --temperature "${TEMPERATURE}" \
  --top_p "${TOP_P}" \
  --top_k "${TOP_K}" \
  --lmbda 1 \
  --fixed_teacher \
  --jsd_token_clip 0.05