#!/bin/bash

USER_ENV=`whoami`
set -x
export NCCL_DEBUG=DEBUG
export RAY_BACKEND_LOG_LEVEL=debug
export RAY_DEDUP_LOGS=1
export VLLM_USE_V1=1
export PROJECT_NAME=verl_vlm_dapo_training

export DATA_PATH="/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3"
export MODEL_PATH="/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b"
export CHECKPOINT_PATH="./checkpoints"
export LOG_PATH="./logs"
TENSORBOARD_DIR="./tensorboard_logs"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

if [ -z "$RUN_NAME" ]; then
    RUN_NAME=vlm-dapo-onpolicy-10
fi

# DAPO specific parameters
CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28
ENABLE_FILTER_GROUPS=True
FILTER_GROUPS_METRIC=seq_reward
MAX_NUM_GEN_BATCHES=10
ENABLE_OVERLONG_BUFFER=True
OVERLONG_BUFFER_LEN=128
OVERLONG_PENALTY_FACTOR=1.0
LOSS_AGG_MODE="token-mean"

# Basic training parameters
TRAIN_BATCH_SIZE=32           
VAL_BATCH_SIZE=8
GEN_BATCH_SIZE=64            # Generation batch size for DAPO (typically larger than train_batch_size)
MAX_PROMPT_LENGTH=2048       
MAX_RESPONSE_LENGTH=4096      
MAX_MODEL_LENGTH=6144         
GRAD_CLIP=100
PPO_MINI_BATCH_SIZE=16
ENTROPY_COEFFIENT=0
TEMPERATURE=1.0
ROLLOUT_N=8                   
TOTAL_EPOCHS=5
DATASET_NAME=difficulty_3
LEARNING_RATE=1e-6

ROLLOUT_GPU_MEMORY_UTIL=0.8  
REWARD_MODEL_GPU_MEMORY_UTIL=0.5  

USE_DYNAMIC_BSZ=True
ENABLE_GRADIENT_CHECKPOINTING=True
USE_REMOVE_PADDING=True

TENSOR_MODEL_PARALLEL_SIZE=2  
PIPELINE_MODEL_PARALLEL_SIZE=1

ACTOR_PARAMETER_OFFLOAD=True
ACTOR_OPTIMIZER_OFFLOAD=True
REF_PARAMETER_OFFLOAD=True

ACTOR_PPO_MAX_TOKEN_LEN=6144
INFER_PPO_MAX_TOKEN_LEN=6144

# DAPO specific: disable KL loss and reward
USE_KL_IN_REWARD=False
KL_COEF=0.0
USE_KL_LOSS=False
KL_LOSS_COEF=0.0

generate_suffix() {
  local suffix=""
  local dataset_provided=false
  local model_provided=false

  while [[ "$#" -gt 0 ]]; do
    case $1 in
      --train_batch_size) suffix+="_batch$2"; shift 2 ;;
      --val_batch_size) suffix+="_valbatch$2"; shift 2 ;;
      --gen_batch_size) suffix+="_genbatch$2"; shift 2 ;;
      --max_prompt_length) suffix+="_maxprompt$2"; shift 2 ;;
      --max_response_length) suffix+="_maxresponse$2"; shift 2 ;;
      --learning_rate) suffix+="_lr$2"; shift 2 ;;
      --rollout_n) suffix+="_rollout$2"; shift 2 ;;
      --rollout_gpu_memory_util) suffix+="_gpu$2"; shift 2 ;;
      --reward_model_gpu_memory_util) suffix+="_rmgpu$2"; shift 2 ;;
      --dataset_name) suffix+="_$2"; dataset_provided=true; shift 2 ;;
      --model_name) suffix+="_$2"; model_provided=true; shift 2 ;;
      --clip_ratio_low) suffix+="_cliplow$2"; shift 2 ;;
      --clip_ratio_high) suffix+="_cliphigh$2"; shift 2 ;;
      *) shift ;;
    esac
  done

  if [ "$dataset_provided" = false ]; then
    suffix+="_$DATASET_NAME"
  fi

  if [ "$model_provided" = false ]; then
    suffix+="_dapo"
  fi

  echo "$suffix"
}

# 解析参数
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --train_batch_size) TRAIN_BATCH_SIZE="$2"; shift 2 ;;
    --val_batch_size) VAL_BATCH_SIZE="$2"; shift 2 ;;
    --gen_batch_size) GEN_BATCH_SIZE="$2"; shift 2 ;;
    --max_prompt_length) MAX_PROMPT_LENGTH="$2"; shift 2 ;;
    --max_response_length) MAX_RESPONSE_LENGTH="$2"; shift 2 ;;
    --learning_rate) LEARNING_RATE="$2"; shift 2 ;;
    --rollout_n) ROLLOUT_N="$2"; shift 2 ;;
    --rollout_gpu_memory_util) ROLLOUT_GPU_MEMORY_UTIL="$2"; shift 2 ;;
    --reward_model_gpu_memory_util) REWARD_MODEL_GPU_MEMORY_UTIL="$2"; shift 2 ;;
    --dataset_name) DATASET_NAME="$2"; shift 2 ;;
    --model_name) MODEL_NAME="$2"; shift 2 ;;
    --clip_ratio_low) CLIP_RATIO_LOW="$2"; shift 2 ;;
    --clip_ratio_high) CLIP_RATIO_HIGH="$2"; shift 2 ;;
    --enable_filter_groups) ENABLE_FILTER_GROUPS="$2"; shift 2 ;;
    --filter_groups_metric) FILTER_GROUPS_METRIC="$2"; shift 2 ;;
    --max_num_gen_batches) MAX_NUM_GEN_BATCHES="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

SUFFIX=$(generate_suffix "$@")
RUN_NAME="$RUN_NAME$SUFFIX"
LOG_FILE_PATH="$LOG_PATH/$RUN_NAME.log"

mkdir -p "$LOG_PATH"
mkdir -p "$CHECKPOINT_PATH"
mkdir -p "$TENSORBOARD_DIR"

# Use DAPO trainer instead of PPO trainer
python3 -m recipe.dapo.main_dapo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=$USE_KL_IN_REWARD \
    algorithm.kl_ctrl.kl_coef=$KL_COEF \
    algorithm.filter_groups.enable=$ENABLE_FILTER_GROUPS \
    algorithm.filter_groups.metric=$FILTER_GROUPS_METRIC \
    algorithm.filter_groups.max_num_gen_batches=$MAX_NUM_GEN_BATCHES \
    custom_reward_function.path=/home/ma-user/work/haozhe/yiming/verl_new/verl/verl/utils/reward_score/compute_score.py \
    reward_model.enable=True \
    reward_model.model.path=/home/ma-user/work/haozhe/yiming/data/general_verifier \
    reward_model.strategy=verifier \
    reward_model.reward_manager=dapo \
    reward_model.micro_batch_size_per_gpu=1 \
    reward_model.overlong_buffer.enable=$ENABLE_OVERLONG_BUFFER \
    reward_model.overlong_buffer.len=$OVERLONG_BUFFER_LEN \
    reward_model.overlong_buffer.penalty_factor=$OVERLONG_PENALTY_FACTOR \
    data.train_files=[$DATA_PATH/train.parquet] \
    data.val_files=[$DATA_PATH/test.parquet] \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.gen_batch_size=$GEN_BATCH_SIZE \
    data.val_batch_size=$VAL_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.image_key=image \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=$USE_REMOVE_PADDING \
    actor_rollout_ref.model.enable_gradient_checkpointing=$ENABLE_GRADIENT_CHECKPOINTING \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.use_kl_loss=$USE_KL_LOSS \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=$CLIP_RATIO_LOW \
    actor_rollout_ref.actor.clip_ratio_high=$CLIP_RATIO_HIGH \
    actor_rollout_ref.actor.clip_ratio_c=10 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_PARAMETER_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_OPTIMIZER_OFFLOAD \
    actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEFFIENT \
    actor_rollout_ref.actor.grad_clip=$GRAD_CLIP \
    actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG_MODE \
    actor_rollout_ref.ref.strategy=fsdp \
    actor_rollout_ref.ref.log_prob_micro_batch_size=8 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$INFER_PPO_MAX_TOKEN_LEN \
    actor_rollout_ref.ref.fsdp_config.param_offload=$REF_PARAMETER_OFFLOAD \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.temperature=$TEMPERATURE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTIL \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LENGTH \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$INFER_PPO_MAX_TOKEN_LEN \
    actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.calculate_log_probs=True  \
    critic.strategy=fsdp \
    critic.ppo_micro_batch_size_per_gpu=1 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$RUN_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.default_local_dir=$CHECKPOINT_PATH/$RUN_NAME \
    trainer.total_epochs=$TOTAL_EPOCHS 2>&1 | tee -a $LOG_FILE_PATH

echo "DAPO training completed. Check logs at: $LOG_FILE_PATH"