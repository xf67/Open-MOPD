#!/usr/bin/env bash
# Single-GPU synchronous full-vocabulary RKL using our shared slots and CPU Adam.
set -euo pipefail
repo_root="${OPENMOPD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)}"
export OPENMOPD_N_GPUS_PER_NODE=1
export OPENMOPD_TRAIN_BATCH_SIZE="${OPENMOPD_TRAIN_BATCH_SIZE:-16}"
export CPU_DP=true LARGE_BATCH=true CPU_ADAM_ASYNC=false TOKEN_BATCHING_ENABLED=false
export SHARE_STUDENT_WEIGHTS=true STUDENT_TEACHER_PIPELINE=true PIPELINE_GRADIENT_OFFLOAD=true
export PIPELINE_OPTIMIZER_BACKEND=cpu OPTIMIZER_OFFLOAD_PER_LAYER=false
export TEACHER_FORWARD_OVERLAP=true TEACHER_PARAM_OFFLOAD=true
export TOP_K_STRATEGY=only_stu TEACHER_TEMPERATURE=1.0
# Preserve r2's --dry-run/--help handling before the Hydra overrides.
opts=()
while (($# > 0)); do
    case "$1" in
        --dry-run|--help|-h) opts+=("$1"); shift ;;
        --) shift; break ;;
        *) break ;;
    esac
done
exec bash "${repo_root}/r2.sh" "${opts[@]}" \
    actor_rollout_ref.rollout.training_objective=rkl \
    actor_rollout_ref.rollout.rkl_chunk_size=256 \
    actor_rollout_ref.rollout.rkl_response_only=false \
    actor_rollout_ref.rollout.large_batch_cpu_async=false \
    actor_rollout_ref.rollout.train_token_budget=24576 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.model.use_fused_kernels=false \
    reward_model.model.use_remove_padding=false \
    reward_model.model.use_fused_kernels=false \
    ++mt_reward_model_1.model.use_remove_padding=false \
    ++mt_reward_model_2.model.use_remove_padding=false \
    trainer.experiment_name=ours-full-rkl \
    "$@"
