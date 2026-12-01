# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Synchronous, single-GPU full-RKL update using our teacher slots and CPU Adam.

Teacher routing is performed before forward. Each routed micro-batch stages its
teacher, copies compact targets to host, restores the student, and performs one
student forward/backward. FP32 host gradients accumulate across all groups; only
one clipped Adam update is published at the end of the rollout batch.
"""

import time

import torch

from verl.utils.full_vocab_rkl import student_rkl_head, teacher_hidden_head
from verl.utils.large_batch import compact_columns, split_by_budget, valid_lengths
from verl.workers.routed_teacher_scoring import teacher_row_groups


def validate_options(rollout, actor, world_size):
    required = ("cpu_dp", "large_batch", "student_teacher_pipeline", "share_weights", "pipeline_gradient_offload")
    if world_size != 1 or not all(rollout.get(k, False) for k in required):
        raise ValueError(
            "RKL v1 requires one GPU, cpu_dp, large_batch, shared weights, teacher slots and gradient offload"
        )
    if rollout.get("cpu_adam_async") is not False or rollout.get("large_batch_cpu_async", False):
        raise ValueError("RKL v1 requires synchronous CPU Adam; async policy lag is not supported")
    if actor.ppo_epochs != 1 or actor.get("use_kl_loss", False) or actor.entropy_coeff != 0:
        raise ValueError("RKL requires one epoch, no reference-policy KL and no entropy bonus")
    if actor.loss_agg_mode != "token-mean":
        raise ValueError("RKL v1 uses the global valid response-token mean")
    if int(rollout.get("rkl_chunk_size", 256)) < 1 or int(rollout.get("train_token_budget", 24576)) < 1:
        raise ValueError("RKL chunk size and token budget must be positive")
    if rollout.get("pipeline_optimizer_backend", "cpu") != "cpu":
        raise ValueError("RKL v1 uses the shared CPU Adam backend")
    if float(rollout.get("teacher_temperature", 1.0)) != 1.0:
        raise ValueError("RKL v1 aligns the baselines at distillation temperature 1")


def validate_trainer(trainer):
    if not trainer.full_vocab_rkl:
        return
    config = trainer.config
    validate_options(
        config.actor_rollout_ref.rollout,
        config.actor_rollout_ref.actor,
        config.trainer.n_gpus_per_node * config.trainer.nnodes,
    )
    if (
        not trainer.use_mt_opd
        or trainer.mt_domain_weighting != "domain_routing"
        or trainer.mt_conflict_policy != "none"
        or trainer.use_critic
        or trainer.use_reference_policy
    ):
        raise ValueError("RKL v1 requires routed MT teachers without a critic, reference or conflict adjustment")
    correction = config.algorithm.get("rollout_correction") or {}
    correction_enabled = any(
        correction.get(k)
        for k in (
            "rollout_is",
            "rollout_rs",
            "rollout_token_veto_threshold",
            "bypass_old_logprob_for_rollout",
            "use_pure_rollout_correction",
        )
    )
    if config.trainer.critic_warmup != 0 or correction_enabled:
        raise ValueError("RKL v1 does not use PPO warmup or rollout importance correction")
    if trainer.mt_target_gradient_shares is not None or trainer.mt_normalize_reward_scale:
        raise ValueError("RKL does not apply OPD domain loss rescaling")
    if (config.algorithm.get("filter_groups") or {}).get("enable", False):
        raise ValueError("RKL does not implement reward-based group filtering")
    if config.algorithm.get("use_kl_in_reward", False):
        raise ValueError("RKL does not add a reference-policy reward")
    expected = config.data.train_batch_size
    if config.actor_rollout_ref.actor.ppo_mini_batch_size != expected:
        raise ValueError("RKL requires configured ppo_mini_batch_size = train_batch_size; the worker expands rollout.n")
    if config.data.get("gen_batch_size") not in (None, config.data.train_batch_size):
        raise ValueError("RKL requires gen_batch_size = train_batch_size")
    if trainer.token_batching or trainer.speed_balance or trainer.balanced_rollout:
        raise ValueError("RKL v1 requires fixed rollout batches and no speed-aware repartitioning")


def _model_inputs(tensors):
    return {k: tensors[k] for k in ("input_ids", "attention_mask", "position_ids")}


def update_rkl(worker, data):
    rollout, actor = worker.config.rollout, worker.config.actor
    validate_options(rollout, actor, worker.world_size)
    if len(data) != actor.ppo_mini_batch_size:
        raise ValueError("RKL requires exactly one optimizer update per rollout batch")
    if "rollout_policy_version" not in data.meta_info:
        raise ValueError("RKL requires an audited rollout policy version")
    version = worker._assert_published_policy(data)
    groups = teacher_row_groups(data.non_tensor_batch.get("domain"), data.meta_info.get("mt_teacher_domains"))
    if groups is None:
        raise ValueError("RKL requires a known one-hot teacher domain for every sample")
    roles = ["rm"] + sorted(
        (n for n in worker.fused_worker_dict if n.startswith("mt_rm_")), key=lambda n: int(n.removeprefix("mt_rm_"))
    )
    teachers = [worker.get_fused_worker_by_name(role) for role in roles]
    if len(groups) != len(teachers):
        raise ValueError("teacher domains do not match the colocated teacher pool")
    pipeline = worker._scoring_layer_pipeline
    if any(t._teacher_layer_pipeline is not pipeline for t in teachers):
        raise ValueError("RKL teachers must share the student slot pipeline")
    modules = [worker.actor_module_fsdp] + [t.reward_module for t in teachers]
    for model in modules:
        if model.config.model_type != "smollm3":
            raise ValueError("RKL v1 has only integrated the SmolLM3 dense output-head path")
    if (
        worker.actor.use_remove_padding
        or worker.actor.use_fused_kernels
        or any(t.use_remove_padding or t.use_fused_kernels or t._do_switch_chat_template for t in teachers)
    ):
        raise ValueError("RKL v1 requires padded, unfused forwards and the same tokenizer for all models")
    if data.batch["position_ids"].ndim != 2:
        raise ValueError("RKL v1 requires ordinary text position IDs")

    response_width = data.batch["responses"].shape[1]
    denominator = float(data.batch["response_mask"].sum())
    if denominator <= 0:
        raise ValueError("RKL rollout contains no valid response tokens")
    jobs = []
    for teacher_id, rows in enumerate(groups):
        if not rows:
            continue
        pl, rl = valid_lengths(data.batch["attention_mask"][rows], response_width)
        for indices in split_by_budget(pl, rl, int(rollout.train_token_budget), padded=True):
            jobs.append(
                (teacher_id, [rows[i] for i in indices], max(pl[i] for i in indices), max(rl[i] for i in indices))
            )
    response_only = bool(rollout.get("rkl_response_only", False))
    optimizer = worker.actor_optimizer
    pipeline.wait_for_student()
    optimizer.zero_grad()
    worker.actor_module_fsdp.train()
    metrics = {"rkl/loss": 0.0, "rkl/teacher_seconds": 0.0, "rkl/student_seconds": 0.0}
    device = worker.actor_module_fsdp.compute_device
    try:
        for job_id, (teacher_id, rows, keep_prompt, keep_response) in enumerate(jobs):
            tensors = {
                k: data.batch[k][rows]
                for k in ("input_ids", "attention_mask", "position_ids", "responses", "response_mask")
            }
            tensors = {
                k: v.to(device) for k, v in compact_columns(tensors, response_width, keep_prompt, keep_response).items()
            }
            start = time.perf_counter()
            teacher = teachers[teacher_id]
            teacher.reward_module.eval()
            pipeline.begin_teacher_only([teacher_id])
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                with teacher_hidden_head(teacher.reward_module, tensors["response_mask"], response_only) as target:
                    output = teacher.reward_module(**_model_inputs(tensors), use_cache=False, return_dict=True)
                    del output
            pipeline.finish_cycle()
            pipeline.wait_for_student()
            metrics["rkl/teacher_seconds"] += time.perf_counter() - start

            start = time.perf_counter()
            optimizer.begin_microbatch(final=job_id == len(jobs) - 1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                with student_rkl_head(
                    worker.actor_module_fsdp,
                    target,
                    tensors["response_mask"],
                    response_only=response_only,
                    denominator=denominator,
                    chunk_size=int(rollout.get("rkl_chunk_size", 256)),
                ):
                    output = worker.actor_module_fsdp(**_model_inputs(tensors), use_cache=False, return_dict=True)
                    loss = output.logits
            if loss.ndim != 0 or not loss.requires_grad:
                raise RuntimeError("student model did not return a differentiable scalar RKL")
            loss.backward()
            metrics["rkl/loss"] += float(loss.detach())
            metrics["rkl/student_seconds"] += time.perf_counter() - start
            del loss, output, target, tensors
        worker.actor._optimizer_step()
        optimizer.zero_grad()
    except BaseException:
        # Fail the run; partial accumulated gradients must never reach another update.
        pipeline.abort()
        raise
    if worker._assert_published_policy() != version + 1:
        raise RuntimeError("RKL did not publish exactly one synchronous update")
    metrics.update(optimizer.last_metrics)
    metrics.update(
        {
            "rkl/valid_response_tokens": denominator,
            "rkl/microbatches": len(jobs),
            "rkl/response_only": float(response_only),
            "pipeline/policy_lag": 0.0,
            "pipeline/updates_per_step": 1.0,
            "pipeline/rollout_version": version,
            "pipeline/published_version": optimizer.version,
            "actor/grad_norm": optimizer.last_metrics.get("cpu_dp/global_grad_norm", float("nan")),
            "actor/lr": optimizer.param_groups[0]["lr"],
            "perf/max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
        }
    )
    worker.actor_lr_scheduler.step()
    return metrics


def length_metrics(data):
    """RKL has no reward/advantage tensors for PPO's compute_data_metrics."""
    width = data.batch["responses"].shape[1]
    lengths = {
        "prompt_length": data.batch["attention_mask"][:, :-width].sum(-1).float(),
        "response_length": data.batch["response_mask"].sum(-1).float(),
    }
    return {
        f"{key}/{stat}": float(getattr(value, stat)())
        for key, value in lengths.items()
        for stat in ("mean", "min", "max")
    }
