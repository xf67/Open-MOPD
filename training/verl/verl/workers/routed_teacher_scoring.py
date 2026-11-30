# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Score one-hot domain routes before teacher forward, preserving sample order.

Unselected teacher log-probability rows are placeholders, not measurements.
Consumers must use one-hot routing and must not compute cross-teacher diagnostics.
"""

import logging

import torch

from verl import DataProto
from verl.utils.device import get_device_id

logger = logging.getLogger(__name__)


def teacher_row_groups(domains, teacher_domains):
    """Return ordered row groups, or None if dense fallback is necessary."""
    if domains is None or not teacher_domains or len(set(teacher_domains)) != len(teacher_domains):
        return None
    lookup = {domain: i for i, domain in enumerate(teacher_domains)}
    groups = [[] for _ in teacher_domains]
    for row, domain in enumerate(domains):
        index = lookup.get(str(domain))
        if index is None:
            return None  # Existing unknown-domain semantics average every teacher.
        groups[index].append(row)
    return groups if any(groups) else None


# Teacher outputs that the dense schema keeps per teacher (teacher 0 under the plain key, teacher i under
# mt_teacher_{i}_*); the trainer later selects the routed teacher's tensor per sample. overlap_mask is the
# top_p_intersec nucleus mask: each teacher has its own, and select_routed_teacher_masks picks one.
PER_TEACHER_KEYS = {"teacher_on_student_log_probs": "on_student_log_probs", "overlap_mask": "overlap_mask"}


def scatter_teacher_output(tensors, output, rows, index, batch_size, teacher_count):
    """Scatter only scored rows; retain the existing per-teacher tensor schema."""
    for key, value in output.items():
        if value.shape[0] != len(rows):
            raise ValueError(f"teacher output {key} has the wrong row count")
        if key in PER_TEACHER_KEYS:
            keys = [key] + [f"mt_teacher_{i}_{PER_TEACHER_KEYS[key]}" for i in range(1, teacher_count)]
            for name in keys:
                if name not in tensors:
                    tensors[name] = value.new_zeros((batch_size, *value.shape[1:]))  # False for masks
            key = keys[index]
        elif key not in tensors:
            tensors[key] = value.new_empty((batch_size, *value.shape[1:]))
        tensors[key][rows] = value


# Strategies whose reward uses only the routed teacher's outputs on the student's own top-k ids:
# only_stu (log-probs) and top_p_intersec (log-probs + that teacher's nucleus mask).
ROUTABLE_STRATEGIES = ("only_stu", "top_p_intersec")


def routed_scoring_allowed(worker, meta_info):
    """Whether this rank may score only its routed teachers.

    Sharded multi-GPU teachers (world_size > 1 without cpu_dp) run FSDP collectives inside every teacher
    forward, so all ranks must execute the same dense teacher schedule. Under cpu_dp the student and
    teachers are rank-local (process groups of one) and scoring never communicates across ranks, so each
    rank may run only the teachers its own rows are routed to. The routing decision itself
    (mt_route_before_forward) is made once per batch by the trainer, so all ranks agree on it.
    """
    return bool(
        meta_info.get("mt_route_before_forward", False)
        and meta_info.get("reward_mode") == "mt_opd"
        and meta_info.get("top_k_strategy", "only_stu") in ROUTABLE_STRATEGIES
        and worker.config.rollout.get("student_teacher_pipeline", False)
        and (worker.world_size == 1 or getattr(worker, "_cpu_dp", False))
    )


def try_score_routed_teachers(worker, data, publish_student=True):
    """Return None for modes requiring dense scoring or unsupported pipelines."""
    if not routed_scoring_allowed(worker, data.meta_info):
        return None
    groups = teacher_row_groups(data.non_tensor_batch.get("domain"), data.meta_info.get("mt_teacher_domains"))
    if groups is None:
        return None
    roles = ["rm"] + sorted(
        (name for name in worker.fused_worker_dict if name.startswith("mt_rm_")),
        key=lambda name: int(name.removeprefix("mt_rm_")),
    )
    if len(groups) != len(roles) or sum(map(len, groups)) != len(data):
        raise ValueError("teacher route count does not match the scoring batch/teacher pool")
    schedule = tuple(i for i, rows in enumerate(groups) if rows)
    teachers = [worker.get_fused_worker_by_name(role) for role in roles]
    first = schedule[0]
    teacher = teachers[first]
    # Extra teachers can use packed (remove-padding) forwards. Preserve that
    # path instead of forcing them through the primary teacher's padded runner.
    can_overlap = not (teacher.use_remove_padding or teacher.use_fused_kernels or teacher._do_switch_chat_template)
    runner = teacher.prepare_forward_overlap() if can_overlap else None
    pipeline = teacher._teacher_layer_pipeline
    if any(getattr(t, "_teacher_layer_pipeline", None) is not pipeline for t in teachers):
        raise ValueError("routed teachers must share the student/teacher pipeline")
    # Drop consolidated TensorDict storage metadata before adding student tensors.
    data = DataProto.from_dict(
        tensors=dict(data.batch.items()), non_tensors=dict(data.non_tensor_batch), meta_info=dict(data.meta_info),
    ).to(get_device_id())
    if runner is not None:
        teacher_inputs = data.select(batch_keys=["input_ids", "attention_mask", "position_ids", "responses"])
        teacher_inputs = teacher_inputs.select_idxs(groups[first])
        inputs_ready = torch.cuda.Event()
        inputs_ready.record(torch.cuda.current_stream())
        for tensor in teacher_inputs.batch.values():
            tensor.record_stream(runner.stream)

    def launch_teacher():
        pipeline.prefetch_first()
        runner.start(lambda: teacher._forward_model_logits(teacher_inputs.batch), inputs_ready)

    with torch.cuda.nvtx.range("openmopd::compute::routed_student_teacher_scoring"):
        try:
            score_version = worker.actor_optimizer.version
            pipeline.begin_student(schedule, publish=publish_student)
            overlap = runner is not None and worker.config.rollout.pipeline_overlap
            student = worker._compute_log_prob(
                data, teacher_forward_callback=launch_teacher if overlap else lambda: None,
            )
            pipeline.finish_student()
            if runner is not None and not overlap:
                launch_teacher()
            logits = runner.finish() if runner is not None else None
            scoring_data = data.union(student)
            tensors = {}
            for index in schedule:
                subset = scoring_data.select_idxs(groups[index])
                if index == first and runner is not None:
                    result = teachers[index]._compute_rm_score(subset, precomputed_logits=logits)
                    del logits
                else:
                    result = teachers[index]._compute_rm_score(subset)
                scatter_teacher_output(tensors, result.batch, groups[index], index, len(data), len(teachers))
                del result, subset
            pipeline.finish_cycle()
            output = student.union(DataProto.from_dict(tensors=tensors))
            output.meta_info.update(
                opd_pipeline=True,
                scoring_policy_version=score_version,
                learner_policy_version=worker.actor_optimizer.version,
                mt_teacher_routed=True,
            )
            return output
        except BaseException:
            pipeline.abort()
            try:
                if runner is not None:
                    runner.drain()
            except BaseException:
                logger.exception("Failed to drain teacher stream after routed scoring failure")
            raise
