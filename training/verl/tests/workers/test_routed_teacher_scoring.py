# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Routing preserves dense one-hot targets and training gradients, without CUDA."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from verl.workers.actor.mt_opd import build_domain_weights, select_routed_teacher_logprobs
from verl.workers.routed_teacher_scoring import (
    routed_scoring_allowed,
    scatter_teacher_output,
    teacher_row_groups,
    try_score_routed_teachers,
)
from verl.workers.student_teacher_pipeline import StudentTeacherPipeline
from verl.workers.teacher_layer_pipeline import TeacherLayerPipeline


def check_sparse_targets_and_gradients(domains):
    order = ["math", "code", "if"]
    groups = teacher_row_groups(domains, order)
    generator = torch.Generator().manual_seed(42)
    dense = [torch.randn(len(domains), 7, 5, generator=generator) for _ in order]
    tensors = {}
    for i, rows in enumerate(groups):
        if rows:
            scatter_teacher_output(tensors, {
                "teacher_on_student_log_probs": dense[i][rows],
                "teacher_entropy": dense[i][rows, :, 0],
            }, rows, i, len(domains), len(order))
    sparse = [tensors["teacher_on_student_log_probs"]] + [
        tensors[f"mt_teacher_{i}_on_student_log_probs"] for i in range(1, len(order))
    ]
    weights = build_domain_weights(domains, order, "cpu")
    want = select_routed_teacher_logprobs(dense, weights)
    got = select_routed_teacher_logprobs(sparse, weights)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(tensors["teacher_entropy"], want[:, :, 0], rtol=0, atol=0)
    student = torch.randn(want.shape, generator=generator, requires_grad=True)
    # Same KL target, including its contribution to the student's gradient.
    losses = [(student.softmax(-1) * (student.log_softmax(-1) - target)).sum(-1).mean() for target in (got, want)]
    gradients = [torch.autograd.grad(loss, student)[0] for loss in losses]
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


def test_unknown_and_ambiguous_domains_fall_back():
    for domains, order in [(None, ["math"]), (["unknown"], ["math"]), (["math"], ["math", "math"]), ([], ["math"])]:
        assert teacher_row_groups(domains, order) is None


def test_disabled_route_does_not_touch_workers():
    assert try_score_routed_teachers(object(), SimpleNamespace(meta_info={})) is None


def test_routing_gate_allows_dp1_and_cpu_dp_but_not_sharded_multi_gpu():
    meta = {"mt_route_before_forward": True, "reward_mode": "mt_opd", "top_k_strategy": "only_stu"}

    def worker(world_size, cpu_dp, slots=True):
        rollout = {"student_teacher_pipeline": slots}
        return SimpleNamespace(world_size=world_size, _cpu_dp=cpu_dp, config=SimpleNamespace(rollout=rollout))

    assert routed_scoring_allowed(worker(1, False), meta)
    assert routed_scoring_allowed(worker(4, True), meta)  # rank-local teachers: no collectives in scoring
    assert routed_scoring_allowed(worker(4, True), {**meta, "top_k_strategy": "top_p_intersec"})
    assert not routed_scoring_allowed(worker(4, False), meta)  # sharded teachers need the dense schedule
    assert not routed_scoring_allowed(worker(4, True, slots=False), meta)
    for key, value in (("mt_route_before_forward", False), ("reward_mode", "opd"), ("top_k_strategy", "union")):
        assert not routed_scoring_allowed(worker(4, True), {**meta, key: value})


def test_top_p_masks_scatter_per_teacher_and_select_like_dense():
    """top_p_intersec: each routed teacher's nucleus mask lands in that teacher's key; selection matches dense."""
    from verl.workers.actor.mt_opd import select_routed_teacher_masks

    order = ["math", "code", "if"]
    domains = ["if", "math", "math", "code", "if", "code", "math"]
    groups = teacher_row_groups(domains, order)
    generator = torch.Generator().manual_seed(7)
    dense_lp = [torch.randn(len(domains), 6, 4, generator=generator) for _ in order]
    dense_mask = [torch.rand(len(domains), 6, 4, generator=generator) > 0.4 for _ in order]
    tensors = {}
    for i, rows in enumerate(groups):
        scatter_teacher_output(tensors, {
            "teacher_on_student_log_probs": dense_lp[i][rows],
            "overlap_mask": dense_mask[i][rows],
        }, rows, i, len(domains), len(order))
    mask_keys = ["overlap_mask", "mt_teacher_1_overlap_mask", "mt_teacher_2_overlap_mask"]
    assert all(tensors[k].dtype == torch.bool for k in mask_keys)
    for i, rows in enumerate(groups):  # unrouted rows of a teacher stay False placeholders
        others = [r for r in range(len(domains)) if r not in rows]
        assert not tensors[mask_keys[i]][others].any()
    weights = build_domain_weights(domains, order, "cpu")
    want = select_routed_teacher_masks(dense_mask, weights)
    got = select_routed_teacher_masks([tensors[k] for k in mask_keys], weights)
    assert torch.equal(got, want)
    sparse_lp = [tensors["teacher_on_student_log_probs"]] + [tensors[f"mt_teacher_{i}_on_student_log_probs"] for i in (1, 2)]
    torch.testing.assert_close(select_routed_teacher_logprobs(sparse_lp, weights),
                               select_routed_teacher_logprobs(dense_lp, weights), rtol=0, atol=0)


def test_schedule_changes_only_between_complete_cycles():
    pipeline = TeacherLayerPipeline.__new__(TeacherLayerPipeline)
    pipeline.names = ["rm", "mt_rm_1", "mt_rm_2"]
    pipeline.schedule = (0, 1, 2)
    pipeline.expected = 0
    pipeline.active = None
    pipeline.slots = {"layer": SimpleNamespace(in_use=False)}
    pipeline.closed = pipeline.broken = False
    for schedule in [(2,), (1,), (0, 2), (0,), (0, 1, 2)]:
        pipeline.set_schedule(schedule)
        visited = []
        while not visited or pipeline.expected != schedule[0]:
            visited.append(pipeline.expected)
            pipeline.expected = pipeline._next_teacher(pipeline.expected)
        assert tuple(visited) == schedule
    pipeline.expected = 1
    with unittest.TestCase().assertRaises(RuntimeError):
        pipeline.set_schedule((2,))
    pipeline.expected = 0
    for schedule in [(), (1, 1), (-1,), (3,)]:
        with unittest.TestCase().assertRaises(ValueError):
            pipeline.set_schedule(schedule)


def test_scatter_rejects_wrong_row_count():
    with unittest.TestCase().assertRaises(ValueError):
        scatter_teacher_output({}, {"teacher_entropy": torch.zeros(2, 7)}, [0], 0, 3, 3)


def test_single_teacher_overlap_does_not_restore_student_produced_slots():
    # Regression: a single active teacher is both first and last. Its background
    # forward can already be waiting while student post-hooks still stage layers.
    pipeline = StudentTeacherPipeline.__new__(StudentTeacherPipeline)
    pipeline.schedule = (0,)
    pipeline.condition = threading.Condition()
    pipeline.overlap = True
    pipeline.slots = {"layer": SimpleNamespace(owner=0, ready=object())}
    pipeline._submit_restore = Mock()
    teacher_ready = threading.Event()
    release_teacher = threading.Event()

    def teacher():
        pipeline.active = (0, threading.get_ident())
        teacher_ready.set()
        release_teacher.wait()
        pipeline._stage(0, "layer", "teacher-fence")

    with patch.object(TeacherLayerPipeline, "_stage") as stage:
        thread = threading.Thread(target=teacher)
        thread.start()
        try:
            assert teacher_ready.wait(5)
            pipeline._stage(0, "layer", "student-fence")
            stage.assert_called_once_with(0, "layer", "student-fence")
            pipeline._submit_restore.assert_not_called()
        finally:
            release_teacher.set()
            thread.join(timeout=5)
        assert not thread.is_alive()
        pipeline._submit_restore.assert_called_once_with("layer", "teacher-fence")
        stage.assert_called_once()


def test_sparse_targets_and_gradients_match_dense():
    for domains in [["if"], ["code"], ["math"], ["if", "math", "if", "code", "math"]]:
        check_sparse_targets_and_gradients(domains)


if __name__ == "__main__":
    suite = unittest.TestSuite(
        unittest.FunctionTestCase(fn) for name, fn in list(globals().items()) if name.startswith("test_")
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
