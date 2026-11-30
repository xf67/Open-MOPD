# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""CPU regression checks for async scoring orchestration and launcher configuration."""
import os
from pathlib import Path
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.workers.config.rollout import validate_cpu_adam_config
from verl.workers.fsdp_workers import ActorRolloutRefWorker


class AsyncControlTests(unittest.TestCase):
    def test_configuration(self):
        config = dict(large_batch=True, large_batch_cpu_async=True, cpu_dp=True,
                      cpu_adam_async=True, student_teacher_pipeline=True, share_weights=True,
                      top_k_strategy="only_stu")
        validate_cpu_adam_config(config)
        for key, value in (("large_batch", False), ("cpu_dp", False), ("cpu_adam_async", False),
                           ("student_teacher_pipeline", False), ("share_weights", False),
                           ("top_k_strategy", "top_p_intersec"), ("pipeline_optimizer_backend", "cuda")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_cpu_adam_config({**config, key: value})
        validate_cpu_adam_config({**config, "large_batch_cpu_async": False,
                                 "cpu_adam_async": False, "top_k_strategy": "top_p_intersec"})

    def score(self, async_mode, pending, rows=3, wrong_version=False):
        optimizer = SimpleNamespace(version=7, pending=object() if pending else None, future=None)
        worker = SimpleNamespace(
            config=OmegaConf.create({"rollout": {"student_teacher_pipeline": True,
                                                "large_batch_cpu_async": async_mode,
                                                "scoring_token_budget": 4, "temperature": 1.0}}),
            actor_optimizer=optimizer, fused_worker_dict={"rm": object()},
            _LARGE_BATCH_SCORING_KEYS=ActorRolloutRefWorker._LARGE_BATCH_SCORING_KEYS,
        )
        calls = []

        def cycle(data, extra_overlap_masks=False, publish_student=True):
            version = optimizer.version
            calls.append((publish_student, version))
            if publish_student and optimizer.pending is not None:
                optimizer.version += 1
                optimizer.pending = None
            width = data.batch["responses"].shape[1]
            tensors = {}
            for key in worker._LARGE_BATCH_SCORING_KEYS:
                if key == "overlap_mask":
                    continue
                shape = (len(data), width, 2) if "top_k" in key or key == "teacher_on_student_log_probs" else (len(data), width)
                dtype = torch.long if key == "student_top_k_ids" else torch.float32
                tensors[key] = torch.full(shape, version, dtype=dtype)
            return DataProto.from_dict(tensors=tensors, meta_info={
                "scoring_policy_version": version + int(wrong_version), "mt_teacher_routed": True,
            })

        worker._score_cycle = cycle
        data = DataProto.from_dict(tensors={
            "input_ids": torch.ones(rows, 4, dtype=torch.long),
            "attention_mask": torch.ones(rows, 4, dtype=torch.long),
            "position_ids": torch.arange(4).expand(rows, 4),
            "responses": torch.ones(rows, 2, dtype=torch.long),
            "response_mask": torch.ones(rows, 2, dtype=torch.long),
        }, meta_info={"rollout_policy_version": 7, "top_k_strategy": "only_stu"})
        with patch("torch.cuda.synchronize"), patch.dict(os.environ, {"OPENMOPD_SCORING_CHECK": "0"}):
            output = ActorRolloutRefWorker._score_large_batch(worker, data)
        return calls, output

    def test_pending_update_publishes_only_after_final_scoring_microbatch(self):
        calls, output = self.score(True, True)
        self.assertEqual(calls, [(False, 7), (False, 7), (True, 7)])
        self.assertEqual(output.meta_info["scoring_policy_version"], 7)
        self.assertEqual(output.meta_info["learner_policy_version"], 8)
        self.assertTrue(torch.all(output.batch["old_log_probs"] == 7))

    def test_first_step_and_single_microbatch(self):
        for pending in (False, True):
            for rows in (1, 3):
                with self.subTest(pending=pending, rows=rows):
                    calls, output = self.score(True, pending, rows)
                    self.assertEqual([c[0] for c in calls], [False] * (rows - 1) + [True])
                    self.assertEqual(output.meta_info["learner_policy_version"], 7 + int(pending))

    def test_synchronous_scoring_is_unchanged(self):
        calls, output = self.score(False, False)
        self.assertEqual(calls, [(True, 7)] * 3)
        self.assertEqual(output.meta_info["learner_policy_version"], 7)

    def test_mixed_scoring_versions_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "different policy versions"):
            self.score(True, True, wrong_version=True)

    def test_launcher(self):
        repo = Path(__file__).resolve().parents[4]
        env = dict(os.environ, OPENMOPD_N_GPUS_PER_NODE="1", OPENMOPD_TRAIN_BATCH_SIZE="8",
                   CPU_DP="true", LARGE_BATCH="true", LARGE_BATCH_CPU_ASYNC="true", CPU_ADAM_ASYNC="true",
                   TOP_K_STRATEGY="only_stu", TOKEN_BATCHING_ENABLED="false", OPENMOPD_NUM_STEPS="3")
        def launch(overrides):
            return subprocess.run(["bash", str(repo / "r2.sh"), "--dry-run"],
                                  env={**env, **overrides}, capture_output=True, text=True)
        result = launch({})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("actor_rollout_ref.rollout.large_batch_cpu_async=true", result.stdout)
        for overrides in ({"OPENMOPD_N_GPUS_PER_NODE": "4"}, {"CPU_ADAM_ASYNC": "false"},
                          {"CPU_DP": "false"}, {"TOP_K_STRATEGY": "top_p_intersec"}):
            with self.subTest(overrides=overrides):
                self.assertNotEqual(launch(overrides).returncode, 0)
        result = launch({"OPENMOPD_N_GPUS_PER_NODE": "4", "LARGE_BATCH_CPU_ASYNC": "false",
                         "CPU_ADAM_ASYNC": "false", "TOP_K_STRATEGY": "top_p_intersec"})
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
