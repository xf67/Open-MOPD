# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""CPU worker-contract checks. CUDA/FSDP slot integration has a separate GPU test."""
import ast
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from test_full_vocab_rkl import rkl

ROOT = Path(__file__).resolve().parents[2] / "verl"


def load_cpu_module(path, injected=None):
    # Avoid importing optional Ray/vLLM packages in a CPU-only environment.
    tree = ast.parse(path.read_text())
    tree.body = [
        node for node in tree.body if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("verl")
    ]
    scope = {} if injected is None else dict(injected)
    exec(compile(tree, str(path), "exec"), scope)
    return scope


helpers = load_cpu_module(ROOT / "utils/large_batch.py")
routing_tree = ast.parse((ROOT / "workers/routed_teacher_scoring.py").read_text())
routing = next(
    node for node in routing_tree.body if isinstance(node, ast.FunctionDef) and node.name == "teacher_row_groups"
)
exec(compile(ast.Module(body=[routing], type_ignores=[]), "<routing>", "exec"), helpers)
worker_module = load_cpu_module(
    ROOT / "workers/rkl_training.py",
    {
        **helpers,
        "student_rkl_head": rkl.student_rkl_head,
        "teacher_hidden_head": rkl.teacher_hidden_head,
    },
)


class Config(dict):
    __getattr__ = dict.__getitem__


def configs():
    rollout = Config(
        cpu_dp=True,
        large_batch=True,
        student_teacher_pipeline=True,
        share_weights=True,
        pipeline_gradient_offload=True,
        cpu_adam_async=False,
        train_token_budget=8,
        rkl_chunk_size=3,
        rkl_response_only=False,
    )
    actor = Config(ppo_epochs=1, entropy_coeff=0, loss_agg_mode="token-mean", ppo_mini_batch_size=3)
    return rollout, actor


class WorkerContractTest(unittest.TestCase):
    def test_rejects_incompatible_algorithms_and_async(self):
        rollout, actor = configs()
        validate = worker_module["validate_options"]
        validate(rollout, actor, 1)
        for key, value in [
            ("cpu_dp", False),
            ("cpu_adam_async", True),
            ("cpu_adam_async", None),
            ("teacher_temperature", 0.7),
            ("rkl_chunk_size", 0),
            ("pipeline_optimizer_backend", "cuda"),
            ("large_batch_cpu_async", True),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(Config(rollout, **{key: value}), actor, 1)
        for key, value in [
            ("ppo_epochs", 2),
            ("entropy_coeff", 0.1),
            ("use_kl_loss", True),
            ("loss_agg_mode", "seq-mean-token-mean"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(rollout, Config(actor, **{key: value}), 1)
        with self.assertRaises(ValueError):
            validate(rollout, actor, 2)

    def test_driver_batch_size_before_worker_rollout_expansion(self):
        rollout, actor = configs()
        rollout["n"] = 2
        trainer = SimpleNamespace(
            full_vocab_rkl=True,
            use_mt_opd=True,
            mt_domain_weighting="domain_routing",
            mt_conflict_policy="none",
            use_critic=False,
            use_reference_policy=False,
            mt_target_gradient_shares=None,
            mt_normalize_reward_scale=False,
            token_batching=False,
            speed_balance=False,
            balanced_rollout=False,
            config=SimpleNamespace(
                actor_rollout_ref=SimpleNamespace(rollout=rollout, actor=actor),
                trainer=SimpleNamespace(n_gpus_per_node=1, nnodes=1, critic_warmup=0),
                algorithm=Config(rollout_correction=Config(rollout_is=None, rollout_rs=None)),
                data=Config(train_batch_size=3),
            ),
        )
        validate = worker_module["validate_trainer"]
        validate(trainer)
        actor["ppo_mini_batch_size"] = 6
        with self.assertRaises(ValueError):
            validate(trainer)
        actor["ppo_mini_batch_size"] = 3
        trainer.config.algorithm["rollout_correction"]["rollout_is"] = "token_is"
        with self.assertRaises(ValueError):
            validate(trainer)

    def test_worker_routing_denominator_and_one_update(self):
        torch.manual_seed(41)
        torch.set_num_threads(1)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(19, 4, dtype=torch.double)
                self.lm_head = torch.nn.Linear(4, 19, dtype=torch.double)
                self.config = SimpleNamespace(model_type="smollm3")
                self.compute_device = torch.device("cpu")

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.lm_head(self.embedding(input_ids).cumsum(1).tanh()))

        student, teachers = Model(), [Model(), Model()]
        roll, actor = configs()
        ids = torch.randint(19, (3, 7))
        mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0]])
        attention = torch.cat((torch.ones(3, 4, dtype=torch.long), mask), 1)
        tensors = dict(
            input_ids=ids,
            attention_mask=attention,
            position_ids=attention.cumsum(1) - 1,
            response_mask=mask,
            responses=ids[:, -3:],
        )
        dense_loss = 0
        for row, teacher in enumerate((teachers[0], teachers[1], teachers[0])):
            sl = student(ids[[row]]).logits[:, -4:-1].log_softmax(-1)
            tl = teacher(ids[[row]]).logits[:, -4:-1].log_softmax(-1).detach()
            dense_loss += (F.kl_div(tl, sl, reduction="none", log_target=True).sum(-1) * mask[row]).sum() / mask.sum()
        dense_loss.backward()
        expected = [p.grad.clone() for p in student.parameters()]
        student.zero_grad()
        real_opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
        events, observed = [], []
        opt = SimpleNamespace(
            version=0,
            zero_grad=real_opt.zero_grad,
            begin_microbatch=lambda final: events.append(("micro", final)),
            last_metrics={"cpu_dp/global_grad_norm": 0},
            param_groups=real_opt.param_groups,
        )

        def step():
            observed.extend(p.grad.clone() for p in student.parameters())
            real_opt.step()
            opt.version += 1

        pipeline = SimpleNamespace(
            wait_for_student=lambda: None,
            begin_teacher_only=lambda ids: events.append(("teacher", ids)),
            finish_cycle=lambda: None,
            abort=lambda: events.append(("abort",)),
        )
        pool = {
            role: SimpleNamespace(
                reward_module=t,
                use_remove_padding=False,
                use_fused_kernels=False,
                _do_switch_chat_template=False,
                _teacher_layer_pipeline=pipeline,
            )
            for role, t in zip(("rm", "mt_rm_1"), teachers, strict=True)
        }
        worker = SimpleNamespace(
            config=SimpleNamespace(rollout=roll, actor=actor),
            world_size=1,
            _scoring_layer_pipeline=pipeline,
            fused_worker_dict=pool,
            get_fused_worker_by_name=pool.get,
            actor_module_fsdp=student,
            actor_optimizer=opt,
            _assert_published_policy=lambda data=None: opt.version,
            actor=SimpleNamespace(use_remove_padding=False, use_fused_kernels=False, _optimizer_step=step),
            actor_lr_scheduler=SimpleNamespace(step=lambda: events.append(("scheduler",))),
        )

        class Batch:
            batch = tensors
            meta_info = {"rollout_policy_version": 0, "mt_teacher_domains": ["a", "b"]}
            non_tensor_batch = {"domain": np.array(["a", "b", "a"])}

            def __len__(self):
                return 3

        class CPUProxy:
            cuda = SimpleNamespace(max_memory_allocated=lambda: 0)
            autocast = staticmethod(lambda **kw: nullcontext())

            def __getattr__(self, name):
                return getattr(torch, name)

        original = worker_module["torch"]
        worker_module["torch"] = CPUProxy()
        try:
            metrics = worker_module["update_rkl"](worker, Batch())
        finally:
            worker_module["torch"] = original
        self.assertAlmostEqual(metrics["rkl/loss"], float(dense_loss.detach()), places=12)
        for actual, want in zip(observed, expected, strict=True):
            torch.testing.assert_close(actual, want, rtol=1e-11, atol=1e-11)
        self.assertEqual(metrics["pipeline/published_version"], 1)
        self.assertEqual(
            [e for e in events if e[0] == "teacher"], [("teacher", [0]), ("teacher", [0]), ("teacher", [1])]
        )
        self.assertEqual([e for e in events if e[0] == "micro"], [("micro", False), ("micro", False), ("micro", True)])
        self.assertNotIn(("abort",), events)
        self.assertTrue(all(p.grad is None for t in teachers for p in t.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
