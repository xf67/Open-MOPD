# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Fixed-token sampler and real rollout assembly, with a CPU fake inference engine."""
import copy
import os
from pathlib import Path
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from vllm import SamplingParams

from verl import DataProto
from verl.utils.fixed_response import fixed_sampling_params, fixed_training_length, validate_fixed_response_config
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout


class FixedResponseTests(unittest.TestCase):
    def config(self, **kwargs):
        return OmegaConf.create(dict(name="vllm", mode="sync", fixed_response_tokens=3,
                                     fixed_blocked_token_ids=[9], response_length=5, prompt_length=2,
                                     max_model_len=7, calculate_log_probs=False, balanced_rollout=False,
                                     max_num_seqs=2, val_kwargs=dict(max_tokens=5, top_k=-1, top_p=1.0,
                                                                   temperature=1.0), **kwargs))

    def test_config_boundaries(self):
        config = self.config()
        validate_fixed_response_config(config)
        for key, value in [("fixed_response_tokens", -1), ("fixed_response_tokens", True),
                           ("fixed_response_tokens", 6), ("fixed_response_tokens", 1.5),
                           ("fixed_blocked_token_ids", [-1]), ("mode", "async"), ("name", "sglang")]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_fixed_response_config({**config, key: value})
        validate_fixed_response_config({**config, "name": "sglang", "fixed_response_tokens": 0})

    def test_cloned_params_and_stop_suppression(self):
        base = SamplingParams(max_tokens=5, temperature=0.7, stop=["END"], stop_token_ids=[8])
        original = copy.deepcopy(base)
        result = fixed_sampling_params([base, base.clone()], 3, [0, 2, 9])
        for params in result:
            self.assertEqual((params.min_tokens, params.max_tokens), (3, 3))
            self.assertTrue(params.ignore_eos)
            self.assertEqual(params.stop, [])
            self.assertTrue({0, 2, 8, 9}.issubset(params.all_stop_token_ids))
            self.assertEqual(params.temperature, 0.7)
        self.assertEqual(base, original)
        self.assertIs(fixed_sampling_params(base, 0), base)
        self.assertEqual(fixed_training_length(self.config(), is_validate=True), 0)
        self.assertEqual(fixed_training_length(self.config(), do_sample=False), 0)

    def rollout(self, *, fixed=3, validate=False, sample=True, balanced=False, returned=None, context=7):
        worker = object.__new__(vLLMRollout)
        worker.config = self.config()
        worker.config.fixed_response_tokens = fixed
        worker.config.max_model_len = context
        worker.pad_token_id = 0
        worker.lora_kwargs = {}
        worker.sampling_params = SamplingParams(max_tokens=5, stop_token_ids=[8], temperature=0.7)
        original = copy.deepcopy(worker.sampling_params)
        observed = []

        def generate(prompts, sampling_params, **kwargs):
            params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
            observed.extend(params)
            # Deliberately include EOS mid-response: assembly must use length in benchmark mode.
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=returned if returned is not None else [4, 2, 7])])
                    for _ in prompts]

        worker.inference_engine = SimpleNamespace(generate=generate)
        worker._use_balanced_rollout = lambda *args: balanced
        worker._balanced_queue = object()
        worker._balanced_calls = 0

        def balanced_generate(engine, prompts, max_tokens, make_params, **kwargs):
            params = [make_params(limit) for limit in max_tokens]
            outputs = generate(prompts, params)
            return outputs, dict(rank=0, own_done=2, prompts=2, stolen_done=0, gen_tokens=6, busy_s=0, wait_s=0)

        data = DataProto.from_dict(tensors={
            "input_ids": torch.tensor([[5, 6], [7, 8]]),
            "attention_mask": torch.ones(2, 2, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1], [0, 1]]),
        }, non_tensors={"rollout_max_tokens": np.array([1, 2])},
            meta_info={"eos_token_id": 2, "validate": validate, "do_sample": sample})
        with patch("verl.utils.balanced_rollout.balanced_generate", side_effect=balanced_generate), \
             patch("torch.distributed.get_rank", return_value=0):
            result = worker.generate_sequences(data)
        self.assertEqual(worker.sampling_params, original)
        return result, observed

    def test_training_overrides_domain_budgets_and_preserves_padding(self):
        for balanced in (False, True):
            with self.subTest(balanced=balanced):
                result, observed = self.rollout(balanced=balanced)
                self.assertEqual(result.batch["responses"].shape, (2, 5))
                self.assertEqual(result.batch["attention_mask"][:, 2:].tolist(), [[1, 1, 1, 0, 0]] * 2)
                for params in observed:
                    self.assertEqual((params.min_tokens, params.max_tokens), (3, 3))
                    self.assertTrue({0, 2, 9}.issubset(params.all_stop_token_ids))

    def test_validation_greedy_and_disabled_are_unchanged(self):
        for args, lengths in [({"validate": True}, [5, 5]), ({"sample": False}, [5, 5]),
                              ({"fixed": 0}, [1, 2])]:
            with self.subTest(args=args):
                result, observed = self.rollout(**args)
                self.assertEqual([p.max_tokens for p in observed], lengths)
                self.assertTrue(all(p.min_tokens == 0 and not p.ignore_eos for p in observed))
                self.assertEqual(result.batch["attention_mask"][:, 2:].tolist(), [[1, 1, 0, 0, 0]] * 2)

    def test_short_outputs_and_context_overflow_fail(self):
        with self.assertRaisesRegex(RuntimeError, "expected 3 tokens"):
            self.rollout(returned=[4, 2])
        with self.assertRaisesRegex(ValueError, "exceeds max_model_len"):
            self.rollout(context=4)

    def test_launcher(self):
        repo = Path(__file__).resolve().parents[4]
        env = dict(os.environ, OPENMOPD_FIXED_RESPONSE_TOKENS="3", OPENMOPD_FIXED_BLOCKED_IDS="8,9")
        result = subprocess.run(["bash", str(repo / "r2.sh"), "--dry-run"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fixed_response_tokens=3", result.stdout)
        # The launcher shell-quotes brackets; parse its emitted command before asserting the argument.
        import shlex
        self.assertIn("actor_rollout_ref.rollout.fixed_blocked_token_ids=[8,9]", shlex.split(result.stdout))
        for key, value in [("OPENMOPD_FIXED_RESPONSE_TOKENS", "-1"), ("OPENMOPD_FIXED_BLOCKED_IDS", "8,bad")]:
            bad = subprocess.run(["bash", str(repo / "r2.sh"), "--dry-run"],
                                 env={**env, key: value}, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
