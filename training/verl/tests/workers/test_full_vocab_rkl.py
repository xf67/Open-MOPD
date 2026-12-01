# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""CPU numerical oracle, independent of Ray/vLLM/FlashAttention imports.

Run directly with Python or pytest. No models or network access required.
"""
import copy
import importlib.util
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("full_vocab_rkl", ROOT / "verl/utils/full_vocab_rkl.py")
rkl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rkl)


def dense_oracle(h, w, th, tw, mask, denominator, b=None, tb=None, temperature=1):
    # Deliberately independent expression: KLDivLoss's target is student p.
    sl = F.linear(h, w, b) / temperature
    tl = F.linear(th, tw, tb).detach() / temperature
    dtype = torch.float64 if sl.dtype == torch.float64 else torch.float32
    lp = sl.to(dtype).log_softmax(-1)
    lq = tl.to(dtype).log_softmax(-1)
    return (F.kl_div(lq, lp, reduction="none", log_target=True).sum(-1) * mask).sum() / denominator


class FullRKLTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def compare(self, chunk, bias, dtype=torch.double, temperature=1, frozen=False):
        h = torch.randn(2, 5, 4, dtype=dtype, requires_grad=True)
        w = torch.randn(11, 4, dtype=dtype, requires_grad=not frozen)
        b = torch.randn(11, dtype=dtype, requires_grad=True) if bias else None
        th = torch.randn(2, 5, 6, dtype=dtype, requires_grad=True)
        tw = torch.randn(11, 6, dtype=dtype, requires_grad=True)
        tb = torch.randn(11, dtype=dtype, requires_grad=True) if bias else None
        mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 0, 0]])
        kwargs = dict(bias=b, teacher_bias=tb, denominator=9, temperature=temperature)
        actual = rkl.chunked_reverse_kl(h, w, th, tw, mask, chunk_size=chunk, **kwargs)
        expected = dense_oracle(h, w, th, tw, mask, 9, b, tb, temperature)
        params = [x for x in (h, w, b) if x is not None and x.requires_grad]
        ga = torch.autograd.grad(actual * 2.3, params)
        ge = torch.autograd.grad(expected * 2.3, params)
        tol = 1e-11 if dtype == torch.double else 2e-6
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        for a, e in zip(ga, ge, strict=True):
            torch.testing.assert_close(a, e, rtol=tol, atol=tol)
        self.assertIsNone(th.grad)
        self.assertIsNone(tw.grad)
        if bias:
            self.assertIsNone(tb.grad)

    def test_loss_and_all_parameter_gradients(self):
        for chunk in (1, 3, 6, 100):
            for bias in (False, True):
                with self.subTest(chunk=chunk, bias=bias):
                    self.compare(chunk, bias)

    def test_temperature_and_frozen_head(self):
        self.compare(3, True, temperature=0.7, frozen=True)

    def test_float32(self):
        self.compare(3, True, dtype=torch.float32)

    def test_gradcheck(self):
        h = torch.randn(3, 2, dtype=torch.double, requires_grad=True)
        w = torch.randn(5, 2, dtype=torch.double, requires_grad=True)
        th, tw, mask = torch.randn_like(h), torch.randn_like(w), torch.tensor([1, 0, 1])
        self.assertTrue(
            torch.autograd.gradcheck(lambda h, w: rkl.chunked_reverse_kl(h, w, th, tw, mask, chunk_size=2), (h, w))
        )

    def test_split_accumulation_matches_one_dense_update(self):
        h = torch.randn(5, 4, 3, dtype=torch.double, requires_grad=True)
        w = torch.randn(9, 3, dtype=torch.double, requires_grad=True)
        th = torch.randn_like(h)
        teachers = [torch.randn_like(w), torch.randn_like(w)]
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]])
        denom = int(mask.sum())
        actual = 0
        # Unequal teacher groups and unequal token counts; includes a zero-token microbatch.
        for rows, teacher in (([0], 0), ([2, 4], 0), ([1, 3], 1)):
            actual = actual + rkl.chunked_reverse_kl(
                h[rows], w, th[rows], teachers[teacher], mask[rows], denominator=denom, chunk_size=3
            )
        expected = sum(
            dense_oracle(h[[i]], w, th[[i]], teachers[0 if i in (0, 2, 4) else 1], mask[[i]], denom) for i in range(5)
        )
        ga, ge = torch.autograd.grad(actual, (h, w)), torch.autograd.grad(expected, (h, w))
        torch.testing.assert_close(actual, expected)
        for a, e in zip(ga, ge, strict=True):
            torch.testing.assert_close(a, e)
        # A real optimizer step also agrees, including weight decay and clipping.
        for grads in (ga, ge):
            p = torch.nn.Parameter(w.detach().clone())
            opt = torch.optim.AdamW([p], lr=1e-3)
            p.grad = grads[1].clone()
            torch.nn.utils.clip_grad_norm_([p], 0.05)
            opt.step()
            if grads is ga:
                reference = p.detach().clone()
            else:
                torch.testing.assert_close(p, reference)

    def test_head_context_and_tied_backbone_gradient(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(13, 5, dtype=torch.double)
                self.projection = torch.nn.Linear(5, 5, dtype=torch.double)
                self.lm_head = torch.nn.Linear(5, 13, bias=False, dtype=torch.double)
                self.lm_head.weight = self.embedding.weight

            def forward(self, ids):
                # Each response depends on its prompt as in a causal backbone.
                hidden = self.projection(self.embedding(ids).cumsum(1)).tanh()
                return self.lm_head(hidden)

        student, teacher = Toy(), Toy()
        ids = torch.randint(13, (2, 7))
        mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
        ref = copy.deepcopy(student)
        sl, tl = ref(ids)[:, -4:-1], teacher(ids)[:, -4:-1].detach()
        expected = (
            F.kl_div(tl.log_softmax(-1), sl.log_softmax(-1), reduction="none", log_target=True).sum(-1) * mask
        ).sum() / mask.sum()
        expected.backward()
        for response_only in (False, True):
            student.zero_grad()
            with torch.no_grad(), rkl.teacher_hidden_head(teacher, mask, response_only) as target:
                teacher(ids)
            with rkl.student_rkl_head(student, target, mask, response_only=response_only, chunk_size=4):
                actual = student(ids)
            actual.backward()
            torch.testing.assert_close(actual, expected)
            for p, q in zip(student.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad)
            self.assertEqual(student(ids).shape, (2, 7, 13))
            # Stored teacher targets survive a subsequent teacher weight-slot overwrite.
            snapshot = target["weight"].clone()
            with torch.no_grad():
                old = teacher.lm_head.weight.clone()
                teacher.lm_head.weight.add_(1)
                torch.testing.assert_close(snapshot, target["weight"])
                teacher.lm_head.weight.copy_(old)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        original = student.lm_head.forward
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with rkl.student_rkl_head(student, target, mask):
                raise RuntimeError("intentional")
        self.assertEqual(student.lm_head.forward, original)

    def test_bfloat16_autocast(self):
        h = torch.randn(2, 6, 4, requires_grad=True)
        w = torch.randn(17, 4, requires_grad=True)
        th, tw = torch.randn_like(h), torch.randn_like(w)
        mask = torch.ones(2, 6)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = rkl.chunked_reverse_kl(h, w, th, tw, mask, chunk_size=4)
            expected = dense_oracle(h, w, th, tw, mask, 12)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        ga, ge = torch.autograd.grad(actual, (h, w)), torch.autograd.grad(expected, (h, w))
        for a, e in zip(ga, ge, strict=True):
            self.assertLess(float((a - e).norm() / e.norm()), 0.02)

    def test_invalid_inputs(self):
        h, w = torch.randn(2, 4), torch.randn(9, 4)
        for kwargs in ({"chunk_size": 0}, {"temperature": 0}, {"denominator": 0}):
            with self.assertRaises(ValueError):
                rkl.chunked_reverse_kl(h, w, h, w, torch.ones(2), **kwargs)
        with self.assertRaises(ValueError):
            rkl.chunked_reverse_kl(h, w, h, w, torch.tensor([0.5, 1]))
        with self.assertRaises(ValueError):
            rkl.chunked_reverse_kl(h, w, h, w[:-1], torch.ones(2))
        with self.assertRaises(ValueError):
            rkl.chunked_reverse_kl(h, w, h, w, torch.zeros(2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
