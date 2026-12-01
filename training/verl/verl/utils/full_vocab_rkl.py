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
"""Full-vocabulary KL(student || frozen teacher), bounded by token chunks.

This is a direct differentiable KL, not a sampled reward, top-k approximation,
or PPO surrogate. Gradients are calculated while each chunk's logits are live.
Only d(hidden), d(head) and a scalar loss survive forward. The outer backward
propagates those gradients through the student backbone once. Higher-order
derivatives are intentionally unsupported.
"""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def reverse_kl(student_logits, teacher_logits):
    """Per-position, full-vocabulary RKL. FP32 reductions (FP64 for oracle tests)."""
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    lp = F.log_softmax(student_logits.to(dtype), dim=-1)
    lq = F.log_softmax(teacher_logits.detach().to(dtype), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1)


class _ChunkedRKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        bias,
        teacher_hidden,
        teacher_weight,
        teacher_bias,
        mask,
        denominator,
        chunk_size,
        temperature,
    ):
        flat = hidden.reshape(-1, hidden.shape[-1])
        target = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
        valid = mask.reshape(-1)
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        loss = torch.zeros((), device=hidden.device, dtype=dtype)
        gh = torch.zeros_like(flat) if ctx.needs_input_grad[0] else None
        gw = torch.zeros_like(weight, dtype=dtype) if ctx.needs_input_grad[1] else None
        gb = torch.zeros_like(bias, dtype=dtype) if bias is not None and ctx.needs_input_grad[2] else None
        # Teacher head can be kept on the host between micro-batches. It is never
        # differentiated, and only this teacher's head is resident for this call.
        tw = teacher_weight.detach().to(device=hidden.device)
        tb = None if teacher_bias is None else teacher_bias.detach().to(device=hidden.device)
        for start in range(0, flat.shape[0], chunk_size):
            end = min(start + chunk_size, flat.shape[0])
            with torch.no_grad():
                th = target[start:end].to(device=hidden.device, dtype=tw.dtype)
                teacher_logits = F.linear(th, tw, tb) / temperature
            with torch.enable_grad():
                h = flat[start:end].detach().requires_grad_(gh is not None)
                w = weight.detach().requires_grad_(gw is not None)
                b = None if bias is None else bias.detach().requires_grad_(gb is not None)
                student_logits = F.linear(h, w, b) / temperature
                per_token = reverse_kl(student_logits, teacher_logits)
                value = (per_token * valid[start:end].to(per_token)).sum() / denominator
                tensors = [x for x in (h, w, b) if x is not None and x.requires_grad]
                grads = iter(torch.autograd.grad(value, tensors)) if tensors else iter(())
                if gh is not None:
                    gh[start:end] = next(grads)
                if gw is not None:
                    gw.add_(next(grads))
                if gb is not None:
                    gb.add_(next(grads))
            loss.add_(value.detach())
            del teacher_logits, student_logits, per_token, value
        # Sum head contributions in FP32, then round once to the parameter dtype.
        ctx.save_for_backward(
            gh, None if gw is None else gw.to(weight.dtype), None if gb is None else gb.to(bias.dtype)
        )
        ctx.hidden_shape = hidden.shape
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        gh, gw, gb = ctx.saved_tensors
        return (
            None if gh is None else gh.reshape(ctx.hidden_shape) * scale,
            None if gw is None else gw * scale,
            None if gb is None else gb * scale,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_reverse_kl(
    hidden,
    weight,
    teacher_hidden,
    teacher_weight,
    mask,
    *,
    bias=None,
    teacher_bias=None,
    denominator=None,
    chunk_size=256,
    temperature=1.0
):
    """Sum(mask * KL) / denominator, with no implicit temperature-squared factor.

    ``denominator`` must be the total valid response-token count across the
    entire accumulation window; it must not be recomputed per teacher/micro-batch.
    Prompt rows may be included with zero mask (full-head mode) or sliced out by
    the caller (response-only mode). This function does not skip masked chunks.
    """
    if chunk_size < 1 or int(chunk_size) != chunk_size or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("RKL requires chunk_size >= 1 and temperature > 0")
    if hidden.shape[:-1] != teacher_hidden.shape[:-1] or mask.shape != hidden.shape[:-1]:
        raise ValueError("student, teacher and mask token dimensions must match")
    if weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError("RKL requires identical vocabulary size and token ID order")
    if mask.requires_grad or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("RKL mask must be a non-differentiable binary tensor")
    denominator = float(mask.sum()) if denominator is None else float(denominator)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("RKL requires a positive global response-token denominator")
    return _ChunkedRKL.apply(
        hidden,
        weight,
        bias,
        teacher_hidden,
        teacher_weight,
        teacher_bias,
        mask,
        denominator,
        int(chunk_size),
        float(temperature),
    )


def prediction_rows(hidden, response_mask, response_only):
    """Align row t with target t+1; rollout is left-prompt/right-response padded."""
    width = response_mask.shape[1]
    if hidden.ndim != 3 or hidden.shape[0] != response_mask.shape[0] or hidden.shape[1] <= width:
        raise ValueError("RKL requires padded [batch, prompt+response, hidden] outputs")
    if response_only:
        return hidden[:, -width - 1 : -1], response_mask
    mask = response_mask.new_zeros(hidden.shape[:2])
    mask[:, -width - 1 : -1] = response_mask
    return hidden, mask


def find_head(module):
    heads = [sub for name, sub in module.named_modules() if name.split(".")[-1] == "lm_head"]
    if len(heads) != 1 or not isinstance(heads[0], torch.nn.Linear):
        raise ValueError("RKL currently requires a single dense Linear lm_head")
    return heads[0]


@contextmanager
def teacher_hidden_head(module, response_mask, response_only=False):
    """Capture hidden states and an immutable CPU head while FSDP parameters are live."""
    head = find_head(module)
    original = head.forward
    captured = {}

    def forward(hidden):
        if captured:
            raise RuntimeError("teacher head executed more than once")
        rows, _ = prediction_rows(hidden, response_mask, response_only)
        captured.update(
            hidden=rows.detach().to("cpu", copy=True),
            weight=head.weight.detach().to("cpu", copy=True),
            bias=None if head.bias is None else head.bias.detach().to("cpu", copy=True),
        )
        return hidden  # The caller discards output.logits; no vocabulary projection here.

    head.forward = forward
    try:
        yield captured
        if not captured:
            raise RuntimeError("teacher model bypassed lm_head")
    finally:
        head.forward = original


@contextmanager
def student_rkl_head(module, target, response_mask, *, response_only=False, **loss_kwargs):
    """Return scalar loss as model.logits so FSDP backward hooks remain on its graph."""
    head = find_head(module)
    original = head.forward

    def forward(hidden):
        rows, mask = prediction_rows(hidden, response_mask, response_only)
        return chunked_reverse_kl(
            rows,
            head.weight,
            target["hidden"],
            target["weight"],
            mask,
            bias=head.bias,
            teacher_bias=target["bias"],
            **loss_kwargs
        )

    head.forward = forward
    try:
        yield
    finally:
        head.forward = original
