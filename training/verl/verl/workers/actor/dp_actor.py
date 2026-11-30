# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import logging
import math
import os
from contextlib import nullcontext
from typing import Callable

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl.utils import chunked_head
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, global_loss_denominator, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import (
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_rank,
    ulysses_pad,
    ulysses_pad_and_slice_inputs,
)
from verl.workers.actor import BasePPOActor
from verl.workers.actor.mt_opd import refresh_opd_advantage
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor", "_compute_delta_opd_rm_scores"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _cpu_dp_allreduce(local):
    """Sum a scalar loss denominator over ranks on gloo (never NCCL)."""
    value = local.detach().to("cpu", torch.float64).reshape(1)
    torch.distributed.all_reduce(value)
    return value.to(device=local.device, dtype=torch.float32).reshape(())


def _actor_update_nvtx(phase: str):
    """Mark training phases without synchronizing CUDA or requiring the nvtx package."""
    if get_device_name() == "cuda" and torch.cuda.is_available():
        return torch.cuda.nvtx.range(f"openmopd::compute::actor_update::{phase}")
    return nullcontext()


def _align_rmpad_topk_ids_for_ulysses(
    topk_ids: torch.Tensor,
    *,
    local_token_count: int,
    padding_size: int,
    sp_size: int,
    sp_rank: int,
) -> torch.Tensor:
    """Align externally supplied remove-padding top-k ids with local SP logits.

    ``student_top_k_ids`` is unpadded before the actor forward and therefore
    initially covers the full packed sequence. Ulysses pads that packed
    sequence at the end and gives each SP rank one contiguous slice. The token
    ids used to gather local student logits must receive the identical
    transformation before the gather; gathering them across ranks only after
    the local log-prob computation is too late.

    Already-local ids are accepted so this helper remains safe if a caller
    starts pre-sharding them upstream. Any other shape is rejected instead of
    relying on a later, opaque ``torch.gather`` size error.
    """
    if topk_ids.ndim != 2:
        raise ValueError(f"remove-padding top-k ids must be [tokens, K], got {tuple(topk_ids.shape)}")
    if sp_size <= 1:
        if topk_ids.size(0) != local_token_count:
            raise ValueError(
                "top-k ids do not align with actor logits: "
                f"ids={tuple(topk_ids.shape)}, local_token_count={local_token_count}"
            )
        return topk_ids
    if not 0 <= sp_rank < sp_size:
        raise ValueError(f"invalid Ulysses SP rank {sp_rank} for size {sp_size}")
    if topk_ids.size(0) == local_token_count:
        return topk_ids

    global_token_count = local_token_count * sp_size - padding_size
    if topk_ids.size(0) != global_token_count:
        raise ValueError(
            "global top-k ids do not align with Ulysses-partitioned actor logits: "
            f"ids={tuple(topk_ids.shape)}, local_token_count={local_token_count}, "
            f"padding_size={padding_size}, sp_size={sp_size}"
        )

    if padding_size:
        padding = torch.zeros(
            (padding_size, topk_ids.size(1)),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )
        topk_ids = torch.cat((topk_ids, padding), dim=0)
    start = sp_rank * local_token_count
    return topk_ids.narrow(0, start, local_token_count).contiguous()


def _compute_delta_opd_rm_scores(
    student_logp: torch.Tensor,
    teacher_rl_logp: torch.Tensor,
    teacher_ref_logp: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Direct-OPD dense top-k rewards.

    Direct-OPD uses the teacher RL/reference log-prob gap on student top-k ids,
    weighted by detached normalized student top-k probabilities.
    """
    if student_logp.shape != teacher_rl_logp.shape or student_logp.shape != teacher_ref_logp.shape:
        raise ValueError(
            "Direct-OPD tensors must have the same shape: "
            f"student_logp={tuple(student_logp.shape)}, "
            f"teacher_rl_logp={tuple(teacher_rl_logp.shape)}, "
            f"teacher_ref_logp={tuple(teacher_ref_logp.shape)}"
        )
    if student_logp.dim() != 3:
        raise ValueError(f"Direct-OPD expects [B, T, K] tensors, got {tuple(student_logp.shape)}")
    if valid_mask is not None and valid_mask.shape != student_logp.shape:
        raise ValueError(
            "Direct-OPD valid_mask must have the same shape as log-prob tensors: "
            f"valid_mask={tuple(valid_mask.shape)}, student_logp={tuple(student_logp.shape)}"
        )

    if valid_mask is not None:
        valid_mask = valid_mask.bool()
        masked_student_logp = student_logp.detach().masked_fill(~valid_mask, -torch.inf)
    else:
        masked_student_logp = student_logp.detach()

    delta = teacher_rl_logp.detach() - teacher_ref_logp.detach()
    if valid_mask is not None:
        delta = delta.masked_fill(~valid_mask, 0.0)

    student_weights = torch.softmax(masked_student_logp, dim=-1)
    student_weights = torch.nan_to_num(student_weights, nan=0.0, posinf=0.0, neginf=0.0)
    rm_scores = (student_weights * delta).detach()
    return rm_scores, delta.detach()


def _compute_exopd_rm_scores(
    opd_rm_scores: torch.Tensor,
    delta_rm_scores: torch.Tensor,
    exopd_lambda: float,
) -> torch.Tensor:
    """Combine standard OPD with Direct-OPD to get reward extrapolation.

    G-OPD reframes on-policy distillation as dense KL-constrained RL, where the
    optimum is

        log pi_theta = log pi* + (lambda - 1) (log pi* - log pi_ref)

    Standard OPD is the lambda = 1 special case. The extra term is exactly what
    Direct-OPD already computes -- ``student_weights * (log pi* - log pi_ref)``
    -- so extrapolation is a linear combination of two rewards this codebase
    already produces, not a new model path.

    lambda > 1 pushes the student past the teacher along the direction RL moved
    the teacher away from its own pre-RL base. lambda < 1 interpolates back
    toward the base.

    At lambda == 1 this returns ``opd_rm_scores`` unchanged, bit for bit, so the
    existing ``opd_kl`` recipe is recoverable exactly rather than approximately.
    """
    if opd_rm_scores.shape != delta_rm_scores.shape:
        raise ValueError(
            "ExOPD tensors must have the same shape: "
            f"opd_rm_scores={tuple(opd_rm_scores.shape)}, "
            f"delta_rm_scores={tuple(delta_rm_scores.shape)}"
        )
    if not math.isfinite(exopd_lambda):
        raise ValueError(f"exopd_lambda must be finite, got {exopd_lambda}")
    if exopd_lambda < 0:
        raise ValueError(f"exopd_lambda must be non-negative, got {exopd_lambda}")

    if exopd_lambda == 1.0:
        # identity by construction; skip the arithmetic so the tensor is
        # returned untouched and opd_kl stays exactly reproducible
        return opd_rm_scores.detach()

    return (opd_rm_scores + (exopd_lambda - 1.0) * delta_rm_scores).detach()


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

        # MT-OPD M4: refresh the OPD reward against the current student on every inner
        # update. Off-policy only; a no-op when strictly on-policy.
        self._opd_refresh_advantage = bool(self.config.get("opd_refresh_advantage", False))
        self._opd_reward_weight_mode = str(
            self.config.get("opd_reward_weight_mode", "student_p")
        )
        if self._opd_refresh_advantage and torch.distributed.get_rank() == 0:
            print(f"{role} opd_refresh_advantage=True mode={self._opd_reward_weight_mode}")

    def _log_prob_model_forward(self, prefetch_callback, prefetch_point, **model_inputs):
        if prefetch_callback is None:
            return self.actor_module(**model_inputs)
        if prefetch_point == "before_model_forward":
            prefetch_callback()
            return self.actor_module(**model_inputs)

        if prefetch_point == "first_decoder_layer_post":
            trigger_module = next(
                (module for module in self.actor_module.modules() if type(module).__name__.endswith("DecoderLayer")),
                None,
            )
        else:
            trigger_module = next((module for module in self.actor_module.modules() if isinstance(module, nn.Linear)), None)
        if trigger_module is None:
            raise RuntimeError(f"student model has no module for teacher prefetch point {prefetch_point}")
        triggered = False

        def trigger(*_args):
            nonlocal triggered
            if not triggered:
                triggered = True
                prefetch_callback()

        if prefetch_point == "first_linear_pre":
            hook = trigger_module.register_forward_pre_hook(trigger)
        elif prefetch_point in ("first_linear_post", "first_decoder_layer_post"):
            hook = trigger_module.register_forward_hook(trigger)
        else:
            raise ValueError(f"unsupported teacher prefetch point: {prefetch_point}")
        try:
            output = self.actor_module(**model_inputs)
        finally:
            hook.remove()
        if not triggered:
            raise RuntimeError(f"student prefetch point {prefetch_point} did not run during log-prob forward")
        return output

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False, top_k=0, student_top_k_ids=None,
        prefetch_callback=None, prefetch_point="before_microbatch",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
            topk_ids: # (bs, response_len, k)
            topk_log_probs: # (bs, response_len, k)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            topk_ids = None
            topk_log_probs = None
            
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                _chunk = chunked_head.chunk_size()
                if _chunk > 0 and not self.use_ulysses_sp and not self.use_fused_kernels:
                    # Chunked LM head: never materialize [total_nnz, vocab] logits (see verl/utils/chunked_head.py).
                    chunk_ids = None
                    if top_k > 0 and student_top_k_ids is not None:
                        chunk_ids = student_top_k_ids
                        if student_top_k_ids.ndim == 3:
                            if student_top_k_ids.size(-1) != top_k:
                                raise ValueError(
                                    f"student top-k width {student_top_k_ids.size(-1)} does not match K={top_k}"
                                )
                            if student_top_k_ids.shape[1] != seqlen:
                                full_student_top_k_ids = torch.zeros(
                                    (batch_size, seqlen, top_k),
                                    dtype=student_top_k_ids.dtype,
                                    device=student_top_k_ids.device,
                                )
                                full_student_top_k_ids[:, -response_length - 1 : -1, :] = student_top_k_ids
                                student_top_k_ids = full_student_top_k_ids
                            chunk_ids = student_top_k_ids.reshape(-1, top_k)[indices]
                    with chunked_head.student_head(
                        self.actor_module,
                        labels=input_ids_rmpad_rolled,
                        ids=chunk_ids,
                        temperature=temperature,
                        top_k=top_k,
                        entropy_fn=self.compute_entropy_from_logits if calculate_entropy else None,
                        chunk=_chunk,
                    ):
                        output = self._log_prob_model_forward(
                            prefetch_callback,
                            prefetch_point,
                            input_ids=input_ids_rmpad,
                            attention_mask=None,
                            position_ids=position_ids_rmpad,
                            **multi_modal_inputs,
                            use_cache=False,
                        )
                    head_out = output.logits
                    log_probs = head_out["log_probs"]
                    if calculate_entropy:
                        entropy_rmpad = head_out["entropy"]
                    if top_k > 0:
                        topk_ids = head_out["topk_ids"]
                        topk_log_probs = head_out["topk_log_probs"]
                else:
                    output = self._log_prob_model_forward(
                        prefetch_callback,
                        prefetch_point,
                        input_ids=input_ids_rmpad,
                        attention_mask=None,
                        position_ids=position_ids_rmpad,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )  # prevent model thinks we are generating
                
                    need_logits = top_k > 0

                    if self.use_fused_kernels and not need_logits:
                        log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                        entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                    else:
                        logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                        logits_rmpad.div_(temperature)

                        # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                        inplace_backward = True
                        if calculate_entropy:
                            inplace_backward = False
                    
                        # Optimization: when top_k > 0, compute log_softmax once and gather both
                        # log_probs and topk_log_probs to avoid duplicate computation and gradient
                        # issues from inplace operations
                        need_topk = top_k > 0
                        if need_topk:
                            # Compute log_softmax once for both target and topk tokens
                            # Note: we don't use inplace_backward here to ensure correct gradients
                            # when both log_probs and topk_log_probs are needed
                            log_probs_all = torch.log_softmax(logits_rmpad, dim=-1)
                            # Gather log_probs for target tokens
                            log_probs = log_probs_all.gather(
                                dim=-1, index=input_ids_rmpad_rolled.unsqueeze(-1)
                            ).squeeze(-1)
                        else:
                            log_probs = logprobs_from_logits(
                                logits=logits_rmpad,
                                labels=input_ids_rmpad_rolled,
                                inplace_backward=inplace_backward,
                            )

                        # compute entropy
                        if calculate_entropy:
                            if not self.config.entropy_checkpointing:
                                entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                            else:
                                entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                    self.compute_entropy_from_logits, logits_rmpad
                                )
                    
                        if need_topk:
                            if student_top_k_ids is not None:
                                # Use specific IDs from the rollout. They are padded
                                # [batch, sequence/response, K] in the DataProto and
                                # must follow the same remove-padding transform as
                                # the actor input before indexing packed logits.
                                topk_ids = student_top_k_ids
                                if student_top_k_ids.ndim == 3:
                                    if student_top_k_ids.size(-1) != top_k:
                                        raise ValueError(
                                            f"student top-k width {student_top_k_ids.size(-1)} does not match K={top_k}"
                                        )
                                    if student_top_k_ids.shape[1] != seqlen:
                                        full_student_top_k_ids = torch.zeros(
                                            (batch_size, seqlen, top_k),
                                            dtype=student_top_k_ids.dtype,
                                            device=student_top_k_ids.device,
                                        )
                                        full_student_top_k_ids[:, -response_length - 1 : -1, :] = student_top_k_ids
                                        student_top_k_ids = full_student_top_k_ids

                                    flat_ids = student_top_k_ids.reshape(-1, top_k)
                                    topk_ids = flat_ids[indices]

                                topk_ids = _align_rmpad_topk_ids_for_ulysses(
                                    topk_ids,
                                    local_token_count=log_probs_all.size(0),
                                    padding_size=pad_size if self.use_ulysses_sp else 0,
                                    sp_size=self.ulysses_sequence_parallel_size,
                                    sp_rank=get_ulysses_sequence_parallel_rank() if self.use_ulysses_sp else 0,
                                )

                            else:
                                # Legacy/resample behavior already produces ids for
                                # the local SP logits and needs no extra slicing.
                                _, topk_ids = torch.topk(logits_rmpad, k=top_k, dim=-1)

                            # Use pre-computed log_probs_all (always available when need_topk=True)
                            topk_log_probs = log_probs_all.gather(dim=-1, index=topk_ids)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if top_k > 0:
                        topk_ids = gather_outputs_and_unpad(
                            topk_ids,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        topk_log_probs = gather_outputs_and_unpad(
                            topk_log_probs,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                
                if top_k > 0:
                    full_topk_ids = pad_input(
                        hidden_states=topk_ids,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    full_topk_log_probs = pad_input(
                        hidden_states=topk_log_probs,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                
                if top_k > 0:
                    topk_ids = full_topk_ids[:, -response_length - 1 : -1, :]
                    topk_log_probs = full_topk_log_probs[:, -response_length - 1 : -1, :]

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self._log_prob_model_forward(
                    prefetch_callback,
                    prefetch_point,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating
                
                need_logits = top_k > 0
                if self.use_fused_kernels and not need_logits:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    
                    # Optimization: when top_k > 0, compute log_softmax once and gather both
                    # log_probs and topk_log_probs to avoid duplicate computation
                    need_topk = top_k > 0
                    if need_topk:
                        # Compute log_softmax once for both target and topk tokens
                        log_probs_all = torch.log_softmax(logits, dim=-1)
                        # Gather log_probs for target tokens (responses)
                        log_probs = log_probs_all.gather(
                            dim=-1, index=micro_batch["responses"].unsqueeze(-1)
                        ).squeeze(-1)
                    else:
                        log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    
                    if need_topk:
                        if student_top_k_ids is not None:
                             topk_ids = student_top_k_ids
                             # Ensure shape alignment if needed, but for non-rmpad (bsz, seq, k) should match logits (bsz, seq, vocab) dim 0,1
                        else:
                             _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
                        
                        # Use pre-computed log_probs_all (always available when need_topk=True)
                        topk_log_probs = log_probs_all.gather(dim=-1, index=topk_ids)

            return entropy, log_probs, topk_ids, topk_log_probs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_probs_for_ids(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability for specific token ids
        Args:
            data (DataProto): a DataProto containing input_ids, attention_mask, position_ids, responses, 
                             and target_ids (batch, response_len, k) in batch
        Returns:
            torch.Tensor: (batch, response_len, k) log probs for target_ids
        """
        # set to eval
        self.actor_module.eval()

        target_ids = data.batch["target_ids"]
        
        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "target_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        
        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        topk_log_probs_lst = []
        top_k = target_ids.shape[-1]

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            mb_target_ids = model_inputs["target_ids"]
            with torch.no_grad():
                # We reuse _forward_micro_batch. It returns (entropy, log_probs, topk_ids, topk_log_probs)
                _, _, _, topk_log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=False, 
                    top_k=top_k, student_top_k_ids=mb_target_ids
                )
            # Keep on GPU to avoid expensive CPU-GPU transfer for large top-k
            # topk_log_probs = topk_log_probs.to("cpu")
            topk_log_probs_lst.append(topk_log_probs)

        topk_log_probs_tensor = torch.concat(topk_log_probs_lst, dim=0)

        if use_dynamic_bsz:
            topk_log_probs_tensor = restore_dynamic_batch(topk_log_probs_tensor, batch_idx_list)

        return topk_log_probs_tensor

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_distillation_reward(self, data: DataProto) -> DataProto:
        """Compute the distillation reward (rm_scores) on GPU
        Args:
            data (DataProto): containing all necessary tensors for distillation reward calculation
        Returns:
            DataProto: containing rm_scores and other updated tensors (e.g., union_ids)
        """
        # Set to eval mode for forward passes
        self.actor_module.eval()

        # 1. Extract parameters from meta_info
        top_k = data.meta_info.get("log_prob_top_k", 0)
        strategy = data.meta_info.get("top_k_strategy", "only_stu")
        kl_estimator = data.meta_info.get("kl_estimator", "k1")
        reward_weight_mode = data.meta_info.get("reward_weight_mode", "student_p")  # "student_p", "teacher_p", or "none"
        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        # 2. Compute Student Log Probs on Teacher IDs if needed
        # (This replaces the previous call to compute_log_probs_for_ids in ray_trainer)
        S_on_T = None
        if strategy in ["only_tch", "intersection", "union", "union-intersection"]:
            target_ids = data.batch["teacher_top_k_ids"]
            
            # Select keys for micro-batching
            has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
            select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
            non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
            
            # We need to pass target_ids to _forward_micro_batch, but since we are micro-batching, 
            # we should split target_ids as well.
            mb_data = data.select(batch_keys=select_keys + ["teacher_top_k_ids"], 
                                 non_tensor_batch_keys=non_tensor_select_keys)
            
            if use_dynamic_bsz:
                max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
                micro_batches, batch_idx_list = prepare_dynamic_batch(mb_data, max_token_len=max_token_len)
            else:
                micro_batches = mb_data.split(micro_batch_size)

            S_on_T_lst = []
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                mb_target_ids = model_inputs["teacher_top_k_ids"]
                with torch.no_grad():
                    _, _, _, topk_log_probs = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=False, 
                        top_k=top_k, student_top_k_ids=mb_target_ids
                    )
                S_on_T_lst.append(topk_log_probs)

            S_on_T = torch.concat(S_on_T_lst, dim=0)
            if use_dynamic_bsz:
                S_on_T = restore_dynamic_batch(S_on_T, batch_idx_list)
        
        # 3. Compute rm_scores on GPU
        # Move all necessary tensors to GPU (they should already be there if passed from fsdp_workers)
        device = get_device_id()
        S_ids = data.batch.get("student_top_k_ids", None)  # only the union strategies read the ids
        if S_ids is not None: S_ids = S_ids.to(device)
        S_logp = data.batch["student_top_k_log_probs"].to(device)
        T_on_S = data.batch["teacher_on_student_log_probs"].to(device)
        
        T_ids = data.batch.get("teacher_top_k_ids", None)
        if T_ids is not None: T_ids = T_ids.to(device)
        T_logp = data.batch.get("teacher_top_k_log_probs", None)
        if T_logp is not None: T_logp = T_logp.to(device)
        overlap_mask = data.batch.get("overlap_mask", None)
        if overlap_mask is not None: overlap_mask = overlap_mask.to(device)

        def compute_reward_weights(S_logp, T_logp, valid_mask, weight_mode, normalize=True):
            """Compute weights for reward calculation.
            
            Args:
                S_logp: Student log probabilities (batch, seq, K)
                T_logp: Teacher log probabilities (batch, seq, K)
                valid_mask: Boolean mask for valid tokens (batch, seq, K)
                weight_mode: "student_p", "teacher_p", or "none"
                normalize: If True, apply softmax normalization across K dim.
                          If False, use raw probabilities (masked by valid_mask).
            
            Returns:
                Weights (batch, seq, K)
            """
            if weight_mode == "student_p":
                log_probs = S_logp
            elif weight_mode == "teacher_p":
                log_probs = T_logp
            elif weight_mode == "none":
                # 对于"none"模式，使用均匀分布
                log_probs = torch.zeros_like(S_logp)
            else:
                raise ValueError(f"Unknown reward_weight_mode: {weight_mode}")
            
            log_probs = torch.where(valid_mask, log_probs, torch.full_like(log_probs, -float('inf')))
            
            if normalize:
                norm_log_weights = log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)
                weights = torch.exp(norm_log_weights)
            else:
                weights = torch.exp(log_probs)
            
            weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
            
            return weights

        res_tensors = {}
        
        if strategy == "only_stu":
            kl_val = S_logp - T_on_S
            valid_mask = torch.ones_like(S_logp, dtype=torch.bool)
            norm_weights = compute_reward_weights(S_logp, T_on_S, valid_mask, reward_weight_mode)
            rm_scores = -kl_val * norm_weights
            
        elif strategy == "only_tch":
            kl_val = S_on_T - T_logp
            valid_mask = torch.ones_like(S_on_T, dtype=torch.bool)
            norm_weights = compute_reward_weights(S_on_T, T_logp, valid_mask, reward_weight_mode)
            rm_scores = -kl_val * norm_weights
            res_tensors["union_top_k_ids"] = T_ids
            
        elif strategy in ("intersection", "top_p_intersec", "top-p-intersec"):
            # top_p_intersec: overlap_mask = student top-k id inside the teacher's top-p
            # nucleus (_compute_student_topk_in_teacher_top_p_mask). The released MT-OPD
            # reward has no branch for it; this is the intersection formula on that mask,
            # as the released Direct-OPD/ExOPD rewards do for top_p_intersec.
            if overlap_mask is None:
                raise ValueError(f"top_k_strategy={strategy} requires the teacher overlap_mask")
            valid_mask = overlap_mask.bool()
            kl_val = S_logp - T_on_S
            kl_val = torch.where(valid_mask, kl_val, torch.zeros_like(kl_val))
            norm_weights = compute_reward_weights(S_logp, T_on_S, valid_mask, reward_weight_mode)
            rm_scores = -kl_val * norm_weights
            
        elif strategy == "union":
            union_ids = torch.cat([S_ids, T_ids], dim=-1)
            S_logp_union = torch.cat([S_logp, S_on_T], dim=-1)
            T_logp_union = torch.cat([T_on_S, T_logp], dim=-1)
            
            T_in_S = data.batch["teacher_in_student_mask"].bool().to(device)
            valid_mask = torch.cat([
                torch.ones_like(S_ids, dtype=torch.bool),
                ~T_in_S
            ], dim=-1)
            
            kl_val = S_logp_union - T_logp_union
            kl_val = torch.where(valid_mask, kl_val, torch.zeros_like(kl_val))
            norm_weights = compute_reward_weights(S_logp_union, T_logp_union, valid_mask, reward_weight_mode)
            rm_scores = -kl_val * norm_weights
            
            # Use different keys to avoid conflict with batch's student_top_k_ids
            res_tensors["union_top_k_ids"] = union_ids
            res_tensors["union_top_k_log_probs"] = S_logp_union
            res_tensors["student_log_probs_on_teacher_ids"] = S_on_T
        
        elif strategy == "union-intersection":
            union_ids = torch.cat([S_ids, T_ids], dim=-1)
            S_logp_union = torch.cat([S_logp, S_on_T], dim=-1)
            T_logp_union = torch.cat([T_on_S, T_logp], dim=-1)

            S_in_T = overlap_mask.bool().to(device)
            T_in_S = data.batch["teacher_in_student_mask"].bool().to(device)
            valid_mask = torch.cat([
                ~S_in_T,    # S_ids is valid if not in T
                ~T_in_S     # T_ids is valid if not in S
            ], dim=-1)
                
            kl_val = S_logp_union - T_logp_union
            kl_val = torch.where(valid_mask, kl_val, torch.zeros_like(kl_val))
            norm_weights = compute_reward_weights(S_logp_union, T_logp_union, valid_mask, reward_weight_mode, normalize=False)
            rm_scores = -kl_val * norm_weights
            
            # Use different keys to avoid conflict with batch's student_top_k_ids
            res_tensors["union_top_k_ids"] = union_ids
            res_tensors["union_top_k_log_probs"] = S_logp_union
            res_tensors["student_log_probs_on_teacher_ids"] = S_on_T
            
        res_tensors["rm_scores"] = rm_scores
        return DataProto.from_dict(tensors=res_tensors)

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_delta_opd_reward(self, data: DataProto) -> DataProto:
        """Compute Direct-OPD dense top-k rewards on GPU."""
        device = get_device_id()
        student_logp = data.batch["student_top_k_log_probs"].to(device)
        teacher_rl_logp = data.batch["teacher_on_student_log_probs"].to(device)
        teacher_ref_logp = data.batch["teacher_ref_on_student_log_probs"].to(device)
        valid_mask = None
        strategy = data.meta_info.get("top_k_strategy", "only_stu")
        if strategy in {"intersection", "top_p_intersec", "top-p-intersec"} and "overlap_mask" in data.batch.keys():
            valid_mask = data.batch["overlap_mask"].to(device).bool()

        rm_scores, delta_log_ratio = _compute_delta_opd_rm_scores(
            student_logp=student_logp,
            teacher_rl_logp=teacher_rl_logp,
            teacher_ref_logp=teacher_ref_logp,
            valid_mask=valid_mask,
        )
        return DataProto.from_dict(tensors={"rm_scores": rm_scores, "delta_log_ratio": delta_log_ratio})

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_exopd_reward(self, data: DataProto) -> DataProto:
        """Compute reward-extrapolated OPD (ExOPD) dense top-k rewards.

        Consumes the standard OPD reward already in ``opd_rm_scores`` plus the
        Direct-OPD teacher/reference gap, and returns their lambda-weighted
        combination. ``exopd_lambda == 1`` reproduces standard OPD exactly.
        """
        device = get_device_id()
        student_logp = data.batch["student_top_k_log_probs"].to(device)
        teacher_rl_logp = data.batch["teacher_on_student_log_probs"].to(device)
        teacher_ref_logp = data.batch["teacher_ref_on_student_log_probs"].to(device)

        if "opd_rm_scores" not in data.batch.keys():
            raise ValueError(
                "reward_mode=exopd needs the standard OPD reward preserved as "
                "'opd_rm_scores' before the delta pass overwrites 'rm_scores'"
            )
        opd_rm_scores = data.batch["opd_rm_scores"].to(device)

        valid_mask = None
        strategy = data.meta_info.get("top_k_strategy", "only_stu")
        if strategy in {"intersection", "top_p_intersec", "top-p-intersec"} and "overlap_mask" in data.batch.keys():
            valid_mask = data.batch["overlap_mask"].to(device).bool()

        delta_rm_scores, delta_log_ratio = _compute_delta_opd_rm_scores(
            student_logp=student_logp,
            teacher_rl_logp=teacher_rl_logp,
            teacher_ref_logp=teacher_ref_logp,
            valid_mask=valid_mask,
        )
        exopd_lambda = float(data.meta_info.get("exopd_lambda", 1.0))
        rm_scores = _compute_exopd_rm_scores(
            opd_rm_scores=opd_rm_scores,
            delta_rm_scores=delta_rm_scores,
            exopd_lambda=exopd_lambda,
        )
        return DataProto.from_dict(tensors={
            "rm_scores": rm_scores,
            "delta_log_ratio": delta_log_ratio,
            "exopd_delta_rm_scores": delta_rm_scores,
        })

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        from verl.utils.cpu_adam_pipeline import CPUAdamPipeline

        with _actor_update_nvtx("grad_clip"):
            if isinstance(self.actor_optimizer, CPUAdamPipeline):
                grad_norm = self.actor_optimizer.clip_grad_norm_(self.config.grad_clip)
            elif isinstance(self.actor_module, FSDP):
                grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
            elif isinstance(self.actor_module, FSDPModule):
                grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor_module.parameters(), max_norm=self.config.grad_clip
                )

            if isinstance(grad_norm, DTensor):
                grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update. CPU data parallel decides the skip
        # globally on the reduced gradient, so every rank must still seal its step.
        if not torch.isfinite(grad_norm) and not getattr(self.actor_optimizer, "global_step_decision", False):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            if isinstance(self.actor_optimizer, CPUAdamPipeline):
                # Read this scalar BEFORE submitting the large gradient D2H.
                # A later .item() otherwise queues behind that DMA and stalls
                # the host thread that needs to launch the next rollout.
                grad_norm = grad_norm.cpu()
            with _actor_update_nvtx("optimizer_step"):
                self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(
        self, data: DataProto, calculate_entropy=False, prefetch_callback: Callable[[], None] | None = None,
        prefetch_point: str = "before_microbatch",
    ) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys
                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

            prefetch_callback: Called once at ``prefetch_point`` in the first micro-batch.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        top_k = data.meta_info.get("top_k", 0)
        print(f"In compute_log_prob, top_k: {top_k}")
        log_probs_lst = []
        entropy_lst = []
        topk_ids_lst = []
        topk_log_probs_lst = []

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            callback = prefetch_callback
            prefetch_callback = None
            if callback is not None and prefetch_point == "before_microbatch":
                callback()
                callback = None
            with torch.no_grad():
                entropy, log_probs, topk_ids, topk_log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy, top_k=top_k,
                    prefetch_callback=callback, prefetch_point=prefetch_point,
                )
            # Keep on GPU to avoid expensive CPU-GPU transfer for large top-k
            # log_probs = log_probs.to("cpu")
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                # entropy = entropy.to("cpu")
                entropy_lst.append(entropy)
            if top_k > 0:
                # topk_ids = topk_ids.to("cpu")
                # topk_log_probs = topk_log_probs.to("cpu")
                topk_ids_lst.append(topk_ids)
                topk_log_probs_lst.append(topk_log_probs)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        
        topk_ids_tensor = None
        topk_log_probs_tensor = None
        if top_k > 0:
            topk_ids_tensor = torch.concat(topk_ids_lst, dim=0)
            topk_log_probs_tensor = torch.concat(topk_log_probs_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if top_k > 0:
                topk_ids_tensor = restore_dynamic_batch(topk_ids_tensor, batch_idx_list)
                topk_log_probs_tensor = restore_dynamic_batch(topk_log_probs_tensor, batch_idx_list)

        return log_probs, entropys, topk_ids_tensor, topk_log_probs_tensor

    def _large_batch_microbatches(self, mini_batch: DataProto, budget: int):
        """Token-budget micro-batches of one mini-batch plus its global loss denominators.

        Returns (micro-batches, fixed counts for global_loss_denominator, per micro-batch
        (prompt, response) widths for column compaction). The counts are summed over all
        micro-batches of this mini-batch and over all CPU-DP ranks: one gloo all-reduce.
        """
        from verl.utils.large_batch import split_by_budget, valid_lengths

        batch = mini_batch.batch
        response_width = batch["responses"].shape[1]
        prompt_lengths, response_lengths = valid_lengths(batch["attention_mask"], response_width)
        groups = split_by_budget(prompt_lengths, response_lengths, budget, padded=False)
        micro_batches, widths = [], []
        for rows in groups:
            micro_batches.append(mini_batch.slice(rows[0], rows[-1] + 1))
            widths.append((max(prompt_lengths[r] for r in rows), max(response_lengths[r] for r in rows)))
        response_mask = batch["response_mask"].float()
        pg_mask = response_mask
        if "format_mask" in batch.keys():
            pg_mask = response_mask * batch["format_mask"].float().unsqueeze(-1)
        local = torch.stack([
            response_mask.sum(), (response_mask.sum(-1) > 0).float().sum(),
            pg_mask.sum(), (pg_mask.sum(-1) > 0).float().sum(),
        ]).detach().to("cpu", torch.float64)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(local)  # gloo (CPU tensor), never NCCL
        values = local.tolist()
        counts = {
            "response": {"tokens": values[0], "seqs": values[1]},
            "pg": {"tokens": values[2], "seqs": values[3]},
        }
        return micro_batches, counts, widths

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        if data.meta_info.get("opd_pipeline", False) and (
            not self._opd_refresh_advantage or "teacher_on_student_log_probs" not in data.batch
        ):
            raise ValueError("pipeline OPD requires cached teacher log-probs to refresh the current signal")

        effective_kl_loss_coef = float(data.meta_info.get("actor_kl_loss_coef", self.config.kl_loss_coef))

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")

        if "format_mask" in data.batch.keys():
            select_keys.append("format_mask") # (bsz, 1)

        # MT-OPD M1: per-sequence loss weight that rebalances gradient share across
        # domains. A tensor rather than the domain labels themselves, so it rides the
        # same dynamic-batch reordering as advantages.
        if "domain_loss_weight" in data.batch.keys():
            select_keys.append("domain_loss_weight")
        
        # Include student_top_k_log_probs if present (for top-k distillation)
        if "student_top_k_log_probs" in data.batch.keys():
            select_keys.append("student_top_k_log_probs")

        # MT-OPD M4: the frozen teacher's log-probs on the student's sampled ids. Needed
        # in the inner loop to rebuild the reward against the current student; it is the
        # cacheable half of the reward, so carrying it costs one tensor and no compute.
        if self._opd_refresh_advantage and "teacher_on_student_log_probs" in data.batch.keys():
            select_keys.append("teacher_on_student_log_probs")

        # Include student_top_k_ids if present (for fixing "apples-to-oranges" bug)
        if "student_top_k_ids" in data.batch.keys():
            select_keys.append("student_top_k_ids")

        # top_p_intersec: the routed teacher's nucleus mask over the student top-k ids
        # (fixed at scoring time), needed to refresh the reward.
        if "overlap_mask" in data.batch.keys():
            select_keys.append("overlap_mask")

        # Include union_top_k_ids/log_probs for union strategy
        if "union_top_k_ids" in data.batch.keys():
            print("Now we are using union strategy, get union_top_k_ids")
            select_keys.append("union_top_k_ids")
            # now we don't need to store student_top_k_ids and student_top_k_log_probs for union strategy
            if "student_top_k_ids" in select_keys:
                select_keys.remove("student_top_k_ids")

        if "union_top_k_log_probs" in data.batch.keys():
            print("Now we are using union strategy, get union_top_k_log_probs")
            select_keys.append("union_top_k_log_probs")
            # now we don't need to store student_top_k_log_probs for union strategy
            if "student_top_k_log_probs" in select_keys:
                select_keys.remove("student_top_k_log_probs")   

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        pipeline = data.meta_info.get("opd_pipeline", False)
        # Large-batch mode: several mini-batches (one synchronous update each) and several
        # token-budget micro-batches per mini-batch, accumulated in FP32 on the host.
        large_batch = bool(getattr(self.actor_optimizer, "accumulate", False))
        large_async = bool(getattr(self.actor_optimizer, "async_accumulation", False))
        token_batch = data.meta_info.get("pipeline_token_batch", False)
        if token_batch and (not pipeline or self.config.use_dynamic_bsz):
            raise ValueError("token batching requires one intact pipeline training batch")
        mini_batch_size = len(data) if token_batch else self.config.ppo_mini_batch_size
        micro_batch_size = len(data) if token_batch else self.config.ppo_micro_batch_size_per_gpu
        mini_batches = data.split(mini_batch_size)
        if large_async and (len(mini_batches) != 1 or self.config.ppo_epochs != 1):
            raise ValueError("async accumulation requires one optimizer update per rollout batch")
        if large_batch:
            if self.config.use_dynamic_bsz or token_batch or self.config.ppo_epochs != 1:
                raise ValueError("large_batch uses its own token-budget micro-batches and ppo_epochs=1")
            if len(data) % mini_batch_size != 0:
                raise ValueError(f"large_batch: rank batch {len(data)} is not a multiple of {mini_batch_size}")
            train_token_budget = int(data.meta_info.get("train_token_budget", 24576))
        if pipeline and not large_batch and (len(mini_batches) != 1 or self.config.ppo_epochs != 1):
            raise ValueError("CPU OPD pipeline requires exactly one optimizer step per batch")
        if pipeline and not large_batch and self.actor_optimizer.gradient_offload and (
            self.config.use_dynamic_bsz or micro_batch_size < len(data)
        ):
            raise ValueError("early gradient offload requires one fixed training micro-batch per step")
        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1 and not pipeline and not large_batch

        # CPU data parallel: the ranks' gradients are summed on CPU, so each rank's loss
        # must be its share of the global objective. With one micro-batch per mini-batch
        # every mean denominator is all-reduced (exact global token-mean); otherwise fall
        # back to averaging per-rank losses (DDP semantics).
        cpu_dp_world = 1
        if getattr(self.actor_optimizer, "global_step_decision", False):
            cpu_dp_world = torch.distributed.get_world_size()
        cpu_dp_exact = (
            cpu_dp_world > 1 and not large_batch and not self.config.use_dynamic_bsz
            and micro_batch_size >= mini_batch_size
        )
        if cpu_dp_world > 1 and not cpu_dp_exact and not large_batch:
            logger.warning("CPU data parallel with several micro-batches per mini-batch: averaging rank losses")

        metrics = {}
        signal_logged = False  # print the old-log-prob mode once per update_policy call
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                large_counts = None
                if large_batch:
                    micro_batches, large_counts, mb_lengths = self._large_batch_microbatches(
                        mini_batch, train_token_budget
                    )
                    pg_loss_share = 0.0
                    minibatch_metric_lists = {}
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        mini_batch_size // micro_batch_size
                    )
                    micro_batches = mini_batch.split(micro_batch_size)

                self.actor_optimizer.zero_grad()

                for mb_index, micro_batch in enumerate(micro_batches):
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    if large_batch:
                        from verl.utils.large_batch import compact_columns

                        model_inputs = compact_columns(
                            model_inputs, model_inputs["responses"].shape[1], *mb_lengths[mb_index]
                        )
                        for key in ("student_top_k_ids", "union_top_k_ids"):
                            if key in model_inputs and model_inputs[key].dtype != torch.long:
                                model_inputs[key] = model_inputs[key].long()
                        self.actor_optimizer.begin_microbatch(final=mb_index == len(micro_batches) - 1)
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    # MT-OPD M1 is applied *after* the forward pass, because M4 may
                    # replace `advantages` wholesale and would otherwise discard the
                    # domain weighting. See the M1 block further down.
                    #
                    # MT-OPD M1: rebalance each domain's share of the gradient.
                    #
                    # Applied to the advantage rather than to response_mask. Scaling the
                    # mask would work -- token-mean is sum(loss*mask)/sum(mask), and the
                    # weights are normalised to token-weighted mean 1 so the denominator
                    # is unchanged, making the two numerically equivalent here -- but
                    # response_mask is also the averaging mask for ppo_kl and
                    # pg_clipfrac. Scaling it would turn those into domain-weighted
                    # means, and with IF's weight around 37x they would report almost
                    # only IF. The advantage carries the loss and nothing else.
                    # (moved below the forward pass -- see the M1 application site.)

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    if large_batch:
                        loss_scale_factor = 1.0  # the fixed global denominators normalize the mini-batch
                    elif self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    
                    # Check if we have 3D advantages (top-k sampling case)
                    # If so, we need to recompute top-k log probs for correct gradient
                    if advantages.dim() == 3:
                        top_k = advantages.shape[-1]
                        # For union strategy, use union_top_k_ids; otherwise use student_top_k_ids
                        student_top_k_ids = None
                        if "union_top_k_ids" in model_inputs:
                            student_top_k_ids = model_inputs["union_top_k_ids"]
                        elif "student_top_k_ids" in model_inputs:
                            student_top_k_ids = model_inputs["student_top_k_ids"]

                        with _actor_update_nvtx("forward"):
                            entropy, log_prob, _, topk_log_probs = self._forward_micro_batch(
                                model_inputs, temperature=temperature, calculate_entropy=calculate_entropy,
                                top_k=top_k, student_top_k_ids=student_top_k_ids
                            )
                        log_prob_for_loss = topk_log_probs

                        # MT-OPD M4: refresh the reward against the *current* student.
                        #
                        # Only off-policy needs this. When on_policy, `advantages` was
                        # built from this same set of weights, so a refresh would be a
                        # no-op (and `old_log_prob` is this forward's own output).
                        # Off-policy, the stored reward describes the student as it was
                        # before the earlier inner updates -- and reward staleness is the
                        # one staleness term that is free to fix, since `T_on_S` is frozen
                        # and `topk_log_probs` was already computed for the gradient.
                        if (
                            self._opd_refresh_advantage
                            and not on_policy
                            and "teacher_on_student_log_probs" in model_inputs
                        ):
                            advantages = refresh_opd_advantage(
                                student_top_k_log_probs=topk_log_probs,
                                teacher_on_student_log_probs=model_inputs[
                                    "teacher_on_student_log_probs"
                                ],
                                response_mask=response_mask,
                                reward_weight_mode=self._opd_reward_weight_mode,
                                valid_mask=model_inputs.get("overlap_mask", None),
                            )
                            micro_batch_metrics["mt_opd/m4_advantage_refreshed"] = 1.0

                    else:
                        with _actor_update_nvtx("forward"):
                            _, log_prob, *_ = self._forward_micro_batch(
                                model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                            )
                        log_prob_for_loss = log_prob

                    if large_batch:
                        denominator_ctx = global_loss_denominator(fixed=large_counts)
                    elif cpu_dp_exact:
                        denominator_ctx = global_loss_denominator(_cpu_dp_allreduce)
                    else:
                        denominator_ctx = nullcontext()
                    with _actor_update_nvtx("loss"), denominator_ctx as denominator:
                        # MT-OPD M1: rebalance each domain's share of the gradient. Applied
                        # here, after M4, so a refreshed advantage still carries the domain
                        # weighting.
                        #
                        # Applied to the advantage rather than to response_mask. Scaling the
                        # mask would work -- token-mean is sum(loss*mask)/sum(mask), and the
                        # weights are normalised to token-weighted mean 1 so the denominator
                        # is unchanged, making the two numerically equivalent here -- but
                        # response_mask is also the averaging mask for ppo_kl and
                        # pg_clipfrac. Scaling it would turn those into domain-weighted
                        # means, and with IF's weight around 37x they would report almost
                        # only IF. The advantage carries the loss and nothing else.
                        if "domain_loss_weight" in model_inputs:
                            _dw = model_inputs["domain_loss_weight"].to(advantages.dtype)
                            advantages = advantages * _dw.view(
                                -1, *([1] * (advantages.dim() - 1))
                            )

                        format_mask = None
                        if "format_mask" in model_inputs.keys():
                            format_mask = model_inputs["format_mask"]


                        # for fully_async_policy recipe
                        if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                            old_log_prob = model_inputs["old_log_probs"]
                        else:
                            if on_policy or (pipeline and (not large_batch or large_async)):
                                if not signal_logged:
                                    print("pipeline_current_signal" if pipeline else "on_policy")
                                    signal_logged = True
                                # Pipeline OPD refreshes the current-student signal
                                # on a fixed old support; it does not apply a PPO
                                # ratio to log-probs from the earlier scoring model.
                                # Fresh on-policy batches use the same ratio=1 form.
                                # log_prob_for_loss is already 3D for top-k case
                                old_log_prob = log_prob_for_loss.detach()
                            else:
                                if not signal_logged:
                                    print("off_policy")
                                    signal_logged = True
                                # For off-policy, use stored log probs
                                # For 3D top-k case, use stored log probs (union or student)
                                if advantages.dim() == 3:
                                    if "union_top_k_log_probs" in model_inputs:
                                        old_log_prob = model_inputs["union_top_k_log_probs"]
                                    elif "student_top_k_log_probs" in model_inputs:
                                        old_log_prob = model_inputs["student_top_k_log_probs"]
                                    else:
                                        old_log_prob = model_inputs["old_log_probs"]
                                else:
                                    old_log_prob = model_inputs["old_log_probs"]

                        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                        # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                        # Extract pre-computed rollout correction weights if present
                        # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                        rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                        # NOTE: Both mismatch diagnostic metrics (PPL, KL, etc.) and IS weight metrics
                        # are computed centrally in ray_trainer.py for consistency and efficiency.
                        # This ensures metrics are computed uniformly across all batches at the trainer level
                        # and avoids redundant computation across workers and micro-batches.

                        # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                        # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                        policy_loss_fn = get_policy_loss_fn(loss_mode)

                        # Compute policy loss (any function is expected to return 2 values)
                        with (denominator.select("pg") if large_batch else nullcontext()):
                            pg_loss, pg_metrics = policy_loss_fn(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob_for_loss,  # 3D for top-k, 2D otherwise
                                advantages=advantages,
                                response_mask=response_mask,
                                loss_agg_mode=loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=rollout_is_weights,
                                format_mask=format_mask,
                            )
                        micro_batch_metrics.update(pg_metrics)

                        if entropy_coeff != 0:
                            entropy_loss = agg_loss(
                                loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                            )

                            # compute policy loss
                            policy_loss = pg_loss - entropy_loss * entropy_coeff
                        else:
                            policy_loss = pg_loss

                        if self.config.use_kl_loss:
                            ref_log_prob = model_inputs["ref_log_prob"]
                            # compute kl loss
                            kld = kl_penalty(
                                logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                            )
                            kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                            policy_loss = policy_loss + kl_loss * effective_kl_loss_coef
                            micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item() * loss_scale_factor
                            micro_batch_metrics["actor/kl_coef"] = effective_kl_loss_coef

                        if self.config.use_dynamic_bsz:
                            # relative to the dynamic bsz
                            loss = policy_loss * loss_scale_factor
                        else:
                            loss = policy_loss * loss_scale_factor
                        if cpu_dp_world > 1 and not cpu_dp_exact:
                            loss = loss / cpu_dp_world
                    with _actor_update_nvtx("backward"):
                        loss.backward()

                    if large_batch:
                        # This micro-batch's share of the global mini-batch mean; summed below.
                        pg_loss_share += pg_loss.detach().item()
                        # Ranks run different numbers of micro-batches: average within the
                        # mini-batch so every rank reports one value per update (no ragged lists).
                        append_to_dict(minibatch_metric_lists, micro_batch_metrics)
                    else:
                        # Under the global denominator pg_loss is this rank's share; x world estimates the global mean.
                        micro_batch_metrics["actor/pg_loss"] = (
                            pg_loss.detach().item() * loss_scale_factor * (cpu_dp_world if cpu_dp_exact else 1)
                        )
                        append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                if large_batch:
                    pg_global = torch.tensor([pg_loss_share], dtype=torch.float64)
                    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                        torch.distributed.all_reduce(pg_global)  # gloo, once per mini-batch
                    optimizer_metrics = {} if large_async else getattr(self.actor_optimizer, "last_metrics", {})
                    mini_batch_metrics = {
                        **{key: float(sum(values) / len(values)) for key, values in minibatch_metric_lists.items()},
                        "actor/pg_loss": float(pg_global.item()),
                        "actor/grad_norm": float(optimizer_metrics.get("cpu_dp/global_grad_norm", grad_norm.item())),
                        "actor/grad_norm_local": grad_norm.detach().item(),
                        "actor/microbatches_per_update": float(len(micro_batches)),
                    }
                else:
                    mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        return metrics
