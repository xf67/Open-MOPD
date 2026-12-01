# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by law or agreed in writing, software is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Tiny real SmolLM3 + FSDP1 + teacher slots + CPU Adam; no Ray or downloads.

Checks the actual update_rkl worker helper over repeated updates, against dense
KL gradients and an independent FP32 AdamW update from captured microbatch grads.
"""
import json
import tempfile
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from test_dp_accumulate import one_step_reference
from test_dp_adam import CLIP, LR, WD
from torch.distributed.fsdp import CPUOffload
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import SmolLM3Config, SmolLM3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import SmolLM3DecoderLayer

from verl import DataProto
from verl.utils import shared_host
from verl.utils.dp_cpu_adam import SharedCPUAdamPipeline
from verl.workers.rkl_training import update_rkl
from verl.workers.student_teacher_pipeline import StudentTeacherPipeline


def tiny(seed):
    torch.manual_seed(seed)
    config = SmolLM3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
        use_cache=False,
    )
    return SmolLM3ForCausalLM(config).to(torch.bfloat16)


def run_mode(response_only):
    common = dict(
        sharding_strategy=ShardingStrategy.NO_SHARD,
        device_id=0,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={SmolLM3DecoderLayer}),
    )
    student = FSDP(tiny(1), use_orig_params=True, **common)
    teachers = [
        FSDP(tiny(seed).eval(), use_orig_params=False, cpu_offload=CPUOffload(offload_params=True), **common)
        for seed in (8, 9)
    ]
    for teacher in teachers:
        teacher.eval()
    reference, refs = tiny(1).cuda(), [tiny(seed).cuda().eval() for seed in (8, 9)]
    opt = pipeline = None
    namespace = shared_host.new_namespace()
    records = []
    try:
        opt = SharedCPUAdamPipeline(
            torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WD, eps=1e-8),
            student,
            threads=2,
            node_threads=2,
            async_update=False,
            accumulate=True,
            ring_slots=1,
        )
        pipeline = StudentTeacherPipeline(student, opt, teachers, ["a", "b"], max_mb=64)
        captured = []
        original_put = opt.accum_queue.put

        def capture(item):
            if item is not None:
                slot, ready, entries, *_ = item
                ready.synchronize()
                captured.append([(i, opt.ring[slot][off : off + n].clone()) for i, off, n in entries])
            original_put(item)

        opt.accum_queue.put = capture
        roll = dict(
            cpu_dp=True,
            large_batch=True,
            student_teacher_pipeline=True,
            share_weights=True,
            pipeline_gradient_offload=True,
            cpu_adam_async=False,
            train_token_budget=16,
            rkl_chunk_size=5,
            rkl_response_only=response_only,
            training_objective="rkl",
        )
        actor = dict(ppo_epochs=1, entropy_coeff=0, loss_agg_mode="token-mean", ppo_mini_batch_size=3)
        teacher_workers = {
            role: SimpleNamespace(
                reward_module=model,
                _teacher_layer_pipeline=pipeline,
                use_remove_padding=False,
                use_fused_kernels=False,
                _do_switch_chat_template=False,
            )
            for role, model in zip(("rm", "mt_rm_1"), teachers, strict=True)
        }

        def step():
            opt.clip_grad_norm_(CLIP)
            opt.step()

        def assert_policy(data=None):
            assert opt.pending is opt.future is None
            if data is not None:
                assert data.meta_info["rollout_policy_version"] == opt.version
            return opt.version

        worker = SimpleNamespace(
            config=OmegaConf.create(dict(rollout=roll, actor=actor)),
            world_size=1,
            actor_module_fsdp=student,
            actor_optimizer=opt,
            _scoring_layer_pipeline=pipeline,
            actor=SimpleNamespace(use_remove_padding=False, use_fused_kernels=False, _optimizer_step=step),
            actor_lr_scheduler=torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1),
            fused_worker_dict=teacher_workers,
            get_fused_worker_by_name=teacher_workers.get,
            _assert_published_policy=assert_policy,
        )
        names = {id(p): name.replace("_fsdp_wrapped_module.", "") for name, p in student.named_parameters()}
        for version in range(2):
            captured.clear()
            before = {
                i: {k: opt.state[p][k].clone() for k in ("cpu_master", "exp_avg", "exp_avg_sq")}
                | {"step": int(opt.state[p]["step"])}
                for i, (p, *_) in enumerate(opt.pairs)
            }
            ids = torch.randint(0, 128, (3, 10))
            mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
            attention = torch.cat((torch.ones(3, 6, dtype=torch.long), mask), 1)
            pos = (attention.cumsum(-1) - 1).clamp_min(0)
            data = DataProto.from_dict(
                tensors=dict(
                    input_ids=ids, attention_mask=attention, position_ids=pos, responses=ids[:, -4:], response_mask=mask
                ),
                non_tensors=dict(domain=np.array(["a", "b", "a"], dtype=object)),
                meta_info=dict(rollout_policy_version=version, mt_teacher_domains=["a", "b"]),
            )
            dense_grads = {name: torch.zeros_like(p, dtype=torch.float32) for name, p in reference.named_parameters()}
            dense_loss = 0
            for row, teacher_id in ((0, 0), (2, 0), (1, 1)):
                reference.zero_grad(set_to_none=True)
                keep_r = int(mask[row].sum())
                kw = dict(
                    input_ids=ids[[row], : 6 + keep_r].cuda(),
                    attention_mask=attention[[row], : 6 + keep_r].cuda(),
                    position_ids=pos[[row], : 6 + keep_r].cuda(),
                )
                with torch.no_grad():
                    tl = refs[teacher_id](**kw).logits[:, 5:-1].float().log_softmax(-1)
                sl = reference(**kw).logits[:, 5:-1].float().log_softmax(-1)
                loss = F.kl_div(tl, sl, reduction="sum", log_target=True) / mask.sum()
                dense_loss += float(loss.detach())
                loss.backward()
                for name, p in reference.named_parameters():
                    dense_grads[name].add_(p.grad.float())
            print(f"RKL_GPU_UPDATE response_only={response_only} version={version}", flush=True)
            metrics = update_rkl(worker, data)
            acc = {}
            for layer in captured:
                for index, grad in layer:
                    acc[index] = acc.get(index, torch.zeros_like(grad, dtype=torch.float32)) + grad.float()
            a = torch.cat([acc[i].flatten().cuda() for i in range(len(opt.pairs))])
            b = torch.cat([dense_grads[names[id(p)]].flatten() for p, *_ in opt.pairs])
            rel = float((a - b).norm() / b.norm())
            assert rel < 0.025, rel
            assert abs(metrics["rkl/loss"] - dense_loss) < 2e-5, (metrics, dense_loss)
            expected = one_step_reference(before, [acc], len(opt.pairs))
            for i, (p, *_) in enumerate(opt.pairs):
                torch.testing.assert_close(opt.state[p]["cpu_master"], expected[i], atol=2e-6, rtol=2e-5)
                reference.get_parameter(names[id(p)]).data.copy_(p.detach())
            assert metrics["pipeline/published_version"] == version + 1
            assert metrics["rkl/microbatches"] == 3
            for name, value in opt.gpu_weights.items():
                torch.testing.assert_close(value.cpu(), opt.host_weights[name], atol=0, rtol=0)
            records.append(
                dict(
                    response_only=response_only,
                    step=version,
                    gradient_relative_l2=rel,
                    loss=metrics["rkl/loss"],
                    dense_loss=dense_loss,
                )
            )
        state = opt.state_dict()
        opt.load_state_dict(state)
        assert opt.version == 2
        return records
    finally:
        if pipeline is not None:
            pipeline.close()
        if opt is not None:
            opt.close()
        shared_host.remove_namespace(namespace)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory() as directory:
        dist.init_process_group(
            "cpu:gloo,cuda:nccl",
            init_method=f"file://{directory}/init",
            rank=0,
            world_size=1,
            device_id=torch.device("cuda", 0),
        )
        try:
            print("FULL_RKL_GPU_PASS " + json.dumps(run_mode(False) + run_mode(True)), flush=True)
        finally:
            dist.destroy_process_group()
