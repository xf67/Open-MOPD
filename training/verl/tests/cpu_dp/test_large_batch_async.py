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
"""Real-GPU async accumulation, old-policy slot restores, Adam reference and drain.

Reuses the existing tiny Qwen2, uneven micro-batches and independent AdamW oracle.
Run on one GPU with the normal verl/DeepSpeed environment; no model downloads.
"""
import copy
import json
import tempfile
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from test_dp_accumulate import mb_batch, one_step_reference, update_tokens
from test_dp_adam import CLIP, LR, WD, tiny_model, token_loss_sum

from verl.utils import shared_host
from verl.utils.dp_cpu_adam import SharedCPUAdamPipeline
from verl.workers.config.rollout import validate_cpu_adam_config
from verl.workers.student_teacher_pipeline import StudentTeacherPipeline


def raises(function, kind=RuntimeError):
    try:
        function()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


def check_configs():
    base = dict(large_batch=True, large_batch_cpu_async=True, cpu_dp=True, cpu_adam_async=True,
                student_teacher_pipeline=True, share_weights=True, top_k_strategy="only_stu")
    validate_cpu_adam_config(base)
    for key, value in [("large_batch", False), ("cpu_dp", False), ("cpu_adam_async", False),
                       ("cpu_adam_async", None), ("student_teacher_pipeline", False),
                       ("top_k_strategy", "top_p_intersec"), ("pipeline_optimizer_backend", "cuda")]:
        raises(lambda: validate_cpu_adam_config({**base, key: value}), ValueError)
    raises(lambda: validate_cpu_adam_config({**base, "large_batch_cpu_async": False}), ValueError)
    validate_cpu_adam_config({**base, "large_batch_cpu_async": False, "cpu_adam_async": False})


def run():
    check_configs()
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory() as directory:
        dist.init_process_group("cpu:gloo,cuda:nccl", init_method=f"file://{directory}/init", rank=0, world_size=1,
                                device_id=torch.device("cuda", 0))
        namespace = shared_host.new_namespace()
        optimizer = pipeline = None
        try:
            common = dict(sharding_strategy=ShardingStrategy.NO_SHARD, device_id=0,
                          auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                                   transformer_layer_cls={Qwen2DecoderLayer}))
            student = FSDP(tiny_model(0), use_orig_params=True, **common)
            teachers = [FSDP(tiny_model(seed).eval(), use_orig_params=False,
                             cpu_offload=CPUOffload(offload_params=True), **common) for seed in (8, 9)]
            for teacher in teachers:
                teacher.eval()
            base = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WD, eps=1e-8)
            optimizer = SharedCPUAdamPipeline(base, student, threads=4, node_threads=4, async_update=True,
                                              accumulate=True, ring_slots=1, async_accumulation=True)
            pipeline = StudentTeacherPipeline(student, optimizer, teachers, ["first", "second"], max_mb=64)
            captured = []
            original_put = optimizer.accum_queue.put

            def capture(item):
                if item is not None:
                    slot, ready, entries = item
                    ready.synchronize()
                    captured.append([(i, optimizer.ring[slot][start:start + size].clone())
                                     for i, start, size in entries])
                original_put(item)

            optimizer.accum_queue.put = capture
            worst_error = 0.0
            records = []
            ids = mb_batch(0, 0, 0)[0].cuda()
            for update, cycles in enumerate((3, 1, 3, 2)):
                pipeline.wait_for_student()
                before = {i: {key: optimizer.state[param][key].clone()
                               for key in ("cpu_master", "exp_avg", "exp_avg_sq")}
                          | {"step": int(optimizer.state[param]["step"])}
                          for i, (param, *_) in enumerate(optimizer.pairs)}
                with torch.no_grad():
                    old_logits = student(input_ids=ids).logits.clone()
                captured.clear()
                optimizer.zero_grad()
                for micro in range(3):
                    optimizer.begin_microbatch()
                    tokens, mask = mb_batch(0, update, micro)
                    loss = token_loss_sum(student, tokens.cuda(), mask.cuda()) / update_tokens(1, update, 3)
                    if update == 2 and micro == 1:
                        loss = loss * float("nan")
                    loss.backward()
                optimizer.clip_grad_norm_(CLIP)
                optimizer.step()
                assert optimizer.version == update and optimizer.pending is not None
                raises(optimizer.begin_microbatch)
                raises(optimizer.state_dict)
                old_snapshot = {name: tensor.clone() for name, tensor in optimizer.scoring_weights.items()}
                # Finish CPU arithmetic before scoring: interim cycles must restore the OLD host copy.
                # This deterministically exercises the race that a naive async switch would introduce.
                optimizer.start()
                optimizer.wait()
                assert optimizer.version == update
                accumulator = {}
                for layer in captured:
                    for index, grad in layer:
                        if index not in accumulator:
                            accumulator[index] = grad.float().clone()
                        else:
                            accumulator[index].add_(grad.float())
                expected = one_step_reference(before, [accumulator], len(optimizer.pairs))
                for index, (param, *_) in enumerate(optimizer.pairs):
                    got = optimizer.state[param]["cpu_master"]
                    want = before[index]["cpu_master"] if expected is None else expected[index]
                    worst_error = max(worst_error, float((got - want).abs().max()))
                    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
                for cycle in range(cycles):
                    schedule = ((0, 1), (1,), (1, 0))[cycle % 3]
                    with torch.no_grad():
                        pipeline.begin_student(schedule, publish=cycle == cycles - 1)
                        got = student(input_ids=ids).logits
                        torch.testing.assert_close(got, old_logits, atol=0, rtol=0)
                        pipeline.finish_student()
                        for teacher in schedule:
                            teachers[teacher](input_ids=ids)
                        pipeline.finish_cycle()
                    pipeline.wait_for_student()
                    assert optimizer.version == update + int(cycle == cycles - 1)
                    for name, value in old_snapshot.items():
                        assert torch.equal(value, optimizer.scoring_weights[name])
                for name, tensor in optimizer.gpu_weights.items():
                    torch.testing.assert_close(tensor.cpu(), optimizer.host_weights[name], atol=0, rtol=0)
                assert optimizer.pending is optimizer.future is None
                assert optimizer.last_metrics["cpu_dp/skipped"] == float(update == 2)
                records.append(dict(update=update, cycles=cycles, exact_old_scores=True,
                                    version=optimizer.version, skipped=update == 2))
            # Final/validation flush must consume a pending update without any scoring cycle.
            optimizer.zero_grad()
            optimizer.begin_microbatch()
            tokens, mask = mb_batch(0, 4, 0)
            token_loss_sum(student, tokens.cuda(), mask.cuda()).backward()
            optimizer.clip_grad_norm_(CLIP)
            optimizer.step()
            optimizer.flush()
            assert optimizer.version == 5 and optimizer.future is optimizer.pending is None
            state = copy.deepcopy(optimizer.state_dict())
            optimizer.load_state_dict(state)
            assert optimizer.version == 5
            for name, tensor in optimizer.gpu_weights.items():
                torch.testing.assert_close(tensor.cpu(), optimizer.host_weights[name], atol=0, rtol=0)
            print("LARGE_BATCH_ASYNC_PASS " + json.dumps(dict(master_max_abs=worst_error, records=records,
                                                            final_flush=True, checkpoint_reload=True)), flush=True)
        finally:
            if pipeline is not None:
                pipeline.close()
            if optimizer is not None:
                optimizer.close()
            dist.destroy_process_group()
            shared_host.remove_namespace(namespace)


if __name__ == "__main__":
    run()
