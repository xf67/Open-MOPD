"""SharedCPUAdamPipeline on real GPUs with a tiny Qwen2 (no Ray).

python training/verl/tests/cpu_dp/test_dp_adam.py --gpus 0,1,2,3

Each rank runs FSDP1 over a rank-local process group (no gradient all-reduce),
backpropagates sum(token loss)/global_tokens on its own data, and the owner
reduces gradients on CPU and runs one CPUAdam. Checks:
* every update matches a one-step reference built from the pipeline's previous FP32
  masters/moments/step and the BF16 gradients each rank actually staged (ranks summed in
  FP32 rank order, global norm in FP64, clip, torch AdamW): atol 2e-6 / rtol 2e-5;
* all GPU replicas are bitwise identical after each update;
* a non-finite gradient on one rank makes the update skip everywhere (masters unchanged).
The end-to-end trajectory vs an independent BF16 model is printed for information only:
CPU vs CUDA AdamW differ by ~1 FP32 ulp, which flips a few BF16 weights, and Adam turns
the resulting noise on near-zero gradients (e.g. k_proj bias) into O(lr) differences.
"""
import argparse
import hashlib
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

SEQ, VOCAB, LR, WD, CLIP = 24, 512, 1e-3, 0.01, 0.05


def tiny_model(seed):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=VOCAB, max_position_embeddings=64,
                         tie_word_embeddings=False, attn_implementation="sdpa")
    return Qwen2ForCausalLM(config).to(torch.bfloat16)


def batch(rank, step):
    g = torch.Generator().manual_seed(1000 * step + rank)
    ids = torch.randint(0, VOCAB, (2, SEQ), generator=g)
    mask = torch.ones(2, SEQ)
    mask[:, : 3 + rank] = 0  # unequal valid token counts per rank
    return ids, mask


def token_loss_sum(model, ids, mask):
    logits = model(input_ids=ids).logits.float()
    logp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return -(logp * mask[:, 1:]).sum()


def global_tokens(world, step):
    return sum(batch(r, step)[1][:, 1:].sum() for r in range(world))


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def reference(world, steps, nan_step):
    """Independent single-process computation of the expected FP32 masters."""
    model = tiny_model(0).cuda()
    names = [n for n, _ in model.named_parameters()]
    masters = {n: p.detach().float().clone() for n, p in model.named_parameters()}
    opt_params = [torch.nn.Parameter(masters[n]) for n in names]
    opt = torch.optim.AdamW(opt_params, lr=LR, weight_decay=WD, eps=1e-8, foreach=False)
    history = []
    for step in range(steps):
        total = {n: torch.zeros_like(masters[n]) for n in names}
        tokens = global_tokens(world, step)
        for r in range(world):
            model.zero_grad(set_to_none=True)
            ids, mask = batch(r, step)
            (token_loss_sum(model, ids.cuda(), mask.cuda()) / tokens).backward()
            for n, p in model.named_parameters():
                total[n] += p.grad.float()  # rank order, FP32 accumulation
        if step == nan_step:
            history.append(None)
            continue
        norm = torch.sqrt(sum((g.double() ** 2).sum() for g in total.values()))
        scale = min(1.0, CLIP / (float(norm) + 1e-6))
        for n, p in zip(names, opt_params, strict=True):
            p.grad = total[n] * scale
        opt.step()
        with torch.no_grad():
            for n, p in zip(names, opt_params, strict=True):
                model.get_parameter(n).copy_(p)
        history.append({n: p.detach().clone().cpu() for n, p in zip(names, opt_params, strict=True)})
    return history


def one_step_reference(before, rank_gradients, count):
    """Expected masters after one update from the pipeline's own state and captured grads.

    Ranks summed in rank order (FP32), global norm in FP64, clip, then torch AdamW with the
    pipeline's previous FP32 masters / moments / step. Returns None for a non-finite norm.
    """
    total = {}
    for grads in rank_gradients:  # rank order
        for index, grad in grads.items():
            total[index] = total[index] + grad if index in total else grad.clone()
    norm = torch.sqrt(sum((g.double() ** 2).sum() for g in total.values()))
    if not torch.isfinite(norm):
        return None
    scale = min(1.0, CLIP / (float(norm) + 1e-6))
    expected = {}
    for index in range(count):
        state = before[index]
        if index not in total:
            expected[index] = state["cpu_master"].clone()
            continue
        param = torch.nn.Parameter(state["cpu_master"].clone())
        opt = torch.optim.AdamW([param], lr=LR, weight_decay=WD, eps=1e-8, foreach=False)
        opt.state[param] = {"step": torch.tensor(float(state["step"])), "exp_avg": state["exp_avg"].clone(),
                            "exp_avg_sq": state["exp_avg_sq"].clone()}
        param.grad = (total[index] * scale).view_as(param)  # ring slices are flat
        opt.step()
        expected[index] = param.detach().clone()
    return expected


def worker(rank, world, gpus, init_file, steps, nan_step, out_queue):
    from functools import partial

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

    from verl.utils.dp_cpu_adam import SharedCPUAdamPipeline

    torch.cuda.set_device(gpus[rank])
    dist.init_process_group("cpu:gloo,cuda:nccl", init_method=f"file://{init_file}", rank=rank, world_size=world,
                            device_id=torch.device("cuda", gpus[rank]))
    local = [dist.new_group([r]) for r in range(world)][rank]
    model = FSDP(
        tiny_model(0), process_group=local, sharding_strategy=ShardingStrategy.NO_SHARD,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen2DecoderLayer}),
        device_id=torch.cuda.current_device(), use_orig_params=True,
    )
    base = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, eps=1e-8)
    opt = SharedCPUAdamPipeline(base, model, overlap=True, threads=4, async_update=False, owner_rank=0)
    results = []
    for step in range(steps):
        ids, mask = batch(rank, step)
        before = None
        if rank == 0:
            before = {index: {k: opt.state[param][k].clone() for k in ("cpu_master", "exp_avg", "exp_avg_sq")}
                      | {"step": int(opt.state[param]["step"])} for index, (param, *_r) in enumerate(opt.pairs)}
        opt.zero_grad()
        loss = token_loss_sum(model, ids.cuda(), mask.cuda()) / global_tokens(world, step)
        if step == nan_step and rank == world - 1:
            loss = loss * float("nan")
        loss.backward()
        opt.clip_grad_norm_(CLIP)
        opt.step()  # async_update=False: reduce + Adam + publish + H2D flush on every rank
        torch.cuda.synchronize()
        # The BF16 gradient this rank staged for the CPU reduction (still in its stage arena).
        staged = {index: staging.float().clone() for index, (_p, _m, staging, _o) in enumerate(opt.pairs)}
        gathered = [None] * world
        dist.all_gather_object(gathered, staged)
        digests = [None] * world
        dist.all_gather_object(digests, digest(model))
        assert len(set(digests)) == 1, f"step {step}: replicas differ"
        if rank == 0:
            masters = {}
            for index, (param, *_rest) in enumerate(opt.pairs):
                masters[index] = opt.state[param]["cpu_master"].clone()
            results.append((masters, dict(opt.last_metrics), one_step_reference(before, gathered, len(opt.pairs))))
    if rank == 0:
        names = {id(p): n for n, p in model.named_parameters()}
        order = [names[id(p)].replace("_fsdp_wrapped_module.", "") for p, *_ in opt.pairs]
        out_queue.put((order, results))
    opt.close()
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    world, nan_step = len(gpus), 1
    from verl.utils import shared_host

    name = shared_host.new_namespace()
    try:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        with tempfile.TemporaryDirectory() as tmp:
            procs = [ctx.Process(target=worker, args=(r, world, gpus, os.path.join(tmp, "init"), args.steps,
                                                      nan_step, queue)) for r in range(world)]
            for p in procs:
                p.start()
            order, results = queue.get(timeout=900)
            for p in procs:
                p.join()
            assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        torch.cuda.set_device(gpus[0])
        trajectory = reference(world, args.steps, nan_step)
        previous = None
        worst_step = 0.0
        for step, ((masters, metrics, step_ref), traj) in enumerate(zip(results, trajectory, strict=True)):
            print(f"step {step}: metrics={ {k: round(v, 6) for k, v in metrics.items()} }")
            if (step_ref is None) != (traj is None) or (step_ref is None) != (step == nan_step):
                raise AssertionError(f"step {step}: skip decision differs (step_ref={step_ref is None})")
            if step_ref is None:
                assert metrics["cpu_dp/skipped"] == 1.0
                assert all(torch.equal(masters[i], previous[i]) for i in masters), "skip changed masters"
            else:
                assert metrics["cpu_dp/skipped"] == 0.0
                for index, name_ in enumerate(order):
                    got, want = masters[index], step_ref[index]
                    worst_step = max(worst_step, (got - want).abs().max().item())
                    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5, msg=f"{name_} step {step}")
                # Informational: independent BF16 trajectory (diverges chaotically after step 0).
                drift = max(((masters[i] - traj[n]).abs() / (traj[n].abs() + 1e-3)).max().item()
                            for i, n in enumerate(order))
                print(f"step {step}: trajectory relative drift vs independent model {drift:.2e} (informational)")
            previous = masters
        print(f"one-step reference (staged BF16 grads, FP32 rank-order sum, clip, AdamW): "
              f"max abs master error {worst_step:.2e} over {args.steps} steps")
        print("DP_ADAM_PASS")
    finally:
        shared_host.remove_namespace(name)


if __name__ == "__main__":
    main()
