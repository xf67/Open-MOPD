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

"""Balanced rollout across the data-parallel vLLM engines of one node (cpu_dp).

The dispatch still gives every rank an equal, fixed share of the prompts, and every rank still
returns the responses to *its* prompts in their original order. What changes is who generates
them: each rank publishes its prompts to one named Ray actor (``RolloutQueue``) and every engine
pulls work whenever it has free sequence slots -- its own prompts first, then small chunks taken
from the tail of the largest remaining queue of another rank. A response generated for another
rank's prompt is sent back through the actor. A rank that is slowed down (for example by another
process sharing its GPU) therefore generates fewer responses instead of holding the others back.

Sampling parameters are built from the same rollout config on every rank, so the distribution of
a prompt's response does not depend on which GPU generated it. Only ``n == 1`` text prompts are
supported (no LoRA, no multi-modal inputs, no rollout log-probs).
"""

from __future__ import annotations

import time
from collections import deque
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

QUEUE_NAME = "openmopd_rollout_queue"


class RolloutQueue:
    """Work queue shared by all ranks for one generate call at a time (keyed by ``call_id``).

    Plain Python object: wrapped with ``ray.remote`` for training, used directly in tests.
    Every method is cheap; a Ray actor with the default ``max_concurrency=1`` serializes them.
    """

    def __init__(self, world_size: int):
        self.world = int(world_size)
        self.calls: dict[str, dict[str, Any]] = {}
        self.finished_stats: list[dict[str, Any]] = []

    def _call(self, call_id: str) -> dict[str, Any]:
        call = self.calls.get(call_id)
        if call is None:
            call = {
                "tasks": {},
                "queues": {},
                "results": {rank: [] for rank in range(self.world)},
                "stats": {},
                "created": time.time(),
            }
            self.calls[call_id] = call
        return call

    def register(self, call_id: str, rank: int, tasks: list[tuple[np.ndarray, int]]) -> bool:
        """Publish ``tasks`` = [(prompt_token_ids, max_tokens), ...] owned by ``rank``."""
        call = self._call(call_id)
        if rank in call["queues"]:
            raise RuntimeError(f"rank {rank} registered twice for rollout call {call_id}")
        call["tasks"][rank] = tasks
        call["queues"][rank] = deque(range(len(tasks)))
        return len(call["queues"]) == self.world

    def pull(self, call_id: str, rank: int, own_k: int, steal_k: int):
        """Up to ``own_k`` of the caller's own tasks, else up to ``steal_k`` stolen ones.

        Returns None until every rank has registered (the caller retries), [] once all queues
        are empty, else a list of (owner, index, prompt_token_ids, max_tokens).
        """
        call = self._call(call_id)
        if len(call["queues"]) < self.world:
            return None
        own = call["queues"][rank]
        out = []
        while own and len(out) < own_k:
            index = own.popleft()
            out.append((rank, index) + tuple(call["tasks"][rank][index]))
        if out:
            return out
        victim = max(
            (r for r in range(self.world) if r != rank and call["queues"][r]),
            key=lambda r: (len(call["queues"][r]), -r),
            default=None,
        )
        if victim is None:
            return []
        queue = call["queues"][victim]
        while queue and len(out) < steal_k:
            index = queue.pop()  # steal from the tail: the owner keeps working from the head
            out.append((victim, index) + tuple(call["tasks"][victim][index]))
        return out

    def put_results(self, call_id: str, items: list[tuple[int, int, np.ndarray]]) -> None:
        call = self._call(call_id)
        for owner, index, tokens in items:
            call["results"][owner].append((index, tokens))

    def take_results(self, call_id: str, rank: int) -> list[tuple[int, np.ndarray]]:
        call = self._call(call_id)
        out = call["results"][rank]
        call["results"][rank] = []
        return out

    def finish(self, call_id: str, rank: int, stats: dict[str, Any]) -> None:
        call = self._call(call_id)
        call["stats"][rank] = stats
        if len(call["stats"]) == self.world:
            if any(call["results"][r] for r in range(self.world)):
                raise RuntimeError(f"rollout call {call_id} finished with undelivered results")
            self.finished_stats.append({"call_id": call_id, "ranks": [call["stats"][r] for r in range(self.world)]})
            del self.calls[call_id]

    def pop_stats(self) -> list[dict[str, Any]]:
        out, self.finished_stats = self.finished_stats, []
        return out


class _RayQueue:
    """Synchronous facade over the Ray actor so balanced_generate sees plain method calls."""

    def __init__(self, actor):
        self._actor = actor

    def __getattr__(self, name):
        import ray

        method = getattr(self._actor, name)
        return lambda *args, **kwargs: ray.get(method.remote(*args, **kwargs))


def create_queue(world_size: int):
    """Driver side: create (or reuse) the named queue actor; keep the handle alive."""
    import ray

    return (
        ray.remote(RolloutQueue)
        .options(name=QUEUE_NAME, get_if_exists=True, num_cpus=0, max_concurrency=1)
        .remote(world_size)
    )


def get_queue(timeout_s: float = 120.0):
    """Worker side: look up the driver's queue actor."""
    import ray

    deadline = time.time() + timeout_s
    while True:
        try:
            return _RayQueue(ray.get_actor(QUEUE_NAME))
        except ValueError:
            if time.time() > deadline:
                raise RuntimeError(f"balanced rollout: Ray actor {QUEUE_NAME!r} not found") from None
            time.sleep(0.5)


def _external_id(request_id) -> str:
    """vLLM >= 0.2x returns an internal id ``"<external>-<uuid8>"`` from add_request/enqueue while
    RequestOutput.request_id carries the external one. LLM's counter ids contain no '-'."""
    return str(request_id).split("-", 1)[0]


def balanced_generate(
    llm,
    prompt_token_ids: list,
    max_tokens: list[int],
    make_params: Callable[[int], Any],
    *,
    queue,
    call_id: str,
    rank: int,
    max_running: int,
    lookahead: int = 4,
    steal_chunk: int = 2,
    flush_s: float = 0.5,
    poll_s: float = 0.2,
):
    """Generate responses for this rank's prompts with work shared across ranks.

    ``llm`` is a vLLM ``LLM`` (uses ``enqueue`` and ``llm_engine.step``). ``make_params(max_tokens)``
    returns this rank's SamplingParams for one prompt. Returns ``(outputs, stats)`` where
    ``outputs[i].outputs[0].token_ids`` is the response to ``prompt_token_ids[i]``.
    """
    n = len(prompt_token_ids)
    if len(max_tokens) != n:
        raise ValueError("balanced_generate: one max_tokens entry per prompt is required")
    tasks = [(np.asarray(p, dtype=np.int32), int(m)) for p, m in zip(prompt_token_ids, max_tokens, strict=True)]
    queue.register(call_id, rank, tasks)

    engine = llm.llm_engine
    results: list[np.ndarray | None] = [None] * n
    remaining = n
    inflight: dict[str, tuple[int, int]] = {}
    outbox: list[tuple[int, int, np.ndarray]] = []
    exhausted = False
    stats = {"rank": rank, "prompts": n, "own_done": 0, "stolen_done": 0, "gen_tokens": 0,
             "stolen_tokens": 0, "busy_s": 0.0, "wait_s": 0.0}
    start = last_flush = last_poll = time.time()

    def collect(items):
        nonlocal remaining
        for index, tokens in items:
            if results[index] is not None:
                raise RuntimeError(f"balanced rollout: duplicate result for rank {rank} prompt {index}")
            results[index] = tokens
            remaining -= 1

    while True:
        busy = engine.get_num_unfinished_requests()
        capacity = max_running + lookahead - busy
        if not exhausted and capacity > 0:
            got = queue.pull(call_id, rank, capacity, min(steal_chunk, capacity))
            if got is None:  # other ranks have not published their prompts yet
                if busy == 0:
                    time.sleep(0.01)
                    continue
            elif not got:
                exhausted = True
            else:
                prompts = [{"prompt_token_ids": [int(t) for t in item[2]]} for item in got]
                params = [make_params(int(item[3])) for item in got]
                request_ids = llm.enqueue(prompts, params, use_tqdm=False)
                for request_id, item in zip(request_ids, got, strict=True):
                    inflight[_external_id(request_id)] = (int(item[0]), int(item[1]))
        if engine.has_unfinished_requests():
            for output in engine.step():
                if not output.finished:
                    continue
                owner, index = inflight.pop(_external_id(output.request_id))
                if len(output.outputs) != 1:
                    raise RuntimeError("balanced rollout supports n == 1 only")
                tokens = np.asarray(output.outputs[0].token_ids, dtype=np.int32)
                stats["gen_tokens"] += int(tokens.size)
                if owner == rank:
                    stats["own_done"] += 1
                    collect([(index, tokens)])
                else:
                    stats["stolen_done"] += 1
                    stats["stolen_tokens"] += int(tokens.size)
                    outbox.append((owner, index, tokens))
        elif exhausted and not inflight:
            break
        now = time.time()
        if outbox and now - last_flush >= flush_s:
            queue.put_results(call_id, outbox)
            outbox, last_flush = [], now
        if remaining and now - last_poll >= flush_s:
            collect(queue.take_results(call_id, rank))
            last_poll = now

    if outbox:
        queue.put_results(call_id, outbox)
    stats["busy_s"] = time.time() - start
    while remaining:
        collect(queue.take_results(call_id, rank))
        if remaining:
            time.sleep(poll_s)
    stats["wait_s"] = time.time() - start - stats["busy_s"]
    queue.finish(call_id, rank, stats)
    outputs = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=r.tolist(), logprobs=None)]) for r in results]
    return outputs, stats


def rollout_stats_metrics(finished: list[dict[str, Any]], prefix: str = "rollout_balance") -> dict[str, float]:
    """Metrics for the most recent finished training call (validation calls are logged too)."""
    if not finished:
        return {}
    ranks = finished[-1]["ranks"]
    metrics = {}
    total_tokens = max(1, sum(r["gen_tokens"] for r in ranks))
    for r in ranks:
        k = r["rank"]
        metrics[f"{prefix}/gen_token_share_rank{k}"] = r["gen_tokens"] / total_tokens
        metrics[f"{prefix}/stolen_done_rank{k}"] = float(r["stolen_done"])
        metrics[f"{prefix}/busy_s_rank{k}"] = float(r["busy_s"])
        metrics[f"{prefix}/wait_s_rank{k}"] = float(r["wait_s"])
    metrics[f"{prefix}/stolen_done_total"] = float(sum(r["stolen_done"] for r in ranks))
    busy = [r["busy_s"] for r in ranks]
    metrics[f"{prefix}/busy_spread_s"] = float(max(busy) - min(busy))
    return metrics
