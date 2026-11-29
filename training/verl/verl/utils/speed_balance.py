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

"""Speed-aware data-parallel partitioning for scoring and the actor update (cpu_dp, large batch).

``trainer.balance_batch`` already reorders each training batch so the data-parallel ranks get
equal-count partitions with equal workload (Karmarkar-Karp). When one GPU is slower -- for
example because another process shares it -- every phase waits for that rank. This module
targets each rank's workload share at its measured speed instead, keeping the partitions'
sizes equal (the large-batch update requires an equal number of rows per rank and mini-batch).

The partition only decides *which rank* processes a sequence. Scoring is per row, and the
cpu_dp update sums every rank's gradients with a global token-mean denominator, so the loss of
a mini-batch does not depend on the assignment. Pure Python on purpose (unit-testable on CPU).
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence


def weighted_equal_size_partitions(
    workloads: Sequence[float], weights: Sequence[float], max_iters: int = 1000
) -> list[list[int]]:
    """Split item indices into ``len(weights)`` equal-size partitions whose workload sums are
    proportional to ``weights``: minimizes max_r(load_r / target_r) greedily, then by swaps."""
    n, k = len(workloads), len(weights)
    if k <= 0 or n % k != 0 or n < k:
        raise ValueError(f"need len(workloads) ({n}) divisible by and >= the number of partitions ({k})")
    if any(w <= 0 for w in weights):
        raise ValueError(f"weights must be positive, got {list(weights)}")
    size = n // k
    total = float(sum(workloads))
    weight_sum = float(sum(weights))
    target = [max(total * w / weight_sum, 1e-9) for w in weights]

    parts: list[list[int]] = [[] for _ in range(k)]
    load = [0.0] * k
    for i in sorted(range(n), key=lambda j: (-workloads[j], j)):
        r = max((r for r in range(k) if len(parts[r]) < size), key=lambda r: (target[r] - load[r], -r))
        parts[r].append(i)
        load[r] += workloads[i]

    # Swap refinement: move workload from the most over-target partition to another one.
    for _ in range(max_iters):
        ratio = [load[r] / target[r] for r in range(k)]
        hi = max(range(k), key=lambda r: (ratio[r], -r))
        current = ratio[hi]
        best = None  # (new_max, lo, a_pos, b_pos)
        hi_sorted = sorted(range(len(parts[hi])), key=lambda p: workloads[parts[hi][p]])
        for lo in range(k):
            if lo == hi:
                continue
            others = max((ratio[r] for r in range(k) if r not in (hi, lo)), default=0.0)
            lo_order = sorted(range(len(parts[lo])), key=lambda p: workloads[parts[lo][p]])
            lo_vals = [workloads[parts[lo][p]] for p in lo_order]
            # The swap delta d = w_a - w_b that equalizes hi and lo exactly.
            d_star = (load[hi] * target[lo] - load[lo] * target[hi]) / (target[hi] + target[lo])
            if d_star <= 0:
                continue
            for a_pos in hi_sorted:
                w_a = workloads[parts[hi][a_pos]]
                want = w_a - d_star
                j = bisect.bisect_left(lo_vals, want)
                for jj in (j - 1, j):
                    if 0 <= jj < len(lo_vals):
                        d = w_a - lo_vals[jj]
                        if d <= 0:
                            continue
                        new_hi = (load[hi] - d) / target[hi]
                        new_lo = (load[lo] + d) / target[lo]
                        new_max = max(new_hi, new_lo, others)
                        if new_max < current - 1e-12 and (best is None or new_max < best[0]):
                            best = (new_max, lo, a_pos, lo_order[jj])
        if best is None:
            break
        _, lo, a_pos, b_pos = best
        a, b = parts[hi][a_pos], parts[lo][b_pos]
        parts[hi][a_pos], parts[lo][b_pos] = b, a
        load[hi] += workloads[b] - workloads[a]
        load[lo] += workloads[a] - workloads[b]
    return [sorted(p) for p in parts]


class RankSpeedEstimator:
    """EMA of each rank's scoring throughput (workload units per second)."""

    def __init__(self, world_size: int, ema: float = 0.5, min_relative_weight: float = 0.2):
        self.world = int(world_size)
        self.ema = float(ema)
        self.min_relative_weight = float(min_relative_weight)
        self.speed: list[float] | None = None

    def update(self, workloads: Sequence[float], seconds: Sequence[float]) -> None:
        if len(workloads) != self.world or len(seconds) != self.world:
            raise ValueError(f"expected {self.world} per-rank values, got {len(workloads)} / {len(seconds)}")
        new = [w / max(s, 1e-6) for w, s in zip(workloads, seconds, strict=True)]
        if any(w <= 0 for w in workloads):
            return  # an empty rank measures nothing useful
        if self.speed is None:
            self.speed = new
        else:
            self.speed = [self.ema * n + (1 - self.ema) * o for n, o in zip(new, self.speed, strict=True)]

    def seed(self, relative_speeds: Sequence[float]) -> None:
        """Initial guess (for example the rollout's generated-token shares) before any scoring."""
        if self.speed is None and len(relative_speeds) == self.world and all(s > 0 for s in relative_speeds):
            self.speed = [float(s) for s in relative_speeds]

    def weights(self) -> list[float] | None:
        if self.speed is None:
            return None
        mean = sum(self.speed) / self.world
        floor = self.min_relative_weight * mean
        clipped = [max(s, floor) for s in self.speed]
        total = sum(clipped)
        return [s / total for s in clipped]
