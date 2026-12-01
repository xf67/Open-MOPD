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
"""S(old) -> T0 -> ... -> Tn -> S(new), at stable actor/vLLM addresses."""

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import torch
from torch.distributed.fsdp._runtime_utils import _lazy_init

from verl.workers.teacher_layer_pipeline import TeacherLayerPipeline


class StudentTeacherPipeline(TeacherLayerPipeline):
    def __init__(self, student, optimizer, models, names, max_mb, overlap=True):
        self.optimizer = optimizer
        self.student = student
        self.overlap = overlap
        self.condition = threading.Condition()
        self.scoring = False
        self.student_released = set()
        self.restore_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="student-restore")
        self.restores = {}
        self.teacher_root_last_use = None
        _lazy_init(models[0], models[0])
        teacher_modules = {
            n: m for n, m in models[0].named_modules()
            if isinstance(m, type(student)) and m._handle is not None
        }
        if set(teacher_modules) != set(optimizer.modules):
            raise ValueError("student/teacher FSDP wrapping must match")
        slots = {}
        for name, module in teacher_modules.items():
            source = module._handle.flat_param
            target = optimizer.modules[name]._handle.flat_param
            if (source.dtype != target.dtype or source.numel() != target.numel()
                    or tuple(source._fqns) != tuple(target._fqns)
                    or tuple(source._shapes) != tuple(target._shapes)
                    or tuple(source._numels_with_padding) != tuple(target._numels_with_padding)):
                raise ValueError(f"student/teacher flat parameter layouts differ: {name or 'root'}")
            # Tied embeddings/head stay live across the entire student forward.
            # A dedicated teacher root slot breaks this otherwise cyclic dependency.
            slots[name] = (
                torch.empty_like(source, device=student.compute_device) if not name
                else optimizer.gpu_weights[name]
            )
        super().__init__(models, names, max_mb, slot_tensors=slots)
        self.extra_gpu_bytes = self.slots[""].tensor.nbytes
        for name, module in optimizer.modules.items():
            self.hooks.append(module.register_forward_pre_hook(partial(self._student_acquire, name), prepend=True))
            self.hooks.append(module.register_forward_hook(partial(self._student_release, name)))

    def begin_student(self, schedule=None, publish=True):
        self._check_live()
        if self.scoring or self.expected != self.schedule[0] or self.active is not None:
            raise RuntimeError("previous student/teacher cycle is unfinished")
        self.wait_for_student()
        if not publish and not getattr(self.optimizer, "async_accumulation", False):
            raise ValueError("deferred scoring publication requires async accumulation")
        self.publish_student = publish
        self.restore_weights = self.optimizer.host_weights
        if not publish and (self.optimizer.pending is not None or self.optimizer.future is not None):
            self.restore_weights = self.optimizer.scoring_weights
            if self.restore_weights is None:
                raise RuntimeError("async scoring has no snapshot of the rollout policy")
        self.set_schedule(range(len(self.names)) if schedule is None else schedule)
        self.optimizer.start()  # Also support fixed-input scoring without a rollout.
        self.scoring = True
        self.student_released.clear()
        self.restores = {}
        for slot in self.slots.values():
            slot.owner = -1
            slot.ready = None
        self._stage(self.schedule[0], "", self.teacher_root_last_use)

    @torch.no_grad()
    def begin_teacher_only(self, schedule):
        """Release idle student slots without a scoring forward (synchronous RKL).

        Call only between complete backwards, with no live student graph. CUDA
        last-use fences protect the previous backward before teacher copies.
        """
        if self.optimizer.pending is not None or self.optimizer.future is not None:
            raise RuntimeError("teacher-only staging requires a published student update")
        self.begin_student(schedule)
        for name in self.slots:
            self._student_release(name, None, None, None)
        self.finish_student()

    def prefetch_first(self):
        # Decoder copies are submitted by student post-hooks, never before last use.
        if not self.scoring:
            raise RuntimeError("begin student scoring before launching teachers")

    def _prime(self):
        if not self.scoring:
            raise RuntimeError("teacher called outside the student scoring cycle")

    def _student_acquire(self, name, module, args):
        if self.scoring or name not in self.restores:
            return
        self._check_live()
        # Wait for this layer's event to be recorded before submitting a CUDA
        # wait. Later layers may still be copying while this one runs forward.
        with torch.cuda.nvtx.range(f"openmopd::io::h2d::student_layer_acquire::{name or 'root'}"):
            ready = self.restores[name].result()
            torch.cuda.current_stream(self.device).wait_event(ready)

    def _student_release(self, name, module, args, output):
        if not self.scoring:
            return
        if torch.is_grad_enabled() or name in self.student_released:
            raise RuntimeError("student scoring must execute each layer once under no_grad")
        self.student_released.add(name)
        last_use = torch.cuda.Event()
        last_use.record(torch.cuda.current_stream(self.device))
        if name:
            self._stage(self.schedule[0], name, last_use)
        else:
            # Teachers have a separate root slot. Restore the student's tied
            # embedding/head as soon as old scoring releases it, before the
            # decoder restores. Putting root last would stall the next forward
            # at its embedding until every decoder copy had completed.
            self._submit_restore(name, last_use)

    def _submit_restore(self, name, last_use):
        if name in self.restores:
            raise RuntimeError(f"student layer restored twice: {name or 'root'}")
        future = self.restore_executor.submit(self._restore, name, last_use)
        self.restores[name] = future
        if not self.overlap:
            future.result()

    def _stage(self, index, name, last_use=None):
        # Only the last teacher thread returns slots. Student post-hooks may
        # still be staging this same teacher when the schedule has one entry.
        if index == self.schedule[0] and self.active == (self.schedule[-1], threading.get_ident()):
            if not name:
                # Student root was restored independently. Retain the teacher's
                # last-use fence for the next cycle's T0 root copy, including
                # scoring-only cycles with no intervening learner forward.
                self.teacher_root_last_use = last_use
                return
            with self.condition:
                self.slots[name].owner = -1
                self.slots[name].ready = None
            self._submit_restore(name, last_use)
            return
        with self.condition:
            super()._stage(index, name, last_use)
            if not self.overlap:
                self.stream.synchronize()
            self.condition.notify_all()

    def _acquire(self, index, name):
        with self.condition:
            # A CUDA wait on an unrecorded event is a no-op, so first wait until
            # the producer has submitted the copy and recorded its ready event.
            self.condition.wait_for(lambda: self.broken or self.slots[name].owner == index)
            self._check_live()
            return super()._acquire(index, name)

    @torch.no_grad()
    def _restore(self, name, last_use):
        if self.publish_student:
            self.optimizer.wait()
        with torch.cuda.device(self.device), self.condition, torch.cuda.stream(self.stream):
            with torch.cuda.nvtx.range(f"openmopd::io::h2d::student_layer_restore::{name or 'root'}"):
                self.stream.wait_event(last_use)
                self.optimizer.gpu_weights[name].copy_(self.restore_weights[name], non_blocking=True)
                ready = torch.cuda.Event()
                ready.record(self.stream)
            if not self.overlap:
                self.stream.synchronize()
            return ready

    def finish_student(self):
        if self.student_released != set(self.slots):
            self.abort()
            raise RuntimeError("student scoring skipped a layer")

    def finish_cycle(self):
        if self.expected != self.schedule[0] or set(self.restores) != set(self.slots):
            raise RuntimeError("all scheduled teachers must run before restoring the student")
        # Publish the CPU version; GPU readiness is guarded by each student's
        # pre-forward hook, rather than an all-layer barrier before training.
        if self.publish_student:
            self.optimizer.publish()
        self.scoring = False
        if not self.overlap:
            self.wait_for_student()

    def wait_for_student(self):
        """Drain restores for consumers without FSDP hooks (vLLM/checkpoints)."""
        if self.scoring:
            raise RuntimeError("cannot drain student weights during teacher scoring")
        self._check_live()
        for future in self.restores.values():
            future.result().synchronize()
        self.restores.clear()

    def abort(self):
        with self.condition:
            self.broken = True
            self.condition.notify_all()

    def close(self):
        self.abort()
        self.restore_executor.shutdown(wait=True)
        super().close()
