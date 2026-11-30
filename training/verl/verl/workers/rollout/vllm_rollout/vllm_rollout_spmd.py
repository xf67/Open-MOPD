# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank
  to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""

import asyncio
import gc
import getpass
import inspect
import logging
import os
import pickle
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from types import MethodType
from typing import Any, Callable, Generator

import numpy as np
import ray
import torch
import torch.distributed
import zmq
import zmq.asyncio
from filelock import FileLock
from omegaconf import ListConfig
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig, LoRAConfig
from vllm.lora.request import LoRARequest

try:
    # https://github.com/vllm-project/vllm/commit/96b9aa5aa076e64c68765232aec343e4d0006e2a
    from vllm.config import CompilationMode

    _use_compilation_mode = True
except ImportError:
    from vllm.config import CompilationLevel

    _use_compilation_mode = False

try:
    from vllm.worker.worker_base import WorkerWrapperBase
except ModuleNotFoundError:
    # https://github.com/vllm-project/vllm/commit/6a113d9aed8221a9c234535958e70e34ab6cac5b
    from vllm.v1.worker.worker_base import WorkerWrapperBase

from packaging import version as vs

from verl import DataProto
from verl.utils.fixed_response import fixed_sampling_params, fixed_training_length, validate_fixed_response_config
from verl.third_party.vllm import VLLM_SLEEP_LEVEL, get_version
from verl.third_party.vllm.transformers_compile import isolate_transformers_compile
from verl.utils.device import is_npu_available
from verl.utils.distributed import initialize_global_process_group_ray
from verl.utils.model import get_lora_rank_from_adapter
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.ray_utils import ray_noset_visible_devices
from verl.utils.step_memory import memory_transition
from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length
from verl.utils.vllm import TensorLoRARequest, VLLMHijack, is_version_ge
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.seed import ranked_rollout_seed
from verl.workers.rollout.shared_weights import (
    SharedWeightBinding,
    bind_shared_weights,
    get_vllm_packed_linear_mapping,
    validate_shared_weights as validate_shared_weight_bindings,
)
from verl.workers.rollout.utils import get_free_port, is_valid_ipv6_address
from verl.workers.rollout.vllm_rollout.utils import (
    VLLM_LORA_INT_ID,
    VLLM_LORA_NAME,
    VLLM_LORA_PATH,
    get_vllm_max_lora_rank,
)


_WEIGHT_SYNC_PROBE_NAMES = (
    "model.embed_tokens.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.norm.weight",
)

# Qwen-style vLLM models pack these Hugging Face tensors while loading.  A
# direct name lookup therefore cannot verify the attention and MLP projections
# that dominate the model.  Keep the source order identical to vLLM's
# ``packed_modules_mapping`` so each source can be compared with its slice in
# the packed target parameter after ``load_weights`` returns.
_PACKED_WEIGHT_SYNC_PROBES = {
    "model.layers.0.self_attn.q_proj.weight": (
        "model.layers.0.self_attn.qkv_proj.weight",
        (
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ),
    ),
    "model.layers.0.self_attn.k_proj.weight": (
        "model.layers.0.self_attn.qkv_proj.weight",
        (
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ),
    ),
    "model.layers.0.self_attn.v_proj.weight": (
        "model.layers.0.self_attn.qkv_proj.weight",
        (
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ),
    ),
    "model.layers.0.mlp.gate_proj.weight": (
        "model.layers.0.mlp.gate_up_proj.weight",
        (
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
        ),
    ),
    "model.layers.0.mlp.up_proj.weight": (
        "model.layers.0.mlp.gate_up_proj.weight",
        (
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
        ),
    ),
}


def _sample_tensor_fingerprint(tensor: torch.Tensor, *, points: int = 17) -> list[float]:
    flat = tensor.detach().reshape(-1)
    if flat.numel() == 0:
        return []
    count = min(points, flat.numel())
    if count == 1:
        indices = torch.zeros(1, dtype=torch.long, device=flat.device)
    else:
        indices = torch.arange(count, dtype=torch.long, device=flat.device)
        indices = indices * (flat.numel() - 1) // (count - 1)
    # vLLM rollout weights are bf16 in the OpenOPD recipes.  Round the actor
    # source through bf16 so a fp32 actor does not create false mismatches.
    return flat[indices].to(dtype=torch.bfloat16).float().cpu().tolist()


def _load_weights_with_optional_verification(model, weights, *, enabled: bool):
    if not enabled:
        return model.load_weights(weights)

    source_fingerprints: dict[str, list[float]] = {}
    source_shapes: dict[str, tuple[int, ...]] = {}
    source_count = 0

    def tracked_weights():
        nonlocal source_count
        for name, tensor in weights:
            source_count += 1
            if name in _WEIGHT_SYNC_PROBE_NAMES or name in _PACKED_WEIGHT_SYNC_PROBES:
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"weight-sync probe expected Tensor for {name}, got {type(tensor)!r}")
                source_fingerprints[name] = _sample_tensor_fingerprint(tensor)
                source_shapes[name] = tuple(tensor.shape)
            yield name, tensor

    loaded = model.load_weights(tracked_weights())
    loaded_names = set(loaded) if loaded is not None else set()
    target_params = dict(model.named_parameters())
    comparisons = {}
    for name, source_values in source_fingerprints.items():
        target = target_params.get(name)
        if target is None:
            comparisons[name] = {"status": "target_missing"}
            continue
        target_values = _sample_tensor_fingerprint(target)
        if len(source_values) != len(target_values):
            comparisons[name] = {
                "status": "sample_size_mismatch",
                "source_points": len(source_values),
                "target_points": len(target_values),
            }
            continue
        max_abs = max(
            (abs(left - right) for left, right in zip(source_values, target_values, strict=True)), default=0.0
        )
        comparisons[name] = {"status": "ok" if max_abs == 0.0 else "mismatch", "max_abs": max_abs}

    for name, (target_name, source_group) in _PACKED_WEIGHT_SYNC_PROBES.items():
        if name not in source_fingerprints:
            continue
        missing_group = [source_name for source_name in source_group if source_name not in source_shapes]
        if missing_group:
            comparisons[name] = {"status": "packed_source_missing", "missing_sources": missing_group}
            continue
        target = target_params.get(target_name)
        if target is None:
            # Some vLLM model implementations consume the HF projection name
            # successfully but do not expose the packed runtime parameter via
            # ``named_parameters()`` after loading.  In that case the loader's
            # returned name set is the only authoritative acknowledgement that
            # this source tensor was consumed.  Do not turn that implementation
            # detail into a false verification failure; still fail closed when
            # neither the source nor packed target was reported as loaded.
            loaded_as = name if name in loaded_names else target_name if target_name in loaded_names else None
            comparisons[name] = (
                {"status": "loaded_uninspectable", "target": target_name, "loaded_as": loaded_as}
                if loaded_as is not None
                else {"status": "target_missing", "target": target_name}
            )
            continue
        source_shape = source_shapes[name]
        if not source_shape or target.ndim != len(source_shape) or tuple(target.shape[1:]) != source_shape[1:]:
            comparisons[name] = {
                "status": "packed_shape_mismatch",
                "source_shape": source_shape,
                "target_shape": tuple(target.shape),
            }
            continue
        offset = sum(source_shapes[source_name][0] for source_name in source_group[: source_group.index(name)])
        rows = source_shape[0]
        if offset + rows > target.shape[0]:
            comparisons[name] = {
                "status": "packed_slice_out_of_bounds",
                "offset": offset,
                "rows": rows,
                "target_shape": tuple(target.shape),
            }
            continue
        target_values = _sample_tensor_fingerprint(target.narrow(0, offset, rows))
        source_values = source_fingerprints[name]
        max_abs = max(
            (abs(left - right) for left, right in zip(source_values, target_values, strict=True)), default=0.0
        )
        comparisons[name] = {
            "status": "ok" if max_abs == 0.0 else "mismatch",
            "target": target_name,
            "offset": offset,
            "rows": rows,
            "max_abs": max_abs,
        }

    missing_sources = sorted(set(_WEIGHT_SYNC_PROBE_NAMES) - set(source_fingerprints))
    accepted_statuses = {"ok", "loaded_uninspectable"}
    failed = missing_sources or any(item.get("status") not in accepted_statuses for item in comparisons.values())
    report = {
        "source_weight_count": source_count,
        "loaded_weight_count": len(loaded) if loaded is not None else None,
        "missing_probe_sources": missing_sources,
        "source_fingerprints": source_fingerprints,
        "comparisons": comparisons,
    }
    logger.warning("OPENOPD_WEIGHT_SYNC_VERIFY %s", report)
    # Ray does not consistently forward module logger handlers from the hybrid
    # worker. stdout is captured reliably by the launcher and makes this diagnostic
    # visible before a validation-only job exits.
    print(f"OPENOPD_WEIGHT_SYNC_VERIFY {report}", flush=True)
    if failed:
        raise RuntimeError(f"actor -> vLLM weight synchronization verification failed: {report}")
    return loaded


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# TODO
# 1. support pp in vllm
# 2. passing tokenizer is not necessary? no encoding/decoding is happending here
# 3. simplify init logics


# NOTE(sgm): add for verl. We can optimize it by making the dataloader yield List[int] without padding.
def _pre_process_inputs(pad_token_id, prompt_token_ids: torch.Tensor) -> list[int]:
    # remove the left padding in the prompt token_id
    # pad_token_id = self.llm_engine.tokenizer.pad_token_id if self.llm_engine.tokenizer.pad_token_id
    # is not None else self.llm_engine.tokenizer.eos_token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    token_ids = prompt_token_ids[non_pad_index:].tolist()
    return token_ids


if is_version_ge(pkg="vllm", minver="0.7.3"):
    VLLMHijack.hijack()


def _check_vllm_version_for_sleep_level():
    # https://github.com/vllm-project/vllm/issues/25171
    minver = "0.11.0"
    current_version = get_version("vllm")
    if not current_version:
        logger.warning("Could not determine vLLM version, assuming an older version for sleep_level configuration.")
        return False
    return vs.parse(current_version) >= vs.parse(minver)


def _get_vllm_compilation_config(config: RolloutConfig) -> dict:
    sizes = config.get("cudagraph_capture_sizes")
    if config.enforce_eager or not sizes:
        return {}
    if not isinstance(sizes, (list, tuple, ListConfig)):
        raise ValueError(f"cudagraph_capture_sizes must be a list, got {sizes!r}")
    compilation_args = {"cudagraph_capture_sizes": list(sizes)}
    if _use_compilation_mode:
        compilation_args["mode"] = CompilationMode.VLLM_COMPILE
    else:
        compilation_args["level"] = CompilationLevel.PIECEWISE
    return {"compilation_config": CompilationConfig(**compilation_args)}


@contextmanager
def _shared_vllm_weight_loading(bind_weights: Callable[[torch.nn.Module], None] | None):
    """Bind weights after loading, before memory profiling/compilation/graph capture.

    The supported external-launcher executor loads its worker in this process.
    Keep dummy weights out of the sleep allocator and restore both hooks even
    when loading or binding fails. KV cache allocation retains the normal pool.
    """
    if bind_weights is None:
        yield
        return

    worker_classes = []
    try:
        from vllm.v1.worker.gpu_worker import Worker as V1Worker

        worker_classes.append(V1Worker)
    except ImportError:
        pass
    try:
        from vllm.worker.worker import Worker as V0Worker

        worker_classes.append(V0Worker)
    except ImportError:
        pass

    worker_classes = [
        worker_class
        for worker_class in worker_classes
        if hasattr(worker_class, "_maybe_get_memory_pool_context") and hasattr(worker_class, "load_model")
    ]
    if not worker_classes:
        raise RuntimeError("This vLLM version does not support binding shared weights during model loading")

    original_methods = {}
    try:
        for worker_class in worker_classes:
            original_pool = worker_class._maybe_get_memory_pool_context
            original_load = worker_class.load_model
            original_methods[worker_class] = (original_pool, original_load)

            def patched_pool(worker, tag: str, _original=original_pool):
                return nullcontext() if tag == "weights" else _original(worker, tag)

            def patched_load(worker, *args, _original=original_load, **kwargs):
                result = _original(worker, *args, **kwargs)
                runner = worker.model_runner
                model = runner.get_model() if hasattr(runner, "get_model") else runner.model
                bind_weights(model)
                return result

            worker_class._maybe_get_memory_pool_context = patched_pool
            worker_class.load_model = patched_load
        yield
    finally:
        for worker_class, (original_pool, original_load) in original_methods.items():
            worker_class._maybe_get_memory_pool_context = original_pool
            worker_class.load_model = original_load


class vLLMRollout(BaseRollout):
    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
        *,
        actor_parameters: dict[str, torch.nn.Parameter] | None = None,
        allow_actor_weight_rebind: bool = True,
    ):
        validate_fixed_response_config(config)
        super().__init__(config, model_config, device_mesh)
        self._shared_weight_bindings: list[SharedWeightBinding] | None = None
        self._allow_actor_weight_rebind = allow_actor_weight_rebind
        if config.share_weights and actor_parameters is None:
            raise ValueError("share_weights requires actor_parameters before vLLM engine initialization")

        if config.layered_summon:
            self.sleep_level = 1
        else:
            self.sleep_level = VLLM_SLEEP_LEVEL

        model_path = model_config.local_path
        tokenizer = model_config.tokenizer
        model_hf_config = model_config.hf_config
        trust_remote_code = model_config.trust_remote_code

        lora_adapter_path = getattr(model_config, "lora_adapter_path", None)
        if lora_adapter_path is not None:
            lora_rank = get_lora_rank_from_adapter(lora_adapter_path)
        else:
            lora_rank = model_config.lora_rank

        self.lora_kwargs = (
            {"enable_lora": True, "max_loras": 1, "max_lora_rank": get_vllm_max_lora_rank(lora_rank)}
            if model_config.lora_rank > 0
            else {}
        )

        tensor_parallel_size = self.config.get("tensor_model_parallel_size", 1)
        assert tensor_parallel_size <= torch.distributed.get_world_size(), (
            "tensor parallel size should be less than or equal to the world size"
        )
        max_num_batched_tokens = self.config.get("max_num_batched_tokens", 8192)

        rope_scaling_config = getattr(model_hf_config, "rope_scaling", None)
        if not rope_scaling_config:
            max_position_embeddings = None
            if hasattr(model_hf_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.max_position_embeddings
            elif hasattr(model_hf_config, "llm_config") and hasattr(
                model_hf_config.llm_config, "max_position_embeddings"
            ):
                max_position_embeddings = model_hf_config.llm_config.max_position_embeddings
            elif hasattr(model_hf_config, "text_config") and hasattr(
                model_hf_config.text_config, "max_position_embeddings"
            ):
                max_position_embeddings = model_hf_config.text_config.max_position_embeddings
            if max_position_embeddings is None:
                raise ValueError("max_position_embeddings not found in model_hf_config")
            assert max_position_embeddings >= config.prompt_length + config.response_length, (
                "model context length should be greater than total sequence length"
            )
        else:
            # handle type where there's a length extend factor
            # see https://qwen.readthedocs.io/en/latest/deployment/vllm.html#extended-context-support
            # for using yarn as an example
            rope_scaling_factor = rope_scaling_config.get("factor", 1.0)

            assert (
                model_hf_config.max_position_embeddings * rope_scaling_factor
                >= config.prompt_length + config.response_length
            ), (
                "model context length should be greater than total sequence length, "
                + f"got rope_scaling_factor={rope_scaling_factor} and "
                + f"max_position_embeddings={model_hf_config.max_position_embeddings}"
            )

        max_model_len = int(config.max_model_len or config.prompt_length + config.response_length)
        print(f"Vllm rollout max_model_len = {max_model_len}")

        # # Calculate max_model_len: consider val_kwargs.max_tokens if it's larger than response_length
        # # This ensures validation can use longer sequences if configured
        # val_max_tokens = getattr(config.val_kwargs, "max_tokens", None)
        # max_response_length = max(
        #     config.response_length,
        #     val_max_tokens if val_max_tokens is not None else config.response_length
        # )
        # max_model_len = int(config.max_model_len or config.prompt_length + max_response_length)

        # print(f"Vllm max_model_len = {max_model_len}")

        if max_num_batched_tokens < max_model_len and self.config.enable_chunked_prefill:
            raise ValueError(
                "Enable chunked prefill, max_num_batched_tokens is smaller than max_model_len, \
                             please increase max_num_batched_tokens or disable chunked prefill"
            )

        load_format = "dummy" if config.load_format.startswith("dummy") else config.load_format

        # copy it to avoid secretly modifying the engine config
        engine_kwargs = config.get("engine_kwargs", {}).get("vllm", {}) or {}

        # For each vLLM engine parameter,
        # - `None` means not setting it, so we pop it, and leave it to vLLM default value
        #    (which can vary across different vLLM versions);
        # - Otherwise it's the desired value we want to explicitly set.
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}
        gpu_memory_utilization = config.gpu_memory_utilization
        if config.gpu_memory_limit_gb is not None:
            physical_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            budget_bytes = min(int(config.gpu_memory_limit_gb * 1024**3), physical_bytes)
            gpu_memory_utilization *= budget_bytes / physical_bytes
            if engine_kwargs.get("kv_cache_memory_bytes", 0) >= budget_bytes:
                raise ValueError("vLLM KV cache must be smaller than gpu_memory_limit_gb")
        if config.get("limit_images", None):  # support for multi-image data
            engine_kwargs["limit_mm_per_prompt"] = {"image": config.get("limit_images")}

        compilation_config = _get_vllm_compilation_config(config)

        rollout_dp_rank = device_mesh["dp"].get_local_rank()
        engine_seed = ranked_rollout_seed(config.get("seed", 0), rollout_dp_rank)

        def bind_loaded_weights(model):
            self._bind_shared_weights(model, actor_parameters)

        with (
            isolate_transformers_compile(),
            _shared_vllm_weight_loading(bind_loaded_weights if config.share_weights else None),
        ):
            self.inference_engine = LLM(
                model=model_path,
                enable_sleep_mode=config.free_cache_engine,
                tensor_parallel_size=tensor_parallel_size,
                distributed_executor_backend="external_launcher",
                dtype=config.dtype,
                enforce_eager=config.enforce_eager,
                gpu_memory_utilization=gpu_memory_utilization,
                disable_custom_all_reduce=True,
                skip_tokenizer_init=False,
                max_model_len=max_model_len,
                max_num_seqs=config.max_num_seqs,
                load_format=load_format,
                disable_log_stats=config.disable_log_stats,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_chunked_prefill=config.enable_chunked_prefill,
                enable_prefix_caching=config.enable_prefix_caching,
                trust_remote_code=trust_remote_code,
                seed=engine_seed,
                **compilation_config,
                **self.lora_kwargs,
                **engine_kwargs,
            )
        if config.share_weights:
            # Detect versions/executors that skipped the in-process load hook,
            # or changed parameter storage while compiling/capturing the model.
            self.validate_shared_weights()

        kwargs = dict(
            n=1,
            logprobs=0,  # can be set to 0 and let actor to recompute
            max_tokens=config.response_length,
            repetition_penalty=config.get("repetition_penalty", 1.0),
        )

        kwargs["detokenize"] = False

        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)) and k != "seed":
                kwargs[k] = config.get(k)
        kwargs["n"] = 1  # already repeat in ray_trainer
        repetition_penalty_value = kwargs.get("repetition_penalty", 1.0)
        print(f"[vLLM Rollout] repetition_penalty set to: {repetition_penalty_value}")
        print(f"kwargs: {kwargs}")
        self.sampling_params = SamplingParams(**kwargs)

        self.pad_token_id = tokenizer.pad_token_id

    def _get_model(self) -> torch.nn.Module:
        return self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model

    def _bind_shared_weights(
        self, rollout_model: torch.nn.Module, actor_parameters: dict[str, torch.nn.Parameter]
    ) -> None:
        """Bind once during engine initialization, before CUDA graph capture."""
        if not self.config.share_weights:
            raise RuntimeError("Binding shared weights requires rollout.share_weights=True")
        if self._shared_weight_bindings is not None:
            raise RuntimeError("Shared weights must not be rebound after CUDA graph capture")

        packed_modules = (
            get_vllm_packed_linear_mapping(rollout_model)
            if is_version_ge(pkg="vllm", minver="0.25.0")
            else {}
        )
        self._shared_weight_bindings = bind_shared_weights(
            rollout_model,
            actor_parameters,
            required_dtype=torch.bfloat16,
            packed_modules=packed_modules,
            allow_actor_rebind=self._allow_actor_weight_rebind,
        )
        logger.info("Shared weights retain %d fused QKV/GLU modules", len(packed_modules))

        # Shared weights use the default CUDA allocator. Reusing actor views
        # releases dummy vLLM storage; packing independent actor parameters
        # releases their old storage. KV cache keeps vLLM's sleep allocator.
        free_before = torch.cuda.mem_get_info()[0]
        gc.collect()
        torch.cuda.empty_cache()
        released_bytes = max(0, torch.cuda.mem_get_info()[0] - free_before)

        self.validate_shared_weights()
        unique_actor_parameters = {id(binding.actor): binding.actor for binding in self._shared_weight_bindings}
        shared_bytes = sum(param.numel() * param.element_size() for param in unique_actor_parameters.values())
        logger.warning(
            "Sharing %d actor/vLLM parameters (%.2f GiB) before CUDA graph capture; "
            "released %.2f GiB of unused parameter storage",
            len(unique_actor_parameters),
            shared_bytes / 1024**3,
            released_bytes / 1024**3,
        )

    def validate_shared_weights(self) -> None:
        if self._shared_weight_bindings is None:
            raise RuntimeError("vLLM shared weights have not been bound")
        validate_shared_weight_bindings(self._shared_weight_bindings)

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        # if len(old_sampling_params_args):
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    def _use_balanced_rollout(self, lora_requests, non_tensor_batch) -> bool:
        """Work-shared generation across the cpu_dp ranks (verl.utils.balanced_rollout)."""
        if not self.config.get("balanced_rollout", False):
            return False
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() < 2:
            return False
        if lora_requests or "multi_modal_data" in non_tensor_batch:
            raise ValueError("rollout.balanced_rollout does not support LoRA or multi-modal prompts")
        if self.config.calculate_log_probs or self.sampling_params.n != 1:
            raise ValueError("rollout.balanced_rollout requires n == 1 and calculate_log_probs=false")
        return True

    def _balanced_generate(self, vllm_inputs, sampling_params):
        from verl.utils.balanced_rollout import balanced_generate, get_queue

        if getattr(self, "_balanced_queue", None) is None:
            self._balanced_queue = get_queue()
            self._balanced_calls = 0
        # Every rank calls generate_sequences the same number of times in the same order
        # (training steps and validation), so a local counter names the call consistently.
        self._balanced_calls += 1
        per_prompt = sampling_params if isinstance(sampling_params, list) else None
        base = (per_prompt[0] if per_prompt else self.sampling_params) if isinstance(sampling_params, list) else sampling_params
        max_tokens = [p.max_tokens for p in per_prompt] if per_prompt else [base.max_tokens] * len(vllm_inputs)

        def make_params(limit: int):
            params = base.clone()
            params.max_tokens = limit
            return params

        outputs, stats = balanced_generate(
            self.inference_engine,
            [item["prompt_token_ids"] for item in vllm_inputs],
            max_tokens,
            make_params,
            queue=self._balanced_queue,
            call_id=str(self._balanced_calls),
            rank=torch.distributed.get_rank(),
            max_running=int(self.config.max_num_seqs),
            lookahead=int(self.config.get("balanced_rollout_lookahead", 4)),
            steal_chunk=int(self.config.get("balanced_rollout_steal_chunk", 2)),
        )
        print(
            f"[balanced rollout] call {self._balanced_calls} rank {stats['rank']}: own {stats['own_done']}/"
            f"{stats['prompts']}, stolen {stats['stolen_done']}, {stats['gen_tokens']} tokens, "
            f"busy {stats['busy_s']:.0f}s, wait {stats['wait_s']:.0f}s",
            flush=True,
        )
        return outputs

    @GPUMemoryLogger(role="vllm rollout spmd", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generate sequences for a batch of prompts.

        Args:
            batch (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
            - prompts: [bsz, prompt_length], prompt token ids from dataset.
            - responses: [bsz, response_length], output token ids include response tokens
              from LLM generation and observation tokens from tool_calls.
            - response_mask: [bsz, response_length], 1 for LLM generated tokens, 0 for observation/padding tokens.
            - input_ids: [bsz, prompt_length + response_length], whole sequence token ids, including prompt tokens
              and response tokens.
            - attention_mask: [bsz, prompt_length + response_length], 0 for padding tokens, 1 for other tokens.
            - position_ids: [bsz, prompt_length + response_length], incremental position ids.

            For multi-turn conversations:
            responses:     |<- LLM generation ->|<- tool_calls ->|<- LLM generation ->|<- padding ->|
            response_mask: | 1, 1, 1, ..., 1, 1 | 0, 0, .., 0, 0 | 1, 1, 1, ..., 1, 1 | 0, 0, ..., 0|
        """
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        # left-padded attention_mask
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]

        batch_size = idx.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        # Per-prompt training response limit (e.g. per domain); padding stays response_length.
        per_prompt_max_tokens = non_tensor_batch.pop("rollout_max_tokens", None)
        if "raw_prompt_ids" not in non_tensor_batch:
            non_tensor_batch["raw_prompt_ids"] = np.array(
                [_pre_process_inputs(self.pad_token_id, idx[i]) for i in range(batch_size)], dtype=object
            )

        if batch_size != len(non_tensor_batch["raw_prompt_ids"]):
            raise RuntimeError("vllm sharding manager is not work properly.")

        if "multi_modal_data" in non_tensor_batch:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(
                non_tensor_batch.pop("raw_prompt_ids"), non_tensor_batch.pop("multi_modal_data"), strict=True
            ):
                vllm_inputs.append({"prompt_token_ids": raw_prompt_ids, "multi_modal_data": multi_modal_data})
        else:
            vllm_inputs = [
                {"prompt_token_ids": raw_prompt_ids} for raw_prompt_ids in non_tensor_batch.pop("raw_prompt_ids")
            ]

        for input_data in vllm_inputs:
            # Ensure token IDs are lists or numpy arrays
            if not isinstance(input_data["prompt_token_ids"], list | np.ndarray):
                raise TypeError(
                    f"prompt_token_ids must be a list or numpy array, got {type(input_data['prompt_token_ids'])}"
                )

            input_data["prompt_token_ids"] = list(input_data["prompt_token_ids"])

        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)
        fixed_length = fixed_training_length(self.config, do_sample, is_validate)
        if fixed_length:
            context_limit = self.config.max_model_len or (self.config.prompt_length + self.config.response_length)
            if any(len(item["prompt_token_ids"]) + fixed_length > context_limit for item in vllm_inputs):
                raise ValueError("fixed response plus prompt exceeds max_model_len")
        if not do_sample:
            kwargs = {
                "best_of": 1,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "temperature": 0,
                "n": 1,  # if greedy, only 1 response
            }
        elif is_validate:
            # Get max_tokens from val_kwargs, use response_length as fallback if None
            val_max_tokens = self.config.val_kwargs.get("max_tokens") or self.config.response_length
            kwargs = {
                "top_k": self.config.val_kwargs.top_k,
                "top_p": self.config.val_kwargs.top_p,
                "temperature": self.config.val_kwargs.temperature,
                "max_tokens": val_max_tokens,
                "n": 1,  # if validate, already repeat in ray_trainer
            }
            # Note: repetition_penalty is not in val_kwargs, will use the value from self.sampling_params (training value)
            validation_repetition_penalty = getattr(self.sampling_params, "repetition_penalty", 1.0)
            print(f"[vLLM Rollout] Validation mode - repetition_penalty (from training config): {validation_repetition_penalty}")
            print(f"Validation kwargs: {kwargs}")
        
            


        # Determine the max_length for padding: use val_kwargs.max_tokens if in validation mode and set,
        # otherwise use response_length
        if is_validate:
            # An explicit null means "response_length". Padding must not depend on this rank's
            # longest response, or data-parallel ranks return different widths.
            val_max_tokens = self.config.val_kwargs.get("max_tokens") or self.config.response_length
            padding_max_length = val_max_tokens
        else:
            padding_max_length = self.config.response_length

        lora_requests = None
        if self.lora_kwargs:
            lora_int_ids = list(self.inference_engine.llm_engine.list_loras())
            if len(lora_int_ids) > 0:
                lora_int_id = lora_int_ids[0]
                lora_requests = [
                    LoRARequest(lora_name=f"{lora_int_id}", lora_int_id=lora_int_id, lora_path="/simon-stub-path")
                ] * batch_size

        # users can customize different sampling_params at different run
        with self.update_sampling_params(**kwargs):
            if callback := getattr(self, "pipeline_start_optimizer", None):
                callback()
            sampling_params = self.sampling_params
            if per_prompt_max_tokens is not None and do_sample and not is_validate:
                if len(per_prompt_max_tokens) != len(vllm_inputs):
                    raise RuntimeError("rollout_max_tokens must have one entry per prompt")
                sampling_params = []
                for limit in per_prompt_max_tokens:
                    limit = int(limit)
                    if not 0 < limit <= self.config.response_length:
                        raise ValueError(f"per-prompt max_tokens {limit} outside (0, {self.config.response_length}]")
                    params = self.sampling_params.clone()
                    params.max_tokens = limit
                    sampling_params.append(params)
            if fixed_length:
                blocked = list(self.config.fixed_blocked_token_ids)
                if self.pad_token_id is not None:
                    blocked.append(self.pad_token_id)
                if eos_token_id is not None:
                    blocked.extend(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
                sampling_params = fixed_sampling_params(sampling_params, fixed_length, blocked)
            if self._use_balanced_rollout(lora_requests, non_tensor_batch):
                outputs = self._balanced_generate(vllm_inputs, sampling_params)
            else:
                outputs = self.inference_engine.generate(
                    prompts=vllm_inputs,  # because we have already convert it to prompt token id
                    sampling_params=sampling_params,
                    lora_request=lora_requests,
                    use_tqdm=False,
                )

            # TODO(sgm): disable logprob when recompute_log_prob is enable
            # if n = 1: (bs, response_length) ; if n > 1: (bs * n, response_length)

            response = []
            rollout_log_probs = []
            for output in outputs:
                for sample_id in range(len(output.outputs)):
                    response_ids = output.outputs[sample_id].token_ids
                    if fixed_length and len(response_ids) != fixed_length:
                        raise RuntimeError(
                            f"fixed-response benchmark expected {fixed_length} tokens, got {len(response_ids)}"
                        )
                    response.append(response_ids)
                    if self.config.calculate_log_probs:
                        curr_log_prob = []
                        for i, logprob in enumerate(output.outputs[sample_id].logprobs):
                            curr_log_prob.append(logprob[response_ids[i]].logprob)
                        rollout_log_probs.append(curr_log_prob)

            response = pad_2d_list_to_length(response, self.pad_token_id, max_length=padding_max_length).to(
                idx.device
            )
            if self.config.calculate_log_probs:
                rollout_log_probs = pad_2d_list_to_length(
                    rollout_log_probs, -1, max_length=padding_max_length
                ).to(idx.device)
                rollout_log_probs = rollout_log_probs.to(torch.float32)

            seq = torch.cat([idx, response], dim=-1)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope (batch size, 4, seq len)
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, position_ids.size(1), -1)

        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        if fixed_length:
            # Benchmark token counts follow generated length, not EOS content or padding IDs.
            response_attention_mask = (torch.arange(response_length, device=response.device) < fixed_length)
            response_attention_mask = response_attention_mask.expand_as(response).to(attention_mask.dtype)
        else:
            response_attention_mask = get_response_mask(
                response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype
            )
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )
        if self.config.calculate_log_probs:
            # we will recompute old log prob with actor
            batch["rollout_log_probs"] = rollout_log_probs

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tags: weights or kv_cache.
        """
        if not self.config.free_cache_engine:
            return

        tag_name = "+".join(tags)
        # Separate selective weight/KV-cache wakes in the training metrics.
        metric_name = "vllm_wake_" + "_".join(sorted(set(tags)))
        with (
            torch.cuda.nvtx.range(f"openmopd::memory::vllm_wake_impl::{tag_name}"),
            memory_transition(metric_name),
        ):
            if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                self.inference_engine.wake_up(tags=tags)
            else:
                self.inference_engine.wake_up()

    async def release(self):
        """Release weights and kv cache in GPU memory."""
        with torch.cuda.nvtx.range("openmopd::memory::kv_reclaim_reset_prefix"):
            self.inference_engine.reset_prefix_cache()

        if not self.config.free_cache_engine:
            return

        with (
            torch.cuda.nvtx.range(f"openmopd::memory::vllm_sleep_level_{self.sleep_level}"),
            memory_transition("vllm_sleep"),
        ):
            self.inference_engine.sleep(level=self.sleep_level)

    async def update_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None], **kwargs):
        """Update the weights of the rollout model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        if self.config.share_weights:
            raise RuntimeError("update_weights() must not be called when actor/vLLM weights are shared")

        peft_config, base_sync_done = kwargs.get("peft_config", None), kwargs.get("base_sync_done", False)
        if peft_config and base_sync_done:
            lora_int_id = int(time.time_ns() % 0x7FFFFFFF)
            lora_reqest = TensorLoRARequest(
                lora_name=f"{lora_int_id}",
                lora_int_id=lora_int_id,
                lora_path="simon_lora_path",
                peft_config=asdict(peft_config),
                lora_tensors=dict(weights),
            )
            self.inference_engine.llm_engine.add_lora(lora_reqest)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader

            model = self._get_model()
            patch_vllm_moe_model_weight_loader(model)
            with torch.cuda.nvtx.range("openmopd::weight_sync::vllm_load_weights"):
                _load_weights_with_optional_verification(
                    model,
                    weights,
                    enabled=bool(self.config.verify_weight_sync),
                )


# https://github.com/vllm-project/vllm/issues/13175
def _monkey_patch_compute_logits(model, vocab_size: int):
    original_compute_logits = model.compute_logits

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        return logits

    model.compute_logits = MethodType(compute_logits, model)


class vLLMAsyncRollout(BaseRollout):
    """vLLMAsyncRollout is a thin wrapper of WorkerWrapperBase, which is engine in single worker process."""

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
    ):
        super().__init__(config, model_config, device_mesh)
        self.tokenizer = model_config.tokenizer
        self.inference_engine: WorkerWrapperBase = None
        self.address = self._init_zeromq()
        self.lora_config = (
            {"max_loras": 1, "max_lora_rank": get_vllm_max_lora_rank(model_config.lora_rank)}
            if model_config.lora_rank > 0
            else {}
        )

        if config.layered_summon or (config.expert_parallel_size > 1 and not _check_vllm_version_for_sleep_level()):
            logger.warning("Setting the sleep level to 1 may cause a memory overflow.")
            self.sleep_level = 1
        else:
            self.sleep_level = VLLM_SLEEP_LEVEL

    def _init_zeromq(self) -> str:
        tensor_parallel_size = self.config.tensor_model_parallel_size

        # single node: ipc, multi nodes: tcp
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        socket_type = "ipc" if tensor_parallel_size <= local_world_size else "tcp"

        # File lock to prevent multiple workers listen to same port
        with FileLock(f"/tmp/verl_vllm_zmq_{getpass.getuser()}.lock"):
            context = zmq.asyncio.Context()
            self.socket = context.socket(zmq.REP)
            if socket_type == "ipc":
                pid = os.getpid()
                address = f"ipc:///tmp/verl_vllm_zmq_{pid}_{getpass.getuser()}.ipc"
            else:
                ip = ray.util.get_node_ip_address().strip("[]")
                port, sock = get_free_port(ip)
                if is_valid_ipv6_address(ip):
                    address = f"tcp://[{ip}]:{port}"
                    self.socket.setsockopt(zmq.IPV6, 1)
                else:
                    address = f"tcp://{ip}:{port}"
            self.socket.bind(address)

        loop = asyncio.get_running_loop()
        self.zmq_loop_task = loop.create_task(self._loop_forever())

        return address

    async def _loop_forever(self):
        while True:
            try:
                message = await self.socket.recv()
                method, args, kwargs = pickle.loads(message)
                result = await self._execute_method(method, *args, **kwargs)
                await self.socket.send(pickle.dumps(result))
            except Exception as e:
                logger.exception(f"vLLMAsyncRollout _loop_forever error: {e}")
                await self.socket.send(pickle.dumps(e))
                break

    def _init_worker(self, all_kwargs: list[dict[str, Any]]):
        """Initialize worker engine."""
        if not torch.distributed.is_initialized():
            initialize_global_process_group_ray()
        all_kwargs[0]["rank"] = int(os.environ["RANK"])
        device_name = "NPU" if is_npu_available else "GPU"
        all_kwargs[0]["local_rank"] = (
            0
            if not ray_noset_visible_devices()
            else int(ray.get_runtime_context().get_accelerator_ids()[device_name][0])
        )
        self.vllm_config = all_kwargs[0]["vllm_config"]
        if self.lora_config:
            lora_dtype = getattr(torch, self.config.dtype)
            self.vllm_config.lora_config = LoRAConfig(lora_dtype=lora_dtype, **self.lora_config)
        # vLLM 0.18: WorkerWrapperBase.__init__ is (rpc_rank=0, global_rank=None) and no
        # longer takes vllm_config; init_worker(all_kwargs) reads vllm_config from the kwargs.
        self.inference_engine = WorkerWrapperBase()
        self.inference_engine.init_worker(all_kwargs)

    def _load_model(self, *args, **kwargs):
        self.inference_engine.load_model(*args, **kwargs)
        _monkey_patch_compute_logits(self.inference_engine.worker.model_runner.model, len(self.tokenizer))

    async def _execute_method(self, method: str | bytes, *args, **kwargs):
        if method == "init_worker":
            return self._init_worker(*args, **kwargs)
        elif method == "load_model":
            return self._load_model(*args, **kwargs)
        elif method == "sleep" or method == "wake_up":
            raise ValueError("wake_up and sleep should not be called through ZeroMQ")
        else:
            # vLLM 0.18 removed WorkerBase.execute_method; method dispatch is now the
            # module helper run_method(obj, method, args, kwargs) (getattr + call),
            # matching vLLM's own v1 executors.
            from vllm.v1.serial_utils import run_method

            return run_method(self.inference_engine, method, args, kwargs)

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tags: weights or kv_cache.
        """
        if self.config.free_cache_engine:
            self.inference_engine.wake_up(tags=tags)

    async def release(self):
        """Release weights and kv cache in GPU memory."""
        if self.config.free_cache_engine:
            self.inference_engine.sleep(level=self.sleep_level)

    async def update_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None], **kwargs):
        """Update the weights of the rollout model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        peft_config, base_sync_done = kwargs.get("peft_config", None), kwargs.get("base_sync_done", False)
        if peft_config and base_sync_done:
            # In async mode, make sure the old lora is removed before adding the new one
            self.inference_engine.worker.remove_lora(VLLM_LORA_INT_ID)
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=asdict(peft_config),
                lora_tensors=dict(weights),
            )
            self.inference_engine.worker.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader

            model = self.inference_engine.worker.model_runner.model
            patch_vllm_moe_model_weight_loader(model)
            _load_weights_with_optional_verification(
                model,
                weights,
                enabled=bool(self.config.verify_weight_sync),
            )

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Batch generate sequences in sync mode."""
        raise NotImplementedError

    # ==================== server mode public methods ====================

    def get_zeromq_address(self):
        return self.address
