# Copyright 2026 Open-MOPD contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Opt-in fixed-token workload for sampled training with synchronous vLLM."""


def validate_fixed_response_config(config):
    length = config.get("fixed_response_tokens", 0)
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("fixed_response_tokens must be a nonnegative integer (0 disables)")
    blocked = config.get("fixed_blocked_token_ids", [])
    if blocked is None or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in blocked):
        raise ValueError("fixed_blocked_token_ids must contain nonnegative integers")
    if length:
        if config.get("name") != "vllm" or config.get("mode", "sync") != "sync":
            raise ValueError("fixed_response_tokens requires synchronous vLLM rollout")
        if length > config.get("response_length", 512):
            raise ValueError("fixed_response_tokens must not exceed response_length")


def fixed_training_length(config, do_sample=True, is_validate=False):
    return config.get("fixed_response_tokens", 0) if do_sample and not is_validate else 0


def fixed_sampling_params(params, length, blocked_token_ids=()):
    """Clone request parameters; min_tokens suppresses stop IDs for the entire workload.

    Use vLLM's stop-token cache as well as its public list: the min-token processor
    reads all_stop_token_ids. Do not mutate the base params used for validation.
    """
    if not length:
        return params
    if isinstance(params, list):
        return [fixed_sampling_params(p, length, blocked_token_ids) for p in params]
    result = params.clone()
    result.min_tokens = result.max_tokens = length
    result.ignore_eos = True
    result.stop = []
    # Preserve suppression of configured terminators and add benchmark-only IDs.
    result.stop_token_ids = sorted(set(result.stop_token_ids or ()) | set(blocked_token_ids))
    result._all_stop_token_ids.update(result.stop_token_ids)
    return result
