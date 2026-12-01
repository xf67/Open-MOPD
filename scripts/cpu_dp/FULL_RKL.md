# Ours full-vocabulary reverse KL (prepared; GPU validation pending)

`rkl.sh` selects a direct `KL(student || frozen teacher)` objective. It uses the
existing student/teacher parameter slots, shared rollout weights, FP32 host
accumulation and synchronous CPU Adam. The default `r2.sh` objective is still
`topk_opd`.

For a rollout batch, the objective is

```
L = sum_{i,t} response_mask[i,t] * sum_v p_student(v|x[i,:t])
        * (log p_student(v|x[i,:t]) - log p_teacher_domain(i)(v|x[i,:t]))
    / sum_{i,t} response_mask[i,t]
```

The vocabulary sum is complete. There is no sampled-token estimator, top-k
renormalization, reward-weight detachment, advantage calculation, importance
ratio or PPO clipping. Distillation temperature is 1. The denominator is shared
across all routed teachers and microbatches; gradients accumulate before a
single global clip and Adam step. The rollout and learner use the same published
policy version (lag zero).

## Scope and implementation

The first integration supports one GPU, FSDP1, shared weights, dense SmolLM3
models with compatible parameter layouts and the same vocabulary/token IDs,
fixed rollout batches, one epoch/update and one teacher selected by each row's
`domain`. It rejects asynchronous CPU updates, unknown domains, critic/reference
losses, entropy bonuses, dynamic reward filtering and OPD domain rescaling.
Padding removal, fused model forwards, sequence parallelism and LoRA are outside
this first integration. Existing slot initialization validates matching model
layouts. The existing `input_tokenizer=null` configuration assumes identical
token IDs across the checkpoints; verify that assumption for new checkpoints.

Each microbatch runs its teacher first. While its FSDP parameters are live, the
head captures hidden states and an immutable CPU copy of the output weights.
After restoring the student, the student output head computes the full KL in
bounded token chunks. Each chunk's gradients are computed immediately; only
hidden/head gradients survive the forward. Backward propagates through the
student backbone. This avoids storing `[batch, sequence, vocabulary]` targets or
recomputing chunk logits during backward. Higher-order derivatives are unsupported.
The head-gradient chunk sum uses FP32 before casting to the parameter dtype.

The current version copies the teacher head to CPU and back for each microbatch.
This is a correctness-first integration, with no measured throughput claim.
`train_token_budget` counts compacted **padded positions** for RKL; a single
sequence longer than the budget remains one microbatch.

`rkl_response_only=false` is the default: the head processes prompt and response
positions, with a zero loss mask on prompt/non-target rows. Setting it to true
explicitly enables response-only projection (optimization 4). Neither setting
changes the full-vocabulary loss definition.

The launcher retains `reward_mode=mt_opd`, `teacher_forward_overlap=true` and
`adv_estimator=token_reward_direct` to initialize the existing teacher pool and
slot infrastructure. The RKL training branch bypasses the OPD scoring, reward,
advantage and clipped-update code entirely; teacher and learner forwards are
sequential in this version. `log_prob_top_k` is unused by the RKL update.

## Commands after GPU validation is authorized

```bash
# Existing model/data path defaults are inherited from r2.sh.
bash rkl.sh --dry-run
OPENMOPD_TRAIN_BATCH_SIZE=16 bash rkl.sh \
  actor_rollout_ref.rollout.rkl_chunk_size=256 \
  actor_rollout_ref.rollout.train_token_budget=24576

# Optional optimization 4, only when explicitly wanted:
bash rkl.sh actor_rollout_ref.rollout.rkl_response_only=true
```

The configured `ppo_mini_batch_size` must equal `data.train_batch_size`.
The FSDP worker multiplies it by `rollout.n`, matching the repeated rollout batch.
For a comparable benchmark, additionally align sampled inputs/outputs, response
masks, global token normalization, temperature, optimizer hyperparameters,
precision, update count and synchronization across implementations. Matching
this objective alone does not establish end-to-end numerical equivalence or
speed superiority over Unsloth, TRL or KDFlow.

## Validation

CPU-only tests (no model downloads or training dependencies beyond PyTorch/NumPy):

```bash
python training/verl/tests/workers/test_full_vocab_rkl.py
python training/verl/tests/workers/test_rkl_training.py
```

These cover an independent dense KL formula, finite-difference gradcheck,
FP64/FP32/BF16, bias/frozen heads, teacher detachment, upstream loss scaling,
tied embeddings/backbone gradients, unequal domain/microbatch lengths,
response-only equivalence, context cleanup, worker routing, a fixed global
denominator, one optimizer publication, and incompatible-option rejection.
The CPU worker test substitutes CUDA runtime operations; it is not an FSDP test.

Prepared real-GPU test (not yet run):

```bash
PYTHONPATH="$PWD/training/verl" \
  python training/verl/tests/cpu_dp/test_full_rkl_gpu.py
```

This uses tiny randomly initialized SmolLM3 models, real FSDP1 teacher/student
slots and shared CPU Adam, without Ray, vLLM or model downloads. It checks two
updates in each response-only mode, dense-gradient error, independent AdamW
master updates, policy versions, restored GPU weights and optimizer checkpoint
reload. Run this before a Ray/vLLM end-to-end smoke test, then a BS=16 performance
comparison. Neither the GPU test nor full training has been validated yet.
