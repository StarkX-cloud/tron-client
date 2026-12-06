"""Fit, then place: the developer-facing half.

Declare the model a function runs, and TRON picks, per machine, the
highest precision that fits before it picks the machine
(see tron/spine/fit.py for the scheduler half):

    @tron.remote(model="EleutherAI/pythia-1.4b")
    def generate(prompt):
        model, tokenizer = tron.fit.load_model("EleutherAI/pythia-1.4b")
        ...

`@tron.remote(model=...)` estimates the model's memory at each precision
(`estimate_memory_by_dtype_gb`, config.json only, no weight download) and
submits that ladder with the job. On the worker, `load_model` loads the
model at the precision the master planned for that machine, through the
Compute Efficiency Engine's real loader (tron_efficiency, bitsandbytes for
int8/int4). Run anywhere without a plan, it loads at `default_dtype`.
"""

from __future__ import annotations

import os

# Memory a model needs is more than its weights. These two numbers turn a
# weight size into a requirement, and they are estimates:
# - RUNTIME_OVERHEAD_GB: torch/transformers' own process footprint. The
#   compute-efficiency runs measured ~0.35GB of it on CPU around a tiny
#   model (pythia-70m: ~0.46-0.49GB peak; writeup/compute-efficiency-
#   sample-report.md), rounded up here.
# - WEIGHT_OVERHEAD_FACTOR: activations and KV cache for short generation,
#   as a fraction on top of the weights.
# GPU machines carry more fixed overhead than this (the T4 runs needed
# well over 0.6GB of headroom), so pass memory_by_dtype_gb yourself when
# you know better numbers for your hardware.
RUNTIME_OVERHEAD_GB = 0.5
WEIGHT_OVERHEAD_FACTOR = 1.2
DEFAULT_DTYPES = ("fp16", "int8", "int4")


def estimate_memory_by_dtype_gb(model_name: str, dtypes=DEFAULT_DTYPES, size_estimate=None) -> dict:
    """{dtype: GB needed} for `model_name`, highest precision first.

    Uses the efficiency engine's analytical parameter count from the
    model's config (validated to 0.04% against pythia-70m's real size).
    `size_estimate` skips that network call (tests, or a caller that
    already has one). Raises ValueError when the model's size can't be
    estimated, rather than inventing one."""
    if size_estimate is None:
        from tron_efficiency.advisor.model_info import estimate_model_size
        size_estimate = estimate_model_size(model_name)
    if not size_estimate.param_count:
        raise ValueError(f"could not estimate the size of {model_name!r} from its config")
    table = {}
    for dtype in dtypes:
        weight_bytes = size_estimate.bytes_by_dtype.get(dtype)
        if weight_bytes is None:
            continue
        need = (weight_bytes / 1e9) * WEIGHT_OVERHEAD_FACTOR + RUNTIME_OVERHEAD_GB
        table[dtype] = round(need, 3)
    return table


def planned_dtype(default: str | None = None) -> str | None:
    """The precision TRON planned for this job on this machine, or
    `default` when running without a plan (locally, or a job submitted
    without a model)."""
    return os.environ.get("TRON_FIT_DTYPE") or default


def load_model(model_name: str, dtype: str | None = None, device: str | None = None,
               default_dtype: str = "fp32"):
    """Load `model_name` at the planned precision; returns (model, tokenizer).

    `dtype` overrides the plan. `device` defaults to CUDA when available.
    Uses tron_efficiency's BaselinePolicy, the same loader its benchmarks
    measure, so int8/int4 go through bitsandbytes for real."""
    from tron_efficiency.memory.policies import BaselinePolicy
    from tron_efficiency.workloads.config import WorkloadConfig

    chosen = dtype or planned_dtype(default_dtype)
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    loaded = BaselinePolicy().load_model(WorkloadConfig(model_name=model_name, dtype=chosen, device=device))
    return loaded.model, loaded.tokenizer
