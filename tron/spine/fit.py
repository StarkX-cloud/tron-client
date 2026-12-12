"""Fit, then place: choose a job's precision for each machine before
choosing the machine.

Until this module, a job that declared a memory requirement had one size.
`memory_fits` (tron/spine/matcher.py) checked that one number against each
worker, and a job bigger than every worker in the pool was simply
unschedulable. That is correct for an arbitrary function, but wrong for
the most common heavy job on a pool of mixed machines: loading and running
a model. A model has several real sizes, one per precision. A 7B model
needs ~14GB of weights at fp16, ~7GB at int8 and ~3.5GB at int4, and
`tron_efficiency` (the Compute Efficiency Engine) already loads models at
any of those precisions for real (bitsandbytes int8/int4, see
tron_efficiency/memory/policies.py).

So a "shrinkable" job carries a precision ladder instead of one number:
`memory_by_dtype_gb`, e.g. {"fp16": 15.2, "int8": 8.0, "int4": 4.4}. For
each worker the matcher takes the *highest* precision whose requirement
fits that worker's real capacity, and only calls the job infeasible there
when even its smallest precision doesn't fit. When the job is claimed, the
chosen precision travels with it (`job["fit"]`) to the worker, which
exposes it to the job's own code (`tron.fit.load_model` reads it).

That is the piece that connects TRON's two halves: the efficiency engine
decides *how* a model can run in less memory, the scheduler decides
*where*. Together a job that would otherwise need dedicated hardware can
run on the machines already in the pool.

What this module does NOT claim: that a lower precision is free. int8/int4
change a model's outputs and, on CPU, were measured *slower* than fp32
(writeup/compute-efficiency-dtype-sweep-example.md). That is why the
matcher always prefers the highest precision that fits and charges a score
penalty for each step down, so precision is only given up when the
alternative is not running on the pool at all.
"""

from __future__ import annotations

from dataclasses import dataclass

# Highest fidelity first. A shrinkable job lists any subset of these.
PRECISION_ORDER = ("fp32", "bf16", "fp16", "int8", "int4")

# Score points charged per precision step below the job's own top entry.
# Same scale as the matcher's other terms (priority defaults to 1; latency
# costs latency_ms/100 per unit of compute weight), so one step down loses
# to a full-precision placement unless that placement is ~50ms slower for
# a unit-weight job. Deliberately a preference, not a hard rule: the hard
# rule is only "it must fit".
FIT_DOWNGRADE_PENALTY = 0.5


@dataclass(frozen=True)
class FitChoice:
    dtype: str
    memory_gb: float
    steps_down: int  # 0 = the job's highest listed precision

    def to_dict(self) -> dict:
        return {"dtype": self.dtype, "memory_gb": self.memory_gb, "steps_down": self.steps_down}


def sanitize_memory_by_dtype(raw) -> dict:
    """What /submit stores: only known precisions with a positive number,
    as floats. Anything else (a typo'd dtype, a negative or non-numeric
    value, not a dict at all) is dropped rather than trusted, so a
    malformed hint degrades to "not shrinkable", never to a bogus plan."""
    if not isinstance(raw, dict):
        return {}
    clean = {}
    for dtype in PRECISION_ORDER:
        if dtype not in raw:
            continue
        try:
            gb = float(raw[dtype])
        except (TypeError, ValueError):
            continue
        if gb > 0:
            clean[dtype] = gb
    return clean


def precision_ladder(job: dict) -> list[tuple[str, float]]:
    """The job's precisions, highest fidelity first, as (dtype, gb)."""
    table = sanitize_memory_by_dtype(job.get("memory_by_dtype_gb"))
    return [(dtype, table[dtype]) for dtype in PRECISION_ORDER if dtype in table]


def is_shrinkable(job: dict) -> bool:
    return bool(precision_ladder(job))


def capacity_shortfall(required_gb: float, worker_name: str, worker: dict, topology) -> str | None:
    """Why `required_gb` doesn't fit this worker, in words, or None if it
    does. The same two signals and the same "None means unknown, don't
    gate" rule as matcher.memory_fits: registered total capacity, then the
    live free memory the worker reports every heartbeat."""
    total_capacity_gb = worker.get("memory_gb")
    if total_capacity_gb is not None and float(total_capacity_gb) < required_gb:
        return f"this worker's total capacity is {float(total_capacity_gb):g}GB"
    free_gb = topology.memory(worker_name)
    if free_gb is not None and free_gb < required_gb:
        return f"this worker reports only {free_gb:.2f}GB free right now"
    return None


def best_fit(job: dict, worker_name: str, worker: dict, topology) -> FitChoice | None:
    """The highest precision of this job that fits this worker, or None."""
    for steps_down, (dtype, gb) in enumerate(precision_ladder(job)):
        if capacity_shortfall(gb, worker_name, worker, topology) is None:
            return FitChoice(dtype=dtype, memory_gb=gb, steps_down=steps_down)
    return None


def no_fit_reason(job: dict, worker_name: str, worker: dict, topology) -> str | None:
    """infeasibility_reason's wording for a shrinkable job: None if some
    precision fits, else why even the smallest one doesn't."""
    ladder = precision_ladder(job)
    if not ladder or best_fit(job, worker_name, worker, topology) is not None:
        return None
    dtype, gb = ladder[-1]
    shortfall = capacity_shortfall(gb, worker_name, worker, topology) or "it does not fit"
    return f"job needs at least {gb:g}GB even at {dtype}, its smallest precision; {shortfall}"
