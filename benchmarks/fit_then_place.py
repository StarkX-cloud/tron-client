"""Benchmark: how much work a mixed pool can absorb with fit-then-place
versus placing every model job at one fixed precision.

Question: an AI team has a pool of ordinary machines (laptops, a few
consumer and data-center GPUs, a CPU server) and a queue of model jobs of
real sizes. How many of those jobs can run on the pool at all, and how many
still need dedicated hardware?

Methodology, stated honestly:
- Job sizes come from public parameter counts of real models, turned into
  memory requirements by the same estimator `@tron.remote(model=...)` uses
  in production (`tron.fit.estimate_memory_by_dtype_gb`: weights x 1.2 +
  0.5GB). Machine sizes are typical retail memory sizes, with laptops
  offering TRON part of their RAM, not all of it.
- Both modes run TRON's real `tron.spine.matcher.match_jobs_to_workers`.
  "Fixed fp16" submits each job with `required_memory_gb` = its fp16 need
  (how TRON placed model jobs before this change). "Fit, then place"
  submits the precision ladder.
- One match cycle per model with the whole pool idle answers "can this job
  run on the pool at all, and at what precision". A second pass hands the
  pool one batch of jobs (one per machine) to show what the assignment
  does when jobs compete for the big machines.
- What this does NOT measure: speed or output quality at the lower
  precisions. int8/int4 change a model's outputs, and on CPU int8 was
  measured 2.6x slower than fp32 (writeup/compute-efficiency-dtype-sweep-
  example.md). This is a placement result, not a performance result.

Run:
    python -m benchmarks.fit_then_place
"""

from __future__ import annotations

import argparse
import random
import types
from collections import Counter

from tron.fit import estimate_memory_by_dtype_gb
from tron.spine.matcher import match_jobs_to_workers
from tron.spine.topology import TopologyMap

# Public parameter counts.
MODELS = {
    "Llama-3.2-1B": 1.24e9,
    "Llama-3.2-3B": 3.21e9,
    "Mistral-7B": 7.24e9,
    "Llama-3.1-8B": 8.03e9,
    "Qwen2.5-14B": 14.8e9,
    "Qwen2.5-32B": 32.8e9,
    "Mixtral-8x7B": 46.7e9,
    "Llama-3.1-70B": 70.6e9,
}

# (kind, GB offered to TRON, how many in the pool)
FLEET = [
    ("laptop-8GB (offers 4)", 4, 6),
    ("laptop-16GB (offers 10)", 10, 6),
    ("RTX 3060 12GB", 12, 3),
    ("RTX 4090 24GB", 24, 3),
    ("L4 24GB", 24, 2),
    ("A100 40GB", 40, 1),
    ("A100 80GB", 80, 1),
    ("CPU server (offers 48)", 48, 2),
]

BYTES = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}


def ladder_for(params: float) -> dict:
    size = types.SimpleNamespace(param_count=int(params),
                                 bytes_by_dtype={d: params * b for d, b in BYTES.items()})
    return estimate_memory_by_dtype_gb("", size_estimate=size)


def build_pool() -> dict:
    pool = {}
    for kind, gb, count in FLEET:
        for i in range(count):
            pool[f"{kind}#{i}"] = {"memory_gb": gb, "kind": kind}
    return pool


def solo(job: dict, pool: dict) -> tuple[str, str] | None:
    """Where one job lands with the whole pool idle, and at what precision."""
    topo = TopologyMap()
    pairs = match_jobs_to_workers([job], pool, topo)
    if not pairs:
        return None
    from tron.spine.fit import best_fit, is_shrinkable
    worker = pairs[0][1]
    dtype = best_fit(job, worker, pool[worker], topo).dtype if is_shrinkable(job) else "fp16"
    return pool[worker]["kind"], dtype


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    pool = build_pool()
    rows = []
    for name, params in MODELS.items():
        ladder = ladder_for(params)
        fixed = solo({"id": name, "required_memory_gb": ladder["fp16"]}, pool)
        fitted = solo({"id": name, "memory_by_dtype_gb": ladder}, pool)
        rows.append((name, ladder, fixed, fitted))

    print(f"Pool: {len(pool)} machines, {sum(w['memory_gb'] for w in pool.values()):g}GB offered in total\n")
    print(f"{'model':<15}{'fp16 / int8 / int4 need (GB)':<31}{'fixed fp16':<26}{'fit, then place'}")
    for name, ladder, fixed, fitted in rows:
        need = " / ".join(f"{ladder[d]:.1f}" for d in ("fp16", "int8", "int4"))
        f1 = f"{fixed[0]}" if fixed else "needs dedicated"
        f2 = f"{fitted[0]} @ {fitted[1]}" if fitted else "needs dedicated"
        print(f"{name:<15}{need:<31}{f1:<26}{f2}")

    runnable_fixed = sum(1 for r in rows if r[2])
    runnable_fit = sum(1 for r in rows if r[3])
    print(f"\nModels runnable on this pool: fixed fp16 {runnable_fixed}/{len(rows)}, "
          f"fit-then-place {runnable_fit}/{len(rows)}")

    # A busy batch: one job per machine, model drawn by a realistic skew
    # toward small models, all submitted at once.
    rng = random.Random(args.seed)
    weights = [30, 25, 15, 12, 8, 5, 3, 2]
    names = list(MODELS)
    batch = [rng.choices(names, weights)[0] for _ in range(len(pool))]

    def run(shrink: bool):
        jobs = []
        for i, name in enumerate(batch):
            ladder = ladder_for(MODELS[name])
            job = {"id": f"{i}:{name}"}
            if shrink:
                job["memory_by_dtype_gb"] = ladder
            else:
                job["required_memory_gb"] = ladder["fp16"]
            jobs.append(job)
        topo = TopologyMap()
        pairs = match_jobs_to_workers(jobs, pool, topo)
        precisions = Counter()
        if shrink:
            from tron.spine.fit import best_fit
            by_id = {j["id"]: j for j in jobs}
            for jid, w in pairs:
                precisions[best_fit(by_id[jid], w, pool[w], topo).dtype] += 1
        return len(pairs), precisions

    placed_fixed, _ = run(False)
    placed_fit, precisions = run(True)
    print(f"\nOne batch of {len(batch)} jobs (one per machine, mostly small models):")
    print(f"  fixed fp16      placed {placed_fixed}/{len(batch)}")
    print(f"  fit, then place placed {placed_fit}/{len(batch)}  precisions: "
          + ", ".join(f"{d} {n}" for d, n in sorted(precisions.items())))
    return {"runnable_fixed": runnable_fixed, "runnable_fit": runnable_fit, "models": len(rows),
            "batch": len(batch), "placed_fixed": placed_fixed, "placed_fit": placed_fit,
            "precisions": dict(precisions)}


if __name__ == "__main__":
    main()
