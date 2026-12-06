# Fit, then place

TRON's goal is a virtual data center: the machines a team already has
absorb the work they can, and only the jobs that genuinely need dedicated
infrastructure go there. Two halves of TRON had each been built toward
that, separately:

- **The Compute Efficiency Engine** (`tron_efficiency/`) knows *how* a
  model can run in less memory: it estimates a model's size at every
  precision from its config alone, and loads it at fp16, int8 or int4 for
  real (bitsandbytes), validated on a real T4.
- **The scheduler** (`tron/spine/matcher.py`, `queue_server.py`) knows
  *where* a job can run: real memory capacity and live free memory per
  machine, measured latency and bandwidth, a hard rule never to place a
  job on a machine that can't hold it.

Before this change they never met. A model job had one size, and if that
size was bigger than every machine in the pool the job was unschedulable,
even when the same model at 8-bit or 4-bit would have fit a machine that
was sitting idle.

**Fit, then place** joins them: for each machine, TRON first picks the
highest precision of the job that fits, then picks the machine.

## How it works

1. **The job declares its model.**
   `@tron.remote(model="EleutherAI/pythia-1.4b")` estimates what the model
   needs at each precision (`tron.fit.estimate_memory_by_dtype_gb`: the
   efficiency engine's parameter count, weights x 1.2 + 0.5GB runtime) and
   submits that *ladder*, e.g. `{"fp16": 17.9, "int8": 9.2, "int4": 4.8}`,
   instead of one number. A caller who knows better numbers for their
   hardware passes `memory_by_dtype_gb=` directly.
2. **The matcher fits before it places** (`tron/spine/fit.py`). For each
   machine, `best_fit` takes the highest precision whose requirement fits
   both the machine's capacity and its live free memory. A job is only
   infeasible on a machine when even its smallest precision doesn't fit,
   and then `infeasibility_reason` says so ("needs at least 4.8GB even at
   int4 ..."), so nothing starves silently. Each step down in precision
   costs 0.5 score points, so a machine that can run the job at full
   precision wins, and precision is only given up when the alternative is
   not running on the pool at all.
3. **The plan travels with the job.** Both hand-out paths (the match cycle
   and a worker's own `/next_job`) end in `_claim_job`, which records
   `job["fit"] = {"dtype", "memory_gb", "steps_down"}`. It shows in
   `/status`, on the spine's `started` event, and goes to the worker.
4. **The job loads at the planned precision.** The worker exposes the plan
   as `TRON_FIT_DTYPE` for the job's duration, and
   `tron.fit.load_model(name)` loads the model through the efficiency
   engine's own loader at exactly that precision.

A queued job's ladder is written into its `queued` spine event, so a
master restart restores it with its plan intact.

Machines that also do other work can offer TRON only part of their memory:
`TRON_WORKER_MEMORY_GB=4` on a 16GB laptop makes TRON plan and place as if
it had 4GB.

## Evidence

### Placement on a realistic mixed pool

`python -m benchmarks.fit_then_place` runs TRON's real matcher and real
size estimator over 24 machines (laptops offering 4-10GB, RTX 3060 / 4090,
L4, A100 40GB and 80GB, two CPU servers offering 48GB) and eight real
model sizes:

| model | fp16 / int8 / int4 need (GB) | fixed fp16 | fit, then place |
|---|---|---|---|
| Llama-3.2-1B | 3.5 / 2.0 / 1.2 | laptop | laptop @ fp16 |
| Llama-3.2-3B | 8.2 / 4.4 / 2.4 | laptop | laptop @ fp16 |
| Mistral-7B | 17.9 / 9.2 / 4.8 | RTX 4090 | RTX 4090 @ fp16 |
| Llama-3.1-8B | 19.8 / 10.1 / 5.3 | RTX 4090 | RTX 4090 @ fp16 |
| Qwen2.5-14B | 36.0 / 18.3 / 9.4 | A100 40GB | A100 40GB @ fp16 |
| Qwen2.5-32B | 79.2 / 39.9 / 20.2 | A100 80GB | A100 80GB @ fp16 |
| Mixtral-8x7B | 112.6 / 56.5 / 28.5 | **needs dedicated** | A100 80GB @ int8 |
| Llama-3.1-70B | 169.9 / 85.2 / 42.9 | **needs dedicated** | A100 80GB @ int4 |

Models runnable on this pool: **6/8 at fixed fp16, 8/8 with fit, then
place.** Every model that already fit keeps full precision. In one busy
batch of 24 mostly-small jobs, 23/24 were placed at fixed fp16 and 24/24
with fit, then place (23 at fp16, 1 at int4): the gain is in the big jobs,
not the everyday ones.

### A real run: real master, real workers, real model

Run on 2026-12-06 on the dev machine (Windows, CPU only, 7.9GB RAM): a
real `queue_server.py` process, two real `worker.py` processes, and a real
model job submitted through the real `@tron.remote` decorator.

- Model: `EleutherAI/pythia-70m`. The estimator's ladder: fp16 0.669GB,
  int8 0.584GB, int4 0.542GB.
- Workers: `laptop` offering 0.6GB and `phone` offering 0.5GB
  (`TRON_WORKER_MEMORY_GB`), so the model does not fit either machine at
  fp16.

**A. The job as one fixed size (fp16), the way TRON placed it before:**
never runs. It stays queued, labelled "laptop: job needs 0.669GB; this
worker's total capacity is 0.6GB; phone: job needs 0.669GB; this worker's
total capacity is 0.5GB".

**B. The same job with fit, then place** (`@tron.remote(model=...)`): the
matcher placed it on `laptop` with the plan `{"dtype": "int4",
"memory_gb": 0.542}`. The job's own code called
`tron.fit.load_model("EleutherAI/pythia-70m")`, which loaded the model
with real `Linear4bit` layers (bitsandbytes 4-bit; 112.6MB of weights in
memory) and generated "The capital of France is the first of the new
capital of the new capital of the". The worker reported 44.0s of runtime,
and the call took 148s end to end on this machine, most of it importing
torch, transformers and bitsandbytes into a cold worker process.

It planned int4 rather than int8 because of the live check: with the full
test suite just finished, the machine had about 1.1GB free in total, and
the laptop worker's reported free memory was below int8's 0.584GB at that
moment. Placement used the memory actually available, not just the cap.
`phone` could not take the job at any precision and was never sent it.

Not a quality claim: pythia-70m at 4-bit produces weak text, as it does at
full precision. The point is that a job the pool previously could not run
at all ran, on the machine that could hold it, at the precision that fit.

## What this does not show

- **Speed and output quality at lower precision.** int8 and int4 change a
  model's outputs, and on CPU int8 was measured *2.6x slower* than fp32
  (writeup/compute-efficiency-dtype-sweep-example.md). Fit, then place
  trades precision for being able to run on the pool at all, and only then.
  It never claims the smaller version is as good or as fast. That is why
  the plan carries no runtime estimate: there is no measured per-precision
  speed factor to put in it yet.
- **The memory estimate is an estimate.** The 0.5GB runtime overhead and
  1.2x activation factor were calibrated on CPU around small models. GPUs
  carry more fixed overhead (the T4 runs needed well over 0.6GB of
  headroom); pass `memory_by_dtype_gb=` when you have better numbers.
- **Offload is not in the ladder yet.** The efficiency engine can also run
  a model split between GPU and CPU/disk (OffloadPolicy, validated on a
  T4). Adding "int8 + offload" as a last rung is the natural next step.
- **`TRON_WORKER_MEMORY_GB` is a scheduling promise**, not an OS limit on
  the job (that is `TRON_JOB_MEMORY_LIMIT_MB`, on Linux).
