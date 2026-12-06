# TRON Product Readiness Audit

**Date:** 2026-12-04
**Scope:** Whole repository at `main` (`d5d4c8d` at audit start) + uncommitted
working tree. No code changed. **The tree moved while this audit ran — see the
addendum at the end for what changed and what it does and does not close.**

> **Status, 2026-12-05: all four blockers in section A are now fixed, along
> with the SDK defects and the order-dependent suite.** The findings below
> are left exactly as written, because they are the evidence and because a
> fix is only checkable against the original claim. See ROADMAP.md's
> 2026-12-05 entry for what each fix was, and section H for what is still
> open — the cost model above all, which does not exist and is the real
> distance between this and the vision.
**Method:** read every module in the served path, ran the full test suite twice,
probed the live FastAPI app for auth coverage, and ran a real master + two real
workers and traced real jobs through them. Every number below came from a
command in this session; where I could not verify something I say so.

---

## A. Product readiness verdict

**TRON is not ready for an external company pilot. It is a genuinely good
engineering prototype with four defects that would break, embarrass, or
compromise a real customer in their first week — three of which I reproduced
live in this session.**

That is the honest headline. The qualifier that matters: these are *specific,
small, fixable* defects, not architectural dead ends. The hard parts — optimal
cross-worker placement on genuinely measured signals, a replayable causal event
log, dead-worker recovery, real multi-tenant isolation — are built and tested.
The things that are broken are the edges where the system meets a customer.

### The four pilot blockers

**BLOCKER 1 — `/next_job` and `/complete` have no authentication at all.**
Verified live against the real app with `TRON_TENANTS` configured:

```
[A] /next_job/<worker_name> with NO auth header -> 200
    payload leaked: SECRET_CUSTOMER_CODE_PAYLOAD

[B] /complete/<job_id> with NO auth header -> 200 {'ok': True}
    what the customer now reads back: FABRICATED_BY_ATTACKER
```

Anyone who can reach the master and knows (or guesses) a worker name can drain
the queue — receiving the customer's cloudpickled code and its arguments — and
the job is then marked assigned to that worker and never runs. Anyone at all can
`POST /complete/{job_id}` with any payload and the submitter's `/status` call
returns it as the genuine result. `/complete_job` and `/stream/{job_id}` are
likewise open (read from the route table: no `dependencies=[...]`). Every other
sensitive route was locked down correctly in the recent auth/tenancy work —
these three are the holes left in the floor. Confidentiality *and* result
integrity are both gone, with a one-line HTTP request and no credentials.

Related, same area: `/heartbeat/{worker}` does check the worker token but returns
Python tuples (`return {...}, 403`), which FastAPI serializes as **HTTP 200 with
a JSON array body**. A worker whose token is rejected sees a 200, logs
"heartbeat ok", and keeps polling forever without ever learning it is not
registered. Verified: `HTTP 200 body: [{'alive': False, 'error': 'invalid auth
token'}, 403]`.

**BLOCKER 2 — both documented installers produce a worker that never executes
anything.** `install_tron.sh` (the `curl | bash` line in README.md:108) writes
its *own inlined copy* of a worker into `/tmp/tron-bootstrap/worker.py`. That
copy contains `register()` and `heartbeat_loop()` and nothing else. Feature
count in `install_tron.sh`: `next_job` 0, `execute_job` 0, `deserialize` 0,
`latency_ms` 0, `bandwidth_probe` 0, `free_memory_gb` 0, `JOB_TIMEOUT_SECONDS`
0, `TRON_API_AUTH_TOKEN` 0. `install_tron.py` is the same: `next_job` 0,
`deserialize` 0. The repo's real `worker.py` has all of them.

A customer who follows the documented onboarding gets machines that register,
report `idle`, appear healthy in `/workers` and in the Grid, get *assigned* work
by the matcher — and never poll for it. The queue fills and nothing runs, with
no error anywhere. It also sends no `X-TRON-AUTH` on registration, so it cannot
even register against any server that has auth configured, i.e. any real
deployment. The onboarding path is a forked, stale, non-functional duplicate of
the component it is supposed to install.

**BLOCKER 3 — a CPU worker's memory capacity is fabricated, and that silently
starves any job that declares a memory requirement.** `worker.py`'s
`detect_gpu()` returns a hard-coded `vram_gb = 1` (and `cuda_cores = 1024`) when
there is no GPU, and `register_worker()` reports that value as the worker's
`capabilities.memory_gb`. So a CPU worker tells the master its total capacity is
1 GB regardless of the machine. `matcher.memory_fits` then hard-rejects any job
with `required_memory_gb > 1` on every CPU worker, permanently.

Reproduced live, two real workers idle on this machine:

```
=== A. plain job (no memory declaration) ===
  job 134a377e -> status=completed result=2666646666700000 runtime=0.092s
  spine trace: queued -> assigned(pilot-w1) -> started(pilot-w1) -> completed

=== B. same job, declaring required_memory_gb=4 ===
  job a83a069d -> status=queued after 12.0s
  still queued: ['a83a069d']  (idle workers present: 2)
  worker registered capacity memory_gb: {'pilot-w1': 1, 'pilot-w2': 1}
```

The job never runs, never fails, never times out, and emits no event explaining
why. This is worse than it looks, because the recent `@tron.remote` change
forwards a developer's `memory_gb=` hint as `required_memory_gb`. So on a CPU
pool, **`@remote(memory_gb=8)` — the single most natural thing a developer will
write — produces a job that hangs forever in silence.** The memory-aware
placement feature that the benchmark credits with eliminating infeasible
placements is, on CPU hardware, eliminating *feasible* ones.

**BLOCKER 4 — the control plane is a single in-memory process with no state
recovery.** `job_queue`, `job_store`, `workers`, `running_jobs` and
`pending_assignment` are module-level Python objects behind one
`threading.Lock`. The spine event log is durable (SQLite) and is correctly used
for dead-*worker* recovery while the process lives, but `grep -n
"replay\|recover_orphaned\|rebuild" queue_server.py` confirms nothing rebuilds
queue or job state from it at startup. A master restart — a redeploy, an OOM, a
Render free-tier spin-down — silently loses every queued job, every in-flight
job, every result a customer has not yet polled, and the whole worker registry.
`/status/{id}` for a job that existed five minutes ago returns nothing. There is
no HA, no second master, no external store. The durable log delivers replay and
audit; it does not yet deliver the recovery its own docstring promises ("the one
that survives a restart and is what recovery/replay reads from").

### What is genuinely working (verified, not assumed)

- **Cross-worker optimal placement is real.** `tron/spine/matcher.py` builds a
  full job×worker cost matrix and solves it with
  `scipy.optimize.linear_sum_assignment` — the actual Hungarian algorithm, with
  a worked counterexample in the docstring showing why greedy is wrong here.
  `/next_job`'s per-worker fallback and the periodic match step share one
  scoring function, so they cannot disagree about what a placement costs. This
  is better than most internal schedulers I have read.
- **The signals it scores on are measured, not declared.** Worker-reported
  heartbeat RTT (EWMA, ages out), real throughput from a 1 MB incompressible
  download plus a 256 KB upload against `/probe/blob` and `/probe/sink`, and
  real free memory from `nvidia-smi` or `psutil`. Live from my run:
  `pilot-w1 latency 9.08ms bandwidth 404.3Mbps`, `pilot-w2 latency 8.58ms
  bandwidth 627.8Mbps`. The `network_bandwidth_gbps: 1.0` constant that used to
  be reported is gone from the scoring path.
- **The execution spine is real and useful.** Content-addressed artifacts,
  append-only event log, per-task replay. Live trace of a real job:
  `queued -> assigned(pilot-w1) -> started(pilot-w1) -> completed`.
- **Dead-worker recovery works end to end**, against a real uvicorn server on a
  real socket, with a real requeue cap. Re-ran as evidence: 5 passed
  (`test_pool_reliability.py`, `test_worker_busy_heartbeat.py`).
- **`/scheduler/whatif` is a genuinely differentiating feature.** It re-runs the
  matcher against throwaway topology maps with per-worker latency/bandwidth
  overrides and returns baseline vs hypothetical assignment and which jobs
  moved. Nobody else ships "show me what the scheduler would have done if this
  link were worse." Keep this and build on it.
- **Multi-tenant isolation is real for the two things that matter** — a tenant's
  job cannot be matched to another tenant's worker, and cannot be read by
  another tenant's key — plus runtime provisioning via `POST /admin/tenants`
  that fails *closed* when unconfigured. Verified: `/workers`, `/queue`,
  `/spine/events` all 401 without a key; a second tenant's key gets no job.
- **Distributed training over a real wire is real**, with pinned numbers
  (10× less communication for 1.6 accuracy points; merging recovers 81.0% vs
  58.8% solo) and an honest statement that it is a few-hundred-parameter model,
  not a frontier run.
- **`tron_efficiency/` is real measurement with honest negative results** —
  including publishing that int8 on CPU was 2.6× *slower*, and refusing to
  extrapolate past two confirmed GPU data points.
- **Real WAN validation happened** (two Linode nodes, Newark + Fremont,
  2026-10-27/28) and it found two real bugs that no local test had.

### Test suite: 420 passing, and a real quality problem

Full suite, this working tree: **3 failed, 420 passed, 5 skipped in 175s.**
All three pass in isolation. Removing the uncommitted
`tests/test_set_auth_token.py` and re-running: **1 failed, 420 passed** — the
remaining failure is a Windows clock-granularity flake
(`test_latency_is_measured`, `assert 0.0 >= 0.01`).

So the current working tree introduces two order-dependent failures in which
`/workers` and `/spine/events` answer 401 under full-suite ordering. The
mechanism is structural, not incidental: auth and tenancy config is captured in
module-level globals at import time, and the tests isolate themselves with
`importlib.reload`, so anything that writes `TRON_API_AUTH_TOKEN` outside a
monkeypatch's scope — which `tron.set_auth_token()` does by design — can change
what a later reload sees. A pilot cannot start with a non-deterministic suite;
"421 passing" in ROADMAP.md is no longer accurate.

### Smaller findings worth fixing

- **`@remote`'s default is `local_first=True`.** The flagship developer
  experience runs the function in the caller's own process and only falls back
  to TRON if it raises. The default path does not use the orchestration layer at
  all. That is a defensible dev-ergonomics choice and an indefensible default
  for a product whose value proposition is placement.
- **The legacy `@task` path is broken against any secured server.**
  `tron/client.py`'s `submit()` sends no `X-TRON-AUTH` header and discards the
  `gpu` / `memory_gb` / `priority` hints that `@task` carefully collects.
- **Unauthenticated `/training/run_demo`** runs a real training job in the
  master process. Open CPU exhaustion against the control plane. Verified: 200
  with no credentials.
- **No worker deregistration.** There is no `/deregister` route and `workers`
  is never pruned. A decommissioned machine stays in `/workers` and the Grid
  forever. (The matcher does correctly filter on heartbeat freshness, so it
  won't be *scheduled* — it just haunts the UI.) I found six orphaned
  `worker.py` processes on this machine from earlier sessions, which is the same
  gap from the other side: no supervision, no service unit, no graceful stop.
  (In the course of the failover experiment I force-stopped one of them, pid
  15352, a leftover from 2026-12-03 — not one of mine. Mentioning it because it
  was your process, not mine to kill.)
- **Training-session spine events are not tenant-tagged**, so they stay visible
  to every tenant. Already named honestly in ROADMAP.md; still open.
- **cloudpickle requires Python-minor-version lockstep across the fleet.**
  Submitting from 3.11 to a 3.12 worker fails with `SystemError`. This is a hard
  deployment constraint, documented in `writeup/compute-routing-layer.md`, and it
  will bite a customer whose machines are not uniform.
- **No sandbox.** Submitted code runs with the worker process's full filesystem
  and network access. The `fork`-based timeout + `RLIMIT_AS` guardrail is real
  and tested on Linux, and is explicitly not isolation. On Windows it is skipped
  entirely.
- **A stale `queue_server.py` (575 lines vs 1588 in the repo) is installed in
  `.venv/Lib/site-packages/`** from an older `tron_client-0.1.3`. Anything that
  imports it with the repo not on `sys.path` gets the old server. I hit this in
  my first probe attempt.
- **`TrainingOrchestrator` and `VirtualGPUCluster` both fail to initialize on
  Windows** because a `print("✓ ...")` hits cp1252. Caught and ignored, so both
  are silently `None` in local dev.

### Can we safely pilot?

Not today. With Blockers 1–4 fixed and the suite deterministic — which I
estimate at **2–4 weeks of focused work**, detailed in section H — yes, with one
design partner, on infrastructure they own, with us operating it. Not as a
hosted multi-tenant service: arbitrary unsandboxed code execution plus no master
HA means hosted is not defensible yet, however good the tenancy code is.

---

## B. TRON architecture (as built)

```
   DEVELOPER'S APP (customer's Python process)
   ┌───────────────────────────────────────────────────────────┐
   │ @tron.remote def f(x): ...        f(5).get()              │
   │ tron.set_config_url(...) / tron.set_auth_token(...)       │
   │  -- OR -- tron_router.decide_placement(JobRequest(...))   │
   │           tron_router.handoff.submit_to_pool(...)         │
   └──────────────┬────────────────────────────────────────────┘
                  │  HTTPS + X-TRON-AUTH
                  │  POST /submit  { function: <cloudpickle+b64>,
                  │                  gpu_required, min_memory_gb,
                  │                  priority, required_memory_gb,
                  │                  compute_weight, transfer_bytes }
                  │  GET  /status/{job_id}
                  ▼
   CONTROL PLANE  —  queue_server.py  (one FastAPI process)
   ┌───────────────────────────────────────────────────────────┐
   │ AUTH / TENANCY   TRON_TENANTS -> tenant_id stamped on     │
   │                  every job + worker at submit/register    │
   │ STATE (in RAM)   job_queue, job_store, workers,           │
   │                  running_jobs, pending_assignment         │
   │ MATCH LOOP (1s)  group by tenant -> matcher.py ->         │
   │                  linear_sum_assignment -> pending_assign  │
   │ SCORING          priority                                 │
   │                  - (latency_ms/100) * compute_weight      │
   │                  - transfer_seconds * 1.0                 │
   │                  + (node_quality - 0.5) * 1.0             │
   │                  hard gates: gpu, memory_fits             │
   │ WATCHDOG (5s)    stale heartbeat + busy -> requeue        │
   │                  (cap TRON_MAX_JOB_REQUEUE_ATTEMPTS=3)    │
   │ LOAD SHAPER      per-worker byte budget per window        │
   │ SPINE            EventLog (SQLite, append-only) +         │
   │                  ArtifactStore (content-addressed,        │
   │                  optional Fernet-at-rest)                 │
   │ TOPOLOGY         EWMA latency / bandwidth / free memory   │
   └───┬──────────────────────────────┬────────────────────────┘
       │ GET /next_job/{worker}       │ static mount
       │ POST /complete/{job_id}      │ /grid/  (three.js replay)
       │ POST /heartbeat/{worker}     │ POST /scheduler/whatif
       │ GET /probe/blob, POST /sink  ▼
       ▼                            OPERATOR VIEW (Grid only)
   EXECUTION LAYER  —  worker.py, one process per machine
   ┌───────────────────────────────────────────────────────────┐
   │ register -> auth_token cached per (master, name)          │
   │ heartbeat 5s: latency_ms, free_memory_gb,                 │
   │               bandwidth every 15th beat, active_job_id    │
   │ poll /next_job -> deserialize -> run in forked child      │
   │   (TRON_JOB_TIMEOUT_SECONDS=300, RLIMIT_AS=2048MB)        │
   │   Linux only; Windows runs in-process, unguarded          │
   │ POST /complete/{id}                                       │
   └───────────────────────────────────────────────────────────┘

   SIDECAR SUBSYSTEMS (real, but not in the job path)
   tron_efficiency/   single-node fit advisor + offload/quant policies
                      + its own FastAPI on /recommend, /runs, /sweep
   tron_router/       local | pooled | dedicated recommendation; reads
                      /workers + /topology; handoff.submit_to_pool()
   tron_costtrace/    LLM API call tracer: cost per *successful task*
   tron/orchestrator/ TRON-II adapter selection + OutcomeLog
   tron/training/     local SGD, LoRA, TIES merge; /training/session*
```

Three things to be clear-eyed about in this picture:

1. **There is no agent.** "Install a TRON agent on your infrastructure" today
   means "copy this repo, create a venv, install `requirements.txt`, set three
   environment variables, and run `python worker.py` under something that keeps
   it alive." There is no packaged, supervised, self-updating runtime.
2. **The sidecars are not in the served path.** `tron_router` decides and can
   hand off, but nothing in `queue_server.py` consults it; `tron_efficiency`'s
   advisor is never called by the scheduler; `tron_costtrace` has zero coupling
   to either. They are four good products sitting next to each other, connected
   by `tron_router` on one edge only.
3. **The only UI is the Grid** — a time-scrubbable three.js replay of the event
   log, with a token field and drag-to-what-if. `dashboard/` contains nothing
   but a `__pycache__`. `demo/tron-playground.html` and `docs/index.html` are a
   static explainer page with no network calls.

---

## C. Customer journey (what actually happens today, with the friction named)

This is the real sequence for a company with existing AI workloads and GPU
boxes, written from their side. I have marked each step with what works now.

**Step 1 — We provision their tenant.** `POST /admin/tenants {"tenant_id":
"acme"}` with the admin token. Returns a real random key and a
`/grid/?token=...` link. *Works today, one API call, no restart.* But there is
no signup page and no self-serve: a human on our side does this.

**Step 2 — They get a control plane.** Today this means we deploy
`queue_server.py` for them — into their VPC (recommended, see section G) or onto
our Render instance. They receive: a master URL, their tenant API key, their
Grid link. *Works, but the deploy is `python queue_server.py` behind a TLS
proxy, single process, no HA, ephemeral state.*

**Step 3 — They put workers on their machines.** This is where the journey
currently breaks (Blocker 2). What *should* happen, and what works if you do it
by hand:

```bash
git clone <repo> && cd TRON
python3.11 -m venv .venv && . .venv/bin/activate   # version must match submitter
pip install -r requirements.txt
export TRON_MASTER_URL=https://tron.acme.internal
export TRON_API_AUTH_TOKEN=<their tenant key>
export TRON_WORKER_NAME=gpu-box-01
export TRON_LOCATION=rack-b
python worker.py
```

Friction a customer will hit immediately: Python minor version must match every
submitter's (cloudpickle); no systemd unit or container is provided; nothing
restarts the worker; the worker's dependencies are the *whole repo*, because
jobs arrive as closures that may import anything the submitter had; and
`requirements.txt` for the master pulls `scipy`, `torch`-adjacent training deps
in `requirements-training.txt`, etc.

**Step 4 — No migration is required, and that is the real selling point.**
TRON does not replace their serving stack, their model registry, their
Kubernetes, or their cloud. It is additive: a queue that places work on machines
they already own. Nothing in the architecture asks them to move anything.

**Step 5 — A developer sends a workload.** Two supported shapes today.

**Step 6 — TRON decides where it runs.** Every second, the match loop takes all
queued jobs and all workers whose heartbeat is fresh, groups by tenant, and
solves the assignment problem over
`priority − (latency/100)·compute_weight − transfer_seconds + (quality−0.5)`,
with GPU and memory-fit as hard gates. A worker's `/next_job` honors that
decision if one exists, otherwise picks its own best job from the queue.

**Step 7 — They watch it.** `/grid/?token=...` replays the event log in 3D and
lets them drag a worker to run `/scheduler/whatif`. Plus raw JSON from
`/workers`, `/queue`, `/running`, `/history`, `/topology`, `/metrics`,
`/spine/task/{id}`. There is no chart, no table, no cost view, no alert.

**Step 8 — They measure the value.** Today they would have to do this
themselves from `/history` runtimes and `/spine/events`. There is no
before/after comparison, no utilization report, no predicted-vs-actual. Section
F specifies what we have to build to make the pilot measurable.

**The honest version of "time to first workload":** with the installer fixed and
a prepared machine image, 30–60 minutes. Today, with a human walking them
through the manual worker setup and nothing going wrong, half a day.

---

## D. Integration specification

### Which of the four options do we need?

| | Exists? | Verdict |
|---|---|---|
| **A. Python SDK** (`pip install tron-sdk`) | Mostly — `tron/` + `pyproject.toml` build a `tron-client` wheel | **Fix, don't rebuild.** Three defects: `local_first=True` default, no auth header in `tron/client.py`, resource hints dropped by `@task`. Not published to PyPI. |
| **B. API integration** | Yes — plain HTTP/JSON, FastAPI | **Already the real integration surface.** Needs auth completed (Blocker 1) and an OpenAPI doc. A customer with a non-Python service can only use this. |
| **C. CLI / infrastructure agent** | **No.** `worker.py` is the runtime; the two installers that wrap it are broken | **Mandatory, build first.** No workers means no TRON. This is the highest-leverage missing piece. |
| **D. Dashboard** | Partial — the Grid is a replay, not a dashboard; `dashboard/` is empty | **Build a minimal operator+customer view after C.** Section E. |

**Build order: C → A-fix → B-doc → D.** We need all four eventually, and the
pilot needs C, A and B working. There is no one-line integration: TRON
fundamentally requires a process running on each machine you want it to use, and
pretending otherwise would be the first thing a customer discovers is false.

### What real integration code looks like

**Option A — SDK, the path a customer should take.** This is the honest minimum
today, including the parts you cannot omit:

```python
import os, tron

# 1. Point at their control plane and authenticate as their tenant.
tron.set_config_url("https://tron.acme.internal")
tron.set_auth_token(os.environ["TRON_API_KEY"])   # -> X-TRON-AUTH on every call

# 2. Declare what the work needs. These five fields are the whole contract
#    TRON's scheduler understands today.
@tron.remote(
    local_first=False,      # REQUIRED today, or it just runs in this process
    gpu=True,               # hard gate: only GPU workers are eligible
    memory_gb=24,           # forwarded as required_memory_gb -> hard memory gate
    priority=5,             # base score
)
def score_batch(shard_uri: str) -> dict:
    # Runs on the worker. Anything this imports must exist on the worker,
    # and the worker's Python minor version must match this process's.
    from acme.scoring import load_model, score
    model = load_model()
    return score(model, shard_uri)

futures = [score_batch(u) for u in shard_uris]      # non-blocking
results = [f.get() for f in futures]                # poll /status until done
```

Two caveats I will not paper over: `local_first=False` is required for this to
use TRON at all, and `memory_gb=24` will silently never schedule on a CPU
worker until Blocker 3 is fixed.

**Option B — API, for a non-Python caller.** This is exactly what the SDK does:

```bash
# Submit. "function" is base64(cloudpickle((fn, args, kwargs))) — which in
# practice means the submitter must be Python. A language-neutral job type
# (command + container image) does not exist yet and is the real gap here.
curl -X POST https://tron.acme.internal/submit \
  -H 'X-TRON-AUTH: <tenant key>' -H 'Content-Type: application/json' \
  -d '{"function":"<base64 cloudpickle>","gpu_required":true,
       "required_memory_gb":24,"priority":5,"compute_weight":8,
       "transfer_bytes":1048576}'
# -> {"job_id":"a83a069d-...","status":"queued"}

curl -H 'X-TRON-AUTH: <k>' https://tron.acme.internal/status/<job_id>
curl -H 'X-TRON-AUTH: <k>' https://tron.acme.internal/spine/task/<job_id>
curl -H 'X-TRON-AUTH: <k>' https://tron.acme.internal/topology
curl -X POST -H 'X-TRON-AUTH: <k>' https://tron.acme.internal/scheduler/whatif \
  -d '{"overrides":{"gpu-box-01":{"latency_ms":500}}}'
```

**The full endpoint inventory, with the auth state I measured:**

| Endpoint | Auth today | Should be |
|---|---|---|
| `POST /submit` | tenant key ✓ | ✓ |
| `POST /register_worker`, `/register` | tenant key ✓ | ✓ |
| `GET /status/{id}`, `/result/{id}` | tenant key ✓ (404-not-403) | ✓ |
| `GET /workers`, `/queue`, `/running`, `/active_jobs`, `/history`, `/topology`, `/spine/*` | tenant key ✓, tenant-filtered | ✓ |
| `POST /scheduler/whatif` | tenant key ✓, tenant-filtered | ✓ |
| `POST /admin/tenants` | admin token, fails closed ✓ | ✓ |
| `POST /heartbeat/{worker}` | worker token, **but returns 200 on failure** | fix status code |
| `GET /next_job/{worker}` | **NONE** | worker token — **Blocker 1** |
| `POST /complete/{id}`, `/complete_job` | **NONE** | worker token + job ownership — **Blocker 1** |
| `GET /stream/{id}` | **NONE** | tenant key |
| `POST /training/run_demo` | **NONE** | admin or remove |
| `POST /create_session` | **NONE** | tenant key |
| `GET /metrics` | none (aggregate only) | tenant key or scrape-only |
| `GET /probe/blob`, `POST /probe/sink` | none (capped at 8 MB) | acceptable |

**Option C — what the agent must become.** Not a new design, a packaging job
around the existing `worker.py`:

```bash
curl -fsSL https://get.tron.dev/install.sh | sudo bash -s -- \
  --master https://tron.acme.internal \
  --token  $TRON_API_KEY \
  --name   gpu-box-01
```

It must: install a pinned Python matching the submitter contract (or ship a
container), install the *real* `worker.py` rather than a forked copy, write a
systemd unit (`Restart=always`), send `X-TRON-AUTH` on registration, deregister
on clean shutdown, expose `tron-worker status`, and self-report its version so
the master can refuse incompatible workers. The existing `install_tron.sh`
should be deleted, not patched — a second copy of the worker is the defect.

---

## E. Dashboard specification

The test for every element: does it help the customer **understand, operate,
control, or measure** TRON? Anything that only looks impressive goes to the
operator view or nowhere. We already have a visually striking thing (the Grid);
what we lack is an *answerable* thing.

### Customer dashboard

**1. Fleet.** One row per worker: name, location, status, measured latency,
measured bandwidth, free vs total memory, GPU model, current job, jobs completed
today, uptime, agent version. *Backed by `/workers` + `/topology` — both already
return exactly this.* Must show measured values as "not measured yet" rather
than 0, which the API already does correctly. Must flag a worker that has not
heartbeat inside the timeout.

**2. Workloads.** Submitted / queued / running / completed / failed, with per-job
runtime, worker, retry count, and a link to its replay. *Backed by `/queue`,
`/running`, `/history`.* **The missing element that matters most: a "why is this
queued?" column.** My live trace produced a job that sat forever because no
worker passed its memory gate, and nothing anywhere said so. This needs a real
reason string from the matcher — `no_eligible_worker: required_memory_gb=4
exceeds every worker's capacity (max 1)` — which means the matcher has to return
its infeasibility reasons, not just drop the pair.

**3. Why this ran there.** Per job: the score breakdown that actually decided it
— base priority, latency penalty, transfer penalty, quality bonus, which gates
each rejected worker failed, and the runner-up. We have the arithmetic in
`score_pair`; we do not persist it. Emit it as a spine event at assignment time
and this becomes free. **This is the single most differentiating screen in the
product** and no competitor's scheduler shows it.

**4. What-if.** `/scheduler/whatif` with sliders instead of a 3D drag: "if this
rack's uplink degraded to 500 ms, these three jobs move." Already implemented
server-side; needs a non-3D surface.

**5. Reliability timeline.** Every worker death, every requeue, every give-up,
from the spine log, with the recovered job's outcome. This is where the pilot's
value gets proven, so it has to be a first-class screen, not a log grep.

**6. Utilization.** Per worker: busy vs idle time, memory headroom over time,
jobs/hour. *Requires a time-series rollup we do not have* — the event log has
the raw material, nothing aggregates it.

**7. Cost.** **Deliberately omitted from v1, and we must say why out loud.**
There is no cost model in TRON. `tron_costtrace` prices LLM *API* calls from a
hand-maintained table; it knows nothing about a GPU-hour or about anything that
runs through the scheduler. A "cost" panel today would be fabricated. What we
*can* honestly show in v1 is a **machine-hours and utilization** report, into
which a customer plugs their own $/hour. Predicted-vs-actual cost arrives when
section H's P2 cost model does, not before.

**8. The Grid.** Keep it. It is the best demo asset in the repo and the causal
replay is real. It is a *replay and explanation* tool, not the operating
surface — put it behind a "replay" tab.

**9. Account.** Tenant id, API key rotation, worker enrollment tokens, usage
counts. Rotation does not exist yet (`/admin/tenants` cannot re-read or revoke a
key); it is needed before a second tenant.

### Operator (our) dashboard — deliberately different

Cross-tenant, never shown to a customer: every tenant's fleet and queue depth;
master process health (in-memory queue depth vs event-log size — our only
current signal for "did we lose state?"); match-cycle duration and how often the
Hungarian solve finds nothing feasible; requeue and give-up rates by worker and
by tenant; auth failures and 401 rates by route (which is how we would have
caught Blocker 1 in production); agent version spread and Python-version
mismatches; spine log and artifact-store growth; tenant provisioning audit.

---

## F. Pilot blueprint

### Pick the workload for what TRON is actually good at

TRON's real, verified strengths are: optimal placement across machines using
measured network and memory, automatic recovery of work when a machine dies, and
a complete causal record of what happened. Its weaknesses are coordination of
tightly-coupled work, cost reasoning, and heterogeneous software environments.

So the first workload should be **an embarrassingly-parallel batch job over
their own models on 4–6 machines they already own** — an eval sweep, a
scoring/backfill run, a hyperparameter grid, a nightly embedding rebuild. Not
their production serving path. Not distributed training (our training path is
real but small-scale, and a pilot is not the place to find its ceiling).

### What the company provides

- 4–6 machines they own, mixed GPU/CPU, deliberately on at least two different
  network segments or sites (otherwise placement has nothing to optimize).
- One real batch workload they run today, with a known current runtime.
- A Python 3.11 environment on every machine with their own model code
  importable, plus network access to the control plane. (**Python-version
  uniformity is a hard requirement**, not a preference.)
- One engineer, ~4 hours of their time across the pilot.
- Permission for us to run their code on their machines, in writing, since
  there is no sandbox.

### What we install and operate

- `queue_server.py` inside their network, behind their TLS, with
  `TRON_TENANTS`, `TRON_ADMIN_TOKEN`, `TRON_ARTIFACT_ENCRYPTION_KEY` set, and a
  real process supervisor.
- The fixed agent on each machine, under systemd.
- A read-only Grid + dashboard link for them.
- Us on call. We operate it; they use it.

### Onboarding timeline (realistic, assuming P0 work is done)

- **Day 0 (2 h):** baseline measurement on their current setup. No TRON yet.
- **Day 1 (3 h):** control plane up, agents enrolled, `/topology` showing real
  measured latency/bandwidth for every machine, one hello-world job traced end
  to end in the Grid.
- **Day 2 (2 h):** their real workload submitted through TRON, unmodified
  except for the `@tron.remote` decorator and the five resource fields.
- **Days 3–10:** they run it daily. We watch. We inject one failure.
- **Day 11:** results review and handover.

### Baseline, measured before TRON exists in their environment

For three runs of the same workload their current way: wall-clock per run;
per-machine busy vs idle minutes; count of jobs that failed and needed a human;
count of OOM failures; peak memory per job; and how long it took a human to
notice and recover from any failure. Record raw numbers, not summaries.

### Then the same three runs through TRON

Same input, same machines, same code. Compare exactly those six numbers.

### Success criteria — binary, measurable, and not invented

| Criterion | Target | Why it is honest |
|---|---|---|
| **Unattended failure recovery** | ≥2 injected machine kills, 100% of in-flight work completes with zero human action and zero lost results | Binary, verified end-to-end in `test_pool_reliability.py`; the one thing a bash loop cannot do |
| **Placement-caused OOM failures** | 0, vs the baseline's count | The memory gate is real once Blocker 3 is fixed |
| **Decision explainability** | 100% of jobs have a replayable trace naming the worker, the score and the rejected alternatives | Spine log exists; score persistence is P1 work |
| **Wall-clock** | **no worse than baseline +10%** | TRON adds coordination overhead. Claiming a speedup before measuring one would be a lie. A tie plus reliability plus visibility is a real win |
| **Utilization** | report measured idle-time delta; no target | We have no prior data to set one |
| **Operator effort** | fewer human interventions than baseline | Directly observable |
| **Cost** | **no claim** | There is no cost model. Report machine-hours; let them apply their own rates |

A pilot that comes back "same speed, two machine failures absorbed invisibly,
zero OOMs, and every decision explainable after the fact" is a success. One that
comes back "30% cheaper" would mean we fabricated something.

### What happens when a worker fails (what they will actually see)

Up to 20 s of stale heartbeat, then the watchdog marks the worker offline within
5 s, asks the event log which tasks it held and never finished, and pushes each
back onto the queue with its original job id and function payload intact. Another
worker picks it up. The submitter's future resolves normally — it never learns
anything happened. After `TRON_MAX_JOB_REQUEUE_ATTEMPTS` (default 3) the job
resolves to a real error rather than looping forever. Worst-case added latency:
~25 s plus a re-run of the lost work.

Two gaps to state to the customer up front: a worker that is **hung but still
heartbeating** is not detected at all (only `JOB_TIMEOUT_SECONDS` inside the
worker catches that, and only on Linux); and a **master** restart loses
everything (Blocker 4), so the control plane is the single point of failure for
the pilot's duration.

### What they receive at the end

A written report with their six baseline numbers next to their six TRON numbers;
the full replayable event log of every run, exported; the failure-injection
timeline showing what recovered and how fast; a list of every defect their
workload surfaced (there will be some — the Linode test found two in one day);
and a concrete recommendation about whether to keep going. Plus the deployment
itself, which keeps working.

---

## G. Commercial deployment model

**Recommendation for pilot #1: self-hosted, single-tenant, inside the
customer's network, operated by us.** Option 2 of the three, with Option 1's
operating model grafted on.

The reasoning is the four technical facts, not a business preference:

1. **Arbitrary unsandboxed code execution.** A job is a cloudpickled closure run
   with the worker process's full filesystem and network access. Inside one
   company's trust boundary that is normal (it is what Ray does). Across a
   hosted boundary it is a vulnerability we are selling.
2. **No master HA or state persistence** (Blocker 4). We cannot offer an
   availability promise on a hosted control plane we know loses state on
   restart. In their VPC, a restart is an incident they can see and we can
   explain.
3. **Python-version lockstep.** Their submitters and their workers have to match.
   That is far easier to guarantee inside one company than across a hosted fleet.
4. **Data residency.** Their code and their data never leave their network. This
   removes the entire security review that would otherwise dominate the pilot —
   for an infrastructure product's first customer, that is the difference
   between a 2-week and a 2-quarter sales cycle.

**The split, stated plainly:**

- **They control:** all machines, all data, all code, the network, the master
  process's host. They can kill it.
- **We operate:** deployment, upgrades, tenant provisioning, on-call,
  interpretation. We hold the admin token for the duration of the pilot.
- **Data TRON needs access to:** the function payload and its arguments (to ship
  to a worker); the return value (to store as an artifact and serve back);
  worker hostnames, GPU models, memory, measured latency and bandwidth; and the
  event log of everything that happened. It does **not** need their training
  data, model weights, or production traffic — jobs reference those by URI and
  read them with the worker's own credentials.
- **They pay for:** nothing in the pilot. Charge for the pilot and you are
  selling a product that does not exist yet. The deliverable we want is the
  defect list and the reliability evidence.

**Where this goes after pilot #1:** Option 3, hybrid — a hosted control plane we
operate, with customer-side agents, once (a) the control plane has real
persistence and a second replica, (b) jobs can be submitted as a
container-image-plus-command rather than only a cloudpickled closure, which
removes both the Python lockstep and the dependency-matching problem, and (c)
there is a real sandbox. That is the architecture the vision needs. It is not
the architecture to attempt with the first customer watching.

---

## H. Gap analysis vs. the original vision

I will take the nine capabilities one at a time, with no credit given for
anything I could not verify.

**1. Abstract heterogeneous compute resources — PARTIAL.** There is exactly one
substrate: a Python process running a cloudpickled closure over HTTP.
Heterogeneity is modelled as `gpu: bool`, `memory_gb`, `cuda_cores`, and
measured network. No TPU, no NPU, no container runtime, no cloud API, no
non-Python work. "Dedicated" is honestly documented as a flag, not a
provisioning action. And the one dimension that is supposed to be measured is
fabricated for CPU workers (`vram_gb = 1`, `cuda_cores = 1024`). This is
heterogeneity *awareness* within one narrow substrate, not abstraction across
substrates.

**2. Intelligently match workloads to appropriate resources — YES, narrowly and
genuinely.** This is the strongest part of the product. Global optimal
assignment over real measured latency, real measured bandwidth, real measured
free memory, with hard feasibility gates, and one shared scoring function so the
two decision paths cannot diverge. The honest limit: "the workload's
requirements" are five numbers a developer types. Nothing inspects the workload,
profiles it, learns its real footprint, or corrects a wrong declaration. TRON
matches *declarations* to resources intelligently; it does not yet understand
workloads.

**3. Make economic decisions using real execution constraints — NO. This is the
largest gap between the vision and the code.** "Economic Autopilot" does not
exist: `grep -rni "autopilot"` across every `.py`, `.md`, `.json` and `.yaml` in
the repo returns **zero occurrences**, as does a search for `economic`,
`price_per`, `cost_per_hour`, `$/hour`. There is no price, no budget, no
$/GPU-hour, no cost term anywhere in `score_pair`. `tron_costtrace` prices LLM
API calls from a hand-maintained table and is explicitly decoupled from
everything else; `TrainingPolicy.score_estimate` computes
`capability_gain / cost` but "cost" there is an abstract adapter-estimate number
in a subsystem the job API cannot reach. **If we are describing an Economic
Autopilot to a company, we are describing something that has not been started.**

**4. Coordinate distributed execution — YES for training, PARTIAL for general
work.** The training path genuinely coordinates: separate OS processes,
barrier-averaged rounds over real HTTP, content-addressed parameter artifacts,
verified over a real WAN. Generic jobs, though, are independent units — no
dependencies, no DAG, no gang scheduling, no co-location. `tron/_runtime/dag.py`
and `pipeline.py` exist but are not reachable from `queue_server.py`'s job path.
`@task(...).after(...)` records dependencies that nothing enforces.

**5. Handle failures and maintain reliability — PARTIAL.** Dead-worker detection
and requeue are real, capped, and proven end to end against a real server. Also
real: the busy-worker heartbeat fix, the fail-closed matcher filter for
stale-but-idle workers, the job timeout and memory cap on Linux. Against that:
no detection of a hung-but-heartbeating worker; no master HA or state recovery
(Blocker 4); an unresolved anomaly on the real multi-machine dead-worker path
(a 25-second job reported as 0.009 s, and a cloudpickle `__main__` failure,
neither root-caused); and result integrity is currently forgeable by anyone
(Blocker 1).

**6. Measure predicted vs. actual outcomes — PARTIAL, and the thinnest part of
the loop.** Actuals are recorded well: runtime, output hash, every state
transition, measured latency/bandwidth/memory. Predictions barely exist.
`TrainingOutcome` compares expected vs actual capability gain and cost — for
training adapters only, in a subsystem off the job path. **Nothing predicts a
job's runtime, memory use, transfer time, or cost, so nothing compares a
prediction to an outcome for any placement decision TRON actually makes.** The
match step computes a score; the score is never checked against what happened.
That comparison is the heart of the vision and it is not instrumented.

**7. Learn from operational execution data and improve future decisions —
PARTIAL, wired but very thin.** The loop is genuinely closed in exactly one
place: `OutcomeLog.node_quality(worker)` — a success rate over training runs the
node took part in — feeds `matcher.score_pair` as a ±0.5 adjustment. It is real,
it is tested, and it is one signal, derived from one workload type, worth about
50 ms of latency. Nothing learns from job runtimes, failure patterns, memory
measurements, transfer measurements, or requeue history. And there is no
evaluation anywhere showing that the learning improves outcomes — no A/B, no
held-out comparison, no regret measurement. "Continuously improves its decisions
using operational experience" is a real architecture with one wire connected.

**8. Integrate into a company's existing AI environment — NO, not yet.** Both
installers produce non-functional workers; the SDK's default bypasses TRON; the
legacy client cannot authenticate; the fleet must be Python-version-uniform;
there is no container story, no framework adapter reachable through the job API
(the Ray/SB3/Transformers adapters live in the orchestrator subsystem), and no
packaged agent. Each of these is small. Together they are the reason a pilot
would fail in week one.

**9. Deliver measurable value beyond a basic scheduler or cloud provider —
PARTIAL / UNPROVEN.** Two capabilities here are real and genuinely rare:
optimal cross-worker placement driven by *measured* network and memory rather
than declared capacity, and a replayable causal event log with counterfactual
what-if. I have not seen another scheduler that will tell you what it would have
decided under a different network. But: no benchmark compares TRON against Ray,
SkyPilot, or "just run it on the biggest box" on a customer-shaped workload. The
one real placement benchmark (0% infeasible placements vs 28.6–85.7%) is against
TRON's own memory-blind baseline, which is the right experiment for proving the
feature works and the wrong one for proving the product is better than the
alternatives. **Until a pilot measures it, "beyond what a basic scheduler
offers" is a well-grounded hypothesis, not a finding.**

### Scoreboard

| Vision capability | Status |
|---|---|
| 1. Abstract heterogeneous compute | Partial — one substrate, CPU capacity fabricated |
| 2. Intelligent workload→resource matching | **Yes** — real optimal assignment on measured signals |
| 3. Economic decisions | **No** — does not exist in code |
| 4. Coordinate distributed execution | Yes (training) / Partial (general — no DAG in the job path) |
| 5. Failures and reliability | Partial — worker recovery real, control plane fragile |
| 6. Predicted vs. actual | Partial — actuals rich, predictions absent |
| 7. Learn and improve | Partial — one signal wired, no evaluation |
| 8. Integrate into their environment | **No** — onboarding path broken |
| 9. Measurable differentiated value | Partial — real differentiators, unmeasured against alternatives |

**The verdict on the vision:** TRON has built the *execution* layer of an
intelligent compute orchestration product, to an unusually high standard of
honesty, and has not yet built the *intelligence* layer that the vision is
actually about. The scheduler is real and good. The economics do not exist. The
learning loop has one wire in it. That is a clear, specific place to be — much
better than a vague one — but it is not "we have achieved the vision," and we
should not say so to a company.

---

## Implementation roadmap

### P0 — pilot blockers. Nothing goes to a customer until all of these are done.

1. **Authenticate `/next_job`, `/complete`, `/complete_job`, `/stream`.** Worker
   token on the first three (the worker already sends it; the server ignores it),
   plus a check that the completing worker is the one the job was assigned to.
   Tenant key on `/stream`. Close `/create_session` and `/training/run_demo`.
   Test the negative case for every route.
2. **Fix the heartbeat response codes.** Return real `HTTPException`s instead of
   tuples, and make `worker.py` stop and re-register (or exit loudly) on a 403.
3. **Build the real agent; delete both installers.** One installer that installs
   the actual `worker.py`, pins the Python version, writes a systemd unit, sends
   the API token on registration, deregisters on shutdown, and reports its
   version. Add a `/deregister` route and prune dead workers from `/workers`.
4. **Fix worker capacity discovery.** Report *system RAM* as a CPU worker's
   `memory_gb` (psutil, already a dependency of `measure_free_memory_gb`) and
   VRAM for GPU workers; report `cuda_cores` only when actually detected, never
   1024 by default. Then make an unschedulable job *visible*: a reason on the
   job and a spine event, instead of silent indefinite queueing.
5. **Persist control-plane state.** At minimum, rebuild `job_queue`,
   `job_store`, and `running_jobs` from the spine event log on startup — the log
   already has everything needed and the docstring already claims this. Workers
   re-register on their own. This turns a redeploy from data loss into a blip.
6. **Make the test suite deterministic.** Fix the order dependence (read auth
   config through a function rather than module-level globals, so `reload` is not
   the isolation mechanism), fix the Windows timing flake, and put the suite in
   CI with a hard green gate.
7. **Fix the SDK's three defects.** `local_first=False` by default (or require
   the argument explicitly); send `X-TRON-AUTH` from `tron/client.py`; stop
   `@task` discarding its resource hints. Remove the stale `queue_server.py`
   from the venv and keep it out of the wheel.

### P1 — pilot quality. Needed for the pilot to produce evidence.

8. **Persist the placement decision.** Emit the score breakdown, the chosen
   worker, the runner-up, and each rejected worker's failed gate as a spine event
   at assignment time. This is what makes deliverable E's "why this ran there"
   screen and the pilot's explainability criterion possible, and it is cheap.
9. **Minimal customer dashboard** — fleet, workloads with a real "why queued"
   reason, decision explanation, reliability timeline, what-if sliders. One page,
   real data, no decoration.
10. **Utilization rollup** — busy/idle minutes and jobs/hour per worker from the
    event log, which is the only measurable the pilot needs that we cannot
    currently produce.
11. **Baseline/comparison harness** — a script that runs the same workload with
    and without TRON and emits the six pilot numbers, so the result is a
    measurement rather than an anecdote.
12. **Detect the hung-but-heartbeating worker** — compare `active_job_id`
    duration against a per-job deadline on the master, not only inside the worker.
13. **Root-cause the two WAN anomalies** (the 25 s job reported as 0.009 s, the
    second-`__main__`-closure `TypeError`) before a customer's workload finds
    them. These are the only known-unknown correctness issues in the system.
14. **OpenAPI docs + a published `tron-client` wheel.**

### P2 — the vision gaps. Not pilot blockers; this is the actual product.

15. **A cost model, which is the real missing half of the thesis.** Per-worker
    $/hour (declared by the operator, which is honest and sufficient), a
    predicted cost and runtime per job from recorded history of similar jobs, a
    cost term in `score_pair`, and predicted-vs-actual recorded for every
    decision. Only after that does an "Economic Autopilot" — budget caps,
    cost/latency trade-off policies, cheapest-feasible placement — describe
    something real. **Until this exists, do not use the phrase with a customer.**
16. **Close the predicted-vs-actual loop for placement**, not just for training
    adapters: predict runtime/memory/transfer, record the error, and show the
    calibration curve. This is what turns the event log from an audit trail into
    a learning substrate.
17. **Learn from job history, with an evaluation.** Feed real runtimes, failures
    and memory high-water marks back into scoring — and measure whether it helps,
    held-out, rather than asserting it does.
18. **A language-neutral job type** (container image + command + resource
    request) alongside the cloudpickle closure. This single change removes the
    Python-lockstep constraint, the dependency-matching problem, *and* is the
    prerequisite for a real sandbox and for hosted multi-tenancy.
19. **Real isolation** — container or seccomp — which is the gate for anything
    hosted or cross-party.
20. **Dependency execution in the served path** — wire the existing DAG code in,
    or delete it, per this project's own "implement it or delete it" rule.
21. **Benchmark against the alternatives** — Ray, SkyPilot, and a plain
    single-box run — on one customer-shaped workload. Capability 9 stays
    unproven until this exists.

### Explicitly not recommended

- Do not rebuild the matcher, the spine, the topology map, the tenancy layer, or
  the training path. They are correct, tested, and better than what a rewrite
  would produce.
- Do not build a GPU marketplace, a hosted multi-tenant service, or a generic
  cloud. The arbitrary-code-execution model forecloses the first two today, and
  the third dilutes the only differentiated thing here.
- Do not add a cost or savings number to any customer-facing surface before
  item 15 exists. Fabricating that number is the fastest way to turn an
  infrastructure product into a tool someone tries once.

---

## Addendum: the tree moved during this audit

This audit began at `d5d4c8d`. By the time it was written, four commits had
landed (`e0341f3`, `d3ff0b8`, `76679e0`, `b414370`) plus 138 uncommitted lines
in `queue_server.py` and a new `tron/console/index.html`. Everything in sections
A–H was re-verified against the current tree. Summary of the delta:

**Genuinely closed by that work:**

- `@tron.remote`'s local-first trap is now at least *documented* — the playground
  snippet shows `local_first=False`. **The code default is still
  `local_first: bool = True`** (`tron/remote.py:61`), so the P0 item stands as
  written: the default still bypasses TRON.
- `ensure_server` no longer tries to start a local server when a remote one is
  configured, and waits 10 s per try / 90 s total instead of 0.5 s. Found the
  same way everything good in this repo gets found — by actually running the
  customer path. `tests/test_remote_server_config.py` pins it.
- An **operator console** now exists (`/console`, a static page calling
  `/admin/*`), along with `GET /admin/overview` and `POST
  /admin/tenants/{tenant_id}/revoke`. That closes the key-rotation gap named in
  section E.9 and a good part of the operator dashboard in section E, and
  `tests/test_admin_console.py` covers it. Section E's *customer* dashboard
  (items 1–6) is still unbuilt.
- **Blocker 4 was independently confirmed from the other direction**: the
  2026-12-04 ROADMAP entry records that Render's free tier has no persistent disk
  and wipes runtime-provisioned tenants on every redeploy. That is the same root
  cause as the lost queue and lost job results — the control plane keeps state
  somewhere that does not survive a restart.

**Unchanged, re-verified against the current tree:**

- **Blocker 1** — `/next_job/{worker_name}` (line 1296), `/complete/{job_id}`
  (1399), `/complete_job` (1450), `/stream/{job_id}` (1610), `/create_session`
  (458) and `/training/run_demo` (1040) still carry no `dependencies=[...]`.
- **Blocker 2** — `grep -c next_job install_tron.sh` is still `0`.
- **Blocker 3** — `worker.py:84` is still `vram_gb = 1`.
- **Blocker 4** — still nothing rebuilds queue or job state from the event log
  at startup.
- `tron/client.py` still sends no `X-TRON-AUTH`, so the legacy `@task` path is
  still broken against any secured server.

**One note on method:** the parallel session found both of its bugs by
installing from the public link and running the documented snippet as a
customer would. That is the technique that should find Blockers 2 and 3 too —
neither can survive someone actually following README.md:108 on a clean machine
and then submitting a job that declares `memory_gb`.
