"""TRON queue server: worker registration, job scheduling, and the Phase 1
execution spine (content-addressed artifacts + replayable event log).

This file used to also carry a billing/royalty/customer-account layer for a
compute-rental marketplace. That's been cut — see ARCHITECTURE.md for why.
What's left is the actual product: get work onto heterogeneous nodes
reliably, and record everything that happens in a form that can be replayed
(for recovery, for debugging, eventually for the 3D Grid).
"""
from __future__ import annotations

try:
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    _USE_FASTAPI = True
except Exception as import_error:
    # FastAPI or Uvicorn failed to import — provide a minimal fallback HTTP server
    # so the SDK's auto-discovery still has something to talk to.
    _USE_FASTAPI = False
    import traceback
    print(f"[TRON STARTUP] FastAPI import failed: {import_error}")
    traceback.print_exc()
    import http.server
    import socketserver

import hmac
import json
import os
import re
import secrets
import time
import uuid
import threading
from pathlib import Path
import asyncio
from collections import defaultdict

# =========================
# ENGINE IMPORTS
# =========================
# Of the original tron_runtime grab-bag, only these three are actually
# used: SessionManager backs /create_session, SwarmManager's scale signal
# and LoadShaper feed /next_job, StreamEngine backs /stream. The other
# eight modules (routing/predictor/auto_scaler/resurrection/memory_mesh/
# simulation/pricing/market engines) were instantiated but never called —
# decoration, not behavior — and have been removed along with their
# imports. GlobalDecisionBrain is no longer one of the stubs: Phase 2
# rewrote it to score placement from measured topology (see
# tron/spine/topology.py) instead of returning the job's priority
# unchanged.

from tron_runtime.session_manager import SessionManager
from tron_runtime.swarm_manager import SwarmManager
from tron_runtime.stream_engine import StreamEngine
from tron_runtime.load_shaper import LoadShaper
from tron_runtime.global_brain import GlobalDecisionBrain

# =========================
# EXECUTION SPINE (Phase 1 + Phase 2)
# =========================
from tron.spine import (
    ArtifactStore,
    CalibrationLog,
    CalibrationRecord,
    EventLog,
    RateCard,
    RuntimeHistory,
    Task,
    TaskStatus,
    TopologyMap,
    best_fit,
    compute_worker_utilization,
    content_hash,
    infeasibility_reason,
    is_shrinkable,
    match_jobs_to_workers,
    match_jobs_to_workers_with_detail,
    precision_ladder,
    sanitize_memory_by_dtype,
    sanitize_str_list,
)
from tron.spine.cost import DEFAULT_COST_PENALTY_WEIGHT

# Phase 3 -> Phase 1 wiring: lets /training/run_demo record a real
# training run into this server's own spine log, so /grid/ can render it.
from tron.training.data import make_classification_dataset, make_non_iid_shards, train_test_split
from tron.training.model import TinyMLP
from tron.training.spine_integration import run_local_sgd_with_spine

# Phase 3 over a real wire: shards as separate processes that POST their
# parameter vectors to the master, which barrier-averages and serves the
# merge back. Same math as spine_integration, different transport — see
# tron/training/distributed/.
from tron.training.distributed import TrainingSessionRegistry

# TRON-II outcome tracking: score each finished training run by capability
# gained per unit of compute spent, so tron/orchestrator/outcomes.py has a
# real workload feeding it (it previously had none — see ROADMAP.md).
try:
    from tron.orchestrator.outcomes import OutcomeLog
    HAS_OUTCOMES = True
except Exception:
    HAS_OUTCOMES = False

# =========================
# ORCHESTRATOR & GPU IMPORTS
# =========================
try:
    from tron.orchestrator import TrainingOrchestrator, TrainingConfig
    HAS_ORCHESTRATOR = True
except ImportError:
    HAS_ORCHESTRATOR = False

try:
    from tron.gpu import VirtualGPUCluster
    HAS_VGPU = True
except ImportError:
    HAS_VGPU = False

# =========================
# APP
# =========================

class _FallbackApp:
    def add_middleware(self, *args, **kwargs):
        return None

    def get(self, *args, **kwargs):
        return self._noop

    def post(self, *args, **kwargs):
        return self._noop

    def _noop(self, func):
        return func

app = FastAPI() if _USE_FASTAPI else _FallbackApp()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Phase 4: the 3D Grid — a passive, time-scrubbable replay of the
# execution spine's event log, served at /grid. It's a static page that
# fetches /workers and /spine/events itself; see tron/grid/index.html.
if _USE_FASTAPI:
    _grid_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tron", "grid")
    if os.path.isdir(_grid_dir):
        app.mount("/grid", StaticFiles(directory=_grid_dir, html=True), name="grid")
    # Operator console: create pilots, watch every tenant, revoke. It's a
    # static page that calls /admin/* with the admin token the operator
    # types in; the page itself holds no secrets.
    _console_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tron", "console")
    if os.path.isdir(_console_dir):
        app.mount("/console", StaticFiles(directory=_console_dir, html=True), name="console")
    # Customer dashboard (product-readiness audit, section E): fleet,
    # workloads with a real "why is this queued?" reason, the placement
    # decision behind each job, and the reliability timeline -- the
    # "answerable" screens the audit found missing, backed entirely by
    # endpoints that already existed (/workers, /topology, /queue,
    # /running, /history, /spine/*). It's a static page that calls those
    # itself with the API key the operator types in, same pattern as the
    # console.
    _dashboard_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tron", "dashboard")
    if os.path.isdir(_dashboard_dir):
        app.mount("/dashboard", StaticFiles(directory=_dashboard_dir, html=True), name="dashboard")

# =========================
# STATE INIT
# =========================

sessions = SessionManager()

swarm = SwarmManager()
stream_engine = StreamEngine()
load_shaper = LoadShaper()

# Execution spine: one process-wide event log, artifact store, and
# topology map (measured worker latency, feeding placement decisions).
# TRON_SPINE_DIR lets tests (and operators who want spine data somewhere
# other than the cwd) point this at an isolated directory — without it,
# reloading this module (as the test suite's importlib.reload does to
# reset in-memory state between tests) does NOT reset the on-disk event
# log or artifact store, since EventLog/ArtifactStore open and continue
# an existing file rather than truncate it. That's correct behavior for
# a real server restart (the whole point of a durable log is surviving
# one) — it's specifically a test-isolation footgun otherwise.
_SPINE_DIR = Path(os.environ.get("TRON_SPINE_DIR", ".tron_spine"))
event_log = EventLog(path=_SPINE_DIR / "log.db")
# TRON_ARTIFACT_ENCRYPTION_KEY (a Fernet key — see store.py's docstring for
# why this exists and what it does and doesn't protect) encrypts every
# artifact at rest: training vectors, adapter states, shard data. Unset
# means plaintext on disk, same as before this existed.
artifact_store = ArtifactStore(
    root=_SPINE_DIR / "artifacts",
    encryption_key=os.environ.get("TRON_ARTIFACT_ENCRYPTION_KEY") or None,
)
topology = TopologyMap()

# Registry of over-the-wire distributed training sessions (Phase 3 wire
# path). Backed by the same event_log / artifact_store as everything else,
# so a distributed run's Tasks land in the same spine the Grid replays.
training_sessions = TrainingSessionRegistry()

# Auth for the /training/session* wire path. A real WAN run against this
# server (see writeup/distributed-training.md) surfaced that this whole
# path had zero access control: anyone who found the master's URL could
# create sessions (including LoRA ones, which load a real base model —
# a resource-exhaustion vector) or submit fabricated "trained" data as
# any shard, silently poisoning the merge. TRON_TRAINING_AUTH_TOKEN, if
# set, makes every one of those endpoints require a matching X-TRON-AUTH
# header — set via shard_worker.py's --auth-token / RequestsTransport's
# auth_token. Unset (the local-dev/test default) means no check at all,
# so existing tests and the loopback example are unaffected.


def _training_auth_token():
    """Read live, not captured at import — see _active_tenant_keys."""
    return os.environ.get("TRON_TRAINING_AUTH_TOKEN") or None

# Auth for the core job API: /submit (ships arbitrary cloudpickle code to
# run on a worker) and /register_worker|/register (admits a new worker
# into the pool, which then receives jobs). Both had zero access control
# until this — anyone who found the master's URL could submit code for
# this project's own workers to execute, or register a fake/malicious
# worker to start receiving real jobs. This is a separate token/scope
# from TRON_TRAINING_AUTH_TOKEN (the distributed-training wire path) —
# a deployment may want one without the other, e.g. a trusted-internal
# training pool that still wants to lock down who can submit ad-hoc
# @tron.remote jobs.


def _api_auth_token():
    """Read live, not captured at import — see _active_tenant_keys."""
    return os.environ.get("TRON_API_AUTH_TOKEN") or None

# Multi-tenant identity: TRON_TENANTS ("key1:acme,key2:other_co") lets
# several real customers share one TRON deployment while keeping their
# jobs, workers and results from crossing into each other's hands. Each
# entry's key both authenticates (the same role TRON_API_AUTH_TOKEN
# already played) and names the caller's tenant_id. The two forms are
# mutually exclusive on purpose, not layered: when TRON_TENANTS is set
# it is the whole access list for these routes and TRON_API_AUTH_TOKEN
# is ignored for them — running both at once would silently create a
# second, un-isolated caller (anyone with the flat token, tagged with no
# tenant_id of their own) that the tenant boundary below doesn't cover.
# Unset entirely (the local-dev/test default): every caller resolves to
# DEFAULT_TENANT_ID, which is this server's original single-tenant
# behavior, byte-for-byte unchanged.
DEFAULT_TENANT_ID = "default"

# Tenants provisioned at runtime via POST /admin/tenants (see that route)
# persist here so a new tenant survives a server restart without anyone
# having to hand-edit TRON_TENANTS and redeploy. TRON_TENANTS itself
# stays a valid way to seed tenants too (e.g. for a fixed deployment
# with no need for the admin endpoint) — both are merged into the same
# in-memory TENANT_KEYS dict below, which every auth/lookup function in
# this file reads directly, so a runtime-provisioned tenant is live
# immediately, no restart required.
_TENANTS_FILE = _SPINE_DIR / "tenants.json"
_TENANT_META_FILE = _SPINE_DIR / "tenant_meta.json"


def _env_tenant_keys() -> dict:
    keys: dict = {}
    for _pair in (os.environ.get("TRON_TENANTS") or "").split(","):
        _pair = _pair.strip()
        if not _pair:
            continue
        _key, _, _tenant_id = _pair.partition(":")
        if _key and _tenant_id:
            keys[_key] = _tenant_id
    return keys


def _read_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass  # corrupt/unreadable -- treat as empty
    return {}


# Tenants created at runtime through POST /admin/tenants, plus whatever
# a previous process persisted. TRON_TENANTS is deliberately NOT folded
# in here: it is re-read from the environment on every request by
# _active_tenant_keys below. Capturing it at import was what made
# importlib.reload the test suite's isolation mechanism, and therefore
# made the suite order-dependent -- a token still in os.environ when a
# later test reloaded this module silently put that test's server behind
# auth. See writeup/product-readiness-audit.md.
TENANT_KEYS: dict = _read_json(_TENANTS_FILE)
# Display name and creation time per tenant_id, for the admin console.
TENANT_META: dict = _read_json(_TENANT_META_FILE)

# =========================
# COST MODEL (see tron/spine/cost.py)
# =========================
# What a machine costs per hour is DECLARED by the operator, never
# measured, discovered or inferred from a cloud API — and an undeclared
# machine's rate stays None rather than 0, so unknown cost never reads as
# free. TRON_WORKER_RATES ("gpu-box-01:1.20,cpu-box:0.05") is read live
# from the environment on every lookup, the same way TRON_TENANTS is and
# for the same reason (see _active_tenant_keys); rates set at runtime
# through POST /admin/worker_rates are kept in WORKER_RATES and persisted
# next to the spine so they survive a restart.
_RATES_FILE = _SPINE_DIR / "worker_rates.json"


def _env_worker_rates() -> dict:
    """$/hour per worker from TRON_WORKER_RATES. A malformed entry is
    skipped rather than guessed at — a mis-parsed rate would silently
    misprice real placement decisions, which is worse than not having
    one."""
    rates: dict = {}
    for pair in (os.environ.get("TRON_WORKER_RATES") or "").split(","):
        pair = pair.strip()
        if not pair:
            continue
        name, _, raw_rate = pair.rpartition(":")
        if not name:
            continue
        try:
            rate = float(raw_rate)
        except ValueError:
            continue
        if rate >= 0:
            rates[name] = rate
    return rates


WORKER_RATES: dict = {k: float(v) for k, v in _read_json(_RATES_FILE).items()}


def _persist_worker_rates() -> None:
    """Caller must already hold `lock`. Only runtime-set rates are written;
    TRON_WORKER_RATES is re-read from the environment on every lookup, so
    writing those here too would let a rate removed from the variable come
    back from this file."""
    _RATES_FILE.parent.mkdir(parents=True, exist_ok=True)
    env_rates = _env_worker_rates()
    runtime = {k: v for k, v in WORKER_RATES.items() if k not in env_rates}
    _RATES_FILE.write_text(json.dumps(runtime))


def _rate_card() -> RateCard:
    """A RateCard over every rate in effect right now: the environment
    seed, read live, plus anything set at runtime (which wins on a
    collision, being the more recent statement)."""
    return RateCard({**_env_worker_rates(), **WORKER_RATES})


# How long this exact work has actually taken, per (fn_hash, worker, plan).
# Fed from /complete; the only input to a runtime prediction, and therefore
# to a cost estimate.
runtime_history = RuntimeHistory(storage_path=str(_SPINE_DIR / "runtime_history.json"))

# Predicted vs actual, per placement — a scoreboard for the predictor, not
# a feedback loop into it. See tron/spine/cost.py's CalibrationLog.
calibration_log = CalibrationLog(storage_path=str(_SPINE_DIR / "calibration.json"))

COST_PENALTY_WEIGHT = float(
    os.environ.get("TRON_COST_PENALTY_WEIGHT", DEFAULT_COST_PENALTY_WEIGHT)
)


def _active_tenant_keys() -> dict:
    """Every key that can authenticate right now: the TRON_TENANTS
    environment seed, read live, plus the tenants created at runtime.

    Read live on purpose. These used to be captured into a module-level
    dict at import, which meant the only way to change them in a test was
    to reload the module -- so the test suite's isolation depended on
    import order, and a TRON_* token still set in os.environ when a later
    test reloaded this module silently put that test's server behind auth.
    Three tests failed that way in a full run and passed in isolation.
    Runtime-provisioned keys win over an env key of the same name, which
    is the only case where the two can collide."""
    return {**_env_tenant_keys(), **TENANT_KEYS}


def _persist_tenant_keys() -> None:
    """Caller must already hold `lock`. Writes only the tenants created at
    runtime. TRON_TENANTS entries are re-read from the environment on every
    start; writing them here too used to mean a key removed from
    TRON_TENANTS (to revoke it) silently came back from this file."""
    _TENANTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    env_keys = _env_tenant_keys()
    runtime = {k: v for k, v in TENANT_KEYS.items() if k not in env_keys}
    _TENANTS_FILE.write_text(json.dumps(runtime))
    _TENANT_META_FILE.write_text(json.dumps(TENANT_META))


def _refuse_if_plain_http(request: Request) -> None:
    """Refuses a request that arrived over plain HTTP. TLS is normally
    terminated in front of this process (Render's edge, or any reverse
    proxy) — the process itself only ever sees plain HTTP internally — so
    the standard signal for "what scheme did the original client actually
    use" is the `X-Forwarded-Proto` header the proxy sets. If it's present
    and says "http", the secret this whole check exists to protect just
    crossed the public leg of the connection in cleartext; letting the
    request through anyway would make the auth token itself the weak
    point. Only enforced when that header is present and explicitly says
    http — a bare loopback request in local dev/tests carries no such
    header at all and is unaffected."""
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto.split(",")[0].strip().lower() == "http":
        raise HTTPException(
            status_code=400,
            detail="refusing to check X-TRON-AUTH over plain HTTP (X-Forwarded-Proto: http) "
                   "— the token would cross the wire in cleartext; use HTTPS",
        )


def _check_tron_auth_header(request: Request, token: str) -> None:
    """Shared fail-CLOSED check behind TRON_TRAINING_AUTH_TOKEN and the
    single-shared-secret form of TRON_API_AUTH_TOKEN: a missing or wrong
    X-TRON-AUTH header is always a 401, never silently let through
    because the caller happened to omit the header — that's the exact bug
    fixed in /heartbeat below, and it would be no less real here."""
    _refuse_if_plain_http(request)
    supplied = request.headers.get("X-TRON-AUTH")
    if not supplied or not hmac.compare_digest(supplied, token):
        raise HTTPException(status_code=401, detail="missing or invalid X-TRON-AUTH token")


def _admin_token():
    """Read live, not captured at import — see _active_tenant_keys."""
    return os.environ.get("TRON_ADMIN_TOKEN") or None


def _require_admin_auth(request: Request) -> None:
    """Guards POST/GET /admin/tenants. Deliberately fail-CLOSED even when
    unset — every other auth gate in this file degrades to "no isolation
    enforced, single shared tenant" when its token is unset, a safe
    default for local dev. An unconfigured admin endpoint would instead
    degrade to "anyone who finds this URL can mint a new tenant and its
    API key" — a materially worse default, not a convenience — so this
    one refuses outright until TRON_ADMIN_TOKEN is actually set, rather
    than silently matching the open-by-default pattern used everywhere
    else here."""
    admin_token = _admin_token()
    if not admin_token:
        raise HTTPException(status_code=503, detail="TRON_ADMIN_TOKEN is not configured on this server")
    _check_tron_auth_header(request, admin_token)


def _require_training_auth(request: Request) -> None:
    """FastAPI dependency guarding every /training/session* and
    /training/outcomes route. No-op (open) when TRON_TRAINING_AUTH_TOKEN
    isn't set — the local-dev/test default."""
    training_token = _training_auth_token()
    if not training_token:
        return
    _check_tron_auth_header(request, training_token)


def _require_api_auth(request: Request) -> None:
    """FastAPI dependency guarding /submit, /register_worker|/register,
    and /status|/result. No-op (open) when neither TRON_TENANTS nor
    TRON_API_AUTH_TOKEN is set — the local-dev/test default, so existing
    tests and the loopback example are unaffected. When TRON_TENANTS is
    set, any key not in it is rejected outright, even if it happens to
    equal TRON_API_AUTH_TOKEN — see TENANT_KEYS above for why the two
    forms don't mix."""
    tenant_keys = _active_tenant_keys()
    if tenant_keys:
        _refuse_if_plain_http(request)
        supplied = request.headers.get("X-TRON-AUTH")
        if not supplied or supplied not in tenant_keys:
            raise HTTPException(status_code=401, detail="missing or invalid X-TRON-AUTH token")
        return
    api_token = _api_auth_token()
    if api_token:
        _check_tron_auth_header(request, api_token)
        return
    if _admin_token():
        # A server someone is administering (TRON_ADMIN_TOKEN set) with no
        # tenants left -- none created yet, or the last pilot revoked --
        # must stay closed. Falling through to the open dev default here
        # would mean revoking the last pilot opened the server to anyone.
        raise HTTPException(status_code=401, detail="no tenants are configured on this server")


def _resolve_tenant(request: Request) -> str:
    """The caller's tenant_id, derived from the same X-TRON-AUTH header
    _require_api_auth already validated — always used as a sibling
    dependency alongside it, never on its own, since an unauthenticated
    resolution would be meaningless. Resolves to DEFAULT_TENANT_ID
    whenever TRON_TENANTS isn't configured (today's only real deployment),
    so every job/worker still gets a tenant_id to filter on even in the
    single-tenant case — the matching/lookup code below never has to
    special-case "no tenant configured" separately from "exactly one
    tenant" configured."""
    tenant_keys = _active_tenant_keys()
    if not tenant_keys:
        return DEFAULT_TENANT_ID
    return tenant_keys.get(request.headers.get("X-TRON-AUTH"), DEFAULT_TENANT_ID)


def _require_worker_auth(worker_name: str, request: Request) -> None:
    """Fail-CLOSED authentication for the worker-facing routes
    (/heartbeat, /next_job, /complete). Raises 404 for a name this server
    doesn't know and 403 for a caller who can't prove it is that worker.

    This closes the largest hole a product audit of this server found (see
    writeup/product-readiness-audit.md): /next_job and /complete had no
    access control of any kind, so anyone who could reach the master and
    knew a worker's name could drain the queue — receiving each job's
    cloudpickled function payload and its arguments, i.e. the submitter's
    own code — and anyone at all could POST a fabricated result to
    /complete/{job_id} that the submitter's /status call would then return
    as genuine. Both were reproduced against the running app, not
    theorized. Confidentiality and result integrity were each gone for the
    price of one unauthenticated HTTP request.

    The token this checks is the random one /register_worker issues to
    every worker unconditionally — including when neither TRON_TENANTS nor
    TRON_API_AUTH_TOKEN is configured — so this check is real even in a
    single-tenant local deployment, and it needs no new configuration to
    start working. worker.py has always sent it on these calls; the server
    simply never looked at it except on /heartbeat.
    """
    _refuse_if_plain_http(request)
    with lock:
        worker = workers.get(worker_name)
        stored_token = None if worker is None else worker.get("auth_token")
    if worker is None:
        raise HTTPException(status_code=404, detail="worker not registered")
    if stored_token:
        supplied = request.headers.get("X-TRON-AUTH")
        if not supplied or not hmac.compare_digest(supplied, stored_token):
            raise HTTPException(status_code=403, detail="invalid worker auth token")


# Persisted alongside the spine; each finished training session appends one
# TrainingOutcome (accuracy delta vs. untrained init, over total local steps).
training_outcomes = OutcomeLog(storage_path=str(_SPINE_DIR / "outcomes.json")) if HAS_OUTCOMES else None

global_brain = GlobalDecisionBrain(topology, swarm, load_shaper)

# Initialize integrated orchestrator & vGPU cluster
orchestrator = None
vgpu_cluster = None

if HAS_ORCHESTRATOR:
    try:
        orchestrator = TrainingOrchestrator()
        print("[TRON] ✓ TrainingOrchestrator initialized")
    except Exception as e:
        print(f"[TRON] Warning: Could not initialize TrainingOrchestrator: {e}")

if HAS_VGPU:
    try:
        vgpu_cluster = VirtualGPUCluster(cluster_name="tron-platform-0")
        print("[TRON] ✓ VirtualGPUCluster initialized")
    except Exception as e:
        print(f"[TRON] Warning: Could not initialize VirtualGPUCluster: {e}")

# =========================
# STATE MEMORY
# =========================

lock = threading.Lock()

job_queue = []
job_store = {}
workers = {}
running_jobs = {}

# Phase 2b: jobs the periodic match step (see _match_loop) has already
# decided a specific worker should get, ahead of that worker's next poll.
# This is what makes cross-worker arbitration real — see
# tron/spine/matcher.py for why /next_job's own per-worker loop alone
# can't do this.
pending_assignment = {}

# /verify: original completed job_id -> the replica job_id submitted to
# check it. In-memory only, deliberately not persisted to the spine —
# unlike a real job, losing an in-flight verification request on restart
# is an acceptable gap (the caller just calls /verify again), not a
# correctness bug the way losing a real job would be.
verification_jobs = {}

event_bus = defaultdict(list)

HEARTBEAT_TIMEOUT_SECONDS = 20.0
MATCH_INTERVAL_SECONDS = 1.0
# Without a cap, a job whose every assigned worker dies in turn would
# requeue forever -- a real gap found while verifying the watchdog's
# requeue path for real (see tests/test_pool_reliability.py and
# writeup/compute-routing-layer.md), not a hypothetical one.
MAX_JOB_REQUEUE_ATTEMPTS = int(os.environ.get("TRON_MAX_JOB_REQUEUE_ATTEMPTS", "3"))
# Audit item 12 (writeup/product-readiness-audit.md): the dead-worker
# branch below only ever catches a worker whose heartbeat goes silent. A
# worker that is alive and heartbeating normally while genuinely stuck on
# one job -- the thing a real 2026-12-03 live-pilot bug (see ROADMAP.md)
# showed worker.py's own subprocess timeout can't fully cover, since that
# guardrail is skipped entirely when no "fork" start method exists (every
# Windows worker) -- looked indistinguishable from a job that's just
# slow. worker.py's own TRON_JOB_TIMEOUT_SECONDS (300s) is a *worker*-side,
# best-effort guardrail that this project cannot assume every worker
# enforces; this is the master's own, independent check, deliberately set
# well above that default so a Linux worker's own guardrail gets the first
# chance to resolve a stuck job itself.
JOB_RUNTIME_DEADLINE_SECONDS = float(os.environ.get("TRON_JOB_RUNTIME_DEADLINE_SECONDS", "600"))

# =========================
# EMIT
# =========================

def emit(job_id, event_type, data=None):
    """Emit to the legacy in-memory SSE bus (for existing /stream clients)
    AND append to the durable, replayable spine log — the latter is the
    one that survives a restart and is what recovery/replay reads from.
    """
    event = {
        "job_id": job_id,
        "type": event_type,
        "data": data or {},
        "time": time.time()
    }

    stream_engine.emit(job_id, event_type, data)
    event_log.append(job_id, event_type, data or {})

    with lock:
        event_bus[job_id].append(event)

# =========================
# HOME
# =========================

@app.get("/")
def home():
    return {"status": "TRON_CORE_ONLINE"}

@app.get("/health")
def health():
    return {"status": "ok"}

# =========================
# SESSIONS
# =========================

@app.post("/create_session", dependencies=[Depends(_require_api_auth)])
def create_session():
    session_id = sessions.create_session()
    return {"session_id": session_id}

@app.get("/session/{session_id}", dependencies=[Depends(_require_api_auth)])
def get_session(session_id: str):
    return sessions.get(session_id) or {"status": "not_found"}

# =========================
# ADMIN: tenant provisioning
# =========================
# Turns "hand-edit TRON_TENANTS and redeploy" into one authenticated
# POST — the gap between this server supporting real multi-tenant
# isolation (see TENANT_KEYS above) and actually onboarding a new
# tenant being a few clicks instead of an operator action. Guarded by
# TRON_ADMIN_TOKEN, not TRON_TENANTS/TRON_API_AUTH_TOKEN — provisioning
# a new tenant is a materially higher-privilege action than being one,
# so it gets its own, separately-configured credential (see
# _require_admin_auth for why it fails closed when unset, unlike every
# other gate in this file).

_TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,39}$")


@app.post("/admin/tenants", dependencies=[Depends(_require_admin_auth)])
def create_tenant(payload: dict, request: Request):
    payload = payload or {}
    tenant_id = payload.get("tenant_id")
    if not isinstance(tenant_id, str) or not _TENANT_ID_RE.match(tenant_id):
        raise HTTPException(
            status_code=400,
            detail="tenant_id is required: 2-40 lowercase letters, digits or hyphens, e.g. 'acme-ai'",
        )
    label = str(payload.get("label") or tenant_id)[:80]
    with lock:
        if tenant_id in TENANT_KEYS.values():
            raise HTTPException(status_code=409, detail=f"tenant_id {tenant_id!r} already exists")
        api_key = secrets.token_urlsafe(24)
        TENANT_KEYS[api_key] = tenant_id
        TENANT_META[tenant_id] = {"label": label, "created_at": time.time()}
        _persist_tenant_keys()
    base_url = str(request.base_url).rstrip("/")
    return {
        "tenant_id": tenant_id,
        "label": label,
        "api_key": api_key,
        "server_url": base_url,
        "grid_url": f"{base_url}/grid/?token={api_key}",
        # What to add to TRON_TENANTS for this pilot to survive a redeploy on
        # a host with no persistent disk (the current Render free plan).
        "permanent_entry": f"{api_key}:{tenant_id}",
    }


def _job_failed(job: dict) -> bool:
    result = job.get("result")
    return job.get("status") == "failed" or (isinstance(result, dict) and result.get("status") == "error")


@app.get("/admin/overview", dependencies=[Depends(_require_admin_auth)])
def admin_overview(request: Request):
    """Every tenant at a glance, for the operator console: their machines,
    jobs and last activity. Never includes any tenant's key."""
    now = time.time()
    env_ids = set(_env_tenant_keys().values())
    with lock:
        tenant_ids = sorted(set(TENANT_KEYS.values()))
        out = []
        for tid in tenant_ids:
            ws = [w for w in workers.values() if w.get("tenant_id", DEFAULT_TENANT_ID) == tid]
            jobs = [j for j in job_store.values() if j.get("tenant_id", DEFAULT_TENANT_ID) == tid]
            running = [r for r in running_jobs.values() if r.get("job", {}).get("tenant_id", DEFAULT_TENANT_ID) == tid]
            queued = [j for j in job_queue if j.get("tenant_id", DEFAULT_TENANT_ID) == tid]
            worker_rows = []
            for w in sorted(ws, key=lambda w: w.get("name", "")):
                seen = now - w.get("last_heartbeat", 0)
                online = w.get("status") != "offline" and seen <= HEARTBEAT_TIMEOUT_SECONDS
                worker_rows.append({
                    "name": w.get("name"), "location": w.get("location"), "gpu": bool(w.get("gpu")),
                    "memory_gb": w.get("memory_gb"), "busy": w.get("status") == "busy",
                    "online": online, "last_seen_seconds": round(seen, 1),
                })
            activity = [j.get("submitted_at", 0) for j in jobs] + [w.get("last_heartbeat", 0) for w in ws]
            recent = sorted(jobs, key=lambda j: j.get("submitted_at", 0), reverse=True)[:5]
            meta = TENANT_META.get(tid, {})
            out.append({
                "tenant_id": tid,
                "label": meta.get("label", tid),
                "created_at": meta.get("created_at"),
                "permanent": tid in env_ids,
                "workers": worker_rows,
                "workers_online": sum(1 for r in worker_rows if r["online"]),
                "queued": len(queued),
                "running": len(running),
                "completed": sum(1 for j in jobs if j.get("status") == "completed" and not _job_failed(j)),
                "failed": sum(1 for j in jobs if _job_failed(j)),
                "last_activity_seconds": round(now - max(activity), 1) if activity else None,
                "recent_jobs": [
                    {"id": j.get("id"), "status": "failed" if _job_failed(j) else j.get("status"),
                     "age_seconds": round(now - j.get("submitted_at", now), 1),
                     "runtime_seconds": round(j["runtime"], 1) if j.get("runtime") else None}
                    for j in recent
                ],
            })
    return {"server_url": str(request.base_url).rstrip("/"), "tenants": out}


@app.post("/admin/tenants/{tenant_id}/revoke", dependencies=[Depends(_require_admin_auth)])
def revoke_tenant(tenant_id: str):
    """End a pilot: its machines are dropped from the pool and anything it
    still had queued is cancelled.

    A runtime-provisioned key stops working at once. A key that comes from
    TRON_TENANTS does not — that variable is the deployment's own
    configuration, read live on every request, so this endpoint cannot
    retract it. The response says so rather than implying a revocation it
    didn't perform."""
    with lock:
        # Every key that can authenticate as this tenant right now, env
        # seed included — TENANT_KEYS alone holds only the
        # runtime-provisioned ones since TRON_TENANTS became a live read
        # (see _active_tenant_keys), and revoking a pilot has to stop its
        # key working whichever way it was configured.
        keys = [k for k, v in _active_tenant_keys().items() if v == tenant_id]
        if not keys:
            raise HTTPException(status_code=404, detail=f"no tenant {tenant_id!r}")
        for k in keys:
            TENANT_KEYS.pop(k, None)
        dropped = [n for n, w in workers.items() if w.get("tenant_id") == tenant_id]
        for n in dropped:
            del workers[n]
            pending_assignment.pop(n, None)
        cancelled = [j for j in job_queue if j.get("tenant_id") == tenant_id]
        job_queue[:] = [j for j in job_queue if j.get("tenant_id") != tenant_id]
        for j in cancelled:
            if j["id"] in job_store:
                job_store[j["id"]]["status"] = "cancelled"
        TENANT_META.pop(tenant_id, None)
        _persist_tenant_keys()
    body = {"tenant_id": tenant_id, "workers_removed": len(dropped), "jobs_cancelled": len(cancelled)}
    if any(k in _env_tenant_keys() for k in keys):
        body["warning"] = (
            "This tenant's key comes from TRON_TENANTS, which is read live from the "
            "environment on every request — so the key KEEPS WORKING until you remove it "
            "there and restart. Its workers and queued jobs have been cleared, but it can "
            "register and submit again immediately."
        )
    return body


@app.get("/admin/tenants", dependencies=[Depends(_require_admin_auth)])
def list_tenants():
    """Tenant ids only — never the keys again after creation. A key
    that can be re-read through this endpoint would make the endpoint
    itself the weak point the whole point of per-tenant credentials
    exists to avoid."""
    return {"tenants": sorted(set(TENANT_KEYS.values()))}


# =========================
# ADMIN: worker rates (the cost model's one declared input)
# =========================

@app.post("/admin/worker_rates", dependencies=[Depends(_require_admin_auth)])
def set_worker_rate(payload: dict):
    """Declare what a machine costs per hour.

    Admin-guarded, not tenant-guarded, and deliberately not self-reported
    by the worker: what a machine costs is a fact about someone's billing
    arrangement, not something the process running on it can observe — and
    in a multi-tenant deployment a worker that could price itself could
    make itself look cheap to attract other people's work.

    `usd_per_hour: null` withdraws a rate, which is not the same as
    setting it to 0. Withdrawn means "nobody has said", and the cost model
    treats that as unknown; 0 means "this machine costs me nothing",
    which is a real statement about already-owned hardware.
    """
    worker_name = (payload or {}).get("worker_name")
    if not worker_name or not isinstance(worker_name, str):
        raise HTTPException(status_code=400, detail="worker_name is required")

    if "usd_per_hour" not in (payload or {}):
        raise HTTPException(
            status_code=400,
            detail="usd_per_hour is required (pass null to withdraw a rate)",
        )
    raw_rate = payload["usd_per_hour"]

    with lock:
        if raw_rate is None:
            WORKER_RATES.pop(worker_name, None)
            _persist_worker_rates()
            withdrawn_but_in_env = worker_name in _env_worker_rates()
            body = {"worker_name": worker_name, "usd_per_hour": None}
            if withdrawn_but_in_env:
                body["warning"] = (
                    "This worker's rate also comes from TRON_WORKER_RATES, which is read "
                    "live from the environment — so the rate KEEPS APPLYING until you "
                    "remove it there and restart."
                )
            return body

        try:
            rate = float(raw_rate)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="usd_per_hour must be a number or null")
        if rate < 0:
            # Same refusal as RateCard.set_rate: a negative rate would turn
            # the cost penalty into a bonus.
            raise HTTPException(status_code=400, detail="usd_per_hour must not be negative")
        WORKER_RATES[worker_name] = rate
        _persist_worker_rates()

    return {"worker_name": worker_name, "usd_per_hour": rate}


@app.get("/admin/worker_rates", dependencies=[Depends(_require_admin_auth)])
def list_worker_rates():
    """Every rate in effect, and — just as importantly — which registered
    machines have none, since those are the ones placement cannot reason
    about economically at all."""
    card = _rate_card()
    with lock:
        registered = sorted(workers)
    declared = card.declared()
    return {
        "rates": declared,
        "from_environment": sorted(_env_worker_rates()),
        "set_at_runtime": sorted(WORKER_RATES),
        "registered_workers_without_a_rate": [n for n in registered if card.rate(n) is None],
        "note": (
            "These are rates you declared, not measured cloud prices. A worker with no "
            "rate has an unknown cost, which placement treats as unknown rather than as "
            "free — it is left out of cost comparisons instead of winning them."
        ),
    }


# =========================
# WORKERS
# =========================

def _reported_capability(worker: dict, field: str):
    """A capability the registering worker actually reported, or None.

    Checks the top-level field first, then the nested `capabilities` dict
    (both shapes are in use across worker.py and
    tron/gpu/worker.py), and returns None when neither carries a usable
    value — never a made-up default. `or`-chaining was wrong here for a
    second reason beyond the invented fallback: a genuine 0 is falsy, so
    a worker honestly reporting "no memory free to offer" would have been
    overwritten by the default too.
    """
    for candidate in (worker.get(field), (worker.get("capabilities") or {}).get(field)):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return candidate
    return None


@app.post("/register_worker", dependencies=[Depends(_require_api_auth)])
def register_worker(worker: dict, tenant_id: str = Depends(_resolve_tenant)):

    worker_name = worker.get("name") or str(uuid.uuid4().hex[:8])
    auth_token = str(uuid.uuid4().hex)

    with lock:
        workers[worker_name] = {
            "name": worker_name,
            "auth_token": auth_token,
            # Which tenant this worker belongs to — set once at
            # registration from the caller's own authenticated identity,
            # never from a client-supplied field. _run_match_cycle and
            # /next_job's local fallback both filter on this so a job
            # from one tenant can never be handed to another tenant's
            # worker. DEFAULT_TENANT_ID (TRON_TENANTS unset) means every
            # worker and job share one group — today's original
            # single-tenant behavior, unchanged.
            "tenant_id": tenant_id,
            "gpu": worker.get("gpu") or worker.get("capabilities", {}).get("gpu", False),
            "gpu_name": worker.get("gpu_name"),
            # None, not an invented default, when the worker didn't report
            # a capacity. These used to fall back to 4GB and 1024 CUDA
            # cores, which tron/spine/matcher.py's memory_fits then
            # enforced as if it were a real measurement — a job needing
            # 8GB was rejected on a machine that had never said how much
            # memory it has. memory_fits already skips the capacity check
            # when it is None ("don't gate on what hasn't been measured",
            # the same rule latency and bandwidth follow), so unknown now
            # reads as unknown. worker.py measures this for real (see its
            # measure_total_memory_gb).
            "memory_gb": _reported_capability(worker, "memory_gb"),
            "cuda_cores": _reported_capability(worker, "cuda_cores"),
            "location": worker.get("location", "unknown"),
            # Self-reported, None (not guessed) unless the worker says —
            # tron/spine/placement.py's site/provider/residency constraints
            # read these. "location" above is a free-text display label
            # ("Newark", "self-hosted"); these two are the machine-readable
            # axes a job can actually restrict placement against.
            "country": worker.get("country") if isinstance(worker.get("country"), str) and worker.get("country").strip() else None,
            "provider": worker.get("provider") if isinstance(worker.get("provider"), str) and worker.get("provider").strip() else None,
            "load": 0,
            "status": "idle",
            "last_heartbeat": time.time()
        }

    return {
        "ok": True,
        "worker_name": worker_name,
        "auth_token": auth_token
    }


@app.post("/register", dependencies=[Depends(_require_api_auth)])
def register(worker: dict, tenant_id: str = Depends(_resolve_tenant)):
    """Compatibility alias for older worker bootstraps."""
    return register_worker(worker, tenant_id)


@app.post("/deregister/{worker_name}")
def deregister(worker_name: str, request: Request):
    """Remove a worker from the pool on its way out.

    There was no way to do this: `workers` only ever grew. A machine that
    was decommissioned, rebuilt or simply stopped stayed in /workers and
    in the Grid forever — the matcher correctly refused to schedule to it
    (it filters on heartbeat freshness), but every operator-facing view
    showed phantom hardware, and there was no way to tell a retired
    worker from a broken one. Six orphaned worker processes from earlier
    sessions turned up on the audit machine, which is the same gap from
    the other side.

    Authenticated as the worker itself, same as /heartbeat and /next_job:
    being able to evict someone else's machine from the pool would be a
    denial-of-service with extra steps.

    Any job this worker was holding is left to the watchdog rather than
    requeued here. The watchdog already does exactly this for a worker
    that goes silent, reading the spine log for tasks it never finished;
    duplicating that logic in a second place is how the two would come to
    disagree.
    """
    _require_worker_auth(worker_name, request)
    with lock:
        workers.pop(worker_name, None)
        # Hand back anything the match step had earmarked for this worker
        # but which it never collected, so it isn't stranded in a dict
        # keyed by a name that no longer exists.
        orphaned = pending_assignment.pop(worker_name, None)
        if orphaned is not None:
            job_queue.append(orphaned)
    return {"ok": True, "deregistered": worker_name}


@app.post("/heartbeat/{worker_name}")
def heartbeat(worker_name: str, request: Request, payload: dict = None):
    """Worker heartbeat with optional auth validation.

    If the worker reports `latency_ms` (its own measured round-trip time
    of the *previous* heartbeat call — see worker.py), record it in the
    topology map. This is the one real signal Phase 2's placement scoring
    reads; see tron/spine/topology.py and tron_runtime/global_brain.py.
    """

    # Fail-closed, and now with a real HTTP status code. This used to
    # `return {...}, 403` — a Python tuple, which FastAPI serializes as
    # **HTTP 200 with a JSON array body**. So a worker whose token was
    # rejected got a 200 back, logged "heartbeat ok", and kept polling
    # forever without ever learning it was not registered; the only way
    # to notice was to read the body, which worker.py didn't. Raising
    # closes that: the status line now says what happened, and worker.py
    # re-registers on a 403/404 instead of running blind.
    _require_worker_auth(worker_name, request)

    with lock:
        worker = workers.get(worker_name)
        if worker is None:
            # Raced with a deregistration between the auth check and here.
            raise HTTPException(status_code=404, detail="worker not registered")

        worker["last_heartbeat"] = time.time()
        if payload:
            worker["active_job_id"] = payload.get("active_job_id")
            latency_ms = payload.get("latency_ms")
            if isinstance(latency_ms, (int, float)) and latency_ms >= 0:
                worker["latency_ms"] = latency_ms
            # Phase 2c: worker-measured throughput of an actual payload
            # transfer to/from the master (see /probe/blob, /probe/sink and
            # worker.py's bandwidth_probe). "down" is master->worker — the
            # direction that matters for shipping a job's inputs out.
            bw_down = payload.get("bandwidth_mbps_down")
            bw_up = payload.get("bandwidth_mbps_up")
            if isinstance(bw_down, (int, float)) and bw_down > 0:
                worker["bandwidth_mbps_down"] = float(bw_down)
            if isinstance(bw_up, (int, float)) and bw_up > 0:
                worker["bandwidth_mbps_up"] = float(bw_up)
            # Memory-aware placement: the worker's real currently-free
            # memory (GPU VRAM via nvidia-smi, or system RAM via psutil —
            # see worker.py's measure_free_memory_gb), not the static
            # total capacity reported once at registration. 0 is a
            # legitimate reading (genuinely out of room); only a missing
            # field means "not reported" here.
            free_memory_gb = payload.get("free_memory_gb")
            if isinstance(free_memory_gb, (int, float)) and free_memory_gb >= 0:
                worker["free_memory_gb"] = float(free_memory_gb)

    if payload:
        latency_ms = payload.get("latency_ms")
        if isinstance(latency_ms, (int, float)) and latency_ms >= 0:
            topology.record_latency("master", worker_name, float(latency_ms))
        bw_down = payload.get("bandwidth_mbps_down")
        if isinstance(bw_down, (int, float)) and bw_down > 0:
            topology.record_bandwidth("master", worker_name, float(bw_down))
        free_memory_gb = payload.get("free_memory_gb")
        if isinstance(free_memory_gb, (int, float)) and free_memory_gb >= 0:
            topology.record_memory(worker_name, float(free_memory_gb))

    return {"alive": True, "worker_name": worker_name}


# =========================
# BANDWIDTH PROBE (Phase 2c)
# =========================
# A worker measures its real throughput to the master by transferring a
# payload and dividing bytes by wall-clock seconds — no synthetic
# "network_bandwidth_gbps: 1.0" constant like the old worker registration
# carried. /probe/blob is the download leg, /probe/sink the upload leg.
# The blob is random (incompressible) so any transport-level gzip can't
# inflate the measured rate, and it's generated once and reused.

PROBE_MAX_BYTES = 8 * 1024 * 1024
_probe_blob_cache: dict[int, bytes] = {}


def _probe_blob(n: int) -> bytes:
    if n not in _probe_blob_cache:
        _probe_blob_cache[n] = os.urandom(n)
    return _probe_blob_cache[n]


@app.get("/probe/blob")
def probe_blob(bytes: int = 1024 * 1024):
    """Return `bytes` bytes of incompressible data for a worker to time its
    download of. Capped at PROBE_MAX_BYTES so this can't be used to make
    the server allocate arbitrary memory."""
    n = max(1, min(int(bytes), PROBE_MAX_BYTES))
    body = _probe_blob(n)
    if _USE_FASTAPI:
        from fastapi.responses import Response
        return Response(content=body, media_type="application/octet-stream")
    return body


@app.post("/probe/sink")
async def probe_sink(request: Request):
    """Swallow an uploaded payload and report how many bytes arrived, so
    the worker can time its upload leg."""
    raw = await request.body()
    return {"received_bytes": len(raw)}


@app.post("/heartbeat")
def heartbeat_alias(payload: dict, request: Request):
    """Compatibility alias that takes the worker name in the body.

    This called `heartbeat(worker_name)` with no `request` argument, which
    is a TypeError against that function's signature — so this route had
    been returning a 500 for every caller. Fixed by forwarding both the
    request (needed for the auth header) and the payload, so the alias
    behaves exactly like /heartbeat/{worker_name}.
    """
    worker_name = payload.get("worker_name")
    if not worker_name:
        raise HTTPException(status_code=400, detail="missing worker_name")
    return heartbeat(worker_name, request, payload)

# =========================
# SUBMIT JOB
# =========================

def _submit_job(job: dict, tenant_id: str) -> dict:
    """What `/submit` does, pulled out so `/verify` (below) can submit a
    verification replica through the *exact* same path a real submitter
    uses — never a second, hand-rolled copy of this logic that could
    silently drift from it. Returns `{"job_id": ...}` or `{"error": ...}`,
    the same shape the route itself returns."""

    job_id = str(uuid.uuid4())

    raw_job = {
        "id": job_id,
        # Whose job this is, from the submitter's own authenticated
        # identity — never a client-supplied field. The matcher and
        # /next_job's local fallback both refuse to hand this job to a
        # worker registered under a different tenant_id.
        "tenant_id": tenant_id,
        "task_type": job.get("task_type", "remote"),
        "prompt": job.get("prompt", ""),
        "priority": int(job.get("priority", 1)),
        "gpu": bool(job.get("gpu", job.get("gpu_required", False))),
        "memory_gb": float(job.get("memory_gb", job.get("min_memory_gb", 1))),
        "submitted_at": time.time(),
        "function": job.get("function"),
        "compute_weight": job.get("compute_weight", 1),
        # Phase 2c: bytes of input the master must ship to whichever worker
        # takes this job. Feeds the bandwidth term in matcher.score_pair /
        # global_brain.decide — 0 (the default) leaves placement exactly as
        # it was before bandwidth scoring existed.
        "transfer_bytes": float(job.get("transfer_bytes", 0) or 0),
        # Hard memory-fit requirement in GB (see tron/spine/matcher.py's
        # memory_fits) — distinct from the pre-existing `memory_gb` field
        # above, which is a soft scheduling weight, not a correctness
        # constraint. 0 (the default) means "no requirement declared,"
        # same "zero unless known" contract as transfer_bytes: every
        # pre-existing placement decision is unaffected until a caller
        # actually sets this.
        "required_memory_gb": float(job.get("required_memory_gb", 0) or 0),
        # Fit, then place (tron/spine/fit.py): what this job needs at each
        # precision it can run at, e.g. {"fp16": 15.2, "int8": 8.0}. When
        # present the matcher picks, per worker, the highest precision that
        # fits, instead of checking one fixed size. {} (the default) leaves
        # placement exactly as before. `model` is informational only.
        "memory_by_dtype_gb": sanitize_memory_by_dtype(job.get("memory_by_dtype_gb")),
        # A declared budget for this job, in dollars. 0 (the default) means
        # no budget was declared, which is NOT a budget of zero. Enforced
        # as a hard constraint by tron/spine/matcher.py once a cost can
        # actually be predicted for a given machine -- a job is never
        # refused because an *unknown* cost might exceed a budget.
        "max_cost_usd": float(job.get("max_cost_usd", 0) or 0),
        # Placement constraints (tron/spine/placement.py): where this job
        # is *allowed* to run, independent of whether it fits. Each
        # defaults to [] (no restriction declared), the same "zero unless
        # known" contract as every field above — every pre-existing job
        # places exactly as before. allowed_countries is the one
        # deliberate exception, documented in placement.py: it fails
        # CLOSED against a worker that hasn't reported a country, because
        # an unproven residency claim is not the same as a satisfied one.
        "allowed_sites": sanitize_str_list(job.get("allowed_sites")),
        "denied_sites": sanitize_str_list(job.get("denied_sites")),
        "allowed_countries": sanitize_str_list(job.get("allowed_countries")),
        "denied_providers": sanitize_str_list(job.get("denied_providers")),
        # Exact machine name(s) this job must not run on. /verify below is
        # the reason this exists: a verification replica of an already-run
        # job declares the original worker here, so the matcher is
        # structurally prevented from "verifying" a result by running it
        # on the same machine again.
        "denied_workers": sanitize_str_list(job.get("denied_workers")),
        "model": str(job.get("model") or "")[:200],
        # How many times _watchdog_loop has already requeued this job
        # after a dead worker was holding it. Without this a job whose
        # every assigned worker dies in turn would requeue forever,
        # which was a real gap found and left unfixed in
        # writeup/compute-routing-layer.md -- MAX_JOB_REQUEUE_ATTEMPTS
        # below is the fix.
        "requeue_count": 0,
    }

    if raw_job["function"] is None:
        return {"error": "Missing function payload"}

    enriched_job = raw_job.copy()

    # Record the task's function payload as a content-addressed artifact so
    # identical work is recognized as identical, and lost work can be
    # re-derived from its recorded lineage rather than requiring a checkpoint.
    fn_bytes = raw_job["function"].encode("utf-8") if isinstance(raw_job["function"], str) else bytes(raw_job["function"])
    fn_artifact = artifact_store.put(fn_bytes)
    enriched_job["fn_hash"] = fn_artifact.artifact_id

    with lock:
        job_queue.append(enriched_job)

        job_store[job_id] = {
            "id": job_id,
            "status": "queued",
            "submitted_at": time.time(),
            "fn_hash": fn_artifact.artifact_id,
            "tenant_id": tenant_id,
            "model": enriched_job["model"] or None,
        }

    # The scheduling fields go onto the `queued` event's metadata, not just
    # into the in-memory job dict, because the event log is the only thing
    # that survives a restart. Without them a restarted master could see
    # from the log that a job existed and still have no idea what it
    # required — which tenant owns it, whether it needs a GPU, how much
    # memory — so it could not legitimately be scheduled again. The
    # function payload itself is already recoverable: it is a
    # content-addressed artifact, keyed by this fn_hash. `source` marks the
    # events that came through /submit, so restore can tell a real job from
    # a training-session task that shares the same log.
    emit(job_id, "queued", {
        "fn_hash": fn_artifact.artifact_id,
        "input_hashes": [],
        "metadata": {
            "source": "submit",
            "tenant_id": tenant_id,
            "task_type": enriched_job["task_type"],
            "priority": enriched_job["priority"],
            "gpu": enriched_job["gpu"],
            "memory_gb": enriched_job["memory_gb"],
            "compute_weight": enriched_job["compute_weight"],
            "transfer_bytes": enriched_job["transfer_bytes"],
            "required_memory_gb": enriched_job["required_memory_gb"],
            "memory_by_dtype_gb": enriched_job["memory_by_dtype_gb"],
            "max_cost_usd": enriched_job["max_cost_usd"],
            "allowed_sites": enriched_job["allowed_sites"],
            "denied_sites": enriched_job["denied_sites"],
            "allowed_countries": enriched_job["allowed_countries"],
            "denied_providers": enriched_job["denied_providers"],
            "denied_workers": enriched_job["denied_workers"],
            "model": enriched_job["model"],
            "submitted_at": enriched_job["submitted_at"],
        },
    })

    return {
        "job_id": job_id,
        "status": "queued"
    }


@app.post("/submit", dependencies=[Depends(_require_api_auth)])
def submit(job: dict, tenant_id: str = Depends(_resolve_tenant)):
    return _submit_job(job, tenant_id)

# =========================
# METRICS
# =========================

@app.get("/metrics")
def metrics():
    return {
        "workers": len(workers),
        "queue_size": len(job_queue),
        "running_jobs": len(running_jobs),
        "completed_jobs": sum(1 for job in job_store.values() if job.get("status") == "completed")
    }


def _worker_tenant_matches(worker: dict, tenant_id: str) -> bool:
    return worker.get("tenant_id", DEFAULT_TENANT_ID) == tenant_id


def _job_tenant_matches(job: dict, tenant_id: str) -> bool:
    return job.get("tenant_id", DEFAULT_TENANT_ID) == tenant_id


@app.get("/workers", dependencies=[Depends(_require_api_auth)])
def get_workers(tenant_id: str = Depends(_resolve_tenant)):
    return {name: w for name, w in workers.items() if _worker_tenant_matches(w, tenant_id)}


@app.get("/topology", dependencies=[Depends(_require_api_auth)])
def get_topology(tenant_id: str = Depends(_resolve_tenant)):
    """Real measured master<->worker latency/bandwidth -- the same
    numbers match_jobs_to_workers() already uses internally for
    placement (see tron/spine/topology.py), just not previously exposed
    for an external caller (like tron_router) to read. None for either
    field means "never measured yet, or the measurement aged out" -- not
    a fabricated 0."""
    with lock:
        names = [name for name, w in workers.items() if _worker_tenant_matches(w, tenant_id)]
    return {
        name: {
            "latency_ms": topology.latency("master", name),
            "bandwidth_mbps": topology.bandwidth("master", name),
            "free_memory_gb": topology.memory(name),
        }
        for name in names
    }


@app.get("/running", dependencies=[Depends(_require_api_auth)])
def get_running(tenant_id: str = Depends(_resolve_tenant)):
    return {
        job_id: entry for job_id, entry in running_jobs.items()
        if _job_tenant_matches(entry.get("job", {}), tenant_id)
    }


@app.get("/queue", dependencies=[Depends(_require_api_auth)])
def get_queue(tenant_id: str = Depends(_resolve_tenant)):
    """`pending` is a job the match cycle has already decided and handed
    to a worker's own pending_assignment slot, just not yet claimed via
    that worker's next /next_job poll -- a real third state between
    "queued" and "running" that nothing previously surfaced (a customer
    watching /queue + /running could see a job vanish from both and
    wrongly read that as lost, when it was just waiting on the worker's
    own poll interval)."""
    return {
        "queue": [j for j in job_queue if _job_tenant_matches(j, tenant_id)],
        "pending": [
            {"job_id": job["id"], "worker_name": worker_name}
            for worker_name, job in pending_assignment.items()
            if _job_tenant_matches(job, tenant_id)
        ],
    }


@app.get("/history", dependencies=[Depends(_require_api_auth)])
def get_history(tenant_id: str = Depends(_resolve_tenant)):
    return {"jobs": [j for j in job_store.values() if _job_tenant_matches(j, tenant_id)]}


@app.get("/active_jobs", dependencies=[Depends(_require_api_auth)])
def get_active_jobs(tenant_id: str = Depends(_resolve_tenant)):
    return {
        "active_jobs": [
            entry for entry in running_jobs.values()
            if _job_tenant_matches(entry.get("job", {}), tenant_id)
        ]
    }

# =========================
# SPINE: replay & recovery
# =========================

def _event_tenant_matches(event, tenant_id: str) -> bool:
    """Whether this spine event is visible to `tenant_id`. Only events
    whose task_id is a real job this server knows the tenant of (i.e.
    anything that went through /submit) can actually be checked — a
    training-session task_id (local_sgd_with_spine, the distributed
    training wire path) was never tagged with a tenant_id at all, a
    real gap this doesn't close (see ROADMAP.md). Those are left
    visible to everyone, same as before this function existed, rather
    than guessed at."""
    job = job_store.get(event.task_id)
    if job is None:
        return True
    return _job_tenant_matches(job, tenant_id)


@app.get("/spine/events", dependencies=[Depends(_require_api_auth)])
def spine_events(since_seq: int = 0, tenant_id: str = Depends(_resolve_tenant)):
    """Raw event log tail — this is what the Grid renders. Filtered to
    events belonging to the caller's own tenant wherever the event's
    task_id is a job this server can attribute a tenant to; see
    _event_tenant_matches for the one real exception (training-session
    events)."""
    events = list(event_log.replay(since_seq=since_seq))
    return {
        "events": [
            {
                "seq": e.seq,
                "task_id": e.task_id,
                "type": e.type,
                "data": e.data,
                "timestamp": e.timestamp,
                "node_id": e.node_id,
            }
            for e in events
            if _event_tenant_matches(e, tenant_id)
        ]
    }


@app.get("/spine/task/{job_id}", dependencies=[Depends(_require_api_auth)])
def spine_task(job_id: str, tenant_id: str = Depends(_resolve_tenant)):
    """Full recorded history for one task. Returns "not_found" — never a
    403 — for a job that belongs to a different tenant, same convention
    as /status and /result: this must not confirm another tenant's job
    id even exists."""
    job = job_store.get(job_id)
    if job is not None and not _job_tenant_matches(job, tenant_id):
        return {"status": "not_found"}
    events = event_log.events_for(job_id)
    if not events:
        return {"status": "not_found"}
    return {
        "task_id": job_id,
        "events": [
            {"seq": e.seq, "type": e.type, "data": e.data, "timestamp": e.timestamp, "node_id": e.node_id}
            for e in events
        ],
    }


@app.get("/utilization", dependencies=[Depends(_require_api_auth)])
def get_utilization(window_seconds: float = 3600.0, tenant_id: str = Depends(_resolve_tenant)):
    """Audit item 10: busy/idle time and jobs/hour per worker over the
    trailing `window_seconds`, built from the spine log's own "started"
    and "completed"/"failed" events -- see tron/spine/utilization.py for
    the real honesty caveat (idle here means "not observed running a
    job," not "confirmed idle while online"; the log keeps no durable
    heartbeat history to tell the two apart in retrospect).

    Scoped to the caller's own tenant the same way /spine/events is: an
    event whose task_id belongs to another tenant's job is dropped
    before it ever reaches the rollup."""
    events = [e for e in event_log.replay() if _event_tenant_matches(e, tenant_id)]
    return {"window_seconds": window_seconds, "workers": compute_worker_utilization(events, window_seconds=window_seconds)}


@app.get("/cost/calibration", dependencies=[Depends(_require_api_auth)])
def cost_calibration(tenant_id: str = Depends(_resolve_tenant)):
    """How good this deployment's runtime and cost predictions have been,
    scoped to the caller's own placements.

    Reports coverage before error on purpose. An error figure computed
    over a handful of predictions is noise wearing a decimal point, and a
    report that led with it would invite exactly the overclaiming this
    project's rules exist to prevent — so the first thing a reader sees is
    how many placements had a prediction at all.

    `priced_workers` is here because a deployment can have excellent
    runtime predictions and still no cost numbers whatsoever: cost needs a
    declared rate, and without one the honest answer is unknown.
    """
    card = _rate_card()
    with lock:
        tenant_workers = [n for n, w in workers.items() if _worker_tenant_matches(w, tenant_id)]
    report = calibration_log.report(tenant_id=tenant_id)
    report["work_with_recorded_history"] = runtime_history.known_work()
    report["runtime_samples_recorded"] = runtime_history.sample_count()
    report["priced_workers"] = sum(1 for n in tenant_workers if card.rate(n) is not None)
    report["unpriced_workers"] = sum(1 for n in tenant_workers if card.rate(n) is None)
    report["cost_penalty_weight"] = COST_PENALTY_WEIGHT
    return report


@app.post("/scheduler/whatif", dependencies=[Depends(_require_api_auth)])
def scheduler_whatif(payload: dict = None, tenant_id: str = Depends(_resolve_tenant)):
    """Phase 4 Grid v2: non-destructive "what would the scheduler do if
    this worker's link were different?" Given per-worker latency/bandwidth
    overrides, return the assignment the match step (tron/spine/matcher.py)
    would produce right now, next to the one it produces with no
    overrides. Touches no real state — builds throwaway TopologyMaps and
    runs the matcher against copies of the current queue and idle workers.
    Drag a worker in /grid/ and this is what it calls. Scoped to the
    caller's own tenant's jobs/workers only, same as /queue and
    /workers — a what-if across another tenant's machines would be a
    real information leak, not just a display nicety.
    """
    payload = payload or {}
    overrides = payload.get("overrides", {}) or {}

    with lock:
        jobs = [dict(j) for j in job_queue if _job_tenant_matches(j, tenant_id)]
        now = time.time()
        idle = {
            name: dict(w) for name, w in workers.items()
            if w.get("status") == "idle"
            and _worker_tenant_matches(w, tenant_id)
            and (now - w.get("last_heartbeat", 0)) <= HEARTBEAT_TIMEOUT_SECONDS
        }
        measured = {
            name: (topology.latency("master", name), topology.bandwidth("master", name))
            for name in idle
        }

    def _assign(apply_overrides: bool):
        snap = TopologyMap()
        for name, (lat, bw) in measured.items():
            o = overrides.get(name, {}) if apply_overrides else {}
            lat = o.get("latency_ms", lat)
            bw = o.get("bandwidth_mbps_down", bw)
            if lat is not None:
                snap.record_latency("master", name, float(lat))
            if bw is not None and float(bw) > 0:
                snap.record_bandwidth("master", name, float(bw))
        return [[jid, w] for jid, w in match_jobs_to_workers(
            jobs, idle, snap, outcome_log=training_outcomes,
            rate_card=_rate_card(), runtime_history=runtime_history,
            cost_penalty_weight=COST_PENALTY_WEIGHT,
        )]

    baseline = _assign(apply_overrides=False)
    hypothetical = _assign(apply_overrides=True)
    base_map = {jid: w for jid, w in baseline}
    hypo_map = {jid: w for jid, w in hypothetical}
    changed = sorted(
        jid for jid in set(base_map) | set(hypo_map)
        if base_map.get(jid) != hypo_map.get(jid)
    )
    return {
        "queued_jobs": [j["id"] for j in jobs],
        "idle_workers": sorted(idle),
        "baseline": baseline,
        "hypothetical": hypothetical,
        "changed_jobs": changed,
        "overrides": overrides,
    }


@app.post("/training/run_demo", dependencies=[Depends(_require_api_auth)])
def run_training_demo(payload: dict = None):
    """Run the Phase 3 local-SGD demo, recording it into this server's
    own execution spine (see tron/training/spine_integration.py) so
    /grid/ can render a real training run instead of only generic job
    lifecycle. Synchronous — the default size finishes in well under a
    second (see tron/training/benchmark.py for the same problem run
    standalone with the fuller comparison against a sync-every-step
    baseline and weight merging).
    """
    payload = payload or {}
    num_shards = int(payload.get("num_shards", 4))
    num_rounds = int(payload.get("num_rounds", 10))
    local_steps = int(payload.get("local_steps", 10))

    num_features, num_classes = 8, 4
    x_all, y_all = make_classification_dataset(
        num_samples=2000, num_features=num_features, num_classes=num_classes, seed=0, class_sep=1.0,
    )
    x_train, y_train, x_test, y_test = train_test_split(x_all, y_all, test_fraction=0.2)
    shards = make_non_iid_shards(x_train, y_train, num_shards=num_shards, num_classes=num_classes, skew=0.9, seed=1)

    def factory():
        return TinyMLP(input_dim=num_features, hidden_dim=16, num_classes=num_classes, seed=42)

    with lock:
        for i in range(num_shards):
            name = f"shard-{i}"
            if name not in workers:
                workers[name] = {
                    "name": name, "auth_token": None, "gpu": False, "gpu_name": None,
                    "memory_gb": 4, "cuda_cores": 1024, "location": "in-process-training-demo",
                    "load": 0, "status": "training", "last_heartbeat": time.time(),
                }

    result = run_local_sgd_with_spine(
        shards, factory, num_rounds=num_rounds, local_steps=local_steps, lr=0.3,
        event_log=event_log, artifact_store=artifact_store,
    )

    with lock:
        for name in result["shard_node_ids"]:
            if name in workers:
                # Not "idle" — these are synthetic in-process shard nodes,
                # not real pollable workers, so they shouldn't look like
                # assignable capacity to the Phase 2b match step.
                workers[name]["status"] = "done"

    return {
        "accuracy": result["model"].accuracy(x_test, y_test),
        "comm_bytes": result["comm_bytes"],
        "num_syncs": result["num_syncs"],
        "shard_node_ids": result["shard_node_ids"],
    }


# =========================
# DISTRIBUTED TRAINING OVER A REAL WIRE (Phase 3 wire path)
# =========================
# Unlike /training/run_demo (shards are in-process objects, bytes counted
# but never sent), these endpoints let N separate processes — each a
# `python -m tron.training.distributed.shard_worker` against this URL —
# actually transmit their parameter vectors. The master stores each as a
# spine Artifact, barrier-averages once all shards report, and serves the
# merge back. tests/test_distributed_training.py pins the result to be
# bit-for-bit identical to the single-process local_sgd run.

def _training_session_or_404(session_id: str):
    session = training_sessions.get(session_id)
    if session is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"no training session {session_id}")
    return session


def _bad_request_on_valueerror(fn, *args, **kwargs):
    """Turn a TrainingSession's ValueError (bad shard/round index, wrong
    vector length) into a 400 instead of a bare 500."""
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=str(exc))


# Base models for over-the-wire LoRA sessions are loaded once per name and
# shared (make_lora_model deepcopies the frozen base, so sharing is safe).
_lora_base_cache: dict = {}


def _lora_base_factory(model_name: str):
    def factory():
        if model_name not in _lora_base_cache:
            from tron.training.lora_demo import load_base_model_and_tokenizer
            _lora_base_cache[model_name] = load_base_model_and_tokenizer(model_name)[0]
        return _lora_base_cache[model_name]
    return factory


@app.post("/training/session", dependencies=[Depends(_require_training_auth)])
def create_training_session(payload: dict = None):
    payload = payload or {}
    session_id = payload.get("session_id") or f"trainsess-{uuid.uuid4().hex[:12]}"
    model_kind = payload.get("model_kind", "numpy_mlp")

    if model_kind == "lora":
        # LoRA over the same wire transport: the unit crossing the socket
        # is an adapter state dict (~KB), not a numpy vector. torch etc.
        # are only needed here, so the import is local and a missing
        # extra is a 400, not a boot failure.
        try:
            from tron.training.distributed.lora_param_server import LoraTrainingSession
        except Exception as exc:  # noqa: BLE001
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=f"LoRA training extras unavailable: {exc}")
        mc = payload.get("model_config") or {}
        model_name = mc.get("model_name", "EleutherAI/pythia-70m")
        session = _bad_request_on_valueerror(
            LoraTrainingSession,
            session_id,
            base_model_factory=_lora_base_factory(model_name),
            num_shards=int(payload.get("num_shards", 3)),
            num_rounds=int(payload.get("num_rounds", 4)),
            local_steps=int(payload.get("local_steps", 5)),
            lr=float(payload.get("lr", 5e-4)),
            event_log=event_log,
            artifact_store=artifact_store,
            model_name=model_name,
            seq_len=int(mc.get("seq_len", 64)),
            seed=int(payload.get("seed", 0)),
            # tests can pass a token-id list here to skip the tokenizer;
            # a .txt path also works; omit for the vendored corpus.
            corpus_path=mc.get("token_ids") or mc.get("corpus_path"),
            outcome_log=training_outcomes,
        )
        training_sessions.register(session_id, session)
    else:
        dataset_factory = None
        if payload.get("problem") == "telecom_congestion":
            # The concrete telecom demo: N cell towers, each with its own
            # (synthetic, illustrative — see tron/training/telecom_data.py's
            # docstring) traffic pattern, predicting next-interval
            # congestion tier. Everything downstream of this hook — the
            # wire protocol, the spine, the Grid, outcome scoring — is the
            # exact same machinery every other session on this endpoint
            # uses; only the data differs.
            from tron.training.telecom_data import build_tower_problem
            dataset_factory = build_tower_problem

        session = _bad_request_on_valueerror(
            training_sessions.create,
            session_id,
            num_shards=int(payload.get("num_shards", 4)),
            num_rounds=int(payload.get("num_rounds", 6)),
            local_steps=int(payload.get("local_steps", 10)),
            lr=float(payload.get("lr", 0.3)),
            event_log=event_log,
            artifact_store=artifact_store,
            model_kind=model_kind,
            model_config=payload.get("model_config"),
            dataset_config=payload.get("dataset_config"),
            skew=float(payload.get("skew", 0.9)),
            shard_seed=int(payload.get("shard_seed", 1)),
            outcome_log=training_outcomes,
            dataset_factory=dataset_factory,
        )

    out = session.status()
    out["model_config"] = session.model_config
    return out


@app.get("/training/session/{session_id}", dependencies=[Depends(_require_training_auth)])
def get_training_session(session_id: str):
    session = _training_session_or_404(session_id)
    out = session.status()
    out["model_config"] = session.model_config
    return out


@app.get("/training/session/{session_id}/shard/{shard_idx}/data", dependencies=[Depends(_require_training_auth)])
def get_training_shard_data(session_id: str, shard_idx: int):
    session = _training_session_or_404(session_id)
    from fastapi.responses import Response
    blob = _bad_request_on_valueerror(session.shard_data, shard_idx)
    return Response(content=blob, media_type="application/octet-stream")


@app.get("/training/session/{session_id}/round/{round_idx}/init", dependencies=[Depends(_require_training_auth)])
def get_training_round_init(session_id: str, round_idx: int, shard: int):
    session = _training_session_or_404(session_id)
    from fastapi.responses import Response
    blob = _bad_request_on_valueerror(session.round_init, round_idx, shard)
    if blob is None:
        return Response(status_code=202)
    return Response(content=blob, media_type="application/octet-stream")


@app.post("/training/session/{session_id}/round/{round_idx}/shard/{shard_idx}", dependencies=[Depends(_require_training_auth)])
async def submit_training_round(session_id: str, round_idx: int, shard_idx: int, request: Request, node_id: str = None):
    session = _training_session_or_404(session_id)
    blob = await request.body()
    return _bad_request_on_valueerror(session.submit_round, round_idx, shard_idx, blob, node_id=node_id)


@app.get("/training/session/{session_id}/result", dependencies=[Depends(_require_training_auth)])
def get_training_result(session_id: str):
    session = _training_session_or_404(session_id)
    res = session.result()
    if res is None:
        from fastapi.responses import Response
        return Response(status_code=202)
    return res


@app.get("/training/outcomes", dependencies=[Depends(_require_training_auth)])
def get_training_outcomes():
    """Every finished training run scored by capability gained (held-out
    accuracy delta vs. the untrained shared init) per unit of compute
    spent (total local SGD steps). Feeds tron/orchestrator/outcomes.py."""
    if training_outcomes is None:
        return {"outcomes": [], "note": "tron.orchestrator.outcomes unavailable"}
    outcomes = [o.to_dict() for o in training_outcomes.outcomes]
    for o in outcomes:
        gain, cost = o["actual_capability_gain"], o["actual_cost"]
        o["capability_per_compute"] = (gain / cost) if cost else 0.0
    return {
        "outcomes": outcomes,
        "count": len(outcomes),
        "total_capability_gain": sum(o["actual_capability_gain"] for o in outcomes),
        "total_compute": sum(o["actual_cost"] for o in outcomes),
    }


# =========================
# NEXT JOB (scheduling)
# =========================

def _claim_job(worker_name: str, job: dict) -> str:
    """Shared bookkeeping once a specific job has been chosen for a
    specific worker — caller must already hold `lock`. Returns job_id."""
    job_id = job["id"]
    job_store[job_id]["status"] = "running"
    # Fit, then place: both hand-out paths (the match cycle and /next_job's
    # own fallback) end here, so this is the one place the chosen precision
    # is fixed. It rides on the job to the worker, which exposes it to the
    # job's code (tron.fit.load_model). memory_fits already guaranteed some
    # precision fits this worker; if free memory changed in between, fall
    # back to the smallest precision rather than send no plan at all.
    job.pop("fit", None)
    if is_shrinkable(job):
        choice = best_fit(job, worker_name, workers[worker_name], topology)
        if choice is not None:
            job["fit"] = choice.to_dict()
        else:
            dtype, gb = precision_ladder(job)[-1]
            job["fit"] = {"dtype": dtype, "memory_gb": gb, "steps_down": len(precision_ladder(job)) - 1,
                          "note": "no precision passed the fit check at claim time; using the smallest"}
        job_store[job_id]["fit"] = dict(job["fit"])
    workers[worker_name]["status"] = "busy"
    workers[worker_name]["load"] += job.get("memory_gb", 1)
    # What this placement predicted, captured at the moment the decision
    # was made rather than reconstructed afterwards — a prediction scored
    # against history that has since been updated by the job's own run
    # would be marking its own homework. /complete reads this back and
    # files one predicted-vs-actual row (see _record_cost_outcome).
    # None/absent for work this deployment has never run, which is the
    # honest common case early on and why the calibration report leads
    # with coverage rather than error.
    prediction = runtime_history.predict(
        job.get("fn_hash") or "", worker_name,
        plan=(job.get("fit") or {}).get("dtype"),
    )
    if prediction is not None:
        running_prediction = prediction.to_dict()
        running_prediction["cost_usd"] = _rate_card().cost_usd(worker_name, prediction.seconds)
        job_store[job_id]["predicted"] = dict(running_prediction)
    else:
        running_prediction = None

    running_jobs[job_id] = {
        "worker": worker_name,
        "start_time": time.time(),
        "job": job,
        "cost_prediction": running_prediction,
    }
    # Phase 2c/load-shaper: this job's inputs are now on the wire to this
    # worker. Idempotent with any reservation _run_match_cycle already made.
    load_shaper.reserve(worker_name, job_id, job.get("transfer_bytes", 0))
    return job_id


@app.get("/next_job/{worker_name}")
def next_job(worker_name: str, request: Request):
    """Hand this worker its next job.

    Authenticated as of the pilot-blocker fixes: this route handed out the
    job's `function` payload — the submitter's own cloudpickled code and
    arguments — to anyone who knew a worker's name, with no credential of
    any kind. Worse than a read: the job is *claimed* by the call, so a
    stranger polling this URL both reads the customer's code and stops the
    real worker from ever running it, silently.
    """
    _require_worker_auth(worker_name, request)

    claimed_job = None
    scale_state = None
    best_score = None

    with lock:

        if worker_name not in workers:
            return {"job": None}

        worker_tenant = workers[worker_name].get("tenant_id", DEFAULT_TENANT_ID)

        # Phase 2b: if the periodic match step (tron/spine/matcher.py)
        # already decided this worker should get a specific job — having
        # considered it against every other idle worker and every queued
        # job at once — honor that instead of re-deciding locally. This
        # is the actual fix for the limitation Phase 2a documented:
        # per-worker argmax alone can never compare two workers' scores
        # for the same job, because each worker's /next_job call only
        # ever sees its own queue view.
        matched = pending_assignment.pop(worker_name, None)
        # Defense in depth: _run_match_cycle groups by tenant before ever
        # calling the matcher, so this should never actually mismatch —
        # but a job this consequential (a different tenant's code running
        # on this worker) is worth checking again here rather than only
        # trusting the one place upstream that's supposed to prevent it.
        if matched is not None and matched.get("tenant_id", DEFAULT_TENANT_ID) != worker_tenant:
            job_queue.append(matched)
            matched = None
        if matched is not None:
            claimed_job = matched
            job_id = _claim_job(worker_name, claimed_job)
        else:
            if not job_queue:
                return {"job": None}

            worker = workers[worker_name]
            scale_state = swarm.should_scale(len(job_queue))
            shaped = load_shaper.reshape(job_queue, workers, topology)

            best_job = None
            best_index = None
            best_score = -999

            for i, entry in enumerate(shaped):

                job = entry["job"]

                if entry.get("delay") == 1:
                    continue

                if job.get("tenant_id", DEFAULT_TENANT_ID) != worker_tenant:
                    continue

                try:
                    decision = global_brain.decide(job_queue, workers, job, worker_name=worker_name)
                    score = decision.get("score", 0)
                except Exception:
                    score = job.get("priority", 1)

                if scale_state == "SCALE_UP":
                    score += 2
                elif scale_state == "SCALE_DOWN":
                    score -= 0.5

                gpu_bonus = 1.5 if worker.get("gpu") else 1.0
                memory_factor = max(0.5, 1.0 - worker.get("load", 0) * 0.1)

                score *= gpu_bonus * memory_factor
                score -= job.get("memory_gb", 1) * 0.2

                if score > best_score:
                    best_score = score
                    best_job = job
                    best_index = i

            if best_job is None:
                return {"job": None}

            job_queue.pop(best_index)
            claimed_job = best_job
            job_id = _claim_job(worker_name, claimed_job)

    event_log.append(job_id, "assigned", {"node_id": worker_name})
    emit(job_id, "started", {
        "worker": worker_name,
        "task_type": claimed_job.get("task_type"),
        "swarm_state": scale_state,
        "score": best_score,
        "source": "matched" if scale_state is None else "local",
        "fit": claimed_job.get("fit"),
    })

    return {
        "job": claimed_job,
        "swarm_state": scale_state,
    }

# =========================
# COMPLETE JOB
# =========================

@app.post("/complete/{job_id}")
def complete(job_id: str, result: dict, request: Request):
    """Record a finished job's result.

    Authenticated *by ownership* as of the pilot-blocker fixes. This route
    had no access control at all, so anyone could post any payload for any
    job id and the submitter's /status call would hand it back as the
    genuine result — reproduced against the running app. A token alone
    wouldn't be enough either: the right question is not "is this caller a
    worker" but "is this caller *the* worker this job was given to," so
    the owner is read out of `running_jobs` and only that worker's own
    registration token is accepted.

    A result for a job that no worker currently holds is refused with a
    409 rather than accepted. That is the forgery case, and it is also the
    stale case: if the watchdog already requeued this job because its
    worker went silent, another worker owns it now, and a late result from
    the presumed-dead one must not overwrite the one that is actually
    coming. The submitter still gets a real result from the live holder.
    """
    runtime = 0
    worker_name = None
    # The running_jobs entry, captured before it is deleted below: it
    # carries whatever the placement predicted about this job, which
    # _record_cost_outcome compares against what actually happened.
    claimed = None

    if isinstance(result, dict) and "result" in result and len(result) == 1:
        # Workers currently wrap payloads as {"result": actual_result}
        result = result["result"]

    with lock:
        if job_id not in job_store:
            return {"ok": False}
        running = running_jobs.get(job_id)
        owner = None if running is None else running.get("worker")

    if owner is None:
        raise HTTPException(
            status_code=409,
            detail="job is not currently assigned to any worker — nothing to complete",
        )
    _require_worker_auth(owner, request)

    with lock:

        if job_id not in job_store:
            return {"ok": False}

        if job_id in running_jobs:
            runtime = time.time() - running_jobs[job_id]["start_time"]
            worker_name = running_jobs[job_id]["worker"]
            claimed = dict(running_jobs[job_id])

        result_bytes = json.dumps(result, default=str).encode("utf-8")
        output_artifact = artifact_store.put(result_bytes)

        job_store[job_id].update({
            "status": "completed",
            "result": result,
            "runtime": runtime,
            "output_hash": output_artifact.artifact_id,
            # Who actually ran it — not retained anywhere else once
            # running_jobs[job_id] is deleted below. /verify reads this to
            # know which machine a replica must specifically avoid.
            "worker": worker_name,
        })
        job_store[job_id].pop("hung_warning", None)

        if worker_name:
            workers[worker_name]["status"] = "idle"
            workers[worker_name]["load"] = max(
                0,
                workers[worker_name]["load"]
                - running_jobs[job_id]["job"]["memory_gb"]
            )

            del running_jobs[job_id]

    # NB: deliberately no load_shaper.release() here — the window is a
    # link cooldown that ages out on its own, not tied to job completion
    # (see tron_runtime/load_shaper.py).

    _record_cost_outcome(job_id, worker_name, runtime, claimed)

    emit(job_id, "completed", {
        "runtime": runtime,
        "output_hash": output_artifact.artifact_id,
    })

    return {"ok": True}


def _record_cost_outcome(job_id: str, worker_name, runtime, claimed) -> None:
    """Feed this finished job into the cost model: one real runtime
    observation, and one predicted-vs-actual row for the placement.

    This is the half of the loop that was missing entirely — actuals were
    recorded richly (runtime, output hash, every state transition) and
    nothing was ever compared against a prediction for a placement TRON
    actually made (writeup/product-readiness-audit.md, capability 6).

    Everything here is best-effort and must never fail a completion: a job
    really did finish, and losing the bookkeeping is strictly better than
    losing the result. A runtime of 0 (the worker entry was already gone,
    so none could be measured) is not recorded at all rather than recorded
    as instant — see RuntimeHistory.record.
    """
    try:
        if not worker_name or not runtime or runtime <= 0:
            return
        with lock:
            stored = job_store.get(job_id) or {}
            fn_hash = stored.get("fn_hash") or ""
            tenant_id = stored.get("tenant_id", DEFAULT_TENANT_ID)
        if not fn_hash:
            return

        # The execution plan this ran under, if something chose one. Read
        # defensively: the "fit, then place" work that sets it is a
        # separate change, and nothing here requires it to exist.
        claimed = claimed or {}
        plan = (claimed.get("fit") or {}).get("dtype")
        # What the placement predicted, stashed on the running_jobs entry
        # when the job was claimed. Absent for a job placed before any
        # history existed — which is the honest common case early on, and
        # is why the calibration report leads with coverage.
        prediction = claimed.get("cost_prediction") or {}

        runtime_history.record(fn_hash, worker_name, runtime, plan=plan)

        card = _rate_card()
        calibration_log.record(CalibrationRecord(
            job_id=job_id,
            worker_name=worker_name,
            fn_hash=fn_hash,
            predicted_seconds=prediction.get("seconds"),
            actual_seconds=float(runtime),
            predicted_cost_usd=prediction.get("cost_usd"),
            # Actual cost is the declared rate applied to the real
            # duration. None when the machine has no rate — an unpriced
            # run cost an unknown amount, not nothing.
            actual_cost_usd=card.cost_usd(worker_name, runtime),
            basis=prediction.get("basis"),
            timestamp=time.time(),
            plan=plan,
            tenant_id=tenant_id,
        ))

        try:
            runtime_history.save()
            calibration_log.save()
        except Exception:
            pass  # in-memory state is still correct; durability is not worth a 500
    except Exception:
        pass


@app.post("/complete_job")
def complete_job(payload: dict, request: Request):
    """Compatibility alias taking the job id in the body. Same ownership
    authentication as /complete/{job_id} — it forwards to it."""
    job_id = payload.get("job_id")
    result = payload.get("result", {})
    if not job_id:
        return {"ok": False, "error": "missing job_id"}
    return complete(job_id, result, request)


@app.post("/verify/{job_id}", dependencies=[Depends(_require_api_auth)])
def verify(job_id: str, tenant_id: str = Depends(_resolve_tenant)):
    """Is this already-completed job's result corroborated by a second,
    independent machine?

    This is the real, closeable half of the problem Gensyn's own founder
    named as the hard one in decentralized compute: "the hard problem is
    not finding GPUs; the hard problem is trusting their output." TRON
    cannot make a stranger's machine honest. What it can do, because every
    result already flows through the same content-addressed artifact
    store everything else here does, is run the identical, unmodified
    work again on a *different* machine and say whether the two machines
    agree bit-for-bit — which is the actual question a submitter who
    doesn't trust the fleet is asking.

    Idempotent: the first call submits the real replica job (through
    `_submit_job`, the exact path a normal submission takes — not a
    second, hand-written copy of it); every call after that, until the
    replica finishes, reports the same pending state instead of
    submitting another one. Scoped to the same tenant as the original job
    throughout — a verification replica never crosses the tenant boundary
    /submit itself enforces, and its `denied_workers` is how it is kept
    off the very machine being checked.
    """
    original = _job_for_tenant(job_id, tenant_id)
    if original.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="job not found")
    if original.get("status") != "completed":
        return {"status": "not_yet_completed", "job_status": original.get("status")}

    original_worker = original.get("worker")
    fn_hash = original.get("fn_hash")
    if not original_worker or not fn_hash:
        # A job finished before this field existed (restored from an old
        # spine log, say) — nothing to meaningfully exclude or re-run.
        return {"status": "cannot_verify", "reason": "no recorded worker or function for this job"}

    replica_id = verification_jobs.get(job_id)
    if replica_id is None:
        try:
            function_payload = artifact_store.get(fn_hash).decode("utf-8")
        except Exception as exc:  # noqa: BLE001 — report, don't 500
            return {"status": "cannot_verify", "reason": f"original function payload unavailable: {exc}"}
        submitted = _submit_job({
            "function": function_payload,
            "priority": 5,
            "denied_workers": [original_worker],
        }, tenant_id)
        if "job_id" not in submitted:
            return {"status": "cannot_verify", "reason": submitted.get("error", "replica submission failed")}
        replica_id = submitted["job_id"]
        verification_jobs[job_id] = replica_id
        emit(job_id, "verification_started", {"replica_job_id": replica_id, "original_worker": original_worker})

    replica = job_store.get(replica_id, {})
    if replica.get("status") != "completed":
        return {
            "status": "verifying",
            "replica_job_id": replica_id,
            "replica_status": replica.get("status", "unknown"),
        }

    agree = replica.get("output_hash") == original.get("output_hash")
    verdict = {
        "status": "verified" if agree else "disagreement",
        "agree": agree,
        "original_worker": original_worker,
        "replica_worker": replica.get("worker"),
        "original_output_hash": original.get("output_hash"),
        "replica_output_hash": replica.get("output_hash"),
    }
    # Recorded on the original job (not the replica) so a later /status
    # call on the id the submitter already has shows the verdict too,
    # and emitted onto the spine either way — a disagreement especially
    # must be visible to an operator, not just returned once to whoever
    # happened to call /verify.
    job_store[job_id]["verification"] = verdict
    emit(job_id, "verified" if agree else "verification_mismatch", verdict)
    return verdict

# =========================
# MATCH LOOP (Phase 2b): periodic global assignment
# =========================

def _run_match_cycle():
    """One pass of the match step — separated from _match_loop's sleep
    loop so it can be invoked directly (tests) as well as periodically
    (the real server).

    Real bug found running this against genuinely separate machines over
    a real network, not caught by any localhost test: a worker that
    registered once and then never heartbeated again (dead process, lost
    connection — exactly what happens on a real unreliable network) keeps
    status "idle" forever, since only the watchdog clears staleness and
    it only ever looks at *busy* workers. That stale-but-"idle" worker
    was then not just eligible for matching but *favored* — it has no
    measured latency, and unmeasured latency costs zero penalty in
    GlobalDecisionBrain.decide, so it out-scored a real, responsive
    worker with real (nonzero) measured latency. A job got assigned to a
    worker that would never poll for it again, and sat there
    indefinitely — silent, no error, nothing in any log to point at it.
    Filtering to workers with a recent heartbeat closes this.
    """
    with lock:
        if not job_queue:
            return
        now = time.time()
        idle_workers = {
            name: w for name, w in workers.items()
            if w.get("status") == "idle"
            and name not in pending_assignment
            and (now - w.get("last_heartbeat", 0)) <= HEARTBEAT_TIMEOUT_SECONDS
        }
        if not idle_workers:
            return

        # Multi-tenant isolation: match within each tenant's own jobs and
        # workers only — tenant A's job must never be matched to tenant
        # B's worker. Grouping first and calling the existing matcher once
        # per group keeps tron/spine/matcher.py itself untouched; jobs and
        # workers with no tenant configured (TRON_TENANTS unset) all fall
        # into one DEFAULT_TENANT_ID group, identical to the original
        # single-tenant behavior.
        jobs_by_tenant = defaultdict(list)
        for job in job_queue:
            jobs_by_tenant[job.get("tenant_id", DEFAULT_TENANT_ID)].append(job)
        workers_by_tenant = defaultdict(dict)
        for name, w in idle_workers.items():
            workers_by_tenant[w.get("tenant_id", DEFAULT_TENANT_ID)][name] = w

        assignments = []
        detail_by_job_id = {}
        for tenant_id, tenant_jobs in jobs_by_tenant.items():
            tenant_workers = workers_by_tenant.get(tenant_id)
            if not tenant_workers:
                continue
            tenant_assignments, tenant_detail = match_jobs_to_workers_with_detail(
                tenant_jobs, tenant_workers, topology, outcome_log=training_outcomes,
                rate_card=_rate_card(), runtime_history=runtime_history,
                cost_penalty_weight=COST_PENALTY_WEIGHT,
            )
            assignments.extend(tenant_assignments)
            detail_by_job_id.update(tenant_detail)

        # Audit item 8 (writeup/product-readiness-audit.md, section E.3):
        # the score breakdown that actually decided a placement, collected
        # under the lock and emitted as a spine event outside it (same
        # split as newly_unschedulable below) only for a job that actually
        # clears the load-shaper and lands in pending_assignment — a
        # decision the shaper vetoes this cycle isn't the real decision.
        newly_placed = []
        for job_id, worker_name in assignments:
            index = next((i for i, j in enumerate(job_queue) if j["id"] == job_id), None)
            if index is None:
                continue  # already claimed by a worker's own /next_job call in the meantime
            job = job_queue[index]
            # load-shaper: don't pile a transfer onto a worker whose
            # measured downlink is already saturated this window — leave
            # the job queued for a later cycle. No-op when bandwidth is
            # unmeasured or the job declares no transfer_bytes.
            if not load_shaper.can_accept(worker_name, job.get("transfer_bytes", 0), topology):
                continue
            job_queue.pop(index)
            pending_assignment[worker_name] = job
            job.pop("unschedulable_reason", None)
            if job_id in job_store:
                job_store[job_id].pop("unschedulable_reason", None)
            load_shaper.reserve(worker_name, job_id, job.get("transfer_bytes", 0))
            if job_id in detail_by_job_id:
                newly_placed.append((job_id, detail_by_job_id[job_id]))

        # Explain anything the hard gates rejected everywhere. A job that
        # no worker can run used to sit in the queue indefinitely beside
        # idle workers with nothing — no error, no event, no field —
        # saying why; see tron/spine/matcher.py's infeasibility_reason.
        # Collected under the lock, emitted outside it (emit() takes the
        # same lock).
        newly_unschedulable = []
        for job in job_queue:
            tenant_workers = workers_by_tenant.get(job.get("tenant_id", DEFAULT_TENANT_ID)) or {}
            if not tenant_workers:
                continue
            reasons = {
                name: infeasibility_reason(
                    job, name, w, topology,
                    rate_card=_rate_card(), runtime_history=runtime_history,
                )
                for name, w in tenant_workers.items()
            }
            if not all(reasons.values()):
                # At least one idle worker could take it — it's merely
                # waiting its turn (or held by the load shaper), which is
                # not the same thing as unrunnable.
                job.pop("unschedulable_reason", None)
                if job["id"] in job_store:
                    job_store[job["id"]].pop("unschedulable_reason", None)
                continue
            summary = "; ".join(f"{name}: {reason}" for name, reason in sorted(reasons.items()))
            if job.get("unschedulable_reason") == summary:
                continue  # already reported this exact state; don't re-emit every cycle
            job["unschedulable_reason"] = summary
            if job["id"] in job_store:
                job_store[job["id"]]["unschedulable_reason"] = summary
            newly_unschedulable.append((job["id"], summary, len(tenant_workers)))

    for job_id, summary, worker_count in newly_unschedulable:
        emit(job_id, "unschedulable", {"reason": summary, "idle_workers_considered": worker_count})

    for job_id, detail in newly_placed:
        emit(job_id, "placement_decided", detail)


def _restore_state_from_spine() -> dict:
    """Rebuild the job queue and job store from the durable event log.

    Blocker 4 from writeup/product-readiness-audit.md. job_queue,
    job_store, workers, running_jobs and pending_assignment are plain
    module-level Python objects, and nothing ever read the event log back
    at startup — so a master restart (a redeploy, an OOM, a free-tier
    spin-down) silently lost every queued job, every job in flight, and
    every result a submitter hadn't polled yet. /status for a job that
    existed a minute earlier returned nothing. The log's own docstring
    already claimed to be "the one that survives a restart and is what
    recovery/replay reads from"; it delivered replay and audit, not
    recovery. This is the missing half.

    What comes back:

    - A job that reached completed/failed is restored with its result,
      read back out of the content-addressed artifact store by the
      output_hash the log recorded. A submitter polling /status across a
      restart gets its real answer instead of a 'never heard of it'.
    - A job that was queued, assigned, running or requeued goes back on
      the queue to run again, with its function payload re-read from the
      artifact store by fn_hash and its requirements from the queued
      event's metadata. Its original job_id is preserved, so the
      submitter's existing MagicFuture resolves normally.

    What deliberately does not come back: `workers` and `running_jobs`.
    Every worker's auth token was issued by the process that just died,
    and worker.py now re-registers when the master answers 404, so the
    pool reassembles itself from the live machines rather than from a
    record of machines that may no longer exist. Which means anything
    that was mid-flight has to run again — at-least-once, the same
    guarantee the watchdog's requeue path already gives.

    Only tasks whose `queued` event carries `metadata.source == "submit"`
    are considered, so a distributed-training session's tasks (which
    share this log) are replayed by the Grid but never resurrected as
    jobs.

    Called from __main__, not at import. The same reasoning as the
    watchdog and match threads: importing the ASGI app for a test must
    not start resurrecting whatever is in the ambient spine directory.
    """
    summary = {"completed": 0, "requeued": 0, "unrecoverable": 0}
    try:
        tasks = event_log.snapshot()
    except Exception as exc:  # a corrupt or unreadable log must not stop the server booting
        print(f"[TRON] could not read the spine log to restore state: {exc}")
        return summary

    requeued_ids = []
    for task_id, task in tasks.items():
        metadata = task.metadata or {}
        if metadata.get("source") != "submit":
            continue

        # Idempotent: a job this process already knows about is left alone.
        # Without this, a restart loop (or any second call) would multiply
        # the queue — the same work re-derived once per attempt.
        with lock:
            if task_id in job_store:
                continue

        tenant_id = metadata.get("tenant_id", DEFAULT_TENANT_ID)
        submitted_at = metadata.get("submitted_at", time.time())

        if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            entry = {
                "id": task_id,
                "status": "completed",
                "submitted_at": submitted_at,
                "fn_hash": task.fn_hash,
                "tenant_id": tenant_id,
            }
            if task.output_hash:
                entry["output_hash"] = task.output_hash
                try:
                    entry["result"] = json.loads(artifact_store.get(task.output_hash))
                except Exception:
                    # The event says it completed, so report that honestly
                    # even when the payload itself can't be read back.
                    entry["result"] = {
                        "status": "error",
                        "error": "result artifact missing or unreadable after a master restart",
                    }
            with lock:
                job_store[task_id] = entry
            summary["completed"] += 1
            continue

        if not task.fn_hash or not artifact_store.exists(task.fn_hash):
            summary["unrecoverable"] += 1
            continue
        try:
            function = artifact_store.get(task.fn_hash).decode("utf-8")
        except Exception:
            summary["unrecoverable"] += 1
            continue

        job = {
            "id": task_id,
            "tenant_id": tenant_id,
            "task_type": metadata.get("task_type", "remote"),
            "prompt": metadata.get("prompt", ""),
            "priority": int(metadata.get("priority", 1)),
            "gpu": bool(metadata.get("gpu", False)),
            "memory_gb": float(metadata.get("memory_gb", 1) or 1),
            "submitted_at": submitted_at,
            "function": function,
            "fn_hash": task.fn_hash,
            "compute_weight": metadata.get("compute_weight", 1),
            "transfer_bytes": float(metadata.get("transfer_bytes", 0) or 0),
            "required_memory_gb": float(metadata.get("required_memory_gb", 0) or 0),
            "memory_by_dtype_gb": sanitize_memory_by_dtype(metadata.get("memory_by_dtype_gb")),
            "max_cost_usd": float(metadata.get("max_cost_usd", 0) or 0),
            "allowed_sites": sanitize_str_list(metadata.get("allowed_sites")),
            "denied_sites": sanitize_str_list(metadata.get("denied_sites")),
            "allowed_countries": sanitize_str_list(metadata.get("allowed_countries")),
            "denied_providers": sanitize_str_list(metadata.get("denied_providers")),
            "denied_workers": sanitize_str_list(metadata.get("denied_workers")),
            "model": str(metadata.get("model") or "")[:200],
            "requeue_count": int(metadata.get("requeue_count", 0)),
        }
        with lock:
            job_queue.append(job)
            job_store[task_id] = {
                "id": task_id,
                "status": "queued",
                "submitted_at": submitted_at,
                "fn_hash": task.fn_hash,
                "tenant_id": tenant_id,
            }
        summary["requeued"] += 1
        requeued_ids.append(task_id)

    # Record the resurrection in the log itself, outside the lock (emit
    # takes it). A task that read RUNNING is genuinely queued again now,
    # and the log should say so rather than leaving a dangling "started"
    # as the last word on it.
    for task_id in requeued_ids:
        emit(task_id, "requeued", {"reason": "master_restart"})

    if any(summary.values()):
        print(
            f"[TRON] restored from the spine log: {summary['requeued']} job(s) requeued, "
            f"{summary['completed']} finished result(s), {summary['unrecoverable']} unrecoverable"
        )
    return summary


def _match_loop():
    """Run _run_match_cycle on a fixed interval. Anything it decides is
    placed in `pending_assignment` and served the next time that worker
    calls /next_job — see the comment there for why this exists
    (per-worker argmax alone can't do cross-worker arbitration).
    """
    while True:
        time.sleep(MATCH_INTERVAL_SECONDS)
        _run_match_cycle()


# =========================
# WATCHDOG: recover work from dead workers via the spine
# =========================

def _detect_hung_jobs():
    """Flag a job whose worker is still heartbeating normally -- so the
    dead-worker branch in _run_watchdog_cycle will never catch it -- but
    has reported the same job active for longer than
    JOB_RUNTIME_DEADLINE_SECONDS. Audit item 12
    (writeup/product-readiness-audit.md), left open at the time: "detect
    the hung-but-heartbeating worker... compare active_job_id duration
    against a per-job deadline on the master, not only inside the
    worker."

    Deliberately detection only, not remediation: the master has no
    mechanism to kill another process's stuck job, and requeuing it here
    would risk the exact duplicate-execution hazard the dead-worker
    path's MAX_JOB_REQUEUE_ATTEMPTS cap exists to bound -- except with a
    weaker signal (a live heartbeat, not a confirmed-dead worker) backing
    the decision. This surfaces the distinction an operator currently has
    no way to make -- "is this job just slow, or is the worker stuck" --
    the same "a reason on the job, not silence" pattern this file already
    uses for an unschedulable job.
    """
    now = time.time()
    newly_hung = []
    with lock:
        for job_id, running in list(running_jobs.items()):
            worker_name = running.get("worker")
            worker = workers.get(worker_name)
            if worker is None or worker.get("status") != "busy":
                continue
            if now - worker.get("last_heartbeat", now) > HEARTBEAT_TIMEOUT_SECONDS:
                continue  # stale heartbeat — the dead-worker branch owns this case
            if worker.get("active_job_id") != job_id:
                continue  # the worker itself no longer claims to be on this job
            elapsed = now - running["start_time"]
            if elapsed <= JOB_RUNTIME_DEADLINE_SECONDS:
                continue
            summary = (
                f"{worker_name} has been heartbeating normally while reporting job "
                f"{job_id} active for {elapsed:.0f}s, past the "
                f"{JOB_RUNTIME_DEADLINE_SECONDS:.0f}s deadline -- it may be stuck, or "
                f"this job is genuinely this slow; the master cannot tell the two "
                f"apart from here"
            )
            if job_id in job_store and job_store[job_id].get("hung_warning") == summary:
                continue  # already reported this exact state; don't re-emit every cycle
            if job_id in job_store:
                job_store[job_id]["hung_warning"] = summary
            newly_hung.append((job_id, worker_name, elapsed))

    for job_id, worker_name, elapsed in newly_hung:
        event_log.append(job_id, "suspected_hung", {
            "worker": worker_name,
            "runtime_seconds": elapsed,
            "deadline_seconds": JOB_RUNTIME_DEADLINE_SECONDS,
        })


def _run_watchdog_cycle():
    """One pass of the watchdog -- separated from _watchdog_loop's sleep
    loop so it can be invoked directly (tests) as well as periodically
    (the real server), same split as _run_match_cycle/_match_loop."""
    _detect_hung_jobs()

    now = time.time()
    with lock:
        dead = [
            name for name, w in workers.items()
            if now - w.get("last_heartbeat", now) > HEARTBEAT_TIMEOUT_SECONDS
            and w.get("status") == "busy"
        ]

    for worker_name in dead:
        # Mark the worker offline *before* requeuing its orphaned
        # jobs, not after. recover_orphaned_tasks reads the event
        # log's own task state, not workers[worker_name]["status"],
        # so this order has no effect on which tasks get recovered --
        # but it closes a real, previously-unnoticed window where a
        # job was already observably back in the queue while the
        # worker it was recovered from still read "busy" (found via a
        # genuine, if intermittent, CI failure in
        # tests/test_pool_reliability.py, not a hypothetical).
        with lock:
            if worker_name in workers:
                workers[worker_name]["status"] = "offline"

        orphaned = event_log.recover_orphaned_tasks(worker_name)
        for task in orphaned:
            job_id = task.task_id
            with lock:
                running = running_jobs.pop(job_id, None)
                job = running["job"] if running is not None else None
                requeue_count = (job.get("requeue_count", 0) + 1) if job is not None else None
                gave_up = job is not None and requeue_count > MAX_JOB_REQUEUE_ATTEMPTS
                if gave_up:
                    if job_id in job_store:
                        job_store[job_id]["status"] = "completed"
                        job_store[job_id]["result"] = {
                            "status": "error",
                            "error": (
                                f"gave up after {MAX_JOB_REQUEUE_ATTEMPTS} requeue(s) -- "
                                f"every worker assigned this job died before completing it"
                            ),
                        }
                        job_store[job_id].pop("hung_warning", None)
                else:
                    if job_id in job_store:
                        job_store[job_id]["status"] = "queued"
                        job_store[job_id].pop("hung_warning", None)
                    if job is not None:
                        job["requeue_count"] = requeue_count
                        job_queue.append(job)
            # dead worker — its in-flight transfer isn't happening;
            # free the window budget so a live worker can take the job.
            load_shaper.release(job_id)
            if gave_up:
                event_log.append(job_id, "failed", {
                    "reason": "max_requeue_attempts_exceeded", "dead_node": worker_name,
                })
            else:
                event_log.append(job_id, "requeued", {"reason": "node_timeout", "dead_node": worker_name})


def _watchdog_loop():
    while True:
        time.sleep(5)
        _run_watchdog_cycle()

# =========================
# STREAM
# =========================

@app.get("/stream/{job_id}", dependencies=[Depends(_require_api_auth)])
async def stream(job_id: str, tenant_id: str = Depends(_resolve_tenant)):
    """Server-sent events for one job.

    This was wide open: the live event stream of any job — including its
    worker names, timings and completion payload hashes — was readable by
    anyone with the id. It now requires the same tenant key as /status and
    refuses another tenant's job the same way, by not confirming it
    exists.
    """
    job = job_store.get(job_id)
    if job is not None and job.get("tenant_id", DEFAULT_TENANT_ID) != tenant_id:
        raise HTTPException(status_code=404, detail="not_found")

    async def generator():

        last_seen = 0

        yield "retry: 1000\n\n"

        while True:

            events = stream_engine.get(job_id)

            while last_seen < len(events):
                yield f"data: {json.dumps(events[last_seen])}\n\n"
                last_seen += 1

            yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"

            if any(e["type"] == "completed" for e in events):
                break

            await asyncio.sleep(1)

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
    }
    return StreamingResponse(generator(), media_type="text/event-stream", headers=headers)

# =========================
# STATUS / RESULT
# =========================

def _job_for_tenant(job_id: str, tenant_id: str) -> dict:
    """A job's status/result — but only to the tenant that submitted it.
    Returns the same "not_found" shape for a job that genuinely doesn't
    exist and one that belongs to someone else, so this never confirms
    another tenant's job id even exists."""
    job = job_store.get(job_id)
    if job is None or job.get("tenant_id", DEFAULT_TENANT_ID) != tenant_id:
        return {"status": "not_found"}
    return job


@app.get("/status/{job_id}", dependencies=[Depends(_require_api_auth)])
def status(job_id: str, tenant_id: str = Depends(_resolve_tenant)):
    return _job_for_tenant(job_id, tenant_id)


@app.get("/result/{job_id}", dependencies=[Depends(_require_api_auth)])
def result(job_id: str, tenant_id: str = Depends(_resolve_tenant)):
    return _job_for_tenant(job_id, tenant_id)

# =========================
# START
# =========================

if __name__ == "__main__":
    host = os.environ.get("TRON_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("TRON_PORT", 9000)))
    reload_flag = os.environ.get("TRON_RELOAD", "false").lower() in ("1", "true", "yes", "on")
    print(f"TRON CORE STARTING on {host}:{port}")

    if _USE_FASTAPI:
        # Before accepting traffic: bring back whatever the previous
        # process was holding in memory when it stopped. See
        # _restore_state_from_spine -- a restart used to lose the whole
        # queue and every unpolled result.
        _restore_state_from_spine()
        watchdog_thread = threading.Thread(target=_watchdog_loop, daemon=True)
        watchdog_thread.start()
        match_thread = threading.Thread(target=_match_loop, daemon=True)
        match_thread.start()
        uvicorn.run(app, host=host, port=port, reload=reload_flag)
    else:
        class _SimpleHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/" or self.path == "":
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "TRON_CORE_ONLINE"}).encode())
                elif self.path.startswith("/health"):
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok"}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

        def run_simple_server(host, port):
            with socketserver.TCPServer((host, port), _SimpleHandler) as httpd:
                try:
                    httpd.serve_forever()
                except KeyboardInterrupt:
                    pass

        print("[TRON] FastAPI not available; running minimal fallback server.")
        print("Install full server with: pip install -r requirements.txt")
        run_simple_server(host, port)
