import hashlib
import multiprocessing
import os
import signal
import threading
import time
import uuid
import json
import subprocess
import traceback
from pathlib import Path

import requests

from tron.serializer import deserialize

# A submitted job's "function" is arbitrary code -- /submit never
# validates or sandboxes it, and execute_job previously ran it directly
# in this process with no limit. A job that hangs (bug or malice) could
# wedge this worker forever; one that leaks memory could OOM it. This
# is a first real guardrail, not a sandbox: it bounds wall-clock time
# and address-space size, but gives the job no less filesystem/network
# access than this worker process already has. Real isolation (seccomp,
# containers, a restricted user) is still open -- see ROADMAP.md.
JOB_TIMEOUT_SECONDS = float(os.environ.get("TRON_JOB_TIMEOUT_SECONDS", "300"))
JOB_MEMORY_LIMIT_MB = int(os.environ.get("TRON_JOB_MEMORY_LIMIT_MB", "2048"))


_MP_CONTEXT = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else None
# "fork" (default on Linux, this project's real deployment target -- see
# the Linode worker tests) duplicates this process's memory directly, so
# an arbitrary cloudpickled closure never needs pickling a second time.
# Windows has no "fork": its only start method ("spawn") re-pickles the
# target with the standard pickle module, which cannot handle a local
# closure (cloudpickle can, stdlib pickle can't) -- so on Windows this
# guardrail is skipped and the job runs in-process, same as before this
# change, with a one-time warning. Real workers run on Linux.
_warned_no_subprocess_isolation = False


def _run_job_in_subprocess(func, args, kwargs, result_queue):
    try:
        if JOB_MEMORY_LIMIT_MB > 0:
            try:
                import resource
                limit_bytes = JOB_MEMORY_LIMIT_MB * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except Exception:
                pass  # not available on this platform (e.g. Windows) -- time limit below still applies
        result_queue.put(("ok", func(*args, **kwargs)))
    except BaseException as exc:  # noqa: BLE001 - must report OOM/MemoryError too, not just Exception
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

# =========================
# INTEGRATED TRON LAYERS
# =========================
try:
    from tron.gpu import VirtualGPUCluster, VirtualGPUNode
    HAS_VGPU = True
except ImportError:
    HAS_VGPU = False

TRON_MASTER_URL = os.environ.get("TRON_MASTER_URL", "http://127.0.0.1:9000")
WORKER_NAME = os.environ.get("TRON_WORKER_NAME", f"worker-{uuid.uuid4().hex[:8]}")

# The cache file is scoped to (master URL, worker name) — a real bug hit
# during development, not a defensive guess: with a single fixed cache
# path, pointing this same worker at a *different* server reused a token
# issued by (and only meaningful to) the old one. The server didn't
# recognize it, so /heartbeat and /next_job silently failed forever
# (both swallow request errors) while the process kept "running" and
# printing nothing — it looked alive but had never actually registered.
_default_auth_token_file = Path.home() / f".tron_worker_auth_{hashlib.sha256((TRON_MASTER_URL + WORKER_NAME).encode()).hexdigest()[:16]}.json"
AUTH_TOKEN_FILE = Path(os.environ.get("TRON_AUTH_TOKEN_FILE", _default_auth_token_file))
LOCATION = os.environ.get("TRON_LOCATION", "self-hosted")
# Machine-readable placement axes (tron/spine/placement.py) — distinct
# from LOCATION above, which is a free-text display label. None (not
# guessed) unless the operator sets it: queue_server.py's
# /register_worker already turns a blank string into None the same way.
COUNTRY = os.environ.get("TRON_COUNTRY", "")
PROVIDER = os.environ.get("TRON_PROVIDER", "")

# GPU cluster instance for this worker
gpu_cluster = None


def detect_gpu():
    """Detect GPU hardware via nvidia-smi and register in vGPU cluster if available.

    Returns `vram_gb = None` and `cuda_cores = None` when there is no GPU,
    rather than the `1` and `1024` this used to invent. Those two numbers
    were not harmless placeholders: `register_worker` reported `vram_gb`
    as the worker's *total memory capacity*, so every CPU-only worker told
    the master it had 1GB regardless of the machine — and
    tron/spine/matcher.py's `memory_fits` is a hard feasibility gate, so
    any job declaring `required_memory_gb > 1` was permanently
    unschedulable on every CPU worker in the pool. It didn't fail; it sat
    in the queue forever next to idle workers, silently (reproduced in
    writeup/product-readiness-audit.md). `@tron.remote(memory_gb=...)`
    forwards that field, so the most natural thing a developer could
    write produced a job that never ran and never errored.

    `cuda_cores = 1024` was the same class of fiction, just cosmetic
    rather than load-bearing: a machine with no CUDA at all reported a
    plausible-looking core count to /workers and the Grid.
    """
    gpu_available = False
    gpu_name = None
    vram_gb = None
    cuda_cores = None


    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, timeout=5
        )
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if lines:
            first = lines[0].split(",")
            gpu_name = first[0].strip()
            vram_gb = max(1, int(float(first[1].split()[0]) / 1024)) if len(first) > 1 else 1
            gpu_available = True
            # Not a measurement: nvidia-smi doesn't report a core count, so
            # this is a typical-NVIDIA placeholder. Nothing in placement
            # reads it (tron/spine/matcher.py scores on priority, measured
            # latency, measured bandwidth and the memory gate) — it only
            # reaches /workers and the Grid as a display field. Left as a
            # number because tron/gpu/cluster.py sums it, but it should not
            # be treated as this GPU's real core count.
            cuda_cores = 4096
            
            # Register in vGPU cluster if available
            if HAS_VGPU:
                try:
                    global gpu_cluster
                    if gpu_cluster is None:
                        gpu_cluster = VirtualGPUCluster(cluster_name=f"tron-worker-{WORKER_NAME}")
                    
                    node_id = f"node-{WORKER_NAME}"
                    node = gpu_cluster.register_node(
                        node_id=node_id,
                        gpu_name=gpu_name,
                        vram_gb=vram_gb,
                        cuda_cores=cuda_cores,
                        network_bandwidth_gbps=1.0
                    )
                    print(f"[WORKER] ✓ GPU registered in vGPU cluster: {node_id}")
                except Exception as e:
                    print(f"[WORKER] Warning: Could not register GPU in vGPU cluster: {e}")
                    
    except Exception:
        pass
    
    return gpu_available, gpu_name, vram_gb, cuda_cores


def offered_memory_cap_gb() -> float | None:
    """TRON_WORKER_MEMORY_GB: the most memory this machine offers to TRON,
    in GB, or None for "all of it". For machines that also do other work
    (a laptop, a shared server): the master plans and places jobs as if
    the machine had only this much. It is a scheduling promise, not an
    OS-level limit on the job itself (TRON_JOB_MEMORY_LIMIT_MB is that,
    on Linux)."""
    raw = os.environ.get("TRON_WORKER_MEMORY_GB")
    if not raw:
        return None
    try:
        cap = float(raw)
    except ValueError:
        return None
    return cap if cap > 0 else None


def _capped(gb):
    cap = offered_memory_cap_gb()
    if cap is None:
        return gb
    return cap if gb is None else min(gb, cap)


def measure_free_memory_gb(gpu_available: bool) -> float | None:
    return _capped(_measure_free_memory_gb(gpu_available))


def _measure_free_memory_gb(gpu_available: bool) -> float | None:
    """Real currently-available memory on this worker: free GPU VRAM via
    `nvidia-smi` if a GPU is present, else free system RAM via `psutil`.
    Mirrors `detect_gpu`'s nvidia-smi pattern and `bandwidth_probe`'s "a
    real measurement, not a hard-coded constant" rule — this reports *free*
    memory right now, not the static total capacity `detect_gpu` reports
    once at registration. Returns None (not 0) when nothing could be
    measured (no GPU and psutil isn't installed) — worker.py has no base
    dependency on psutil (it's in requirements-training.txt, not
    requirements.txt), so this degrades gracefully rather than crashing a
    worker that doesn't have it. The master treats None/missing the same
    way it treats latency/bandwidth before they're ever measured: no
    effect on placement, not a penalty.
    """
    if gpu_available:
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            )
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            if lines:
                return float(lines[0]) / 1024.0  # MiB -> GiB
        except Exception:
            pass  # fall through to RAM below

    try:
        import psutil
        return psutil.virtual_memory().available / 1_000_000_000.0
    except Exception:
        return None


def measure_total_memory_gb(gpu_available: bool, vram_gb) -> float | None:
    return _capped(_measure_total_memory_gb(gpu_available, vram_gb))


def _measure_total_memory_gb(gpu_available: bool, vram_gb) -> float | None:
    """This worker's real *total* memory capacity — the static number the
    master stores at registration and `memory_fits` checks a job's
    `required_memory_gb` against. GPU VRAM for a GPU worker (that is the
    memory a GPU job actually has to fit in, and it matches what
    `measure_free_memory_gb` reports as free), real total system RAM via
    psutil otherwise.

    The companion to `measure_free_memory_gb`, and the fix for the same
    class of bug `detect_gpu`'s docstring describes: registration used to
    report `vram_gb` as capacity unconditionally, which on a CPU-only
    machine was the hard-coded `1`. Returns None when nothing could be
    measured (no GPU and no psutil), which the master treats as "not
    reported" rather than as a capacity of zero — the same "zero/None
    unless known" rule the latency and bandwidth signals follow.
    """
    if gpu_available and vram_gb:
        return float(vram_gb)
    try:
        import psutil
        return psutil.virtual_memory().total / 1_000_000_000.0
    except Exception:
        return None


def load_auth_token():
    if AUTH_TOKEN_FILE.exists():
        try:
            cached = json.loads(AUTH_TOKEN_FILE.read_text())
            # Defense in depth on top of the per-(master, name) cache path
            # above: never trust a cached token whose worker_name doesn't
            # match the one we're running as right now (e.g. if
            # TRON_AUTH_TOKEN_FILE was set manually).
            if cached.get("worker_name") != WORKER_NAME:
                return None
            return cached.get("auth_token")
        except Exception:
            return None
    return None


def save_auth_token(token):
    AUTH_TOKEN_FILE.write_text(json.dumps({"auth_token": token, "worker_name": WORKER_NAME}))


def register_worker():
    gpu_available, gpu_name, vram_gb, cuda_cores = detect_gpu()
    # The capacity the master stores and `memory_fits` gates jobs on — a
    # real measurement now, not `vram_gb` reported unconditionally (which
    # on a CPU-only machine was the hard-coded 1 that made every
    # memory-declaring job permanently unschedulable; see detect_gpu's
    # docstring and measure_total_memory_gb).
    total_memory_gb = measure_total_memory_gb(gpu_available, vram_gb)
    payload = {
        "name": WORKER_NAME,
        "capabilities": {
            "gpu": gpu_available,
            "memory_gb": total_memory_gb,
            "cuda_cores": cuda_cores,
            "location": LOCATION,
        },
        "memory_gb": total_memory_gb,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_cores": cuda_cores,
        # Not a measurement — the real figure is probed per-heartbeat (see
        # bandwidth_probe) and recorded in tron/spine/topology.py; this
        # field is vestigial and placement never reads it.
        "network_bandwidth_gbps": 1.0,
        "location": LOCATION,
        "country": COUNTRY,
        "provider": PROVIDER,
        "metadata": {"bootstrap": "tron-node", "runtime": "python"},
    }
    api_auth_token = os.environ.get("TRON_API_AUTH_TOKEN")
    api_auth_headers = {"X-TRON-AUTH": api_auth_token} if api_auth_token else {}
    try:
        resp = requests.post(
            f"{TRON_MASTER_URL}/register_worker", json=payload, headers=api_auth_headers, timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        auth_token = data.get("auth_token")
        save_auth_token(auth_token)
        print(f"[WORKER] Registered {WORKER_NAME} with TRON master at {TRON_MASTER_URL}")
        return auth_token
    except Exception as exc:
        print(f"[WORKER] Failed to register worker: {exc}")
        raise


_last_measured_latency_ms = None
_last_measured_bw_down_mbps = None
_last_measured_bw_up_mbps = None

# Set when the master answers a worker-facing call with "I don't know you":
# a 404 (not registered -- e.g. the master restarted and lost its in-memory
# worker registry) or a 401/403 (the cached token isn't valid for this
# master any more). Until the server started returning real status codes
# for these, a rejected worker couldn't tell: /heartbeat answered a failed
# auth check with `return {...}, 403`, which FastAPI serialized as HTTP 200
# plus a JSON array body, so this process logged "heartbeat ok" and polled
# a master that would never give it work again -- alive, registered
# nowhere, and silent about it. main() now re-registers instead.
_registration_rejected = False
# Don't hammer /register_worker if the master keeps refusing (a genuinely
# wrong TRON_API_AUTH_TOKEN, say) -- one attempt per interval, not one per
# poll.
REREGISTER_MIN_INTERVAL_SECONDS = float(os.environ.get("TRON_REREGISTER_MIN_INTERVAL_SECONDS", "15"))
_last_reregister_attempt = 0.0


def _note_master_rejection(status_code: int, where: str) -> None:
    global _registration_rejected
    if status_code in (401, 403, 404):
        if not _registration_rejected:
            print(f"[WORKER] master rejected {where} with HTTP {status_code} — re-registering")
        _registration_rejected = True

# How many heartbeats between bandwidth probes. A probe moves ~1.25MB, so
# doing it every heartbeat would be wasteful; latency needs every-heartbeat
# sampling, throughput changes far more slowly.
BANDWIDTH_PROBE_EVERY = int(os.environ.get("TRON_BANDWIDTH_PROBE_EVERY", "15"))
_PROBE_DOWN_BYTES = 1024 * 1024
_PROBE_UP_BYTES = 256 * 1024


def bandwidth_probe(auth_token):
    """Measure real throughput to the master: download PROBE_DOWN_BYTES via
    /probe/blob, upload PROBE_UP_BYTES to /probe/sink, divide bytes by
    wall-clock seconds. This is a genuine transfer measurement, not the
    hard-coded network_bandwidth_gbps=1.0 the old registration reported.
    Feeds tron/spine/topology.py's bandwidth map, which matcher.py and
    global_brain.py use to keep heavy-input jobs off thin pipes.
    """
    global _last_measured_bw_down_mbps, _last_measured_bw_up_mbps
    try:
        start = time.time()
        resp = requests.get(
            f"{TRON_MASTER_URL}/probe/blob",
            params={"bytes": _PROBE_DOWN_BYTES},
            headers={"X-TRON-AUTH": auth_token},
            timeout=30,
        )
        resp.raise_for_status()
        elapsed = time.time() - start
        got = len(resp.content)
        if elapsed > 0 and got > 0:
            _last_measured_bw_down_mbps = (got * 8.0) / (elapsed * 1_000_000.0)
    except Exception as exc:
        print(f"[WORKER] bandwidth down-probe failed: {exc}")

    try:
        blob = b"\x00" * _PROBE_UP_BYTES
        start = time.time()
        resp = requests.post(
            f"{TRON_MASTER_URL}/probe/sink",
            headers={"X-TRON-AUTH": auth_token, "Content-Type": "application/octet-stream"},
            data=blob,
            timeout=30,
        )
        resp.raise_for_status()
        elapsed = time.time() - start
        if elapsed > 0:
            _last_measured_bw_up_mbps = (_PROBE_UP_BYTES * 8.0) / (elapsed * 1_000_000.0)
    except Exception as exc:
        print(f"[WORKER] bandwidth up-probe failed: {exc}")


def heartbeat(auth_token, gpu_available: bool = False):
    """Send a heartbeat, and report the round-trip time of the *previous*
    heartbeat call (plus the most recent bandwidth probe, if any) so the
    master can build up a real (not simulated) picture of this worker's
    network distance — see tron/spine/topology.py and
    tron_runtime/global_brain.py, which use this to prefer lower-latency,
    fatter-pipe workers when scoring job placement. Also reports real
    currently-free memory (see measure_free_memory_gb) every heartbeat —
    unlike the bandwidth probe this is cheap (one nvidia-smi/psutil call,
    no payload transfer), so it doesn't need the same every-Nth-heartbeat
    throttling.
    """
    global _last_measured_latency_ms
    payload = {"worker_name": WORKER_NAME, "active_job_id": None}
    if _last_measured_latency_ms is not None:
        payload["latency_ms"] = _last_measured_latency_ms
    if _last_measured_bw_down_mbps is not None:
        payload["bandwidth_mbps_down"] = _last_measured_bw_down_mbps
    if _last_measured_bw_up_mbps is not None:
        payload["bandwidth_mbps_up"] = _last_measured_bw_up_mbps
    free_memory_gb = measure_free_memory_gb(gpu_available)
    if free_memory_gb is not None:
        payload["free_memory_gb"] = free_memory_gb

    start = time.time()
    try:
        resp = requests.post(
            f"{TRON_MASTER_URL}/heartbeat/{WORKER_NAME}",
            headers={"X-TRON-AUTH": auth_token},
            json=payload,
            timeout=5,
        )
        _note_master_rejection(resp.status_code, "heartbeat")
        _last_measured_latency_ms = (time.time() - start) * 1000.0
    except Exception:
        pass


def fetch_next_job(auth_token):
    try:
        resp = requests.get(f"{TRON_MASTER_URL}/next_job/{WORKER_NAME}", headers={"X-TRON-AUTH": auth_token}, timeout=10)
        _note_master_rejection(resp.status_code, "next_job")
        resp.raise_for_status()
        data = resp.json()
        return data.get("job")
    except Exception as exc:
        print(f"[WORKER] next_job failed: {exc}")
        return None


def report_complete(auth_token, job_id, result, runtime_seconds):
    try:
        resp = requests.post(
            f"{TRON_MASTER_URL}/complete/{job_id}",
            headers={"X-TRON-AUTH": auth_token},
            json={"result": result},
            timeout=10,
        )
        resp.raise_for_status()
        print(f"[WORKER] Completed job {job_id}")
    except Exception as exc:
        print(f"[WORKER] Failed to report completion for {job_id}: {exc}")


def deregister(auth_token):
    """Leave the pool on the way out, so this machine stops appearing in
    /workers and the Grid as hardware that exists. Best-effort by design:
    a worker that is being killed hard can't be relied on to do this,
    which is exactly why the master's watchdog exists — this just means
    an orderly shutdown doesn't leave a phantom behind."""
    try:
        requests.post(
            f"{TRON_MASTER_URL}/deregister/{WORKER_NAME}",
            headers={"X-TRON-AUTH": auth_token},
            timeout=5,
        )
        print(f"[WORKER] Deregistered {WORKER_NAME}")
    except Exception as exc:
        print(f"[WORKER] Deregistration failed (the master's watchdog will notice): {exc}")


class _planned_fit_env:
    """Expose the master's fit-then-place plan (job["fit"], see
    tron/spine/fit.py) to the job's own code as TRON_FIT_DTYPE /
    TRON_FIT_MEMORY_GB for the duration of the job, then restore the
    environment. Set before the job's subprocess is forked, so the child
    inherits it; tron.fit.load_model reads it."""

    KEYS = ("TRON_FIT_DTYPE", "TRON_FIT_MEMORY_GB")

    def __init__(self, job):
        fit = job.get("fit") if isinstance(job, dict) else None
        self.values = {}
        if isinstance(fit, dict) and fit.get("dtype"):
            self.values["TRON_FIT_DTYPE"] = str(fit["dtype"])
            if fit.get("memory_gb") is not None:
                self.values["TRON_FIT_MEMORY_GB"] = str(fit["memory_gb"])

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        for k in self.KEYS:
            os.environ.pop(k, None)
        os.environ.update(self.values)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def execute_job(job):
    with _planned_fit_env(job):
        return _execute_job(job)


def _execute_job(job):
    # Every job queue_server.py's /submit accepts carries a real
    # cloudpickle-serialized (func, args, kwargs) in "function" --
    # /submit rejects a submission without one. This was previously
    # discarded entirely: this branch just echoed the prompt back as a
    # fake "ok" result, so nothing @tron.remote or tron_router ever
    # submitted actually ran anywhere. Deserialize and call it for real.
    function_payload = job.get("function")
    if function_payload:
        try:
            func, args, kwargs = deserialize(function_payload)
            print(f"[WORKER] Executing job {job.get('id')} function={getattr(func, '__name__', repr(func))}")

            global _warned_no_subprocess_isolation
            if _MP_CONTEXT is None:
                if not _warned_no_subprocess_isolation:
                    print(
                        "[WORKER] WARNING: no 'fork' start method on this platform -- "
                        "running jobs in-process with no timeout/memory guardrail. "
                        "Real workers should run on Linux."
                    )
                    _warned_no_subprocess_isolation = True
                result = func(*args, **kwargs)
                return {"status": "ok", "result": result, "worker": WORKER_NAME}

            result_queue = _MP_CONTEXT.Queue()
            proc = _MP_CONTEXT.Process(
                target=_run_job_in_subprocess, args=(func, args, kwargs, result_queue)
            )
            proc.start()
            proc.join(timeout=JOB_TIMEOUT_SECONDS)

            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                return {
                    "status": "error",
                    "error": f"TimeoutError: job exceeded TRON_JOB_TIMEOUT_SECONDS={JOB_TIMEOUT_SECONDS}s",
                }

            if result_queue.empty():
                # Process died without reporting (e.g. OOM-killed by the
                # kernel before RLIMIT_AS could catch it, or a segfault)
                return {
                    "status": "error",
                    "error": f"job subprocess exited with code {proc.exitcode} and reported no result "
                    "(likely killed by the kernel, e.g. OOM)",
                }
            status, payload = result_queue.get()
            if status == "ok":
                return {"status": "ok", "result": payload, "worker": WORKER_NAME}
            return {"status": "error", "error": payload}
        except Exception as exc:
            traceback.print_exc()
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    try:
        payload = job.get("payload", {}) or {}
        prompt = payload.get("prompt") or payload.get("message") or "TRON job"
        print(f"[WORKER] Executing job {job.get('job_id')} prompt={prompt[:80]}")
        return {"status": "ok", "message": prompt, "worker": WORKER_NAME}
    except Exception as exc:
        traceback.print_exc()
        return {"status": "error", "error": str(exc)}


def _heartbeat_while_busy(auth_token, gpu_available, stop_event, interval_seconds=5.0):
    """Keep sending real heartbeats while a job is executing.

    Found live, running a real 45s job across two real separate Linode
    nodes: the main loop below previously only called heartbeat() in its
    "idle" branch -- a worker executing a job (even a perfectly healthy
    one) never heartbeat at all until the job finished. queue_server.py's
    watchdog marks a worker dead after HEARTBEAT_TIMEOUT_SECONDS == 20s of
    silence (see queue_server.py), so ANY job taking longer than ~20s got
    its own healthy worker declared dead, its job requeued to another
    worker out from under it, and -- since the original worker kept
    running and eventually reported completion anyway -- a duplicate
    re-execution of the same job. This thread runs alongside
    execute_job's blocking subprocess wait (interval well under the 20s
    timeout) so a worker busy on a real job keeps proving it's alive,
    exactly like the idle branch already did.
    """
    while not stop_event.wait(interval_seconds):
        try:
            heartbeat(auth_token, gpu_available=gpu_available)
        except Exception:
            pass


_shutdown_requested = False


def _request_shutdown(signum, _frame):
    """SIGTERM is how a service manager stops this process — systemd sends
    it on `stop` and on reboot. Without handling it the worker died
    without deregistering, so an orderly shutdown looked identical to a
    crash from the master's side.

    SIGBREAK is the Windows equivalent (CTRL_BREAK_EVENT, what a parent
    process or service wrapper sends there). CPython only installs a
    handler for SIGINT by default, so without this a CTRL_BREAK killed
    the process outright and the deregister never ran — which is exactly
    what a live check of the shutdown path on Windows turned up."""
    global _shutdown_requested
    _shutdown_requested = True


def main():
    global _registration_rejected, _last_reregister_attempt
    for _signal_name in ("SIGTERM", "SIGBREAK"):
        _sig = getattr(signal, _signal_name, None)
        if _sig is None:
            continue  # SIGBREAK is Windows-only; SIGTERM is everywhere else
        try:
            signal.signal(_sig, _request_shutdown)
        except (ValueError, OSError):
            pass  # not the main thread, or the platform won't allow it
    auth_token = load_auth_token()
    if not auth_token:
        auth_token = register_worker()
    # detect_gpu() is also called inside register_worker(), but that result
    # isn't threaded back out — cheap (one nvidia-smi subprocess call, same
    # cost paid once already at registration) and simplest to call again
    # here rather than change register_worker()'s return contract.
    gpu_available, _, _, _ = detect_gpu()

    print(f"[WORKER] Starting polling loop for jobs on {TRON_MASTER_URL}")
    idle_ticks = 0
    while True:
        try:
            if _registration_rejected and (time.time() - _last_reregister_attempt) >= REREGISTER_MIN_INTERVAL_SECONDS:
                _last_reregister_attempt = time.time()
                _registration_rejected = False
                try:
                    auth_token = register_worker()
                except Exception as exc:
                    print(f"[WORKER] re-registration failed: {exc}")
                    _registration_rejected = True
                    time.sleep(2)
                    continue

            job = fetch_next_job(auth_token)
            if job:
                # job["id"] is the real key queue_server.py uses everywhere
                # (job_queue, running, /running's dict keys, _claim_job).
                # This read "job_id" instead -- always None, since no job
                # dict has ever had that key -- so every real job executed
                # through this actual polling loop (as opposed to
                # test_router_handoff.py's tests, which call execute_job
                # and report_complete directly with the correct key,
                # bypassing this line) reported completion to
                # /complete/None instead of its real id. The master's
                # /running entry for the real job never cleared, and
                # the submitter's MagicFuture waited forever for a result
                # that had already been computed and discarded. Found by
                # running a real job across two real separate Linode
                # nodes end-to-end -- no test exercised this exact line.
                job_id = job.get("id")
                start = time.time()
                stop_heartbeat = threading.Event()
                heartbeat_thread = threading.Thread(
                    target=_heartbeat_while_busy,
                    args=(auth_token, gpu_available, stop_heartbeat),
                    daemon=True,
                )
                heartbeat_thread.start()
                try:
                    result = execute_job(job)
                finally:
                    stop_heartbeat.set()
                    heartbeat_thread.join(timeout=5)
                report_complete(auth_token, job_id, result, max(0.1, time.time() - start))
            else:
                if idle_ticks % BANDWIDTH_PROBE_EVERY == 0:
                    bandwidth_probe(auth_token)
                idle_ticks += 1
                heartbeat(auth_token, gpu_available=gpu_available)
                time.sleep(1)
        except KeyboardInterrupt:
            print("[WORKER] Shutting down")
            deregister(auth_token)
            break
        except Exception as exc:
            print(f"[WORKER] Polling error: {exc}")
            time.sleep(2)

        if _shutdown_requested:
            print("[WORKER] Shutting down (SIGTERM)")
            deregister(auth_token)
            break


if __name__ == "__main__":
    main()
