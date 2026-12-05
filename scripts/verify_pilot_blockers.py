"""Live end-to-end check of the four pilot blockers, against a real
master process and a real worker.py process -- not TestClient, not mocks.

The unit suite pins each fix in isolation. This proves they hold when the
pieces are actually talking to each other over HTTP, including across a
real master restart, which is the one thing a test process cannot
simulate convincingly.

    python scripts/verify_pilot_blockers.py [scratch-dir]

Exits non-zero if any check fails. Worth running before handing a
deployment to anyone, and after any change to the auth, registration,
placement or restore paths. See writeup/product-readiness-audit.md for
what each check is defending against.

Two checks depend on the host: the memory-fit one sizes its request from
whatever this machine actually has free, and the shutdown one needs the
worker to receive a real signal (CTRL_BREAK on Windows, SIGTERM
elsewhere) -- a hard kill cannot exercise the deregister path, by design.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = Path(sys.executable)
SCRATCH = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / '.tron_verify'
SCRATCH.mkdir(parents=True, exist_ok=True)
SPINE = SCRATCH / "verify_spine"
PORT = os.environ.get("TRON_VERIFY_PORT", "9123")
M = f"http://127.0.0.1:{PORT}"
KEY = "verify-" + os.urandom(6).hex()
H = {"X-TRON-AUTH": KEY}

sys.path.insert(0, str(REPO))
import requests  # noqa: E402
from tron.serializer import serialize  # noqa: E402

ok = []
bad = []


def check(label, condition, detail=""):
    (ok if condition else bad).append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))


def start_master():
    env = dict(os.environ)
    env.update({
        "TRON_SPINE_DIR": str(SPINE), "TRON_PORT": PORT, "TRON_HOST": "127.0.0.1",
        "TRON_API_AUTH_TOKEN": KEY, "PYTHONUNBUFFERED": "1",
    })
    log = open(SCRATCH / "verify_master.log", "ab")
    proc = subprocess.Popen([str(PY), "queue_server.py"], cwd=str(REPO), env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            if requests.get(f"{M}/health", timeout=2).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("master never came up")


def start_worker(name):
    env = dict(os.environ)
    env.update({
        "TRON_MASTER_URL": M, "TRON_WORKER_NAME": name,
        "TRON_API_AUTH_TOKEN": KEY, "PYTHONUNBUFFERED": "1",
    })
    log = open(SCRATCH / f"verify_{name}.log", "ab")
    # CREATE_NEW_PROCESS_GROUP so we can send a real CTRL_BREAK later:
    # Popen.terminate() on Windows is TerminateProcess, which never reaches
    # a Python signal handler, so it could not exercise the worker's
    # deregister-on-shutdown path at all.
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    return subprocess.Popen([str(PY), "worker.py"], cwd=str(REPO), env=env,
                            stdout=log, stderr=subprocess.STDOUT, creationflags=flags)


def wait_registered(name, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if name in requests.get(f"{M}/workers", headers=H, timeout=5).json():
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def stop_worker(proc):
    """Ask the worker to shut down the way a service manager would, so its
    deregister path actually runs."""
    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _work(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def submit(**extra):
    body = {"function": serialize((_work, (50000,), {})), "priority": 5}
    body.update(extra)
    r = requests.post(f"{M}/submit", json=body, headers=H, timeout=10)
    r.raise_for_status()
    return r.json()["job_id"]


def wait_done(job_id, timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = requests.get(f"{M}/status/{job_id}", headers=H, timeout=5).json()
        if s.get("status") == "completed":
            return s
        time.sleep(0.5)
    return requests.get(f"{M}/status/{job_id}", headers=H, timeout=5).json()


print("=== starting master + worker ===")
master = start_master()
worker = start_worker("verify-w1")
print("  waiting for the worker to register...")
registered = wait_registered("verify-w1")
print(f"  registered: {registered}")
# Give it a couple of heartbeats so free-memory/latency are measured.
time.sleep(8)

workers = requests.get(f"{M}/workers", headers=H, timeout=5).json()
print("  registered:", json.dumps({k: {"memory_gb": v.get("memory_gb"), "cuda_cores": v.get("cuda_cores"),
                                       "status": v.get("status")} for k, v in workers.items()}))

try:
    print("\n=== Blocker 3: capacity is measured, not the hard-coded 1GB ===")
    cap = workers.get("verify-w1", {}).get("memory_gb")
    check("CPU worker reports real system RAM as capacity", isinstance(cap, (int, float)) and cap > 1.5,
          f"memory_gb={cap}")
    check("cuda_cores is not invented on a CPU box", workers.get("verify-w1", {}).get("cuda_cores") is None,
          f"cuda_cores={workers.get('verify-w1', {}).get('cuda_cores')}")

    print("\n=== Blocker 1: the two reproduced holes are closed ===")
    r = requests.get(f"{M}/next_job/verify-w1", timeout=5)
    check("/next_job with no auth is refused", r.status_code == 403, f"HTTP {r.status_code}")
    check("/next_job with no auth leaks no payload", "function" not in r.text.lower())

    job_id = submit()
    done = wait_done(job_id)
    check("a real job still runs end to end", done.get("status") == "completed",
          f"result={done.get('result')}")

    forge = requests.post(f"{M}/complete/{job_id}", json={"result": "FORGED"}, timeout=5)
    check("/complete on a finished job is refused", forge.status_code in (403, 409),
          f"HTTP {forge.status_code}")
    after = requests.get(f"{M}/status/{job_id}", headers=H, timeout=5).json()
    check("the real result was not overwritten", after.get("result") != "FORGED")

    hb = requests.post(f"{M}/heartbeat/verify-w1", json={}, timeout=5)
    check("/heartbeat auth failure is a real 403, not a 200", hb.status_code == 403,
          f"HTTP {hb.status_code}")
    check("/stream needs auth", requests.get(f"{M}/stream/{job_id}", timeout=5).status_code == 401)
    check("/training/run_demo needs auth",
          requests.post(f"{M}/training/run_demo", json={"num_shards": 2}, timeout=10).status_code == 401)

    print("\n=== Blocker 3b: a memory-declaring job now actually runs ===")
    topo = requests.get(f"{M}/topology", headers=H, timeout=5).json()
    free_gb = (topo.get("verify-w1") or {}).get("free_memory_gb")
    print(f"  worker reports free_memory_gb={free_gb}")
    # Ask for something that fits in what this machine actually has free
    # right now, so this tests the gate rather than the box's current load.
    # Fit the request to what the box actually has free right now, so
    # this exercises the gate rather than the machine's current load.
    want = round(max(0.05, (free_gb or 1.0) * 0.5), 2)
    mem_job = submit(required_memory_gb=want)
    done2 = wait_done(mem_job, timeout=40)
    check(f"required_memory_gb={want} is scheduled, not starved", done2.get("status") == "completed",
          f"status={done2.get('status')} reason={done2.get('unschedulable_reason')}")

    print("\n=== the silence is gone: an impossible job says why ===")
    huge = submit(required_memory_gb=100000)
    time.sleep(4)
    q = requests.get(f"{M}/queue", headers=H, timeout=5).json()["queue"]
    entry = next((j for j in q if j["id"] == huge), None)
    check("an unschedulable job carries a reason", bool(entry and entry.get("unschedulable_reason")),
          (entry or {}).get("unschedulable_reason", "")[:90])
    ev = requests.get(f"{M}/spine/task/{huge}", headers=H, timeout=5).json().get("events", [])
    check("and emits an 'unschedulable' spine event",
          any(e["type"] == "unschedulable" for e in ev))

    print("\n=== Blocker 4: a master restart keeps the queue and the results ===")
    master.terminate()
    master.wait(timeout=30)
    print("  master stopped")
    master = start_master()
    time.sleep(3)
    recovered = requests.get(f"{M}/status/{job_id}", headers=H, timeout=5).json()
    check("a finished result survives the restart", recovered.get("status") == "completed",
          f"result={recovered.get('result')}")
    q2 = requests.get(f"{M}/queue", headers=H, timeout=5).json()["queue"]
    check("the still-queued job survives the restart", any(j["id"] == huge for j in q2),
          f"queue={[j['id'][:8] for j in q2]}")

    print("\n=== the worker re-registers itself after the restart ===")
    for _ in range(40):
        w = requests.get(f"{M}/workers", headers=H, timeout=5).json()
        if "verify-w1" in w:
            break
        time.sleep(1)
    check("worker re-registered with the new master", "verify-w1" in
          requests.get(f"{M}/workers", headers=H, timeout=5).json())

    print("\n=== deregister: a stopped worker leaves the pool ===")
    stop_worker(worker)
    gone = False
    for _ in range(20):
        if "verify-w1" not in requests.get(f"{M}/workers", headers=H, timeout=5).json():
            gone = True
            break
        time.sleep(1)
    check("the worker deregistered on shutdown", gone)

finally:
    for proc in (worker, master):
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass

print(f"\n==== {len(ok)} passed, {len(bad)} failed ====")
if bad:
    print("FAILED:", bad)
sys.exit(1 if bad else 0)
