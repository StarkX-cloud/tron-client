"""Worker capacity discovery, and making an unschedulable job say so.

Blocker 3 from writeup/product-readiness-audit.md, which was reproduced
live: two idle workers, and a job declaring `required_memory_gb=4` sat in
the queue forever — no error, no timeout, no event. The cause was that
`worker.py`'s `detect_gpu()` returned a hard-coded `vram_gb = 1` on a
machine with no GPU and `register_worker()` reported that as the worker's
*total memory capacity*. Since `tron/spine/matcher.py`'s `memory_fits` is
a hard feasibility gate, every CPU worker in the pool permanently failed
any job needing more than 1GB. And `@tron.remote(memory_gb=...)` forwards
that field, so the most natural thing a developer could write produced a
job that never ran and never failed.

Two fixes, both pinned here: the capacity a worker reports is now
measured (real VRAM for a GPU worker, real total system RAM otherwise,
None when nothing could be measured), and a job that every idle worker
rejects now carries a reason and emits a spine event instead of being
silently correct.
"""
import importlib

import pytest
from fastapi.testclient import TestClient

from tron.spine.matcher import infeasibility_reason
from tron.spine.topology import TopologyMap


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


# ------------------------------------------------ what a worker reports


def test_detect_gpu_reports_none_not_one_gb_without_a_gpu(monkeypatch):
    """The actual bug: `1` was indistinguishable from a real 1GB machine,
    and `memory_fits` enforced it as if it were measured."""
    import worker as worker_mod

    def no_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(worker_mod.subprocess, "check_output", no_nvidia_smi)

    gpu_available, gpu_name, vram_gb, cuda_cores = worker_mod.detect_gpu()

    assert gpu_available is False
    assert gpu_name is None
    assert vram_gb is None
    assert cuda_cores is None


def test_total_memory_is_real_system_ram_on_a_cpu_worker():
    import worker as worker_mod

    total = worker_mod.measure_total_memory_gb(gpu_available=False, vram_gb=None)

    psutil = pytest.importorskip("psutil")
    expected = psutil.virtual_memory().total / 1_000_000_000.0
    assert total == pytest.approx(expected, rel=0.01)
    # The point of the fix: a real machine reports more than the 1GB the
    # old code invented.
    assert total > 1.0


def test_total_memory_is_vram_on_a_gpu_worker():
    import worker as worker_mod

    assert worker_mod.measure_total_memory_gb(gpu_available=True, vram_gb=24) == 24.0


def test_registration_stores_a_reported_capacity_and_none_when_unreported(client):
    tc, qs = client

    tc.post("/register_worker", json={"name": "reported", "memory_gb": 64})
    tc.post("/register_worker", json={"name": "nested", "capabilities": {"memory_gb": 16}})
    tc.post("/register_worker", json={"name": "silent"})

    assert qs.workers["reported"]["memory_gb"] == 64
    assert qs.workers["nested"]["memory_gb"] == 16
    # Was 4 (and 1024 cuda cores) — an invented number the hard memory
    # gate then enforced against real jobs.
    assert qs.workers["silent"]["memory_gb"] is None
    assert qs.workers["silent"]["cuda_cores"] is None


def test_a_genuine_zero_is_not_overwritten_by_a_default(client):
    """`or`-chaining swallowed a real 0 — a worker honestly reporting it
    has nothing to offer looked like one that hadn't reported at all."""
    tc, qs = client
    tc.post("/register_worker", json={"name": "empty", "memory_gb": 0})
    assert qs.workers["empty"]["memory_gb"] == 0


def test_unreported_capacity_does_not_gate_a_job():
    """"Don't gate on what hasn't been measured" — the same rule the
    latency and bandwidth terms follow."""
    topology = TopologyMap()
    worker = {"memory_gb": None, "gpu": False}
    assert infeasibility_reason({"required_memory_gb": 64}, "w", worker, topology) is None


# -------------------------------------------- saying why it can't be run


def test_infeasibility_reason_names_the_gate_that_rejected_the_pair():
    topology = TopologyMap()

    assert infeasibility_reason(
        {"gpu": True}, "w", {"gpu": False}, topology
    ) == "job requires a GPU; this worker has none"

    capacity = infeasibility_reason(
        {"required_memory_gb": 16}, "w", {"memory_gb": 2}, topology
    )
    assert "needs 16GB" in capacity and "capacity is 2GB" in capacity

    topology.record_memory("w", 1.5)
    live = infeasibility_reason({"required_memory_gb": 16}, "w", {"memory_gb": 32}, topology)
    assert "1.50GB free right now" in live

    assert infeasibility_reason({"required_memory_gb": 16}, "w", {"memory_gb": 32}, TopologyMap()) is None


def test_a_job_no_worker_can_run_says_so_instead_of_queueing_silently(client):
    """The live reproduction from the audit, as a test."""
    tc, qs = client
    tc.post("/register_worker", json={"name": "w1", "memory_gb": 2})
    tc.post("/register_worker", json={"name": "w2", "memory_gb": 2})
    job_id = tc.post(
        "/submit", json={"function": "fn", "priority": 5, "required_memory_gb": 16}
    ).json()["job_id"]

    qs._run_match_cycle()

    # Still correctly unassigned — the gate is right, the silence was not.
    assert qs.pending_assignment == {}
    assert [j["id"] for j in qs.job_queue] == [job_id]

    reason = qs.job_store[job_id]["unschedulable_reason"]
    assert "w1" in reason and "w2" in reason
    assert "needs 16GB" in reason

    # Readable by the submitter, not just in server memory.
    assert "needs 16GB" in tc.get(f"/status/{job_id}").json()["unschedulable_reason"]

    # And on the spine, so the Grid / an operator can see when it started.
    events = tc.get("/spine/events").json()["events"]
    unschedulable = [e for e in events if e["type"] == "unschedulable"]
    assert len(unschedulable) == 1
    assert unschedulable[0]["task_id"] == job_id
    assert unschedulable[0]["data"]["idle_workers_considered"] == 2


def test_the_same_state_is_not_re_emitted_every_match_cycle(client):
    tc, qs = client
    tc.post("/register_worker", json={"name": "w1", "memory_gb": 2})
    tc.post("/submit", json={"function": "fn", "required_memory_gb": 16})

    for _ in range(5):
        qs._run_match_cycle()

    events = tc.get("/spine/events").json()["events"]
    assert len([e for e in events if e["type"] == "unschedulable"]) == 1


def test_the_reason_clears_once_a_worker_can_actually_take_the_job(client):
    tc, qs = client
    tc.post("/register_worker", json={"name": "small", "memory_gb": 2})
    job_id = tc.post(
        "/submit", json={"function": "fn", "required_memory_gb": 16}
    ).json()["job_id"]
    qs._run_match_cycle()
    assert "unschedulable_reason" in qs.job_store[job_id]

    # A machine that can run it joins the pool.
    tc.post("/register_worker", json={"name": "big", "memory_gb": 64})
    qs._run_match_cycle()

    assert qs.pending_assignment.get("big", {}).get("id") == job_id
    assert "unschedulable_reason" not in qs.job_store[job_id]


def test_a_job_merely_waiting_its_turn_is_not_called_unschedulable(client):
    """One worker, two runnable jobs: the second is queued, not broken."""
    tc, qs = client
    tc.post("/register_worker", json={"name": "w1", "memory_gb": 64})
    tc.post("/submit", json={"function": "a", "priority": 5})
    tc.post("/submit", json={"function": "b", "priority": 1})

    qs._run_match_cycle()

    assert len(qs.job_queue) == 1
    assert "unschedulable_reason" not in qs.job_queue[0]
    events = tc.get("/spine/events").json()["events"]
    assert [e for e in events if e["type"] == "unschedulable"] == []
