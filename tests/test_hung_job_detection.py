"""Audit item 12 (writeup/product-readiness-audit.md), left open at the
time: "Detect the hung-but-heartbeating worker — compare active_job_id
duration against a per-job deadline on the master, not only inside the
worker." The existing watchdog (queue_server._watchdog_loop) only ever
catches a worker whose heartbeat goes silent; a worker that is alive and
heartbeating normally while genuinely stuck on one job looked
indistinguishable from a job that is just slow. These tests drive
queue_server._detect_hung_jobs()/_run_watchdog_cycle() directly (the same
run-one-pass split _run_match_cycle uses) against a real TestClient-driven
job claim, not a hand-built dict.
"""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name):
    resp = tc.post("/register_worker", json={"name": name})
    assert resp.status_code == 200
    return resp.json()["auth_token"]


def _submit(tc):
    resp = tc.post("/submit", json={"function": "ZmFrZS1mdW5jdGlvbi1ieXRlcw=="})
    assert resp.status_code == 200
    return resp.json()["job_id"]


def _claim(tc, name, token):
    resp = tc.get(f"/next_job/{name}", headers={"X-TRON-AUTH": token})
    assert resp.status_code == 200
    return resp.json()["job"]["id"]


def _heartbeat(tc, name, token, active_job_id):
    resp = tc.post(
        f"/heartbeat/{name}",
        json={"worker_name": name, "active_job_id": active_job_id},
        headers={"X-TRON-AUTH": token},
    )
    assert resp.status_code == 200


def test_a_job_well_within_the_deadline_is_not_flagged(client):
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    claimed_id = _claim(tc, "worker-a", token)
    assert claimed_id == job_id
    _heartbeat(tc, "worker-a", token, job_id)

    qs._run_watchdog_cycle()

    assert "hung_warning" not in qs.job_store[job_id]
    assert qs.event_log.events_for(job_id) == [
        e for e in qs.event_log.events_for(job_id) if e.type != "suspected_hung"
    ]


def test_a_heartbeating_worker_past_the_deadline_is_flagged_not_requeued(client):
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    _claim(tc, "worker-a", token)
    _heartbeat(tc, "worker-a", token, job_id)

    qs.JOB_RUNTIME_DEADLINE_SECONDS = 0.0
    qs.running_jobs[job_id]["start_time"] -= 1000

    qs._run_watchdog_cycle()

    # Flagged...
    warning = qs.job_store[job_id]["hung_warning"]
    assert "worker-a" in warning
    assert job_id in warning
    events = [e.type for e in qs.event_log.events_for(job_id)]
    assert "suspected_hung" in events

    # ...but not requeued or killed: the worker is still alive and
    # heartbeating, so this path must not take the dead-worker path's
    # action (that would risk duplicate execution on a weaker signal than
    # an actually-dead worker).
    assert qs.job_store[job_id]["status"] == "running"
    assert qs.workers["worker-a"]["status"] == "busy"
    assert job_id in qs.running_jobs

    # /status surfaces it to a real caller, not just internal state.
    resp = tc.get(f"/status/{job_id}")
    assert resp.json()["hung_warning"] == warning


def test_the_same_state_is_not_re_emitted_every_cycle(client):
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    _claim(tc, "worker-a", token)
    _heartbeat(tc, "worker-a", token, job_id)

    qs.JOB_RUNTIME_DEADLINE_SECONDS = 0.0
    qs.running_jobs[job_id]["start_time"] -= 1000

    qs._run_watchdog_cycle()
    qs._run_watchdog_cycle()
    qs._run_watchdog_cycle()

    events = [e.type for e in qs.event_log.events_for(job_id)]
    assert events.count("suspected_hung") == 1


def test_a_worker_whose_heartbeat_actually_went_stale_is_not_double_flagged(client):
    """The dead-worker branch owns this case; _detect_hung_jobs must not
    also fire for it."""
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    _claim(tc, "worker-a", token)
    _heartbeat(tc, "worker-a", token, job_id)

    qs.JOB_RUNTIME_DEADLINE_SECONDS = 0.0
    qs.HEARTBEAT_TIMEOUT_SECONDS = 0.0
    qs.running_jobs[job_id]["start_time"] -= 1000
    qs.workers["worker-a"]["last_heartbeat"] -= 1000

    qs._run_watchdog_cycle()

    assert "hung_warning" not in qs.job_store[job_id]
    events = [e.type for e in qs.event_log.events_for(job_id)]
    assert "suspected_hung" not in events
    # The dead-worker path did run instead.
    assert "requeued" in events


def test_a_job_whose_worker_no_longer_claims_it_is_not_flagged(client):
    """active_job_id mismatch means the worker itself has moved on —
    stale running_jobs bookkeeping, not a stuck job."""
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    _claim(tc, "worker-a", token)
    _heartbeat(tc, "worker-a", token, "some-other-job")

    qs.JOB_RUNTIME_DEADLINE_SECONDS = 0.0
    qs.running_jobs[job_id]["start_time"] -= 1000

    qs._run_watchdog_cycle()

    assert "hung_warning" not in qs.job_store[job_id]


def test_hung_warning_clears_on_normal_completion(client):
    tc, qs = client
    token = _register(tc, "worker-a")
    job_id = _submit(tc)
    _claim(tc, "worker-a", token)
    _heartbeat(tc, "worker-a", token, job_id)

    qs.JOB_RUNTIME_DEADLINE_SECONDS = 0.0
    qs.running_jobs[job_id]["start_time"] -= 1000
    qs._run_watchdog_cycle()
    assert "hung_warning" in qs.job_store[job_id]

    resp = tc.post(f"/complete/{job_id}", json={"result": {"ok": True}}, headers={"X-TRON-AUTH": token})
    assert resp.status_code == 200
    assert "hung_warning" not in qs.job_store[job_id]
