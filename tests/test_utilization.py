"""Audit item 10: busy/idle time and jobs/hour per worker, built from the
spine event log's own "started"/"completed"/"failed" events. Nothing
aggregated this before -- see tron/spine/utilization.py's own docstring
for the honesty caveat this test suite holds it to: "idle" means "not
observed running a job in the window," not "confirmed idle while online."
"""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from tron.spine.model import Event
from tron.spine.utilization import compute_worker_utilization


def _event(seq, task_id, type_, data, ts):
    return Event(seq=seq, task_id=task_id, type=type_, data=data, timestamp=ts)


def test_a_completed_job_counts_exactly_its_own_runtime_as_busy():
    now = 10_000.0
    events = [
        _event(1, "j1", "started", {"worker": "w1"}, now - 1800),
        _event(2, "j1", "completed", {}, now - 1500),
    ]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    assert out["w1"]["busy_seconds"] == pytest.approx(300.0)
    assert out["w1"]["idle_seconds"] == pytest.approx(3300.0)
    assert out["w1"]["jobs_completed"] == 1
    assert out["w1"]["jobs_per_hour"] == pytest.approx(1.0)


def test_a_still_running_job_is_busy_through_now_not_counted_as_completed():
    now = 10_000.0
    events = [_event(1, "j1", "started", {"worker": "w1"}, now - 300)]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    assert out["w1"]["busy_seconds"] == pytest.approx(300.0)
    assert out["w1"]["jobs_completed"] == 0


def test_a_failed_job_closes_the_busy_interval_but_does_not_count_as_completed():
    now = 10_000.0
    events = [
        _event(1, "j1", "started", {"worker": "w1"}, now - 600),
        _event(2, "j1", "failed", {"reason": "max_requeue_attempts_exceeded"}, now - 500),
    ]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    assert out["w1"]["busy_seconds"] == pytest.approx(100.0)
    assert out["w1"]["jobs_completed"] == 0


def test_overlapping_busy_intervals_on_the_same_worker_are_not_double_counted():
    """The log doesn't enforce single-job-per-worker, so two "started"
    events overlapping in time must merge rather than sum."""
    now = 10_000.0
    events = [
        _event(1, "j1", "started", {"worker": "w1"}, now - 600),
        _event(2, "j1", "completed", {}, now - 200),
        _event(3, "j2", "started", {"worker": "w1"}, now - 400),
        _event(4, "j2", "completed", {}, now - 100),
    ]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    # union of [now-600, now-200] and [now-400, now-100] is [now-600, now-100] = 500s
    assert out["w1"]["busy_seconds"] == pytest.approx(500.0)
    assert out["w1"]["jobs_completed"] == 2


def test_busy_time_outside_the_window_is_clipped_not_counted():
    now = 10_000.0
    events = [
        _event(1, "j1", "started", {"worker": "w1"}, now - 7200),  # 2h ago
        _event(2, "j1", "completed", {}, now - 7000),  # closed 2h ago too, outside a 1h window
    ]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    assert "w1" not in out or out.get("w1", {}).get("busy_seconds", 0.0) == 0.0


def test_a_job_with_no_started_event_is_ignored_not_a_crash():
    now = 10_000.0
    events = [_event(1, "j1", "queued", {}, now - 10)]
    out = compute_worker_utilization(events, window_seconds=3600, now=now)
    assert out == {}


def test_a_worker_never_seen_running_anything_is_simply_absent():
    now = 10_000.0
    out = compute_worker_utilization([], window_seconds=3600, now=now)
    assert out == {}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def test_utilization_endpoint_reflects_a_real_completed_job(client):
    tc, qs = client
    token = tc.post("/register_worker", json={"name": "w1"}).json()["auth_token"]
    tc.post("/heartbeat/w1", json={"worker_name": "w1", "latency_ms": 10}, headers={"X-TRON-AUTH": token})

    job_id = tc.post("/submit", json={"function": "ZmFrZQ==", "priority": 5}).json()["job_id"]
    qs._run_match_cycle()
    claim = tc.get("/next_job/w1", headers={"X-TRON-AUTH": token}).json()
    assert claim["job"]["id"] == job_id
    tc.post(f"/complete/{job_id}", json={"result": "ok"}, headers={"X-TRON-AUTH": token})

    body = tc.get("/utilization").json()
    assert body["workers"]["w1"]["jobs_completed"] == 1
    assert body["workers"]["w1"]["busy_seconds"] >= 0.0
