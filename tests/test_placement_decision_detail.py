"""Audit item 8 (writeup/product-readiness-audit.md, section E.3): "the
score breakdown that actually decided it... which gates each rejected
worker failed" was computed every match cycle and discarded. These tests
cover the two layers that now keep it:

1. `tron.spine.matcher.score_breakdown`/`match_jobs_to_workers_with_detail`
   — the real decision data, with `score_pair`/`match_jobs_to_workers`
   now thin wrappers over them (so the two can never disagree).
2. `queue_server._run_match_cycle` emitting a real `placement_decided`
   spine event with that detail, only for a job that actually clears the
   load shaper and lands in `pending_assignment`.
"""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from tron.spine import TopologyMap, match_jobs_to_workers_with_detail, score_breakdown, score_pair
from tron.spine.matcher import INFEASIBLE_SCORE


@pytest.fixture
def topology():
    return TopologyMap()


def test_score_breakdown_and_score_pair_never_disagree(topology):
    topology.record_latency("master", "worker-1", 40.0)
    job = {"id": "j", "priority": 5, "compute_weight": 2}
    worker = {}

    breakdown = score_breakdown(job, "worker-1", worker, topology)
    assert breakdown["feasible"] is True
    assert breakdown["total"] == score_pair(job, "worker-1", worker, topology)
    assert breakdown["total"] == pytest.approx(5 - (40.0 / 100.0) * 2)


def test_score_breakdown_names_the_failed_gate_for_an_infeasible_pair(topology):
    job = {"id": "j", "priority": 5, "gpu": True}
    worker = {"gpu": False}

    breakdown = score_breakdown(job, "worker-1", worker, topology)
    assert breakdown["feasible"] is False
    assert breakdown["total"] == INFEASIBLE_SCORE
    assert "gpu" in breakdown["reason"]


def test_detail_reports_the_runner_up_and_rejected_workers(topology):
    topology.record_latency("master", "near", 5.0)
    topology.record_latency("master", "far", 300.0)

    jobs = [{"id": "heavy", "priority": 5, "compute_weight": 20}]
    workers = {"near": {}, "far": {}}

    assignments, detail = match_jobs_to_workers_with_detail(jobs, workers, topology)
    assert assignments == [("heavy", "near")]

    d = detail["heavy"]
    assert d["chosen_worker"] == "near"
    assert d["breakdown"]["feasible"] is True
    assert d["runner_up"] == {"worker": "far", "score": pytest.approx(5 - 300.0 / 100.0 * 20)}
    assert d["rejected"] == []


def test_detail_lists_an_infeasible_worker_as_rejected_with_its_reason(topology):
    jobs = [{"id": "j", "priority": 5, "gpu": True}]
    workers = {"gpu-worker": {"gpu": True}, "cpu-worker": {"gpu": False}}

    assignments, detail = match_jobs_to_workers_with_detail(jobs, workers, topology)
    assert assignments == [("j", "gpu-worker")]

    rejected = detail["j"]["rejected"]
    assert len(rejected) == 1
    assert rejected[0]["worker"] == "cpu-worker"
    assert rejected[0]["feasible"] is False
    assert "gpu" in rejected[0]["reason"]
    assert detail["j"]["runner_up"] is None  # the only other worker was infeasible


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name):
    return tc.post("/register_worker", json={"name": name}).json()["auth_token"]


def _heartbeat(tc, name, token, latency_ms):
    resp = tc.post(
        f"/heartbeat/{name}",
        json={"worker_name": name, "latency_ms": latency_ms},
        headers={"X-TRON-AUTH": token},
    )
    assert resp.status_code == 200


def test_match_cycle_emits_a_real_placement_decided_event(client):
    tc, qs = client
    token_fast = _register(tc, "fast")
    token_slow = _register(tc, "slow")
    _heartbeat(tc, "fast", token_fast, 10.0)
    _heartbeat(tc, "slow", token_slow, 200.0)

    job_id = tc.post("/submit", json={"function": "ZmFrZQ==", "priority": 5}).json()["job_id"]
    qs._run_match_cycle()

    events = qs.event_log.events_for(job_id)
    decided = [e for e in events if e.type == "placement_decided"]
    assert len(decided) == 1
    detail = decided[0].data
    assert detail["chosen_worker"] == "fast"
    assert detail["breakdown"]["feasible"] is True
    assert detail["runner_up"]["worker"] == "slow"
    assert detail["rejected"] == []

    # And the worker actually got the job assigned to it, not just a
    # decision recorded with nothing behind it.
    resp = tc.get(f"/next_job/fast", headers={"X-TRON-AUTH": token_fast})
    assert resp.json()["job"]["id"] == job_id


def test_queue_endpoint_surfaces_a_decided_but_unpolled_job_as_pending(client):
    """A job the match cycle already placed into pending_assignment, but
    that its worker hasn't polled /next_job for yet, is a real third state
    between "queued" and "running" -- previously invisible to both /queue
    and /running. /queue's new `pending` field is how the dashboard (and
    any other reader) tells "decided, waiting on the worker's poll" apart
    from "not decided yet"."""
    tc, qs = client
    token = _register(tc, "w1")
    _heartbeat(tc, "w1", token, 10.0)

    job_id = tc.post("/submit", json={"function": "ZmFrZQ==", "priority": 5}).json()["job_id"]
    qs._run_match_cycle()

    body = tc.get("/queue").json()
    assert body["queue"] == []  # it left the plain queue
    assert body["pending"] == [{"job_id": job_id, "worker_name": "w1"}]

    # And polling clears it out of pending, same as it always did.
    tc.get("/next_job/w1", headers={"X-TRON-AUTH": token})
    assert tc.get("/queue").json()["pending"] == []


def test_match_cycle_does_not_emit_placement_decided_for_a_job_the_load_shaper_holds(client):
    """A job that the Hungarian solve would place, but the load shaper
    vetoes this cycle, must not be reported as decided -- that isn't the
    real decision yet."""
    tc, qs = client
    token = _register(tc, "w1")
    _heartbeat(tc, "w1", token, 10.0)

    job_id = tc.post(
        "/submit", json={"function": "ZmFrZQ==", "priority": 5, "transfer_bytes": 1}
    ).json()["job_id"]

    qs.load_shaper.can_accept = lambda *a, **k: False
    qs._run_match_cycle()

    events = [e.type for e in qs.event_log.events_for(job_id)]
    assert "placement_decided" not in events
