"""Rebuilding the control plane's state from the spine log on restart.

Blocker 4 from writeup/product-readiness-audit.md. job_queue, job_store,
workers and running_jobs are plain module-level Python objects, and
nothing ever read the durable event log back at startup — so a master
restart (a redeploy, an OOM, a free-tier spin-down) silently lost every
queued job, every job in flight, and every result a submitter hadn't
polled yet. /status for a job that existed a minute earlier returned
nothing at all.

These tests simulate the restart the way it really happens: write real
events and real artifacts into a spine directory through the live app,
then reload the module against that same directory — which is exactly
what a new process does — and assert on what comes back.
"""
import importlib

import pytest
from fastapi.testclient import TestClient

SPINE_SUBDIR = "shared-spine"


@pytest.fixture
def spine_dir(tmp_path, monkeypatch):
    """One spine directory, used by both the 'before' and 'after'
    processes. Without this the on-disk log is what makes a restart
    recoverable at all."""
    path = tmp_path / SPINE_SUBDIR
    monkeypatch.setenv("TRON_SPINE_DIR", str(path))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    return path


def _boot():
    """Start a 'new master process' against the current TRON_SPINE_DIR."""
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name="w1"):
    return tc.post("/register_worker", json={"name": name, "memory_gb": 8}).json()["auth_token"]


def _submit(tc, function="PAYLOAD", **extra):
    body = {"function": function, "priority": 5}
    body.update(extra)
    return tc.post("/submit", json=body).json()["job_id"]


def test_a_queued_job_survives_a_restart(spine_dir):
    tc, qs = _boot()
    job_id = _submit(tc, required_memory_gb=4, compute_weight=9, priority=7)
    assert len(qs.job_queue) == 1

    # The process dies. A new one starts against the same spine directory.
    tc2, qs2 = _boot()
    assert qs2.job_queue == []  # nothing in memory yet — this is the bug
    qs2._restore_state_from_spine()

    assert [j["id"] for j in qs2.job_queue] == [job_id]
    restored = qs2.job_queue[0]
    # Its requirements come back too, not just its existence — a job the
    # master can't schedule legitimately is no more use than a lost one.
    assert restored["function"] == "PAYLOAD"
    assert restored["required_memory_gb"] == 4
    assert restored["compute_weight"] == 9
    assert restored["priority"] == 7
    assert tc2.get(f"/status/{job_id}").json()["status"] == "queued"


def test_a_restored_job_is_runnable_by_a_real_worker(spine_dir):
    """Restoring it into a list isn't the point — it has to actually be
    schedulable and completable afterwards."""
    tc, _ = _boot()
    job_id = _submit(tc)

    tc2, qs2 = _boot()
    qs2._restore_state_from_spine()

    token = _register(tc2)
    claimed = tc2.get("/next_job/w1", headers={"X-TRON-AUTH": token}).json()["job"]
    assert claimed["id"] == job_id
    assert claimed["function"] == "PAYLOAD"

    done = tc2.post(
        f"/complete/{job_id}", json={"result": {"status": "ok", "result": 42}},
        headers={"X-TRON-AUTH": token},
    )
    assert done.status_code == 200
    assert tc2.get(f"/status/{job_id}").json()["result"] == {"status": "ok", "result": 42}


def test_an_in_flight_job_is_requeued_not_lost(spine_dir):
    tc, qs = _boot()
    job_id = _submit(tc)
    token = _register(tc)
    tc.get("/next_job/w1", headers={"X-TRON-AUTH": token})
    assert job_id in qs.running_jobs

    tc2, qs2 = _boot()
    summary = qs2._restore_state_from_spine()

    assert summary["requeued"] == 1
    assert [j["id"] for j in qs2.job_queue] == [job_id]
    # The worker registry is deliberately NOT restored: its tokens were
    # issued by the process that died, and worker.py re-registers when the
    # master answers 404.
    assert qs2.workers == {}
    assert qs2.running_jobs == {}
    # And the log says what happened, rather than leaving a dangling
    # "started" as the last word on the task.
    events = tc2.get(f"/spine/task/{job_id}").json()["events"]
    assert events[-1]["type"] == "requeued"
    assert events[-1]["data"]["reason"] == "master_restart"


def test_a_finished_result_survives_a_restart(spine_dir):
    """The case a customer notices: they submitted, it ran, and they
    polled /status after the redeploy."""
    tc, _ = _boot()
    job_id = _submit(tc)
    token = _register(tc)
    tc.get("/next_job/w1", headers={"X-TRON-AUTH": token})
    tc.post(
        f"/complete/{job_id}", json={"result": {"status": "ok", "result": "the real answer"}},
        headers={"X-TRON-AUTH": token},
    )

    tc2, qs2 = _boot()
    assert tc2.get(f"/status/{job_id}").json() == {"status": "not_found"}  # the bug
    summary = qs2._restore_state_from_spine()

    assert summary["completed"] == 1
    status = tc2.get(f"/status/{job_id}").json()
    assert status["status"] == "completed"
    assert status["result"] == {"status": "ok", "result": "the real answer"}
    assert qs2.job_queue == []  # a finished job must not be run a second time


def test_tenant_ownership_survives_a_restart(tmp_path, monkeypatch):
    """A restored job must still belong to whoever submitted it —
    otherwise a restart would be a way to launder jobs between tenants."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "tenant-spine"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme,key-globex:globex")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)

    tc, _ = _boot()
    job_id = tc.post(
        "/submit", json={"function": "ACME-ONLY"}, headers={"X-TRON-AUTH": "key-acme"}
    ).json()["job_id"]

    tc2, qs2 = _boot()
    qs2._restore_state_from_spine()

    assert qs2.job_queue[0]["tenant_id"] == "acme"
    assert tc2.get(f"/status/{job_id}", headers={"X-TRON-AUTH": "key-acme"}).json()["status"] == "queued"
    assert tc2.get(
        f"/status/{job_id}", headers={"X-TRON-AUTH": "key-globex"}
    ).json()["status"] == "not_found"


def test_restore_is_idempotent(spine_dir):
    """A second call must not duplicate the queue — a restart loop would
    otherwise multiply the work."""
    tc, _ = _boot()
    _submit(tc)

    tc2, qs2 = _boot()
    qs2._restore_state_from_spine()
    first = len(qs2.job_queue)
    qs2._restore_state_from_spine()

    assert len(qs2.job_queue) == first


def test_training_session_tasks_are_not_resurrected_as_jobs(spine_dir):
    """The spine carries distributed-training tasks too. They are replayed
    by the Grid; they are not jobs and must never be queued as such."""
    tc, _ = _boot()
    tc.post("/training/run_demo", json={"num_shards": 2, "num_rounds": 1, "local_steps": 1})

    tc2, qs2 = _boot()
    summary = qs2._restore_state_from_spine()

    assert summary == {"completed": 0, "requeued": 0, "unrecoverable": 0}
    assert qs2.job_queue == []


def test_an_unreadable_log_does_not_stop_the_server_booting(spine_dir, monkeypatch):
    tc, qs = _boot()
    _submit(tc)

    tc2, qs2 = _boot()

    def boom(*args, **kwargs):
        raise RuntimeError("log is corrupt")

    monkeypatch.setattr(qs2.event_log, "snapshot", boom)
    summary = qs2._restore_state_from_spine()

    assert summary == {"completed": 0, "requeued": 0, "unrecoverable": 0}
    assert tc2.get("/health").json()["status"] == "ok"
