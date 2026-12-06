"""Access control on the three worker-facing routes: /next_job, /complete
and /heartbeat.

These were found by a product audit (writeup/product-readiness-audit.md),
reproduced against the running app before being fixed here, and they were
the single worst thing in the server:

- `GET /next_job/{worker_name}` had no access control of any kind. Anyone
  who could reach the master and knew a worker's name got handed the next
  queued job *including its `function` payload* — the submitter's own
  cloudpickled code and arguments. And because the call also *claims* the
  job, the real worker never received it: silent theft plus a silent
  stall.
- `POST /complete/{job_id}` likewise. Anyone could post any payload for
  any job id and the submitter's own `/status` call would return it as
  the genuine result.
- `POST /heartbeat/{worker_name}` did check the worker token, but answered
  a failure with `return {...}, 403` — a Python tuple, which FastAPI
  serializes as **HTTP 200 with a JSON array body**. A worker whose token
  was rejected saw a 200, logged "heartbeat ok", and polled a master that
  would never give it work again.

Every test here uses no TRON_TENANTS and no TRON_API_AUTH_TOKEN — the
local-dev default — precisely to pin that these routes are closed even
when nothing is configured. The token they check is the random one
/register_worker issues to every worker unconditionally, so this needed
no new configuration to start working.
"""
import importlib

import pytest
from fastapi.testclient import TestClient

SECRET_PAYLOAD = "SECRET-CUSTOMER-CODE-PAYLOAD"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name="w1"):
    resp = tc.post("/register_worker", json={"name": name, "memory_gb": 8})
    assert resp.status_code == 200
    return resp.json()["auth_token"]


def _submit(tc, function=SECRET_PAYLOAD):
    resp = tc.post("/submit", json={"function": function, "priority": 5})
    assert resp.status_code == 200
    return resp.json()["job_id"]


def _tok(token):
    return {"X-TRON-AUTH": token}


# --------------------------------------------------------------- /next_job


def test_next_job_without_a_token_is_refused_and_leaks_no_payload(client):
    """The exact reproduction from the audit."""
    tc, qs = client
    _register(tc)
    job_id = _submit(tc)

    resp = tc.get("/next_job/w1")

    assert resp.status_code == 403
    assert SECRET_PAYLOAD not in resp.text
    # And the theft didn't half-succeed: the job is still queued for the
    # real worker, not claimed and stranded.
    assert [j["id"] for j in qs.job_queue] == [job_id]
    assert qs.job_store[job_id]["status"] == "queued"


def test_next_job_with_another_workers_token_is_refused(client):
    tc, _ = client
    _register(tc, "w1")
    other_token = _register(tc, "w2")
    _submit(tc)

    assert tc.get("/next_job/w1", headers=_tok(other_token)).status_code == 403


def test_next_job_for_an_unknown_worker_is_404_not_a_silent_empty_answer(client):
    """This used to answer `{"job": None}` with a 200, which a worker
    whose registration the master had forgotten (a restart, say) could not
    distinguish from "no work right now" — so it polled forever. A 404 is
    what lets worker.py re-register instead."""
    tc, _ = client
    resp = tc.get("/next_job/nobody-by-that-name")
    assert resp.status_code == 404


def test_next_job_with_the_right_token_still_works(client):
    tc, _ = client
    token = _register(tc)
    job_id = _submit(tc)

    resp = tc.get("/next_job/w1", headers=_tok(token))

    assert resp.status_code == 200
    assert resp.json()["job"]["id"] == job_id
    assert resp.json()["job"]["function"] == SECRET_PAYLOAD


# --------------------------------------------------------------- /complete


def test_complete_without_a_token_cannot_forge_a_result(client):
    """The second audit reproduction: an unauthenticated POST used to be
    accepted, and the submitter read the attacker's payload back from
    /status as its genuine result."""
    tc, _ = client
    token = _register(tc)
    job_id = _submit(tc)
    tc.get("/next_job/w1", headers=_tok(token))  # claim it for real

    resp = tc.post(f"/complete/{job_id}", json={"result": "FABRICATED"})

    assert resp.status_code == 403
    status = tc.get(f"/status/{job_id}").json()
    assert status["status"] != "completed"
    assert status.get("result") != "FABRICATED"


def test_complete_from_a_different_worker_is_refused(client):
    """Ownership, not just authentication: holding *a* valid worker token
    is not enough — it has to be the worker this job was handed to."""
    tc, _ = client
    token = _register(tc, "w1")
    intruder = _register(tc, "w2")
    job_id = _submit(tc)
    tc.get("/next_job/w1", headers=_tok(token))

    resp = tc.post(f"/complete/{job_id}", json={"result": "FABRICATED"}, headers=_tok(intruder))

    assert resp.status_code == 403
    assert tc.get(f"/status/{job_id}").json()["status"] != "completed"


def test_complete_for_a_job_no_worker_holds_is_refused(client):
    """A result for a job that isn't assigned to anyone is either forgery
    or a stale late answer from a worker the watchdog already gave up on —
    and in the stale case the live holder's real result must win."""
    tc, _ = client
    token = _register(tc)
    job_id = _submit(tc)  # queued, never claimed

    resp = tc.post(f"/complete/{job_id}", json={"result": "nope"}, headers=_tok(token))

    assert resp.status_code == 409
    assert tc.get(f"/status/{job_id}").json()["status"] == "queued"


def test_complete_from_the_assigned_worker_works(client):
    tc, _ = client
    token = _register(tc)
    job_id = _submit(tc)
    tc.get("/next_job/w1", headers=_tok(token))

    resp = tc.post(f"/complete/{job_id}", json={"result": {"status": "ok", "result": 7}}, headers=_tok(token))

    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    status = tc.get(f"/status/{job_id}").json()
    assert status["status"] == "completed"
    assert status["result"] == {"status": "ok", "result": 7}


def test_complete_job_alias_enforces_the_same_ownership(client):
    tc, _ = client
    token = _register(tc)
    job_id = _submit(tc)
    tc.get("/next_job/w1", headers=_tok(token))

    assert tc.post("/complete_job", json={"job_id": job_id, "result": "x"}).status_code == 403
    assert tc.post(
        "/complete_job", json={"job_id": job_id, "result": {"status": "ok"}}, headers=_tok(token)
    ).status_code == 200


# -------------------------------------------------------------- /heartbeat


def test_heartbeat_rejection_is_a_real_status_code_not_a_200(client):
    """The tuple-return bug. A rejected heartbeat must be visibly
    rejected — the status line, not a field in an array body nobody
    reads."""
    tc, _ = client
    _register(tc)

    no_token = tc.post("/heartbeat/w1", json={"latency_ms": 5})
    assert no_token.status_code == 403
    assert not isinstance(no_token.json(), list)

    wrong_token = tc.post("/heartbeat/w1", json={}, headers=_tok("not-the-token"))
    assert wrong_token.status_code == 403

    unknown = tc.post("/heartbeat/nobody", json={})
    assert unknown.status_code == 404
    assert not isinstance(unknown.json(), list)


def test_heartbeat_with_the_right_token_still_records_measurements(client):
    tc, qs = client
    token = _register(tc)

    resp = tc.post("/heartbeat/w1", json={"latency_ms": 42.0, "free_memory_gb": 3.5}, headers=_tok(token))

    assert resp.status_code == 200
    assert resp.json()["alive"] is True
    assert qs.topology.latency("master", "w1") == 42.0
    assert qs.topology.memory("w1") == 3.5


def test_heartbeat_body_alias_works_instead_of_returning_a_500(client):
    """POST /heartbeat (worker name in the body) called
    `heartbeat(worker_name)` with no `request` argument — a TypeError
    against that signature, so this route answered 500 for every caller
    it ever had."""
    tc, _ = client
    token = _register(tc)

    resp = tc.post("/heartbeat", json={"worker_name": "w1", "latency_ms": 7.0}, headers=_tok(token))
    assert resp.status_code == 200
    assert resp.json()["alive"] is True

    assert tc.post("/heartbeat", json={}).status_code == 400


# ------------------------------------------------- the other open routes


def test_stream_requires_auth_once_tenants_are_configured(tmp_path, monkeypatch):
    """/stream served any job's live event feed — worker names, timings,
    output hashes — to anyone with the id."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine2"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme,key-globex:globex")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)

    job_id = tc.post(
        "/submit", json={"function": SECRET_PAYLOAD}, headers=_tok("key-acme")
    ).json()["job_id"]

    assert tc.get(f"/stream/{job_id}").status_code == 401
    assert tc.get(f"/stream/{job_id}", headers=_tok("key-globex")).status_code == 404


def test_create_session_and_run_demo_require_auth_once_configured(tmp_path, monkeypatch):
    """/training/run_demo runs a real training job inside the master
    process, so leaving it open was an unauthenticated way to burn the
    control plane's CPU."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine3"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)

    assert tc.post("/create_session").status_code == 401
    assert tc.post("/create_session", headers=_tok("key-acme")).status_code == 200
    assert tc.post("/training/run_demo", json={"num_shards": 2, "num_rounds": 1, "local_steps": 1}).status_code == 401


# ------------------------------------------------------------- /deregister


def test_deregister_removes_the_worker_from_the_pool(client):
    """`workers` only ever grew — a decommissioned machine stayed in
    /workers and in the Grid forever, indistinguishable from a broken
    one."""
    tc, qs = client
    token = _register(tc)
    assert "w1" in tc.get("/workers").json()

    resp = tc.post("/deregister/w1", headers=_tok(token))

    assert resp.status_code == 200
    assert resp.json()["deregistered"] == "w1"
    assert "w1" not in tc.get("/workers").json()
    assert "w1" not in qs.workers


def test_deregister_requires_being_that_worker(client):
    """Evicting someone else's machine from the pool would be a denial of
    service with extra steps."""
    tc, _ = client
    _register(tc, "w1")
    intruder = _register(tc, "w2")

    assert tc.post("/deregister/w1").status_code == 403
    assert tc.post("/deregister/w1", headers=_tok(intruder)).status_code == 403
    assert tc.post("/deregister/nobody").status_code == 404
    assert "w1" in tc.get("/workers").json()


def test_deregister_returns_an_earmarked_job_to_the_queue(client):
    """A job the match step had reserved for this worker but which it
    never collected must go back on the queue, not sit in a dict keyed by
    a name that no longer exists."""
    tc, qs = client
    token = _register(tc)
    job_id = _submit(tc)
    qs._run_match_cycle()
    assert qs.pending_assignment["w1"]["id"] == job_id
    assert qs.job_queue == []

    tc.post("/deregister/w1", headers=_tok(token))

    assert qs.pending_assignment == {}
    assert [j["id"] for j in qs.job_queue] == [job_id]
