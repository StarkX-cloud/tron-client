"""Tests for TRON_TENANTS — real multi-tenant isolation on top of the
existing TRON_API_AUTH_TOKEN auth.

The guarantee this pins: a job submitted by one tenant can never be
handed to another tenant's worker (neither through /next_job's local
fallback nor through the periodic _run_match_cycle match step), and one
tenant can never read another tenant's job status/result. Unset (the
local-dev/test default): every caller shares DEFAULT_TENANT_ID, which is
this server's original single-tenant behavior, unchanged.
"""
import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def single_tenant_client(tmp_path, monkeypatch):
    """No TRON_TENANTS set — the local-dev/test default."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


@pytest.fixture
def multi_tenant_client(tmp_path, monkeypatch):
    """Two real tenants configured: 'key-acme' -> acme, 'key-globex' -> globex."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme,key-globex:globex")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _submit(tc, key, fn_b64="ZmFrZS1mdW5jdGlvbi1ieXRlcw=="):
    headers = {"X-TRON-AUTH": key} if key else {}
    return tc.post("/submit", json={"function": fn_b64}, headers=headers)


def _register(tc, key, name):
    headers = {"X-TRON-AUTH": key} if key else {}
    return tc.post("/register_worker", json={"name": name}, headers=headers)


def _worker_token(tc, key, name):
    resp = _register(tc, key, name)
    assert resp.status_code == 200
    return resp.json()["auth_token"]


def _next_job(tc, name, worker_token):
    """/next_job and /complete authenticate the *worker* now (see
    queue_server.py's _require_worker_auth — before that, either route
    served anyone who knew a worker's name). A real worker always sends
    the token it was issued at registration, so these helpers do too."""
    return tc.get(f"/next_job/{name}", headers={"X-TRON-AUTH": worker_token})


def _complete(tc, job_id, worker_token, result):
    return tc.post(
        f"/complete/{job_id}", json={"result": result},
        headers={"X-TRON-AUTH": worker_token},
    )


def test_unconfigured_everything_shares_default_tenant(single_tenant_client):
    tc, qs = single_tenant_client
    reg = _register(tc, None, "w1")
    assert reg.status_code == 200
    assert qs.workers["w1"]["tenant_id"] == qs.DEFAULT_TENANT_ID

    sub = _submit(tc, None)
    assert sub.status_code == 200
    job_id = sub.json()["job_id"]
    assert qs.job_store[job_id]["tenant_id"] == qs.DEFAULT_TENANT_ID

    nj = _next_job(tc, "w1", reg.json()["auth_token"])
    assert nj.json()["job"]["id"] == job_id


def test_wrong_tenant_key_is_401(multi_tenant_client):
    tc, _ = multi_tenant_client
    assert _submit(tc, "not-a-real-key").status_code == 401
    assert _register(tc, "not-a-real-key", "w1").status_code == 401
    assert _submit(tc, None).status_code == 401


def test_register_and_submit_tag_the_right_tenant(multi_tenant_client):
    tc, qs = multi_tenant_client
    _register(tc, "key-acme", "acme-w1")
    _register(tc, "key-globex", "globex-w1")
    assert qs.workers["acme-w1"]["tenant_id"] == "acme"
    assert qs.workers["globex-w1"]["tenant_id"] == "globex"

    sub = _submit(tc, "key-acme")
    job_id = sub.json()["job_id"]
    assert qs.job_store[job_id]["tenant_id"] == "acme"


def test_next_job_never_hands_a_job_to_the_wrong_tenants_worker(multi_tenant_client):
    """The local-fallback path in /next_job (no periodic match cycle run
    yet) — the real vector this whole feature exists to close."""
    tc, _ = multi_tenant_client
    acme_token = _worker_token(tc, "key-acme", "acme-w1")
    globex_token = _worker_token(tc, "key-globex", "globex-w1")
    sub = _submit(tc, "key-acme")
    job_id = sub.json()["job_id"]

    # globex's worker polls first — must NOT see acme's job.
    nj_globex = _next_job(tc, "globex-w1", globex_token)
    assert nj_globex.json()["job"] is None

    # acme's own worker gets it.
    nj_acme = _next_job(tc, "acme-w1", acme_token)
    assert nj_acme.json()["job"]["id"] == job_id

    # And globex's *key* can't stand in for acme's worker token either —
    # a valid tenant credential is not a licence to drain another
    # tenant's worker queue.
    assert _next_job(tc, "acme-w1", "key-globex").status_code == 403


def test_match_cycle_never_assigns_across_tenants(multi_tenant_client):
    """The periodic match step (_run_match_cycle) — the other real path a
    job reaches a worker through, separate from /next_job's own fallback."""
    tc, qs = multi_tenant_client
    _register(tc, "key-acme", "acme-w1")
    _register(tc, "key-globex", "globex-w1")
    sub = _submit(tc, "key-acme")
    job_id = sub.json()["job_id"]

    qs._run_match_cycle()

    assert "globex-w1" not in qs.pending_assignment
    assert qs.pending_assignment.get("acme-w1", {}).get("id") == job_id


def test_status_and_result_are_tenant_scoped(multi_tenant_client):
    tc, _ = multi_tenant_client
    sub = _submit(tc, "key-acme")
    job_id = sub.json()["job_id"]

    own = tc.get(f"/status/{job_id}", headers={"X-TRON-AUTH": "key-acme"})
    assert own.status_code == 200
    assert own.json()["status"] == "queued"

    other = tc.get(f"/status/{job_id}", headers={"X-TRON-AUTH": "key-globex"})
    assert other.status_code == 200
    assert other.json()["status"] == "not_found"

    other_result = tc.get(f"/result/{job_id}", headers={"X-TRON-AUTH": "key-globex"})
    assert other_result.json()["status"] == "not_found"


def test_status_requires_auth_once_tenants_are_configured(multi_tenant_client):
    tc, _ = multi_tenant_client
    sub = _submit(tc, "key-acme")
    job_id = sub.json()["job_id"]
    assert tc.get(f"/status/{job_id}").status_code == 401


def test_a_full_two_tenant_run_each_only_sees_its_own_job(multi_tenant_client):
    """End-to-end: two tenants submit at the same time, each worker only
    ever executes its own tenant's job, and each tenant only ever reads
    its own job's result."""
    tc, _ = multi_tenant_client
    acme_token = _worker_token(tc, "key-acme", "acme-w1")
    globex_token = _worker_token(tc, "key-globex", "globex-w1")

    acme_job = _submit(tc, "key-acme").json()["job_id"]
    globex_job = _submit(tc, "key-globex").json()["job_id"]

    acme_next = _next_job(tc, "acme-w1", acme_token).json()["job"]
    globex_next = _next_job(tc, "globex-w1", globex_token).json()["job"]
    assert acme_next["id"] == acme_job
    assert globex_next["id"] == globex_job

    _complete(tc, acme_job, acme_token, {"status": "ok", "result": "acme done"})
    _complete(tc, globex_job, globex_token, {"status": "ok", "result": "globex done"})

    acme_result = tc.get(f"/result/{acme_job}", headers={"X-TRON-AUTH": "key-acme"}).json()
    assert acme_result["result"] == {"status": "ok", "result": "acme done"}
    assert tc.get(f"/result/{acme_job}", headers={"X-TRON-AUTH": "key-globex"}).json()["status"] == "not_found"
