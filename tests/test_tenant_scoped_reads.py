"""Tests for tenant-scoped read/list endpoints — the gap named explicitly
in ROADMAP.md after tests/test_multi_tenancy.py shipped: execution and
result isolation were real, but /workers, /running, /queue, /history,
/active_jobs, /topology, /spine/events, /spine/task and
/scheduler/whatif still showed every tenant's data to every other
tenant. These pin that it's actually closed now, and that nothing
changes when TRON_TENANTS isn't configured.
"""
import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def single_tenant_client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


@pytest.fixture
def two_tenants(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme,key-globex:globex")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)

    def h(key):
        return {"X-TRON-AUTH": key}

    tc.post("/register_worker", json={"name": "acme-w1"}, headers=h("key-acme"))
    tc.post("/register_worker", json={"name": "globex-w1"}, headers=h("key-globex"))
    acme_job = tc.post("/submit", json={"function": "ZmFrZQ=="}, headers=h("key-acme")).json()["job_id"]
    globex_job = tc.post("/submit", json={"function": "ZmFrZQ=="}, headers=h("key-globex")).json()["job_id"]
    return tc, queue_server, acme_job, globex_job, h


def test_unconfigured_reads_are_unaffected(single_tenant_client):
    tc, qs = single_tenant_client
    tc.post("/register_worker", json={"name": "w1"})
    job_id = tc.post("/submit", json={"function": "ZmFrZQ=="}).json()["job_id"]

    assert "w1" in tc.get("/workers").json()
    assert any(j["id"] == job_id for j in tc.get("/queue").json()["queue"])
    assert any(j["id"] == job_id for j in tc.get("/history").json()["jobs"])
    assert tc.get("/spine/task/" + job_id).json()["task_id"] == job_id


def test_workers_endpoint_is_tenant_scoped(two_tenants):
    tc, _, _, _, h = two_tenants
    acme_view = tc.get("/workers", headers=h("key-acme")).json()
    globex_view = tc.get("/workers", headers=h("key-globex")).json()
    assert "acme-w1" in acme_view and "globex-w1" not in acme_view
    assert "globex-w1" in globex_view and "acme-w1" not in globex_view


def test_queue_and_history_are_tenant_scoped(two_tenants):
    tc, _, acme_job, globex_job, h = two_tenants
    acme_queue_ids = [j["id"] for j in tc.get("/queue", headers=h("key-acme")).json()["queue"]]
    assert acme_job in acme_queue_ids and globex_job not in acme_queue_ids

    globex_history_ids = [j["id"] for j in tc.get("/history", headers=h("key-globex")).json()["jobs"]]
    assert globex_job in globex_history_ids and acme_job not in globex_history_ids


def test_running_and_active_jobs_are_tenant_scoped(two_tenants):
    tc, qs, acme_job, globex_job, h = two_tenants
    # /next_job authenticates the worker now (queue_server.py's
    # _require_worker_auth), so claim each job as the worker it belongs
    # to, with the token registration issued it.
    def claim(name):
        token = qs.workers[name]["auth_token"]
        return tc.get(f"/next_job/{name}", headers={"X-TRON-AUTH": token})

    assert claim("acme-w1").status_code == 200
    assert claim("globex-w1").status_code == 200

    acme_running = tc.get("/running", headers=h("key-acme")).json()
    assert acme_job in acme_running and globex_job not in acme_running

    globex_active_ids = [e["job"]["id"] for e in tc.get("/active_jobs", headers=h("key-globex")).json()["active_jobs"]]
    assert globex_job in globex_active_ids and acme_job not in globex_active_ids


def test_topology_is_tenant_scoped(two_tenants):
    tc, _, _, _, h = two_tenants
    acme_topo = tc.get("/topology", headers=h("key-acme")).json()
    assert list(acme_topo.keys()) == ["acme-w1"]


def test_spine_events_and_task_are_tenant_scoped(two_tenants):
    tc, _, acme_job, globex_job, h = two_tenants
    globex_events = tc.get("/spine/events", headers=h("key-globex")).json()["events"]
    globex_task_ids = {e["task_id"] for e in globex_events}
    assert globex_job in globex_task_ids
    assert acme_job not in globex_task_ids

    assert tc.get(f"/spine/task/{acme_job}", headers=h("key-globex")).json()["status"] == "not_found"
    assert tc.get(f"/spine/task/{acme_job}", headers=h("key-acme")).json()["task_id"] == acme_job


def test_scheduler_whatif_is_tenant_scoped(two_tenants):
    tc, _, acme_job, globex_job, h = two_tenants
    resp = tc.post("/scheduler/whatif", json={"overrides": {}}, headers=h("key-acme")).json()
    assert resp["queued_jobs"] == [acme_job]
    assert resp["idle_workers"] == ["acme-w1"]


def test_reads_require_auth_once_tenants_configured(two_tenants):
    tc, _, _, _, _ = two_tenants
    assert tc.get("/workers").status_code == 401
    assert tc.get("/queue").status_code == 401
    assert tc.get("/spine/events").status_code == 401
    assert tc.post("/scheduler/whatif", json={}).status_code == 401
