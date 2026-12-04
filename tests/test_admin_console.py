"""The operator side of a pilot: create one from the console, see every
pilot's machines and jobs in one place, and end a pilot with revoke."""
import importlib
import json

import pytest
from fastapi.testclient import TestClient

ADMIN = {"X-TRON-AUTH": "admin-secret"}


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server, tmp_path


def _create(tc, tenant_id, label=None):
    return tc.post("/admin/tenants", json={"tenant_id": tenant_id, "label": label or tenant_id}, headers=ADMIN)


def test_create_returns_everything_the_onboarding_message_needs(server):
    tc, _, _ = server
    body = _create(tc, "acme-ai", "Acme AI").json()
    assert body["label"] == "Acme AI"
    assert body["server_url"].startswith("http")
    assert body["grid_url"] == f"{body['server_url']}/grid/?token={body['api_key']}"
    assert body["permanent_entry"] == f"{body['api_key']}:acme-ai"


def test_tenant_id_must_be_a_safe_slug(server):
    tc, _, _ = server
    assert _create(tc, "Acme AI!").status_code == 400
    assert _create(tc, "<script>").status_code == 400


def test_overview_shows_each_pilots_machines_and_jobs_without_keys(server):
    tc, _, _ = server
    acme = _create(tc, "acme", "Acme").json()["api_key"]
    _create(tc, "globex", "Globex")
    tc.post("/register_worker", json={"name": "acme-gpu-1", "location": "lagos"}, headers={"X-TRON-AUTH": acme})
    tc.post("/submit", json={"function": "ZmFrZQ=="}, headers={"X-TRON-AUTH": acme})

    resp = tc.get("/admin/overview", headers=ADMIN)
    assert resp.status_code == 200
    data = resp.json()
    assert acme not in json.dumps(data)
    by_id = {t["tenant_id"]: t for t in data["tenants"]}
    assert by_id["acme"]["label"] == "Acme"
    assert [w["name"] for w in by_id["acme"]["workers"]] == ["acme-gpu-1"]
    assert by_id["acme"]["workers_online"] == 1
    assert by_id["acme"]["queued"] + by_id["acme"]["running"] == 1
    assert by_id["globex"]["workers"] == [] and by_id["globex"]["queued"] == 0


def test_overview_requires_the_admin_token(server):
    tc, _, _ = server
    assert tc.get("/admin/overview").status_code == 401
    assert tc.get("/admin/overview", headers={"X-TRON-AUTH": "wrong"}).status_code == 401


def test_revoke_cuts_the_key_drops_machines_and_cancels_queued_work(server):
    tc, qs, _ = server
    acme = _create(tc, "acme").json()["api_key"]
    _create(tc, "globex")  # keeps the server in tenant mode after acme goes
    tc.post("/register_worker", json={"name": "acme-gpu-1"}, headers={"X-TRON-AUTH": acme})
    job_id = tc.post("/submit", json={"function": "ZmFrZQ=="}, headers={"X-TRON-AUTH": acme}).json()["job_id"]

    r = tc.post("/admin/tenants/acme/revoke", headers=ADMIN)
    assert r.status_code == 200
    assert r.json()["workers_removed"] == 1 and r.json()["jobs_cancelled"] == 1
    assert tc.post("/submit", json={"function": "ZmFrZQ=="}, headers={"X-TRON-AUTH": acme}).status_code == 401
    assert "acme-gpu-1" not in qs.workers
    assert qs.job_store[job_id]["status"] == "cancelled"
    assert tc.post("/admin/tenants/acme/revoke", headers=ADMIN).status_code == 404


def test_revoking_the_last_pilot_does_not_open_the_server(server):
    """A managed server (admin token set) with no tenants left must stay
    closed, not fall back to the open single-tenant dev default."""
    tc, _, _ = server
    _create(tc, "acme")
    tc.post("/admin/tenants/acme/revoke", headers=ADMIN)
    assert tc.post("/submit", json={"function": "ZmFrZQ=="}).status_code == 401
    assert tc.get("/workers").status_code == 401


def test_a_key_removed_from_tron_tenants_does_not_come_back_from_disk(tmp_path, monkeypatch):
    """Persisting env-seeded keys to tenants.json used to resurrect a key
    after it was removed from TRON_TENANTS to revoke it."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("TRON_TENANTS", "env-key:envco")
    import queue_server
    importlib.reload(queue_server)
    TestClient(queue_server.app).post("/admin/tenants", json={"tenant_id": "acme"}, headers=ADMIN)  # writes tenants.json

    monkeypatch.delenv("TRON_TENANTS")
    importlib.reload(queue_server)
    assert "env-key" not in queue_server.TENANT_KEYS
    assert "acme" in queue_server.TENANT_KEYS.values()


def test_revoking_an_env_tenant_warns_it_will_come_back(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("TRON_TENANTS", "env-key:envco")
    import queue_server
    importlib.reload(queue_server)
    r = TestClient(queue_server.app).post("/admin/tenants/envco/revoke", headers=ADMIN)
    assert "TRON_TENANTS" in r.json()["warning"]


def test_console_page_is_served(server):
    tc, _, _ = server
    r = tc.get("/console/")
    assert r.status_code == 200
    assert "TRON Console" in r.text
