"""Tests for POST/GET /admin/tenants — turns "hand-edit TRON_TENANTS and
redeploy" into one authenticated API call, the gap between real
multi-tenant isolation existing (tests/test_multi_tenancy.py,
tests/test_tenant_scoped_reads.py) and actually onboarding a new tenant
being a few clicks. Guarded by TRON_ADMIN_TOKEN, which — unlike every
other token in this file — fails CLOSED when unset, since an open
provisioning endpoint would let anyone mint a tenant and its API key.
"""
import importlib
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def admin_client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server, tmp_path


def _create(tc, token, tenant_id):
    headers = {"X-TRON-AUTH": token} if token else {}
    return tc.post("/admin/tenants", json={"tenant_id": tenant_id}, headers=headers)


def test_admin_endpoint_fails_closed_when_token_unset(tmp_path, monkeypatch):
    """Unlike every other gate in this file, no TRON_ADMIN_TOKEN means
    refuse outright -- not the usual "open" dev default."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_ADMIN_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)
    resp = tc.post("/admin/tenants", json={"tenant_id": "acme"})
    assert resp.status_code == 503


def test_wrong_admin_token_is_401(admin_client):
    tc, _, _ = admin_client
    assert _create(tc, "not-the-admin-secret", "acme").status_code == 401


def test_create_tenant_returns_a_working_key_and_grid_url(admin_client):
    tc, qs, _ = admin_client
    resp = _create(tc, "admin-secret", "acme")
    assert resp.status_code == 200
    body = resp.json()
    assert body["tenant_id"] == "acme"
    assert body["api_key"]
    assert body["grid_url"].endswith("/grid/?token=" + body["api_key"])
    assert qs.TENANT_KEYS[body["api_key"]] == "acme"

    # the key actually works end-to-end, immediately, no restart needed
    sub = tc.post("/submit", json={"function": "ZmFrZQ=="}, headers={"X-TRON-AUTH": body["api_key"]})
    assert sub.status_code == 200


def test_duplicate_tenant_id_is_409(admin_client):
    tc, _, _ = admin_client
    assert _create(tc, "admin-secret", "acme").status_code == 200
    assert _create(tc, "admin-secret", "acme").status_code == 409


def test_missing_tenant_id_is_400(admin_client):
    tc, _, _ = admin_client
    resp = tc.post("/admin/tenants", json={}, headers={"X-TRON-AUTH": "admin-secret"})
    assert resp.status_code == 400


def test_list_tenants_never_returns_keys(admin_client):
    tc, _, _ = admin_client
    _create(tc, "admin-secret", "acme")
    _create(tc, "admin-secret", "globex")
    resp = tc.get("/admin/tenants", headers={"X-TRON-AUTH": "admin-secret"})
    assert resp.status_code == 200
    body = resp.json()
    assert sorted(body["tenants"]) == ["acme", "globex"]
    assert "api_key" not in json.dumps(body)


def test_provisioned_tenant_survives_a_restart(admin_client):
    """The real point of persisting to tenants.json: a tenant created
    before a deploy/restart is still there after one, with no env var
    to hand-edit."""
    tc, qs, tmp_path = admin_client
    body = _create(tc, "admin-secret", "acme").json()
    api_key = body["api_key"]

    # simulate a restart: reload the module fresh, same TRON_SPINE_DIR
    importlib.reload(qs)
    tc2 = TestClient(qs.app)
    assert qs.TENANT_KEYS.get(api_key) == "acme"
    sub = tc2.post("/submit", json={"function": "ZmFrZQ=="}, headers={"X-TRON-AUTH": api_key})
    assert sub.status_code == 200
