"""Tests for TRON_API_AUTH_TOKEN, the access control on /submit and
/register_worker|/register.

Found while scoping a real pilot: both had zero access control — anyone
who found the master's URL could submit arbitrary cloudpickle code for
this project's own workers to execute (/submit), or register a fake
worker to start receiving real jobs (/register_worker). These tests pin
the fix using the same fail-open/fail-closed contract as
TRON_TRAINING_AUTH_TOKEN (test_training_auth.py): open when unset, so
every other test file and the loopback example are unaffected; closed
once set, including rejecting a correct token sent over a connection a
TLS-terminating proxy marked as plain HTTP.
"""
import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def open_client(tmp_path, monkeypatch):
    """No TRON_API_AUTH_TOKEN set — the local-dev/test default."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


@pytest.fixture
def guarded_client(tmp_path, monkeypatch):
    """A secret is configured — the real-deployment case."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_API_AUTH_TOKEN", "correct-horse-battery-staple")
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _submit(tc, headers=None):
    return tc.post(
        "/submit",
        json={"function": "ZmFrZS1mdW5jdGlvbi1ieXRlcw=="},
        headers=headers or {},
    )


def _register(tc, headers=None):
    return tc.post("/register_worker", json={"name": "w-auth"}, headers=headers or {})


def test_no_secret_configured_submit_and_register_are_open(open_client):
    tc, _ = open_client
    assert _submit(tc).status_code == 200
    assert _register(tc).status_code == 200


def test_secret_configured_submit_without_header_is_401(guarded_client):
    tc, _ = guarded_client
    assert _submit(tc).status_code == 401


def test_secret_configured_register_without_header_is_401(guarded_client):
    tc, _ = guarded_client
    assert _register(tc).status_code == 401


def test_secret_configured_register_alias_without_header_is_401(guarded_client):
    """/register is an explicit alias for /register_worker — same guard."""
    tc, _ = guarded_client
    resp = tc.post("/register", json={"name": "w-auth"})
    assert resp.status_code == 401


def test_secret_configured_wrong_token_is_401(guarded_client):
    tc, _ = guarded_client
    assert _submit(tc, headers={"X-TRON-AUTH": "not-the-secret"}).status_code == 401


def test_secret_configured_plain_http_is_rejected_even_with_correct_token(guarded_client):
    tc, _ = guarded_client
    resp = _submit(
        tc, headers={"X-TRON-AUTH": "correct-horse-battery-staple", "X-Forwarded-Proto": "http"}
    )
    assert resp.status_code == 400


def test_secret_configured_correct_token_succeeds(guarded_client):
    tc, _ = guarded_client
    headers = {"X-TRON-AUTH": "correct-horse-battery-staple"}
    assert _submit(tc, headers=headers).status_code == 200
    assert _register(tc, headers=headers).status_code == 200


def test_training_token_does_not_satisfy_api_guard(tmp_path, monkeypatch):
    """The two scopes are deliberately separate — a training-wire secret
    must not silently double as the job-submission secret, and vice
    versa."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_API_AUTH_TOKEN", "api-secret")
    monkeypatch.setenv("TRON_TRAINING_AUTH_TOKEN", "training-secret")
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)

    assert _submit(tc, headers={"X-TRON-AUTH": "training-secret"}).status_code == 401
    assert _submit(tc, headers={"X-TRON-AUTH": "api-secret"}).status_code == 200


def test_heartbeat_route_is_unaffected(guarded_client):
    """The heartbeat family already has its own per-worker token
    mechanism (see queue_server.py's heartbeat()) — TRON_API_AUTH_TOKEN
    doesn't additionally guard it.

    /workers used to be listed here too as "out of scope for this fix" —
    that changed once tests/test_tenant_scoped_reads.py closed the
    list-endpoint gap: /workers (and the other read/list routes) now
    requires the same auth as /submit, since showing every tenant's
    worker names and job data to anyone with *a* valid key was itself
    the gap. See that test file for the current coverage of /workers.

    What "unaffected" means precisely: the API token is not what opens
    this route, and the worker's own registration token is — and that
    rejection is now a real HTTP 403, not a `{...}, 403` tuple that
    FastAPI served as a 200 with an array body while the worker logged
    "heartbeat ok" and polled on forever."""
    tc, _ = guarded_client
    headers = {"X-TRON-AUTH": "correct-horse-battery-staple"}
    reg = _register(tc, headers=headers)
    assert reg.status_code == 200
    worker_name = reg.json()["worker_name"]
    worker_token = reg.json()["auth_token"]

    # The worker's own token opens it; the API token does not stand in
    # for it, and neither does omitting the header.
    assert tc.post(
        f"/heartbeat/{worker_name}", headers={"X-TRON-AUTH": worker_token}
    ).status_code == 200
    assert tc.post(f"/heartbeat/{worker_name}").status_code == 403
    assert tc.post(f"/heartbeat/{worker_name}", headers=headers).status_code == 403
    assert tc.post("/heartbeat/nobody-by-that-name").status_code == 404
