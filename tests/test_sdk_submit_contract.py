"""The SDK's side of the submit contract: authentication, resource hints,
and which process the work actually runs in.

Three defects from writeup/product-readiness-audit.md, all in the paths a
customer's first integration goes through:

1. `@remote` defaulted to `local_first=True`, so the decorator this
   project leads with ran the function in the caller's own process and
   only used TRON if it raised. A real pilot-integration run hit exactly
   this: the documented snippet never touched the pool.
2. `tron/client.py` — the transport behind the legacy `@task` — sent no
   X-TRON-AUTH header, so that whole path was a 401 against any server
   with TRON_TENANTS or TRON_API_AUTH_TOKEN set.
3. `@task(gpu=True, memory=16)` collected those hints and then dropped
   them before the wire, so the scheduler never saw a GPU or memory
   requirement it was supposed to enforce.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

import tron
from tron import client as tron_client
from tron.config import auth_headers
from tron.decorators import task
from tron.remote import remote


def _fake_post_response(job_id="fake-job-id"):
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json = MagicMock(return_value={"job_id": job_id})
    return response


@pytest.fixture(autouse=True)
def no_token_configured(monkeypatch):
    """Every test here starts with no key configured."""
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)


@contextmanager
def auth_token_set(token):
    """Set the key the way the SDK really does — tron.set_auth_token
    writes os.environ directly, by design, so every client path reads it
    through one route — and clear it on the way out.

    try/finally in the test body, not a fixture: fixture teardown order
    between a module's autouse fixture and conftest's leak guard is not
    something to rely on, and a token escaping this file would put every
    later queue_server test behind auth it never configured. That is
    exactly the order-dependence tests/conftest.py now guards against."""
    try:
        tron.set_auth_token(token)
        yield
    finally:
        os.environ.pop("TRON_API_AUTH_TOKEN", None)


# ------------------------------------------------- @remote's default target


def test_remote_submits_by_default_instead_of_running_locally():
    """The default must place the work. A decorator whose entire purpose
    is deciding where code runs should not run it here and call that
    success."""
    ran_locally = []

    @remote
    def doubles(x):
        ran_locally.append(x)
        return x * 2

    with patch("tron.remote.get_config") as mock_get_config, \
         patch("tron.remote.requests.post") as mock_post:
        mock_get_config.return_value.ensure_server.return_value = "http://fake-master:9000"
        mock_post.return_value = _fake_post_response()

        doubles(5)

        assert mock_post.call_count == 1
        assert ran_locally == []


def test_local_first_is_still_available_when_asked_for_explicitly():
    @remote(local_first=True)
    def doubles(x):
        return x * 2

    with patch("tron.remote.requests.post") as mock_post:
        future = doubles(5)
        assert mock_post.call_count == 0
        assert future.get() == 10


# ------------------------------------------------------------ authentication


def test_auth_headers_is_empty_without_a_key_and_set_with_one():
    assert auth_headers() == {}
    with auth_token_set("tenant-key-123"):
        assert auth_headers() == {"X-TRON-AUTH": "tenant-key-123"}
    assert auth_headers() == {}


def test_set_auth_token_is_exported():
    assert "set_auth_token" in tron.__all__


def test_client_submit_sends_the_auth_header():
    """This path sent no header at all, which made @task unusable against
    any secured deployment."""
    with auth_token_set("tenant-key-123"), \
         patch("tron.client.get_config") as mock_get_config, \
         patch("tron.client.requests.post") as mock_post:
        mock_get_config.return_value.url = "http://fake-master:9000"
        mock_post.return_value = _fake_post_response()

        tron_client.submit("ZmFrZQ==")

        _, kwargs = mock_post.call_args
        assert kwargs["headers"] == {"X-TRON-AUTH": "tenant-key-123"}


def test_client_status_sends_the_auth_header():
    with auth_token_set("tenant-key-123"), \
         patch("tron.client.get_config") as mock_get_config, \
         patch("tron.client.requests.get") as mock_get:
        mock_get_config.return_value.url = "http://fake-master:9000"
        mock_get.return_value = MagicMock(json=MagicMock(return_value={"status": "queued"}))

        tron_client.status("job-1")

        _, kwargs = mock_get.call_args
        assert kwargs["headers"] == {"X-TRON-AUTH": "tenant-key-123"}


def test_client_submit_raises_a_clear_error_when_no_job_id_comes_back():
    """/submit answers {"error": ...} with a 200 for a missing function
    payload, so raise_for_status alone doesn't catch it — this used to be
    a bare KeyError."""
    with patch("tron.client.get_config") as mock_get_config, \
         patch("tron.client.requests.post") as mock_post:
        mock_get_config.return_value.url = "http://fake-master:9000"
        response = MagicMock(raise_for_status=MagicMock())
        response.json = MagicMock(return_value={"error": "Missing function payload"})
        mock_post.return_value = response

        with pytest.raises(RuntimeError, match="did not return a job_id"):
            tron_client.submit("ZmFrZQ==")


# ------------------------------------------------------- @task's resource hints


def test_task_forwards_gpu_and_memory_hints_to_the_submit_payload():
    @task(gpu=True, memory=16, priority=7)
    def heavy(x):
        return x

    with patch("tron.client.get_config") as mock_get_config, \
         patch("tron.client.requests.post") as mock_post:
        mock_get_config.return_value.url = "http://fake-master:9000"
        mock_post.return_value = _fake_post_response()

        heavy.submit(1)

        _, kwargs = mock_post.call_args
        payload = kwargs["json"]
        assert payload["gpu_required"] is True
        assert payload["priority"] == 7
        assert payload["min_memory_gb"] == 16
        # The hard gate, same contract @tron.remote uses.
        assert payload["required_memory_gb"] == 16


def test_task_without_a_memory_hint_declares_no_requirement():
    """"Zero unless known." @task used to default memory_gb to 1 — fine
    while the value was being discarded, wrong now that it reaches
    required_memory_gb, where it would be a 1GB requirement nobody asked
    for."""
    @task
    def light(x):
        return x

    with patch("tron.client.get_config") as mock_get_config, \
         patch("tron.client.requests.post") as mock_post:
        mock_get_config.return_value.url = "http://fake-master:9000"
        mock_post.return_value = _fake_post_response()

        light.submit(1)

        payload = mock_post.call_args[1]["json"]
        assert "required_memory_gb" not in payload
        assert payload["min_memory_gb"] == 1
        assert payload["gpu_required"] is False
