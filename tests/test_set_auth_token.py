"""tron.set_auth_token must reach the real X-TRON-AUTH header that
tron.remote sends on /submit and /status — not just store a value
nothing reads."""
import tron
from tron.remote import _api_auth_headers


def test_set_auth_token_reaches_the_submit_header(monkeypatch):
    # setenv first so monkeypatch records the original state and removes the
    # var again at teardown -- set_auth_token writes os.environ directly, and a
    # leaked token would lock every later queue_server test behind auth.
    monkeypatch.setenv("TRON_API_AUTH_TOKEN", "placeholder")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN")
    assert _api_auth_headers() == {}
    tron.set_auth_token("tenant-key-123")
    assert _api_auth_headers() == {"X-TRON-AUTH": "tenant-key-123"}


def test_set_auth_token_is_exported():
    assert "set_auth_token" in tron.__all__
