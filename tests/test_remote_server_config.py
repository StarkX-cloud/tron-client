"""A remote server set via tron.set_config_url must be used as-is: never
silently replaced by a locally launched server. Found by installing the
package the way a pilot customer would and pointing it at the live master:
the old 0.5s health check timed out over the internet, ensure_server tried
to launch queue_server.py locally, and a pip install doesn't ship that file,
so the first remote call crashed."""
import sys
from types import SimpleNamespace

import pytest

import tron.config  # noqa: F401  (ensures the module is loaded)

cfgmod = sys.modules["tron.config"]
TronConfig = cfgmod.TronConfig


def _fake_clock(monkeypatch, step):
    t = {"now": 0.0}

    def now():
        t["now"] += step
        return t["now"]

    monkeypatch.setattr(cfgmod, "time", SimpleNamespace(time=now, sleep=lambda s: None))


def test_remote_url_waits_for_the_remote_and_never_starts_local(monkeypatch):
    cfg = TronConfig()
    cfg.set_url("https://tron.example.com")
    calls = {"alive": 0}

    def alive(url, timeout=0.5):
        calls["alive"] += 1
        assert timeout >= 5, "per-try timeout must allow for real internet latency"
        return calls["alive"] >= 3  # comes up on the third try, like a cold start

    monkeypatch.setattr(TronConfig, "_is_server_alive", staticmethod(alive))
    monkeypatch.setattr(cfg, "start_local_server", lambda **kw: pytest.fail("must not start a local server"))
    _fake_clock(monkeypatch, step=1.0)

    assert cfg.ensure_server() == "https://tron.example.com"
    assert calls["alive"] == 3


def test_unreachable_remote_raises_a_clear_error(monkeypatch):
    cfg = TronConfig()
    cfg.set_url("https://tron.example.com")
    monkeypatch.setattr(TronConfig, "_is_server_alive", staticmethod(lambda url, timeout=0.5: False))
    monkeypatch.setattr(cfg, "start_local_server", lambda **kw: pytest.fail("must not start a local server"))
    _fake_clock(monkeypatch, step=30.0)

    with pytest.raises(ConnectionError, match="Could not reach the TRON server"):
        cfg.ensure_server()
