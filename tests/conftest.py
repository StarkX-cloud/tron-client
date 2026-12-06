"""Suite-wide guards.

The one here exists because this suite was order-dependent: three tests
failed in a full run and passed in isolation, and the mechanism was a
`TRON_*` environment variable escaping the test that set it. That is
easy to do by accident — `tron.set_auth_token()` writes `os.environ`
directly, by design, so it reaches every client path through one config
route — and the consequence is invisible: a later test's server quietly
sits behind auth it never configured, and the failure surfaces somewhere
unrelated.

Rather than chase each leak, the fixture below makes the whole class
self-reporting and non-cascading: after every test, any `TRON_*`
variable that differs from the baseline the session started with is
restored, so one leak cannot poison the rest of the run, and the test
that leaked it fails by name instead of some innocent test failing
later.

The baseline is whatever the developer's own shell had set, not an empty
dict — TRON_SPINE_DIR and friends are legitimately exported in some
setups, and a guard that failed on those would be noise.
"""
import os

import pytest

_TRON_PREFIX = "TRON_"


def _tron_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.startswith(_TRON_PREFIX)}


@pytest.fixture(scope="session")
def tron_env_baseline() -> dict:
    return _tron_env()


@pytest.fixture(autouse=True)
def _no_tron_env_leak(tron_env_baseline):
    yield

    current = _tron_env()
    if current == tron_env_baseline:
        return

    leaked = {k: v for k, v in current.items() if tron_env_baseline.get(k) != v}
    dropped = sorted(k for k in tron_env_baseline if k not in current)

    # Restore first, so a single leak doesn't cascade into every test that
    # runs after this one.
    for key in list(current):
        if key not in tron_env_baseline:
            del os.environ[key]
    for key, value in tron_env_baseline.items():
        os.environ[key] = value

    detail = []
    if leaked:
        detail.append(f"set or changed: {leaked}")
    if dropped:
        detail.append(f"removed: {dropped}")
    pytest.fail(
        "this test leaked TRON_* environment state into the rest of the suite "
        "(" + "; ".join(detail) + "). Use monkeypatch.setenv/delenv, and if the "
        "code under test writes os.environ itself — tron.set_auth_token does — "
        "clear it in a fixture that runs on the way out too. The environment has "
        "been restored so later tests aren't affected."
    )
