"""The cost model wired into the server: declared rates, history fed from
real completions, and the calibration report.

Unit coverage for the model itself is in tests/test_cost_model.py. This
file is about the parts that only exist once a real job has run through
the real endpoints — including the one thing a unit test cannot check,
that an unpriced machine's cost comes back as unknown through the API
rather than as 0.
"""
import importlib

import pytest
from fastapi.testclient import TestClient

ADMIN = {"X-TRON-AUTH": "admin-secret"}
# A tenant key, because a server with TRON_ADMIN_TOKEN set and no tenants
# is deliberately closed to tenant-facing routes (see _require_api_auth:
# revoking the last pilot must not reopen the server to anyone). So this
# fixture is the realistic shape — an administered deployment with one
# pilot on it.
TENANT = {"X-TRON-AUTH": "key-acme"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TRON_WORKER_RATES", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name="w1"):
    resp = tc.post("/register_worker", json={"name": name, "memory_gb": 8}, headers=TENANT)
    assert resp.status_code == 200
    return resp.json()["auth_token"]


def _run_a_job(tc, token, worker="w1", function="PAYLOAD", result=None):
    """Submit, claim and complete one job for real, through the endpoints."""
    job_id = tc.post("/submit", json={"function": function, "priority": 5},
                     headers=TENANT).json()["job_id"]
    claimed = tc.get(f"/next_job/{worker}", headers={"X-TRON-AUTH": token})
    assert claimed.status_code == 200
    assert claimed.json()["job"]["id"] == job_id
    done = tc.post(
        f"/complete/{job_id}",
        json={"result": result if result is not None else {"status": "ok"}},
        headers={"X-TRON-AUTH": token},
    )
    assert done.status_code == 200
    return job_id


# ------------------------------------------------------------ rate config


def test_rates_from_the_environment_are_read_live(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_WORKER_RATES", "gpu-box:1.20,cpu-box:0.05")
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    import queue_server
    importlib.reload(queue_server)

    card = queue_server._rate_card()
    assert card.rate("gpu-box") == 1.20
    assert card.rate("cpu-box") == 0.05
    assert card.rate("unlisted") is None

    # Live, not captured at import — the same property the auth config has.
    monkeypatch.setenv("TRON_WORKER_RATES", "gpu-box:9.99")
    assert queue_server._rate_card().rate("gpu-box") == 9.99


def test_a_malformed_env_entry_is_skipped_not_guessed_at(tmp_path, monkeypatch):
    """A mis-parsed rate would silently misprice real placements, which is
    worse than having no rate at all."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_WORKER_RATES", "good:1.5,broken:not-a-number,:0.5,alsogood:2")
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    import queue_server
    importlib.reload(queue_server)

    card = queue_server._rate_card()
    assert card.rate("good") == 1.5
    assert card.rate("alsogood") == 2.0
    assert card.rate("broken") is None


def test_setting_and_withdrawing_a_rate_at_runtime(client):
    tc, qs = client

    assert tc.post("/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": 2.5},
                   headers=ADMIN).json()["usd_per_hour"] == 2.5
    assert qs._rate_card().rate("w1") == 2.5

    # null withdraws; it is NOT the same as 0.
    assert tc.post("/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": None},
                   headers=ADMIN).json()["usd_per_hour"] is None
    assert qs._rate_card().rate("w1") is None


def test_a_declared_zero_rate_differs_from_no_rate(client):
    """"This box costs me nothing" is real information about already-owned
    hardware and must not be confused with nobody having said anything."""
    tc, qs = client
    tc.post("/admin/worker_rates", json={"worker_name": "owned", "usd_per_hour": 0},
            headers=ADMIN)

    assert qs._rate_card().rate("owned") == 0.0
    assert qs._rate_card().cost_usd("owned", 3600) == 0.0
    assert qs._rate_card().cost_usd("never-declared", 3600) is None


def test_rate_endpoint_validation_and_auth(client):
    tc, _ = client

    assert tc.post("/admin/worker_rates", json={"usd_per_hour": 1.0}, headers=ADMIN).status_code == 400
    assert tc.post("/admin/worker_rates", json={"worker_name": "w"}, headers=ADMIN).status_code == 400
    assert tc.post("/admin/worker_rates", json={"worker_name": "w", "usd_per_hour": "cheap"},
                   headers=ADMIN).status_code == 400
    assert tc.post("/admin/worker_rates", json={"worker_name": "w", "usd_per_hour": -1},
                   headers=ADMIN).status_code == 400
    # Pricing is an operator action, not a tenant one.
    assert tc.post("/admin/worker_rates", json={"worker_name": "w", "usd_per_hour": 1}).status_code == 401


def test_runtime_rates_survive_a_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.delenv("TRON_WORKER_RATES", raising=False)
    import queue_server
    importlib.reload(queue_server)
    TestClient(queue_server.app).post(
        "/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": 3.0}, headers=ADMIN)

    importlib.reload(queue_server)

    assert queue_server._rate_card().rate("w1") == 3.0


def test_the_rate_list_names_the_machines_with_no_rate(client):
    """Those are the ones placement cannot reason about economically, so
    they are the useful half of this report."""
    tc, _ = client
    _register(tc, "priced")
    _register(tc, "unpriced")
    tc.post("/admin/worker_rates", json={"worker_name": "priced", "usd_per_hour": 1.0},
            headers=ADMIN)

    body = tc.get("/admin/worker_rates", headers=ADMIN).json()

    assert body["rates"] == {"priced": 1.0}
    assert body["registered_workers_without_a_rate"] == ["unpriced"]
    assert "not measured cloud prices" in body["note"]


# ----------------------------------------------- history from real jobs


def test_a_completed_job_records_a_real_runtime(client):
    tc, qs = client
    token = _register(tc)

    _run_a_job(tc, token)

    assert qs.runtime_history.sample_count() == 1
    assert qs.runtime_history.known_work() == 1


def test_a_second_run_of_the_same_work_becomes_a_prediction(client):
    """The point of keying on fn_hash: the same function and arguments is
    the same computation, so the second run is predictable from the
    first."""
    tc, qs = client
    token = _register(tc)

    _run_a_job(tc, token)
    fn_hash = next(iter(qs.job_store.values()))["fn_hash"]
    predicted = qs.runtime_history.predict(fn_hash, "w1")

    assert predicted is not None
    assert predicted.basis == "this_worker"
    assert predicted.seconds > 0


def test_different_work_is_not_predicted_from_unrelated_history(client):
    tc, qs = client
    token = _register(tc)
    _run_a_job(tc, token, function="PAYLOAD-A")

    other_hash = "a-hash-nothing-has-run"
    assert qs.runtime_history.predict(other_hash, "w1") is None


def test_history_and_calibration_survive_a_restart(client, tmp_path, monkeypatch):
    tc, qs = client
    token = _register(tc)
    _run_a_job(tc, token)
    assert qs.runtime_history.sample_count() == 1

    # Same spine directory: a new process reads what the old one wrote.
    importlib.reload(qs)

    assert qs.runtime_history.sample_count() == 1
    assert qs.calibration_log.report()["placements_recorded"] == 1


# -------------------------------------------------- the calibration report


def test_calibration_reports_coverage_before_error(client):
    """A first job has no prediction to be scored against — that is the
    honest common case, and the report says so rather than printing a
    zero error."""
    tc, _ = client
    token = _register(tc)
    _run_a_job(tc, token)

    report = tc.get("/cost/calibration", headers=TENANT).json()

    assert report["placements_recorded"] == 1
    assert report["placements_with_a_prediction"] == 0
    assert report["prediction_coverage"] == 0.0
    assert report["runtime_error"] is None
    assert "nothing to calibrate" in report["note"]


def test_calibration_reports_unpriced_workers(client):
    """A deployment can have good runtime predictions and no cost numbers
    at all, because cost needs a rate somebody declared."""
    tc, _ = client
    token = _register(tc)
    _run_a_job(tc, token)

    report = tc.get("/cost/calibration", headers=TENANT).json()

    assert report["unpriced_workers"] == 1
    assert report["priced_workers"] == 0
    assert report["runtime_samples_recorded"] == 1


def test_actual_cost_is_recorded_once_a_rate_is_declared(client):
    tc, qs = client
    token = _register(tc)
    tc.post("/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": 36.0},
            headers=ADMIN)

    _run_a_job(tc, token)

    record = qs.calibration_log.records[-1]
    assert record.actual_cost_usd is not None
    # $36/hour is a cent per second, so the actual cost must track the
    # measured runtime rather than being a constant.
    assert record.actual_cost_usd == pytest.approx(record.actual_seconds * 0.01, rel=1e-6)


def test_actual_cost_is_none_for_an_unpriced_worker(client):
    """The invariant the whole model is built around: an unpriced run cost
    an unknown amount, not nothing."""
    tc, qs = client
    token = _register(tc)

    _run_a_job(tc, token)

    assert qs.calibration_log.records[-1].actual_cost_usd is None


def test_calibration_is_scoped_to_the_callers_own_tenant(tmp_path, monkeypatch):
    """One tenant's prediction accuracy comes from its own job runtimes; a
    cross-tenant report would leak both that other tenants exist and how
    long their work takes."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme,key-globex:globex")
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TRON_WORKER_RATES", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)

    acme = {"X-TRON-AUTH": "key-acme"}
    globex = {"X-TRON-AUTH": "key-globex"}
    worker_token = tc.post("/register_worker", json={"name": "acme-w1"},
                           headers=acme).json()["auth_token"]
    job_id = tc.post("/submit", json={"function": "ACME"}, headers=acme).json()["job_id"]
    tc.get("/next_job/acme-w1", headers={"X-TRON-AUTH": worker_token})
    tc.post(f"/complete/{job_id}", json={"result": {"status": "ok"}},
            headers={"X-TRON-AUTH": worker_token})

    assert tc.get("/cost/calibration", headers=acme).json()["placements_recorded"] == 1
    assert tc.get("/cost/calibration", headers=globex).json()["placements_recorded"] == 0
    assert tc.get("/cost/calibration").status_code == 401


def test_a_completion_that_cannot_be_measured_records_no_runtime(client):
    """/complete reports runtime 0 when the worker entry was already gone.
    Recording that would drag predictions toward zero and therefore toward
    a fabricated $0.00 cost."""
    tc, qs = client
    token = _register(tc)
    job_id = tc.post("/submit", json={"function": "PAYLOAD"}, headers=TENANT).json()["job_id"]
    tc.get("/next_job/w1", headers={"X-TRON-AUTH": token})

    qs._record_cost_outcome(job_id, "w1", 0, {})

    assert qs.runtime_history.sample_count() == 0
