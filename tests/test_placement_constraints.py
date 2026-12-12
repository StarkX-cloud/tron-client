"""Placement constraints (tron/spine/placement.py): a job may declare
where it is and isn't allowed to run — by site, by provider, or by data
residency — independent of whether it fits.

This is the real, closeable half of two gaps the pilot-lead research
turned up (marketing/leads/leads_data.py's PATTERNS): "many providers,
many sites" (spread/avoid-provider rules) and "data that can't move"
(in-country hosting, e.g. Nigeria's cloud policy; a federated network
like Owkin's that can never let a hospital's data leave that hospital).
"""
import importlib

import pytest
from fastapi.testclient import TestClient

from tron.spine.matcher import infeasibility_reason, match_jobs_to_workers, score_pair
from tron.spine.placement import placement_allowed, placement_denial_reason, sanitize_str_list
from tron.spine.topology import TopologyMap


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TRON_ADMIN_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name, **worker_fields):
    body = {"name": name, "memory_gb": 8, **worker_fields}
    resp = tc.post("/register_worker", json=body)
    assert resp.status_code == 200
    return resp.json()["auth_token"]


def _run_a_job(tc, qs, worker_name, token, function="PAYLOAD", result=None):
    """Submit, let the match cycle assign it, claim and complete one job
    for real through the actual endpoints — the shape /verify's replica
    goes through too."""
    job_id = tc.post("/submit", json={"function": function, "priority": 5}).json()["job_id"]
    qs._run_match_cycle()
    claimed = tc.get(f"/next_job/{worker_name}", headers={"X-TRON-AUTH": token})
    assert claimed.json()["job"]["id"] == job_id
    done = tc.post(f"/complete/{job_id}", json={"result": result if result is not None else {"status": "ok"}},
                   headers={"X-TRON-AUTH": token})
    assert done.status_code == 200
    return job_id


# -------------------------------------------------------------- sanitizing


def test_sanitize_drops_junk_not_trusts_it():
    assert sanitize_str_list(["Lagos", "", 7, None, "  NG "]) == ["lagos", "ng"]
    assert sanitize_str_list("lagos") == []
    assert sanitize_str_list(None) == []


# ----------------------------------------------------------- the pure rule


def test_unconstrained_job_is_unaffected():
    """Every field defaults to [] — a job that declares none of them
    places exactly as before this module existed."""
    assert placement_denial_reason({}, {}) is None
    assert placement_denial_reason({}, {"location": "lagos", "country": "ng", "provider": "kasi"}) is None


def test_allowed_sites_is_an_allow_list():
    job = {"allowed_sites": ["Lagos", "Newark"]}
    assert placement_allowed(job, {"location": "Lagos"})
    assert placement_allowed(job, {"location": "newark"})
    assert not placement_allowed(job, {"location": "Fremont"})
    reason = placement_denial_reason(job, {"location": "Fremont"})
    assert "fremont" in reason and "lagos" in reason


def test_denied_sites_is_a_blocklist():
    job = {"denied_sites": ["fremont"]}
    assert placement_allowed(job, {"location": "Lagos"})
    assert not placement_allowed(job, {"location": "Fremont"})


def test_a_site_unreported_by_the_worker_fails_an_allow_list():
    """Unlike residency, this isn't the fail-closed exception — it's just
    that 'unreported' genuinely isn't any of the listed sites."""
    reason = placement_denial_reason({"allowed_sites": ["lagos"]}, {"location": "unknown"})
    assert "unreported" in reason


def test_denied_providers_blocks_that_provider_only():
    job = {"denied_providers": ["hyperscaler-x"]}
    assert not placement_allowed(job, {"provider": "hyperscaler-x"})
    assert placement_allowed(job, {"provider": "hyperscaler-y"})
    assert placement_allowed(job, {})  # no provider reported, nothing to deny


def test_residency_fails_closed_on_an_unreported_country():
    """The one deliberate exception to 'zero unless known' in this
    codebase — spelled out in placement.py because every other gate here
    does the opposite. An unproven residency claim must not read as a
    satisfied one."""
    job = {"allowed_countries": ["ng"]}
    assert not placement_allowed(job, {})
    assert not placement_allowed(job, {"country": None})
    assert placement_allowed(job, {"country": "NG"})  # case-insensitive
    assert not placement_allowed(job, {"country": "us"})
    reason = placement_denial_reason(job, {})
    assert "residency" in reason and "cannot be confirmed" in reason


def test_constraints_compose_all_must_pass():
    job = {"allowed_sites": ["lagos"], "allowed_countries": ["ng"], "denied_providers": ["badco"]}
    assert placement_allowed(job, {"location": "lagos", "country": "ng", "provider": "goodco"})
    assert not placement_allowed(job, {"location": "lagos", "country": "ng", "provider": "badco"})
    assert not placement_allowed(job, {"location": "newark", "country": "ng", "provider": "goodco"})
    assert not placement_allowed(job, {"location": "lagos", "country": "us", "provider": "goodco"})


# ------------------------------------------------------------- the matcher


def test_score_pair_refuses_a_blocked_pair_outright():
    topo = TopologyMap()
    job = {"priority": 5, "allowed_countries": ["ng"]}
    assert score_pair(job, "w", {"memory_gb": 64, "country": "us"}, topo) <= -1e9
    assert score_pair(job, "w", {"memory_gb": 64, "country": "ng"}, topo) > 0


def test_infeasibility_reason_names_the_placement_gate():
    topo = TopologyMap()
    reason = infeasibility_reason({"allowed_sites": ["lagos"]}, "w", {"location": "newark"}, topo)
    assert "newark" in reason and "lagos" in reason


def test_placement_gate_is_checked_before_capacity_in_both_functions():
    """score_pair and infeasibility_reason must never disagree about which
    gate rejected a pair — this pins the shared order: a worker that fails
    BOTH placement and memory is reported for placement, the gate checked
    first in the real code path."""
    topo = TopologyMap()
    job = {"allowed_sites": ["lagos"], "required_memory_gb": 999}
    worker = {"location": "newark", "memory_gb": 1}
    assert score_pair(job, "w", worker, topo) <= -1e9
    reason = infeasibility_reason(job, "w", worker, topo)
    assert "lagos" in reason and "999" not in reason


def test_the_assignment_sends_the_job_to_the_allowed_site_only():
    topo = TopologyMap()
    job = {"id": "j", "allowed_countries": ["ng"]}
    workers = {"lagos-1": {"memory_gb": 32, "country": "ng"}, "newark-1": {"memory_gb": 32, "country": "us"}}
    assert match_jobs_to_workers([job], workers, topo) == [("j", "lagos-1")]


def test_a_job_without_constraints_can_still_land_anywhere():
    topo = TopologyMap()
    plain = {"id": "p", "priority": 3}
    assert score_pair(plain, "w", {"memory_gb": 8}, topo) == 3.0


def test_the_next_job_fallback_path_also_respects_placement():
    """/next_job's own per-worker fallback (tron_runtime/global_brain.py)
    is a second, separate code path a job can reach through — found while
    wiring this feature that it checked memory_fits but not a placement
    constraint, which would have made a residency promise silently
    bypassable. Pinned here so it can't regress."""
    from tron_runtime.global_brain import GlobalDecisionBrain

    brain = GlobalDecisionBrain(TopologyMap())
    job = {"priority": 5, "allowed_countries": ["ng"]}
    workers = {"us-1": {"country": "us"}, "ng-1": {"country": "ng"}}
    assert brain.decide([], workers, job, worker_name="us-1")["score"] <= -1e9
    assert brain.decide([], workers, job, worker_name="ng-1")["score"] > 0


# ------------------------------------------------------- the server, real


def test_server_places_a_residency_restricted_job_only_on_its_country(client):
    tc, qs = client
    _register(tc, "lagos-1", country="NG", location="Lagos")
    _register(tc, "newark-1", country="US", location="Newark")
    job_id = tc.post("/submit", json={"function": "fn", "allowed_countries": ["NG"]}).json()["job_id"]

    qs._run_match_cycle()

    assert qs.pending_assignment.get("lagos-1", {}).get("id") == job_id
    assert "newark-1" not in qs.pending_assignment


def test_server_a_job_with_no_matching_site_says_why_instead_of_queueing_silently(client):
    tc, qs = client
    _register(tc, "newark-1", location="Newark")
    job_id = tc.post("/submit", json={"function": "fn", "allowed_sites": ["lagos"]}).json()["job_id"]

    qs._run_match_cycle()

    assert qs.pending_assignment == {}
    reason = qs.job_store[job_id]["unschedulable_reason"]
    assert "lagos" in reason
    events = tc.get("/spine/events").json()["events"]
    unschedulable = [e for e in events if e["type"] == "unschedulable"]
    assert len(unschedulable) == 1 and unschedulable[0]["task_id"] == job_id


def test_server_rejects_a_malformed_constraint_list_instead_of_trusting_it(client):
    tc, qs = client
    tc.post("/submit", json={"function": "fn", "allowed_sites": "lagos", "denied_providers": [1, None, "x"]})
    job = qs.job_queue[0]
    assert job["allowed_sites"] == []
    assert job["denied_providers"] == ["x"]


def test_server_a_restarted_master_keeps_the_jobs_constraints(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)
    job_id = tc.post("/submit", json={
        "function": "fn", "allowed_countries": ["ng"], "denied_providers": ["badco"],
    }).json()["job_id"]

    importlib.reload(queue_server)
    queue_server._restore_state_from_spine()
    restored = queue_server.job_queue[0]
    assert restored["id"] == job_id
    assert restored["allowed_countries"] == ["ng"]
    assert restored["denied_providers"] == ["badco"]


def test_server_registration_stores_country_and_provider_as_none_when_unreported(client):
    tc, qs = client
    tc.post("/register_worker", json={"name": "a", "country": "NG", "provider": "kasi-cloud"})
    tc.post("/register_worker", json={"name": "b"})
    assert qs.workers["a"]["country"] == "NG"
    assert qs.workers["a"]["provider"] == "kasi-cloud"
    assert qs.workers["b"]["country"] is None
    assert qs.workers["b"]["provider"] is None


# -------------------------------------------------------------------- SDK


def test_remote_forwards_placement_constraints_and_budget(monkeypatch):
    import sys
    import types

    import tron
    remote_mod = sys.modules["tron.remote"]
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"job_id": "j1"}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(json)
        return FakeResponse()

    monkeypatch.setattr(remote_mod.requests, "post", fake_post)
    monkeypatch.setattr(remote_mod, "get_config",
                        lambda: types.SimpleNamespace(ensure_server=lambda: "http://master"))

    @tron.remote(allowed_countries=["ng"], max_cost_usd=2.5)
    def run(x):
        return x

    run(1, denied_sites=["fremont"])

    assert sent["allowed_countries"] == ["ng"]
    assert sent["max_cost_usd"] == 2.5
    assert sent["denied_sites"] == ["fremont"]
    assert "allowed_sites" not in sent  # never declared, never sent


# --------------------------------------------------- /verify, end to end


def test_verify_runs_a_real_replica_on_a_different_worker_and_agrees(client):
    """The actual Gensyn-shaped claim: a result from a machine you don't
    fully trust, corroborated by running the identical work again on a
    genuinely different one — through the real endpoints, not mocked."""
    tc, qs = client
    token_a = _register(tc, "untrusted-1")
    token_b = _register(tc, "untrusted-2")
    job_id = _run_a_job(tc, qs, "untrusted-1", token_a, result={"answer": 42})

    first = tc.post(f"/verify/{job_id}").json()
    assert first["status"] == "verifying"
    replica_id = first["replica_job_id"]

    # Drive the replica to completion the same real way.
    qs._run_match_cycle()
    claimed = tc.get(f"/next_job/untrusted-2", headers={"X-TRON-AUTH": token_b})
    assert claimed.json()["job"]["id"] == replica_id
    tc.post(f"/complete/{replica_id}", json={"result": {"answer": 42}}, headers={"X-TRON-AUTH": token_b})

    second = tc.post(f"/verify/{job_id}").json()
    assert second["status"] == "verified"
    assert second["agree"] is True
    assert second["original_worker"] == "untrusted-1"
    assert second["replica_worker"] == "untrusted-2"
    assert second["original_output_hash"] == second["replica_output_hash"]

    # The verdict is visible on the original job's own status, and on the
    # spine, not just returned once to whoever happened to call /verify.
    assert tc.get(f"/status/{job_id}").json()["verification"]["agree"] is True
    events = tc.get("/spine/events").json()["events"]
    assert any(e["type"] == "verified" for e in events if e["task_id"] == job_id)


def test_verify_a_real_disagreement_is_flagged_not_averaged_away(client):
    tc, qs = client
    token_a = _register(tc, "w1")
    token_b = _register(tc, "w2")
    job_id = _run_a_job(tc, qs, "w1", token_a, result={"answer": 42})

    replica_id = tc.post(f"/verify/{job_id}").json()["replica_job_id"]
    qs._run_match_cycle()
    tc.get(f"/next_job/w2", headers={"X-TRON-AUTH": token_b})
    # A different answer — the real failure mode a dishonest or buggy
    # machine produces.
    tc.post(f"/complete/{replica_id}", json={"result": {"answer": 1337}}, headers={"X-TRON-AUTH": token_b})

    verdict = tc.post(f"/verify/{job_id}").json()
    assert verdict["status"] == "disagreement"
    assert verdict["agree"] is False
    assert verdict["original_output_hash"] != verdict["replica_output_hash"]
    events = tc.get("/spine/events").json()["events"]
    assert any(e["type"] == "verification_mismatch" for e in events if e["task_id"] == job_id)


def test_verify_the_replica_structurally_cannot_land_on_the_original_worker(client):
    """Not just 'in practice doesn't' — the replica job carries
    denied_workers=[original], the same gate site/residency constraints
    use, so the matcher refuses to place it there even if that worker is
    the only one idle."""
    tc, qs = client
    token_a = _register(tc, "only-worker")
    job_id = _run_a_job(tc, qs, "only-worker", token_a)

    replica_id = tc.post(f"/verify/{job_id}").json()["replica_job_id"]
    qs._run_match_cycle()

    # The only worker in the pool is the one the replica must avoid —
    # correctly left unschedulable, not wrongly handed to it anyway.
    assert qs.pending_assignment == {}
    reason = qs.job_store[replica_id]["unschedulable_reason"]
    assert "only-worker" in reason


def test_verify_is_idempotent_before_the_replica_finishes(client):
    """Calling /verify again while the replica is still running must not
    spawn a second replica — the caller is expected to poll this."""
    tc, qs = client
    token_a = _register(tc, "w1")
    _register(tc, "w2")
    job_id = _run_a_job(tc, qs, "w1", token_a)

    first = tc.post(f"/verify/{job_id}").json()["replica_job_id"]
    second = tc.post(f"/verify/{job_id}").json()["replica_job_id"]
    assert first == second


def test_verify_an_unknown_or_incomplete_job_is_handled_honestly(client):
    tc, qs = client
    assert tc.post("/verify/does-not-exist").status_code == 404

    token = _register(tc, "w1")
    job_id = tc.post("/submit", json={"function": "fn"}).json()["job_id"]
    still_running = tc.post(f"/verify/{job_id}").json()
    assert still_running["status"] == "not_yet_completed"


def test_verify_stays_inside_the_submitting_tenants_own_pool(monkeypatch, tmp_path):
    """The replica must never cross the tenant boundary /submit itself
    enforces — verifying tenant A's job must not touch tenant B's
    machines, or the isolation the auth fixes just hardened would have a
    hole shaped exactly like this feature."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_TENANTS", "key-a:acme,key-b:other")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TRON_ADMIN_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)
    A, B = {"X-TRON-AUTH": "key-a"}, {"X-TRON-AUTH": "key-b"}

    token_a = tc.post("/register_worker", json={"name": "acme-1", "memory_gb": 8}, headers=A).json()["auth_token"]
    tc.post("/register_worker", json={"name": "other-1", "memory_gb": 8}, headers=B)

    job_id = tc.post("/submit", json={"function": "fn", "priority": 5}, headers=A).json()["job_id"]
    queue_server._run_match_cycle()
    tc.get(f"/next_job/acme-1", headers={"X-TRON-AUTH": token_a})
    tc.post(f"/complete/{job_id}", json={"result": "ok"}, headers={"X-TRON-AUTH": token_a})

    # Tenant B can't even see the job exists, let alone verify it.
    assert tc.post(f"/verify/{job_id}", headers=B).status_code == 404

    replica_id = tc.post(f"/verify/{job_id}", headers=A).json()["replica_job_id"]
    queue_server._run_match_cycle()
    # Only acme's own (single) worker was ever a candidate, and it's the
    # one the replica must avoid — so it's correctly unschedulable, and
    # critically, other's worker was never touched at all.
    assert queue_server.pending_assignment == {}
    assert queue_server.job_store[replica_id]["tenant_id"] == "acme"
