"""Placement that accounts for money: the cost term and the budget gate.

tests/test_cost_model.py covers the model's inputs in isolation. This file
is about the decision — whether TRON actually places work differently once
it knows what machines cost, and whether a declared budget is enforced as
a real constraint rather than a preference.

The property guarded hardest here is **inertness**: until an operator has
declared a rate *and* this deployment has really run the work before, the
cost term must be exactly zero and every placement must be byte-identical
to what it was before any of this existed. That is what makes it safe to
add to a scheduler people already depend on, and it is the same "zero
unless known" contract the latency, bandwidth and outcome terms follow.
"""
import importlib

import pytest
from fastapi.testclient import TestClient

from tron.spine.cost import RateCard, RuntimeHistory
from tron.spine.matcher import (
    INFEASIBLE_SCORE,
    infeasibility_reason,
    match_jobs_to_workers,
    predicted_cost_usd,
    score_pair,
)
from tron.spine.topology import TopologyMap

ADMIN = {"X-TRON-AUTH": "admin-secret"}
TENANT = {"X-TRON-AUTH": "key-acme"}


def _job(**overrides):
    base = {"id": "j1", "fn_hash": "fn-a", "priority": 5, "compute_weight": 1}
    base.update(overrides)
    return base


def _worker(**overrides):
    base = {"gpu": False, "memory_gb": 64}
    base.update(overrides)
    return base


# ------------------------------------------------------------- inertness


def test_no_rate_card_means_the_score_is_unchanged():
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)

    without = score_pair(_job(), "w1", _worker(), topology)
    with_history_only = score_pair(
        _job(), "w1", _worker(), topology, rate_card=None, runtime_history=history,
    )

    assert with_history_only == without


def test_a_rate_with_no_history_is_still_inert():
    """Both halves are needed. A priced machine that has never run this
    work has an unknown cost for it, and unknown must not become 0."""
    topology = TopologyMap()
    card = RateCard({"w1": 3600.0})  # $1/second, deliberately huge

    without = score_pair(_job(), "w1", _worker(), topology)
    priced = score_pair(
        _job(), "w1", _worker(), topology,
        rate_card=card, runtime_history=RuntimeHistory(),
    )

    assert priced == without


def test_an_unpriced_machine_is_left_out_of_the_comparison_not_favoured():
    """The failure mode this whole design avoids: if an undeclared rate
    read as 0, the unpriced machine would look free and therefore always
    win on cost."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "priced", 100.0)
    history.record("fn-a", "unpriced", 100.0)
    card = RateCard({"priced": 36.0})  # a cent a second

    priced_score = score_pair(_job(), "priced", _worker(), topology,
                              rate_card=card, runtime_history=history)
    unpriced_score = score_pair(_job(), "unpriced", _worker(), topology,
                                rate_card=card, runtime_history=history)

    # The unpriced one scores as if cost did not exist — the same as it
    # would have before the cost model. It is not handed a $0 advantage.
    assert unpriced_score == score_pair(_job(), "unpriced", _worker(), topology)
    assert priced_score < unpriced_score  # because its cost is real and known


def test_predicted_cost_is_none_unless_both_halves_are_known():
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    card = RateCard({"w1": 36.0})

    assert predicted_cost_usd(_job(), "w1", card, history) == pytest.approx(1.0)
    assert predicted_cost_usd(_job(), "w1", None, history) is None
    assert predicted_cost_usd(_job(), "w1", card, None) is None
    assert predicted_cost_usd(_job(), "unpriced", card, history) is None
    assert predicted_cost_usd(_job(fn_hash=None), "w1", card, history) is None
    assert predicted_cost_usd(_job(fn_hash="never-run"), "w1", card, history) is None


# -------------------------------------------------- the economic decision


def test_the_cheaper_machine_wins_when_everything_else_is_equal():
    """The whole point: two machines that are technically
    indistinguishable, and TRON picks the one that costs less."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "cheap", 100.0)
    history.record("fn-a", "pricey", 100.0)
    card = RateCard({"cheap": 3.60, "pricey": 36.0})

    workers = {"cheap": _worker(), "pricey": _worker()}
    assignments = match_jobs_to_workers(
        [_job()], workers, topology, rate_card=card, runtime_history=history,
    )

    assert assignments == [("j1", "cheap")]


def test_a_cheap_machine_does_not_win_when_it_is_far_enough_away():
    """Cost is one term among several, not an override. A machine cheap
    enough to win on price can still lose to latency, which is what
    makes this a trade-off rather than a cost minimiser."""
    topology = TopologyMap()
    # cheap is 50s of round-trip away on a weight-10 job: a 5000-point
    # latency penalty, against at most a few points of cost advantage.
    topology.record_latency("master", "cheap", 50_000.0)
    topology.record_latency("master", "near", 1.0)
    history = RuntimeHistory()
    history.record("fn-a", "cheap", 100.0)
    history.record("fn-a", "near", 100.0)
    card = RateCard({"cheap": 0.01, "near": 36.0})

    workers = {"cheap": _worker(), "near": _worker()}
    assignments = match_jobs_to_workers(
        [_job(compute_weight=10)], workers, topology,
        rate_card=card, runtime_history=history,
    )

    assert assignments == [("j1", "near")]


def test_the_cost_penalty_weight_scales_the_term():
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    card = RateCard({"w1": 36.0})  # predicted cost $1.00

    baseline = score_pair(_job(), "w1", _worker(), topology)
    at_one = score_pair(_job(), "w1", _worker(), topology,
                        rate_card=card, runtime_history=history, cost_penalty_weight=1.0)
    at_ten = score_pair(_job(), "w1", _worker(), topology,
                        rate_card=card, runtime_history=history, cost_penalty_weight=10.0)

    assert baseline - at_one == pytest.approx(1.0)
    assert baseline - at_ten == pytest.approx(10.0)
    # Zero weight is a real setting: record the cost, don't act on it.
    assert score_pair(_job(), "w1", _worker(), topology, rate_card=card,
                      runtime_history=history, cost_penalty_weight=0.0) == baseline


# ------------------------------------------------------------ the budget


def test_a_job_over_its_budget_is_infeasible_not_merely_expensive():
    """A budget is a constraint, so it belongs with the GPU and memory
    gates rather than in the score, where a high enough priority could
    buy its way past it."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    card = RateCard({"w1": 36.0})  # predicted $1.00

    assert score_pair(_job(max_cost_usd=0.50), "w1", _worker(), topology,
                      rate_card=card, runtime_history=history) == INFEASIBLE_SCORE
    # Comfortably within budget: placed normally.
    assert score_pair(_job(max_cost_usd=5.00), "w1", _worker(), topology,
                      rate_card=card, runtime_history=history) > INFEASIBLE_SCORE
    # A priority of a million does not buy its way past the gate.
    assert score_pair(_job(max_cost_usd=0.50, priority=1_000_000), "w1", _worker(),
                      topology, rate_card=card, runtime_history=history) == INFEASIBLE_SCORE


def test_a_budget_routes_the_job_to_a_machine_that_fits_it():
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "cheap", 100.0)
    history.record("fn-a", "pricey", 100.0)
    card = RateCard({"cheap": 3.60, "pricey": 36.0})  # $0.10 vs $1.00

    workers = {"pricey": _worker(), "cheap": _worker()}
    assignments = match_jobs_to_workers(
        [_job(max_cost_usd=0.50)], workers, topology,
        rate_card=card, runtime_history=history,
    )

    assert assignments == [("j1", "cheap")]


def test_no_declared_budget_is_not_a_budget_of_zero():
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    card = RateCard({"w1": 36.0})

    for absent in ({}, {"max_cost_usd": 0}, {"max_cost_usd": None}):
        score = score_pair(_job(**absent), "w1", _worker(), topology,
                           rate_card=card, runtime_history=history)
        assert score > INFEASIBLE_SCORE


def test_an_unknown_cost_never_trips_the_budget():
    """Refusing a placement because an unknown cost *might* exceed a
    budget would make a job unschedulable exactly where there is no
    evidence against it."""
    topology = TopologyMap()

    # No history: cost unknown even though a rate exists.
    assert score_pair(_job(max_cost_usd=0.000001), "w1", _worker(), topology,
                      rate_card=RateCard({"w1": 36.0}),
                      runtime_history=RuntimeHistory()) > INFEASIBLE_SCORE

    # No rate: cost unknown even though history exists.
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    assert score_pair(_job(max_cost_usd=0.000001), "w1", _worker(), topology,
                      rate_card=RateCard(), runtime_history=history) > INFEASIBLE_SCORE


def test_a_budget_refusal_explains_itself():
    """Same rule as the gate, in words. A job refused on cost must say so
    rather than queue silently — the exact failure the audit found for
    memory and that infeasibility_reason exists to prevent."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)
    card = RateCard({"w1": 36.0})

    reason = infeasibility_reason(
        _job(max_cost_usd=0.50), "w1", _worker(), topology,
        rate_card=card, runtime_history=history,
    )

    assert reason is not None
    assert "budget is $0.5000" in reason
    assert "predicted to cost $1.0000" in reason

    # Within budget: nothing to explain.
    assert infeasibility_reason(
        _job(max_cost_usd=5.00), "w1", _worker(), topology,
        rate_card=card, runtime_history=history,
    ) is None


def test_the_memory_gate_still_reports_first_for_a_job_that_fails_both():
    """Order matters for usefulness: "it doesn't fit" is more actionable
    than "it's too expensive" for a job that cannot run there at all."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0)

    reason = infeasibility_reason(
        _job(required_memory_gb=999, max_cost_usd=0.000001), "w1",
        _worker(memory_gb=8), topology,
        rate_card=RateCard({"w1": 36.0}), runtime_history=history,
    )

    assert "needs 999GB" in reason


# ------------------------------------------- composing with fit-then-place


def test_the_prediction_is_keyed_on_the_precision_fit_chose():
    """fit chooses *how* the work runs; cost prices *that* way of running
    it. int8 and fp16 are different speeds, so they must not share a
    prediction."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 10.0, plan="fp16")
    history.record("fn-a", "w1", 80.0, plan="int4")
    card = RateCard({"w1": 36.0})

    assert predicted_cost_usd(_job(), "w1", card, history, plan="fp16") == pytest.approx(0.10)
    assert predicted_cost_usd(_job(), "w1", card, history, plan="int4") == pytest.approx(0.80)
    # A precision nothing has run is unpriced, not averaged from the others.
    assert predicted_cost_usd(_job(), "w1", card, history, plan="int8") is None


def test_a_shrinkable_job_that_fits_is_still_checked_against_its_budget():
    """Regression guard for a structural trap: the fit branch used to
    return early for a job that fits, which would have skipped the budget
    gate entirely for exactly the jobs the fit work was built for."""
    topology = TopologyMap()
    history = RuntimeHistory()
    history.record("fn-a", "w1", 100.0, plan="fp16")
    card = RateCard({"w1": 36.0})
    shrinkable = _job(memory_by_dtype_gb={"fp16": 4.0, "int8": 2.0}, max_cost_usd=0.50)

    reason = infeasibility_reason(shrinkable, "w1", _worker(memory_gb=64), topology,
                                  rate_card=card, runtime_history=history)

    assert reason is not None and "budget" in reason
    assert score_pair(shrinkable, "w1", _worker(memory_gb=64), topology,
                      rate_card=card, runtime_history=history) == INFEASIBLE_SCORE


# --------------------------------------------------------- the whole loop


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.setenv("TRON_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("TRON_TENANTS", "key-acme:acme")
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TRON_WORKER_RATES", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _run(tc, token, worker="w1", function="PAYLOAD", **submit):
    body = {"function": function, "priority": 5}
    body.update(submit)
    job_id = tc.post("/submit", json=body, headers=TENANT).json()["job_id"]
    claimed = tc.get(f"/next_job/{worker}", headers={"X-TRON-AUTH": token})
    assert claimed.status_code == 200
    assert claimed.json()["job"] is not None, "job was not placed"
    tc.post(f"/complete/{job_id}", json={"result": {"status": "ok"}},
            headers={"X-TRON-AUTH": token})
    return job_id


def test_the_second_run_is_predicted_and_the_prediction_is_scored(server):
    """End to end: run once to build history, run again, and the second
    placement carries a prediction that completion compares against
    reality."""
    tc, qs = server
    token = tc.post("/register_worker", json={"name": "w1", "memory_gb": 8},
                    headers=TENANT).json()["auth_token"]
    tc.post("/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": 36.0},
            headers=ADMIN)

    first = _run(tc, token)
    assert qs.job_store[first].get("predicted") is None   # nothing to predict from yet

    second = _run(tc, token)
    predicted = qs.job_store[second]["predicted"]
    assert predicted["basis"] == "this_worker"
    assert predicted["seconds"] > 0
    assert predicted["cost_usd"] is not None

    report = tc.get("/cost/calibration", headers=TENANT).json()
    assert report["placements_recorded"] == 2
    assert report["placements_with_a_prediction"] == 1
    assert report["prediction_coverage"] == pytest.approx(0.5)
    assert report["runtime_error"]["samples"] == 1
    assert report["cost_error"]["samples"] == 1
    assert report["priced_workers"] == 1


def test_a_job_refused_on_budget_says_so_on_the_job_and_the_spine(server):
    """The silence failure, applied to money: a job nobody can afford to
    run must not sit in the queue with no explanation."""
    tc, qs = server
    token = tc.post("/register_worker", json={"name": "w1", "memory_gb": 8},
                    headers=TENANT).json()["auth_token"]
    tc.post("/admin/worker_rates", json={"worker_name": "w1", "usd_per_hour": 3600.0},
            headers=ADMIN)
    _run(tc, token)  # build history so a cost can be predicted at all

    job_id = tc.post("/submit", json={"function": "PAYLOAD", "max_cost_usd": 0.0000001},
                     headers=TENANT).json()["job_id"]
    qs._run_match_cycle()

    assert qs.pending_assignment == {}
    reason = qs.job_store[job_id]["unschedulable_reason"]
    assert "budget" in reason
    events = tc.get("/spine/events", headers=TENANT).json()["events"]
    assert any(e["type"] == "unschedulable" and e["task_id"] == job_id for e in events)


def test_a_declared_budget_survives_a_restart(server):
    """It is a placement-relevant field, so it has to be in the queued
    event's metadata or a restored job comes back unconstrained."""
    tc, qs = server
    job_id = tc.post("/submit", json={"function": "PAYLOAD", "max_cost_usd": 2.5},
                     headers=TENANT).json()["job_id"]

    importlib.reload(qs)
    qs._restore_state_from_spine()

    restored = next(j for j in qs.job_queue if j["id"] == job_id)
    assert restored["max_cost_usd"] == 2.5
