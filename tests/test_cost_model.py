"""The cost model: declared rates, predicted runtimes, and calibration.

This is the gap the product audit called the largest one between what TRON
is and what it claims (writeup/product-readiness-audit.md, capability 3):
there was no price, no budget, no $/hour and no cost term anywhere in
placement, so "makes economic decisions using real execution constraints"
described something that had not been started.

The invariant almost every test here is really defending: **unknown cost
must never read as zero.** A machine nobody has priced must not win a cost
comparison by looking free, and work that has never run must not be
predicted at 0 seconds and therefore $0.00. Every path returns None
instead, and None propagates.
"""
import json

import pytest

from tron.spine.cost import (
    DEFAULT_COST_PENALTY_WEIGHT,
    CalibrationLog,
    CalibrationRecord,
    RateCard,
    RuntimeHistory,
    RuntimePrediction,
)


# --------------------------------------------------------------- RateCard


def test_an_undeclared_rate_is_none_not_zero():
    """The whole point. 0.0 would make every unpriced machine look free
    and therefore optimal, which is exactly backwards."""
    card = RateCard({"priced": 1.20})
    assert card.rate("priced") == 1.20
    assert card.rate("unpriced") is None


def test_cost_is_none_unless_both_the_rate_and_the_duration_are_known():
    card = RateCard({"priced": 3.60})
    assert card.cost_usd("priced", 3600) == pytest.approx(3.60)
    assert card.cost_usd("priced", 100) == pytest.approx(0.10)
    assert card.cost_usd("unpriced", 3600) is None     # no rate
    assert card.cost_usd("priced", None) is None       # no duration
    assert card.cost_usd("unpriced", None) is None


def test_a_declared_zero_rate_is_honoured_as_a_real_statement():
    """Distinct from undeclared: an operator saying "this box costs me
    nothing" (already-owned hardware) is real information, and must not be
    confused with nobody having said anything."""
    card = RateCard({"owned": 0.0})
    assert card.rate("owned") == 0.0
    assert card.cost_usd("owned", 3600) == 0.0


def test_a_negative_rate_is_refused():
    """A negative rate would turn the cost penalty into a bonus and make
    "cheapest feasible" mean "most expensive"."""
    card = RateCard()
    with pytest.raises(ValueError, match="must not be negative"):
        card.set_rate("w", -1.0)
    assert card.rate("w") is None


def test_rates_can_be_set_and_cleared_at_runtime():
    card = RateCard()
    card.set_rate("w", 2.0)
    assert card.declared() == {"w": 2.0}
    card.clear_rate("w")
    assert card.rate("w") is None


# ---------------------------------------------------------- RuntimeHistory


def test_unseen_work_predicts_none():
    """Not 0. A job this deployment has never run is unknown, and that is
    the common case the first time a customer arrives."""
    assert RuntimeHistory().predict("never-seen", "w1") is None


def test_prediction_prefers_this_workers_own_record_of_this_exact_job():
    history = RuntimeHistory()
    history.record("fn-a", "w1", 10.0)
    history.record("fn-a", "w1", 12.0)
    history.record("fn-a", "w2", 90.0)

    predicted = history.predict("fn-a", "w1")

    assert predicted == RuntimePrediction(seconds=11.0, samples=2, basis="this_worker")


def test_prediction_falls_back_to_other_workers_then_stops():
    history = RuntimeHistory()
    history.record("fn-a", "w1", 10.0)
    history.record("fn-a", "w2", 20.0)

    # w3 has never run it; the fleet has.
    predicted = history.predict("fn-a", "w3")
    assert predicted.basis == "any_worker"
    assert predicted.seconds == pytest.approx(15.0)
    assert predicted.samples == 2

    # A different function is still unknown — the fallback is across
    # machines, never across work.
    assert history.predict("fn-b", "w3") is None


def test_the_fallback_never_crosses_plans():
    """int8 and fp16 on one machine are genuinely different speeds for the
    same fn_hash. Falling back between them would answer a different
    question with a straight face, and would get *worse* with more data."""
    history = RuntimeHistory()
    history.record("fn-a", "w1", 10.0, plan="fp16")
    history.record("fn-a", "w2", 40.0, plan="int8")

    assert history.predict("fn-a", "w1", plan="fp16").seconds == pytest.approx(10.0)
    # Same worker, different plan: the fp16 sample must not answer this.
    assert history.predict("fn-a", "w1", plan="int8").seconds == pytest.approx(40.0)
    assert history.predict("fn-a", "w1", plan="int8").basis == "any_worker"
    # A plan nothing has run is unknown even though the work is known.
    assert history.predict("fn-a", "w1", plan="int4") is None


def test_an_unplanned_run_is_its_own_bucket_not_a_wildcard():
    history = RuntimeHistory()
    history.record("fn-a", "w1", 10.0)                 # unplanned
    history.record("fn-a", "w1", 99.0, plan="int8")

    assert history.predict("fn-a", "w1").seconds == pytest.approx(10.0)
    assert history.predict("fn-a", "w1", plan="int8").seconds == pytest.approx(99.0)


def test_a_non_positive_or_unusable_runtime_is_not_recorded():
    """/complete reports runtime 0 when it could not measure one. Feeding
    that in would drag predictions toward zero and therefore toward a
    fabricated $0.00 cost."""
    history = RuntimeHistory()
    history.record("fn-a", "w1", 0)
    history.record("fn-a", "w1", -5)
    history.record("fn-a", "w1", None)
    history.record("fn-a", "w1", "not a number")
    history.record("", "w1", 10.0)
    history.record("fn-a", "", 10.0)

    assert history.predict("fn-a", "w1") is None
    assert history.sample_count() == 0


def test_history_keeps_a_bounded_recent_window():
    """A machine that was re-provisioned or throttled is better described
    by its last N runs than by its whole life, and this bounds the file."""
    history = RuntimeHistory(max_samples_per_key=3)
    for seconds in (1.0, 2.0, 3.0, 100.0):
        history.record("fn-a", "w1", seconds)

    predicted = history.predict("fn-a", "w1")
    assert predicted.samples == 3
    assert predicted.seconds == pytest.approx((2.0 + 3.0 + 100.0) / 3)


def test_history_survives_a_restart(tmp_path):
    path = tmp_path / "runtime_history.json"
    history = RuntimeHistory(storage_path=str(path))
    history.record("fn-a", "w1", 10.0, plan="int8")
    history.save()

    reloaded = RuntimeHistory(storage_path=str(path))
    assert reloaded.predict("fn-a", "w1", plan="int8").seconds == pytest.approx(10.0)
    assert reloaded.predict("fn-a", "w1") is None  # still a separate bucket


def test_a_history_file_written_before_plans_existed_still_loads(tmp_path):
    """Two-field keys are pre-plan runs. They were genuinely unplanned, so
    "" is the correct bucket for them rather than a lost one."""
    path = tmp_path / "runtime_history.json"
    path.write_text(json.dumps({"fn-a\tw1": [10.0, 12.0]}))

    history = RuntimeHistory(storage_path=str(path))

    assert history.predict("fn-a", "w1").seconds == pytest.approx(11.0)


def test_an_unreadable_history_file_is_no_history_not_a_crash(tmp_path):
    path = tmp_path / "runtime_history.json"
    path.write_text("{ this is not json")

    history = RuntimeHistory(storage_path=str(path))

    assert history.sample_count() == 0
    assert history.predict("fn-a", "w1") is None


# ----------------------------------------------------------- CalibrationLog


def _record(**overrides):
    base = dict(
        job_id="j1", worker_name="w1", fn_hash="fn-a",
        predicted_seconds=10.0, actual_seconds=12.0,
        predicted_cost_usd=0.01, actual_cost_usd=0.012,
        basis="this_worker", timestamp=0.0,
    )
    base.update(overrides)
    return CalibrationRecord(**base)


def test_an_empty_calibration_log_reports_no_coverage_and_no_error():
    report = CalibrationLog().report()

    assert report["placements_recorded"] == 0
    assert report["prediction_coverage"] is None
    assert report["runtime_error"] is None
    assert report["cost_error"] is None


def test_coverage_is_reported_even_when_nothing_was_predicted():
    """Coverage is the number that decides whether the rest means
    anything, so it is reported first and unconditionally."""
    log = CalibrationLog()
    log.record(_record(predicted_seconds=None, predicted_cost_usd=None))
    log.record(_record(predicted_seconds=None, predicted_cost_usd=None))

    report = log.report()

    assert report["placements_recorded"] == 2
    assert report["placements_with_a_prediction"] == 0
    assert report["prediction_coverage"] == 0.0
    assert report["runtime_error"] is None
    assert "nothing to calibrate" in report["note"]


def test_runtime_error_separates_how_wrong_from_which_direction():
    """A predictor 10s high half the time and 10s low the rest has the
    same absolute error as one that is always 10s high, and only the
    second is fixable by adjusting the estimate."""
    log = CalibrationLog()
    log.record(_record(predicted_seconds=20.0, actual_seconds=10.0))  # +10
    log.record(_record(predicted_seconds=10.0, actual_seconds=20.0))  # -10

    err = log.report()["runtime_error"]

    assert err["samples"] == 2
    assert err["mean_absolute_seconds"] == pytest.approx(10.0)
    assert err["mean_signed_seconds"] == pytest.approx(0.0)
    assert err["overestimates"] == 1
    assert err["underestimates"] == 1


def test_a_consistently_high_predictor_shows_a_signed_bias():
    log = CalibrationLog()
    log.record(_record(predicted_seconds=20.0, actual_seconds=10.0))
    log.record(_record(predicted_seconds=30.0, actual_seconds=20.0))

    err = log.report()["runtime_error"]

    assert err["mean_absolute_seconds"] == pytest.approx(10.0)
    assert err["mean_signed_seconds"] == pytest.approx(10.0)
    assert err["overestimates"] == 2


def test_coverage_is_the_fraction_that_had_a_prediction():
    log = CalibrationLog()
    log.record(_record())
    log.record(_record(predicted_seconds=None, predicted_cost_usd=None))

    report = log.report()

    assert report["prediction_coverage"] == pytest.approx(0.5)
    assert report["runtime_error"]["samples"] == 1


def test_cost_error_is_omitted_with_an_explanation_when_no_rate_was_declared():
    """Runtimes predicted but nothing priced: the report must say cost is
    unknown rather than print a zero."""
    log = CalibrationLog()
    log.record(_record(predicted_cost_usd=None, actual_cost_usd=None))

    report = log.report()

    assert report["cost_error"] is None
    assert "unknown here, not zero" in report["cost_error_note"]


def test_cost_error_totals_are_reported_when_both_sides_are_priced():
    log = CalibrationLog()
    log.record(_record(predicted_cost_usd=0.010, actual_cost_usd=0.012))
    log.record(_record(predicted_cost_usd=0.020, actual_cost_usd=0.018))

    cost = log.report()["cost_error"]

    assert cost["samples"] == 2
    assert cost["mean_absolute_usd"] == pytest.approx(0.002)
    assert cost["mean_signed_usd"] == pytest.approx(0.0)
    assert cost["predicted_total_usd"] == pytest.approx(0.030)
    assert cost["actual_total_usd"] == pytest.approx(0.030)


def test_calibration_keeps_a_bounded_window_and_survives_a_restart(tmp_path):
    path = tmp_path / "calibration.json"
    log = CalibrationLog(storage_path=str(path), max_records=2)
    log.record(_record(job_id="j1"))
    log.record(_record(job_id="j2"))
    log.record(_record(job_id="j3"))
    log.save()

    assert [r.job_id for r in log.records] == ["j2", "j3"]
    reloaded = CalibrationLog(storage_path=str(path))
    assert [r.job_id for r in reloaded.records] == ["j2", "j3"]
    assert reloaded.report()["placements_with_a_prediction"] == 2


def test_the_plan_round_trips_through_persistence(tmp_path):
    path = tmp_path / "calibration.json"
    log = CalibrationLog(storage_path=str(path))
    log.record(_record(plan="int8"))
    log.save()

    assert CalibrationLog(storage_path=str(path)).records[0].plan == "int8"


# ------------------------------------------------------------------ weight


def test_the_cost_penalty_weight_has_a_documented_round_default():
    """Deliberately a round number, not a tuned one: there is no
    calibration data for it yet, and a precise-looking weight would be
    pretending otherwise. The term is inert until a rate is declared, so
    this default cannot perturb a deployment that hasn't opted in."""
    assert DEFAULT_COST_PENALTY_WEIGHT == 1.0
