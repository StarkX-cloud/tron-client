"""Fit, then place: TRON picks each job's precision per machine before it
picks the machine (tron/spine/fit.py, tron/fit.py).

The behaviour pinned here: a model job that is too big for every machine
at its full precision is no longer unschedulable when a smaller precision
fits one of them. It is placed there, the chosen precision travels with the
job to the worker, and the job's own code can read it. Precision is only
given up when it has to be: a machine that can run the job at full
precision wins.
"""
import importlib
import types

import pytest
from fastapi.testclient import TestClient

from tron.spine.fit import best_fit, no_fit_reason, precision_ladder, sanitize_memory_by_dtype
from tron.spine.matcher import infeasibility_reason, match_jobs_to_workers, memory_fits, score_pair
from tron.spine.topology import TopologyMap

# A 7B-class model: ~14GB of fp16 weights.
LADDER_7B = {"fp16": 17.3, "int8": 8.9, "int4": 4.7}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    return TestClient(queue_server.app), queue_server


def _register(tc, name, memory_gb):
    resp = tc.post("/register_worker", json={"name": name, "memory_gb": memory_gb})
    assert resp.status_code == 200
    return resp.json()["auth_token"]


# ------------------------------------------------------------ the planner


def test_ladder_is_ordered_by_fidelity_and_drops_junk():
    raw = {"int4": 4.7, "fp16": "17.3", "int8": 8.9, "fp8": 3, "bf16": -1, "int2": "x"}
    assert sanitize_memory_by_dtype(raw) == {"fp16": 17.3, "int8": 8.9, "int4": 4.7}
    assert precision_ladder({"memory_by_dtype_gb": raw}) == [("fp16", 17.3), ("int8", 8.9), ("int4", 4.7)]
    assert sanitize_memory_by_dtype("not a dict") == {}


def test_best_fit_takes_the_highest_precision_the_machine_can_hold():
    job = {"memory_by_dtype_gb": LADDER_7B}
    topo = TopologyMap()
    assert best_fit(job, "a100", {"memory_gb": 80}, topo).dtype == "fp16"
    assert best_fit(job, "rtx4090", {"memory_gb": 24}, topo).dtype == "fp16"
    choice = best_fit(job, "laptop", {"memory_gb": 16}, topo)
    assert (choice.dtype, choice.steps_down) == ("int8", 1)
    assert best_fit(job, "small", {"memory_gb": 6}, topo).dtype == "int4"
    assert best_fit(job, "tiny", {"memory_gb": 4}, topo) is None


def test_live_free_memory_can_push_a_job_down_a_precision():
    job = {"memory_by_dtype_gb": LADDER_7B}
    topo = TopologyMap()
    topo.record_memory("busy", 10.0)  # a 24GB card with only 10GB free right now
    assert best_fit(job, "busy", {"memory_gb": 24}, topo).dtype == "int8"


def test_unknown_capacity_does_not_gate_same_as_memory_fits():
    job = {"memory_by_dtype_gb": LADDER_7B}
    assert best_fit(job, "w", {"memory_gb": None}, TopologyMap()).dtype == "fp16"


# ---------------------------------------------------------- the matcher


def test_too_big_at_full_precision_is_still_placeable_when_a_smaller_one_fits():
    """The core change. With one fixed size (fp16) this job fits nowhere."""
    topo = TopologyMap()
    laptop = {"memory_gb": 16}
    fixed = {"required_memory_gb": LADDER_7B["fp16"]}
    shrinkable = {"memory_by_dtype_gb": LADDER_7B}

    assert memory_fits(fixed, "laptop", laptop, topo) is False
    assert memory_fits(shrinkable, "laptop", laptop, topo) is True
    assert infeasibility_reason(shrinkable, "laptop", laptop, topo) is None


def test_a_job_whose_smallest_precision_fits_nowhere_still_says_why():
    """Same rule the audit's blocker fix set: a hard gate is never silent."""
    reason = infeasibility_reason({"memory_by_dtype_gb": LADDER_7B}, "tiny", {"memory_gb": 4}, TopologyMap())
    assert "4.7GB" in reason and "int4" in reason and "capacity is 4GB" in reason
    assert no_fit_reason({"memory_by_dtype_gb": LADDER_7B}, "big", {"memory_gb": 80}, TopologyMap()) is None


def test_full_precision_machine_wins_over_one_that_needs_a_downgrade():
    topo = TopologyMap()
    job = {"id": "j", "memory_by_dtype_gb": LADDER_7B}
    workers = {"laptop": {"memory_gb": 16}, "rtx4090": {"memory_gb": 24}}
    assert score_pair(job, "rtx4090", workers["rtx4090"], topo) > score_pair(job, "laptop", workers["laptop"], topo)
    assert match_jobs_to_workers([job], workers, topo) == [("j", "rtx4090")]


def test_the_assignment_gives_the_big_machine_to_the_job_that_needs_it():
    """Two jobs, two machines: the 7B job takes the 24GB card at fp16 and the
    small job takes the laptop, rather than the 7B job being squeezed to
    int8 on the laptop."""
    topo = TopologyMap()
    big = {"id": "big", "memory_by_dtype_gb": LADDER_7B}
    small = {"id": "small", "memory_by_dtype_gb": {"fp16": 3.4, "int8": 2.0}}
    workers = {"laptop": {"memory_gb": 16}, "rtx4090": {"memory_gb": 24}}
    assert sorted(match_jobs_to_workers([big, small], workers, topo)) == [("big", "rtx4090"), ("small", "laptop")]


def test_jobs_without_a_ladder_score_exactly_as_before():
    topo = TopologyMap()
    plain = {"id": "p", "priority": 3, "required_memory_gb": 4}
    assert score_pair(plain, "w", {"memory_gb": 8}, topo) == 3.0


# ------------------------------------------------- the server, end to end


def test_server_plans_the_precision_and_hands_it_to_the_worker(client):
    tc, qs = client
    token = _register(tc, "laptop", 16)
    job_id = tc.post("/submit", json={
        "function": "fn", "model": "example/7b", "memory_by_dtype_gb": LADDER_7B,
    }).json()["job_id"]

    qs._run_match_cycle()
    assert qs.pending_assignment["laptop"]["id"] == job_id
    assert "unschedulable_reason" not in qs.job_store[job_id]

    job = tc.get("/next_job/laptop", headers={"X-TRON-AUTH": token}).json()["job"]
    assert job["fit"] == {"dtype": "int8", "memory_gb": 8.9, "steps_down": 1}

    status = tc.get(f"/status/{job_id}").json()
    assert status["fit"]["dtype"] == "int8"
    assert status["model"] == "example/7b"

    started = [e for e in tc.get("/spine/events").json()["events"] if e["type"] == "started"]
    assert started[-1]["data"]["fit"]["dtype"] == "int8"


def test_server_the_same_job_with_one_fixed_size_never_runs(client):
    """The baseline the feature is measured against: fp16 as a single size."""
    tc, qs = client
    _register(tc, "laptop", 16)
    job_id = tc.post("/submit", json={"function": "fn", "required_memory_gb": LADDER_7B["fp16"]}).json()["job_id"]
    qs._run_match_cycle()
    assert qs.pending_assignment == {}
    assert "needs 17.3GB" in qs.job_store[job_id]["unschedulable_reason"]


def test_server_the_worker_fallback_path_records_a_plan_too(client):
    """/next_job's own scoring (no match cycle) ends in the same claim step."""
    tc, qs = client
    token = _register(tc, "rtx4090", 24)
    tc.post("/submit", json={"function": "fn", "memory_by_dtype_gb": LADDER_7B})
    job = tc.get("/next_job/rtx4090", headers={"X-TRON-AUTH": token}).json()["job"]
    assert job["fit"]["dtype"] == "fp16"


def test_server_a_restarted_master_keeps_the_jobs_ladder(tmp_path, monkeypatch):
    """A queued job comes back from the spine with its precision ladder, so
    it is planned after a restart exactly as before it."""
    monkeypatch.setenv("TRON_SPINE_DIR", str(tmp_path / "spine"))
    monkeypatch.delenv("TRON_TENANTS", raising=False)
    monkeypatch.delenv("TRON_API_AUTH_TOKEN", raising=False)
    import queue_server
    importlib.reload(queue_server)
    tc = TestClient(queue_server.app)
    job_id = tc.post("/submit", json={"function": "fn", "model": "example/7b",
                                      "memory_by_dtype_gb": LADDER_7B}).json()["job_id"]

    importlib.reload(queue_server)
    queue_server._restore_state_from_spine()
    restored = queue_server.job_queue[0]
    assert restored["id"] == job_id
    assert restored["memory_by_dtype_gb"] == LADDER_7B
    assert restored["model"] == "example/7b"


def test_server_rejects_a_malformed_ladder_instead_of_trusting_it(client):
    tc, qs = client
    tc.post("/submit", json={"function": "fn", "memory_by_dtype_gb": {"fp8": 2, "int4": "lots"}})
    assert qs.job_queue[0]["memory_by_dtype_gb"] == {}


# --------------------------------------------------- the worker and the SDK


def _planned(dtype=None):
    import tron
    return tron.fit.planned_dtype(dtype)


def test_worker_exposes_the_plan_to_the_job_and_cleans_up(monkeypatch):
    import worker as worker_mod
    from tron.serializer import serialize

    monkeypatch.delenv("TRON_FIT_DTYPE", raising=False)
    monkeypatch.delenv("TRON_FIT_MEMORY_GB", raising=False)
    monkeypatch.setattr(worker_mod, "_MP_CONTEXT", None)  # run in-process
    job = {"id": "j", "function": serialize((_planned, (), {})), "fit": {"dtype": "int8", "memory_gb": 8.9}}

    result = worker_mod.execute_job(job)

    assert result == {"status": "ok", "result": "int8", "worker": worker_mod.WORKER_NAME}
    import os
    assert "TRON_FIT_DTYPE" not in os.environ


def test_a_job_without_a_plan_sees_the_default(monkeypatch):
    import worker as worker_mod
    from tron.serializer import serialize

    monkeypatch.delenv("TRON_FIT_DTYPE", raising=False)
    monkeypatch.setattr(worker_mod, "_MP_CONTEXT", None)
    job = {"id": "j", "function": serialize((_planned, ("fp32",), {}))}
    assert worker_mod.execute_job(job)["result"] == "fp32"


def test_worker_memory_cap_limits_what_the_machine_offers(monkeypatch):
    import worker as worker_mod

    monkeypatch.setenv("TRON_WORKER_MEMORY_GB", "6")
    assert worker_mod.measure_total_memory_gb(gpu_available=True, vram_gb=24) == 6.0
    monkeypatch.setenv("TRON_WORKER_MEMORY_GB", "64")
    assert worker_mod.measure_total_memory_gb(gpu_available=True, vram_gb=24) == 24.0
    monkeypatch.setenv("TRON_WORKER_MEMORY_GB", "nonsense")
    assert worker_mod.measure_total_memory_gb(gpu_available=True, vram_gb=24) == 24.0


def test_estimate_turns_a_model_size_into_a_ladder():
    from tron.fit import RUNTIME_OVERHEAD_GB, WEIGHT_OVERHEAD_FACTOR, estimate_memory_by_dtype_gb

    params = 7_000_000_000
    size = types.SimpleNamespace(param_count=params, bytes_by_dtype={
        "fp32": params * 4, "fp16": params * 2, "int8": params, "int4": params // 2})
    ladder = estimate_memory_by_dtype_gb("example/7b", size_estimate=size)
    assert list(ladder) == ["fp16", "int8", "int4"]
    assert ladder["fp16"] == pytest.approx(14.0 * WEIGHT_OVERHEAD_FACTOR + RUNTIME_OVERHEAD_GB, abs=1e-3)
    assert ladder["int4"] < ladder["int8"] < ladder["fp16"]

    with pytest.raises(ValueError):
        estimate_memory_by_dtype_gb("x", size_estimate=types.SimpleNamespace(param_count=0, bytes_by_dtype={}))


def test_remote_with_a_model_submits_a_ladder_and_leaves_a_model_argument_alone(monkeypatch):
    """`model=` on the decorator plans the job; a function's own `model`
    keyword argument is passed through untouched."""
    import sys

    import tron
    remote_mod = sys.modules["tron.remote"]  # `tron.remote` the attribute is the decorator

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
    monkeypatch.setattr("tron.fit.estimate_memory_by_dtype_gb", lambda name: dict(LADDER_7B))

    @tron.remote(model="example/7b")
    def run(prompt, model="mine"):
        return prompt, model

    run("hi", model="mine")

    assert sent["memory_by_dtype_gb"] == LADDER_7B
    assert sent["model"] == "example/7b"
    from tron.serializer import deserialize
    _, args, kwargs = deserialize(sent["function"])
    assert args == ("hi",) and kwargs == {"model": "mine"}
