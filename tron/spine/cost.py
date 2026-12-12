"""What machines cost, what jobs take, and whether the guess was right.

This is the piece the product audit named as the largest gap between what
TRON is and what it says it is (writeup/product-readiness-audit.md,
capability 3): there was no price, no budget, no $/hour and no cost term
anywhere in placement. `grep -rni "autopilot"` over the whole repo
returned nothing, and `tron_costtrace` prices a caller's *LLM API* traffic
from a hand-maintained table with no coupling to the scheduler at all. So
"it can make economic decisions using real execution constraints" was
describing something that had not been started.

Three objects, deliberately separate because they are three different
kinds of fact:

- ``RateCard`` — what an operator *declares* a machine costs per hour.
  Not measured, not discovered, not inferred from a cloud API. An
  undeclared machine's rate is ``None``, never ``0``: an unknown cost
  must never read as free. This follows the one existing precedent in
  the repo, ``tron_efficiency.results.report``, which already says of
  its own rate input that it is "an input you set, not a measured cloud
  price".
- ``RuntimeHistory`` — how long this exact work has actually taken on
  each machine, recorded from completed jobs. The "similar job" key is
  the job's ``fn_hash``, because content-addressed identity is the only
  similarity signal this system genuinely has: same hash means the same
  function and the same arguments, not a guess about what resembles
  what.
- ``CalibrationLog`` — predicted versus actual, per placement, so the
  predictor's accuracy is a measurement rather than a claim. Reports
  coverage first and error second, because an error figure computed over
  four predictions is not a result and should not be presented as one.

What this does not do, stated plainly so nothing downstream overclaims:
it does not discover prices, does not model a machine's cost as anything
but linear in wall-clock seconds, does not price electricity,
depreciation, idle time or data transfer, and does not predict the
runtime of work it has never seen. Every one of those returns "unknown"
rather than a number, and `None` propagates: a cost estimate exists only
when both a declared rate and real recorded history exist.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# How many score points one dollar of predicted execution cost costs a
# placement. This is a judgment call, not a derivation, and it is stated
# here the way BANDWIDTH_PENALTY_WEIGHT states its own: the latency term
# is `(latency_ms / 100) * weight`, i.e. ~1 point per 100ms on a
# unit-weight job, and the transfer term is ~1 point per second of
# estimated transfer. At 1.0, one dollar of predicted cost weighs the same
# as one second of transfer or 100 seconds of round-trip latency — which
# on a typical $1/hour machine means TRON will accept about 100 seconds of
# extra latency to avoid an hour of extra machine time.
#
# Whether that trade is right depends entirely on what the operator
# values, which is why it is configurable (TRON_COST_PENALTY_WEIGHT) and
# why the default is a round number rather than a tuned one: there is no
# calibration data for it yet, and inventing a precise-looking weight
# would be pretending otherwise. The term is inert until an operator
# declares a rate AND history exists, so this default cannot perturb any
# placement in a deployment that hasn't opted in.
DEFAULT_COST_PENALTY_WEIGHT = 1.0

SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class RuntimePrediction:
    """How long this work is expected to take, and on what evidence.

    `basis` matters as much as `seconds`: a caller showing this to a human
    (or deciding whether to trust it) needs to know the difference between
    "this machine has run this exact job nine times" and "some other
    machine ran it once".
    """

    seconds: float
    samples: int
    basis: str  # "this_worker" | "any_worker"

    def to_dict(self) -> dict:
        return {"seconds": self.seconds, "samples": self.samples, "basis": self.basis}


class RateCard:
    """Operator-declared $/hour per worker. Unknown is None, never 0.

    Deliberately not self-reported by the worker: a machine pricing itself
    is both a trust problem (in a multi-tenant deployment a worker could
    make itself look cheap to attract work) and a category error — what a
    machine costs is a fact about someone's billing arrangement, not
    something the process running on it can observe.
    """

    def __init__(self, rates: Optional[dict] = None):
        self._rates: dict[str, float] = {}
        for name, value in (rates or {}).items():
            self.set_rate(name, value)

    def set_rate(self, worker_name: str, usd_per_hour) -> None:
        """Declare a worker's hourly rate. A negative rate is refused
        rather than quietly stored — it would make the cost term a bonus
        and turn "cheapest feasible" into "most expensive"."""
        rate = float(usd_per_hour)
        if rate < 0:
            raise ValueError(f"rate for {worker_name!r} must not be negative, got {rate}")
        self._rates[worker_name] = rate

    def clear_rate(self, worker_name: str) -> None:
        self._rates.pop(worker_name, None)

    def rate(self, worker_name: str) -> Optional[float]:
        """$/hour for this worker, or None if nobody has declared one.

        None is the whole point. Returning 0.0 for an undeclared machine
        would make every unpriced worker look free and therefore optimal,
        which is exactly backwards: a machine whose cost nobody has stated
        should not win a cost comparison, it should not participate in
        one.
        """
        return self._rates.get(worker_name)

    def declared(self) -> dict:
        return dict(self._rates)

    def cost_usd(self, worker_name: str, seconds: Optional[float]) -> Optional[float]:
        """What `seconds` of this worker costs, or None if either half is
        unknown. Linear in wall-clock time, which is what per-hour billing
        is; nothing here models idle time, startup, or committed-use
        discounts."""
        if seconds is None:
            return None
        rate = self.rate(worker_name)
        if rate is None:
            return None
        return rate / SECONDS_PER_HOUR * float(seconds)


class RuntimeHistory:
    """Recorded wall-clock runtimes, keyed by (fn_hash, worker, plan).

    Content-addressed identity is doing real work here. `fn_hash` is the
    hash of the cloudpickled `(function, args, kwargs)` that
    queue_server.py's /submit already stores as an artifact, so two jobs
    sharing a hash are not merely similar, they are the same computation.
    That makes "how long will this take" answerable from history without
    any feature engineering, workload taxonomy or guesswork about what
    resembles what — and it makes the honest answer "I don't know" for
    work that has never run, which is most work the first time a customer
    arrives.

    `plan` is the third dimension because the hash alone stops being
    sufficient the moment something upstream can change *how* the same
    work is executed. The "fit, then place" work being built in parallel
    picks a precision per machine, and int8 and fp16 on one worker are
    genuinely different speeds for one `fn_hash` — averaging them would
    make every prediction for that work a blend of two distributions and
    quietly degrade exactly as more data arrived. A plan string keeps them
    apart. `None` means "nothing chose a plan", which is its own bucket
    rather than a wildcard: an unplanned run is not evidence about a
    planned one.
    """

    def __init__(self, storage_path: Optional[str] = None, max_samples_per_key: int = 50):
        # (fn_hash, worker_name, plan) -> runtime seconds, newest last.
        # plan is "" when unplanned, so the key stays hashable and
        # JSON-round-trippable without a None sentinel in the file.
        self._samples: dict[tuple[str, str, str], list[float]] = {}
        self.max_samples_per_key = max_samples_per_key
        self.storage_path = Path(storage_path) if storage_path else None
        if self.storage_path and self.storage_path.exists():
            try:
                self.load()
            except Exception:
                self._samples = {}  # unreadable history is no history, not a crash

    def record(
        self, fn_hash: str, worker_name: str, runtime_seconds: float,
        plan: Optional[str] = None,
    ) -> None:
        """Add one real observation. Ignores a non-positive runtime: the
        completion path reports 0 when it could not measure one (a job
        whose worker entry had already been cleaned up, say), and feeding
        that in would drag every prediction for this work toward zero and
        therefore toward a fabricated $0.00 cost."""
        if not fn_hash or not worker_name:
            return
        try:
            seconds = float(runtime_seconds)
        except (TypeError, ValueError):
            return
        if seconds <= 0:
            return
        key = (fn_hash, worker_name, plan or "")
        samples = self._samples.setdefault(key, [])
        samples.append(seconds)
        if len(samples) > self.max_samples_per_key:
            # Keep the most recent window. A machine that was re-provisioned,
            # throttled or moved is better described by its last N runs than
            # by its whole history, and this also bounds the file on disk.
            del samples[: len(samples) - self.max_samples_per_key]

    def predict(
        self, fn_hash: str, worker_name: str, plan: Optional[str] = None,
    ) -> Optional[RuntimePrediction]:
        """Expected runtime for this work on this worker, or None.

        Same specific-then-general-then-None fallback chain
        `tron.orchestrator.outcomes.OutcomeLog.estimate_capability_gain`
        already uses, for the same reason: this machine's own record of
        this exact job is a sharper signal than the fleet's, and a
        never-seen job must come back as unknown so the caller falls back
        to its own prior rather than being handed a 0.

        The chain never crosses plans. Falling back from "int8 on this
        worker" to "fp16 somewhere" would be answering a different
        question with a straight face.
        """
        if not fn_hash:
            return None
        plan_key = plan or ""

        own = self._samples.get((fn_hash, worker_name, plan_key))
        if own:
            return RuntimePrediction(sum(own) / len(own), len(own), "this_worker")

        # Any machine that has run this exact work under this same plan.
        # Deliberately not scaled by some notion of relative machine speed
        # — TRON has no measured basis for such a factor, and inventing one
        # would make this estimate look better-founded than it is.
        elsewhere = [
            s for (h, _w, p), samples in self._samples.items()
            if h == fn_hash and p == plan_key
            for s in samples
        ]
        if elsewhere:
            return RuntimePrediction(sum(elsewhere) / len(elsewhere), len(elsewhere), "any_worker")

        return None

    def sample_count(self, fn_hash: Optional[str] = None) -> int:
        if fn_hash is None:
            return sum(len(v) for v in self._samples.values())
        return sum(len(v) for (h, _w, _p), v in self._samples.items() if h == fn_hash)

    def known_work(self) -> int:
        """How many distinct fn_hashes this history has ever seen."""
        return len({h for (h, _w, _p) in self._samples})

    def to_dict(self) -> dict:
        return {f"{h}\t{w}\t{p}": v for (h, w, p), v in self._samples.items()}

    def save(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.storage_path
        if target is None:
            raise ValueError("no storage path configured for RuntimeHistory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict()))

    def load(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.storage_path
        if target is None or not target.exists():
            return
        raw = json.loads(target.read_text())
        restored: dict[tuple[str, str, str], list[float]] = {}
        for key, samples in raw.items():
            parts = key.split("\t")
            if len(parts) < 2:
                continue  # unrecognizable key: drop the entry, don't guess at it
            fn_hash, worker = parts[0], parts[1]
            # A file written before the plan dimension existed has two
            # fields; those runs were genuinely unplanned, so "" is the
            # correct bucket for them rather than a lost one.
            plan = parts[2] if len(parts) > 2 else ""
            if fn_hash and worker:
                restored[(fn_hash, worker, plan)] = [float(s) for s in samples]
        self._samples = restored


@dataclass
class CalibrationRecord:
    """One placement's prediction next to what actually happened."""

    job_id: str
    worker_name: str
    fn_hash: str
    predicted_seconds: Optional[float]
    actual_seconds: float
    predicted_cost_usd: Optional[float]
    actual_cost_usd: Optional[float]
    basis: Optional[str]
    timestamp: float
    # Which execution plan this ran under (a precision, say), so a
    # calibration figure is never computed across two different ways of
    # doing the same work. "" / None means nothing chose one.
    plan: Optional[str] = None
    # Whose job this was. Carried so a calibration report can be scoped
    # the same way /queue and /history are -- one tenant's prediction
    # accuracy is derived from its own job runtimes, and a cross-tenant
    # report would leak both the existence of other tenants' work and how
    # long it takes. Defaulted so a record written before this existed
    # still loads.
    tenant_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "worker_name": self.worker_name,
            "fn_hash": self.fn_hash,
            "predicted_seconds": self.predicted_seconds,
            "actual_seconds": self.actual_seconds,
            "predicted_cost_usd": self.predicted_cost_usd,
            "actual_cost_usd": self.actual_cost_usd,
            "basis": self.basis,
            "timestamp": self.timestamp,
            "plan": self.plan,
            "tenant_id": self.tenant_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationRecord":
        return cls(
            job_id=data["job_id"],
            worker_name=data["worker_name"],
            fn_hash=data.get("fn_hash", ""),
            predicted_seconds=data.get("predicted_seconds"),
            actual_seconds=float(data["actual_seconds"]),
            predicted_cost_usd=data.get("predicted_cost_usd"),
            actual_cost_usd=data.get("actual_cost_usd"),
            basis=data.get("basis"),
            timestamp=float(data.get("timestamp", 0.0)),
            plan=data.get("plan"),
            tenant_id=data.get("tenant_id"),
        )


class CalibrationLog:
    """Predicted vs actual, per placement.

    The audit's capability 6 ("can it measure predicted versus actual
    outcomes") scored partial because actuals were recorded richly and
    predictions barely existed, so nothing was ever compared for a
    placement decision TRON actually made. This is that comparison, and it
    is deliberately a scoreboard rather than a feedback loop: nothing here
    adjusts a prediction. Making the predictor self-correcting before
    anyone has looked at whether it is biased, and in which direction,
    would be building the second thing first.
    """

    def __init__(self, storage_path: Optional[str] = None, max_records: int = 1000):
        self.records: list[CalibrationRecord] = []
        self.max_records = max_records
        self.storage_path = Path(storage_path) if storage_path else None
        if self.storage_path and self.storage_path.exists():
            try:
                self.load()
            except Exception:
                self.records = []

    def record(self, entry: CalibrationRecord) -> None:
        self.records.append(entry)
        if len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]

    def report(self, tenant_id: Optional[str] = None) -> dict:
        """Coverage first, error second, and no error figures at all when
        there is nothing to compute them from.

        `tenant_id` scopes the report to one tenant's own placements, the
        same way /queue and /history are scoped. Omitted, it covers
        everything, which is for an operator and not for a customer.

        Coverage is the number that decides whether the rest means
        anything: a mean error over three predictions is noise wearing a
        decimal point, and a report that led with it would invite exactly
        the overclaiming this project's house rules exist to prevent.
        """
        records = self.records
        if tenant_id is not None:
            records = [r for r in records if r.tenant_id == tenant_id]
        total = len(records)
        predicted = [r for r in records if r.predicted_seconds is not None]
        report: dict = {
            "placements_recorded": total,
            "placements_with_a_prediction": len(predicted),
            "prediction_coverage": (len(predicted) / total) if total else None,
            "runtime_error": None,
            "cost_error": None,
        }
        if not predicted:
            report["note"] = (
                "no placement has been made with a runtime prediction yet, so there is "
                "nothing to calibrate — every job so far was work this deployment had "
                "never seen before, or ran before any history existed"
            )
            return report

        runtime_errors = [r.predicted_seconds - r.actual_seconds for r in predicted]
        report["runtime_error"] = {
            "samples": len(runtime_errors),
            # Mean absolute error: how wrong, on average, in seconds.
            "mean_absolute_seconds": sum(abs(e) for e in runtime_errors) / len(runtime_errors),
            # Mean signed error: which DIRECTION it is wrong in. Reported
            # separately because a predictor that is 10s high half the time
            # and 10s low the other half has the same absolute error as one
            # that is always 10s high, and only the second is fixable by
            # adjusting the estimate.
            "mean_signed_seconds": sum(runtime_errors) / len(runtime_errors),
            "overestimates": sum(1 for e in runtime_errors if e > 0),
            "underestimates": sum(1 for e in runtime_errors if e < 0),
        }

        priced = [
            r for r in predicted
            if r.predicted_cost_usd is not None and r.actual_cost_usd is not None
        ]
        if priced:
            cost_errors = [r.predicted_cost_usd - r.actual_cost_usd for r in priced]
            report["cost_error"] = {
                "samples": len(cost_errors),
                "mean_absolute_usd": sum(abs(e) for e in cost_errors) / len(cost_errors),
                "mean_signed_usd": sum(cost_errors) / len(cost_errors),
                "predicted_total_usd": sum(r.predicted_cost_usd for r in priced),
                "actual_total_usd": sum(r.actual_cost_usd for r in priced),
            }
        else:
            report["cost_error_note"] = (
                "runtimes were predicted but no cost could be compared — no rate is "
                "declared for the workers involved (see TRON_WORKER_RATES and "
                "POST /admin/worker_rates). Cost is unknown here, not zero"
            )
        return report

    def save(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.storage_path
        if target is None:
            raise ValueError("no storage path configured for CalibrationLog")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([r.to_dict() for r in self.records]))

    def load(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.storage_path
        if target is None or not target.exists():
            return
        self.records = [CalibrationRecord.from_dict(d) for d in json.loads(target.read_text())]
