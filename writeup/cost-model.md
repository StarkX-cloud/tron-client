# The cost model: placement that accounts for money

The product audit (`writeup/product-readiness-audit.md`) scored nine
capabilities against TRON's original vision. Capability 3 — "it can make
economic decisions using real execution constraints" — was the only one
scored a flat **no**, and the finding was not that it was weak but that it
did not exist:

> `grep -rni "autopilot"` across every `.py`, `.md`, `.json` and `.yaml`
> in the repo returns **zero occurrences**, as does a search for
> `economic`, `price_per`, `cost_per_hour`, `$/hour`. There is no price,
> no budget, no $/GPU-hour, no cost term anywhere in `score_pair`.

This is that gap closed. It is deliberately not "Economic Autopilot" — see
"What this is not" at the end, which is the more important half of this
document.

## What it does

Three facts, kept separate because they are three different kinds of
thing, and one decision that uses them.

**What a machine costs** (`RateCard`) is *declared by the operator*. Not
measured, not discovered, not read from a cloud billing API.
`TRON_WORKER_RATES="gpu-box-01:1.20,cpu-box:0.05"`, read live from the
environment, plus `POST /admin/worker_rates` for setting one at runtime
(persisted next to the spine, so it survives a restart). Rates are
admin-guarded and never self-reported by the worker: what a machine costs
is a fact about someone's billing arrangement, not something the process
running on it can observe, and in a multi-tenant deployment a worker that
could price itself could make itself look cheap to attract other people's
work.

**How long the work takes** (`RuntimeHistory`) is measured, from completed
jobs, keyed on `(fn_hash, worker, plan)`. The content-addressed `fn_hash`
is doing real work here: the same hash means the same function *and the
same arguments*, so "how long will this take" is answerable from history
with no feature engineering, no workload taxonomy and no guessing about
what resembles what. `plan` is the execution plan the fit-then-place work
chose (a precision), because int8 and fp16 are genuinely different speeds
for one `fn_hash`.

**What the guess was worth** (`CalibrationLog`) is predicted versus
actual, one row per placement, readable at `GET /cost/calibration`.

**The decision** is in `tron/spine/matcher.py`:

```
score = priority
        - (latency_ms / 100) * compute_weight
        - transfer_seconds * BANDWIDTH_PENALTY_WEIGHT
        + (node_quality - 0.5) * OUTCOME_QUALITY_WEIGHT
        - fit_steps_down * FIT_DOWNGRADE_PENALTY
        - predicted_cost_usd * COST_PENALTY_WEIGHT     <- new
```

plus one new hard gate: a job declaring `max_cost_usd` is **infeasible**
on a machine where it is predicted to cost more than that. A budget is a
constraint, not a preference, so it sits with the GPU and memory gates
rather than in the score, where a high enough priority could buy its way
past it. `tests/test_cost_aware_placement.py` pins that: a job with
`priority=1_000_000` and a $0.50 budget is still refused on a machine
predicted to cost $1.00.

Fit and cost compose rather than compete. Fit chooses *how* the work runs
on a given machine; cost prices *that* way of running it there, and the
runtime prediction is keyed on the chosen precision. "Fit, then place,
then pay for it."

## The one invariant everything else is built around

**Unknown cost must never read as zero.**

An undeclared rate is `None`, not `0.0`. A prediction for work that has
never run is `None`, not `0` seconds. A cost estimate exists only when
*both* are known, and `None` propagates all the way out.

This is not fastidiousness. If an undeclared rate read as `0`, every
unpriced machine in the pool would look free and therefore optimal, and
TRON would systematically route work to exactly the machines nobody had
told it anything about. The unpriced machine is left *out* of the cost
comparison instead of winning it — it scores precisely as it did before
the cost model existed.

The same rule makes the feature safe to add to a scheduler people already
depend on. The cost term is **exactly zero** until an operator declares a
rate *and* real history exists, so adding it cannot perturb any placement
in a deployment that has not opted in. Every pre-existing test, and every
pinned placement decision, is byte-identical. That is the same "zero
unless known" contract the latency, bandwidth and outcome terms already
follow.

And the budget gate never fires on an unknown cost. Refusing a placement
because a cost that *might* be too high would make a job unschedulable
precisely where there is no evidence against it.

## Using it

```bash
# What your machines cost you. An input you set, not a measured price.
export TRON_WORKER_RATES="gpu-box-01:1.20,gpu-box-02:1.20,cpu-box:0.05"

# Or at runtime, no restart:
curl -X POST $MASTER/admin/worker_rates \
  -H "X-TRON-AUTH: $TRON_ADMIN_TOKEN" \
  -d '{"worker_name": "gpu-box-01", "usd_per_hour": 1.20}'

# Which machines TRON cannot reason about economically:
curl -H "X-TRON-AUTH: $TRON_ADMIN_TOKEN" $MASTER/admin/worker_rates
```

```python
@tron.remote(local_first=False, max_cost_usd=0.25)
def score_batch(shard_uri: str) -> dict:
    ...
```

```bash
# How good the predictions have been, scoped to your own placements.
curl -H "X-TRON-AUTH: $TENANT_KEY" $MASTER/cost/calibration
```

A first run reports coverage `0.0` and no error figures, with a note
saying why: the work had never been seen, so there was nothing to
predict. That is the honest common case on day one, and it is why the
report leads with coverage rather than error.

## On the weight

`COST_PENALTY_WEIGHT` defaults to `1.0` — one score point per dollar of
predicted cost. At that setting one dollar weighs the same as one second
of estimated transfer or 100 ms of round-trip latency on a unit-weight
job, which on a typical $1/hour machine means TRON will accept roughly
100 seconds of extra latency to avoid an hour of extra machine time.

Whether that trade is right depends entirely on what an operator values,
which is why it is `TRON_COST_PENALTY_WEIGHT` and why the default is a
round number rather than a tuned one. **There is no calibration data for
it**, and shipping a precise-looking weight would be pretending
otherwise. `0.0` is a real setting: record costs, don't act on them.

## What this is not

It is **not an Economic Autopilot**, and that phrase should still not be
used with a customer. What exists now is a cost *model* and a cost *term*
— TRON can price a placement it understands and refuse one that breaks a
declared budget. What does not exist:

- **No learning from the cost data.** `CalibrationLog` is a scoreboard,
  not a feedback loop. Nothing adjusts a prediction based on how wrong the
  last one was. Making the predictor self-correcting before anyone has
  looked at whether it is biased, and in which direction, would be
  building the second thing first — which is why the report separates
  mean absolute from mean signed error, since only a *signed* bias is
  fixable by adjusting the estimate.
- **No cost/latency policy.** An operator can weight cost against latency
  with one global number. They cannot say "cheapest that finishes within
  an hour", or "never exceed $500/day", or express a different trade for
  different job classes.
- **No fleet-level budget.** `max_cost_usd` is per job. There is no spend
  cap across a tenant, a day or a pool, which is the first thing a real
  finance owner will ask for.
- **No prediction for unseen work.** The first run of anything is
  unpriced. There is no cold-start estimate from model size, instruction
  count or anything else, because TRON has no measured basis for one. A
  deliberate choice was made not to invent a per-precision slowdown factor
  either: the only measured number this project has is "CPU int8 was 2.6×
  slower than fp32 on pythia-70m", one point on one machine, which is not
  a basis for a coefficient.
- **The cost model is linear in wall-clock seconds and nothing else.** It
  does not model startup, idle time, data egress, storage, electricity,
  depreciation or committed-use discounts. A rate times a duration is all
  it is.
- **No measured savings.** Nothing here has been shown to save a real
  company money on a real workload. The tests prove the mechanism places
  the cheaper machine's work on the cheaper machine and enforces a
  budget; they prove nothing about economics in the wild. **Do not put a
  savings number on a customer-facing surface.** The audit's dashboard
  spec deliberately omits a cost panel for v1 for this reason, and that
  still holds: a machine-hours and utilisation report, into which a
  customer plugs their own rates, is the honest version until a pilot
  measures something.

## Where it leaves capability 3

From the audit's scoreboard:

| | Before | Now |
|---|---|---|
| 3. Economic decisions | **No** — does not exist in code | **Partial** — placement prices what it can predict and enforces declared budgets; no policy, no fleet budget, no learning |
| 6. Predicted vs. actual | Partial — actuals rich, predictions absent | **Partial, improved** — every placement with a prediction is scored against reality and the error is readable, but nothing consumes it yet |

Capability 3 is no longer a flat no. It is also not a yes, and the
remaining distance is policy and learning rather than plumbing. Audit
item 17 ("learn from job history, with an evaluation") is the next real
step, and the word "evaluation" in it is the load-bearing part: the
calibration log now produces exactly the data that step needs to be
honest about whether learning helps.
