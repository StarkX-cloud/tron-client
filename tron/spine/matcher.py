"""Phase 2b: the master-side match step.

Phase 2a found a real limit and documented it rather than hiding it (see
tron_runtime/global_brain.py and ARCHITECTURE.md): /next_job is
worker-pull, so no two workers' scores for the same job were ever compared
in one decision. This module is the actual fix — it solves the assignment
problem directly: given N queued jobs and M idle workers, find the
assignment that maximizes total placement score across *all* pairs at
once, not N independent per-worker argmax calls.

This uses scipy's linear_sum_assignment (the Hungarian algorithm) rather
than a hand-rolled "sort all pairs, greedily take the best" heuristic,
because greedy is provably not optimal here. Worked example that failed
under greedy during development:

    worker "near" (latency 5ms), worker "far" (latency 300ms)
    job "heavy" (weight 20, priority 5), job "light" (weight 1, priority 5)

    scores: heavy-near=4.0  heavy-far=-55.0  light-near=4.95  light-far=2.0

Greedy picks the single highest-scoring pair first (light-near, 4.95),
which stimulate strands "heavy" with "far" (-55.0) — total score -50.05.
The globally optimal pairing is heavy-near + light-far, total score 6.0:
worse for light individually, far better overall, because it puts the
job that suffers most from latency on the low-latency worker. Greedy
cannot see that trade because it commits to the best-looking single pair
before considering the pair it strands. For the queue sizes this system
deals with (workers and jobs per match cycle: tens, not millions), the
O(n^3) cost of doing this exactly is not a real concern.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cost import DEFAULT_COST_PENALTY_WEIGHT
from .fit import FIT_DOWNGRADE_PENALTY, best_fit, is_shrinkable, no_fit_reason
from .placement import placement_denial_reason
from .topology import TopologyMap

# A pair that fails a hard constraint (job needs a GPU, worker has none)
# gets this score so it is effectively never chosen — finite, not -inf,
# because linear_sum_assignment requires a finite cost matrix.
INFEASIBLE_SCORE = -1e9

# How many score points one second of estimated input-transfer time costs.
# The latency penalty is `(latency_ms / 100) * weight`, i.e. ~1 point per
# 100ms on a unit-weight job; this keeps the bandwidth term on a
# comparable scale — a job whose inputs take ~1s to ship over the measured
# link is docked ~1 point, same order as a 100ms-per-unit-weight RTT hit.
BANDWIDTH_PENALTY_WEIGHT = 1.0

# How many score points a node's outcome track record is worth, at most.
# node_quality() is a 0.0-1.0 success rate; centering it at 0.5 and
# scaling by this weight gives a node with a perfect record a +0.5 bonus
# and a node that has only ever failed a -0.5 penalty — comparable to
# roughly 50ms of latency on a unit-weight job, enough to matter without
# letting outcome history overwhelm the real, physically-measured
# latency/bandwidth terms above.
OUTCOME_QUALITY_WEIGHT = 1.0


def _outcome_quality_bonus(worker_name: str, outcome_log) -> float:
    """Score adjustment from this node's past training outcomes. Zero —
    no effect on the assignment — unless outcome_log is provided AND the
    node has actually participated in at least one recorded outcome. Same
    "zero unless known" contract as _transfer_penalty: adding this term
    can never perturb a placement decision made before any outcome data
    existed for this node."""
    if outcome_log is None:
        return 0.0
    quality = outcome_log.node_quality(worker_name)
    if quality is None:
        return 0.0
    return (quality - 0.5) * OUTCOME_QUALITY_WEIGHT


def memory_fits(job: dict, worker_name: str, worker: dict, topology: TopologyMap) -> bool:
    """Hard memory-fit check — unlike the latency/bandwidth terms below,
    this is a feasibility gate, not a score adjustment: a job that doesn't
    fit shouldn't just be ranked lower, it should never be placed there, the
    same way `job.get("gpu") and not worker.get("gpu")` already works.

    "Zero unless known," same contract as the other terms: a job that
    doesn't declare `required_memory_gb` always passes (every pre-existing
    placement decision is unaffected). Two independent real signals can
    fail it:

    - the worker's *registered total capacity* (`memory_gb`, reported at
      registration — see queue_server.py's `/register_worker`) is less
      than required: this node can never fit the job, regardless of what's
      free right now.
    - the worker's *live measured free memory* (`topology.memory`,
      self-reported every heartbeat — see worker.py's
      `measure_free_memory_gb`) is less than required: the node could fit
      the job in principle but is too full right now. This check is
      skipped (treated as passing) when nothing has been measured yet —
      the same "don't penalize what hasn't been measured" rule latency and
      bandwidth already follow.

    A "shrinkable" job (one carrying a `memory_by_dtype_gb` precision
    ladder, see tron/spine/fit.py) fits when *any* of its precisions fits
    by those same two signals; its ladder supersedes a single
    `required_memory_gb`.
    """
    if is_shrinkable(job):
        return best_fit(job, worker_name, worker, topology) is not None

    required_gb = float(job.get("required_memory_gb", 0) or 0)
    if required_gb <= 0:
        return True

    total_capacity_gb = worker.get("memory_gb")
    if total_capacity_gb is not None and float(total_capacity_gb) < required_gb:
        return False

    free_gb = topology.memory(worker_name)
    if free_gb is not None and free_gb < required_gb:
        return False

    return True


def predicted_cost_usd(
    job: dict, worker_name: str, rate_card, runtime_history, plan=None,
) -> float | None:
    """What this job is predicted to cost on this worker, or None.

    None unless *both* halves are known: the operator has declared a
    $/hour for this machine, and this deployment has really run this exact
    work (same `fn_hash`, same plan) before. Either missing means unknown,
    and unknown must never be rendered as 0 — a machine nobody priced, or
    work nobody has run, would otherwise look free and therefore optimal.
    """
    if rate_card is None or runtime_history is None:
        return None
    fn_hash = job.get("fn_hash")
    if not fn_hash:
        return None
    prediction = runtime_history.predict(fn_hash, worker_name, plan=plan)
    if prediction is None:
        return None
    return rate_card.cost_usd(worker_name, prediction.seconds)


def _exceeds_budget(job: dict, predicted_cost: float) -> bool:
    """Whether this placement would break the job's declared budget.

    Zero/absent `max_cost_usd` means no budget was declared, which is not
    a budget of zero. Only ever consulted when a real cost estimate
    exists: refusing a placement because an *unknown* cost might exceed a
    budget would make a job unschedulable precisely where there is no
    evidence against it, which is the opposite of what the ladder of
    "zero unless known" rules in this module is for.
    """
    budget = float(job.get("max_cost_usd", 0) or 0)
    return budget > 0 and predicted_cost > budget


def infeasibility_reason(job: dict, worker_name: str, worker: dict, topology: TopologyMap,
                         rate_card=None, runtime_history=None) -> str | None:
    """Why this job cannot run on this worker, in words, or None if it can.

    The hard gates in `score_pair` return INFEASIBLE_SCORE, and
    `match_jobs_to_workers` then simply omits the pair — correct for
    scheduling, and invisible to everyone outside this module. A real
    consequence of that silence (see
    writeup/product-readiness-audit.md): a job declaring more memory than
    any worker had capacity for sat in the queue indefinitely next to idle
    workers, with no error, no timeout and no event to explain it. The
    scheduler was behaving correctly and the operator had nothing to look
    at.

    This states the same decision the gates make, so queue_server.py can
    attach it to the job and emit it onto the spine. Kept beside the gates
    deliberately, rather than reconstructed by the caller, so the
    explanation cannot drift from the rule that actually rejected the pair.
    """
    if job.get("gpu") and not worker.get("gpu"):
        return "job requires a GPU; this worker has none"

    # Site/provider/residency constraints (tron/spine/placement.py),
    # checked before capacity: a worker a job isn't even allowed to touch
    # shouldn't be described in terms of what it could hold.
    placement_reason = placement_denial_reason(job, worker, worker_name)
    if placement_reason is not None:
        return placement_reason

    # Same branch as memory_fits, so a shrinkable job no precision of
    # which fits is labelled, not left starving silently. Note the
    # structure: a shrinkable job that DOES fit falls through to the
    # budget check below rather than returning early, because fitting is
    # not the only way a placement can be refused.
    if is_shrinkable(job):
        no_fit = no_fit_reason(job, worker_name, worker, topology)
        if no_fit is not None:
            return no_fit
    else:
        required_gb = float(job.get("required_memory_gb", 0) or 0)
        if required_gb > 0:
            total_capacity_gb = worker.get("memory_gb")
            if total_capacity_gb is not None and float(total_capacity_gb) < required_gb:
                return (
                    f"job needs {required_gb:g}GB; this worker's total capacity is "
                    f"{float(total_capacity_gb):g}GB"
                )
            free_gb = topology.memory(worker_name)
            if free_gb is not None and free_gb < required_gb:
                return (
                    f"job needs {required_gb:g}GB; this worker reports only "
                    f"{free_gb:.2f}GB free right now"
                )

    # The budget gate, in words. Same rule score_pair enforces, kept here
    # so a job refused on cost says so instead of queueing silently —
    # the whole reason this function exists.
    plan = None
    if is_shrinkable(job):
        choice = best_fit(job, worker_name, worker, topology)
        if choice is not None:
            plan = choice.dtype
    predicted = predicted_cost_usd(job, worker_name, rate_card, runtime_history, plan=plan)
    if predicted is not None and _exceeds_budget(job, predicted):
        budget = float(job.get("max_cost_usd", 0) or 0)
        where = f" at {plan}" if plan else ""
        return (
            f"job's budget is ${budget:.4f}; running it here{where} is predicted to cost "
            f"${predicted:.4f}"
        )

    return None


def _transfer_penalty(job: dict, worker_name: str, topology: TopologyMap, master_node: str) -> float:
    """Estimated cost, in score points, of shipping this job's inputs to
    `worker_name` over the master->worker link. Zero — no effect on the
    assignment — unless the job actually declares `transfer_bytes` AND the
    link's throughput has been measured. That "zero unless both known"
    property is deliberate: it means adding this term can never perturb a
    placement decision that was made before any bandwidth data existed
    (every pre-bandwidth test still holds), only sharpen one once real
    numbers are in.
    """
    transfer_bytes = float(job.get("transfer_bytes", 0) or 0)
    if transfer_bytes <= 0:
        return 0.0
    mbps = topology.bandwidth(master_node, worker_name)
    if not mbps:
        return 0.0
    transfer_seconds = (transfer_bytes * 8.0) / (mbps * 1_000_000.0)
    return transfer_seconds * BANDWIDTH_PENALTY_WEIGHT


def score_pair(
    job: dict,
    worker_name: str,
    worker: dict,
    topology: TopologyMap,
    master_node: str = "master",
    outcome_log=None,
    memory_aware: bool = True,
    rate_card=None,
    runtime_history=None,
    cost_penalty_weight: float = DEFAULT_COST_PENALTY_WEIGHT,
) -> float:
    """Same scoring logic as GlobalDecisionBrain.decide, exposed standalone
    so the matcher can build a full cost matrix without going through the
    per-worker /next_job code path.

    score = priority
            - (latency_ms / 100) * compute_weight        # RTT cost, per Phase 2a
            - transfer_seconds * BANDWIDTH_PENALTY_WEIGHT # input-shipping cost, Phase 2c
            + (node_quality - 0.5) * OUTCOME_QUALITY_WEIGHT # track record, closing the outcomes loop
            - fit_steps_down * FIT_DOWNGRADE_PENALTY     # precision given up, see fit.py
            - predicted_cost_usd * cost_penalty_weight   # what running it here will cost

    unless `memory_fits` rules the pair out entirely, or the pair is
    blocked by a placement constraint (tron/spine/placement.py — a site,
    provider, or data-residency restriction the job declared), in which
    case this returns INFEASIBLE_SCORE the same way a missing GPU does.

    `outcome_log` is optional (a tron.orchestrator.outcomes.OutcomeLog) —
    omit it and this scores exactly as it did before outcome feedback
    existed.

    `rate_card` / `runtime_history` are optional (tron/spine/cost.py) and
    together make this an economic decision rather than a purely technical
    one: what the job is predicted to cost on this specific machine,
    priced from the operator's declared $/hour and this machine's own
    record of how long this exact work takes. Both are needed. The term is
    **zero unless the rate is declared AND real history exists** — the
    same "zero unless known" contract `_transfer_penalty` follows, and for
    the same reason: adding it cannot perturb a placement made before
    anyone priced anything, only sharpen one once real numbers are in. An
    unpriced machine is left out of the cost comparison rather than
    winning it by looking free.

    It also adds one hard constraint, which is the part that makes "under
    real execution constraints" true: a job declaring `max_cost_usd` is
    INFEASIBLE on a machine where it is predicted to cost more than that.
    A budget is a constraint, not a preference, so it belongs with the GPU
    and memory gates rather than in the score.

    `memory_aware=False` reproduces this function's exact pre-memory-fit
    behavior (the `memory_fits` check is skipped entirely) — it exists so
    `benchmarks/memory_aware_placement.py` can run the identical codebase
    with the one change isolated, instead of comparing against a
    hand-reimplemented "old" scorer that could silently drift from what
    actually shipped before. Defaults to `True`: production code always
    gets the real check unless a caller deliberately asks not to.

    A thin wrapper around `score_breakdown` — the two can never disagree
    about a pair's score, since this just reads `["total"]` off it.
    """
    return score_breakdown(
        job, worker_name, worker, topology, master_node=master_node,
        outcome_log=outcome_log, memory_aware=memory_aware,
        rate_card=rate_card, runtime_history=runtime_history,
        cost_penalty_weight=cost_penalty_weight,
    )["total"]


def score_breakdown(
    job: dict,
    worker_name: str,
    worker: dict,
    topology: TopologyMap,
    master_node: str = "master",
    outcome_log=None,
    memory_aware: bool = True,
    rate_card=None,
    runtime_history=None,
    cost_penalty_weight: float = DEFAULT_COST_PENALTY_WEIGHT,
) -> dict:
    """Same decision as `score_pair`, but every term that sums to it, plus
    why a pair was ruled infeasible in words — the real data behind the
    product-readiness audit's "why this ran there" screen (section E.3):
    "the score breakdown that actually decided it... which gates each
    rejected worker failed." Audit item 8 ("persist the placement
    decision") exists because this was computed and thrown away every
    cycle; this is that same arithmetic, kept instead of discarded.

    `score_pair` is now a thin wrapper over this (`["total"]`), not a
    parallel implementation — the one real risk with a "breakdown"
    function like this is it quietly drifting from the score that
    actually decided placement, and the only way to make that structurally
    impossible is for there to be one function, not two.
    """
    if job.get("gpu") and not worker.get("gpu"):
        return {"feasible": False, "reason": "gpu required but this worker has none", "total": INFEASIBLE_SCORE}

    # Same order as infeasibility_reason: a placement constraint (site,
    # provider, data residency — tron/spine/placement.py) is checked
    # before capacity, so the two functions can never disagree about
    # which gate actually rejected a pair.
    denial = placement_denial_reason(job, worker, worker_name)
    if denial is not None:
        return {"feasible": False, "reason": denial, "total": INFEASIBLE_SCORE}

    if memory_aware and not memory_fits(job, worker_name, worker, topology):
        return {"feasible": False, "reason": "required memory exceeds this worker's capacity", "total": INFEASIBLE_SCORE}

    priority = float(job.get("priority", 1))
    weight = float(job.get("compute_weight", job.get("memory_gb", 1)))
    latency_ms = topology.latency(master_node, worker_name)
    penalty = 0.0 if latency_ms is None else (latency_ms / 100.0) * weight
    bandwidth_penalty = _transfer_penalty(job, worker_name, topology, master_node)
    quality_bonus = _outcome_quality_bonus(worker_name, outcome_log)
    # Fit, then place (tron/spine/fit.py): a shrinkable job prefers the
    # worker that can run it at the highest precision. Zero for every job
    # without a precision ladder, so no existing placement changes.
    downgrade_penalty = 0.0
    planned_dtype = None
    if memory_aware and is_shrinkable(job):
        choice = best_fit(job, worker_name, worker, topology)
        if choice is not None:
            downgrade_penalty = choice.steps_down * FIT_DOWNGRADE_PENALTY
            planned_dtype = choice.dtype

    # Fit chose *how* this would run on this machine; cost is what running
    # it that way there is predicted to cost. The two compose: the runtime
    # prediction is keyed on the chosen precision, because int8 and fp16
    # are genuinely different speeds for the same work.
    predicted_cost = predicted_cost_usd(
        job, worker_name, rate_card, runtime_history, plan=planned_dtype,
    )
    if predicted_cost is None:
        cost_penalty = 0.0
    else:
        if _exceeds_budget(job, predicted_cost):
            return {
                "feasible": False,
                "reason": f"predicted cost ${predicted_cost:.4f} exceeds this job's max_cost_usd",
                "total": INFEASIBLE_SCORE,
            }
        cost_penalty = predicted_cost * cost_penalty_weight

    total = (
        priority - penalty - bandwidth_penalty + quality_bonus
        - downgrade_penalty - cost_penalty
    )
    return {
        "feasible": True,
        "reason": None,
        "priority": priority,
        "latency_penalty": penalty,
        "transfer_penalty": bandwidth_penalty,
        "quality_bonus": quality_bonus,
        "fit_downgrade_penalty": downgrade_penalty,
        "planned_dtype": planned_dtype,
        "predicted_cost_usd": predicted_cost,
        "cost_penalty": cost_penalty,
        "total": total,
    }


def match_jobs_to_workers(
    jobs: list[dict],
    idle_workers: dict[str, dict],
    topology: TopologyMap,
    master_node: str = "master",
    outcome_log=None,
    memory_aware: bool = True,
    rate_card=None,
    runtime_history=None,
    cost_penalty_weight: float = DEFAULT_COST_PENALTY_WEIGHT,
) -> list[tuple[str, str]]:
    """Return (job_id, worker_name) pairs forming the assignment that
    maximizes total score across all pairs simultaneously. Leftover jobs
    or workers (unequal counts, or pairs that hit INFEASIBLE_SCORE) are
    simply omitted — they're picked up on the next match cycle, or by
    /next_job's own per-worker fallback for anything not yet matched.

    `outcome_log` is optional — pass a tron.orchestrator.outcomes.OutcomeLog
    to let nodes' real training track records bias placement alongside the
    measured latency/bandwidth terms; omit it for topology-only scoring.

    `memory_aware=False` disables the `memory_fits` hard filter in every
    pair's score — see `score_pair`'s docstring. Only meant for
    `benchmarks/memory_aware_placement.py`'s baseline comparison; real
    callers always want the default.
    """
    assignments, _ = match_jobs_to_workers_with_detail(
        jobs, idle_workers, topology, master_node=master_node,
        outcome_log=outcome_log, memory_aware=memory_aware,
        rate_card=rate_card, runtime_history=runtime_history,
        cost_penalty_weight=cost_penalty_weight,
    )
    return assignments


def match_jobs_to_workers_with_detail(
    jobs: list[dict],
    idle_workers: dict[str, dict],
    topology: TopologyMap,
    master_node: str = "master",
    outcome_log=None,
    memory_aware: bool = True,
    rate_card=None,
    runtime_history=None,
    cost_penalty_weight: float = DEFAULT_COST_PENALTY_WEIGHT,
) -> tuple[list[tuple[str, str]], dict[str, dict]]:
    """Same assignment as `match_jobs_to_workers`, plus — for every job
    that got assigned — the decision detail behind the product-readiness
    audit's "why this ran there" screen: the chosen worker's full score
    breakdown, the runner-up (the *second-highest-scoring individual
    worker for this job*, not necessarily what the Hungarian solve would
    place next — see the caveat below), and every other considered
    worker's outcome (its score if feasible, or the gate that rejected it).

    `match_jobs_to_workers` is now a thin wrapper over this (dropping the
    detail) for the same "one function, not two" reason `score_pair` is a
    wrapper over `score_breakdown`.

    **Honest caveat, worth stating explicitly:** this module exists
    because a greedy "take each job's individual best pair" approach is
    provably suboptimal (see this file's own worked example above) — the
    Hungarian solve may globally choose a worker for a job that is *not*
    that job's individual highest score, precisely when doing so frees up
    a better pairing elsewhere. The "runner-up" here is computed
    per-job, independent of the global solve, so it answers "what was the
    next-best machine for this job on its own terms" — a real and useful
    number for a human reading a decision — not "what the matcher would
    have tried next had this pairing failed."
    """
    if not jobs or not idle_workers:
        return [], {}

    worker_names = list(idle_workers.keys())
    n_jobs = len(jobs)
    n_workers = len(worker_names)

    cost = np.zeros((n_jobs, n_workers))
    breakdowns = [[None] * n_workers for _ in range(n_jobs)]
    for i, job in enumerate(jobs):
        for j, worker_name in enumerate(worker_names):
            breakdown = score_breakdown(
                job, worker_name, idle_workers[worker_name], topology, master_node,
                outcome_log=outcome_log, memory_aware=memory_aware,
                rate_card=rate_card, runtime_history=runtime_history,
                cost_penalty_weight=cost_penalty_weight,
            )
            breakdowns[i][j] = breakdown
            cost[i, j] = -breakdown["total"]  # linear_sum_assignment minimizes; we want to maximize score

    row_indices, col_indices = linear_sum_assignment(cost)

    assignments = []
    detail_by_job_id = {}
    for row, col in zip(row_indices, col_indices):
        score = -cost[row, col]
        if score <= INFEASIBLE_SCORE:
            continue  # this pairing broke a hard constraint; leave both unmatched
        job_id = jobs[row]["id"]
        chosen_worker = worker_names[col]
        assignments.append((job_id, chosen_worker))

        others = []
        for j, worker_name in enumerate(worker_names):
            if worker_name == chosen_worker:
                continue
            b = breakdowns[row][j]
            others.append({
                "worker": worker_name,
                "feasible": b["feasible"],
                "reason": b["reason"],
                "score": b["total"] if b["feasible"] else None,
            })
        runner_up = max(
            (o for o in others if o["feasible"]),
            key=lambda o: o["score"],
            default=None,
        )

        detail_by_job_id[job_id] = {
            "chosen_worker": chosen_worker,
            "breakdown": breakdowns[row][col],
            "runner_up": (
                {"worker": runner_up["worker"], "score": runner_up["score"]}
                if runner_up is not None else None
            ),
            "rejected": [o for o in others if not o["feasible"]],
        }

    return assignments, detail_by_job_id
