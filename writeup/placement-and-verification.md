# Placement constraints and result verification

Two real, closeable gaps the pilot-lead research turned up (see
`marketing/leads/leads_data.py`'s `PATTERNS`), built the same week they
were identified: naming the gap and shipping it against the actual code,
not against a vague "intelligence engine" framing that nobody could
honestly claim TRON has reached.

## Placement constraints (`tron/spine/placement.py`)

Before this, a job could only ask "does it fit?" Nothing let it ask
"is this machine even allowed to run it?" That is a real gap for a large
share of the 100 leads:

- **Nigeria's National Cloud Policy 2025 requires in-country hosting for
  sensitive government and financial data.** A pool spanning Lagos and a
  US data center had no way to keep a job inside one country.
- **Owkin trains across ~800 hospitals on the explicit promise that data
  never leaves the hospital.** That promise is currently enforced by
  which machine the hospital *runs*, not by anything TRON itself checks.
- **A marketplace stitching together many providers** (Hyperbolic's ~30
  neoclouds, Shadeform's 23) has no way to say "don't put both replicas
  of this on the same provider."

Four fields, all optional, all defaulting to "no restriction" so every
pre-existing job places exactly as before:

```python
tron.remote(
    allowed_countries=["ng"],      # data residency
    denied_providers=["badco"],    # avoid a specific provider
    allowed_sites=["lagos-dc1"],   # or denied_sites=[...]
)
```

Checked as a hard gate in `score_pair` and explained in words by
`infeasibility_reason`, the identical shape `memory_fits` already used —
so a job that is refused says why, instead of queueing silently forever.

**The one deliberate exception to this codebase's own convention,** and
it is written into the module precisely because every other gate here
does the opposite: `allowed_countries` **fails closed**. Memory, site and
provider constraints all treat an unmeasured or unreported fact as
"probably fine, don't penalize it" — a new machine's free memory being
unknown shouldn't block it. Residency can't work that way. A worker that
hasn't reported a country is not evidence that it satisfies a residency
requirement, and treating "unknown" as "compliant" would make the
constraint decorative. So it doesn't.

**Found while wiring this in, not after:** `/next_job`'s own per-worker
fallback scorer (`tron_runtime/global_brain.py`) is a second code path a
job can reach — it checked `memory_fits` but had never been updated to
check the new placement gate either. Shipping a residency feature that a
second, half-forgotten path could silently bypass would have been worse
than not shipping it, so that was fixed in the same change, not left for
later. (Honestly flagged, not fixed: that same fallback path still
doesn't check the cost-model's budget gate — a real but less dangerous
pre-existing gap.)

## Result verification (`POST /verify/{job_id}`)

Gensyn's own co-founder, in a May 2026 interview, put it directly: *"the
hard problem in decentralized compute is not finding GPUs; the hard
problem is trusting their output."* TRON cannot make a stranger's machine
honest. What it can do — because every result already flows through the
same content-addressed artifact store everything else in this codebase
does — is run the identical, unmodified work again on a genuinely
different machine and say whether the two agree.

`POST /verify/{job_id}` on an already-completed job:
1. Fetches the original function payload back out of the artifact store
   by its content hash (the same mechanism `_restore_state_from_spine`
   uses after a crash).
2. Submits it as a new job through `_submit_job` — the exact function
   `/submit` itself calls, not a parallel reimplementation that could
   drift from it — with `denied_workers=[the original worker]`. That
   reuses the same placement gate above: the matcher is structurally
   incapable of handing the replica back to the machine being checked,
   even when that machine is the only one idle.
3. Once the replica completes, compares the two runs' output hashes.
   Agreement or disagreement is written onto the *original* job's own
   `/status` (so whoever submitted it sees the verdict without knowing
   `/verify` exists) and emitted onto the spine as `verified` or
   `verification_mismatch` — a disagreement is visible to an operator by
   design, not just returned once to whoever happened to call the route.

Idempotent: calling `/verify` again while the replica is still running
returns the same pending state rather than spawning a second one.
Tenant-scoped throughout — a verification replica for tenant A's job is
submitted as tenant A, and never becomes a candidate for tenant B's
machines.

## Evidence

Both features are proven against the real HTTP endpoints
(`tests/test_placement_constraints.py`, 26 tests), not just as unit
functions in isolation:

- A residency-restricted job placed only on the worker reporting the
  right country, through a real match cycle.
- A site-restricted job with no matching site in the pool queuing with a
  stated reason, on the spine, not silently.
- A verification replica that genuinely runs on a second worker and
  agrees — real submit, real match, real two separate `/complete` calls.
- A genuine disagreement (a different real result on the replica) coming
  back as `disagreement`, not averaged away.
- The replica refusing to land on the original worker even when it is
  the only idle machine in the pool — proving the exclusion is structural,
  not a convention.
- Verification staying inside the submitting tenant's own pool when a
  second tenant's workers exist in the same server.
- The master-restart path keeping a job's constraints intact.

## What this is not

- **Not a replica-spread scheduler.** "Never place two replicas with the
  same provider" is a job declaring it already knows which provider its
  other replica went to (`denied_providers`); TRON does not yet manage a
  multi-replica job as one unit the way a real spread policy would.
- **Not fed into trust scoring.** A verification disagreement is recorded
  and visible, but doesn't yet lower a worker's placement score the way
  the existing outcome-quality bonus does for training results.
  `tron/orchestrator/outcomes.py`'s `OutcomeLog` is scoped to training
  runs (adapter/module semantics) and forcing a generic job result into
  that shape would have been exactly the kind of fabricated fit this
  project's own convention warns against — left undone rather than
  faked.
- **Not a quota or fair-share system.** A separate, real gap the same
  lead research surfaced — several tenants genuinely sharing one pool of
  machines (Nigeria's NAISH shared compute, Cassava's factory at
  capacity) — was investigated and deliberately **not** rushed: today's
  tenant model is *dedicated workers per tenant*, hardened against
  cross-tenant leakage in the pilot-blocker security fixes that merged
  the same day as this work. Making tenants genuinely share one worker
  pool means touching that exact isolation logic, and doing that under
  time pressure, right after it was hardened for a real vulnerability,
  is not something to get right by rushing.
