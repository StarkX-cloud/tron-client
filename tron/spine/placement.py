"""Placement constraints: which machines a job is *allowed* to run on,
declared by the submitter, independent of whether it fits.

Closes two of the patterns the pilot-leads research turned up (see
marketing/leads/leads_data.py's PATTERNS, "many providers, many sites" and
"data that can't move"):

- A job that may only run on specific sites or specific providers — the
  thing a "spread across providers" or "never both replicas with one
  provider" policy needs a primitive for.
- A job that may only run where its data already is, in a country or
  jurisdiction that can't be left — the thing Nigeria's cloud policy
  (in-country hosting for sensitive data) and a federated-learning network
  like Owkin's actually need, not just a nice-to-have.

Mechanically this follows `tron/spine/fit.py`'s shape exactly: sanitize
what the job declares, a pure function that says why a (job, worker) pair
is blocked or None if it isn't, called from both `score_pair` (as a hard
gate) and `infeasibility_reason` (to put the same reason in words) so the
two can never disagree about why a pair was refused.

One deliberate exception to this module's own "zero unless known" rule,
spelled out because every other gate in this codebase follows the
opposite default: country residency fails CLOSED, not open. Every other
constraint here (memory, a listed site, a denied provider) treats a
worker that hasn't reported the relevant fact as unconstrained, because an
unmeasured machine is probably fine and penalizing it for being new would
be wrong. Residency is different — it exists to satisfy a legal or
contractual requirement that data stay in a jurisdiction, and "this
machine didn't say what country it's in" is not evidence that it
satisfies that requirement. Treating unknown as compliant here would make
the constraint a decoration, not a guarantee, which is worse than not
offering it at all.
"""

from __future__ import annotations


def sanitize_str_list(raw) -> list[str]:
    """A list of non-empty strings, lowercased and stripped. Anything else
    (not a list, non-string entries, blanks) is silently dropped rather
    than trusted, same as `tron.spine.fit.sanitize_memory_by_dtype` — a
    malformed constraint degrades to "unconstrained on this axis," never
    to a bogus one."""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip().lower())
    return out


def _worker_site(worker: dict) -> str | None:
    loc = worker.get("location")
    return loc.strip().lower() if isinstance(loc, str) and loc.strip() and loc.strip().lower() != "unknown" else None


def _worker_country(worker: dict) -> str | None:
    c = worker.get("country")
    return c.strip().lower() if isinstance(c, str) and c.strip() else None


def _worker_provider(worker: dict) -> str | None:
    p = worker.get("provider")
    return p.strip().lower() if isinstance(p, str) and p.strip() else None


def placement_denial_reason(job: dict, worker: dict, worker_name: str | None = None) -> str | None:
    """Why `worker` is not allowed to run `job`, in words, or None if it
    is. All five fields default to "not declared" (empty list), which
    leaves every pre-existing job and worker exactly as placeable as
    before this module existed. `worker_name` is optional — omit it and
    the one check that needs an exact machine identity (`denied_workers`)
    simply never fires, the same graceful-degradation the other checks
    give an unreported fact.

    `denied_workers` (exact machine name, not a label) is what result
    verification (queue_server.py's /verify) is built on: forcing a
    replica of an already-completed job onto a worker that is anything
    *but* the one that ran it the first time is the whole mechanism."""
    denied_workers = sanitize_str_list(job.get("denied_workers"))
    if denied_workers and worker_name and worker_name.strip().lower() in denied_workers:
        return f"job excludes worker {worker_name!r} (e.g. a verification replica must run elsewhere)"

    allowed_sites = sanitize_str_list(job.get("allowed_sites"))
    denied_sites = sanitize_str_list(job.get("denied_sites"))
    allowed_countries = sanitize_str_list(job.get("allowed_countries"))
    denied_providers = sanitize_str_list(job.get("denied_providers"))

    if allowed_sites or denied_sites:
        site = _worker_site(worker)
        if allowed_sites and site not in allowed_sites:
            return f"job is restricted to sites {allowed_sites}; this worker's site is {site or 'unreported'}"
        if denied_sites and site in denied_sites:
            return f"job excludes site {site!r}"

    if allowed_countries:
        country = _worker_country(worker)
        # The fail-closed exception this module's docstring explains: an
        # unreported country never satisfies a residency requirement.
        if country not in allowed_countries:
            return (
                f"job is restricted to {allowed_countries} for data residency; "
                f"this worker reports {country or 'no country (residency cannot be confirmed)'}"
            )

    if denied_providers:
        provider = _worker_provider(worker)
        if provider in denied_providers:
            return f"job excludes provider {provider!r}"

    return None


def placement_allowed(job: dict, worker: dict, worker_name: str | None = None) -> bool:
    return placement_denial_reason(job, worker, worker_name) is None
