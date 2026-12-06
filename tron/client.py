"""HTTP transport for the legacy @task decorator (see tron/decorators.py).

Two real defects fixed here, both found by
writeup/product-readiness-audit.md:

1. Neither call sent an X-TRON-AUTH header, so this whole path returned
   401 against any server with TRON_TENANTS or TRON_API_AUTH_TOKEN
   configured — which is every real deployment. @task worked only
   against an unsecured local server.
2. `submit()` took the serialized function and nothing else, so the
   `gpu`, `memory_gb` and `priority` hints @task carefully collects from
   the caller were discarded before they ever reached the wire. A
   developer writing `@task(gpu=True, memory=16)` got a job submitted
   with no GPU requirement and no memory requirement, and the scheduler
   never knew it was supposed to care.
"""
import requests

from .config import auth_headers, get_config


def submit(payload, gpu: bool = False, memory_gb=None, priority: int = 1, **extra):
    """Submit a job to the TRON queue.

    `memory_gb` is forwarded as both `min_memory_gb` (the pre-existing
    soft scheduling weight) and `required_memory_gb` (the hard
    feasibility gate tron/spine/matcher.py's memory_fits enforces) — the
    same contract tron/remote.py uses, so a hint given to either
    decorator means the same thing. Omitted entirely when the caller
    never mentioned memory: "zero unless known", so a job that declares
    nothing is scheduled exactly as it was before this existed.
    """
    config = get_config()
    body = {
        "function": payload,
        "gpu_required": bool(gpu),
        "min_memory_gb": 1 if memory_gb is None else memory_gb,
        "priority": int(priority),
    }
    if memory_gb is not None:
        body["required_memory_gb"] = memory_gb
    body.update(extra)

    response = requests.post(
        f"{config.url}/submit", json=body, headers=auth_headers(), timeout=10
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or "job_id" not in data:
        # /submit answers {"error": ...} with a 200 for a missing function
        # payload, so raise_for_status alone isn't enough to notice.
        raise RuntimeError(f"[TRON] {config.url}/submit did not return a job_id: {data}")
    return data["job_id"]


def status(job_id):
    """Get job status."""
    config = get_config()
    response = requests.get(
        f"{config.url}/status/{job_id}", headers=auth_headers(), timeout=5
    )
    return response.json()
