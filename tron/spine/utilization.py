"""Audit item 10 (writeup/product-readiness-audit.md, section E.6 /
P1 list): "busy/idle minutes and jobs/hour per worker from the event
log... the only measurable the pilot needs that we cannot currently
produce." The event log already has everything needed -- a "started"
event names the worker a job ran on, a "completed" or "failed" event
closes it out -- nothing before this aggregated it.

Real constraint worth being honest about: the spine log has no durable
heartbeat history, so "this worker was online but had nothing to do" is
not distinguishable, in retrospect, from "this worker was offline the
whole window." `idle_seconds` below means "not observed running a job
in this window," not "confirmed idle while online." That is the same
"zero unless known" posture the rest of this module takes elsewhere --
stated here instead of quietly conflated into a number that looks more
confident than it is.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def compute_worker_utilization(
    events: Iterable,
    window_seconds: float = 3600.0,
    now: float | None = None,
) -> dict[str, dict]:
    """Per-worker busy time, idle time, and completed-job throughput over
    the trailing `window_seconds`, built by pairing each job's "started"
    event (`data["worker"]`, set in queue_server.py's /next_job handler)
    with its first "completed" or "failed" event for that same task_id.

    A job with a "started" event but no terminal event yet (still
    running) counts as busy through `now`. A job whose terminal event
    predates its own "started" event (shouldn't happen, but the log is
    a plain append-only sequence with no schema enforcement) is skipped
    rather than contributing a negative interval.

    Returns `{worker_name: {"busy_seconds", "idle_seconds", "jobs_completed", "jobs_per_hour"}}`
    for every worker that has at least one "started" event anywhere in
    `events` (not just within the window) -- a worker never seen
    running anything has nothing this function can say about it.
    """
    if now is None:
        import time
        now = time.time()
    window_start = now - window_seconds

    by_task: dict[str, list] = defaultdict(list)
    for e in events:
        by_task[e.task_id].append(e)

    busy_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    jobs_completed: dict[str, int] = defaultdict(int)
    known_workers: set[str] = set()

    for task_id, task_events in by_task.items():
        task_events.sort(key=lambda e: e.timestamp)
        started = next((e for e in task_events if e.type == "started"), None)
        if started is None:
            continue
        worker = started.data.get("worker")
        if not worker:
            continue
        known_workers.add(worker)

        terminal = next(
            (e for e in task_events if e.type in ("completed", "failed") and e.timestamp >= started.timestamp),
            None,
        )
        end_ts = terminal.timestamp if terminal is not None else now

        overlap_start = max(started.timestamp, window_start)
        overlap_end = min(end_ts, now)
        if overlap_end > overlap_start:
            busy_intervals[worker].append((overlap_start, overlap_end))
        if terminal is not None and terminal.type == "completed" and window_start <= terminal.timestamp <= now:
            jobs_completed[worker] += 1

    result = {}
    for worker in known_workers:
        busy_seconds = _merged_duration(busy_intervals.get(worker, []))
        idle_seconds = max(0.0, window_seconds - busy_seconds)
        hours = window_seconds / 3600.0
        result[worker] = {
            "busy_seconds": busy_seconds,
            "idle_seconds": idle_seconds,
            "jobs_completed": jobs_completed.get(worker, 0),
            "jobs_per_hour": (jobs_completed.get(worker, 0) / hours) if hours > 0 else 0.0,
        }
    return result


def _merged_duration(intervals: list[tuple[float, float]]) -> float:
    """Total covered duration of possibly-overlapping intervals -- two
    jobs concurrently "running" on the same worker (shouldn't happen for
    a real single-GPU worker, but the log doesn't enforce it) must not
    double-count their overlap as more busy time than the window has."""
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total
