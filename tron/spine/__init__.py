"""TRON execution spine: content-addressed artifacts + an append-only,
replayable event log for tasks.

This is Phase 1 of the rebuild. Everything downstream depends on it:

- Phase 2 (heterogeneous fault-tolerant fabric) recovers dead nodes' work
  via `EventLog.recover_orphaned_tasks`.
- Phase 3 (distributed training) treats a training step's local-SGD delta
  as just another content-addressed Artifact flowing through the same log.
- Phase 4 (the 3D Grid) is a renderer over `EventLog.replay()` /
  `EventLog.snapshot()` — it has no separate data source.

See model.py, store.py, log.py for the pieces; ARCHITECTURE.md for the plan.
"""
from .model import Artifact, Event, Task, TaskStatus, content_hash
from .store import ArtifactStore
from .log import EventLog
from .topology import TopologyMap
from .matcher import (
    infeasibility_reason,
    match_jobs_to_workers,
    match_jobs_to_workers_with_detail,
    score_breakdown,
    score_pair,
)
from .fit import FitChoice, best_fit, is_shrinkable, precision_ladder, sanitize_memory_by_dtype
from .cost import CalibrationLog, CalibrationRecord, RateCard, RuntimeHistory, RuntimePrediction
from .placement import placement_allowed, placement_denial_reason, sanitize_str_list
from .utilization import compute_worker_utilization

__all__ = [
    "Artifact",
    "Event",
    "Task",
    "TaskStatus",
    "content_hash",
    "ArtifactStore",
    "EventLog",
    "TopologyMap",
    "match_jobs_to_workers",
    "match_jobs_to_workers_with_detail",
    "infeasibility_reason",
    "score_pair",
    "score_breakdown",
    "FitChoice",
    "best_fit",
    "is_shrinkable",
    "precision_ladder",
    "sanitize_memory_by_dtype",
    "RateCard",
    "RuntimeHistory",
    "RuntimePrediction",
    "CalibrationLog",
    "CalibrationRecord",
    "placement_allowed",
    "placement_denial_reason",
    "sanitize_str_list",
    "compute_worker_utilization",
]
