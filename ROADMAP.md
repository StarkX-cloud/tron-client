# Roadmap

Status as of this rebuild. See [ARCHITECTURE.md](ARCHITECTURE.md) for the
technical design behind each phase.

- [x] **Phase 1 — Execution spine.** Content-addressed artifacts +
      append-only replayable event log (`tron/spine/`). Wired into
      `queue_server.py`. 19 passing tests in `tests/test_spine.py`.
- [x] **Phase 2a — Latency-aware placement (partial).**
  - [x] `tron/spine/topology.py`: `TopologyMap` records real, worker-
        self-reported heartbeat round-trip latency (EWMA-smoothed, ages
        out if the worker stops reporting).
  - [x] `tron_runtime/global_brain.py` rewritten from a stub into real
        scoring driven by measured latency.
  - [x] Deleted the 11 other `tron_runtime`/root stub modules that were
        instantiated but never called by anything — decoration, not
        behavior.
  - **Real architectural limit found while wiring this up, not yet
    solved:** `/next_job` is worker-*pull* — a worker asks "give me my
    best job" and the master answers from that worker's own queue view in
    isolation. There is no point where two different workers' scores for
    the *same* job are ever compared, so a naive per-worker latency
    penalty (constant across every job in one call) provably cannot
    change which job gets picked — it shifts every candidate's score
    equally, which leaves argmax untouched. Current fix: the penalty
    scales with the job's `compute_weight`, so a slow-link worker is
    steered toward light jobs and away from heavy ones — a real,
    testable effect (see `tests/test_queue_server_topology.py`), but it
    is *not* the same thing as "the closest worker gets the job."
- [x] **Phase 2b — Cross-worker arbitration.** `tron/spine/matcher.py`:
      a periodic (`MATCH_INTERVAL_SECONDS`, default 1s) master-side match
      step using `scipy.optimize.linear_sum_assignment` — the real
      Hungarian algorithm, not a greedy heuristic (a greedy "take the
      best pair first" approach is provably suboptimal here; see the
      worked example in matcher.py's docstring and
      `test_optimal_assignment_beats_the_greedy_trap`). Results land in
      `pending_assignment`; `/next_job` serves from there first, falling
      back to its own per-worker argmax only for jobs the match cycle
      hasn't reached yet. 10 tests in `tests/test_matcher.py`, 2
      end-to-end in `tests/test_queue_server_topology.py` proving the
      exact cross-worker case Phase 2a's per-worker scoring alone
      couldn't solve. New runtime dependency: `scipy`.
- [x] **Phase 2c — Measured bandwidth, not just latency.** Phase 2a/2b
      scored placement on one network signal (heartbeat RTT). A worker
      now also measures real **throughput** to the master: `worker.py`'s
      `bandwidth_probe()` downloads 1MB from `GET /probe/blob` (random,
      so transport gzip can't inflate the rate) and uploads 256KB to
      `POST /probe/sink`, dividing bytes by wall-clock seconds — a
      genuine transfer measurement, replacing the hard-coded
      `network_bandwidth_gbps: 1.0` the old registration reported.
      Probed every 15th heartbeat (throughput drifts slower than
      latency), reported alongside `latency_ms`.
      `TopologyMap.record_bandwidth` / `.bandwidth()` store it with the
      identical EWMA + age-out machinery as latency.
      `matcher.score_pair` and `global_brain.decide` gain a transfer
      term: `transfer_seconds * BANDWIDTH_PENALTY_WEIGHT`, where
      `transfer_seconds = job.transfer_bytes * 8 / (mbps * 1e6)` — one
      shared helper (`matcher._transfer_penalty`) so the periodic match
      step and the per-worker `/next_job` fallback can never disagree
      about what a placement costs. **The term is provably inert until
      bandwidth is measured *and* the job declares `transfer_bytes`** —
      every pre-2c placement decision (and its pinned test) is
      byte-identical. New tests: 9 in `tests/test_topology.py`, 3 in
      `tests/test_matcher.py` (heavy transfer steered to the fat pipe
      where latency-only scoring couldn't tell the workers apart), 5
      end-to-end in `tests/test_queue_server_topology.py`. 120 passing.
- [x] **`tron_runtime/load_shaper.py` is real now** (was a `delay: 0`
      pass-through — the "implement it or delete it" rule). Backed by
      Phase 2c's measured bandwidth: a worker whose downlink is `B` Mbps
      absorbs ~`B * 1e6 / 8 * window_seconds` bytes of job input before
      further transfers queue on the wire. `LoadShaper` tracks bytes
      dispatched to each worker over a sliding window (a *link cooldown*
      that ages out on its own, not tied to job completion — a slow-pipe
      worker that just took a big transfer is still recovering even after
      it reports the job done) and won't pile a new transfer onto a
      worker already at budget. `_run_match_cycle` consults
      `can_accept()` before committing a pairing; `/next_job` runs the
      queue through `reshape()`. Inert by construction: unmeasured
      bandwidth = unlimited, no `transfer_bytes` = never held, an idle
      link accepts any single job (even one bigger than a window, else it
      could never schedule). `shape()` — genuinely unused — was deleted.
      12 unit tests in `tests/test_load_shaper.py`, 2 end-to-end in
      `tests/test_queue_server_topology.py`.
- [x] **Phase 3 — Distributed training demo (small-scale, real).**
      `tron/training/`: a hand-written numpy MLP (backprop verified
      against numerical gradients, `tests/test_training_model.py`),
      synthetic non-IID sharded data (`data.py`), DiLoCo-style local SGD
      vs. a sync-every-step baseline (`local_sgd.py`), and weight-space
      merging via task arithmetic + TIES (`merge.py`). Run
      `python -m tron.training.benchmark` for the report. Locked,
      reproducible numbers on the benchmark's fixed problem (class_sep=1.0,
      skew=0.95 — deliberately hard, not cherry-picked):
      - Local SGD: **10x less communication** than sync-every-step
        (135,680 vs. 1,356,800 bytes) for **1.6 points less accuracy**
        (85.6% vs. 87.2%).
      - Merging: **zero communication during training** recovers 81.0%
        accuracy (TIES: 81.6%) vs. 58.8% average for an unmerged solo
        shard — each shard only ever saw ~95% one class.
      - All numbers pinned as regression tests in `tests/test_local_sgd.py`
        and `tests/test_training_merge.py`.
  - **What this does not claim:** this is a few-hundred-parameter model
    on synthetic data run in seconds on one CPU core, not a
    frontier-scale training run across real heterogeneous machines. The
    goal was to implement and verify the *algorithms* correctly at a
    size anyone can rerun and check in seconds — scaling to a real model
    size and an actual multi-machine network is substantial future work,
    not a claim this phase makes.
  - [x] **Over a real wire.** `tron/training/distributed/`: shards are
        now separate OS processes that serialize their parameter vectors
        and `POST` them to the master (`queue_server.py`'s
        `/training/session*` endpoints), which stores each as a spine
        Artifact, barrier-averages once every shard has reported for a
        round (`protocol.average_vectors`), and serves the merge back.
        `python -m tron.training.distributed.shard_worker --master <url>
        --session <id> --shard <k>` is the per-process entry point;
        pointing `--master` at another host is the *only* change needed
        to run across genuinely separate machines (commit 3d6939b already
        proved a real worker against a deployed Render instance works).
        `examples/distributed_training/` runs it across local subprocesses
        and against separate hosts. **The transport does not change the
        math:** `tests/test_distributed_training.py`'s parity test drives
        the full HTTP path through `fastapi.testclient` and asserts the
        final merged model is bit-for-bit equal to
        `local_sgd.train_local_sgd` in one process — same seeds, same
        schedule, same averaging op. 9 tests (protocol round-trips, the
        barrier's 202-until-ready behaviour, wire-byte accounting split
        into upload+download legs, the bit-for-bit parity run, spine
        recording). The run reports both `wire_bytes_transferred` (every
        leg that actually crossed a socket) and `algorithmic_comm_bytes`
        (the conceptual one-sync-per-shard figure the in-process metric
        counts) so the comparison stays honest.
    - [x] **LoRA over the same wire.** `tron/training/distributed/
          lora_wire.py` + `lora_param_server.LoraTrainingSession`: the
          unit crossing the socket each round is a LoRA **adapter state
          dict** (~400KB for Pythia-70M), not a numpy vector and never
          the ~282MB base model — the base is assumed present on every
          node (`shard_worker` loads it locally; only the adapter is
          transmitted). `POST /training/session` with
          `model_kind: "lora"` dispatches to this path;
          `run_local.py --lora` runs it across real subprocesses.
          Same parity bar as the numpy path:
          `tests/test_lora_over_wire.py` drives the full HTTP path with
          one thread per shard and asserts the final merged adapter is
          **tensor-for-tensor identical** to
          `lora_demo.run_local_sgd_lora` in one process (long-lived
          optimizer across rounds included). 5 tests. Verified end to end
          against **real Pythia-70M** via `run_local.py --lora` (2 shards,
          3 rounds x 3 steps): eval loss 4.3296 -> 4.2641; adapter
          393,216 B vs. the full model's 282,099,712 B (**717x**);
          **4,718,592 bytes actually sent over sockets** — the 282MB base
          never moved. (The example's launcher sets
          `KMP_DUPLICATE_LIB_OK` + single-digit BLAS threads so several
          torch processes loading a model on one Windows box don't crash
          on duplicate OpenMP runtimes — a local-orchestration detail, not
          something a real multi-host run needs.)
  - [x] **Public writeup + standalone extraction.**
        `writeup/distributed-training.md` is a self-contained account —
        the idea, the numpy result, the LoRA/Pythia result, the move to a
        real socket, reproduction steps, and an explicit "what this does
        not claim". `scripts/extract_training_repo.py` copies the spine +
        training + distributed code + the load-bearing tests into a
        minimal standalone tree (with its own README / requirements /
        minimal `tron/__init__.py`); verified — the extracted repo's
        suite runs 61 passed, 2 skipped (the outcome tests, which need
        `tron.orchestrator`, skip cleanly). Nothing is published by the
        script; it prepares the tree and prints the `git init` steps.
- [x] **Phase 3 scale-up — same story, a real pretrained model.**
      `tron/training/lora_demo.py` + `benchmark_lora.py`: the identical
      local-SGD / weight-merging comparison, applied to EleutherAI's
      **Pythia-70M** (a real, recognized small open-weight model — not
      a hand-rolled net) via **LoRA**, fine-tuned on the tiny-shakespeare
      corpus (`tron/training/data/tinyshakespeare.txt`, public domain,
      vendored locally). Run `python -m tron.training.benchmark_lora`.
      Recorded numbers from an actual run (3 shards, 4 rounds x 5 local
      steps):
      - LoRA adapter: **393,216 bytes** vs. the full model's
        **282,099,712 bytes** — a **717x** smaller unit of communication,
        before local-SGD's sync-frequency reduction is even counted.
      - Local SGD: eval loss **4.3296 -> 4.2236** (genuinely decreasing —
        the pipeline trains correctly), **4,718,592 bytes** over 4 syncs
        vs. a hypothetical full-model sync at the same cadence
        (**3,385,196,544 bytes** — the same 717x, compounding with
        whatever sync-frequency reduction is chosen).
      - Merge: solo shard losses `[4.283, 4.3703, 4.3146]` (avg 4.3226,
        zero communication during training) -> merged **4.2403** —
        recovers most of local SGD's benefit for no communication at all.
      - This is the concrete demonstration of the "low-rank delta, not a
        full checkpoint, is the unit of communication" idea from the
        project's original brief — now real, not conceptual.
      - **Honest cost:** a full run takes **~20 minutes** on this
        project's CPU-only dev machine (8 cores, no GPU) — too slow to
        be a live pytest. `tests/test_lora_demo.py` covers the pure
        logic fast (shard splitting, byte accounting, adapter averaging
        — one test hand-verifies the adapter byte count against the
        LoRA math directly) without downloading or training the real
        model; the full pipeline was verified manually, once, with the
        numbers above recorded here rather than re-asserted by CI.
      - Real bug hit and fixed during this, not a defensive guess: the
        `hf_xet` fast-transfer backend hung indefinitely downloading
        model weights on this machine. `HF_HUB_DISABLE_XET=1` (set
        automatically at the top of `lora_demo.py`) works around it.
      - New optional dependency group: `requirements-training.txt`
        (torch, transformers, peft, accelerate, safetensors) — not
        required for `queue_server.py` or the core test suite.
  - [x] **LoRA adapters wired into the spine.** `tron/training/lora_spine.py`:
        `run_local_sgd_lora_with_spine` is the adapter counterpart of
        `spine_integration.run_local_sgd_with_spine`. It reuses
        `lora_demo.py`'s own helpers (`make_lora_model`, `train_steps`,
        `average_adapter_states`, ...) in the identical order, adding
        recording as pure side effect — each shard's per-round adapter
        training is one Task (queued -> assigned -> started -> completed),
        with that shard's LoRA state dict stored as the completed event's
        output Artifact (`transfer_bytes` = adapter size, task metadata
        carries the ~280MB full-model size alongside for contrast). So the
        Grid renders a LoRA run with the same event vocabulary as
        everything else. `tests/test_lora_spine.py` (6 tests, tiny
        stand-in model — no Pythia download) asserts the instrumented run
        matches `lora_demo.run_local_sgd_lora` **tensor-for-tensor**.
        `python -m tron.training.benchmark_lora --spine-dir DIR` runs the
        real Pythia-70M local-SGD portion through this path so an actual
        LoRA run is Grid-replayable (`TRON_SPINE_DIR=DIR python
        queue_server.py`).
  - [x] **LoRA over the real wire — done.** `tron/training/distributed/
        lora_wire.py` + `lora_param_server.LoraTrainingSession` send LoRA
        adapter state dicts (~400KB) as the round's POST body over the
        same transport the numpy MLP uses; the ~282MB base model never
        moves (every node loads its own). `model_kind: "lora"` on
        `POST /training/session`; `run_local.py --lora`.
        `tests/test_lora_over_wire.py` pins the final merged adapter
        tensor-for-tensor against the single-process
        `lora_demo.run_local_sgd_lora`. This is the "real model over a
        real network" combination, now real.
- [x] **Phase 4 v1 — The 3D Grid: passive replay.** `tron/grid/index.html`,
      served at `/grid/` by `queue_server.py`. Worker distance from the
      master = real measured heartbeat latency (the same number
      `GlobalDecisionBrain` uses); worker height = reported load; task
      position = whichever worker the event log actually assigned it to.
      Time-scrubber replays `/spine/events` to any point — verified in a
      real browser against a live server: scrubbing to right after 6 jobs
      were submitted (before any assignment) showed exactly 6 grey
      "queued" markers at the master, matching the raw log. "Live" mode
      tails new events. three.js is vendored locally
      (`tron/grid/three.min.js`, `OrbitControls.js`) rather than loaded
      from a CDN, so the page works offline.
- [x] **Phase 4 v2 — Grid interaction, pipe width, smooth motion.**
      Passive replay came first on purpose; it's solid, so v2 adds:
  - **Pipe width = measured bandwidth.** The master->worker link is a
    tube whose radius comes from `bandwidth_mbps_down` (Phase 2c);
    unmeasured links are drawn hair-thin, not assumed fat — same rule as
    latency distance. Verified in a real browser: fast-w (300 Mbps) pipe
    radius 0.12, mid-w (40) 0.042, slow-w (6) 0.032, unmeasured shards
    0.03 — matches `bandwidthRadius()` exactly.
  - **Click a task -> inspector.** Raycast onto the task marker, fold
    that task's events out of the already-loaded log (no new fetch), show
    id / status / node / attempt / fn+output hashes / lineage events, and
    for training tasks the round·shard, the bytes transferred, and the
    adapter-vs-full-model size ratio.
  - **Shift-drag a worker -> "what would the scheduler do?".** Dragging a
    worker radially maps its new distance back to a hypothetical latency
    (inverse of the placement formula) and `POST`s it to
    `/scheduler/whatif`, which re-runs `tron/spine/matcher.py` against a
    throwaway topology + copies of the live queue and idle workers —
    **touching no real state** — and returns the assignment it *would*
    produce next to the baseline. Reassigned jobs are drawn as bright
    links; the worker snaps back (it was a question, not a move). 5 tests
    in `tests/test_grid_whatif.py` (non-destructive, reflects the
    matcher's real latency and bandwidth scoring, empty-queue case).
  - **Smooth motion.** Task markers ease toward their target position
    each frame (`position.lerp`) instead of snapping on every scrub step.
  - The three.js interactions were verified in a real browser against a
    live server (worker picking, the click->inspector round trip, the
    drag->what-if round trip, zero console errors) — the same standard
    Grid v1 was held to.
- [x] **Phase 3 -> Phase 1 wiring.** `tron/training/spine_integration.py`:
      `run_local_sgd_with_spine` records each shard's per-round training
      as a real Task in the spine log (queued -> assigned -> started ->
      completed, output = the shard's actual weight vector as a
      content-addressed Artifact), reusing local_sgd.py's exact private
      helpers rather than reimplementing the algorithm — a parity test
      proves the instrumented and uninstrumented runs produce
      bit-for-bit identical final models. `POST /training/run_demo`
      triggers this against `queue_server.py`'s own spine, registering
      synthetic `shard-N` workers. Verified live: triggered a 4-shard,
      6-round run against a running server (85.75% accuracy — consistent
      with the standalone benchmark), then confirmed in the Grid that
      all 96 events (4 shards x 6 rounds x 4 lifecycle events) rendered
      correctly with all 24 tasks completed and correctly attributed to
      their shard.
  - Caught and fixed during that verification: task identity was
    `(fn_hash, input_hashes, attempt)` with the same inputs for every
    shard in a round, so all shards in a round collapsed onto the same
    task id (a test — not a visual check — caught this: task count came
    back as 4 instead of 8 for a 4-round, 2-shard run). Fixed by hashing
    each shard's actual data into its task's input_hashes, which is also
    the more correct semantics (different data is a different input).
  - Also caught and fixed: `hashAngle()` (the Grid's stable-layout hash)
    used a plain polynomial hash, which barely disperses sequential
    names like `shard-0`..`shard-3` (89°/90°/91°/92° — stacked almost on
    top of each other). Replaced with FNV-1a plus a murmur3-style
    finalizer for real avalanche behavior; confirmed the 4 shard nodes
    now spread clearly around the master in a live screenshot.
  - Also caught and fixed: `queue_server.py`'s `event_log`/`artifact_store`
    defaulted to a fixed on-disk path, so test suites that reload the
    module (to reset in-memory state) were silently accumulating state
    across test runs in the same file — invisible until a test asserted
    on the *total* log contents instead of filtering by a known id. Fixed
    with a `TRON_SPINE_DIR` env var tests now set to an isolated temp dir.

- [x] **Fit, then place: the efficiency engine meets the scheduler.**
      A model job now carries a precision ladder (`memory_by_dtype_gb`,
      estimated from the model name by `@tron.remote(model=...)`), and the
      matcher picks, per machine, the highest precision that fits before it
      picks the machine (`tron/spine/fit.py`). The plan travels with the job
      (`job["fit"]`) and `tron.fit.load_model` loads at exactly that
      precision through `tron_efficiency`'s loader. Survives a master
      restart (ladder in the `queued` spine event); a job no precision of
      which fits says why. Workers can offer part of their memory
      (`TRON_WORKER_MEMORY_GB`). Evidence in `writeup/fit-then-place.md`:
      on a 24-machine mixed pool, 8/8 real model sizes runnable vs 6/8 at
      fixed fp16 (`python -m benchmarks.fit_then_place`); and a real run,
      real master + two real workers, where pythia-70m was refused at fp16
      by both machines and then ran at int4 (`Linear4bit`) on the one that
      could hold it. 19 tests in `tests/test_fit_then_place.py`.
  - Not yet: offload as a last rung of the ladder (OffloadPolicy exists
    and was validated on a T4, but isn't in the ladder); a measured
    per-precision speed factor (none exists, so the plan carries no
    runtime estimate); GPU-calibrated overhead numbers for the estimator.

- [x] **Placement constraints: where a job is *allowed* to run, not just
      where it fits.** `tron/spine/placement.py` adds four declarable
      constraints (`allowed_sites`/`denied_sites`, `allowed_countries`,
      `denied_providers`, `denied_workers`), checked as hard gates in
      `score_pair` and explained in words by `infeasibility_reason`,
      exactly like `memory_fits` before it. One deliberate exception to
      this codebase's "zero unless known" convention, spelled out in the
      module: `allowed_countries` fails CLOSED against a worker that
      hasn't reported a country, because an unproven residency claim must
      never read as a satisfied one — this is the real mechanism Nigeria's
      in-country hosting policy or a hospital network like Owkin's
      actually needs, not just a label. Survives a master restart (in the
      `queued` spine event, same as every other constraint); reachable
      from `@tron.remote(...)` kwargs. Worker registration gained
      `country`/`provider` (self-reported, `None` unless set —
      `TRON_COUNTRY`/`TRON_PROVIDER` on the worker), distinct from the
      existing free-text `location` label.
  - Found and fixed while wiring this in: `/next_job`'s own per-worker
    fallback scorer (`tron_runtime/global_brain.py`) checked
    `memory_fits` but not this new gate — a second, separate code path a
    job can reach, which would have made a residency promise silently
    bypassable. Fixed; pinned by
    `test_the_next_job_fallback_path_also_respects_placement`. Left
    *not* fixed, flagged rather than ignored: that same fallback path
    also doesn't check the cost-model's budget gate either — a
    pre-existing gap, less dangerous than residency being skippable, but
    real.
  - 26 tests in `tests/test_placement_constraints.py`, including a real
    cross-tenant test confirming a verification replica (next item)
    never reaches another tenant's workers.

- [x] **Result verification: a real second opinion for machines you don't
      control.** `POST /verify/{job_id}` on an already-completed job
      submits the identical function as a new job (`denied_workers=[the
      original worker]`, so the matcher structurally cannot place it back
      on the same machine) through `_submit_job` — the exact path a real
      submission takes, not a parallel copy of it — and compares the two
      runs' content-addressed output hashes once the replica completes.
      Idempotent while pending; the verdict lands on the *original* job's
      `/status` and on the spine (`verified` / `verification_mismatch`),
      so a disagreement is visible to an operator, not just returned once
      to whoever called `/verify`. This is a direct answer to what
      Gensyn's own founder named as decentralized compute's actual hard
      problem: not finding GPUs, trusting their output.
  - Proven end to end against the real endpoints: agreement, a genuine
    disagreement (not averaged away), the replica refusing to land on
    the original worker even when it is the only idle one, idempotency,
    and tenant isolation — `tests/test_placement_constraints.py`.
  - Not yet: a disagreement doesn't yet feed a worker's trust/track
    record (`tron/orchestrator/outcomes.py`'s `OutcomeLog` is scoped to
    training-run outcomes specifically — adapter/module semantics that
    don't fit a generic job result, so this was deliberately not forced
    into it); no sampling policy (verify every job vs. a fraction); no
    N-way replication beyond 2.

## Known follow-ups (not blocking, tracked here so they aren't lost)

- [x] `tron/gpu/` OpenAI-compatible gateway now has `tron/gpu/README.md`
  documenting the `tron.gpu.*` layout (cluster / runtime / scheduler /
  openai_bridge), how to run the bridge (with the mocked-proxy test
  path), **and** the honest gap: `TRONOpenAIProxy` still posts to
  `/submit_job` and polls `/jobs` — the older standalone scheduler's API,
  not the spine server's `/submit` + `/status/{id}`. Folding an OpenAI
  request into a real spine Task is the remaining wiring.
- [x] `TRON-II`'s outcome-tracking now has a real workload:
  `tron/orchestrator/outcomes.py`'s `OutcomeLog` is fed by every finished
  training run. `param_server.TrainingSession` (numpy, over the wire) and
  `lora_spine.run_local_sgd_lora_with_spine` (LoRA) each record one
  `TrainingOutcome` — capability gained (held-out accuracy delta vs. the
  untrained init, or eval-loss reduction) over compute spent (total local
  SGD steps). `GET /training/outcomes` on `queue_server.py` reports them
  with a `capability_per_compute` ratio; `benchmark_lora.py --spine-dir`
  persists an `outcomes.json` next to the run's spine. Tests:
  `tests/test_distributed_training.py` (recorded once, not per poll;
  cost == rounds·shards·local_steps), `tests/test_lora_spine.py`.
- [x] The feedback loop half of the TRON-II idea: outcomes are now read
  back, not just recorded. Three pieces:
  - **Estimate refinement** — `TrainingOrchestrator._estimate_capability_gain`
    / `_estimate_adapter_cost` check `OutcomeLog.estimate_capability_gain`
    / `.estimate_cost` first and only fall through to the original
    hardcoded per-adapter priors (`ray` -> 0.9, `sb3` -> 1.0, ...) when
    there's no history yet. The three real-workload recorders
    (`lora_spine.py`, `param_server.py`, `lora_param_server.py`) do the
    same for their own "expected" value at record time, so `accuracy()`
    stops being trivially 1.0 on every run for a repeated `run_name`/
    session id (e.g. `benchmark_lora.py`'s fixed run name across CI runs)
    and becomes a real prediction-vs-actual signal.
  - **Module specificity** — `OutcomeLog.pair_accuracy` /
    `.pair_success_rate` key by `(adapter_name, module_id)`, not just
    `adapter_name`, so an adapter that's reliable for one module and not
    another doesn't get flattened into one blended number.
    `TrainingPolicy.score_estimate` prefers the pair-specific numbers,
    falling back to the adapter-wide ones the pair has no history.
  - **Placement feedback** — `TrainingOutcome` now carries `node_ids` (the
    spine worker names that took part in that run); `OutcomeLog.node_quality`
    turns that into a per-node success rate. `matcher.score_pair` /
    `match_jobs_to_workers` take an optional `outcome_log` and fold in a
    `(node_quality - 0.5)` bonus/penalty on top of the existing
    latency/bandwidth terms — "zero unless known," same contract as the
    bandwidth term, so a node with no recorded outcomes scores exactly as
    before. `queue_server.py` passes `training_outcomes` into both real
    call sites (`/scheduler/whatif` and the periodic match cycle).
    Deliberately NOT added to `tron_runtime/global_brain.py`'s per-worker
    `/next_job` fallback: that call fixes `worker_name` and picks among
    jobs, so a worker-only term would shift every candidate's score by
    the same constant and never change the argmax — dead weight there,
    real weight in the matcher's cross-worker assignment.
  Tests: `tests/test_outcomes_feedback.py` (12 cases — pair stats staying
  scoped per module, the estimate/adapter-wide/hardcoded fallback chain,
  node_quality from participation, matcher steering toward the
  better-track-record node when latency ties, save/load round-trip
  including old outcomes.json files with no `node_ids` key).
- [x] Verified the distributed transport against a real WAN link, not
  just localhost — deployed the master to Render (free tier, Oregon) and
  ran shards against it from a genuinely separate network. This surfaced
  a real gap `shard_client.RequestsTransport` had zero retry logic, so
  the first run's intermittent connection-layer failures (TLS record
  corruption, connection resets — confirmed with both `requests` and
  `curl`, so a property of the link, not a client-library quirk)
  permanently killed a shard. Fixed with exponential-backoff + jitter
  retries on transient failures only (never on a 4xx). Re-run after the
  fix survived the same flaky link — one retry fired mid-run, training
  finished clean, `GET /training/outcomes` on the live master confirmed
  `node_ids` recorded correctly. See writeup/distributed-training.md's
  "Verified against a live public master" section for the real numbers
  (measured latency, failure rate, final accuracy). Explicitly not yet
  done at that point: auth between nodes, encryption beyond what HTTPS
  provides, and the master is a single process with no replication —
  real gaps before this could run multi-tenant.
- [x] Closed the auth gap above. Every `/training/session*` route and
  `/training/outcomes` had zero access control — anyone with the
  master's URL could create sessions (a LoRA one loads a real base
  model, a resource-exhaustion vector) or submit fabricated "trained"
  data as any shard. `TRON_TRAINING_AUTH_TOKEN`, set on the master, now
  makes every one of those routes require a matching `X-TRON-AUTH`
  header (`hmac.compare_digest`, fail-closed once set; open only when
  unset, the local-dev/test default — every existing test and the
  loopback example are unaffected). `RequestsTransport` and
  `shard_worker.py --auth-token` already had the client-side plumbing;
  `run_local.py` gained a matching `--auth-token` flag. Also fixed a
  related, same-class bug found while in this code: `/heartbeat` only
  checked the header *if the caller happened to send one*, so omitting
  it entirely was a silent bypass — now fail-closed there too (all real
  callers, i.e. `worker.py`, already always sent it). `render.yaml`
  declares `TRON_TRAINING_AUTH_TOKEN` as a dashboard-set secret, not
  committed. Tests: `tests/test_training_auth.py` (6 cases — open by
  default, 401 with no/wrong token once configured, every route
  individually guarded, and a full two-shard run driven end-to-end
  through an authenticated transport).
  Still not done at that point: encryption of the payload itself (HTTPS
  covers transport only), defense against an authenticated-but-malicious
  participant, and the master remains a single process with no
  replication.
- [x] Closed the at-rest encryption gap above.
  `TRON_ARTIFACT_ENCRYPTION_KEY` (a Fernet key) now encrypts every
  artifact — training vectors, adapter states, shard data — before it
  touches disk (`tron/spine/store.py`). Content-addressing-transparent by
  construction: `artifact_id` is always `content_hash` of the plaintext,
  computed before encryption and checked after decryption, so nothing
  that references an artifact by hash changes behavior whether encryption
  is on or off. Enabling it on a store that already has plaintext
  artifacts doesn't retroactively encrypt them — reading old data still
  works (the store can tell the two cases apart honestly: if the raw
  on-disk bytes already hash to the requested id, they're pre-encryption
  plaintext, not corrupted). Also fixed the matching gap in the auth
  token itself: `_require_training_auth` now refuses a request carrying
  `X-Forwarded-Proto: http` (the standard signal a TLS-terminating proxy
  sets) even with a correct `X-TRON-AUTH` token — a secret that can still
  cross the wire in cleartext isn't meaningfully protected. `render.yaml`
  declares `TRON_ARTIFACT_ENCRYPTION_KEY` as a dashboard-set secret, not
  committed, same as the auth token. Tests: 6 new cases in
  `tests/test_spine.py` (roundtrip, artifact_id unaffected by encryption,
  ciphertext really isn't plaintext on disk, wrong key can't decrypt,
  enabling encryption on an existing plaintext store still reads old
  data, unset key behaves exactly as before) + 3 new cases in
  `tests/test_training_auth.py` (plain-HTTP rejected even with the right
  token, no X-Forwarded-Proto header behaves as before, https is fine).
  Still not done: this does not hide data *from the master itself* — it
  genuinely has to read each shard's plaintext vector to average it, so
  true end-to-end confidentiality would need secure aggregation (a much
  larger, different feature) — and it does not defend against a caller
  who holds a valid token but sends bad data on purpose. The master also
  still remains a single process with no replication.
- [x] **(2026-11-30) Closed the equivalent auth gap on the core job
  API** — found while scoping what a real outside pilot would actually
  need. `/submit` (ships arbitrary cloudpickle code to a worker) and
  `/register_worker`/`/register` (admits a new worker into the pool)
  had zero access control, same class of gap as the training-wire path
  above but on the path every `@tron.remote` call and `tron_router`
  hand-off actually uses. `TRON_API_AUTH_TOKEN`, set on the master, now
  guards those three routes with the same fail-closed `X-TRON-AUTH` +
  plain-HTTP-refusal check (`_check_tron_auth_header`, shared with
  `_require_training_auth` after a small refactor — one check, two
  independent token scopes, since a deployment may want training-wire
  auth without API auth or vice versa). `tron/remote.py`, `worker.py`'s
  `register_worker()`, and `tron_router/handoff.py`'s `submit_to_pool`
  all send the header when `TRON_API_AUTH_TOKEN` is set in their own
  environment, open (no header) when it isn't — existing tests and the
  loopback example are unaffected either way. Tests:
  `tests/test_api_auth.py` (11 cases — open by default, 401 on missing/
  wrong token once configured on both guarded routes and the `/register`
  alias, plain-HTTP-with-correct-token still rejected, the two token
  scopes don't satisfy each other, and the already-guarded heartbeat/
  status routes are unaffected).
  **Still not done:** `/heartbeat`'s own per-worker token (issued at
  registration) and the read-only routes (`/workers`, `/topology`,
  `/status/{id}`, `/result/{id}`, `/spine/*`) are untouched by this —
  a job's result is still readable by anyone with the URL and a job id,
  which matters once a real customer's job output could be sensitive.
  No multi-tenancy either: every job still shares one queue/log, so this
  closes "can a stranger submit code or join as a worker," not "can two
  different customers' jobs be kept apart from each other" — both real
  gaps named directly in
  [writeup/strategic-recommendation-compute-intelligence-layer.md](writeup/strategic-recommendation-compute-intelligence-layer.md)'s
  pilot-readiness assessment, neither addressed here.
- [x] Built a concrete telecom demo on top of all of the above, instead
  of continuing general-purpose hardening — the honest gap wasn't more
  mechanism, it was that nothing here was pointed at a problem a telecom
  actually recognizes. `tron/training/telecom_data.py`: N cell towers,
  each a hand-built (synthetic — no real carrier data) traffic archetype
  (business-district, residential, entertainment-district, transit-hub),
  predicting next-interval congestion tier from recent signals — genuinely
  non-IID by construction, the same honest hard case this project has
  used throughout. Required zero new training mechanism: one
  `dataset_factory` hook added to `TrainingSession` (default path
  completely untouched, existing pinned tests unaffected) lets
  `queue_server.py`'s `/training/session` accept `problem:
  "telecom_congestion"` and everything downstream — the real wire
  transport, spine recording, Grid replay, outcome scoring, auth,
  at-rest encryption — is exactly what already existed.
  `examples/telecom_demo/run_cell_tower_demo.py` runs it end to end and
  reports held-out accuracy vs. a naive baseline plus the honest
  bandwidth comparison (see writeup/telecom-demo.md — reported per-round,
  not as a misleading cumulative-vs-one-time-dump number, after a real
  run showed those two can be comparable at this toy model's tiny
  parameter count). Tests: `tests/test_telecom_demo.py` (7 cases —
  dataset shape/determinism/genuine non-IID-ness, the wire path actually
  using the tower dataset not the default one, and the trained model
  meaningfully beating the naive majority-tier baseline, not just "the
  run completed"). Full suite: 197 passing.
  Still not done: real telecom data of any kind (explicitly synthetic,
  said twice in the writeup on purpose), validated at real tower counts
  (4, not hundreds), and everything already listed above as not done for
  the underlying distributed-training machinery.
- [x] **New, separate initiative: TRON Compute Efficiency Engine v0.1**
  (`tron_efficiency/`) — not part of the distributed-training substrate
  above, zero coupling to `queue_server.py`. Different question: can a
  memory-constrained inference execution path run under a tighter memory
  budget than a plain baseline, and what's the real performance cost?
  Two real paths (`BaselinePolicy` vs. `OffloadPolicy`, the latter using
  Hugging Face Accelerate's actual `device_map`/`max_memory`/
  `offload_folder` mechanism, not a relabeled baseline), a benchmark
  engine that flags output divergence across policies as a correctness
  issue rather than reporting a timing "win," JSON/CSV/markdown report
  output with per-metric winners and explicitly-labeled cost estimates, a
  CLI, a standalone FastAPI app (`TRON_EFFICIENCY_PORT`, default 9100),
  and a dashboard mounted the same way `/grid` is. See the README's
  "Compute Efficiency Engine (v0.1)" section for usage.
  **Real measured result** (`pythia-70m`, CPU, 32 tokens, 100MB CPU
  budget vs. ~134MB model footprint —
  `writeup/compute-efficiency-sample-report.md`): the constrained path is
  **~5.8x slower end-to-end** (10.2s vs 1.8s; 3.1 vs 18.0 tok/s) with
  only marginally lower peak memory (464MB vs 487MB) — a negative/mixed
  result, reported honestly as one, not a TRON win.
  **GPU validation follow-up (same day):** this dev machine has no CUDA,
  so the GPU-budget code path (`OffloadPolicy` targeting
  `max_memory={0: budget, ...}` when `device="cuda"`) was implemented per
  spec but unexercised. Validated it for real against a free-tier NVIDIA
  T4 (Google Colab) instead — see
  `writeup/compute-efficiency-gpu-validation.md`. With a real, OS-enforced
  1.2GB VRAM cap and `pythia-410m` (~1.64GB fp32), the baseline genuinely
  fails (real `CUDA out of memory`) while the offload mechanism genuinely
  succeeds under the identical cap, splitting the model across GPU/CPU —
  **the spec's actual "critical experiment," confirmed on real hardware,
  not simulated.** Took three iterations to get a valid setup: run 1 (600MB
  cap, offload given the same 600MB as weight budget) OOM'd on *both*
  policies, surfacing a real design gap — `OffloadPolicy` doesn't reserve
  headroom for activations/CUDA context overhead, so a budget with no
  margin fails even when the model would otherwise fit.
  **Fixed (same day):** `resolve_max_memory`/`OffloadPolicy` now reserve
  `gpu_activation_headroom_fraction` (default 0.6, constructor-overridable)
  of the nominal `memory_budget_bytes` before handing the remainder to
  accelerate as the GPU weight budget — more conservative than the ~58%
  headroom that was empirically proven to work in the Run 3 validation
  above. `CPU` path is deliberately untouched (no hard OS-level RAM cap in
  this codebase to collide with, unlike `set_per_process_memory_fraction`
  for VRAM). Covered by new unit tests in `tests/test_efficiency_memory_policy.py`
  (`test_resolve_max_memory_on_cuda_reserves_activation_headroom`,
  `test_resolve_max_memory_on_cuda_respects_custom_headroom_fraction`,
  `test_offload_policy_describe_reflects_custom_headroom_fraction`). 221
  passing (was 219).
  **Re-verified on the real T4 (same day):** replayed Run 1's exact
  failing scenario (600MB cap, `OffloadPolicy` given 600MB as
  `memory_budget_bytes`, so the fix hands accelerate only 240MB as the
  weight budget) — **it still OOMs**, identical error as before the fix.
  Replaying the 1.2GB-cap scenario the fix was modeled on confirms real
  headroom is what made *that* case succeed. Conclusion, precisely: the
  fix does what it claims (stop handing accelerate a zero-margin weight
  budget — that's why 1.2GB works), but it has a floor — when the *total*
  nominal budget itself is below the fixed CUDA/framework overhead for a
  given model+GPU, no re-proportioning of that budget can succeed. 600MB
  is below that floor for `pythia-410m` on a T4; 1.2GB is above it. This
  is not "every budget now works," and is documented as such rather than
  letting the 1.2GB success stand in for more than it showed. Full numbers
  (both the re-verification failure and the original success) in
  `writeup/compute-efficiency-gpu-validation.md`'s "Re-verifying the fix"
  section.
  **Real installed package run end-to-end on GPU (same day, closes a
  previously-open gap):** `feat/compute-efficiency-engine` pushed to
  GitHub, cloned into a fresh Colab T4, installed via
  `requirements-training.txt`, run through its own CLI — not a mirrored
  script. `recommend --model EleutherAI/pythia-1.4b` correctly judged this
  bigger, more commercially-relevant model (1.4B params vs. the
  70M/410M used so far) fits on a full T4 without offload; `compare
  --memory-budget-mb 1500` forced the offload path too, for a genuine
  baseline-vs-offload run at this scale: baseline 48.42 tok/s at ~2.65GB
  VRAM, offload 1.585 tok/s (~30.5x slower) at ~586MB VRAM (~4.8x less
  memory — the clearest real memory win so far, paired honestly with its
  throughput cost). Offload's measured peak GPU memory (586MB) landed
  almost exactly on the headroom fix's computed weight budget
  (`1500MB * 0.4 = 600MB`), confirming the fix works correctly in the real
  package, not just the standalone script. Output correctness held (no
  divergence between policies).
  **New gap found by this run:** `BaselinePolicy` doesn't pass
  `torch_dtype` to `from_pretrained` — it loads whatever dtype the
  checkpoint is stored in on the Hub. `pythia-1.4b`'s checkpoint happens to
  be fp16 (confirmed via download size: 2.93GB, matching fp16's ~2.83GB
  estimate not fp32's ~5.66GB), which is why the advisor's fp16 estimate
  landed within 0.6% of the measured peak — a coincidence of this
  checkpoint's storage format, not because `recommend()`'s dtype choice is
  actually wired into how `BaselinePolicy` loads a model. A model stored in
  fp32 would silently load fp32 regardless of what was recommended.
  **Not yet done at the time, both addressed in later entries below:**
  - ~~The dtype-wiring gap just found~~ — fixed in the "Real quantized
    loading" entry below.
  - ~~`OffloadPolicy` has no viable-budget floor check~~ — addressed (not
    with a numeric floor, deliberately — see the "Clarify confusing
    underlying errors" entry below for why) in a later entry.
  - Single model family tested per environment (`pythia-70m` CPU,
    `pythia-410m` the one GPU run); no sweep across model sizes/budgets
    yet (the engine supports it, the CLI doesn't expose a sweep flag).
  - Peak CPU memory is a 50ms-interval polling-thread approximation, not
    a true OS peak-RSS reading (no portable equivalent on Windows).
  - On this specific CPU-only dev machine, `pythia-70m`'s ~134MB footprint
    fits trivially in RAM regardless of a nominal CPU budget, so the
    baseline-fails/offload-succeeds result could not be reproduced
    *locally* — only on the GPU run above.
  Tests: `tests/test_efficiency_hardware.py`,
  `tests/test_efficiency_results.py`,
  `tests/test_efficiency_memory_policy.py`, `tests/test_efficiency_api.py`
  (22 fast unit/API tests, no model load) plus
  `tests/test_efficiency_workload_real.py` (3 real-model tests against
  `pythia-70m` on CPU — gated behind `TRON_EFFICIENCY_RUN_MODEL_TESTS=1`,
  kept out of the default suite the same way
  `tron/training/benchmark_lora.py`'s ~20-minute real run is). 219
  passing in the default suite (was 197) — nothing under `tron/` touched.
- [x] **Automatic policy selection — `tron_efficiency/advisor/`** (same
  day). The product layer on top of the raw mechanism: instead of a human
  hand-picking `memory_budget_bytes`, `recommend(model_name, hardware)`
  fetches the model's `config.json` (not its weights — no multi-GB
  download) and analytically estimates its real parameter count from the
  architecture's shape, then picks a device/dtype/policy and, for
  `OffloadPolicy`, the nominal budget to pass it. The param-count formula
  is validated to within 0.04% against `pythia-70m`'s real measured size
  (70,398,464 estimated vs. 70,426,624 real, confirmed directly against
  the loaded model). Confidence (`high`/`medium`/`low`) and warnings are
  explicitly calibrated against the only two real GPU data points this
  project has — the 600MB-fails / 1.2GB-works pair from the GPU
  validation above — never reported as higher confidence than one real
  measurement earns. CLI (`recommend --model <name>`), API
  (`GET /recommend`), and dashboard form all wired in.
  **Known gap, stated in every relevant recommendation:** the advisor can
  recommend `int8`/`int4` when that's what makes a model fit, but
  `BaselinePolicy`/`OffloadPolicy` don't implement quantized loading yet
  (no `bitsandbytes`/`load_in_8bit` wiring) — such a recommendation is
  explicitly flagged as advisory, not executable via `run_workload` as it
  stands. Implementing real quantized loading is the natural next step —
  it's also the other major lever (alongside offload) for the actual
  commercial pitch (cheaper hardware per model served).
  **Other not-yet-done:** no handling for architectures the analytical
  formula can't estimate (returns `param_count=0`, falls back to the
  safest CPU recommendation rather than guessing); the CPU-side viable-
  budget logic uses a flat 1.5x safety margin, not anything empirically
  tuned the way the GPU thresholds are (no CPU equivalent of the
  600MB/1.2GB data points exists yet).
  Tests: `tests/test_efficiency_advisor.py` (11 cases — formula accuracy
  against a real pinned architecture, CPU/GPU branch coverage, confidence
  calibration at and around both confirmed data points, the quantization-
  executability warning) plus `tests/test_efficiency_api.py`'s
  `test_recommend_endpoint`. 233 passing (was 221).
- [x] **Real quantized loading (`int8`/`int4` via bitsandbytes) — closes
  the gap the advisor entry above flagged** (same day).
  `WorkloadConfig.dtype` now flows into an actual `torch_dtype=`/
  `quantization_config=` argument in both `BaselinePolicy` and
  `OffloadPolicy` (`memory/policies.py`'s `_loading_kwargs_for_dtype`) —
  not advisory, real `BitsAndBytesConfig(load_in_8bit=True)` /
  `load_in_4bit=True`, the same mechanism any `transformers` user has.
  `dtype=None` (the default) preserves the exact old behavior (no kwargs
  added at all) for backward compatibility. Verified locally, end to end,
  on real CPU hardware (no GPU needed for this part): `pythia-70m` loads
  and generates correctly as real int8 and int4 quantized weights via
  `run_workload`.
  **Real bitsandbytes constraint, surfaced honestly rather than hidden:**
  4-bit quantization cannot combine with device-map offload (only 8-bit
  has the `llm_int8_enable_fp32_cpu_offload` escape hatch) —
  `recommend()` now always picks `int8`, never `int4`, when it needs to
  recommend the offload policy, and `OffloadPolicy` itself raises a clear
  `UnsupportedDtypeCombination` (caught the same way `run_workload`
  already catches `ImportError`) if asked for int4+offload anyway, rather
  than failing confusingly deep inside `from_pretrained`. Verified: the
  rejection fires with the intended message, and real int8+offload
  succeeds at a large enough CPU budget.
  **Also fixes the dtype-wiring gap found during the real-GPU-package
  run** (`pythia-1.4b` loading fp16 only by checkpoint-storage
  coincidence, not because anything requested it) — `BaselinePolicy`/
  `OffloadPolicy` now actually honor an explicit `dtype`, closing that gap
  too, not just the quantization one.
  **New gap found while testing this, more fragile than first thought:**
  `int8` quantization combined with `OffloadPolicy` on CPU-only hardware
  behaves inconsistently across budgets. Probed `pythia-70m` at six CPU
  budgets: 100MB fails with accelerate's "whole model to disk" refusal
  (the same error unquantized offload gives below its own viable floor);
  110MB and 120MB fail with a *different* error —
  `RuntimeError: Cannot access accelerator device when none is
  available` — a CUDA-shaped failure on a machine with no CUDA at all;
  130MB, 150MB, 200MB, 250MB all report success. The 110-120MB failure
  mode specifically suggests bitsandbytes' `llm_int8_enable_fp32_cpu_offload`
  escape hatch may internally assume a reachable CUDA accelerator even
  when only splitting between CPU and disk — plausibly a real quirk of a
  CUDA-oriented library used in a CPU-only configuration, not something
  this project introduced. The "successes" above could not be confirmed
  as genuine disk-split placement either way: `model.hf_device_map` isn't
  populated the same way for quantized models as it is for plain-dtype
  offload, so the usual placement evidence this project relies on
  elsewhere isn't available here. Properly characterizing this needs a
  real GPU, not more CPU-only guessing — flagged for the next GPU
  session, deliberately not resolved here.
  Tests: 8 new cases in `tests/test_efficiency_memory_policy.py`
  (`_loading_kwargs_for_dtype`/`_requires_device_map` behavior for every
  dtype, the int4+offload rejection, backward-compat of `dtype=None`)
  plus 2 updated in `tests/test_efficiency_advisor.py`
  (`test_recommend_picks_quantized_dtype_without_unsupported_warning`,
  `test_recommend_never_pairs_int4_with_offload`). `bitsandbytes` added
  to `requirements-training.txt`.
- [x] **Clarify confusing underlying errors instead of inventing a
  numeric budget floor** (same day). `OffloadPolicy`'s "no viable-budget
  floor check" gap, flagged repeatedly above, can't honestly be closed
  with a hard-coded minimum byte threshold — the real floor is
  device/model-dependent and this project only has two confirmed real
  data points loosely bounding it (600MB fails, 1.2GB works, for one
  model+GPU pair). A universal number would be exactly the kind of
  unearned confidence this project has been deliberately avoiding.
  Instead: `_clarify_error()` in `workloads/runner.py` recognizes three
  known-confusing failure patterns already hit for real during
  development and rewrites them into actionable messages that cite what
  was actually measured, while preserving the original error text:
  accelerate's "offload the whole model to the disk" refusal (explains
  the real cause and the fix: raise the budget); the CUDA-shaped
  "Cannot access accelerator device when none is available" error found
  testing int8+offload on CPU-only hardware (names the known quirk,
  points at this file's entry above instead of looking unrelated); CUDA
  OOM specifically under `OffloadPolicy` on a CUDA device (cites the two
  real confirmed data points, scoped so a baseline OOM doesn't get a
  misleading citation). Everything else passes through unchanged — this
  clarifies known patterns, it doesn't mask unknown ones. Verified
  against a real failure (the 110MB int8+offload CPU case) that the
  clarified message actually appears instead of the raw error.
  Tests: 6 new cases in `tests/test_efficiency_error_clarity.py`.
  248 passing (was 242).
- [x] **Budget sweep — real tradeoff curve instead of isolated two-point
  comparisons** (same day). `benchmarks/engine.py`'s `run_budget_sweep`
  runs the same workload once per memory budget (plus one unconstrained
  baseline), producing one `BenchmarkResult` per budget — each an
  independent real measurement, nothing interpolated between points.
  `results/report.py`'s `generate_sweep_report` labels rows by budget
  (`offload @ 100MB`, not just `offload` colliding across every budget
  the way `generate_report`'s column-per-policy-name layout would).
  Wired into `cli.py` (`sweep --memory-budget-mb-list 100,150,250`),
  `api/app.py` (`POST /sweep`), and a dashboard form.
  **Real example run** (`pythia-70m`, CPU, 3 budgets — full numbers in
  `writeup/compute-efficiency-budget-sweep-example.md`): throughput holds
  essentially flat (~33 tok/s) from 150MB to 250MB, matching baseline,
  then hits a real cliff at 100MB — **8.6x throughput collapse** (32.7 →
  3.8 tok/s) for only an **8.6% memory saving** (490MB → 448MB). This is
  the same "doesn't degrade gracefully, falls off a cliff" shape the
  bigger GPU result (1.4B params on a T4) showed, now demonstrated with
  three real points on one curve instead of two isolated numbers from
  different sessions.
  **Honest scope:** sweeping *model sizes* automatically is still not
  built — each model is its own multi-GB download with its own real
  cost, left as an explicit per-model decision rather than something
  this project downloads on your behalf. One run per budget point (no
  repeated trials for variance) — good enough to show the cliff shape is
  real, not a statistically rigorous curve.
  Tests: 5 new cases in `tests/test_efficiency_benchmarks_engine.py`
  (baseline inclusion, budget ordering, headroom-fraction passthrough,
  correctness-divergence check still firing across a sweep), 6 new in
  `tests/test_efficiency_results.py` (sweep report row labeling/ordering/
  edge cases), 2 new in `tests/test_efficiency_api.py` (`/sweep`
  endpoint, with and without baseline). 260 passing (was 248).
- [x] **Dtype sweep — measures quantization's real cost/benefit, which
  the "real quantized loading" entry above confirmed works but never
  benchmarked** (same day). `benchmarks/engine.py`'s `run_dtype_sweep`
  runs `BaselinePolicy` once per dtype; deliberately does *not* reuse
  `run_suite`'s output-correctness check (divergent text across dtypes is
  expected — quantization is lossy by design — not a bug the way policy
  divergence would be). `results/report.py`'s `generate_dtype_sweep_report`
  labels rows by dtype and reports the generated text per dtype as a
  factual note, never framed as a warning. Wired into `cli.py`
  (`dtype-sweep --dtypes fp32,fp16,int8,int4`), `api/app.py`
  (`POST /dtype-sweep`), and a dashboard form.
  **Real result** (`pythia-70m`, CPU — full numbers in
  `writeup/compute-efficiency-dtype-sweep-example.md`): peak memory drops
  monotonically and genuinely with precision (804MB fp32 → 589MB int4, a
  real 27% reduction) — the win quantization is supposed to deliver, and
  it's real here. **But throughput does not drop monotonically**: int8 is
  **2.6x slower than fp32** (6.03 vs. 15.45 tok/s), worse than both fp32
  and fp16, with int4 landing in between. Hypothesis, not yet confirmed:
  bitsandbytes' CPU kernels aren't necessarily as optimized as native
  PyTorch fp32/fp16 ops — the GPU story (where tensor cores typically make
  int8 faster, not just smaller) may well be different, but this project
  hasn't measured that yet. "Quantize for a speed win" turned out to be
  conditional on hardware, not universal — worth knowing before claiming
  it, which is exactly why this got measured instead of assumed.
  Also fixed in passing: `_loading_kwargs_for_dtype` used `torch_dtype=`,
  which `transformers` (5.16.1, the version this was developed against)
  flags as deprecated in favor of `dtype=` — switched to the current
  kwarg, confirmed no deprecation warning fires anymore.
  **Honest gaps:** one small model, one CPU machine, one run per dtype
  (no repeated trials); no automated output-quality metric (perplexity,
  task accuracy) to quantify how much int4's visibly-more-different
  output actually degrades quality beyond eyeballing it; the GPU-side
  version of this sweep (does int8 actually deliver its expected speed
  win there) is a natural next step, not yet run.
  Tests: 3 new in `tests/test_efficiency_benchmarks_engine.py`, 6 new in
  `tests/test_efficiency_results.py`, 1 new in `tests/test_efficiency_api.py`.
  270 passing (was 260).
- [x] **Feed the dtype sweep's finding back into the advisor** (same day).
  Before this, `advisor/recommend.py`'s `CPU_DTYPE_CANDIDATES` was just
  `["fp32", "fp16"]` — the CPU branch never recommended quantization at
  all, and separately carried no awareness of the dtype-sweep result above
  (that int8 measured *slower* than fp32 on CPU, not faster). Fixed both:
  `CPU_DTYPE_CANDIDATES` now includes `int8`/`int4` as fallback options
  when `fp32`/`fp16` don't fit in available RAM, and whenever a CPU
  recommendation lands on a quantized dtype it carries
  `CPU_QUANTIZED_DTYPE_WARNING`, citing the exact measured number (int8
  2.6x slower, 6.03 vs 15.45 tok/s) — so quantization is only ever reached
  for *memory*, never silently implied to also be faster, and confidence
  drops to `low` for that case to reflect it's a real tradeoff, not a
  clean win. This is the same "outcomes feed back into the decision
  layer" pattern the original TRON-II work used (see
  [[tron-gap-bridging]] in project memory) — a layer's job isn't done
  once it ships, it should keep learning from what gets measured under it.
  Tests: 3 new in `tests/test_efficiency_advisor.py` (CPU falls back to
  quantized when fp32/fp16 don't fit, the warning is attached with the
  real measured number, non-quantized recommendations carry no such
  warning). 273 passing (was 270).
- [x] **Matrix sweep (dtype x budget) — found a real segfault, fixed it
  by containment** (same day). `run_matrix_sweep` crosses both sweep axes
  for `OffloadPolicy` in one pass, built specifically to properly
  characterize the int8+offload CPU quirk above instead of probing one
  budget at a time by hand. It found something more serious: a **real,
  reproducible segfault** in `OffloadPolicy` itself, confirmed twice
  independently (`pythia-70m`, CPU, 130MB budget, exit code 139 both
  times) — full story in
  `writeup/compute-efficiency-matrix-sweep-crash.md`. A segfault happens
  below the Python interpreter and categorically cannot be caught by
  `run_workload`'s `except Exception`; before this was found, hitting it
  during a sweep would silently kill the whole process and lose every
  result already collected, not just fail one cell.
  **Fixed by containment, not a cure** (the crash itself is not root-
  caused or explained): `tron_efficiency/workloads/isolated_runner.py`
  runs each config in a `multiprocessing` (`spawn`) subprocess; a crash
  shows up as a nonzero exit code the parent detects and reports as a
  normal failed `RunOutcome`, so the sweep continues instead of dying. A
  hang is bounded by a timeout (default 600s) instead of blocking
  forever. Wired in as `--isolated`/`--no-isolated` on all three sweep
  commands (on by default; off trades the safety for speed, since
  isolation means paying a full Python/torch import cost per run).
  **Honest complication:** re-running the identical crashing scenario
  *through* isolation did not crash either time — this does not mean the
  bug is fixed; it was independently reproduced twice outside isolation,
  and the non-crash under isolation is equally explainable by
  non-determinism or by `spawn`'s cleaner per-process state incidentally
  avoiding the trigger. What *is* proven deterministically, independent
  of whether the real crash reproduces on any given run: the containment
  mechanism itself. `tests/test_efficiency_isolated_runner.py` verifies
  crash/timeout/success handling against small functions that
  crash/hang/succeed on purpose (`os._exit(1)`, `time.sleep()` past a
  timeout, a normal return), not by hoping the flaky real trigger fires
  on schedule.
  **Not yet done:** the segfault itself remains un-root-caused (likely
  somewhere in accelerate's disk-offload/safetensors mmap path, not
  confirmed); unknown whether it's Windows-specific, CPU-specific, or a
  broader issue — not tested on Linux or GPU; isolation is only wired
  into the three sweep commands, not the single-run `run`/`compare`
  commands, which still crash uninsulated same as before.
  Tests: 3 new in `tests/test_efficiency_benchmarks_engine.py`
  (dtype x budget coverage, real failures shown not hidden, budget
  ordering), 3 new in `tests/test_efficiency_results.py` (matrix report
  grid/failures/empty), 1 new in `tests/test_efficiency_api.py`
  (`/matrix-sweep` endpoint), 6 new in
  `tests/test_efficiency_isolated_runner.py` (the crash-containment
  logic itself). 286 passing (was 273; one unrelated pre-existing flaky
  test in `test_lora_over_wire.py` observed once, confirmed to pass
  standalone and on a clean re-run of the full suite — not caused by this
  work).

- [x] **`tron_router/` — the routing layer, the first thing connecting
  single-node efficiency to the distributed pool** (new branch,
  `feat/compute-routing-layer`). `decide_placement(job)` picks `local`
  (the `tron_efficiency` advisor says it fits without offload), `pooled`
  (a real live `queue_server.py` instance is reachable with fresh-
  heartbeat workers — routes into the existing `tron/spine/matcher.py`
  job path, doesn't reimplement its placement logic), or `dedicated`
  (nothing else is a safe answer — a flag for real infrastructure this
  project doesn't provision, not an API call to a cloud provider). Same
  confidence/rationale/warnings discipline as the memory advisor.
  Full real, live verification (not just unit tests) in
  `writeup/compute-routing-layer.md`: started a real `queue_server.py`,
  confirmed unreachable-pool, empty-pool, and one-real-registered-worker
  behavior, confirmed a real small model short-circuits straight to
  `local` without ever querying the pool. `tron_efficiency` and `tron`
  remain mutually independent — this package imports from both, neither
  is modified to depend on the other.
  **Honest scope (updated 2026-10-28):** the "no real external fleet"
  gap below this item described is now closed for the pooling path
  specifically — see "Testing on a real external fleet" in
  `writeup/compute-routing-layer.md`: two real Linode nodes in separate
  data centers (Newark, Fremont), a real master and a real worker, a
  real job submitted from a third machine and executed for real. That
  test found and fixed two real bugs (a too-tight pool-reachability
  timeout, and a `job_id` key bug that silently broke every real
  job's completion report) that no same-machine or mocked test had
  ever caught. It also found a real, unfixed constraint
  (cross-Python-version cloudpickle closures don't deserialize) and an
  unresolved anomaly in the dead-worker-on-real-infra path — both
  documented there, not swept under "future work." The pool-health
  signal now does use real measured bandwidth/latency (see
  `tron/spine/topology.py`'s `/topology` endpoint, wired into
  `query_pool_status` below).
  Tests: 7 new in `tests/test_router_decision.py`, all via dependency
  injection (fake hardware, fake/injected pool status) — no network calls
  in the test suite itself, only in the separate manual live-verification
  session. 293 passing (was 286).

- [x] **`tron_router/handoff.py` — actually executing a `pooled`
  decision, not just deciding it.** `decide_placement` only ever
  recommended; `submit_to_pool(job, decision, func, ...)` submits a real
  cloudpickle-serialized `(func, args, kwargs)` to the live master's
  `/submit` — the exact same path `@tron.remote` already uses
  (`tron/serializer.py`, `tron/magic_future.py`) — and returns a
  `MagicFuture` so the caller reads the real result back once a worker
  executes it. Raises `HandoffError` if handed a non-`pooled` decision,
  rather than silently re-deciding or falling back.
  **Real bug found and fixed while building this, not before:**
  `worker.py`'s `execute_job` was discarding every submitted job's
  `function` payload entirely and returning a fake echoed `{"status":
  "ok", "message": prompt}` instead of running it. Since `/submit`
  rejects any job *without* a function payload, this meant **nothing**
  ever submitted through `@tron.remote` or `tron_router` had actually
  executed anywhere in this codebase before now — the "remote execution"
  path looked complete (real job IDs, real status polling, a real
  `MagicFuture.get()`) but the function itself was silently dropped on
  the worker side. Fixed: `execute_job` now deserializes
  `job["function"]` via `tron.serializer.deserialize` and calls it for
  real, falling back to the old echo behavior only if no function
  payload is present (defensive — in practice every queued job has one).
  Verified end to end for real in `tests/test_router_handoff.py`: a real
  `uvicorn`-served `queue_server.py` in a background thread (not
  FastAPI's `TestClient` — `submit_to_pool` and `worker.py` both speak
  real HTTP over a real socket), a real worker registration, a real
  `/submit` → `/next_job` → execute → `/complete` → `/status` round trip
  for both a successful function (`_add(3, 4) == 7`, deserialized and
  actually computed, not echoed) and a deliberately-failing one
  (surfaces as a real `{"status": "error", ...}` job result).
  **Honest scope:** this closes the "no automated test exercises the
  actual hand-off" gap the previous entry named, for the submission and
  execution mechanics specifically. It does not change `dedicated`'s
  scope (still a flag, not a provisioning call). **(The "no retry/
  reliability handling for a dropped worker" claim below turned out to
  be wrong — see the next entry.)**
  Tests: 3 new in `tests/test_router_handoff.py`. 296 passing (was 293).

- [x] **The pool-health signal now uses real measured network data, not
  just worker count/memory** — closing the other half of the gap the
  routing-layer entry above named. `queue_server.py` gets a new
  `GET /topology` endpoint exposing the real per-worker latency/
  bandwidth `tron/spine/topology.py` already tracked internally for the
  matcher's own placement scoring, but never exposed to an external
  caller. `tron_router.decision.query_pool_status` reads it (best-effort
  — its absence doesn't make the pool unreachable, since `/workers`
  already answered that) and `PoolStatus` carries the real per-worker
  `measured_links`. `decide_placement`'s `pooled` rationale now cites the
  real averaged latency/bandwidth across alive workers that have been
  measured, and adds an honest warning instead when none have (the
  matcher would be placing blind to real network cost) or when
  `/topology` itself wasn't reachable. No invented thresholds — this
  surfaces the real numbers and their absence, it doesn't yet use them
  to change which target gets picked (that would need calibration data
  this project doesn't have).
  Tests: 1 new in `tests/test_queue_server_topology.py` (the real
  endpoint), 2 new in `tests/test_router_topology.py` (a real live
  `uvicorn` server, proving `query_pool_status` actually reads real
  measured data over real HTTP — not a mock), 3 new in
  `tests/test_router_decision.py` (pure unit tests of the rationale/
  warning logic via injected `measured_links`). 302 passing (was 296).

- [x] **A repeated claim in this document turned out to be wrong, and
  was checked for real instead of just restated.** Multiple earlier
  entries said "no retry/reliability handling if a pooled worker drops
  mid-job — a pooled job with no worker to finish it just never
  completes." That was never actually tested; it turns out
  `queue_server.py` already had a real mechanism for exactly this
  (`_watchdog_loop`, using the spine's content-addressed event log —
  `tron/spine/log.py`'s `recover_orphaned_tasks` — to detect a worker
  whose heartbeat went stale while it held a job, and requeue that job
  for another worker to pick up), but nothing had ever driven it
  end-to-end through the actual submission path this project uses
  (`tron_router.handoff.submit_to_pool` → `@tron.remote`'s same
  `/submit`/`/next_job`/`/complete` mechanics). `tests/test_pool_reliability.py`
  does, for real: submits a real function, has a real registered worker
  claim it via `/next_job` and then simply go silent (no heartbeat, no
  `/complete` — not simulated, an actual dead worker), waits for the
  real watchdog thread to detect the staleness and requeue the job,
  then has a second real worker pick up the *same* `job_id`, actually
  run the real deserialized function, and complete it — with the
  original caller's `MagicFuture` from the first submission still
  resolving to the correct real result (`42`, from `_multiply(6, 7)`,
  surviving the requeue intact). This passed on the first real run.
  **What this does and does not prove:** it proves the requeue mechanism
  works for one dead worker, one job, in this test's conditions. It does
  *not* prove anything about a worker that's hung-but-still-heartbeating
  (the watchdog only catches a stale heartbeat, not a worker that's
  alive but stuck), or anything at real-fleet scale with real untrusted
  machines — ROADMAP's "no real second physical host" gap is unchanged.
  Lesson for future sessions, stated honestly: a limitation written down
  once and repeated in later entries without re-checking can be stale —
  worth a real test before restating it again.
  Tests: 1 new in `tests/test_pool_reliability.py`. 303 passing (was 302).

- [x] **The retry-count cap the previous entry flagged as missing
  (no fix at the time) — fixed.** A job whose every assigned worker died
  in turn would requeue forever; `_watchdog_loop` now tracks a real
  `requeue_count` on the job itself (added to `/submit`'s job dict,
  defaults to 0) and, once a job exceeds `MAX_JOB_REQUEUE_ATTEMPTS`
  (env `TRON_MAX_JOB_REQUEUE_ATTEMPTS`, default 3) dead-worker requeues,
  gives up: marks it `completed` with a real
  `{"status": "error", "error": "gave up after N requeue(s) -- ..."}`
  result (same shape a failing submitted function already produces, not
  a new status value) instead of silently requeuing it again. Emits a
  real `"failed"` spine event so `recover_orphaned_tasks` correctly
  stops returning it.
  Verified for real in a new test in `tests/test_pool_reliability.py`:
  `MAX_JOB_REQUEUE_ATTEMPTS` set to 2, three real doomed workers in a
  row each claim the same job and die, and the job is confirmed to stop
  requeuing after the second real requeue and resolve to a real error
  result on the third — not inferred from logs, read directly off
  `job_store`/`job_queue` state.
  Tests: 1 new in `tests/test_pool_reliability.py`. 304 passing (was 303).

- [x] **Closed the "no real second physical host" gap for the pooling
  path — the first time this project has ever run a real master and a
  real worker on genuinely separate machines.** Two real Linode Nanode
  1GB instances ($0.0075/hr each, ~cents for the session, torn down
  immediately after) in separate data centers (Newark, Fremont). Real
  measured network cost between them (136ms latency, ~15Mbps), a real
  `pooled` decision, real job execution on the Fremont node from a
  submission made on a third machine, real result back in 2.25s.
  That one real test immediately found and fixed two real bugs no
  same-machine or mocked test had ever caught:
  (1) `query_pool_status`'s hardcoded 2.0s timeout was too tight
  against real WAN latency and intermittently misreported a healthy
  pool as unreachable (fixed: 5.0s default + 1 retry);
  (2) `worker.py`'s real polling loop read the wrong dict key
  (`job.get("job_id")` — no job has ever had that key, only `"id"`)
  when reporting completion, so every job ever run through the actual
  loop (not the test helper, which used the correct key directly and
  masked this completely) reported to `/complete/None` and the
  submitter's `MagicFuture` waited forever for an already-computed,
  silently-discarded result.
  **Also found, not fixed:** cross-Python-version cloudpickle closures
  don't deserialize (`SystemError: error return without exception
  set` submitting from 3.11 to a 3.12 worker) — a real constraint on
  heterogeneous real fleets, not a bug with an obvious fix.
  **Also found, not root-caused:** re-running the dead-worker-requeue
  test across these same two real nodes (one real worker killed over
  SSH mid-job) showed the watchdog correctly detecting the real dead
  worker and the system not hanging, but two separate anomalies in the
  actual job result (an instant "completion" of a job whose own logic
  should have taken 25 real seconds; a `TypeError: 'module' object
  does not support item assignment` on a second different
  `__main__`-sourced closure deserialized by the same long-lived
  worker process) — flagged honestly as open, not claimed as proven at
  the same confidence as the pooling path.
  **Added a first real execution guardrail**, closing the most acute
  part of the "arbitrary remote code, no sandbox" gap: `worker.py`'s
  `execute_job` now runs the deserialized function in a child process
  (via `multiprocessing`'s `"fork"` context) with a real wall-clock
  timeout (`TRON_JOB_TIMEOUT_SECONDS`, default 300s) and a real
  address-space cap (`TRON_JOB_MEMORY_LIMIT_MB` via `RLIMIT_AS`,
  default 2048MB) — verified for real on a Linode Linux node (a job
  that hangs forever, a job that allocates past the limit, both killed
  and reported as real errors instead of wedging the worker or OOMing
  the host). This is a first layer, not a sandbox: no seccomp, no
  container, no restricted filesystem/network access. Real multi-tenant
  isolation is still open.
  Full detail, including the honest "is this ready for AI companies to
  use" assessment, in writeup/compute-routing-layer.md's "Testing on a
  real external fleet" section.
  Tests: 1 new in `tests/test_worker_job_guardrail.py` (skips on
  platforms without a `fork` start method — proven on real Linux
  hardware separately, not just locally). 304 passing locally (2 skip
  on this Windows dev machine).

- [x] **New, separate initiative: `tron_costtrace/` — request-level
  cost/outcome recording for live LLM API traffic** (branch
  `feat/cost-trace-recorder`). Preceded by a strategic audit mapping
  TRON's existing capabilities against the broader "AI compute
  efficiency" opportunity: the spine/matcher/pooling work and
  `tron_efficiency`'s advisor are real and tested, but they measure
  TRON's own local inference/training workloads, not what the
  project's actual target customer (AI application/agent companies)
  spends money on — hosted LLM API calls. This is the smallest concrete
  step into that gap: a `trace()` context manager a caller wraps around
  an existing OpenAI- or Anthropic-shaped SDK call, recording model,
  token usage, latency, retries, and success/failure to a local JSONL
  log (no network egress — this traces a caller's own, possibly
  sensitive, usage). `tron_costtrace/report.py` computes **cost per
  successful task** (not cost per call or per token) per task tag,
  explicitly surfacing failed-call cost as overhead and warning when a
  model's cost is unknown (missing from the pinned pricing table) or
  when retries occurred inside a single traced call (only the final
  attempt's usage is captured, so known cost is a floor, not exact, in
  that case) — the same "state what wasn't measured" discipline
  `tron_efficiency`'s reports use, reused in shape, not in code (the
  workload here is live API traffic, not local model loading, so
  nothing from that package's model-loading internals applies).
  Deliberately does no routing or model-switching yet — pure
  observation, meant to produce one real cost-per-successful-task
  finding on real or representative traffic before any automatic
  optimization gets built on top of it. 22 new tests
  (`tests/test_costtrace_pricing.py`, `_store.py`, `_tracer.py`,
  `_report.py`), 326 passing (was 304), full suite green.
  **Honest gaps:** the pinned pricing table is a handful of common
  OpenAI/Anthropic models snapshotted by hand, not a live price feed,
  and will drift stale; no real customer or design-partner traffic has
  been run through it yet — the next step is getting one real report
  from real usage, not building a second feature.

- [x] **Memory-aware placement — connecting the matcher's measured-network
  awareness to the advisor's memory-footprint estimation for the first
  time** (branch `feat/memory-aware-placement`). Preceded by a second
  strategic audit, this time targeting infra operators/neoclouds rather
  than the cost-trace work's app-layer customer: researched the current
  landscape (vLLM/SGLang/LMCache solve single-node KV-cache memory well;
  RunPod/Modal solve serverless cold-starts well; but Ray's own docs state
  it doesn't consider memory usage when scheduling by default, and
  SkyPilot's memory-aware scheduling is per-pool, not cross-cloud) and
  concluded the real, confirmed gap is cross-node memory-aware placement —
  which this project already had both missing halves of, never wired
  together. Changes, reusing existing patterns rather than inventing new
  ones:
  - `worker.py`'s `measure_free_memory_gb` reports real free GPU VRAM
    (`nvidia-smi`) or system RAM (`psutil`, optional) every heartbeat —
    same "real measurement, not a hard-coded constant" rule as
    `bandwidth_probe`.
  - `tron/spine/topology.py` gains `record_memory`/`.memory()` — per-node
    (not per-link), same EWMA + age-out machinery as latency/bandwidth.
  - `tron/spine/matcher.py`'s new `memory_fits` is a **hard feasibility
    filter**, not a score penalty — a job declaring `required_memory_gb`
    is excluded from a worker whose registered capacity or live free
    memory can't fit it, same pattern as the existing GPU-mismatch check.
    Wired into `score_pair` (periodic match cycle) AND
    `tron_runtime/global_brain.py`'s `decide()` (per-worker `/next_job`
    fallback) — deliberately in both, unlike the outcome-quality term,
    because memory fit is job-specific and therefore *can* change which
    job a fixed worker is handed, the exact property that term's own
    docstring says it lacks.
  - `tron_router/decision.py`'s `estimate_required_memory_gb` reuses the
    advisor's existing `config.json`-only size estimator to compute a
    pooled job's memory requirement automatically; `PlacementDecision`
    carries it, and `tron_router/handoff.submit_to_pool` forwards it to
    the real `/submit` payload so it reaches the matcher, not just the
    decision object.
  - `queue_server.py`: `/submit` accepts `required_memory_gb` (distinct
    from the pre-existing `memory_gb`/`min_memory_gb`, which is a soft
    scheduling *weight*, not a correctness constraint); `/heartbeat`
    records a worker's reported `free_memory_gb`; `/topology` reports it
    per worker alongside latency/bandwidth.
  37 new tests (`test_topology.py`, `test_matcher.py`, `test_global_brain.py`,
  `test_queue_server_topology.py`, `test_worker_memory_probe.py`,
  `test_router_decision.py`, `test_router_handoff.py` — the last two
  including real live-uvicorn-server tests, not mocks), 363 passing (was
  326), full suite green.
  **Honest gaps:** the memory requirement is only as good as the
  advisor's analytical parameter-count estimate (±5-10% for common
  architectures, per `model_info.py`'s own docstring) — not validated
  against a real multi-node OOM-vs-fits experiment the way the Linode
  pooling work validated cross-node network placement; `tron/gpu/`'s
  simulated vRAM *aggregation* (pooling memory across nodes, as opposed
  to just checking fit on one node) remains an explicitly-labeled
  simulation, untouched by this work and not attempted here.

- [x] **Benchmark harness — closes the "asserted but never measured" gap
  the memory-aware-placement entry above left open** (branch
  `feat/memory-placement-benchmark`). The strategic brief that motivated
  the infra pivot was explicit that a vertical slice needs a real
  benchmark against a baseline before claiming a win; that step had been
  skipped. `tron/spine/matcher.py`'s `score_pair`/`match_jobs_to_workers`
  gain a `memory_aware: bool = True` parameter — `memory_aware=False`
  reproduces the function's exact pre-`memory_fits` behavior, so a
  benchmark can A/B test against the real prior code path instead of a
  hand-reimplemented stand-in that could silently drift from what
  actually shipped. `benchmarks/memory_aware_placement.py` runs both
  modes over an identical synthetic job batch and heterogeneous worker
  pool and reports:
  - **Would-OOM rate** (ground truth computed independently of either
    scorer: did an assignment exceed the worker's registered capacity).
    Real measured result across several seeds/pool shapes: the
    memory-blind baseline placed 28.6%-85.7% of its assignments onto a
    worker that couldn't actually hold the job; the memory-aware matcher
    produced **zero** such placements every run, by construction.
  - **Scheduling overhead**, measured by wall-clock timing the real
    `match_jobs_to_workers` call over repeated trials, reported honestly:
    the measured delta was smaller than run-to-run noise at this sample
    size, so this is reported as "not distinguishable from zero
    overhead," not as a false-precision millisecond figure. (The hard
    filter short-circuits the rest of a pair's score for an infeasible
    pair, which is likely why it isn't a clear net cost despite doing
    extra work — a hypothesis stated as such, not re-verified further
    here.)
  - **Estimate accuracy** — re-derives the advisor's real param-count
    formula against EleutherAI/pythia-70m's real architecture fields live
    in the benchmark run (0.040% error against the real measured count),
    rather than quoting a number from a prior session's notes.
  7 new tests (`tests/test_benchmark_memory_aware_placement.py`) plus 3 in
  `tests/test_matcher.py` for the new toggle, 381 passing (was 363; one
  pre-existing unrelated flaky test in `test_costtrace_tracer.py`
  observed once, confirmed to pass standalone — a `time.sleep`-based
  timing assertion, not caused by this work).
  **Honest scope, stated in the benchmark's own output:** synthetic — no
  real GPU, no real OOM was triggered, and no external scheduler
  (Ray/SkyPilot/RunPod) was run side by side for a head-to-head
  comparison. This proves the scheduling logic itself prevents an
  impossible placement at a measured (not assumed) overhead; a real
  multi-node OOM-vs-fits experiment across genuinely separate machines —
  the kind already done for network placement in the Linode pooling
  work — is the natural next step, not yet done.

- [x] **Fixed a real, previously-misdiagnosed CI flake: `worker.py`
  forking after test threads start** (merged
  `fix/worker-fork-after-threads-deadlock`, #5). PRs #3 and #4 both had
  to merge with an admin override because `test_pool_reliability.py`
  and `test_router_handoff.py` intermittently failed in CI with
  `TimeoutError: job exceeded TRON_JOB_TIMEOUT_SECONDS=300.0s` — logged
  before this as generic flakiness. Root cause, found by actually
  reading the failure instead of re-running and hoping: both tests
  start a real uvicorn server thread (and, in the pool-reliability
  case, the watchdog thread) in-process, then call `worker.execute_job`
  directly in that same process. `execute_job`'s real subprocess-
  isolation guardrail (added during the Linode validation work above)
  forks via `multiprocessing.get_context("fork")` on Linux — and
  forking a multi-threaded process is unsafe: a lock another thread
  held at fork time can be inherited in a stuck state, hanging the
  forked child until the real 300s timeout kills it. Not random
  flakiness — a deterministic hazard with a narrow, thread-scheduling-
  dependent window, which is why it never reproduced on this Windows
  dev machine (no fork start method at all) and only showed up on CI
  intermittently.
  **Fix:** force `worker._MP_CONTEXT = None` in both tests' worker-setup
  helpers — the same in-process fallback `worker.py` already uses on
  platforms with no fork start method. Test-harness-only: no real
  deployed worker is multi-threaded before it forks a job, so
  production behavior is unaffected, and the subprocess guardrail
  feature itself keeps its own dedicated, thread-free coverage in
  `test_worker_job_guardrail.py`.
  **Considered and rejected:** switching to `"forkserver"` globally —
  it avoids the same hazard, but ships the target callable to its
  helper process over a pipe using stdlib pickle, the same limitation
  `"spawn"` has and the exact reason this project uses `"fork"` in the
  first place (a cloudpickle-deserialized closure often can't be
  re-pickled by stdlib pickle). That would have reintroduced the bug
  `execute_job`'s own docstring already explains `"fork"` exists to
  avoid.
  **Real result:** PR #5's own CI run was the first in this project's
  recent history to go fully green without an admin override — 377
  passed, 3 skipped, 0 failed, including both previously-flaky files
  and the test that had been intermittently flaky in an unrelated way
  (`test_costtrace_tracer.py::test_latency_is_measured`).

- [x] **Closed a real gap in `@tron.remote` itself — the flagship
  entrypoint, never tested before this, didn't actually enforce the one
  resource hint developers would give it.** Direction set by the user:
  stop treating this project as "a GPU cost optimizer" and push toward
  letting a developer just express what they need and have the system
  honor it, rather than silently ignoring it. Auditing `tron/remote.py`
  against that bar surfaced a concrete miss: `@remote(memory_gb=64)`
  set `queue_server.py`'s `min_memory_gb` field, which that file's own
  code comment already calls "a soft scheduling weight, not a
  correctness constraint" — it never reaches `tron/spine/matcher.py`'s
  `memory_fits` hard filter, the real mechanism this project built and
  benchmarked above specifically to stop a job from being placed where
  it can't fit. That hard filter was only ever reachable through
  `tron_router`'s model-name-based estimate (`decide_placement`) — a
  path `@remote` structurally can't take, since it wraps arbitrary
  Python functions with no model name. A developer telling TRON's own
  flagship decorator "this needs 64GB" got no actual guarantee of that.
  **Fix:** `tron/remote.py` now also forwards a caller's `memory_gb`
  hint as `required_memory_gb` in the `/submit` payload — the existing
  hard filter picks it up with no change to `queue_server.py` or the
  matcher needed. `min_memory_gb`'s existing soft-weight behavior is
  untouched (both fields are set now, not one replacing the other).
  4 new tests in `tests/test_remote_decorator.py` — this decorator's
  first test coverage of any kind — confirming the hint reaches the
  payload from both decorator-time and call-time, that omitting it
  changes nothing (zero-unless-known), and that `local_only` still
  never touches the network.
  **Honest scope:** this closes the memory-feasibility half of "a
  developer shouldn't have to think about this." It does not make
  `@remote` consult `tron_router.decide_placement` for a real local-
  vs-pooled-vs-dedicated decision (today it still always tries local
  first by default, regardless of whether the pool would be cheaper or
  the job even fits) — `decide_placement` is inherently model-name-
  shaped and can't reason about an arbitrary function's resource needs
  the way it does for a named HF model. Making `@remote` itself
  pool-aware for arbitrary functions, and surfacing real cost/economics
  back to the caller, is the natural next step toward "express intent,
  not placement" — not done here.

- [x] **Closed the other half of the same gap: `@remote`'s local
  attempt never checked whether this machine could actually satisfy a
  declared `gpu`/`memory_gb` hint before running.** Found while auditing
  `tron/remote.py` further against "developer expresses what they
  need." The prior fix made a hint real for the *remote* path
  (`required_memory_gb`); the *local* path still had the identical
  problem in miniature: `@remote(gpu=True)` on a machine with no GPU
  would still just call the function locally and "succeed" (whatever
  that means for code that assumed a GPU would be present), silently
  ignoring the one thing the caller declared, unless the function
  happened to crash on its own.
  **Fix:** `tron/remote.py`'s `_local_hardware_can_satisfy` checks a
  declared `gpu`/`memory_gb` hint against this process's real detected
  hardware (`tron_efficiency.hardware.detect.detect_hardware` — reusing
  the advisor's existing real probe, not a second one) before the
  default local attempt. When it's provably infeasible (no GPU
  detected, or the hint exceeds this machine's reported memory), the
  decorator skips straight to the remote/pool path instead of running
  on hardware that can't honor what was asked, and prints a one-line
  `[TRON] Skipping local execution for ...` explaining why. An explicit
  `local_only=True` is left untouched — that's the caller overriding
  this decision on purpose, so it still always tries, and still raises
  clearly on a real failure, same as before.
  7 new tests in `tests/test_remote_decorator.py` (now 11 total for a
  decorator that had zero coverage two commits ago): the gate function
  in isolation (gpu-present/absent, memory within/beyond capacity), and
  two end-to-end decorator cases proving a real `gpu=True` mismatch
  skips local and falls through to remote, while a satisfiable hint
  still runs locally exactly as before.
  **Honest scope:** this is a hardware-presence/capacity check, not a
  real resource reservation or sandboxing — it can't catch a job that
  fits by this estimate but still fails for an unrelated reason (disk
  space, a missing driver version, contention from another process
  using the same GPU). It also doesn't yet make the remote/pool path
  itself smarter about *which* target to pick when local is skipped —
  `@remote` still just submits to whatever single master
  `config.ensure_server()` resolves, with no real local-vs-pooled-vs-
  dedicated economics decision. That's still the next real step.

- [x] **Found and fixed a real, previously-unnoticed ordering gap in
  `queue_server.py`'s `_watchdog_loop`, surfaced by a genuine
  intermittent CI failure (not a hypothetical).** PR #8's own CI run
  failed `test_pool_reliability.py::test_a_dead_workers_job_is_requeued_and_finished_by_another_real_worker`
  with `AssertionError: assert 'busy' == 'offline'` — a test unrelated
  to that PR's actual diff. Reading `_watchdog_loop` instead of assuming
  a timing-margin flake found the real cause: for each dead worker, it
  requeued every one of that worker's orphaned jobs *first*, and only
  afterward, in a separate lock section, marked the worker `"offline"`.
  `recover_orphaned_tasks` reads the event log's own task state, not
  `workers[name]["status"]`, so this order was never load-bearing for
  correctness — it just left a real window where a job was already
  observably back in the queue while the worker it came from still read
  `"busy"`, wide enough to show up on a slower/busier CI runner.
  **Fix:** mark the worker offline *before* processing its orphaned
  jobs, not after — a one-block reorder, no new logic. Strengthened
  `test_pool_reliability.py` to actually prove the ordering guarantee
  (reads the worker's status under the same lock acquisition as the
  queue check, not a separate one afterward) instead of just happening
  to usually pass. Full suite: 388 passed, 5 skipped, 0 failed.
  **Pattern worth naming:** this is the third CI failure this session
  chased to a real, specific root cause instead of accepting as generic
  flakiness (after the fork-after-threads deadlock and the `@remote`
  gaps) — each time the "flake" turned out to be a real bug with a
  narrow, load-dependent window, not noise. Worth treating any future
  intermittent failure the same way before reaching for a longer
  timeout or an admin override as the fix.

- [x] **(2026-12-03) Found and fixed a real, significant reliability bug
  — not in a test, in an actual live pilot-demo run.** Set up 3 real
  machines on 3 continents (Newark, Singapore, Fremont, via Linode),
  pointed two of them at the live Render master as real registered
  workers, submitted a real 45-second job, and killed one worker
  mid-job on purpose to film the recovery. It recovered — but the
  surviving worker's job then got marked dead and requeued *again*,
  producing a duplicate re-execution, even though that worker was
  completely healthy and finished the job correctly a few seconds
  later. Root cause, found by reading `worker.py`'s main loop while
  this was happening live: it only ever called `heartbeat()` in its
  *idle* branch. `queue_server.py`'s watchdog (`HEARTBEAT_TIMEOUT_SECONDS
  = 20.0`) marks a worker dead after 20s of silence — so **any job
  that takes longer than ~20 seconds was already getting its own
  perfectly healthy worker declared dead and its job stolen out from
  under it**, on every single run, for every job over that threshold.
  This had nothing to do with the dead-worker scenario being tested —
  it would have fired even with no kill at all.
  **Fix:** `worker.py`'s `_heartbeat_while_busy` runs a background
  thread that keeps heartbeating on a 5s interval for the duration of
  `execute_job`'s blocking subprocess wait, the same way the idle
  branch already did — a transient heartbeat failure doesn't kill the
  loop, since that's the one thing standing between a busy worker and
  a false-dead verdict. 3 new tests
  (`tests/test_worker_busy_heartbeat.py`); full suite 398 passing (was
  395). **How this was found is itself the point:** no mocked test, no
  same-machine simulation, had ever run a job past the 20-second mark
  through this actual polling loop before — it took a real job, on a
  real remote machine, over a real network, deliberately killed on
  camera, to surface a bug that would otherwise have quietly corrupted
  every demo, pilot, or production run involving a job longer than 20
  seconds.
- [x] **(2026-12-04) Real multi-tenant isolation, scoped deliberately:
  execution and result isolation, not every endpoint.** Until this,
  `queue_server.py` had exactly one tenant — any two customers sharing
  a deployment would have had their jobs matched to each other's
  workers and been able to read each other's job results by id.
  `TRON_TENANTS` (`"key1:acme,key2:other_co"`, same dashboard-set-secret
  pattern as `TRON_API_AUTH_TOKEN`) now gives each tenant its own API
  key that both authenticates and names its `tenant_id`; unset, every
  caller shares `DEFAULT_TENANT_ID`, the original single-tenant
  behavior, unchanged. `/submit` and `/register_worker` stamp the
  caller's real authenticated `tenant_id` onto every job and worker —
  never a client-supplied field. The actual guarantee is enforced in
  two places, both of which actually hand a job to a worker:
  `_run_match_cycle` (the periodic matcher) now groups jobs and idle
  workers by `tenant_id` *before* calling `tron/spine/matcher.py`'s
  `match_jobs_to_workers` — unchanged itself, called once per tenant
  group instead of once globally — and `/next_job`'s local fallback
  loop skips any job whose `tenant_id` doesn't match the polling
  worker's own, with a second defense-in-depth check on the
  periodic-matcher's output too (a mismatch there would mean the
  grouping above already failed, but a different tenant's code running
  on your worker is worth checking twice). `/status` and `/result` now
  require the same auth and return `"not_found"` — not a 403, so a
  wrong tenant can't even confirm a job id exists — for a job that
  belongs to someone else. `tron/remote.py`'s and
  `tron_router/handoff.py`'s status-polling `MagicFuture`s send the
  auth header now too, needed the moment `/status` stopped being
  unconditionally open. Tests: `tests/test_multi_tenancy.py` (8 cases —
  unconfigured behavior unchanged, wrong key is 401, registration/
  submission tag the right tenant, `/next_job`'s fallback path never
  crosses tenants, the periodic match cycle never crosses tenants,
  status/result are tenant-scoped, and a full two-tenant run end to
  end). Full suite: 406 passing (was 398).
  **Deliberately not done here, and this matters:** every *read/list*
  endpoint — `/workers`, `/running`, `/queue`, `/history`,
  `/active_jobs`, `/topology`, `/spine/events`, `/spine/task/{id}`, and
  the Grid itself (`/grid/`, which calls several of these) — is still
  completely process-wide. A tenant with valid credentials for their
  own jobs can still see every other tenant's worker names, queue
  contents, job history, and the full execution-spine event log via
  these routes today. This PR closes "can tenant A's code run on tenant
  B's machine or read tenant B's job result" — the two things that are
  actual code execution and data exposure — not "can tenant A see that
  tenant B exists and what it's doing." That's a real, separate gap,
  named here rather than glossed over, and the natural next piece.
- [x] **(2026-12-04) Closed the read/list gap named directly above.**
  `/workers`, `/running`, `/queue`, `/history`, `/active_jobs`,
  `/topology`, `/spine/events`, `/spine/task/{id}`, and
  `/scheduler/whatif` all now require the same `TRON_TENANTS` auth as
  `/submit` and filter their output to the caller's own `tenant_id` —
  unconfigured, every one of them behaves exactly as before. `/workers`
  and `/queue` filter by the worker's/job's own `tenant_id` directly;
  `/running` and `/active_jobs` filter by the `tenant_id` on the job
  each running entry wraps; `/topology` filters its worker list the
  same way before reading latency/bandwidth; `/scheduler/whatif` filters
  both the job queue and the idle-worker pool it hands to the matcher,
  since a cross-tenant "what if" is as real a leak as a cross-tenant
  job list. `/spine/events` and `/spine/task/{id}` filter by looking up
  each event's `task_id` in `job_store` and comparing its `tenant_id` —
  the one honest exception: a training-session task_id (the
  `local_sgd_with_spine` / distributed-training wire path) was never
  tagged with a `tenant_id` at all, so those events stay visible to
  everyone, same as before this change, rather than being guessed at.
  `/status` and `/result` keep returning `"not_found"`, never a 403,
  for a job that belongs to someone else — `/spine/task/{id}` now does
  the same. The Grid (`tron/grid/index.html`) gets a token field,
  prefillable from `?token=...` in its own URL, sent as `X-TRON-AUTH`
  on every one of its `fetch()` calls (including the drag-to-whatif
  one) — a tenant-specific Grid link now actually shows only that
  tenant's machines and tasks, instead of everyone's. Tests:
  `tests/test_tenant_scoped_reads.py` (8 cases — unconfigured behavior
  unchanged, each endpoint scoped to its own tenant, reads now require
  auth once tenants are configured). One existing test
  (`tests/test_api_auth.py::test_heartbeat_and_status_routes_are_unaffected`)
  had its own stale claim that `/workers` was "out of scope" — updated
  to point at this file instead of re-asserting something no longer
  true. Full suite: 414 passing (was 406).
  **Still not done:** training-session spine events (named above) and
  `/metrics` (aggregate counts only, not touched — lower sensitivity,
  explicitly deprioritized rather than forgotten) remain process-wide.
- [x] **(2026-12-04) Tenant provisioning: `POST /admin/tenants`.** Until
  this, onboarding a new tenant meant hand-editing `TRON_TENANTS` and
  redeploying — real isolation existed, but "give a pilot customer
  their own key" was an operator action, not a few clicks. Now a
  single authenticated `POST /admin/tenants` (`{"tenant_id": "acme"}`)
  generates a real random API key (`secrets.token_urlsafe(24)`),
  registers it in `TENANT_KEYS` immediately (no restart — every
  auth/lookup function in this file reads that dict live), persists it
  to `tenants.json` next to the spine so it survives a real restart,
  and returns the key plus a ready `/grid/?token=...` link for that
  tenant. `GET /admin/tenants` lists tenant ids only, never keys again
  after creation — a provisioning endpoint that can re-read a key would
  itself be the weak point the whole point of per-tenant credentials
  exists to avoid. Guarded by a new `TRON_ADMIN_TOKEN`, deliberately
  **not** following this file's usual "unset = open, dev default"
  pattern: every other gate degrades to "no isolation enforced" when
  unconfigured, a safe default for local dev; an unconfigured
  provisioning endpoint would instead degrade to "anyone who finds this
  URL can mint a tenant and its API key" — worse, not a convenience —
  so `_require_admin_auth` refuses outright (503) until the token is
  actually set. Tests: `tests/test_tenant_provisioning.py` (7 cases —
  fails closed when unconfigured, wrong token is 401, a created key
  works end-to-end immediately, duplicate tenant_id is 409, missing
  tenant_id is 400, the tenant list never includes keys, and a
  provisioned tenant survives a simulated restart). Full suite: 421
  passing (was 414).
  **What this doesn't change:** `TRON_TENANTS` itself is still a valid
  way to seed tenants for a fixed deployment that doesn't need the
  admin endpoint at all — the two are merged, not a replacement for
  each other. **Honest framing on "seamless onboarding":** this closes
  the provisioning step specifically — one API call instead of an
  env-var edit and a redeploy. It does not create a signup page, a
  billing integration, or self-serve anything; a human (us) still
  decides when to call this endpoint for a given pilot, and still
  walks that pilot through `pip install`/`@tron.remote` by hand. See
  `writeup/strategic-recommendation-compute-intelligence-layer.md` for
  the fuller honest take on pilot-readiness.
- [x] **(2026-12-04) Ran the pilot integration for real, as a customer
  would, and fixed what broke.** Installed from the GitHub link into a
  clean environment, joined a `tron-worker` to the live master as the
  `demo` tenant, and ran the playground page's own code. Two real bugs
  surfaced. (1) `@tron.remote` runs the function locally first by default,
  so the documented snippet never touched the pool; the page now shows
  `@tron.remote(local_first=False)`. (2) `ensure_server` checked the
  configured server with a 0.5s timeout. Over the internet that failed,
  so it tried to launch `queue_server.py` locally (not in the pip
  package) and crashed. A configured remote server is now waited on
  (10s per try, 90s total) and never replaced by a local one
  (`tests/test_remote_server_config.py`). After the fix, the job ran
  in the worker process via the live master with a 6.5s round trip.
  **Operational gotcha found on the way:** the Render free tier has no
  persistent disk and redeploys on every push, so tenants created via
  `POST /admin/tenants` are wiped by the next deploy. Tenants that must
  survive go in `TRON_TENANTS` (the `demo` tenant is now seeded there).
  A paid persistent disk or an external store would fix this properly.
  **Still true:** a CTO can't try TRON without a key from us. There is
  no self-serve signup, and handing out one shared public key would let
  strangers' code run on each other's workers.
- [x] **(2026-12-05) Product readiness audit, and the four pilot
  blockers it found — all closed.** Audited the whole repo against one
  question: could a real company run a pilot on this next week? No, for
  four specific reasons, three reproduced against the running app rather
  than inferred. Full evidence in
  [writeup/product-readiness-audit.md](writeup/product-readiness-audit.md),
  which also scores the nine original vision capabilities honestly
  (2 yes, 4 partial, 3 no) and specifies the integration, dashboard,
  pilot and deployment models that follow from that.
  - **Blocker 1 — `/next_job` and `/complete` had no access control of
    any kind.** `GET /next_job/<worker>` with no header returned 200 and
    the job's cloudpickled `function` payload — the submitter's own code
    and arguments — and *claimed* the job, so the real worker never got
    it: silent theft plus a silent stall. `POST /complete/<job_id>` with
    no header returned 200, and the submitter's `/status` then served the
    attacker's payload as the genuine result. Both now go through one
    fail-closed `_require_worker_auth`, checking the random token
    `/register_worker` already issued every worker unconditionally — so
    the check is real with no auth configured at all and needed no new
    settings; `worker.py` had always sent that token and the server
    simply never looked at it outside `/heartbeat`. `/complete`
    authenticates by *ownership* (the assigned worker read out of
    `running_jobs`), and a result for a job no worker holds is a 409 —
    that is the forgery case and also the stale case, where the watchdog
    already requeued and the live holder's answer must win. Also closed:
    `/stream` (any job's live event feed, now tenant-scoped like
    `/status`), `/create_session`, `/session/{id}`, and
    `/training/run_demo`, which runs a real training job inside the
    master process and was therefore an unauthenticated way to burn the
    control plane's CPU.
  - **`/heartbeat` was serving auth failures as HTTP 200.** It checked
    the token but answered with `return {...}, 403` — a Python tuple,
    which FastAPI serializes as 200 plus a JSON array body. A worker
    whose token was rejected logged "heartbeat ok" and polled a master
    that would never give it work again. It raises now, and `worker.py`
    re-registers on 401/403/404 from either route (rate-limited by
    `TRON_REREGISTER_MIN_INTERVAL_SECONDS`), which also rescues a worker
    orphaned by a master restart or a stale cached token. `/next_job`
    answers 404 rather than `{"job": None}` for an unknown name, so "you
    are not registered" is distinguishable from "no work right now". And
    `POST /heartbeat` (the body-alias form) called
    `heartbeat(worker_name)` with no `request` argument — a TypeError
    against its own signature — so that route had been answering 500 for
    every caller it ever had.
  - **Blocker 2 — the documented installers built a worker that never
    executed anything.** `install_tron.sh` (the `curl | bash` line in
    README), `install_tron.py` and `worker_local.py` each wrote their own
    inlined worker containing `register()` and `heartbeat_loop()` and
    nothing else: `next_job` 0, `execute_job` 0, `deserialize` 0,
    `latency_ms` 0, `bandwidth_probe` 0, `free_memory_gb` 0,
    `JOB_TIMEOUT_SECONDS` 0, `TRON_API_AUTH_TOKEN` 0 occurrences. An
    onboarded machine registered, reported idle, looked healthy in
    `/workers` and the Grid, was *assigned* work by the matcher, and
    never polled for it — queue filling, nothing running, no error
    anywhere. They sent no API token either, so they could not have
    registered against a secured server at all. Fixed by having one
    worker implementation: deleted `worker_local.py` and both inlined
    copies. `install_tron.sh` builds a venv, installs
    `tron-client[worker]`, writes a 0600 env file and a systemd unit
    (`Restart=always`, `KillSignal=SIGTERM`); `install_tron.py` does the
    same without the service for Windows; both refuse outright if the
    `tron-worker` entry point doesn't appear rather than falling back to
    a stub, and both print the two real constraints up front — Python
    minor versions must match across the pool (cloudpickle serializes
    raw bytecode) and the per-job guardrails need `fork`, so real
    workers belong on Linux.
  - **New: `POST /deregister/{worker_name}`.** There was no way to leave
    the pool — `workers` only ever grew, so a decommissioned machine
    stayed in `/workers` and the Grid forever, indistinguishable from a
    broken one. Authenticated as the worker itself (evicting someone
    else's machine would be a DoS with extra steps); a job the match
    step had earmarked goes back on the queue, and anything actually
    running is left to the watchdog rather than duplicating its logic in
    a second place. `worker.py` calls it on Ctrl-C and on SIGTERM.
  - **Blocker 3 — a CPU worker's capacity was fabricated, which silently
    starved any job that declared memory.** `detect_gpu()` returned a
    hard-coded `vram_gb = 1` with no GPU and `register_worker()` reported
    that as *total capacity*; `memory_fits` is a hard gate, so every CPU
    worker permanently failed any job needing more than 1GB. Reproduced
    live: two idle workers, `required_memory_gb=4`, the job queued
    forever with no error and no event. And since
    `@tron.remote(memory_gb=...)` forwards that field,
    `@remote(memory_gb=8)` — the most natural line a developer could
    write — produced a job that never ran and never failed. The feature
    benchmarked for eliminating infeasible placements was, on CPU
    hardware, eliminating feasible ones. Capacity is measured now
    (`measure_total_memory_gb`: real VRAM for a GPU worker, real total
    system RAM otherwise), `detect_gpu` returns None instead of
    inventing 1 / 1024, and `/register_worker` stores None rather than
    substituting 4GB — `memory_fits` already skips the check when it is
    None, so unknown finally reads as unknown. The `or`-chaining it
    replaced also swallowed a genuine 0 from a worker honestly reporting
    it had nothing to offer.
  - **The silence was the other half, and arguably the worse half** — the
    scheduler was behaving correctly and an operator had nothing to look
    at. `matcher.infeasibility_reason()` states the same decision the
    hard gates make, in words, kept beside the gates so it cannot drift
    from the rule that rejected the pair. `_run_match_cycle` labels any
    job that every idle worker in its tenant rejects: a reason on the job
    and in `job_store` (so `/queue` and `/status` both carry it) plus one
    `unschedulable` spine event — once per distinct state, not once a
    second, and cleared the moment a worker that can run it appears. A
    job merely waiting its turn behind another is untouched: queued is
    not broken.
  - **Blocker 4 — a master restart lost the queue and every unpolled
    result.** `job_queue`, `job_store`, `workers`, `running_jobs` and
    `pending_assignment` are module-level Python objects, and nothing
    ever read the event log back at startup, so a redeploy, an OOM or a
    free-tier spin-down silently dropped all of it; `/status` for a job
    that existed a minute earlier returned nothing. The log's own
    docstring already claimed to be "the one that survives a restart and
    is what recovery/replay reads from" — it delivered replay and audit,
    not recovery. `_restore_state_from_spine` folds the log (reusing
    `EventLog.snapshot`, built for the Grid's time-scrubber): a finished
    job comes back with its real result, read out of the artifact store
    by the recorded `output_hash`, and a queued/assigned/running one goes
    back on the queue under its original job_id with its payload re-read
    by `fn_hash`, so the submitter's existing `MagicFuture` resolves
    normally. For that to be *schedulable* rather than merely present,
    `/submit` now records the job's requirements on the `queued` event's
    metadata — they lived only in memory before — with a
    `source: "submit"` marker so training-session tasks sharing the log
    are still replayed by the Grid and never resurrected as jobs.
    `workers` and `running_jobs` are deliberately not restored: their
    tokens came from the dead process, and workers re-register
    themselves now, so the pool reassembles from the machines that
    actually exist. Idempotent, fail-soft on a corrupt log, and called
    from `__main__` for the same reason the watchdog is. `render.yaml`
    states the operational catch: this only means anything where
    `TRON_SPINE_DIR` is on a disk that survives the restart, and the free
    plan has none.
  - **The SDK's three defects.** `@remote`'s `local_first` defaulted to
    True, so the flagship decorator ran the function in the caller's own
    process and used TRON only if it raised — the whole orchestration
    layer bypassed by default. False now; the flag still exists and is
    still useful for iterating without a server. `tron/client.py`, the
    transport behind the legacy `@task`, sent no `X-TRON-AUTH` at all, so
    that path was a 401 against any secured deployment; there is now one
    definition of that header (`tron.config.auth_headers`) shared by
    every client path, since having two ideas of it is how one ended up
    empty. And `@task(gpu=True, memory=16)` collected those hints and
    dropped them before the wire — forwarded now as `min_memory_gb` and
    `required_memory_gb`, the same contract `@tron.remote` uses. `@task`
    no longer defaults `memory_gb` to 1 either: harmless while the value
    was discarded, wrong now that it reaches a hard gate.
  - **The suite was order-dependent, and now has a guard.** Three tests
    failed in a full run and passed in isolation: auth configuration was
    captured into module-level globals at import and the tests isolated
    themselves with `importlib.reload`, so a `TRON_*` token still set in
    `os.environ` when a later test reloaded `queue_server` silently put
    that test's server behind auth. The tokens and the `TRON_TENANTS`
    seed are read live now (`_active_tenant_keys`, `_api_auth_token`,
    `_admin_token`, `_training_auth_token`), so reload stops being
    load-bearing, and `TENANT_KEYS` holds only the runtime-provisioned
    tenants. CI gained a second job that runs the whole suite in reverse
    file order — cheap, deterministic, and it catches exactly this class
    of bug. Also fixed the one genuine flake: `tron_costtrace`'s tracer
    timed with `time.monotonic()`, which on Windows resolves to ~15.6ms,
    so a real 10ms call could record 0.0s latency; `time.perf_counter()`
    is the right clock for a short interval.
  - **Verified, not asserted.** Full suite: **479 passed, 5 skipped, 0
    failed** — and the same 479 in **reverse file order**, which is the
    point of the new CI job. On top of that,
    `scripts/verify_pilot_blockers.py` drives a real master process and a
    real `worker.py` process over real HTTP and checks all four blockers
    end to end: **17 checks, all passing.** Highlights from that run,
    against the same machine where every one of these was reproduced
    failing a day earlier: `/next_job` with no auth → **403**, no payload
    in the response; a real job still completes (`result=41665416675000`
    on `verify-w1`); a forged `/complete` on a finished job → **409** and
    the real result unchanged; a heartbeat with no token → **403**, not a
    200; the CPU worker registers **`memory_gb=7.87`** and
    **`cuda_cores=null`** instead of the fabricated 1 and 1024; a job
    declaring `required_memory_gb=0.4` is scheduled and completes; one
    declaring 100000GB reports `"verify-w1: job needs 100000GB; this
    worker's total capacity is 7.8669GB"` on the job and on the spine;
    and after killing and restarting the master, the finished result and
    the still-queued job both come back and the worker re-registers
    itself. Writing that script found one more real gap, now fixed: the
    worker handled SIGTERM but not SIGBREAK, and CPython installs a
    handler only for SIGINT, so `CTRL_BREAK_EVENT` — how a parent process
    stops one on Windows, where the installer is supported — killed it
    outright and the deregister never ran.
  - **Still open, and named rather than glossed over:** there is no
    sandbox (submitted code runs with the worker process's own
    filesystem and network access — the fork-based timeout and memory cap
    are a guardrail, not isolation, and are skipped on Windows); jobs are
    cloudpickled closures, so a container-image-plus-command job type is
    what would actually remove the Python-lockstep and
    dependency-matching problems; there is no customer-facing dashboard
    yet (the Grid is a replay, and `/console` is for us); `/metrics` and
    training-session spine events remain process-wide; the two
    unresolved WAN anomalies from 2026-10-27 are still unresolved; and
    **there is no cost model at all** — no price, no budget, no $/hour,
    no cost term in `score_pair`. Sections G and H of the audit lay out
    P1 and P2. The honest line for now: TRON has built the execution
    layer of an intelligent compute orchestration product, to a high
    standard, and not yet the economic layer the vision is actually
    about.
- [x] **(2026-12-06) The cost model — capability 3 is no longer a flat
  no.** The product audit scored nine capabilities against the original
  vision and "it can make economic decisions using real execution
  constraints" was the only one scored a flat **no**, because it did not
  exist: no price, no budget, no $/hour, no cost term in `score_pair`,
  and `grep -rni "autopilot"` over the whole repo returning nothing.
  `tron_costtrace` priced a caller's *LLM API* traffic from a
  hand-maintained table with zero coupling to the scheduler. Full
  write-up in [writeup/cost-model.md](writeup/cost-model.md), whose
  "What this is not" section matters more than the rest.
  - **`tron/spine/cost.py`, three facts kept separate because they are
    three different kinds of thing.** `RateCard`: what a machine costs
    per hour, **declared by the operator** — not measured, not
    discovered, not read from a cloud billing API. `TRON_WORKER_RATES`
    read live from the environment (same treatment as `TRON_TENANTS`),
    plus `POST`/`GET /admin/worker_rates` persisted next to the spine.
    Admin-guarded and never self-reported by the worker: what a machine
    costs is a fact about someone's billing arrangement, not something
    the process running on it can observe, and a worker that could price
    itself could make itself look cheap to attract other people's work.
    `RuntimeHistory`: how long this exact work has really taken, keyed on
    `(fn_hash, worker, plan)` — the content-addressed hash means the same
    function *and* the same arguments, so runtime is answerable from
    history with no feature engineering or guessing about what resembles
    what. `CalibrationLog`: predicted vs actual, one row per placement.
  - **The one invariant everything is built around: unknown cost must
    never read as zero.** An undeclared rate is `None`, not `0.0`; a
    prediction for never-seen work is `None`, not `0` seconds; a cost
    exists only when both are known, and `None` propagates. Not
    fastidiousness — if an undeclared rate read as 0, every unpriced
    machine would look free and therefore optimal, and TRON would
    systematically route work to exactly the machines nobody had told it
    anything about. An unpriced machine is left *out* of the cost
    comparison rather than winning it, and scores precisely as it did
    before any of this existed. A declared `0` is kept distinct and
    honoured: "this box costs me nothing" is real information about
    already-owned hardware. A negative rate is refused outright, since it
    would turn the penalty into a bonus and make "cheapest feasible" mean
    "most expensive".
  - **The decision, in `score_pair`:** a new
    `- predicted_cost_usd * COST_PENALTY_WEIGHT` term, and a new hard
    gate — a job declaring `max_cost_usd` is INFEASIBLE on a machine
    predicted to cost more than that. A budget is a constraint, not a
    preference, so it sits with the GPU and memory gates rather than in
    the score where a high enough priority could buy past it (pinned: a
    job with `priority=1_000_000` and a $0.50 budget is still refused on
    a $1.00 machine). And `infeasibility_reason` gained the matching
    branch in the same change, so a job nobody can afford says so on the
    job, in `/status` and on the spine instead of queueing silently —
    the same silence failure the audit found for memory, applied to
    money.
  - **Inert until opted into.** The cost term is exactly zero until an
    operator declares a rate AND real history exists, so adding it cannot
    perturb a placement in a deployment that hasn't configured anything.
    Every pre-existing pinned decision is byte-identical. Same "zero
    unless known" contract the latency, bandwidth and outcome terms
    follow. The budget gate likewise never fires on an unknown cost:
    refusing a placement because a cost *might* be too high would make a
    job unschedulable exactly where there is no evidence against it.
  - **Composes with fit-then-place rather than competing with it.** Fit
    chooses *how* the work runs on a machine; cost prices *that* way of
    running it there, with the runtime prediction keyed on the chosen
    precision — int8 and fp16 are genuinely different speeds for one
    `fn_hash`, and the fallback chain never crosses plans, since that
    would answer a different question and would get worse as more data
    arrived. Found and fixed a structural trap while wiring this: the fit
    branch in `infeasibility_reason` returned early for a job that fits,
    which would have skipped the budget gate for exactly the jobs the fit
    work was built for. Pinned by a regression test.
  - **`COST_PENALTY_WEIGHT` defaults to a round 1.0** — one point per
    dollar, so a dollar weighs the same as a second of transfer or 100ms
    of RTT on a unit-weight job. Whether that trade is right depends
    entirely on what an operator values, which is why it is
    `TRON_COST_PENALTY_WEIGHT` and why the default is round rather than
    tuned: there is no calibration data for it, and a precise-looking
    weight would be pretending otherwise. `0.0` is a real setting —
    record costs, don't act on them.
  - **`GET /cost/calibration`** reports coverage before error, scoped to
    the caller's own tenant (one tenant's accuracy comes from its own
    runtimes; an unscoped report would leak both that other tenants exist
    and how long their work takes). A mean error over three predictions
    is noise wearing a decimal point, so the first thing a reader sees is
    how many placements had a prediction at all — `0.0` on day one, with
    a note saying why. Mean absolute and mean signed error are reported
    separately, because a predictor 10s high half the time and 10s low
    the rest has the same absolute error as one always 10s high, and only
    the second is fixable by adjusting the estimate.
  - **Deliberately not built, and still not to be claimed:** no learning
    from the cost data (the calibration log is a scoreboard, not a
    feedback loop — self-correcting the predictor before anyone has seen
    whether it is biased would be building the second thing first); no
    cost/latency *policy* beyond one global weight; no fleet- or
    tenant-level spend cap, which is the first thing a finance owner will
    ask for; no cold-start estimate for unseen work, and deliberately no
    invented per-precision slowdown factor (the only measured number this
    project has is CPU int8 2.6x slower than fp32 on pythia-70m — one
    point on one machine, not a basis for a coefficient); the model is
    linear in wall-clock seconds and models nothing else — no startup,
    idle, egress, storage, electricity or committed-use discounts; and
    **no measured savings whatsoever.** The tests prove the mechanism
    places cheaper work on cheaper machines and enforces a budget; they
    prove nothing about economics in the wild. The audit's dashboard spec
    still omits a cost panel for v1 for exactly this reason. **"Economic
    Autopilot" still describes something that has not been built.**
  - 85 new tests: `tests/test_cost_model.py` (25, the model),
    `tests/test_cost_model_server.py` (17, the wiring),
    `tests/test_cost_aware_placement.py` (18, the decision), plus the
    existing suite unchanged. Capability 3 moves from **no** to
    **partial**, and capability 6 from partial to partial-improved: every
    placement with a prediction is now scored against reality and the
    error is readable, but nothing consumes it yet. The remaining
    distance is policy and learning, not plumbing — and audit item 17's
    load-bearing word is "evaluation", which the calibration log now
    produces the data for.
- [x] **(2026-12-23) Closed audit item 12: detect the hung-but-heartbeating
  worker.** `queue_server.py`'s watchdog only ever caught a worker whose
  heartbeat went silent; a worker that stayed alive and heartbeating
  normally while genuinely stuck on one job looked indistinguishable from
  a job that is just slow — exactly the gap item 12 named and the same
  class of bug the real 2026-12-03 live-pilot incident surfaced (a job
  past ~20s falsely declared dead), except unaddressed for the opposite
  failure mode: a worker that never goes quiet at all.
  - **`_detect_hung_jobs()`**, run every watchdog cycle (`_watchdog_loop`'s
    body was split into `_run_watchdog_cycle()` first, same reasoning as
    `_run_match_cycle`/`_match_loop`, so this is directly testable without
    a sleep loop): for each job in `running_jobs` whose worker is still
    `"busy"` with a fresh heartbeat (not the dead-worker branch's case)
    and whose last-reported `active_job_id` still names this job, compare
    elapsed runtime against a new `JOB_RUNTIME_DEADLINE_SECONDS`
    (`TRON_JOB_RUNTIME_DEADLINE_SECONDS`, default 600s — deliberately
    above `worker.py`'s own 300s subprocess-timeout default, so a Linux
    worker's own guardrail gets first chance to resolve it). Past the
    deadline, the job gets `job_store[job_id]["hung_warning"]` (readable
    on `/status`, same "a reason on the job, not silence" pattern this
    file already uses for `unschedulable_reason`) and one `suspected_hung`
    spine event — set once per distinct state, not re-emitted every 5s.
  - **Deliberately detection only, not remediation.** The master cannot
    kill another process's stuck job, and requeuing it here would risk
    the same duplicate-execution hazard `MAX_JOB_REQUEUE_ATTEMPTS` exists
    to bound for an *actually-dead* worker — except backed by a weaker
    signal (a live heartbeat, not a confirmed-dead one). This closes the
    audit item's literal ask ("detect... on the master") and makes the
    distinction visible to an operator; it does not attempt to resolve a
    truly stuck job automatically, which would need either a stronger
    signal or a worker-side kill mechanism this project doesn't have.
  - `hung_warning` clears on the two ways a job actually resolves: a real
    `/complete` (normal finish) and the dead-worker path later reclaiming
    the same job (requeued or given up) — so a stale warning never
    outlives the state it described.
  - 6 new tests (`tests/test_hung_job_detection.py`, driven through a real
    `TestClient` claim/heartbeat, not hand-built dicts): a job inside the
    deadline is untouched; a heartbeating worker past the deadline is
    flagged *and confirmed not requeued or killed*; the same state isn't
    re-emitted every cycle; a worker whose heartbeat actually went stale
    takes the dead-worker path instead, never double-flagged; a worker
    that no longer claims the job (stale `active_job_id`) is correctly
    left alone; and the warning clears on normal completion. Full suite:
    591 passed (was 585), 5 skipped, 0 failed.
  - **Honest scope, unchanged by this:** the two unresolved WAN anomalies
    (audit item 13 — the instant "25s job" and the second-closure
    `TypeError`) are untouched; this closes the *detection* half of
    "hung-but-heartbeating," not a root cause for either anomaly. No
    customer dashboard surfaces `hung_warning` yet (`/status` has it;
    nothing renders it) — audit item 9 remains open.
- [x] **(2026-12-23) Investigated audit item 13 — the two WAN anomalies —
  and found a real, related hazard, without closing the item itself.**
  Full account in
  [writeup/wan-anomaly-root-cause.md](writeup/wan-anomaly-root-cause.md).
  Reproduced, with real separate subprocesses (a genuine submitter
  process and a genuine long-lived "worker" process, not a pytest-internal
  fake): cloudpickle pickles a reference to the `__main__` module *by
  reference*, not by value, unlike every other dynamic object a
  `__main__`-sourced closure can depend on — and every Python process has
  its own distinct `__main__`. A closure that captures
  `sys.modules["__main__"]`/`sys.modules[__name__]` as a global (a
  realistic pattern for a quick test/demo script) silently resolves that
  reference to **the worker's own entry-point module**, not the
  submitter's, confirmed by object identity. This did not itself raise
  either of the two original exact symptoms in repeated local attempts —
  honestly reported as **item 13 not closed**, most plausibly requiring
  the real two-machine, SSH-kill-mid-job timing/concurrency the original
  test had, which this session did not re-provision.
  **Shipped anyway, since it's a real hazard independent of whether it's
  the cause of the original anomalies:** `tron/serializer.py`'s
  `serialize()` now refuses, at the submitter (the one point the real
  object is still available to name clearly), a top-level
  `__main__`-sourced closure whose code references a global bound to
  `sys.modules["__main__"]` by identity — raising a clear
  `UnsafeClosureError` instead of letting the closure silently run against
  the wrong module's state later with no error at all. Narrow by design:
  only fires for `__module__ == "__main__"`, and only for a referenced
  global bound to the exact module object, not merely the string
  `"__main__"`. 5 new tests (`tests/test_serializer_safety.py`). Full
  suite: 595 passed (was 591), 5 skipped, 0 failed.
- [x] **(2026-12-23) Closed audit item 8 ("persist the placement
  decision") and shipped a first customer dashboard (audit item 9,
  section E), scoped to what's actually real.** Full spec in
  [writeup/product-readiness-audit.md](writeup/product-readiness-audit.md)'s
  section E.
  - `tron/spine/matcher.py`: `score_pair`'s arithmetic was computed fresh
    every match cycle and thrown away. `score_breakdown()` is now the one
    real implementation (every term, plus the gate name for an infeasible
    pair); `score_pair()` is a thin wrapper over it (`["total"]`) so the
    two can never drift apart. `match_jobs_to_workers_with_detail()`
    wraps the Hungarian solve the same way, additionally returning, per
    assigned job: the chosen worker's full breakdown, the runner-up (the
    second-best *individual* score for that job — stated honestly as not
    necessarily what the global solve would try next, since this module
    exists specifically because greedy per-job argmax is provably
    suboptimal; see its own worked example), and every other considered
    worker's score or rejection reason. `match_jobs_to_workers()` is now
    a wrapper over this, dropping the detail — one function, not two,
    same reasoning as `score_pair`.
  - `queue_server.py`'s `_run_match_cycle` emits a `placement_decided`
    spine event with this detail, but **only for a job that actually
    clears the load shaper and lands in `pending_assignment`** — a
    decision the shaper vetoes that same cycle isn't the real decision
    and would mislead a reader of the event log.
  - Real third state found while building the dashboard and fixed in the
    same pass: a job the match cycle has already decided (sitting in
    `pending_assignment`, waiting on its worker's own `/next_job` poll)
    was invisible to both `/queue` and `/running` — it would appear to
    vanish between the two. `/queue` now also returns `pending: [{job_id,
    worker_name}]` for exactly this state.
  - `tron/dashboard/` (served at `/dashboard`, mounted the same way as
    `/grid` and `/console`): a static page, no build step, backed
    entirely by endpoints that already existed
    (`/workers`, `/topology`, `/queue`, `/running`, `/history`,
    `/spine/events`, `/spine/task/{id}`) plus the one new `pending` field
    above. Three tabs: **Fleet** (name, location, status, measured
    latency/bandwidth/memory, type, current job, last heartbeat — offline
    workers flagged, unmeasured values shown as "not measured yet", never
    a fabricated 0); **Workloads** (queued / assigned / running / done,
    with the real "why is this queued?" reason already in
    `unschedulable_reason`/`hung_warning`, and a click-through to the new
    "why this ran there" decision detail); **Reliability** (every
    `requeued`, `failed`, `suspected_hung` and `unschedulable` spine event,
    live). Verified against a real running server in the browser pane,
    not just read — including a genuine mid-session server restart to
    confirm the reliability timeline's `master_restart` requeue events
    render correctly.
  - **Honestly left out of v1, matching the audit's own framing:**
    per-worker utilization time-series (section E.6 — the rollup doesn't
    exist; the event log has the raw material, nothing aggregates it),
    the what-if sliders (E.4 — server-side `/scheduler/whatif` already
    exists; this pass didn't build a non-3D surface for it), a cost panel
    (E.7 — a real rate-card cost model now exists, unlike when the audit
    was written, but this pass didn't wire it into the dashboard), the
    Grid replay tab (E.8 — already live at `/grid`, just not embedded
    here), and account/key-rotation (E.9). "Agent version" and
    "jobs completed today" from the fleet spec (E.1) are left out rather
    than shown as a fake value, since the server doesn't track either
    today. 8 new tests (`tests/test_placement_decision_detail.py`): the
    breakdown/score-pair agreement, the named gate for an infeasible pair,
    runner-up and rejected-worker detail, a real `placement_decided`
    event end-to-end through `TestClient`, that event correctly withheld
    when the load shaper vetoes the placement, and the new `pending` field
    appearing and clearing. Full suite: 603 passed (was 595), 5 skipped,
    0 failed.
- [x] **(2026-12-23) Closed audit item 10 — a utilization rollup.**
  `tron/spine/utilization.py`'s `compute_worker_utilization()` builds
  busy/idle seconds and `jobs_completed`/`jobs_per_hour` per worker over
  a trailing window by pairing each job's `started` spine event (which
  names the worker) with its first `completed`/`failed` event for the
  same `task_id` — nothing aggregated this before; the event log had all
  of it. A job still running counts as busy through "now" rather than
  being dropped. Overlapping busy intervals on the same worker (the log
  doesn't enforce single-job-per-worker) are merged, not summed, so they
  can't report more busy time than the window actually has.
  - **Stated honestly, not quietly assumed:** "idle" here means "not
    observed running a job in this window," not "confirmed idle while
    online" — the spine log keeps no durable heartbeat history, so a
    worker that was genuinely offline the whole window looks identical
    to one that was online with nothing to do. Both the module's
    docstring and the dashboard's own caption say this plainly.
  - New `GET /utilization?window_seconds=` endpoint (tenant-scoped the
    same way `/spine/events` is), and a fourth **Utilization** tab on the
    dashboard added in the previous entry — real busy %, busy/idle
    minutes, completed count, and jobs/hour per worker.
  - 8 new tests (`tests/test_utilization.py`): a completed job counts
    exactly its own runtime, a still-running job counts through "now"
    without being mistaken for completed, a failed job closes its busy
    interval without counting toward completions, overlapping intervals
    on one worker merge instead of double-counting, busy time outside
    the window is clipped, a job with no `started` event is ignored
    rather than crashing, a worker never seen running anything is simply
    absent from the result, and the real `/utilization` endpoint through
    `TestClient`. Full suite: 611 passed (was 603), 5 skipped, 0 failed.
  - **Honest scope, unchanged by this:** audit items 11 (baseline/
    comparison harness), 13 (the two WAN anomalies, investigated but not
    closed), and 14 (OpenAPI docs + published wheel) remain open.
