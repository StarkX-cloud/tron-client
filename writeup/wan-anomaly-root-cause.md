# Root-causing the two WAN anomalies (audit item 13)

`writeup/compute-routing-layer.md`'s "Testing on a real external fleet"
section named two unresolved anomalies from a real dead-worker-across-
real-machines test (2026-10-27/28, Newark + Fremont Linode nodes, one
worker SSH-killed mid-job): a `slow_work(25)` closure that should block
for a real 25 seconds instead completed in **0.009s**, and a separate
run failed with `TypeError: 'module' object does not support item
assignment` on the second of two different `__main__`-sourced closures
deserialized in sequence by the same long-lived worker process. Neither
was root-caused at the time; both were explicitly flagged as the only
known-unknown correctness issues left in the system
(`writeup/product-readiness-audit.md`, P1 item 13).

## What was found

A real, demonstrated, related hazard: **cloudpickle pickles a reference
to the `__main__` module *by reference*, not by value — the one dynamic
object a `__main__`-defined closure can depend on that does not survive
being moved to a different process.**

Every other object a `__main__`-sourced function might reference resolves
correctly across processes: `cloudpickle._should_pickle_by_reference`
treats a module as safely importable-by-name whenever
`obj.__name__ in sys.modules`, which is trivially true for any real,
already-imported module (`time`, `sys`, `os`, ...) in *both* the
submitter's and the worker's process — reimporting it by name gets back
the same, functionally identical singleton either way. `__main__` is the
one name for which that assumption is false: every Python process has
its own distinct `__main__`, pointing at whatever script started it. A
function's own `__module__` being `"__main__"` is already handled
correctly (`cloudpickle.cloudpickle._lookup_module_and_qualname` forces
it to always pickle by value, never by reference — see the explicit
`if module_name == "__main__": return None` in that function). But
nothing stops a *global the function references* from itself being the
literal `__main__` module object — for example a script that does:

```python
THIS_MODULE = sys.modules[__name__]

def slow_work(n):
    THIS_MODULE.ran = True   # or any other read/write through this
    time.sleep(n)
    return n
```

Reproduced directly (two real, separate subprocesses — a genuine
submitter process and a genuine long-lived "worker" process, not a
pytest-internal fake):

```
worker __main__ module: <module '__main__' from '...\long_lived_worker.py'>
...
THIS_MODULE global: <module '__main__' (built-in)>
```

The worker's deserialized closure's `THIS_MODULE` resolved to **the
worker's own entry-point module**, not the submitter's — confirmed by
identity, not inference. The call still completed with the right timing
in this minimal repro (setting an attribute on the wrong module doesn't
itself raise), which is the dangerous part: this is a **silent
correctness hazard**, not a guaranteed crash — a closure that reads
state back through such a reference would get the wrong answer with no
error at all.

## What was not reproduced

Despite this confirmed, real, related mechanism, the two *exact*
original symptoms did not reproduce locally under several attempts:

- Two different `__main__`-sourced closures (from two genuinely separate
  submitter subprocesses) deserialized in sequence by one long-lived
  process — plain functions, no module self-reference — both ran
  correctly with correct timing and correct results.
- The same scenario with a closure that deliberately captures
  `sys.modules[__name__]` as a global (above) — resolved to the wrong
  module (the real, demonstrated hazard), but did not raise
  `TypeError: 'module' object does not support item assignment`, and did
  not corrupt timing.
- A full repository search for any place this project's own code indexes
  into a module object (`module[...] = ...`, the literal shape of the
  reported error) found nothing — `grep` across `tron/`, `tron_router/`,
  `tron_efficiency/`, `worker.py`, `queue_server.py` for that pattern is
  empty. Reading cloudpickle 3.0.0's own function/module reconstruction
  code (`_make_function`, `_function_setstate`, `_module_reduce`,
  `dynamic_subimport`) found every internal "set an item" operation is
  performed on a `dict` (`obj.__globals__.update(...)`,
  `mod.__dict__[...] = ...`), never on a bare module object — and
  `types.FunctionType`'s own constructor requires its `globals` argument
  to already be a `dict`, so `obj.__globals__` cannot itself become a
  module object through the normal reconstruction path.

**Honest conclusion:** the original two anomalies most plausibly require
a timing/concurrency condition specific to the real dead-worker-kill
scenario — a race between the SSH-killed worker's own in-flight state,
the master's watchdog detecting it and requeuing, and the surviving
worker's long-lived process picking up a second job — rather than being
reproducible from cloudpickle mechanics alone, in isolation, on one
machine. This investigation neither confirms nor rules out that
specific race; reproducing it for real would need the same two-real-
machine, SSH-kill setup the original test used, which this session did
not re-provision. Audit item 13 is **not closed** by this work.

## What was shipped anyway

The real, demonstrated hazard above is worth closing regardless of
whether it is *the* cause of the original two anomalies — it is a real
way for a submitted closure to silently misbehave in production today.
`tron/serializer.py`'s `serialize()` now refuses, at the one point the
real object is still available to name clearly (the submitter, before
anything crosses the wire), any top-level `__main__`-sourced closure
whose code references a global bound to `sys.modules["__main__"]` by
identity — raising `UnsafeClosureError` with a clear message rather than
letting it silently run against the wrong module later. Every real
caller of `serialize()` in this codebase passes a `(func, args, kwargs)`
tuple (`tron/remote.py`, `tron/decorators.py`,
`tron/_runtime/{decorators,future,remote}.py`, `tron_router/handoff.py`)
— the check unwraps that shape, and still accepts a bare function
directly for the handful of test call sites that pass one.

Deliberately narrow, to avoid false positives: this only fires for a
plain `types.FunctionType` whose own `__module__ == "__main__"`, and only
when one of its *referenced* global names (`func.__code__.co_names`) is
bound to the exact `sys.modules["__main__"]` object — not merely to the
string `"__main__"` (e.g. a function that does nothing more than read
its own `__name__`, which is completely safe and common).

Tests: `tests/test_serializer_safety.py` (5 cases — the hazard is
rejected, a same-named-but-safe string reference is not flagged, the
same closure outside `__main__` is never flagged, a plain closure is
unaffected, and the bare-function call shape still works). Full suite:
595 passed (was 591), 5 skipped, 0 failed (one transient, unrelated
Windows `WinError 1450` resource-exhaustion failure in
`test_efficiency_isolated_runner.py` observed once in a full run,
confirmed to pass standalone on immediate re-run — a known class of
Windows-only flake this project has hit before with long test runs
importing `torch` in a fresh subprocess, not caused by this change).

## What remains open

- Audit item 13 itself: the two original exact symptoms are still
  unexplained. The next real step is re-provisioning the same two-real-
  machine, SSH-kill-mid-job scenario and trying to reproduce them for
  real, ideally with the closures involved also using the self-reference
  pattern above to see if it's implicated after all.
- This check is a serialize-time guard against one specific hazard
  shape, not a general solution to "arbitrary code pickled across
  machines can reference state that doesn't transfer safely" — a
  closure could still reference other kinds of process-local state
  (open file handles, locks, live sockets) that this check does not and
  cannot catch.
