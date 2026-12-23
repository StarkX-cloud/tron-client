import base64
import sys
import types

import cloudpickle


class UnsafeClosureError(ValueError):
    """Raised by serialize() for a closure that captures a reference to
    its own enclosing __main__ module -- see _check_for_main_module_self_reference.
    """


def _check_for_main_module_self_reference(func) -> None:
    """Refuse, at serialize time, a closure whose own code references its
    enclosing __main__ module by value (e.g. a global set to
    ``sys.modules[__name__]`` or ``sys.modules["__main__"]``).

    Found while root-causing two unexplained anomalies from a real
    dead-worker-across-real-machines test (writeup/compute-routing-layer.md,
    "Testing on a real external fleet"): a `slow_work(25)` closure that
    completed in 0.009s, and a `TypeError: 'module' object does not
    support item assignment` on a second __main__-sourced closure
    deserialized by the same long-lived worker process. Neither exact
    symptom reproduces locally under controlled conditions (documented in
    writeup/wan-anomaly-root-cause.md) -- but this check catches a real,
    demonstrated, related hazard found while investigating: every Python
    process has its own distinct `__main__` module, yet cloudpickle
    pickles a reference to `__main__` *by reference* (`obj.__name__ in
    sys.modules` is trivially always true for it), not by value like
    every other dynamic object a __main__-defined function depends on.
    Deserializing such a reference on a worker resolves to *that
    worker's own* `__main__` -- its own entry-point script, not the
    submitter's -- silently. A closure that reads or mutates state
    through that reference runs against the wrong module's namespace with
    no error at all, which is a strictly worse outcome than the crash
    this check now raises instead, at the one point (the submitter, before
    anything crosses the wire) where the real object is still available to
    name clearly.

    Deliberately narrow: only fires for a plain top-level function whose
    own `__module__` is literally `"__main__"`, and only when one of its
    *referenced* global names (`co_names`) is bound to that exact module
    object -- not merely to the string `"__main__"` (e.g. `__name__`
    itself), which carries no such hazard.
    """
    if not isinstance(func, types.FunctionType) or func.__module__ != "__main__":
        return

    this_main = sys.modules.get("__main__")
    if this_main is None:
        return

    func_globals = func.__globals__
    for name in func.__code__.co_names:
        if func_globals.get(name) is this_main:
            raise UnsafeClosureError(
                f"{func.__qualname__} references its own module (global "
                f"{name!r} is sys.modules['__main__']) -- this will "
                f"silently resolve to the WRONG module once deserialized "
                f"on a worker process, since every process has its own "
                f"distinct __main__. Remove the module self-reference, or "
                f"move this function into a real importable module instead "
                f"of defining it directly in a __main__ script."
            )


def serialize(fn):
    if isinstance(fn, tuple) and len(fn) == 3:
        func = fn[0]
        _check_for_main_module_self_reference(func)
    else:
        _check_for_main_module_self_reference(fn)
    return base64.b64encode(cloudpickle.dumps(fn)).decode()


def deserialize(blob):
    return cloudpickle.loads(base64.b64decode(blob))
