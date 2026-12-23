"""Found while root-causing two unexplained real-fleet anomalies
(writeup/compute-routing-layer.md's "Testing on a real external fleet":
a slow_work(25) closure that completed in 0.009s, and a
`TypeError: 'module' object does not support item assignment` on a
second __main__-sourced closure deserialized by the same long-lived
worker process). Neither exact symptom reproduces locally (see
writeup/wan-anomaly-root-cause.md), but the investigation found a real,
demonstrated, related hazard: cloudpickle pickles a reference to the
`__main__` module *by reference* (unlike every other dynamic object a
__main__-defined function depends on), and every Python process has its
own distinct `__main__` -- so a closure that captures
`sys.modules["__main__"]` (or `sys.modules[__name__]` from a __main__
script) silently resolves to the WRONG module once it runs on a worker.
`tron.serializer.serialize` now refuses this at the one point the real
object is still available to name clearly: the submitter, before
anything crosses the wire.

These tests can't define a real top-level `__main__`-sourced function
(this file's own `__module__` is this test module, not `__main__`) --
so they fake exactly the one condition the check actually inspects:
`func.__module__ == "__main__"` and a referenced global bound to
`sys.modules["__main__"]` by object identity, proven with a real
subprocess-level repro in writeup/wan-anomaly-root-cause.md instead.
"""
from __future__ import annotations

import sys

import pytest

from tron.serializer import UnsafeClosureError, serialize

_THIS_MODULE = sys.modules[__name__]


def _closure_referencing_its_own_module():
    return _THIS_MODULE.__name__


def _closure_referencing_only_the_name_string():
    return __name__  # the *string*, not the module object -- no hazard


def _plain_closure(x):
    return x + 1


def test_closure_referencing_its_own_main_module_is_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "__main__", _THIS_MODULE)
    monkeypatch.setattr(_closure_referencing_its_own_module, "__module__", "__main__")

    with pytest.raises(UnsafeClosureError, match="_THIS_MODULE"):
        serialize((_closure_referencing_its_own_module, (), {}))


def test_referencing_only_the_name_string_is_not_flagged(monkeypatch):
    monkeypatch.setitem(sys.modules, "__main__", _THIS_MODULE)
    monkeypatch.setattr(_closure_referencing_only_the_name_string, "__module__", "__main__")

    # Should not raise -- no module *object* is captured, just a string.
    serialize((_closure_referencing_only_the_name_string, (), {}))


def test_same_closure_outside_main_is_not_flagged():
    # __module__ is this real test module, not "__main__" -- the hazard
    # this check exists for (cross-process __main__ identity confusion)
    # does not apply to any importable module.
    serialize((_closure_referencing_its_own_module, (), {}))


def test_plain_closure_is_unaffected(monkeypatch):
    monkeypatch.setattr(_plain_closure, "__module__", "__main__")
    serialize((_plain_closure, (3,), {}))


def test_serialize_still_accepts_a_bare_function_not_wrapped_in_a_tuple():
    # tron.serializer.serialize is also called directly with just a
    # function in a couple of places -- the tuple-unwrapping must not
    # break that shape.
    serialize(_plain_closure)
