"""Tests for worker.py's _heartbeat_while_busy — the fix for a real bug
found running a real 45-second job across two real separate Linode
nodes: a worker executing a job never heartbeat at all until the job
finished, so queue_server.py's watchdog (dead after
HEARTBEAT_TIMEOUT_SECONDS == 20s of silence) declared any job running
longer than ~20s dead mid-execution, requeuing it to another worker out
from under a perfectly healthy one — and then got a duplicate
completion once the original worker finished anyway. These tests pin
the fix: a busy worker keeps heartbeating on its own interval, and
stops promptly once the job is done.
"""
import threading
import time
from unittest.mock import patch

import worker


def test_heartbeat_fires_repeatedly_while_busy():
    stop_event = threading.Event()
    with patch.object(worker, "heartbeat") as mock_heartbeat:
        t = threading.Thread(
            target=worker._heartbeat_while_busy,
            args=("tok", False, stop_event),
            kwargs={"interval_seconds": 0.02},
            daemon=True,
        )
        t.start()
        time.sleep(0.15)
        stop_event.set()
        t.join(timeout=2)

    assert not t.is_alive()
    assert mock_heartbeat.call_count >= 3
    for call in mock_heartbeat.call_args_list:
        assert call.args[0] == "tok"
        assert call.kwargs.get("gpu_available") is False


def test_heartbeat_stops_promptly_when_signalled():
    stop_event = threading.Event()
    with patch.object(worker, "heartbeat"):
        t = threading.Thread(
            target=worker._heartbeat_while_busy,
            args=("tok", False, stop_event),
            kwargs={"interval_seconds": 5.0},
            daemon=True,
        )
        t.start()
        time.sleep(0.05)
        stop_event.set()
        t.join(timeout=1)

    assert not t.is_alive()


def test_heartbeat_failure_does_not_kill_the_thread():
    """A transient network error during a long job must not silently stop
    the only thing keeping the watchdog from wrongly declaring this
    worker dead — the loop must keep going past one failed heartbeat."""
    stop_event = threading.Event()
    with patch.object(worker, "heartbeat", side_effect=Exception("boom")) as mock_heartbeat:
        t = threading.Thread(
            target=worker._heartbeat_while_busy,
            args=("tok", False, stop_event),
            kwargs={"interval_seconds": 0.02},
            daemon=True,
        )
        t.start()
        time.sleep(0.15)
        stop_event.set()
        t.join(timeout=2)

    assert not t.is_alive()
    assert mock_heartbeat.call_count >= 3
