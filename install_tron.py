#!/usr/bin/env python3
"""Install a real TRON worker on this machine (cross-platform, no systemd).

Use install_tron.sh on Linux if you want a supervised service. This script
is the portable path — Windows, or anywhere without systemd — and it does
exactly three things: build a venv, pip-install the worker package into
it, and write an env file.

What it deliberately does NOT do, and what the version it replaces did:
inline its own copy of a worker. The previous install_tron.py (and
install_tron.sh, and worker_local.py) each wrote a ~60-line worker that
registered and heartbeated and never once called /next_job. A machine
onboarded that way looked healthy in /workers and in the Grid, was
assigned work by the matcher, and executed none of it — silently. See
writeup/product-readiness-audit.md, Blocker 2. There is now one worker
implementation, worker.py, and installers install it.

    python install_tron.py --master https://tron.example.internal \
                           --token "$TRON_API_KEY" --name gpu-box-01
"""
from __future__ import annotations

import argparse
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

DEFAULT_SOURCE = "git+https://github.com/starkgenex-alt/TRON@main"


def _default_name() -> str:
    host = "".join(ch for ch in socket.gethostname().lower() if ch.isalnum() or ch == "-")
    return f"tron-{host or 'node'}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Install a TRON worker on this machine.")
    parser.add_argument("--master", default=os.environ.get("TRON_MASTER_URL"),
                        help="TRON master URL to join (required)")
    parser.add_argument("--token", default=os.environ.get("TRON_API_AUTH_TOKEN", ""),
                        help="tenant API key from POST /admin/tenants")
    parser.add_argument("--name", default=os.environ.get("TRON_WORKER_NAME") or _default_name())
    parser.add_argument("--location", default=os.environ.get("TRON_LOCATION", "self-hosted"))
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="pip-installable source for the worker package")
    parser.add_argument("--prefix", default=str(Path.home() / ".tron"),
                        help="install root (default: ~/.tron)")
    parser.add_argument("--start", action="store_true",
                        help="run the worker in the foreground once installed")
    args = parser.parse_args(argv)

    if not args.master:
        parser.error("--master is required (or set TRON_MASTER_URL)")

    prefix = Path(args.prefix)
    venv = prefix / "venv"
    prefix.mkdir(parents=True, exist_ok=True)

    print(f"[TRON] master : {args.master}")
    print(f"[TRON] worker : {args.name}")
    print(f"[TRON] python : {sys.executable} ({platform.python_version()})")
    print(f"[TRON] prefix : {prefix}")

    # A hard deployment constraint: jobs travel as cloudpickled closures,
    # and cloudpickle serializes raw bytecode, which is not compatible
    # across CPython minor versions. A 3.11 submitter against a 3.12
    # worker fails with "SystemError: error return without exception set".
    minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    print()
    print("[TRON] ============================ READ THIS ============================")
    print(f"[TRON] This worker will run Python {minor}.")
    print(f"[TRON] Every process that SUBMITS jobs to this pool must run Python {minor}")
    print("[TRON] too — jobs cross the wire as cloudpickled closures, and cloudpickle")
    print("[TRON] pickles raw bytecode, which is not portable across CPython minor")
    print("[TRON] versions. Re-run this with the matching interpreter if it differs.")
    print("[TRON] ===================================================================")
    print()

    if not venv.exists():
        print(f"[TRON] creating venv at {venv}")
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")

    print(f"[TRON] installing the worker package from {args.source}")
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"],
                   check=True, stdout=subprocess.DEVNULL)
    # [worker] pulls psutil, which worker.py needs to measure this
    # machine's real total and free memory — without it the worker reports
    # no memory and the master's memory-fit gate has nothing to check.
    subprocess.run(
        [str(python), "-m", "pip", "install", "--upgrade", f"tron-client[worker] @ {args.source}"],
        check=True,
    )

    worker_exe = bin_dir / ("tron-worker.exe" if os.name == "nt" else "tron-worker")
    if not worker_exe.exists():
        print("[TRON] ERROR: the package installed but no tron-worker entry point appeared.",
              file=sys.stderr)
        print("[TRON]        This installer ships the real worker.py and will not fall",
              file=sys.stderr)
        print("[TRON]        back to a stub that only heartbeats.", file=sys.stderr)
        return 1

    env = {
        "TRON_MASTER_URL": args.master,
        "TRON_WORKER_NAME": args.name,
        "TRON_LOCATION": args.location,
        "TRON_API_AUTH_TOKEN": args.token,
        "TRON_JOB_TIMEOUT_SECONDS": "300",
        "TRON_JOB_MEMORY_LIMIT_MB": "2048",
    }
    env_file = prefix / "worker.env"
    env_file.write_text("\n".join(f"{k}={v}" for k, v in env.items()) + "\n", encoding="utf-8")
    try:
        os.chmod(env_file, 0o600)
    except OSError:
        pass  # Windows ACLs don't work this way; the file still isn't world-readable by default
    print(f"[TRON] wrote {env_file} — it holds your API key")

    if os.name == "nt":
        print()
        print("[TRON] Nothing on Windows will restart this worker if it dies. For an")
        print("[TRON] unattended machine, register it as a service (nssm, or Task")
        print("[TRON] Scheduler with 'restart on failure'), or run the worker on Linux,")
        print("[TRON] where install_tron.sh writes a systemd unit with Restart=always.")
        print("[TRON] Note also that worker.py's per-job timeout and memory cap rely on")
        print("[TRON] os.fork, which Windows does not have — a job runs unguarded,")
        print("[TRON] in-process, here. Real workers belong on Linux.")

    print()
    print("[TRON] Start it with:")
    for key, value in env.items():
        if os.name == "nt":
            print(f'         $env:{key}="{value}"')
        else:
            print(f'         export {key}="{value}"')
    print(f"         {worker_exe}")

    if args.start:
        print("\n[TRON] starting the worker in the foreground (Ctrl-C to stop and deregister)")
        run_env = dict(os.environ)
        run_env.update(env)
        return subprocess.run([str(worker_exe)], env=run_env).returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
