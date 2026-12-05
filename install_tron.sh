#!/usr/bin/env bash
#
# Install a real TRON worker on this machine and (optionally) run it under
# systemd.
#
# This script replaces three earlier ones — the previous install_tron.sh,
# install_tron.py and worker_local.py — which each wrote their OWN inlined
# copy of a worker containing register() and heartbeat_loop() and nothing
# else. None of them ever called /next_job, so a machine onboarded with
# them registered, reported "idle", appeared healthy in /workers and in the
# Grid, was *assigned* work by the matcher, and never polled for it: the
# queue filled and nothing ran, with no error anywhere. None of them sent
# an API token on registration either, so they could not even register
# against a server with auth configured — i.e. any real deployment. See
# writeup/product-readiness-audit.md, Blocker 2.
#
# The fix is not to patch those copies. It is to have exactly one worker
# implementation — the repo's worker.py, which polls /next_job,
# deserializes and runs the job in a resource-capped child process,
# measures its own latency, bandwidth and free memory, heartbeats while
# busy, reports to /complete, and deregisters on shutdown — and to install
# that one.
#
# Usage:
#   curl -fsSL <raw url>/install_tron.sh | sudo bash -s -- \
#       --master https://tron.example.internal \
#       --token  "$TRON_API_KEY" \
#       --name   gpu-box-01
#
# Options:
#   --master URL     TRON master to join (required)
#   --token  KEY     tenant API key, from POST /admin/tenants (required
#                    unless the master has no auth configured)
#   --name   NAME    this worker's name (default: tron-<hostname>)
#   --location TEXT  free-text location shown in /workers and the Grid
#   --python PATH    interpreter to build the venv with — see the Python
#                    version warning below (default: python3)
#   --source REF     pip-installable source for the worker package
#                    (default: the TRON git repo)
#   --prefix DIR     install root (default: /opt/tron, or ~/.tron non-root)
#   --no-service     install only; don't write or start a systemd unit
#
set -euo pipefail

MASTER_URL=""
API_TOKEN=""
WORKER_NAME="tron-$(hostname | tr -cd '[:alnum:]-' | tr '[:upper:]' '[:lower:]')"
LOCATION="self-hosted"
PYTHON_BIN="python3"
SOURCE_REF="git+https://github.com/starkgenex-alt/TRON@main"
PREFIX=""
INSTALL_SERVICE="true"

while [ $# -gt 0 ]; do
  case "$1" in
    --master)    MASTER_URL="$2"; shift 2 ;;
    --token)     API_TOKEN="$2"; shift 2 ;;
    --name)      WORKER_NAME="$2"; shift 2 ;;
    --location)  LOCATION="$2"; shift 2 ;;
    --python)    PYTHON_BIN="$2"; shift 2 ;;
    --source)    SOURCE_REF="$2"; shift 2 ;;
    --prefix)    PREFIX="$2"; shift 2 ;;
    --no-service) INSTALL_SERVICE="false"; shift ;;
    -h|--help)   sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "[TRON] unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$MASTER_URL" ]; then
  echo "[TRON] ERROR: --master is required (e.g. --master https://tron.example.internal)" >&2
  exit 2
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[TRON] ERROR: '$PYTHON_BIN' not found. Install Python 3.10+ or pass --python." >&2
  exit 1
fi

PY_VERSION="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"

if [ -z "$PREFIX" ]; then
  if [ "$(id -u)" = "0" ]; then PREFIX="/opt/tron"; else PREFIX="$HOME/.tron"; fi
fi

echo "[TRON] master   : $MASTER_URL"
echo "[TRON] worker   : $WORKER_NAME"
echo "[TRON] python   : $PYTHON_BIN ($PY_VERSION)"
echo "[TRON] prefix   : $PREFIX"

# A hard deployment constraint, not a nicety: jobs cross the wire as
# cloudpickled closures, and cloudpickle serializes raw bytecode for a
# closure, which is not compatible across CPython minor versions.
# Submitting from 3.11 to a worker on 3.12 fails with
# "SystemError: error return without exception set". Every worker in a
# pool must run the same Python minor version as the processes submitting
# to it. See writeup/compute-routing-layer.md.
cat <<WARN

[TRON] ============================ READ THIS ============================
[TRON] This worker will run Python $PY_VERSION.
[TRON] Every process that SUBMITS jobs to this pool must run Python
[TRON] $PY_VERSION too. Jobs travel as cloudpickled closures, and
[TRON] cloudpickle pickles raw bytecode, which is not compatible across
[TRON] CPython minor versions — a mismatch fails at deserialization with
[TRON] "SystemError: error return without exception set".
[TRON] Pass --python to pin a different one.
[TRON] ===================================================================

WARN

mkdir -p "$PREFIX"
VENV="$PREFIX/venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "[TRON] creating venv at $VENV"
  "$PYTHON_BIN" -m venv "$VENV"
fi

echo "[TRON] installing the worker package from $SOURCE_REF"
"$VENV/bin/python" -m pip install --upgrade pip >/dev/null
# [worker] pulls psutil, which worker.py uses to measure this machine's
# real total and free memory. Without it the worker reports no memory at
# all and the master's memory-fit gate has nothing to check against.
"$VENV/bin/python" -m pip install --upgrade "tron-client[worker] @ $SOURCE_REF"

if [ ! -x "$VENV/bin/tron-worker" ]; then
  echo "[TRON] ERROR: the package installed but no tron-worker entry point appeared." >&2
  echo "[TRON]        This script installs the real worker.py and nothing else —" >&2
  echo "[TRON]        it will not fall back to a stub that only heartbeats." >&2
  exit 1
fi

ENV_FILE="$PREFIX/worker.env"
umask 077
cat > "$ENV_FILE" <<ENVEOF
TRON_MASTER_URL=$MASTER_URL
TRON_WORKER_NAME=$WORKER_NAME
TRON_LOCATION=$LOCATION
TRON_API_AUTH_TOKEN=$API_TOKEN
# Per-job guardrails enforced in a child process (Linux only — see
# worker.py). Raise the timeout if your jobs legitimately run longer.
TRON_JOB_TIMEOUT_SECONDS=300
TRON_JOB_MEMORY_LIMIT_MB=2048
ENVEOF
echo "[TRON] wrote $ENV_FILE (mode 600 — it holds your API key)"

if [ "$INSTALL_SERVICE" != "true" ]; then
  echo "[TRON] done. Run it with:"
  echo "         set -a; . $ENV_FILE; set +a; $VENV/bin/tron-worker"
  exit 0
fi

if [ "$(id -u)" != "0" ] || ! command -v systemctl >/dev/null 2>&1; then
  echo "[TRON] no systemd (or not root) — skipping the service."
  echo "[TRON] Run it in the foreground with:"
  echo "         set -a; . $ENV_FILE; set +a; $VENV/bin/tron-worker"
  echo "[TRON] Note that nothing will restart it if it dies."
  exit 0
fi

UNIT=/etc/systemd/system/tron-worker.service
cat > "$UNIT" <<UNITEOF
[Unit]
Description=TRON worker ($WORKER_NAME)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
EnvironmentFile=$ENV_FILE
ExecStart=$VENV/bin/tron-worker
# The worker handles SIGTERM: it deregisters from the master so this
# machine stops showing up in /workers as hardware that exists.
KillSignal=SIGTERM
TimeoutStopSec=20
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNITEOF

echo "[TRON] wrote $UNIT"
systemctl daemon-reload
systemctl enable --now tron-worker
sleep 2
systemctl --no-pager --lines=15 status tron-worker || true

cat <<DONE

[TRON] Installed and started. Useful commands:
[TRON]   systemctl status tron-worker
[TRON]   journalctl -u tron-worker -f
[TRON]   systemctl stop tron-worker      # deregisters cleanly
[TRON] Confirm the master sees it:
[TRON]   curl -H "X-TRON-AUTH: <your key>" $MASTER_URL/workers
[TRON] It should report a real memory_gb for this machine, a measured
[TRON] latency_ms within a few heartbeats, and a bandwidth_mbps within 15.
DONE
