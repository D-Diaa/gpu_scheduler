#!/usr/bin/env bash
# install.sh — Install gpu-scheduler to the user environment.
#
# What this does
# ──────────────
# 1. Copies src/ → ~/.gpu-scheduler/lib/
# 2. Copies bin/ scripts → ~/.local/bin/  (with execute bit)
# 3. Creates the state directories under ~/.gpu-scheduler/
#
# Usage
# ─────
#   bash install.sh
#
# To initialise after install:
#   gpu-scheduler init --gpus 0,1,2
#
# To start the daemon:
#   gpu-scheduler start

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHED_HOME="${HOME}/.gpu-scheduler"
LIB_DIR="${SCHED_HOME}/lib"
BIN_DIR="${HOME}/.local/bin"

echo "==> Installing gpu-scheduler"
echo "    Source : ${REPO_DIR}"
echo "    Lib    : ${LIB_DIR}"
echo "    Bin    : ${BIN_DIR}"

# ── Stop running dispatcher before touching any files ─────────────────────────
WAS_RUNNING=0
PID_FILE="${SCHED_HOME}/dispatcher.pid"
if [[ -f "${PID_FILE}" ]]; then
    PID=$(cat "${PID_FILE}" 2>/dev/null || true)
    if [[ -n "${PID}" ]] && kill -0 "${PID}" 2>/dev/null; then
        echo "==> Stopping running dispatcher (PID ${PID})..."
        kill -TERM "${PID}"
        # Wait up to 60 s for clean exit. The dispatcher may be inside a
        # GPU-ready wait before it can process SIGTERM.
        for _ in $(seq 1 120); do
            sleep 0.5
            kill -0 "${PID}" 2>/dev/null || { WAS_RUNNING=1; break; }
        done
        if kill -0 "${PID}" 2>/dev/null; then
            echo "    (SIGTERM timed out – sending SIGKILL)"
            kill -9 "${PID}" 2>/dev/null || true
        else
            WAS_RUNNING=1
        fi
        echo "    Dispatcher stopped."
    fi
fi

# ── Create directories ────────────────────────────────────────────────────────
mkdir -p "${LIB_DIR}"
mkdir -p "${SCHED_HOME}/queue"
mkdir -p "${SCHED_HOME}/running"
mkdir -p "${SCHED_HOME}/done"
mkdir -p "${SCHED_HOME}/failed"
mkdir -p "${SCHED_HOME}/logs"
mkdir -p "${SCHED_HOME}/exit-codes"
mkdir -p "${SCHED_HOME}/requests"
mkdir -p "${SCHED_HOME}/request-results"
mkdir -p "${BIN_DIR}"

# ── Copy library files ────────────────────────────────────────────────────────
cp -f "${REPO_DIR}/src/common.py"     "${LIB_DIR}/common.py"
cp -f "${REPO_DIR}/src/dispatcher.py" "${LIB_DIR}/dispatcher.py"
cp -f "${REPO_DIR}/src/warmup.py"     "${LIB_DIR}/warmup.py"

# ── Install CLI binaries ──────────────────────────────────────────────────────
for script in gpu-scheduler gpu-enqueue gpu-delete gpu-status; do
    src="${REPO_DIR}/bin/${script}"
    dst="${BIN_DIR}/${script}"
    cp -f "${src}" "${dst}"
    chmod +x "${dst}"
    echo "    installed: ${dst}"
done

# ── PATH hint ─────────────────────────────────────────────────────────────────
if ! echo "${PATH}" | grep -q "${BIN_DIR}"; then
    echo ""
    echo "  ⚠ ${BIN_DIR} is not in your PATH."
    echo "  Add this to ~/.bashrc or ~/.zshrc:"
    echo ""
    echo '      export PATH="${HOME}/.local/bin:${PATH}"'
    echo ""
fi

echo ""
echo "==> Installation complete."

# ── Restart dispatcher if it was running before install ───────────────────────
if [[ "${WAS_RUNNING}" -eq 1 ]]; then
    echo "==> Restarting dispatcher..."
    "${BIN_DIR}/gpu-scheduler" start
else
    echo ""
    echo "Next steps:"
    echo "  1. gpu-scheduler init --gpus 0,1,2   # configure GPU indices (first time only)"
    echo "  2. gpu-scheduler start                # start the daemon"
    echo "  3. gpu-enqueue my_train.sh            # enqueue a job"
    echo "  4. gpu-status                         # check queue & GPU state"
fi
