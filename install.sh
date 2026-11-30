#!/usr/bin/env bash
# install.sh — Install gpu-scheduler to the user environment.
#
# What this does
# ──────────────
# 1. Copies src/*.py → ~/.gpu-scheduler/lib/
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
SCHED_HOME="${GPU_SCHEDULER_HOME:-${HOME}/.gpu-scheduler}"
LIB_DIR="${SCHED_HOME}/lib"
BIN_DIR="${HOME}/.local/bin"

echo "==> Installing gpu-scheduler"
echo "    Source : ${REPO_DIR}"
echo "    Lib    : ${LIB_DIR}"
echo "    Bin    : ${BIN_DIR}"

_pid_is_dispatcher() {
    local pid="$1"
    if [[ -r "/proc/${pid}/cmdline" ]]; then
        tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null | grep -q "dispatcher\.py"
        return $?
    fi
    return 0
}

# ── Stop running dispatcher before touching any files ─────────────────────────
WAS_RUNNING=0
PID_FILE="${SCHED_HOME}/dispatcher.pid"
if [[ -f "${PID_FILE}" ]]; then
    PID=$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)
    if [[ -n "${PID}" && "${PID}" =~ ^[0-9]+$ ]] && kill -0 "${PID}" 2>/dev/null; then
        if _pid_is_dispatcher "${PID}"; then
            WAS_RUNNING=1
            echo "==> Stopping running dispatcher (PID ${PID})..."
            kill -TERM "${PID}" 2>/dev/null || true
            # Wait up to 60 s for clean exit.
            for _ in $(seq 1 120); do
                sleep 0.5
                kill -0 "${PID}" 2>/dev/null || break
            done
            if kill -0 "${PID}" 2>/dev/null && _pid_is_dispatcher "${PID}"; then
                echo "    (SIGTERM timed out – sending SIGKILL)"
                kill -9 "${PID}" 2>/dev/null || true
                rm -f "${PID_FILE}" "${SCHED_HOME}/dispatcher.sock"
            fi
            echo "    Dispatcher stopped."
        else
            echo "==> Ignoring stale dispatcher.pid (PID ${PID} is not dispatcher.py)."
            rm -f "${PID_FILE}"
        fi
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
for mod in "${REPO_DIR}"/src/*.py; do
    cp -f "${mod}" "${LIB_DIR}/$(basename "${mod}")"
done

# ── Install CLI binaries ──────────────────────────────────────────────────────
for script in gpu-scheduler gpu-enqueue gpu-delete gpu-status; do
    src="${REPO_DIR}/bin/${script}"
    dst="${BIN_DIR}/${script}"
    cp -f "${src}" "${dst}"
    chmod +x "${dst}"
    echo "    installed: ${dst}"
done

# ── PATH hint ─────────────────────────────────────────────────────────────────
case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        echo ""
        echo "  ⚠ ${BIN_DIR} is not in your PATH."
        echo "  Add this to ~/.bashrc or ~/.zshrc:"
        echo ""
        echo '      export PATH="${HOME}/.local/bin:${PATH}"'
        echo ""
        ;;
esac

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
