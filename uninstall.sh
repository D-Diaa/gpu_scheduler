#!/usr/bin/env bash
# uninstall.sh — Remove gpu-scheduler from the user environment.
#
# Stops the daemon if running, then removes:
#   - ~/.local/bin/gpu-{scheduler,enqueue,delete,status}
#   - ~/.gpu-scheduler/lib/
#
# The state directories (queue/, running/, done/, failed/, logs/, requests/)
# and config.json are preserved so you can reinstall without losing history.
# Pass --purge to remove everything.

set -euo pipefail

PURGE=0
for arg in "$@"; do
    [[ "$arg" == "--purge" ]] && PURGE=1
done

SCHED_HOME="${GPU_SCHEDULER_HOME:-${HOME}/.gpu-scheduler}"
BIN_DIR="${HOME}/.local/bin"

echo "==> Stopping dispatcher (if running)..."
"${BIN_DIR}/gpu-scheduler" stop 2>/dev/null || true

echo "==> Removing CLI binaries from ${BIN_DIR}..."
for script in gpu-scheduler gpu-enqueue gpu-delete gpu-status; do
    rm -f "${BIN_DIR}/${script}"
    echo "    removed: ${BIN_DIR}/${script}"
done

echo "==> Removing library from ${SCHED_HOME}/lib/..."
rm -rf "${SCHED_HOME}/lib"
rm -f "${SCHED_HOME}/dispatcher.sock"

if [[ "${PURGE}" -eq 1 ]]; then
    echo "==> --purge: removing all of ${SCHED_HOME}/"
    rm -rf "${SCHED_HOME}"
    echo "==> Purge complete."
else
    echo ""
    echo "==> Uninstall complete (state and config preserved at ${SCHED_HOME}/)."
    echo "    Run with --purge to also remove state and config."
fi
