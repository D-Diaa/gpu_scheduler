"""
proc.py — Process liveness, identity verification, and process-tree control.

Uses Linux /proc when available to detect zombie processes, discover child
processes across sub-shells, and verify process start times against PID reuse.
"""

import os
import signal
import subprocess
import time
from pathlib import Path


def read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """Return ``(state, ppid, starttime)`` from ``/proc/<pid>/stat``, or None."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text()
        fields = raw.rsplit(")", 1)[1].split()
        return fields[0], int(fields[1]), int(fields[19])
    except Exception:
        return None


def process_starttime(pid: int | None) -> int | None:
    """Return the kernel start-time tick for *pid*, or None if unavailable."""
    if not pid:
        return None
    stat = read_proc_stat(int(pid))
    return stat[2] if stat is not None else None


def pid_matches_cmdline(pid: int, needle: str) -> bool:
    """True if ``/proc/<pid>/cmdline`` exists and contains *needle*."""
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00", b" ")
        return needle.encode("utf-8") in cmd
    except OSError:
        return False


def process_alive(pid: int | None, *, expected_starttime: int | None = None) -> bool:
    """Return True if *pid* is alive, non-zombie, and matches *expected_starttime*."""
    if not pid:
        return False
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    try:
        os.kill(pid_int, 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True

    stat = read_proc_stat(pid_int)
    if stat is not None:
        state, _ppid, starttime = stat
        if state == "Z":
            return False
        if expected_starttime is not None and starttime != expected_starttime:
            return False
    return True


def proc_ppid_map() -> dict[int, int]:
    """Return a best-effort ``pid -> ppid`` map from ``/proc``."""
    by_pid: dict[int, int] = {}
    proc_dir = Path("/proc")
    if not proc_dir.exists():
        return by_pid
    try:
        entries = list(proc_dir.iterdir())
    except OSError:
        return by_pid
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            by_pid[int(entry.name)] = int(fields[1])
        except Exception:
            continue
    return by_pid


def process_tree_pids(
    root_pid: int,
    known_pids: set[int] | None = None,
    *,
    ppid_map: dict[int, int] | None = None,
) -> set[int]:
    """Return *root_pid* and all known descendants visible in ``/proc``.

    Callers polling several kills in one tick can pass a shared *ppid_map*
    from :func:`proc_ppid_map` to avoid redundant ``/proc`` scans.
    """
    roots = {int(root_pid)}
    if known_pids:
        roots.update(int(pid) for pid in known_pids if pid)

    if ppid_map is None:
        ppid_map = proc_ppid_map()

    by_parent: dict[int, list[int]] = {}
    for pid, ppid in ppid_map.items():
        by_parent.setdefault(ppid, []).append(pid)

    tree = set(roots)
    frontier = list(roots)
    while frontier:
        parent = frontier.pop()
        for child in by_parent.get(parent, []):
            if child not in tree:
                tree.add(child)
                frontier.append(child)
    return tree


def alive_processes(
    pids: set[int],
    *,
    starttimes: dict[int, int | None] | None = None,
) -> set[int]:
    """Filter *pids* to those still alive (and matching *starttimes* if given)."""
    if starttimes is None:
        return {pid for pid in pids if process_alive(pid)}
    return {
        pid for pid in pids
        if process_alive(pid, expected_starttime=starttimes.get(pid))
    }


def record_pid_starttimes(
    pids: set[int],
    starttimes: dict[int, int | None],
) -> set[int]:
    """Update *starttimes* for newly discovered *pids* and return live PIDs only.

    Prunes PIDs that have exited (or whose start time changed due to PID reuse)
    so long-running kill loops never signal unrelated recycled processes.
    """
    live: set[int] = set()
    for pid in pids:
        if pid in starttimes:
            if process_alive(pid, expected_starttime=starttimes[pid]):
                live.add(pid)
            else:
                starttimes.pop(pid, None)
        else:
            if process_alive(pid):
                starttimes[pid] = process_starttime(pid)
                live.add(pid)
    return live


def signal_process_tree(root_pid: int, pids: set[int], sig: int) -> None:
    """Signal a process tree, including process groups created inside it."""
    current_pid = os.getpid()
    current_pgid = os.getpgrp()

    pgids: set[int] = set()
    for pid in pids:
        if pid == current_pid:
            continue
        try:
            pgid = os.getpgid(pid)
        except (ProcessLookupError, OSError):
            continue
        # The scheduler starts task roots in their own session, so the root
        # process group catches normal subprocesses. If a child created another
        # group whose leader is in this tree, signal that group as well.
        if pid == root_pid or pgid in pids:
            pgids.add(pgid)

    for pgid in sorted(pgids):
        if pgid == current_pgid:
            continue
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, OSError):
            pass

    for pid in sorted(pids, reverse=True):
        if pid == current_pid:
            continue
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, OSError):
            pass


def terminate_process_group(proc: subprocess.Popen, sig: int) -> None:
    """Send *sig* to *proc*'s process group, falling back to direct signaling."""
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.send_signal(sig)
        except Exception:
            pass


def kill_process_tree(
    pid: int,
    *,
    term_timeout: float = 8.0,
    expected_starttime: int | None = None,
) -> None:
    """Terminate a process and descendants, escalating to SIGKILL after timeout."""
    if not pid:
        return
    root_pid = int(pid)
    if not process_alive(root_pid, expected_starttime=expected_starttime):
        return

    starttimes: dict[int, int | None] = {
        root_pid: expected_starttime if expected_starttime is not None else process_starttime(root_pid),
    }
    known = record_pid_starttimes(process_tree_pids(root_pid), starttimes)
    if not known:
        return

    signal_process_tree(root_pid, known, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, term_timeout)
    while time.monotonic() < deadline:
        known = record_pid_starttimes(process_tree_pids(root_pid, known), starttimes)
        if not known:
            return
        signal_process_tree(root_pid, known, signal.SIGTERM)
        time.sleep(0.2)

    known = record_pid_starttimes(process_tree_pids(root_pid, known), starttimes)
    if known:
        signal_process_tree(root_pid, known, signal.SIGKILL)
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            known = record_pid_starttimes(process_tree_pids(root_pid, known), starttimes)
            if not known:
                return
            time.sleep(0.1)


def kill_proc_group(pid: int, *, term_timeout: float = 8.0) -> None:
    """Backward-compatible wrapper for process-tree termination."""
    kill_process_tree(pid, term_timeout=term_timeout)
