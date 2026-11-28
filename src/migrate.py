"""
migrate.py — Automatic one-time v1 JSON state -> v2 SQLite (state.db) migration.

Scans legacy ~/.gpu-scheduler/{running,done,failed,queue}/*.json directories,
imports all valid task records into state.db inside a single atomic transaction
(guarded by migrate.lock), synthesizes initial attempt & migration event rows,
and moves the legacy JSON directories into legacy-json-backup/<timestamp>/.
"""

from __future__ import annotations

import fcntl
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from store import TaskStore
from tasks import is_cpu_task, iso_now, safe_priority, task_gpu_indices

LEGACY_STATE_DIRS = ("running", "done", "failed", "queue")


def has_legacy_json_state(scheduler_home: Path) -> bool:
    """Return True if any legacy state directory contains *.json files."""
    for name in LEGACY_STATE_DIRS:
        d = scheduler_home / name
        if not d.is_dir():
            continue
        try:
            for p in d.iterdir():
                if p.name.endswith(".json") and not p.name.startswith("."):
                    return True
        except OSError:
            continue
    return False


def _collect_legacy_records(scheduler_home: Path) -> tuple[list[tuple[str, dict]], int]:
    """Read legacy JSON state dirs in precedence order: running > done > failed > queue."""
    seen: set[str] = set()
    records: list[tuple[str, dict]] = []
    skipped = 0

    for state in LEGACY_STATE_DIRS:
        d = scheduler_home / state
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                data = json.loads(p.read_text())
            except Exception:
                skipped += 1
                continue
            if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
                skipped += 1
                continue
            tid = data["id"]
            if tid in seen:
                continue
            seen.add(tid)
            records.append((state, data))
    return records, skipped


def migrate_v1_json_to_sqlite(
    scheduler_home: Path,
    db_path: Path,
    *,
    dry_run: bool = False,
    log: logging.Logger | None = None,
) -> dict:
    """Import legacy v1 JSON directories into *db_path* and archive them.

    Safe to invoke concurrently: uses an exclusive flock on ``migrate.lock``.
    """
    scheduler_home.mkdir(parents=True, exist_ok=True)
    lock_path = scheduler_home / "migrate.lock"
    with open(lock_path, "a") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if not has_legacy_json_state(scheduler_home):
                return {"migrated": 0, "skipped": 0, "backup_dir": None, "already_migrated": True}

            records, skipped = _collect_legacy_records(scheduler_home)
            if dry_run:
                counts = {s: 0 for s in LEGACY_STATE_DIRS}
                for state, _ in records:
                    counts[state] += 1
                return {
                    "migrated": len(records),
                    "skipped": skipped,
                    "by_state": counts,
                    "backup_dir": None,
                    "dry_run": True,
                }

            now = iso_now()
            counts = {s: 0 for s in LEGACY_STATE_DIRS}
            store = TaskStore(db_path, log=log)
            try:
                with store.write_tx() as cur:
                    for state, task in records:
                        tid = task["id"]
                        # Skip if already present (idempotent manual re-run).
                        if cur.execute("SELECT 1 FROM tasks WHERE id = ?", (tid,)).fetchone():
                            continue
                        gpu_indices = task_gpu_indices(task)
                        env_dict = task.get("env") if isinstance(task.get("env"), dict) else {}
                        metrics = task.get("gpu_metrics")
                        rc = task.get("returncode") if "returncode" in task else None
                        attempt_num = int(task.get("attempt", 0) or 0)
                        try:
                            gpu_count = 0 if is_cpu_task(task) else int(task.get("gpu_count", max(1, len(gpu_indices))))
                        except (TypeError, ValueError):
                            gpu_count = max(1, len(gpu_indices))

                        cur.execute(
                            """
                            INSERT INTO tasks (
                                id, state, script, workdir, env_json, priority, enqueue_time,
                                start_time, end_time, gpu_count, gpu_indices_json, cpu, exclusive,
                                timeout, max_retries, attempt, array_index, pid, pid_starttime,
                                returncode, failure_note, last_failure, gpu_metrics_json, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                tid,
                                state,
                                str(task.get("script", "")),
                                str(task.get("workdir", str(Path.home()))),
                                json.dumps(env_dict),
                                safe_priority(task),
                                str(task.get("enqueue_time") or task.get("start_time") or task.get("end_time") or now),
                                task.get("start_time"),
                                task.get("end_time"),
                                gpu_count,
                                json.dumps(gpu_indices),
                                1 if is_cpu_task(task) else 0,
                                1 if task.get("exclusive") is True else 0,
                                float(task["timeout"]) if task.get("timeout") is not None else None,
                                int(task.get("max_retries", 0) or 0),
                                attempt_num,
                                int(task["array_index"]) if task.get("array_index") is not None else None,
                                int(task["pid"]) if task.get("pid") is not None else None,
                                int(task["pid_starttime"]) if task.get("pid_starttime") is not None else None,
                                int(rc) if rc is not None else None,
                                task.get("failure_note") or None,
                                task.get("last_failure") or None,
                                json.dumps(metrics) if isinstance(metrics, dict) and metrics else None,
                                now,
                            ),
                        )
                        for dep_id in dict.fromkeys(task.get("depends_on") or []):
                            cur.execute(
                                "INSERT OR IGNORE INTO task_deps (task_id, dep_id) VALUES (?, ?)",
                                (tid, str(dep_id)),
                            )
                        if task.get("start_time"):
                            cur.execute(
                                """
                                INSERT INTO task_attempts (
                                    task_id, attempt_num, start_time, end_time, gpu_indices_json,
                                    pid, pid_starttime, returncode, failure_note, gpu_metrics_json
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    tid,
                                    attempt_num,
                                    task["start_time"],
                                    task.get("end_time"),
                                    json.dumps(gpu_indices),
                                    int(task["pid"]) if task.get("pid") is not None else None,
                                    int(task["pid_starttime"]) if task.get("pid_starttime") is not None else None,
                                    int(rc) if rc is not None else None,
                                    task.get("failure_note") or None,
                                    json.dumps(metrics) if isinstance(metrics, dict) and metrics else None,
                                ),
                            )
                        cur.execute(
                            "INSERT INTO task_events (task_id, ts, event, detail_json) VALUES (?, ?, ?, ?)",
                            (tid, now, "migrated_from_v1", json.dumps({"state": state})),
                        )
                        counts[state] += 1
            finally:
                store.close()

            # Archive legacy JSON directories so they cannot drift out of sync with state.db.
            stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup_root = scheduler_home / "legacy-json-backup" / stamp
            backup_root.mkdir(parents=True, exist_ok=True)
            for name in LEGACY_STATE_DIRS:
                src_dir = scheduler_home / name
                if src_dir.is_dir():
                    dst_dir = backup_root / name
                    if dst_dir.exists():
                        shutil.rmtree(dst_dir)
                    shutil.move(str(src_dir), str(dst_dir))

            migrated_total = sum(counts.values())
            if log:
                log.info(
                    "Auto-migrated %d v1 JSON task(s) into %s (skipped=%d); archived legacy dirs to %s.",
                    migrated_total, db_path, skipped, backup_root,
                )
            return {
                "migrated": migrated_total,
                "skipped": skipped,
                "by_state": counts,
                "backup_dir": str(backup_root),
            }
        finally:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def maybe_auto_migrate(
    scheduler_home: Path,
    db_path: Path,
    *,
    log: logging.Logger | None = None,
) -> dict | None:
    """Fast-path check: migrate v1 JSON dirs once when state.db does not exist yet."""
    if db_path.exists():
        return None
    if not has_legacy_json_state(scheduler_home):
        return None
    return migrate_v1_json_to_sqlite(scheduler_home, db_path, dry_run=False, log=log)
