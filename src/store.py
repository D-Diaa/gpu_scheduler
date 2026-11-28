"""
store.py — SQLite (WAL) state backend and transactional query engine for v2.

Replaces per-task JSON state directories (queue/, running/, done/, failed/)
with a single transactional SQLite database (state.db) storing:
  - tasks            : authoritative task state & metadata
  - task_deps        : normalized dependency edges for O(log N) cascades & GC
  - task_attempts    : per-attempt execution history (GPUs, rc, metrics)
  - task_events      : chronological lifecycle audit trail
  - schema_migrations: versioned schema tracking

Automatically uses WAL mode on local filesystems and falls back cleanly to
DELETE rollback journal mode on NFS/network filesystems where -shm mmap is
unsafe. Supports GPU_SCHEDULER_DB and config['db_path'] overrides.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tasks import is_cpu_task, iso_now, parse_iso, safe_priority, task_gpu_indices

SCHEMA_VERSION = 2

NETWORK_FS_TYPES = frozenset({
    "nfs",
    "nfs4",
    "cifs",
    "smb",
    "smb3",
    "smbfs",
    "9p",
    "fuse.sshfs",
    "fuse.s3fs",
    "fuse.gcsfuse",
    "glusterfs",
    "lustre",
    "ceph",
    "afs",
    "ncpfs",
    "davfs",
})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id               TEXT PRIMARY KEY,
    state            TEXT NOT NULL CHECK (state IN ('queue', 'running', 'done', 'failed')),
    script           TEXT NOT NULL,
    workdir          TEXT NOT NULL,
    env_json         TEXT NOT NULL DEFAULT '{}',
    priority         INTEGER NOT NULL DEFAULT 0,
    enqueue_time     TEXT NOT NULL,
    start_time       TEXT,
    end_time         TEXT,
    gpu_count        INTEGER NOT NULL DEFAULT 1,
    gpu_indices_json TEXT NOT NULL DEFAULT '[]',
    cpu              INTEGER NOT NULL DEFAULT 0,
    exclusive        INTEGER NOT NULL DEFAULT 0,
    timeout          REAL,
    max_retries      INTEGER NOT NULL DEFAULT 0,
    attempt          INTEGER NOT NULL DEFAULT 0,
    array_index      INTEGER,
    pid              INTEGER,
    pid_starttime    INTEGER,
    returncode       INTEGER,
    failure_note     TEXT,
    last_failure     TEXT,
    gpu_metrics_json TEXT,
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_queue_order
    ON tasks (state, priority, enqueue_time, id)
    WHERE state = 'queue';

CREATE INDEX IF NOT EXISTS idx_tasks_state_end
    ON tasks (state, end_time DESC, id DESC)
    WHERE state IN ('done', 'failed');

CREATE INDEX IF NOT EXISTS idx_tasks_state_start
    ON tasks (state, start_time, id)
    WHERE state = 'running';

CREATE INDEX IF NOT EXISTS idx_tasks_script
    ON tasks (script, end_time DESC);

CREATE TABLE IF NOT EXISTS task_deps (
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    dep_id  TEXT NOT NULL,
    PRIMARY KEY (task_id, dep_id)
);

CREATE INDEX IF NOT EXISTS idx_task_deps_dep_id
    ON task_deps (dep_id);

CREATE TABLE IF NOT EXISTS task_attempts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id          TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    attempt_num      INTEGER NOT NULL,
    start_time       TEXT NOT NULL,
    end_time         TEXT,
    gpu_indices_json TEXT NOT NULL DEFAULT '[]',
    pid              INTEGER,
    pid_starttime    INTEGER,
    returncode       INTEGER,
    failure_note     TEXT,
    gpu_metrics_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_task_attempts_task
    ON task_attempts (task_id, attempt_num);

CREATE TABLE IF NOT EXISTS task_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    ts          TEXT NOT NULL,
    event       TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_task_events_task
    ON task_events (task_id, id);
"""

_SCHEMA_V2_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS task_tags (
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    tag     TEXT NOT NULL,
    PRIMARY KEY (task_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_task_tags_tag
    ON task_tags (tag, task_id);

CREATE TABLE IF NOT EXISTS task_groups (
    id          TEXT PRIMARY KEY,
    max_running INTEGER,
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_group
    ON tasks (group_id, state)
    WHERE group_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_tasks_name
    ON tasks (name)
    WHERE name IS NOT NULL;
"""

_V2_TASK_COLUMNS = (
    ("name", "TEXT"),
    ("group_id", "TEXT"),
    ("vram_mb", "INTEGER"),
)


def resolve_db_path(scheduler_home: Path, cfg: dict | None = None) -> Path:
    """Resolve SQLite DB path: GPU_SCHEDULER_DB > config['db_path'] > state.db."""
    env_override = os.environ.get("GPU_SCHEDULER_DB", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    if isinstance(cfg, dict):
        cfg_path = cfg.get("db_path")
        if isinstance(cfg_path, str) and cfg_path.strip():
            return Path(cfg_path.strip()).expanduser()
    return scheduler_home / "state.db"


def detect_network_filesystem(path: Path) -> str | None:
    """Return the network filesystem type hosting *path*, or None if local."""
    mounts_file = Path("/proc/mounts")
    if not mounts_file.exists():
        return None
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    target = str(resolved)
    best_mount = ""
    best_fstype = ""
    try:
        for line in mounts_file.read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            mountpoint = parts[1].replace("\\040", " ")
            fstype = parts[2].lower()
            if target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/"):
                if len(mountpoint) >= len(best_mount):
                    best_mount = mountpoint
                    best_fstype = fstype
    except OSError:
        return None
    if best_fstype in NETWORK_FS_TYPES or best_fstype.startswith(("nfs", "cifs", "smb")):
        return best_fstype
    return None


def _prefix_upper_bound(prefix: str) -> str:
    """Return the exclusive lexicographic upper bound for ``id >= prefix``."""
    return prefix[:-1] + chr(ord(prefix[-1]) + 1)


def _loads_json(text: str | None, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def _row_to_task(
    row: sqlite3.Row,
    deps: list[str] | None = None,
    tags: list[str] | None = None,
    max_running: int | None = None,
) -> dict:
    """Convert a SQLite ``tasks`` row into the canonical task dictionary."""
    task: dict = {
        "id": row["id"],
        "script": row["script"],
        "workdir": row["workdir"],
        "env": _loads_json(row["env_json"], {}),
        "priority": int(row["priority"]),
        "enqueue_time": row["enqueue_time"],
        "gpu_count": int(row["gpu_count"]),
    }
    cols = row.keys()
    if "name" in cols and row["name"]:
        task["name"] = row["name"]
    if "group_id" in cols and row["group_id"]:
        task["group_id"] = row["group_id"]
    if "vram_mb" in cols and row["vram_mb"] is not None:
        task["vram_mb"] = int(row["vram_mb"])
    if tags:
        task["tags"] = list(tags)
    if max_running is not None and max_running > 0:
        task["max_running"] = int(max_running)
    if row["cpu"]:
        task["cpu"] = True
    if row["exclusive"]:
        task["exclusive"] = True
    if row["timeout"] is not None:
        task["timeout"] = float(row["timeout"])
    if row["max_retries"]:
        task["max_retries"] = int(row["max_retries"])
    if row["attempt"]:
        task["attempt"] = int(row["attempt"])
    if row["array_index"] is not None:
        task["array_index"] = int(row["array_index"])
    if deps:
        task["depends_on"] = list(deps)
    if row["start_time"] is not None:
        task["start_time"] = row["start_time"]
    if row["end_time"] is not None:
        task["end_time"] = row["end_time"]

    gpu_indices = _loads_json(row["gpu_indices_json"], [])
    if gpu_indices:
        task["gpu_indices"] = [int(i) for i in gpu_indices]
        task["gpu_index"] = int(gpu_indices[0])
    elif row["cpu"] and row["state"] != "queue":
        task["gpu_indices"] = []

    if row["pid"] is not None:
        task["pid"] = int(row["pid"])
    if row["pid_starttime"] is not None:
        task["pid_starttime"] = int(row["pid_starttime"])
    if row["returncode"] is not None:
        task["returncode"] = int(row["returncode"])
    if row["failure_note"]:
        task["failure_note"] = row["failure_note"]
    if row["last_failure"]:
        task["last_failure"] = row["last_failure"]
    metrics = _loads_json(row["gpu_metrics_json"], None)
    if isinstance(metrics, dict) and metrics:
        task["gpu_metrics"] = metrics
    return task


def _row_to_attempt(row: sqlite3.Row) -> dict:
    out: dict = {
        "attempt_num": int(row["attempt_num"]),
        "start_time": row["start_time"],
        "gpu_indices": _loads_json(row["gpu_indices_json"], []),
    }
    if row["end_time"] is not None:
        out["end_time"] = row["end_time"]
    if row["pid"] is not None:
        out["pid"] = int(row["pid"])
    if row["returncode"] is not None:
        out["returncode"] = int(row["returncode"])
    if row["failure_note"]:
        out["failure_note"] = row["failure_note"]
    metrics = _loads_json(row["gpu_metrics_json"], None)
    if isinstance(metrics, dict) and metrics:
        out["gpu_metrics"] = metrics
    return out


def _row_to_event(row: sqlite3.Row) -> dict:
    return {
        "ts": row["ts"],
        "event": row["event"],
        "detail": _loads_json(row["detail_json"], {}),
    }


class TaskStore:
    """Transactional SQLite store for all gpu-scheduler task state."""

    def __init__(
        self,
        db_path: Path,
        *,
        log: logging.Logger | None = None,
        busy_timeout_ms: int = 10000,
    ):
        self.db_path = Path(db_path)
        self.log = log
        self.busy_timeout_ms = busy_timeout_ms
        self.network_fs: str | None = None
        self.journal_mode: str = "wal"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.network_fs = detect_network_filesystem(self.db_path.parent)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,   # explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
        conn.execute("PRAGMA foreign_keys = ON")

        if self.network_fs is not None:
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute("PRAGMA synchronous = FULL")
            self.journal_mode = "delete"
            if self.log:
                self.log.warning(
                    "Database directory %s is on network filesystem (%s); "
                    "using DELETE rollback journal instead of WAL. Set GPU_SCHEDULER_DB "
                    "to a local path for best performance.",
                    self.db_path.parent,
                    self.network_fs,
                )
        else:
            try:
                mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0].lower()
                self.journal_mode = mode
                conn.execute("PRAGMA synchronous = NORMAL" if mode == "wal" else "PRAGMA synchronous = FULL")
            except sqlite3.OperationalError as exc:
                conn.execute("PRAGMA journal_mode = DELETE")
                conn.execute("PRAGMA synchronous = FULL")
                self.journal_mode = "delete"
                if self.log:
                    self.log.warning("Could not enable SQLite WAL (%s); falling back to DELETE journal.", exc)
        return conn

    def _init_schema(self) -> None:
        with self.write_tx() as cur:
            for stmt in _SCHEMA_SQL.split(";"):
                stmt = stmt.strip()
                if stmt:
                    cur.execute(stmt)
            cur.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (1, iso_now()),
            )
            # Forward migration v1 -> v2 (safe on both fresh and existing v2.0 DBs).
            existing_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(tasks)").fetchall()
            }
            for col_name, col_type in _V2_TASK_COLUMNS:
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE tasks ADD COLUMN {col_name} {col_type}")
            for stmt in _SCHEMA_V2_TABLES_SQL.split(";"):
                stmt = stmt.strip()
                if stmt:
                    cur.execute(stmt)
            cur.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, iso_now()),
            )

    def close(self, *, checkpoint: bool = False) -> None:
        if self._conn is None:
            return
        try:
            if checkpoint and self.journal_mode == "wal":
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.Error:
                    pass
            self._conn.close()
        finally:
            self._conn = None

    def __enter__(self) -> "TaskStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @contextmanager
    def write_tx(self):
        """Execute a ``BEGIN IMMEDIATE`` write transaction with lock retry."""
        deadline = time.monotonic() + (self.busy_timeout_ms / 1000.0)
        while True:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and time.monotonic() < deadline:
                    time.sleep(random.uniform(0.005, 0.03))
                    continue
                raise
        cur = self._conn.cursor()
        try:
            yield cur
            self._conn.execute("COMMIT")
        except Exception:
            try:
                self._conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def data_version(self) -> int:
        """Cheap PRAGMA data_version counter that changes whenever another connection writes."""
        row = self._conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _deps_for_tasks(self, cur: sqlite3.Cursor, task_ids: list[str]) -> dict[str, list[str]]:
        if not task_ids:
            return {}
        by_task: dict[str, list[str]] = defaultdict(list)
        # SQLite parameter limit safety: chunk at 900.
        for start in range(0, len(task_ids), 900):
            chunk = task_ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = cur.execute(
                f"SELECT task_id, dep_id FROM task_deps WHERE task_id IN ({placeholders}) ORDER BY rowid",
                chunk,
            ).fetchall()
            for r in rows:
                by_task[r["task_id"]].append(r["dep_id"])
        return by_task

    def _tags_for_tasks(self, cur: sqlite3.Cursor, task_ids: list[str]) -> dict[str, list[str]]:
        if not task_ids:
            return {}
        by_task: dict[str, list[str]] = defaultdict(list)
        for start in range(0, len(task_ids), 900):
            chunk = task_ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = cur.execute(
                f"SELECT task_id, tag FROM task_tags WHERE task_id IN ({placeholders}) ORDER BY tag ASC",
                chunk,
            ).fetchall()
            for r in rows:
                by_task[r["task_id"]].append(r["tag"])
        return by_task

    def _group_limits_for_ids(self, cur: sqlite3.Cursor, group_ids: list[str]) -> dict[str, int]:
        unique = [g for g in dict.fromkeys(group_ids) if g]
        if not unique:
            return {}
        limits: dict[str, int] = {}
        for start in range(0, len(unique), 900):
            chunk = unique[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = cur.execute(
                f"SELECT id, max_running FROM task_groups WHERE id IN ({placeholders}) AND max_running IS NOT NULL",
                chunk,
            ).fetchall()
            for r in rows:
                if r["max_running"] is not None and int(r["max_running"]) > 0:
                    limits[r["id"]] = int(r["max_running"])
        return limits

    def _hydrate_rows(self, cur: sqlite3.Cursor, rows: list[sqlite3.Row]) -> list[dict]:
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        deps_map = self._deps_for_tasks(cur, ids)
        tags_map = self._tags_for_tasks(cur, ids)
        group_ids = [r["group_id"] for r in rows if r["group_id"]]
        limits_map = self._group_limits_for_ids(cur, group_ids)
        return [
            _row_to_task(
                r,
                deps_map.get(r["id"]),
                tags_map.get(r["id"]),
                limits_map.get(r["group_id"]) if r["group_id"] else None,
            )
            for r in rows
        ]

    @staticmethod
    def _log_event(cur: sqlite3.Cursor, task_id: str, event: str, detail: dict | None = None, ts: str | None = None) -> None:
        cur.execute(
            "INSERT INTO task_events (task_id, ts, event, detail_json) VALUES (?, ?, ?, ?)",
            (task_id, ts or iso_now(), event, json.dumps(detail or {})),
        )

    @staticmethod
    def _close_open_attempts(
        cur: sqlite3.Cursor,
        task_id: str,
        *,
        end_time: str,
        returncode: int | None = None,
        failure_note: str | None = None,
        gpu_metrics: dict | None = None,
    ) -> None:
        metrics_json = json.dumps(gpu_metrics) if gpu_metrics else None
        cur.execute(
            """
            UPDATE task_attempts
               SET end_time = ?,
                   returncode = COALESCE(?, returncode),
                   failure_note = COALESCE(?, failure_note),
                   gpu_metrics_json = COALESCE(?, gpu_metrics_json)
             WHERE task_id = ? AND end_time IS NULL
            """,
            (end_time, returncode, failure_note or None, metrics_json, task_id),
        )

    # ── Enqueue / Insert ──────────────────────────────────────────────────────

    def enqueue_tasks(self, tasks: list[dict], *, event: str = "enqueued") -> list[str]:
        """Insert one or more queued tasks (e.g. a full job array) atomically."""
        if not tasks:
            return []
        now = iso_now()
        ids: list[str] = []
        with self.write_tx() as cur:
            seen_groups: dict[str, int | None] = {}
            for task in tasks:
                task_id = str(task["id"])
                if not task_id or "/" in task_id or "\\" in task_id or task_id in {".", ".."}:
                    raise ValueError(f"invalid task id: {task_id!r}")
                state = task.get("_state", "queue")
                gpu_indices = task_gpu_indices(task)
                env_dict = task.get("env") or {}
                metrics = task.get("gpu_metrics")
                raw_name = task.get("name")
                name_val = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
                raw_group = task.get("group_id")
                group_val = str(raw_group).strip() if isinstance(raw_group, str) and raw_group.strip() else None
                vram_val = None
                if not is_cpu_task(task) and task.get("vram_mb") is not None:
                    vram_val = int(task["vram_mb"])
                raw_limit = task.get("max_running")
                limit_val = int(raw_limit) if raw_limit is not None else None
                if group_val:
                    prev = seen_groups.get(group_val)
                    if limit_val is not None or group_val not in seen_groups:
                        seen_groups[group_val] = limit_val if limit_val is not None else prev

                cur.execute(
                    """
                    INSERT INTO tasks (
                        id, state, script, workdir, env_json, priority, enqueue_time,
                        start_time, end_time, gpu_count, gpu_indices_json, cpu, exclusive,
                        timeout, max_retries, attempt, array_index, pid, pid_starttime,
                        returncode, failure_note, last_failure, gpu_metrics_json, updated_at,
                        name, group_id, vram_mb
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        state,
                        str(task.get("script", "")),
                        str(task.get("workdir", str(Path.home()))),
                        json.dumps(env_dict if isinstance(env_dict, dict) else {}),
                        safe_priority(task),
                        str(task.get("enqueue_time") or now),
                        task.get("start_time"),
                        task.get("end_time"),
                        0 if is_cpu_task(task) else int(task.get("gpu_count", 1)),
                        json.dumps(gpu_indices),
                        1 if is_cpu_task(task) else 0,
                        1 if task.get("exclusive") is True else 0,
                        float(task["timeout"]) if task.get("timeout") is not None else None,
                        int(task.get("max_retries", 0) or 0),
                        int(task.get("attempt", 0) or 0),
                        int(task["array_index"]) if task.get("array_index") is not None else None,
                        int(task["pid"]) if task.get("pid") is not None else None,
                        int(task["pid_starttime"]) if task.get("pid_starttime") is not None else None,
                        int(task["returncode"]) if "returncode" in task and task["returncode"] is not None else None,
                        task.get("failure_note") or None,
                        task.get("last_failure") or None,
                        json.dumps(metrics) if isinstance(metrics, dict) and metrics else None,
                        now,
                        name_val,
                        group_val,
                        vram_val,
                    ),
                )
                deps = task.get("depends_on") or []
                for dep_id in dict.fromkeys(deps):
                    cur.execute(
                        "INSERT OR IGNORE INTO task_deps (task_id, dep_id) VALUES (?, ?)",
                        (task_id, str(dep_id)),
                    )
                tags = task.get("tags") or []
                for tag in dict.fromkeys(tags):
                    tag_s = str(tag).strip()
                    if tag_s:
                        cur.execute(
                            "INSERT OR IGNORE INTO task_tags (task_id, tag) VALUES (?, ?)",
                            (task_id, tag_s),
                        )
                ev_detail: dict = {
                    "priority": safe_priority(task),
                    "gpu_count": 0 if is_cpu_task(task) else int(task.get("gpu_count", 1)),
                }
                if task.get("array_index") is not None:
                    ev_detail["array_index"] = int(task["array_index"])
                if vram_val is not None:
                    ev_detail["vram_mb"] = vram_val
                if group_val:
                    ev_detail["group_id"] = group_val
                if name_val:
                    ev_detail["name"] = name_val
                if tags:
                    ev_detail["tags"] = sorted({str(t).strip() for t in tags if str(t).strip()})
                self._log_event(cur, task_id, event, ev_detail, ts=now)
                ids.append(task_id)

            for gid, max_run in seen_groups.items():
                if max_run is not None:
                    cur.execute(
                        """
                        INSERT INTO task_groups (id, max_running, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET max_running = excluded.max_running
                        """,
                        (gid, max_run, now),
                    )
                else:
                    cur.execute(
                        "INSERT OR IGNORE INTO task_groups (id, max_running, created_at) VALUES (?, NULL, ?)",
                        (gid, now),
                    )
        return ids

    # ── Reads & Queries ───────────────────────────────────────────────────────

    def get_task(self, task_id: str) -> dict | None:
        cur = self._conn.cursor()
        row = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        task = self._hydrate_rows(cur, [row])[0]
        task["_state"] = row["state"]
        return task

    def get_task_state(self, task_id: str) -> str | None:
        row = self._conn.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return str(row["state"]) if row is not None else None

    def get_task_history(self, task_id: str) -> tuple[dict, list[dict], list[dict]] | None:
        cur = self._conn.cursor()
        row = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        task = self._hydrate_rows(cur, [row])[0]
        task["_state"] = row["state"]
        attempt_rows = cur.execute(
            "SELECT * FROM task_attempts WHERE task_id = ? ORDER BY attempt_num ASC, id ASC",
            (task_id,),
        ).fetchall()
        event_rows = cur.execute(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id ASC",
            (task_id,),
        ).fetchall()
        return task, [_row_to_attempt(r) for r in attempt_rows], [_row_to_event(r) for r in event_rows]

    def task_exists(self, task_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return row is not None

    def all_task_ids(self, *, states: tuple[str, ...] | None = None) -> set[str]:
        if states:
            placeholders = ",".join("?" for _ in states)
            rows = self._conn.execute(
                f"SELECT id FROM tasks WHERE state IN ({placeholders})",
                states,
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT id FROM tasks").fetchall()
        return {r["id"] for r in rows}

    def resolve_task_id_prefix(
        self,
        prefix: str,
        *,
        states: tuple[str, ...] | None = None,
    ) -> str:
        prefix = str(prefix).strip()
        if not prefix:
            raise ValueError("empty task ID")
        upper = _prefix_upper_bound(prefix)
        if states:
            placeholders = ",".join("?" for _ in states)
            rows = self._conn.execute(
                f"SELECT id FROM tasks WHERE id >= ? AND id < ? AND state IN ({placeholders}) ORDER BY id",
                (prefix, upper, *states),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id FROM tasks WHERE id >= ? AND id < ? ORDER BY id",
                (prefix, upper),
            ).fetchall()
        matches = [r["id"] for r in rows]
        if not matches:
            raise LookupError(f"task not found: {prefix}")
        if len(matches) > 1:
            # Exact match wins if one prefix happens to equal a full ID.
            if prefix in matches:
                return prefix
            raise ValueError(f"ambiguous task prefix {prefix!r}: {', '.join(matches)}")
        return matches[0]

    def count_by_state(self) -> dict[str, int]:
        counts = {"queue": 0, "running": 0, "done": 0, "failed": 0}
        for row in self._conn.execute("SELECT state, COUNT(*) AS n FROM tasks GROUP BY state"):
            counts[row["state"]] = int(row["n"])
        return counts

    def list_tasks(
        self,
        state: str,
        *,
        limit: int | None = None,
        script: str | None = None,
        since: str | None = None,
        group: str | None = None,
        tag: str | None = None,
    ) -> list[dict]:
        clauses = ["state = ?"]
        params: list = [state]
        if script:
            clauses.append("INSTR(script, ?) > 0")
            params.append(script)
        if since:
            time_col = "end_time" if state in ("done", "failed") else ("start_time" if state == "running" else "enqueue_time")
            clauses.append(f"COALESCE({time_col}, enqueue_time) >= ?")
            params.append(since)
        if group:
            clauses.append("group_id = ?")
            params.append(group)
        if tag:
            clauses.append("EXISTS (SELECT 1 FROM task_tags tg WHERE tg.task_id = tasks.id AND tg.tag = ?)")
            params.append(tag)

        if state == "queue":
            order = "priority ASC, enqueue_time ASC, id ASC"
        elif state == "running":
            order = "start_time ASC, id ASC"
        else:
            order = "end_time DESC, id DESC"

        sql = f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY {order}"
        if limit is not None:
            if limit <= 0:
                return []
            sql += " LIMIT ?"
            params.append(int(limit))

        cur = self._conn.cursor()
        rows = cur.execute(sql, params).fetchall()
        return self._hydrate_rows(cur, rows)

    def get_group_limits(self) -> dict[str, int]:
        """Return ``{group_id: max_running}`` for all groups with an active concurrency cap."""
        rows = self._conn.execute(
            "SELECT id, max_running FROM task_groups WHERE max_running IS NOT NULL AND max_running > 0"
        ).fetchall()
        return {str(r["id"]): int(r["max_running"]) for r in rows}

    def set_group_limit(self, group_id: str, max_running: int | None) -> bool:
        """Set or clear a group's max_running cap. Returns False if group does not exist."""
        gid = str(group_id).strip()
        if not gid:
            raise ValueError("empty group ID")
        if max_running is not None and int(max_running) < 1:
            raise ValueError("max_running must be >= 1")
        now = iso_now()
        with self.write_tx() as cur:
            exists = cur.execute(
                "SELECT 1 FROM task_groups WHERE id = ? UNION SELECT 1 FROM tasks WHERE group_id = ? LIMIT 1",
                (gid, gid),
            ).fetchone()
            if exists is None:
                return False
            cur.execute(
                """
                INSERT INTO task_groups (id, max_running, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET max_running = excluded.max_running
                """,
                (gid, int(max_running) if max_running is not None else None, now),
            )
            return True

    def list_groups(self) -> list[dict]:
        """Return per-group summary rows (counts by state, max_running, tags)."""
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT t.group_id,
                   SUM(CASE WHEN t.state = 'running' THEN 1 ELSE 0 END) AS running,
                   SUM(CASE WHEN t.state = 'queue'   THEN 1 ELSE 0 END) AS queue,
                   SUM(CASE WHEN t.state = 'done'    THEN 1 ELSE 0 END) AS done,
                   SUM(CASE WHEN t.state = 'failed'  THEN 1 ELSE 0 END) AS failed,
                   COUNT(*) AS total,
                   MIN(t.enqueue_time) AS first_enqueue,
                   MAX(t.updated_at) AS latest_update,
                   g.max_running AS max_running
              FROM tasks t
         LEFT JOIN task_groups g ON g.id = t.group_id
             WHERE t.group_id IS NOT NULL
             GROUP BY t.group_id
             ORDER BY MAX(t.updated_at) DESC, t.group_id ASC
            """
        ).fetchall()
        if not rows:
            return []
        tag_rows = cur.execute(
            """
            SELECT DISTINCT t.group_id, tg.tag
              FROM tasks t
              JOIN task_tags tg ON tg.task_id = t.id
             WHERE t.group_id IS NOT NULL
             ORDER BY tg.tag ASC
            """
        ).fetchall()
        tags_by_group: dict[str, list[str]] = defaultdict(list)
        for tr in tag_rows:
            tags_by_group[tr["group_id"]].append(tr["tag"])

        out: list[dict] = []
        for r in rows:
            gid = r["group_id"]
            out.append({
                "group_id": gid,
                "running": int(r["running"] or 0),
                "queue": int(r["queue"] or 0),
                "done": int(r["done"] or 0),
                "failed": int(r["failed"] or 0),
                "total": int(r["total"] or 0),
                "max_running": int(r["max_running"]) if r["max_running"] is not None else None,
                "tags": tags_by_group.get(gid, []),
                "first_enqueue": r["first_enqueue"],
                "latest_update": r["latest_update"],
            })
        return out

    @staticmethod
    def _filter_where(
        *,
        group: str | None = None,
        tag: str | None = None,
        states: tuple[str, ...] | None = None,
    ) -> tuple[str, list]:
        clauses: list[str] = []
        params: list = []
        if states:
            placeholders = ",".join("?" for _ in states)
            clauses.append(f"state IN ({placeholders})")
            params.extend(states)
        if group:
            clauses.append("group_id = ?")
            params.append(group)
        if tag:
            clauses.append("EXISTS (SELECT 1 FROM task_tags tg WHERE tg.task_id = tasks.id AND tg.tag = ?)")
            params.append(tag)
        if not clauses:
            raise ValueError("at least one filter (--group or --tag) is required")
        return " AND ".join(clauses), params

    def resolve_task_ids_by_filter(
        self,
        *,
        group: str | None = None,
        tag: str | None = None,
        states: tuple[str, ...] | None = None,
    ) -> list[str]:
        """Return task IDs matching *group* and/or *tag* (optionally filtered by *states*)."""
        where_sql, params = self._filter_where(group=group, tag=tag, states=states)
        rows = self._conn.execute(
            f"SELECT id FROM tasks WHERE {where_sql} ORDER BY priority ASC, enqueue_time ASC, id ASC",
            params,
        ).fetchall()
        return [r["id"] for r in rows]

    def dependency_status_sets(self, dep_ids: set[str]) -> tuple[set[str], set[str], set[str]]:
        """Return ``(done_ids, failed_ids, known_ids)`` for only the referenced *dep_ids*."""
        done_ids: set[str] = set()
        failed_ids: set[str] = set()
        known_ids: set[str] = set()
        if not dep_ids:
            return done_ids, failed_ids, known_ids
        dep_list = list(dep_ids)
        for start in range(0, len(dep_list), 900):
            chunk = dep_list[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT id, state FROM tasks WHERE id IN ({placeholders})",
                chunk,
            ).fetchall()
            for r in rows:
                tid = r["id"]
                st = r["state"]
                known_ids.add(tid)
                if st == "done":
                    done_ids.add(tid)
                elif st == "failed":
                    failed_ids.add(tid)
        return done_ids, failed_ids, known_ids

    def highest_ready_priority_tasks(
        self,
        exclude_ids: set[str] | frozenset[str] = frozenset(),
        exclude_groups: set[str] | frozenset[str] = frozenset(),
    ) -> list[dict]:
        """Return FIFO-ordered ready queued tasks for the best eligible priority bucket.

        Skips tasks in *exclude_ids* (already reserved) and tasks belonging to
        any group in *exclude_groups* (at its ``max_running`` concurrency cap)
        so a capped high-priority group never starves lower-priority work.
        """
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT t.*
              FROM tasks t
             WHERE t.state = 'queue'
               AND NOT EXISTS (
                   SELECT 1
                     FROM task_deps d
                LEFT JOIN tasks dep ON dep.id = d.dep_id
                    WHERE d.task_id = t.id
                      AND (dep.id IS NULL OR dep.state != 'done')
               )
             ORDER BY t.priority ASC, t.enqueue_time ASC, t.id ASC
            """
        ).fetchall()
        ready_rows: list[sqlite3.Row] = []
        target_prio: int | None = None
        for r in rows:
            if r["id"] in exclude_ids:
                continue
            gid = r["group_id"]
            if gid and gid in exclude_groups:
                continue
            prio = int(r["priority"])
            if target_prio is None:
                target_prio = prio
            elif prio != target_prio:
                break
            ready_rows.append(r)
        return self._hydrate_rows(cur, ready_rows)

    # ── State Transitions (Dispatcher + Offline CLI) ──────────────────────────

    def claim_for_running(
        self,
        task_id: str,
        *,
        start_time: str,
        gpu_indices: list[int],
        gpu_count: int,
        cpu: bool,
        pid: int,
        pid_starttime: int | None,
    ) -> dict | None:
        """Atomically move a queued task to running and open a task_attempts row."""
        now = iso_now()
        with self.write_tx() as cur:
            row = cur.execute(
                "SELECT * FROM tasks WHERE id = ? AND state = 'queue'",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            attempt_num = int(row["attempt"] or 0)
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'running',
                       start_time = ?,
                       end_time = NULL,
                       gpu_count = ?,
                       gpu_indices_json = ?,
                       cpu = ?,
                       pid = ?,
                       pid_starttime = ?,
                       returncode = NULL,
                       failure_note = NULL,
                       gpu_metrics_json = NULL,
                       updated_at = ?
                 WHERE id = ? AND state = 'queue'
                """,
                (
                    start_time,
                    int(gpu_count),
                    json.dumps([int(i) for i in gpu_indices]),
                    1 if cpu else 0,
                    int(pid),
                    int(pid_starttime) if pid_starttime is not None else None,
                    now,
                    task_id,
                ),
            )
            cur.execute(
                """
                INSERT INTO task_attempts (
                    task_id, attempt_num, start_time, gpu_indices_json, pid, pid_starttime
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    attempt_num,
                    start_time,
                    json.dumps([int(i) for i in gpu_indices]),
                    int(pid),
                    int(pid_starttime) if pid_starttime is not None else None,
                ),
            )
            self._log_event(
                cur,
                task_id,
                "started",
                {"gpu_indices": gpu_indices, "pid": int(pid), "attempt": attempt_num},
                ts=start_time,
            )
            updated = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._hydrate_rows(cur, [updated])[0]

    def finalize_task(
        self,
        task_id: str,
        *,
        returncode: int | None,
        note: str = "",
        gpu_metrics: dict | None = None,
        event: str | None = None,
    ) -> dict | None:
        """Transition a task to done (rc==0) or failed (rc!=0 / None)."""
        dest_state = "done" if returncode == 0 else "failed"
        end_time = iso_now()
        metrics_json = json.dumps(gpu_metrics) if isinstance(gpu_metrics, dict) and gpu_metrics else None
        event_name = event or ("done" if dest_state == "done" else ("killed" if returncode is None else "failed"))

        with self.write_tx() as cur:
            row = cur.execute("SELECT id FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            cur.execute(
                """
                UPDATE tasks
                   SET state = ?,
                       end_time = ?,
                       returncode = ?,
                       failure_note = ?,
                       gpu_metrics_json = COALESCE(?, gpu_metrics_json),
                       updated_at = ?
                 WHERE id = ?
                """,
                (dest_state, end_time, returncode, note or None, metrics_json, end_time, task_id),
            )
            self._close_open_attempts(
                cur,
                task_id,
                end_time=end_time,
                returncode=returncode,
                failure_note=note or None,
                gpu_metrics=gpu_metrics,
            )
            detail: dict = {}
            if returncode is not None:
                detail["returncode"] = returncode
            if note:
                detail["note"] = note
            if gpu_metrics:
                detail["gpu_metrics"] = gpu_metrics
            self._log_event(cur, task_id, event_name, detail, ts=end_time)
            updated = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._hydrate_rows(cur, [updated])[0]

    def requeue_task(
        self,
        task_id: str,
        *,
        fresh_enqueue_time: bool = False,
        reset_retries: bool = False,
        attempt: int | None = None,
        last_failure: str | None = None,
        event: str = "requeued",
        detail: dict | None = None,
        close_open_attempt: bool = False,
        attempt_rc: int | None = None,
        attempt_note: str = "",
        gpu_metrics: dict | None = None,
    ) -> dict | None:
        """Move a task back to state='queue', optionally closing an active attempt."""
        now = iso_now()
        with self.write_tx() as cur:
            row = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            if close_open_attempt:
                self._close_open_attempts(
                    cur,
                    task_id,
                    end_time=now,
                    returncode=attempt_rc,
                    failure_note=attempt_note or None,
                    gpu_metrics=gpu_metrics,
                )
            new_enqueue = now if fresh_enqueue_time else row["enqueue_time"]
            if reset_retries:
                new_attempt = 0
                new_last_failure = None
            else:
                new_attempt = int(attempt) if attempt is not None else int(row["attempt"] or 0)
                new_last_failure = last_failure if last_failure is not None else row["last_failure"]

            cur.execute(
                """
                UPDATE tasks
                   SET state = 'queue',
                       enqueue_time = ?,
                       start_time = NULL,
                       end_time = NULL,
                       gpu_indices_json = '[]',
                       pid = NULL,
                       pid_starttime = NULL,
                       returncode = NULL,
                       failure_note = NULL,
                       gpu_metrics_json = NULL,
                       attempt = ?,
                       last_failure = ?,
                       updated_at = ?
                 WHERE id = ?
                """,
                (new_enqueue, new_attempt, new_last_failure, now, task_id),
            )
            self._log_event(cur, task_id, event, detail or {}, ts=now)
            updated = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._hydrate_rows(cur, [updated])[0]

    def retry_failed_task(self, task_ref: str) -> tuple[str, dict]:
        """Move a failed task back to queue/ with fresh enqueue_time and reset retry budget."""
        now = iso_now()
        with self.write_tx() as cur:
            prefix = str(task_ref).strip()
            if not prefix:
                raise ValueError("empty task ID")
            upper = _prefix_upper_bound(prefix)
            rows = cur.execute(
                "SELECT id FROM tasks WHERE id >= ? AND id < ? AND state = 'failed' ORDER BY id",
                (prefix, upper),
            ).fetchall()
            matches = [r["id"] for r in rows]
            if not matches:
                raise LookupError(f"task not found: {prefix}")
            if len(matches) > 1 and prefix not in matches:
                raise ValueError(f"ambiguous task prefix {prefix!r}: {', '.join(matches)}")
            task_id = prefix if prefix in matches else matches[0]
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'queue',
                       enqueue_time = ?,
                       start_time = NULL,
                       end_time = NULL,
                       gpu_indices_json = '[]',
                       pid = NULL,
                       pid_starttime = NULL,
                       returncode = NULL,
                       failure_note = NULL,
                       gpu_metrics_json = NULL,
                       attempt = 0,
                       last_failure = NULL,
                       updated_at = ?
                 WHERE id = ? AND state = 'failed'
                """,
                (now, now, task_id),
            )
            self._log_event(cur, task_id, "retried", {}, ts=now)
            updated = cur.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_id, self._hydrate_rows(cur, [updated])[0]

    def retry_failed_by_filter(
        self,
        *,
        group: str | None = None,
        tag: str | None = None,
    ) -> list[str]:
        """Atomically retry all failed tasks matching *group* and/or *tag*."""
        where_sql, params = self._filter_where(group=group, tag=tag, states=("failed",))
        base = datetime.now(tz=timezone.utc)
        now = base.isoformat()
        with self.write_tx() as cur:
            rows = cur.execute(
                f"SELECT id FROM tasks WHERE {where_sql} ORDER BY priority ASC, enqueue_time ASC, id ASC",
                params,
            ).fetchall()
            ids = [r["id"] for r in rows]
            for seq, tid in enumerate(ids):
                enq = (base + timedelta(microseconds=seq)).isoformat()
                cur.execute(
                    """
                    UPDATE tasks
                       SET state = 'queue',
                           enqueue_time = ?,
                           start_time = NULL,
                           end_time = NULL,
                           gpu_indices_json = '[]',
                           pid = NULL,
                           pid_starttime = NULL,
                           returncode = NULL,
                           failure_note = NULL,
                           gpu_metrics_json = NULL,
                           attempt = 0,
                           last_failure = NULL,
                           updated_at = ?
                     WHERE id = ? AND state = 'failed'
                    """,
                    (enq, now, tid),
                )
                self._log_event(cur, tid, "retried", {"bulk": True}, ts=now)
            return ids

    def set_priority(self, task_ref: str, priority: int) -> tuple[str, int, int]:
        """Update a queued task's priority without changing its FIFO enqueue_time."""
        now = iso_now()
        new_prio = int(priority)
        with self.write_tx() as cur:
            prefix = str(task_ref).strip()
            if not prefix:
                raise ValueError("empty task ID")
            upper = _prefix_upper_bound(prefix)
            rows = cur.execute(
                "SELECT id, priority FROM tasks WHERE id >= ? AND id < ? AND state = 'queue' ORDER BY id",
                (prefix, upper),
            ).fetchall()
            if not rows:
                raise LookupError(f"task not found: {prefix}")
            if len(rows) > 1 and all(r["id"] != prefix for r in rows):
                raise ValueError(f"ambiguous task prefix {prefix!r}: {', '.join(r['id'] for r in rows)}")
            row = next((r for r in rows if r["id"] == prefix), rows[0])
            task_id = row["id"]
            old_prio = int(row["priority"])
            cur.execute(
                "UPDATE tasks SET priority = ?, updated_at = ? WHERE id = ? AND state = 'queue'",
                (new_prio, now, task_id),
            )
            self._log_event(cur, task_id, "priority_changed", {"old": old_prio, "new": new_prio}, ts=now)
            return task_id, old_prio, new_prio

    def set_priority_by_filter(
        self,
        priority: int,
        *,
        group: str | None = None,
        tag: str | None = None,
    ) -> list[tuple[str, int, int]]:
        """Atomically update priority for all queued tasks matching *group* and/or *tag*."""
        where_sql, params = self._filter_where(group=group, tag=tag, states=("queue",))
        now = iso_now()
        new_prio = int(priority)
        with self.write_tx() as cur:
            rows = cur.execute(
                f"SELECT id, priority FROM tasks WHERE {where_sql} ORDER BY id ASC",
                params,
            ).fetchall()
            updated: list[tuple[str, int, int]] = []
            for r in rows:
                tid = r["id"]
                old_prio = int(r["priority"])
                cur.execute(
                    "UPDATE tasks SET priority = ?, updated_at = ? WHERE id = ? AND state = 'queue'",
                    (new_prio, now, tid),
                )
                self._log_event(
                    cur, tid, "priority_changed", {"old": old_prio, "new": new_prio, "bulk": True}, ts=now
                )
                updated.append((tid, old_prio, new_prio))
            return updated

    def _cascade_fail_in_tx(
        self,
        cur: sqlite3.Cursor,
        seed_ids: set[str],
        *,
        reason_prefix: str,
        exclude_ids: set[str] = frozenset(),
    ) -> list[tuple[str, str]]:
        """Transitively cascade-fail queued tasks depending on *seed_ids* inside an open tx."""
        if not seed_ids:
            return []
        now = iso_now()
        bad = set(seed_ids)
        cascaded: list[tuple[str, str]] = []

        # Recursive CTE finds every reachable queued dependent in one SQL pass;
        # we then record each task's specific triggering dep(s) cleanly.
        placeholders = ",".join("?" for _ in bad)
        rows = cur.execute(
            f"""
            WITH RECURSIVE impacted(task_id, depth) AS (
                SELECT DISTINCT d.task_id, 1
                  FROM task_deps d
                  JOIN tasks t ON t.id = d.task_id
                 WHERE t.state = 'queue'
                   AND d.dep_id IN ({placeholders})
                UNION
                SELECT DISTINCT d.task_id, i.depth + 1
                  FROM task_deps d
                  JOIN tasks t ON t.id = d.task_id
                  JOIN impacted i ON d.dep_id = i.task_id
                 WHERE t.state = 'queue'
            )
            SELECT task_id, MIN(depth) AS d FROM impacted GROUP BY task_id ORDER BY d ASC, task_id ASC
            """,
            list(bad),
        ).fetchall()

        for r in rows:
            tid = r["task_id"]
            if tid in exclude_ids:
                continue
            dep_rows = cur.execute(
                "SELECT dep_id FROM task_deps WHERE task_id = ? ORDER BY rowid",
                (tid,),
            ).fetchall()
            hits = [dr["dep_id"] for dr in dep_rows if dr["dep_id"] in bad]
            note = f"{reason_prefix}: {', '.join(hits)}" if hits else reason_prefix
            cur.execute(
                """
                UPDATE tasks
                   SET state = 'failed',
                       end_time = ?,
                       returncode = -2,
                       failure_note = ?,
                       updated_at = ?
                 WHERE id = ? AND state = 'queue'
                """,
                (now, note, now, tid),
            )
            self._log_event(cur, tid, "cascade_failed", {"note": note}, ts=now)
            bad.add(tid)
            cascaded.append((tid, note))
        return cascaded

    def delete_queued_task(
        self,
        task_ref: str,
        *,
        exclude_cascade: set[str] = frozenset(),
    ) -> tuple[str, list[tuple[str, str]]]:
        """Atomically delete a queued task and transitively cascade-fail dependents."""
        prefix = str(task_ref).strip()
        if not prefix:
            raise ValueError("empty task ID")
        upper = _prefix_upper_bound(prefix)
        with self.write_tx() as cur:
            q_rows = cur.execute(
                "SELECT id FROM tasks WHERE id >= ? AND id < ? AND state = 'queue' ORDER BY id",
                (prefix, upper),
            ).fetchall()
            if not q_rows:
                r_rows = cur.execute(
                    "SELECT id FROM tasks WHERE id >= ? AND id < ? AND state = 'running' LIMIT 1",
                    (prefix, upper),
                ).fetchall()
                if r_rows:
                    raise PermissionError(f"{prefix}: task is currently RUNNING – cannot delete.")
                raise LookupError(f"{prefix}: not found in queue.")
            matches = [r["id"] for r in q_rows]
            if len(matches) > 1 and prefix not in matches:
                raise ValueError(f"{prefix}: ambiguous prefix, matches: {', '.join(matches)}")
            task_id = prefix if prefix in matches else matches[0]
            cur.execute("DELETE FROM tasks WHERE id = ? AND state = 'queue'", (task_id,))
            cascaded = self._cascade_fail_in_tx(
                cur,
                {task_id},
                reason_prefix="dependency deleted",
                exclude_ids=exclude_cascade,
            )
            return task_id, cascaded

    def delete_queued_by_filter(
        self,
        *,
        group: str | None = None,
        tag: str | None = None,
        exclude_cascade: set[str] = frozenset(),
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Atomically delete all queued tasks matching *group* and/or *tag*."""
        where_sql, params = self._filter_where(group=group, tag=tag, states=("queue",))
        with self.write_tx() as cur:
            rows = cur.execute(
                f"SELECT id FROM tasks WHERE {where_sql} ORDER BY id ASC",
                params,
            ).fetchall()
            deleted_ids = [r["id"] for r in rows]
            if not deleted_ids:
                return [], []
            for start in range(0, len(deleted_ids), 900):
                chunk = deleted_ids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                cur.execute(
                    f"DELETE FROM tasks WHERE id IN ({placeholders}) AND state = 'queue'",
                    chunk,
                )
            cascaded = self._cascade_fail_in_tx(
                cur,
                set(deleted_ids),
                reason_prefix="dependency deleted",
                exclude_ids=exclude_cascade,
            )
            return deleted_ids, cascaded

    def kill_queued_by_filter(
        self,
        *,
        group: str | None = None,
        tag: str | None = None,
        note: str = "killed before start via gpu-scheduler kill",
        exclude_ids: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        """Atomically fail all queued tasks matching *group* and/or *tag* without returncode."""
        where_sql, params = self._filter_where(group=group, tag=tag, states=("queue",))
        now = iso_now()
        with self.write_tx() as cur:
            rows = cur.execute(
                f"SELECT id FROM tasks WHERE {where_sql} ORDER BY id ASC",
                params,
            ).fetchall()
            killed: list[str] = []
            for r in rows:
                tid = r["id"]
                if tid in exclude_ids:
                    continue
                cur.execute(
                    """
                    UPDATE tasks
                       SET state = 'failed',
                           end_time = ?,
                           returncode = NULL,
                           failure_note = ?,
                           updated_at = ?
                     WHERE id = ? AND state = 'queue'
                    """,
                    (now, note, now, tid),
                )
                self._log_event(cur, tid, "killed", {"note": note, "bulk": True}, ts=now)
                killed.append(tid)
            return killed

    def clear_queue(self) -> int:
        with self.write_tx() as cur:
            cur.execute("DELETE FROM tasks WHERE state = 'queue'")
            return cur.rowcount

    def reap_dead_deps(self, *, exclude_ids: set[str] = frozenset()) -> list[tuple[str, str]]:
        """Atomically cascade-fail queued tasks whose dependencies failed or are missing."""
        now = iso_now()
        cascaded: list[tuple[str, str]] = []
        with self.write_tx() as cur:
            # 1. Seed tasks whose direct dependency failed or is missing.
            direct_rows = cur.execute(
                """
                SELECT d.task_id, d.dep_id, dep.state AS dep_state
                  FROM task_deps d
                  JOIN tasks t ON t.id = d.task_id
             LEFT JOIN tasks dep ON dep.id = d.dep_id
                 WHERE t.state = 'queue'
                   AND (dep.id IS NULL OR dep.state = 'failed')
                 ORDER BY d.task_id, d.rowid
                """
            ).fetchall()
            if not direct_rows:
                return []

            by_task: dict[str, tuple[list[str], list[str]]] = {}
            for r in direct_rows:
                tid = r["task_id"]
                if tid in exclude_ids:
                    continue
                dead_list, missing_list = by_task.setdefault(tid, ([], []))
                if r["dep_state"] == "failed":
                    dead_list.append(r["dep_id"])
                else:
                    missing_list.append(r["dep_id"])

            newly_failed: set[str] = set()
            for tid, (dead, missing) in by_task.items():
                if dead:
                    note = "dependency failed: " + ", ".join(dead)
                else:
                    note = "dependency missing: " + ", ".join(missing)
                cur.execute(
                    """
                    UPDATE tasks
                       SET state = 'failed',
                           end_time = ?,
                           returncode = -2,
                           failure_note = ?,
                           updated_at = ?
                     WHERE id = ? AND state = 'queue'
                    """,
                    (now, note, now, tid),
                )
                self._log_event(cur, tid, "cascade_failed", {"note": note}, ts=now)
                newly_failed.add(tid)
                cascaded.append((tid, note))

            # 2. Transitively cascade to any downstream queued dependents.
            if newly_failed:
                cascaded.extend(
                    self._cascade_fail_in_tx(
                        cur,
                        newly_failed,
                        reason_prefix="dependency failed",
                        exclude_ids=exclude_ids,
                    )
                )
        return cascaded

    # ── Stats & GC ────────────────────────────────────────────────────────────

    def collect_stats(self, days: float) -> dict:
        """Aggregate done + failed history from the last *days* days using indexed SQL."""
        now = datetime.now(tz=timezone.utc)
        cutoff_iso = (now - timedelta(days=days)).isoformat()
        cutoff_dt = now - timedelta(days=days)

        rows = self._conn.execute(
            """
            SELECT state, script, enqueue_time, start_time, end_time,
                   gpu_count, gpu_indices_json, cpu, returncode, gpu_metrics_json
              FROM tasks
             WHERE state IN ('done', 'failed')
               AND end_time IS NOT NULL
               AND end_time >= ?
            """,
            (cutoff_iso,),
        ).fetchall()

        n_done = n_failed = n_killed = 0
        waits: list[float] = []
        runtimes: list[float] = []
        gpu_hours_total = 0.0
        util_weighted = 0.0
        util_weight_total = 0.0
        util_tasks = 0
        per_gpu: dict[int, dict] = defaultdict(lambda: {"hours": 0.0, "tasks": 0})
        per_day: dict[str, float] = defaultdict(float)
        per_script: dict[str, dict] = defaultdict(
            lambda: {
                "runs": 0,
                "failures": 0,
                "gpu_hours": 0.0,
                "runtimes": [],
                "peak_mem_mib": None,
            }
        )

        for r in rows:
            end = parse_iso(r["end_time"])
            if end is None or end < cutoff_dt:
                continue
            state = r["state"]
            if state == "done":
                n_done += 1
            elif r["returncode"] is not None:
                n_failed += 1
            else:
                n_killed += 1

            start = parse_iso(r["start_time"])
            enqueue = parse_iso(r["enqueue_time"])
            runtime = (end - start).total_seconds() if start else None
            if runtime is not None and runtime >= 0:
                runtimes.append(runtime)
            else:
                runtime = None
            if start and enqueue:
                wait = (start - enqueue).total_seconds()
                if wait >= 0:
                    waits.append(wait)

            gpu_indices = _loads_json(r["gpu_indices_json"], [])
            if r["cpu"]:
                gpu_count = 0
            elif gpu_indices:
                gpu_count = len(gpu_indices)
            else:
                gpu_count = max(1, int(r["gpu_count"] or 1))

            script = r["script"] or "?"
            entry = per_script[script]
            entry["runs"] += 1
            if state == "failed":
                entry["failures"] += 1

            if runtime is not None:
                gpu_hours = runtime * gpu_count / 3600.0
                gpu_hours_total += gpu_hours
                entry["gpu_hours"] += gpu_hours
                entry["runtimes"].append(runtime)
                per_day[end.strftime("%Y-%m-%d")] += gpu_hours
                for idx in gpu_indices:
                    per_gpu[int(idx)]["hours"] += runtime / 3600.0
                    per_gpu[int(idx)]["tasks"] += 1

            metrics = _loads_json(r["gpu_metrics_json"], {}) or {}
            util = metrics.get("avg_util")
            if isinstance(util, (int, float)) and runtime:
                weight = runtime * max(1, gpu_count)
                util_weighted += util * weight
                util_weight_total += weight
                util_tasks += 1
            peak = metrics.get("peak_mem_mib")
            if isinstance(peak, (int, float)):
                prev = entry["peak_mem_mib"]
                entry["peak_mem_mib"] = max(prev, peak) if prev is not None else peak

        def dist(values: list[float]) -> dict | None:
            if not values:
                return None
            return {
                "avg": sum(values) / len(values),
                "p50": statistics.median(values),
                "max": max(values),
            }

        scripts = [
            {
                "script": script,
                "runs": e["runs"],
                "failures": e["failures"],
                "gpu_hours": round(e["gpu_hours"], 2),
                "avg_runtime": (sum(e["runtimes"]) / len(e["runtimes"])) if e["runtimes"] else None,
                "peak_mem_mib": e["peak_mem_mib"],
            }
            for script, e in per_script.items()
        ]
        scripts.sort(key=lambda s: (-s["gpu_hours"], -s["runs"]))

        total = n_done + n_failed + n_killed
        return {
            "days": days,
            "done": n_done,
            "failed": n_failed,
            "killed": n_killed,
            "total": total,
            "success_rate": (n_done / total) if total else None,
            "gpu_hours_total": round(gpu_hours_total, 2),
            "wait": dist(waits),
            "runtime": dist(runtimes),
            "avg_util": (util_weighted / util_weight_total) if util_weight_total else None,
            "util_tasks": util_tasks,
            "per_gpu": {
                idx: {"hours": round(v["hours"], 2), "tasks": v["tasks"]}
                for idx, v in sorted(per_gpu.items())
            },
            "per_day": [
                {"date": day, "gpu_hours": round(hours, 2)}
                for day, hours in sorted(per_day.items())
            ],
            "per_script": scripts,
        }

    def gc_history(self, days: float, *, dry_run: bool = False) -> list[str]:
        """Atomically prune finished records older than *days* while protecting live deps."""
        cutoff_iso = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
        where_clause = """
            state IN ('done', 'failed')
            AND end_time IS NOT NULL
            AND end_time < ?
            AND NOT EXISTS (
                SELECT 1
                  FROM task_deps d
                  JOIN tasks active ON active.id = d.task_id
                 WHERE d.dep_id = tasks.id
                   AND active.state IN ('queue', 'running')
            )
        """
        if dry_run:
            rows = self._conn.execute(
                f"SELECT id FROM tasks WHERE {where_clause}",
                (cutoff_iso,),
            ).fetchall()
            return [r["id"] for r in rows]

        with self.write_tx() as cur:
            rows = cur.execute(
                f"DELETE FROM tasks WHERE {where_clause} RETURNING id",
                (cutoff_iso,),
            ).fetchall()
            return [r["id"] for r in rows]
