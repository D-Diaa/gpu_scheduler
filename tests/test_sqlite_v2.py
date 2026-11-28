import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import store as store_mod


class SqliteV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.sched = self.home / ".gpu-scheduler"
        self.lib = self.sched / "lib"
        self.work = self.home / "work"
        self.fakebin = self.home / "fakebin"
        self.work.mkdir()
        self.fakebin.mkdir()
        for name in ("logs", "exit-codes", "requests", "request-results", "lib"):
            (self.sched / name).mkdir(parents=True, exist_ok=True)
        for src in (REPO / "src").glob("*.py"):
            shutil.copy2(src, self.lib / src.name)
        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home)
        self.env.pop("GPU_SCHEDULER_HOME", None)
        self.env.pop("GPU_SCHEDULER_DB", None)
        self.env["PATH"] = f"{self.fakebin}:{self.env.get('PATH', '')}"
        self.env["PYTHONUNBUFFERED"] = "1"
        (self.fakebin / "torch.py").write_text("raise ImportError('torch disabled in tests')\n")
        self.env["PYTHONPATH"] = str(self.fakebin)
        self.dispatchers: list[subprocess.Popen] = []

    def tearDown(self):
        for proc in self.dispatchers:
            if proc.poll() is None:
                try:
                    os.kill(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        os.kill(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        self.tmp.cleanup()

    def write_config(self, **overrides):
        cfg = {
            "gpu_indices": [0],
            "warmup_gb": 0.0,
            "warmup_enabled": False,
            "poll_interval": 0.05,
            "tasks_per_gpu": 1,
            "gpu_ready_free_frac": 0.0,
            "gpu_ready_timeout": 0.2,
            "metrics_interval": 0.0,
        }
        cfg.update(overrides)
        (self.sched / "config.json").write_text(json.dumps(cfg) + "\n")

    def write_script(self, name: str, body: str) -> Path:
        path = self.work / name
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        path.chmod(0o755)
        return path

    def run_cli(self, script: str, *args: str, check=True, env=None) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [sys.executable, str(REPO / "bin" / script), *map(str, args)],
            cwd=self.work,
            env=self.env if env is None else env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if check and proc.returncode != 0:
            self.fail(f"{script} failed: rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}")
        return proc

    def start_dispatcher(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, str(self.lib / "dispatcher.py")],
            cwd=self.work,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.dispatchers.append(proc)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (self.sched / "dispatcher.pid").exists():
                return proc
            time.sleep(0.05)
        self.fail("dispatcher did not start")

    def stop_dispatcher(self, proc: subprocess.Popen):
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)

    def test_v1_json_auto_migration_imports_all_states_and_archives_backup(self):
        self.write_config()
        for d in ("queue", "running", "done", "failed"):
            (self.sched / d).mkdir(exist_ok=True)

        now = datetime.now(tz=timezone.utc).isoformat()
        (self.sched / "done" / "20260101_000001_parent.json").write_text(json.dumps({
            "id": "20260101_000001_parent",
            "script": "/work/parent.sh",
            "workdir": "/work",
            "env": {"A": "1"},
            "enqueue_time": now,
            "start_time": now,
            "end_time": now,
            "gpu_count": 1,
            "gpu_indices": [0],
            "returncode": 0,
            "gpu_metrics": {"peak_mem_mib": 4096, "avg_util": 88.0, "samples": 10},
        }))
        (self.sched / "queue" / "20260101_000002_child1.json").write_text(json.dumps({
            "id": "20260101_000002_child1",
            "script": "/work/child.sh",
            "workdir": "/work",
            "env": {},
            "priority": -2,
            "enqueue_time": now,
            "depends_on": ["20260101_000001_parent"],
            "array_index": 3,
        }))
        # Duplicate ID in both queue/ and failed/ -> failed must win by precedence.
        (self.sched / "queue" / "20260101_000003_dupid1.json").write_text(json.dumps({
            "id": "20260101_000003_dupid1", "script": "/work/dup.sh", "enqueue_time": now,
        }))
        (self.sched / "failed" / "20260101_000003_dupid1.json").write_text(json.dumps({
            "id": "20260101_000003_dupid1", "script": "/work/dup.sh", "enqueue_time": now,
            "end_time": now, "returncode": 9, "failure_note": "oom",
        }))
        # Corrupted JSON file must be skipped cleanly without aborting migration.
        (self.sched / "done" / "broken.json").write_text("{not valid json")

        # Trigger auto-migration via a standard CLI call.
        out = self.run_cli("gpu-status", "--json", check=False).stdout
        data = json.loads(out)

        self.assertTrue((self.sched / "state.db").exists())
        self.assertEqual(data["counts"], {"running": 0, "queue": 1, "done": 1, "failed": 1})
        self.assertEqual(data["queue"][0]["id"], "20260101_000002_child1")
        self.assertEqual(data["queue"][0]["depends_on"], ["20260101_000001_parent"])
        self.assertEqual(data["queue"][0]["array_index"], 3)
        self.assertEqual(data["done"][0]["gpu_metrics"]["peak_mem_mib"], 4096)
        self.assertEqual(data["failed"][0]["returncode"], 9)

        # Legacy directories must be moved into legacy-json-backup/.
        for d in ("queue", "running", "done", "failed"):
            self.assertFalse((self.sched / d).exists())
        backups = list((self.sched / "legacy-json-backup").iterdir())
        self.assertEqual(len(backups), 1)
        self.assertTrue((backups[0] / "done" / "20260101_000001_parent.json").exists())

        # Synthesized attempt + migrated_from_v1 event exist in inspect output.
        insp = json.loads(
            self.run_cli("gpu-scheduler", "inspect", "20260101_000001_par", "--json").stdout
        )
        self.assertEqual(len(insp["attempts"]), 1)
        self.assertEqual(insp["attempts"][0]["returncode"], 0)
        self.assertEqual(insp["events"][0]["event"], "migrated_from_v1")

    def test_manual_migrate_dry_run_and_execute(self):
        self.write_config()
        (self.sched / "done").mkdir(exist_ok=True)
        now = datetime.now(tz=timezone.utc).isoformat()
        (self.sched / "done" / "20260101_000000_mig001.json").write_text(json.dumps({
            "id": "20260101_000000_mig001", "script": "/a.sh", "end_time": now, "returncode": 0,
        }))

        dry = self.run_cli("gpu-scheduler", "migrate", "--dry-run")
        self.assertIn("Would migrate 1 task(s)", dry.stdout)
        self.assertFalse((self.sched / "state.db").exists())
        self.assertTrue((self.sched / "done" / "20260101_000000_mig001.json").exists())

        real = self.run_cli("gpu-scheduler", "migrate")
        self.assertIn("Migrated 1 task(s)", real.stdout)
        self.assertTrue((self.sched / "state.db").exists())
        self.assertFalse((self.sched / "done").exists())

        again = self.run_cli("gpu-scheduler", "migrate")
        self.assertIn("No legacy v1 JSON", again.stdout)

    def test_inspect_tracks_attempts_and_events_across_retries(self):
        self.write_config()
        script = self.write_script(
            "retry_history.sh",
            'n=$(cat tries.txt 2>/dev/null || echo 0)\n'
            'n=$((n + 1))\n'
            'printf "%s" "$n" > tries.txt\n'
            '[ "$n" -ge 2 ] || exit 4\n',
        )

        d = self.start_dispatcher()
        tid = self.run_cli("gpu-enqueue", script, "--retries", "2").stdout.strip()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            with store_mod.TaskStore(self.sched / "state.db") as st:
                if st.get_task_state(tid) == "done":
                    break
            time.sleep(0.05)
        self.stop_dispatcher(d)

        insp = json.loads(self.run_cli("gpu-scheduler", "inspect", tid[:14], "--json").stdout)
        self.assertEqual(insp["state"], "done")
        self.assertEqual(len(insp["attempts"]), 2)
        self.assertEqual(insp["attempts"][0]["attempt_num"], 0)
        self.assertEqual(insp["attempts"][0]["returncode"], 4)
        self.assertEqual(insp["attempts"][1]["attempt_num"], 1)
        self.assertEqual(insp["attempts"][1]["returncode"], 0)

        event_names = [e["event"] for e in insp["events"]]
        self.assertEqual(event_names, ["enqueued", "started", "auto_retried", "started", "done"])

        human = self.run_cli("gpu-scheduler", "inspect", tid[:14]).stdout
        self.assertIn("Attempts (2):", human)
        self.assertIn("Events (5):", human)
        self.assertIn("auto_retried", human)

    def test_gpu_status_json_bounded_default_and_all_flag(self):
        self.write_config()
        base = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = []
        for i in range(150):
            records.append({
                "id": f"20260601_{i:06d}_done00",
                "script": "/work/train.sh",
                "enqueue_time": (base + timedelta(seconds=i)).isoformat(),
                "end_time": (base + timedelta(seconds=i + 10)).isoformat(),
                "returncode": 0,
                "_state": "done",
            })
        for i in range(120):
            records.append({
                "id": f"20260601_{i:06d}_fail00",
                "script": "/work/eval.sh",
                "enqueue_time": (base + timedelta(seconds=i)).isoformat(),
                "end_time": (base + timedelta(seconds=i + 10)).isoformat(),
                "returncode": 1,
                "_state": "failed",
            })
        with store_mod.TaskStore(self.sched / "state.db") as st:
            st.enqueue_tasks(records)

        bounded = json.loads(self.run_cli("gpu-status", "--json", check=False).stdout)
        self.assertEqual(len(bounded["done"]), 100)
        self.assertEqual(len(bounded["failed"]), 100)
        self.assertEqual(bounded["counts"]["done"], 150)
        self.assertEqual(bounded["counts"]["failed"], 120)
        self.assertEqual(bounded["done"][0]["id"], "20260601_000149_done00")

        full = json.loads(self.run_cli("gpu-status", "--json", "--all", check=False).stdout)
        self.assertEqual(len(full["done"]), 150)
        self.assertEqual(len(full["failed"]), 120)

        custom = json.loads(self.run_cli("gpu-status", "--json", "--done", "5", "--failed", "3", check=False).stdout)
        self.assertEqual(len(custom["done"]), 5)
        self.assertEqual(len(custom["failed"]), 3)

    def test_gpu_status_sql_filters_state_script_and_since(self):
        self.write_config()
        now = datetime.now(tz=timezone.utc)
        recent = (now - timedelta(minutes=10)).isoformat()
        old = (now - timedelta(days=3)).isoformat()
        with store_mod.TaskStore(self.sched / "state.db") as st:
            st.enqueue_tasks([
                {"id": "20260601_000001_train1", "script": "/exp/train.sh", "enqueue_time": recent, "end_time": recent, "returncode": 0, "_state": "done"},
                {"id": "20260601_000002_eval01", "script": "/exp/eval.sh", "enqueue_time": recent, "end_time": recent, "returncode": 0, "_state": "done"},
                {"id": "20260601_000003_eval02", "script": "/exp/eval.sh", "enqueue_time": old, "end_time": old, "returncode": 1, "_state": "failed"},
            ])

        by_script = json.loads(self.run_cli("gpu-status", "--json", "--script", "eval.sh", check=False).stdout)
        self.assertEqual([t["id"] for t in by_script["done"]], ["20260601_000002_eval01"])
        self.assertEqual([t["id"] for t in by_script["failed"]], ["20260601_000003_eval02"])

        by_since = json.loads(self.run_cli("gpu-status", "--json", "--since", "1h", check=False).stdout)
        self.assertEqual(len(by_since["done"]), 2)
        self.assertEqual(len(by_since["failed"]), 0)

        by_state = json.loads(self.run_cli("gpu-status", "--json", "--state", "failed", check=False).stdout)
        self.assertEqual(len(by_state["done"]), 0)
        self.assertEqual(len(by_state["failed"]), 1)

    def test_recursive_cte_deep_cascade_and_db_path_override(self):
        custom_db = self.home / "local_ssd" / "sched_custom.db"
        self.run_cli("gpu-scheduler", "init", "--gpus", "0", "--no-warmup", "--db-path", str(custom_db))
        self.assertTrue(custom_db.exists())

        s = self.write_script("chain.sh", "true\n")
        ids = []
        for i in range(6):
            args = [s] if i == 0 else [s, "--after", ids[-1]]
            ids.append(self.run_cli("gpu-enqueue", *args).stdout.strip())

        self.run_cli("gpu-delete", ids[0])
        with store_mod.TaskStore(custom_db) as st:
            self.assertIsNone(st.get_task_state(ids[0]))
            for tid in ids[1:]:
                self.assertEqual(st.get_task_state(tid), "failed")

    def test_network_fs_falls_back_to_delete_journal(self):
        db_path = self.home / "nfs_test.db"
        with mock.patch.object(store_mod, "detect_network_filesystem", return_value="nfs4"):
            with store_mod.TaskStore(db_path) as st:
                self.assertEqual(st.network_fs, "nfs4")
                self.assertEqual(st.journal_mode, "delete")

    def test_bulk_array_1000_tasks_atomic_enqueue(self):
        self.write_config()
        s = self.write_script("sweep.sh", "true\n")
        t0 = time.perf_counter()
        out = self.run_cli("gpu-enqueue", s, "--array", "1000", "--env", "CFG=run_{i}.yaml").stdout
        elapsed = time.perf_counter() - t0
        ids = out.split()
        self.assertEqual(len(ids), 1000)
        self.assertLess(elapsed, 5.0)
        with store_mod.TaskStore(self.sched / "state.db") as st:
            self.assertEqual(st.count_by_state()["queue"], 1000)
            first = st.get_task(ids[0])
            last = st.get_task(ids[-1])
            self.assertEqual(first["array_index"], 0)
            self.assertEqual(first["env"]["CFG"], "run_0.yaml")
            self.assertEqual(last["array_index"], 999)
            self.assertEqual(last["env"]["CFG"], "run_999.yaml")


if __name__ == "__main__":
    unittest.main()
