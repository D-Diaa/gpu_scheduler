import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


class GpuStatusWatchHelperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.sched = self.home / ".gpu-scheduler"
        self.lib = self.sched / "lib"
        self.fakebin = self.home / "fakebin"
        self.fakebin.mkdir(parents=True)
        for name in (
            "queue",
            "running",
            "done",
            "failed",
            "logs",
            "exit-codes",
            "requests",
            "request-results",
            "lib",
        ):
            (self.sched / name).mkdir(parents=True, exist_ok=True)
        for src in (REPO / "src").glob("*.py"):
            shutil.copy2(src, self.lib / src.name)

        self.old_home = os.environ.get("HOME")
        self.old_path = os.environ.get("PATH", "")
        self.old_common = sys.modules.pop("common", None)
        os.environ["HOME"] = str(self.home)
        os.environ["PATH"] = self.old_path
        self.module_name = f"gpu_status_under_test_{id(self)}"
        self.status = self._load_status_module()

    def tearDown(self):
        sys.modules.pop(self.module_name, None)
        sys.modules.pop("common", None)
        if self.old_common is not None:
            sys.modules["common"] = self.old_common
        if self.old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self.old_home
        os.environ["PATH"] = self.old_path
        self.tmp.cleanup()

    def _load_status_module(self):
        loader = SourceFileLoader(self.module_name, str(REPO / "bin" / "gpu-status"))
        spec = importlib.util.spec_from_loader(self.module_name, loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[self.module_name] = module
        spec.loader.exec_module(module)
        return module

    def write_config(self):
        cfg = {
            "gpu_indices": [0, 1],
            "warmup_gb": 0.0,
            "poll_interval": 0.2,
            "tasks_per_gpu": 2,
            "gpu_ready_free_frac": 0.0,
            "gpu_ready_timeout": 0.0,
        }
        (self.sched / "config.json").write_text(json.dumps(cfg) + "\n")

    def write_json_task(self, state: str, task_id: str, **fields):
        task = {
            "id": task_id,
            "script": f"/work/{task_id}.sh",
            "workdir": "/work",
            "env": {},
            **fields,
        }
        (self.sched / state / f"{task_id}.json").write_text(json.dumps(task) + "\n")

    def write_task(self, state: str, task_id: str, **fields):
        task = {
            "id": task_id,
            "script": f"/work/{task_id}.sh",
            "workdir": "/work",
            "env": {},
            "_state": state,
            **fields,
        }
        with self.status._common_mod.open_store(auto_migrate=False) as store:
            store.enqueue_tasks([task])

    def test_parse_nvidia_smi_gpu_metrics(self):
        parsed = self.status._parse_nvidia_smi_gpu_metrics(
            "0, 45, 1024, 8192, 7168\n"
            "1, [Not Supported], 0, 16384, 16384\n"
            "bad line\n"
        )

        self.assertEqual(parsed[0]["gpu_util"], 45)
        self.assertEqual(parsed[0]["mem_used"], 1024)
        self.assertEqual(parsed[0]["mem_total"], 8192)
        self.assertIsNone(parsed[1]["gpu_util"])
        self.assertEqual(parsed[1]["mem_free"], 16384)

    def test_query_gpu_metrics_uses_fake_nvidia_smi(self):
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            "printf '0, 42, 2048, 8192, 6144\\n1, 7, 1024, 4096, 3072\\n'\n"
        )
        fake_smi.chmod(0o755)
        os.environ["PATH"] = f"{self.fakebin}:{self.old_path}"

        metrics = self.status._query_gpu_metrics([0, 1])

        self.assertEqual(metrics[0]["gpu_util"], 42)
        self.assertEqual(metrics[0]["mem_used"], 2048)
        self.assertEqual(metrics[1]["gpu_util"], 7)
        self.assertEqual(metrics[1]["mem_total"], 4096)

    def test_query_gpu_metrics_returns_unknown_when_nvidia_smi_missing_or_failed(self):
        os.environ["PATH"] = str(self.fakebin)
        missing = self.status._query_gpu_metrics([2])
        self.assertIsNone(missing[2]["gpu_util"])
        self.assertIsNone(missing[2]["mem_total"])

        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text("#!/usr/bin/env bash\nexit 9\n")
        fake_smi.chmod(0o755)
        failed = self.status._query_gpu_metrics([3])
        self.assertIsNone(failed[3]["gpu_util"])
        self.assertIsNone(failed[3]["mem_free"])

    def test_snapshot_worker_keeps_previous_metrics_while_refreshing(self):
        worker = self.status._SnapshotWorker(10, 10)
        worker._metrics = {
            0: {
                "index": 0,
                "gpu_util": 42,
                "mem_used": 1024,
                "mem_total": 8192,
                "mem_free": 7168,
            },
        }
        observed_during_query = []
        original_load = self.status._load_status_snapshot
        original_query = self.status._query_gpu_metrics

        def fake_load(**_kwargs):
            return {
                "config": {"gpu_indices": [0], "poll_interval": 1.0},
                "gpu_metrics": {},
            }

        def fake_query(_gpus):
            observed_during_query.append(
                worker.latest()["gpu_metrics"][0]["gpu_util"]
            )
            worker.stop()
            return {
                0: {
                    "index": 0,
                    "gpu_util": 43,
                    "mem_used": 1024,
                    "mem_total": 8192,
                    "mem_free": 7168,
                },
            }

        self.status._load_status_snapshot = fake_load
        self.status._query_gpu_metrics = fake_query
        try:
            worker.start()
            worker.join(timeout=2.0)
        finally:
            worker.stop()
            worker.join(timeout=2.0)
            self.status._load_status_snapshot = original_load
            self.status._query_gpu_metrics = original_query

        self.assertFalse(worker.is_alive())
        self.assertEqual(observed_during_query, [42])
        self.assertEqual(worker.latest()["gpu_metrics"][0]["gpu_util"], 43)

    def test_read_log_tail_handles_missing_large_and_invalid_utf8_logs(self):
        exists, lines, path = self.status._read_log_tail("missing")
        self.assertFalse(exists)
        self.assertIn("No log yet", lines[0])
        self.assertTrue(str(path).endswith("missing.log"))

        log = self.sched / "logs" / "large.log"
        log.write_text("\n".join(f"line {i}" for i in range(100)) + "\n")
        exists, lines, _ = self.status._read_log_tail("large", max_bytes=80, max_lines=10)
        self.assertTrue(exists)
        self.assertIn("line 99", lines[-1])
        self.assertNotIn("line 0", lines)
        self.assertLessEqual(len(lines), 10)

        bad = self.sched / "logs" / "bad.log"
        bad.write_bytes(b"ok\nbad:\xff\n")
        exists, lines, _ = self.status._read_log_tail("bad")
        self.assertTrue(exists)
        self.assertIn("bad:\ufffd", lines)

    def test_watch_snapshot_orders_tasks_and_limits_history(self):
        self.write_config()
        self.write_task("running", "run_gpu1", start_time="2026-06-06T00:01:00+00:00", gpu_index=1, pid=11)
        self.write_task("running", "run_gpu0", start_time="2026-06-06T00:02:00+00:00", gpu_index=0, pid=10)

        self.write_task("queue", "queue_low", priority=10, enqueue_time="2026-06-06T00:00:00+00:00")
        self.write_task("queue", "queue_fifo", priority=0, enqueue_time="2026-06-06T00:01:00+00:00")
        self.write_task("queue", "queue_high", priority=-1, enqueue_time="2026-06-06T00:02:00+00:00")

        self.write_task("done", "done_old", end_time="2026-06-06T00:01:00+00:00", returncode=0)
        self.write_task("done", "done_new", end_time="2026-06-06T00:03:00+00:00", returncode=0)
        self.write_task("failed", "failed_old", end_time="2026-06-06T00:01:00+00:00", returncode=1)
        self.write_task("failed", "failed_new", end_time="2026-06-06T00:04:00+00:00", returncode=2)

        snapshot = self.status._load_status_snapshot(
            done_limit=1,
            failed_limit=1,
            include_gpu_metrics=False,
        )

        self.assertEqual([t["id"] for t in snapshot["running"]], ["run_gpu0", "run_gpu1"])
        self.assertEqual([t["id"] for t in snapshot["queue"]], ["queue_high", "queue_fifo", "queue_low"])
        self.assertEqual([t["id"] for t in snapshot["done"]], ["done_new"])
        self.assertEqual([t["id"] for t in snapshot["failed"]], ["failed_new"])
        self.assertEqual(snapshot["slots"], {"total": 4, "used": 2, "free": 2})

        all_history = self.status._load_status_snapshot(done_limit=None, failed_limit=None)
        self.assertEqual([t["id"] for t in all_history["done"]], ["done_new", "done_old"])
        self.assertEqual([t["id"] for t in all_history["failed"]], ["failed_new", "failed_old"])

    def test_watch_defaults_to_ten_rows_per_bounded_section_and_expands(self):
        self.write_config()
        for index in range(12):
            stamp = f"2026-06-06T00:{index:02d}:00+00:00"
            self.write_task(
                "queue",
                f"queue_{index:02d}",
                priority=0,
                enqueue_time=stamp,
            )
            self.write_task(
                "done",
                f"done_{index:02d}",
                end_time=stamp,
                returncode=0,
            )
            self.write_task(
                "failed",
                f"failed_{index:02d}",
                end_time=stamp,
                returncode=1,
            )

        self.assertEqual(self.status._watch_history_limit(None), 10)
        snapshot = self.status._load_status_snapshot(done_limit=10, failed_limit=10)
        rows = self.status._watch_task_rows(snapshot)
        tasks = self.status._selectable_rows(rows)
        self.assertEqual(sum(row["state"] == "queue" for row in tasks), 10)
        self.assertEqual(sum(row["state"] == "done" for row in tasks), 10)
        self.assertEqual(sum(row["state"] == "failed" for row in tasks), 10)
        self.assertEqual(snapshot["counts"], {
            "running": 0,
            "queue": 12,
            "done": 12,
            "failed": 12,
        })
        headers = [row["label"] for row in rows if row["kind"] == "header"]
        self.assertIn("Queue (12) — showing 10/12, e: show all", headers)
        self.assertIn("Done (12) — showing 10/12, e: show all", headers)
        self.assertIn("Failed (12) — showing 10/12, e: show all", headers)

        state = self.status._WatchState()
        state.snapshot = snapshot
        state.selected_task_id = "queue_00"
        self.assertEqual(self.status._watch_toggle_selected_section(state), "queue")
        expanded = self.status._watch_rows_for_state(snapshot, state)
        expanded_tasks = self.status._selectable_rows(expanded)
        self.assertEqual(sum(row["state"] == "queue" for row in expanded_tasks), 12)

    def test_recent_history_loader_only_parses_a_bounded_candidate_window(self):
        base_mtime_ns = 1_800_000_000_000_000_000
        for index in range(100):
            self.write_json_task(
                "done",
                f"done_{index:03d}",
                end_time=f"2026-06-06T00:{index // 60:02d}:{index % 60:02d}+00:00",
                returncode=0,
            )
            path = self.sched / "done" / f"done_{index:03d}.json"
            mtime_ns = base_mtime_ns + index
            os.utime(path, ns=(mtime_ns, mtime_ns))

        cache = self.status.TaskDirCache()
        tasks, total, _ids = cache.list_recent_tasks(self.sched / "done", 10)

        self.assertEqual(total, 100)
        self.assertEqual(len(tasks), 10)
        cached_done = [path for path in cache._cache if str(self.sched / "done") in path]
        self.assertEqual(len(cached_done), 10)

        cache.list_recent_tasks(self.sched / "done", None)
        self.assertEqual(len(cache._cache), 100)
        cache.list_recent_tasks(self.sched / "done", 10)
        self.assertEqual(len(cache._cache), 10)

    def test_watch_snapshot_counts_multi_gpu_exclusive_slots(self):
        self.write_config()
        self.write_task(
            "running",
            "run_multi",
            start_time="2026-06-06T00:01:00+00:00",
            gpu_count=2,
            gpu_indices=[0, 1],
            gpu_index=0,
            pid=11,
        )

        snapshot = self.status._load_status_snapshot(done_limit=0, failed_limit=0)

        self.assertEqual(snapshot["slots"], {"total": 4, "used": 4, "free": 0})

    def test_watch_snapshot_counts_single_gpu_exclusive_slots(self):
        self.write_config()
        self.write_task(
            "running",
            "run_exclusive",
            start_time="2026-06-06T00:01:00+00:00",
            gpu_count=1,
            gpu_indices=[0],
            gpu_index=0,
            exclusive=True,
            pid=11,
        )

        snapshot = self.status._load_status_snapshot(done_limit=0, failed_limit=0)

        self.assertEqual(snapshot["slots"], {"total": 4, "used": 2, "free": 2})

    def test_cpu_tasks_use_zero_slots_and_cpu_labels(self):
        self.write_config()
        self.write_task(
            "running",
            "run_cpu",
            start_time="2026-06-06T00:01:00+00:00",
            cpu=True,
            gpu_count=0,
            gpu_indices=[],
            pid=11,
        )
        self.write_task(
            "queue",
            "queue_cpu",
            enqueue_time="2026-06-06T00:02:00+00:00",
            priority=0,
            cpu=True,
            gpu_count=0,
        )

        snapshot = self.status._load_status_snapshot(done_limit=0, failed_limit=0)
        rows = self.status._watch_task_rows(snapshot)

        self.assertEqual(snapshot["slots"], {"total": 4, "used": 0, "free": 4})
        running_row = next(row for row in rows if row.get("id") == "run_cpu")
        queue_row = next(row for row in rows if row.get("id") == "queue_cpu")
        self.assertIn("CPU", running_row["text"])
        self.assertIn("CPU", queue_row["text"])
        self.assertEqual(self.status._task_slot_usage(snapshot["running"][0], 2), 0)

    def test_watch_section_jumps_follow_rendered_section_order(self):
        snapshot = {
            "running": [
                {"id": "run1", "script": "/work/run.sh", "start_time": "", "gpu_index": 0, "pid": 10},
            ],
            "queue": [
                {"id": "queue1", "script": "/work/q1.sh", "enqueue_time": "", "priority": 0},
                {"id": "queue2", "script": "/work/q2.sh", "enqueue_time": "", "priority": 0},
            ],
            "done": [
                {"id": "done1", "script": "/work/done.sh", "end_time": "", "returncode": 0},
            ],
            "failed": [
                {"id": "failed1", "script": "/work/fail.sh", "end_time": "", "returncode": 1},
            ],
            "done_ids": set(),
            "failed_ids": set(),
            "known_ids": set(),
        }
        rows = self.status._watch_task_rows(snapshot)
        selectable = self.status._selectable_rows(rows)
        self.assertEqual(
            [row["state"] for row in selectable],
            ["running", "queue", "queue", "done", "failed"],
        )

        state = self.status._WatchState()
        self.status._sync_watch_selection(state, rows)
        self.assertEqual(state.selected_task_id, "run1")

        self.status._jump_section(state, rows, 1)
        self.assertEqual(state.selected_task_id, "queue1")
        self.status._move_selection(state, rows, 1)
        self.assertEqual(state.selected_task_id, "queue2")
        self.status._jump_section(state, rows, 1)
        self.assertEqual(state.selected_task_id, "done1")
        self.status._jump_section(state, rows, 1)
        self.assertEqual(state.selected_task_id, "failed1")
        self.status._jump_section(state, rows, 1)
        self.assertEqual(state.selected_task_id, "failed1")

        self.status._jump_section(state, rows, -1)
        self.assertEqual(state.selected_task_id, "done1")
        self.status._jump_section(state, rows, -1)
        self.assertEqual(state.selected_task_id, "queue1")
        self.status._jump_section(state, rows, -1)
        self.assertEqual(state.selected_task_id, "run1")
        self.status._jump_section(state, rows, -1)
        self.assertEqual(state.selected_task_id, "run1")

    def test_watch_queue_rows_drop_index_and_move_dependency_status_to_end(self):
        waiting = {
            "id": "queue_wait",
            "script": "/work/wait.sh",
            "enqueue_time": "",
            "priority": 0,
            "depends_on": ["parent"],
        }
        ready = {
            "id": "queue_ready",
            "script": "/work/ready.sh",
            "enqueue_time": "",
            "priority": 0,
            "depends_on": ["done_parent"],
        }
        snapshot = {
            "running": [],
            "queue": [waiting, ready],
            "done": [],
            "failed": [],
            "done_ids": {"done_parent"},
            "failed_ids": set(),
            "known_ids": {"parent", "done_parent", "queue_wait", "queue_ready"},
        }

        rows = self.status._watch_task_rows(snapshot)
        queue_rows = [row for row in rows if row.get("state") == "queue"]

        self.assertNotIn("#1", queue_rows[0]["text"])
        self.assertNotIn("#2", queue_rows[1]["text"])
        self.assertTrue(queue_rows[0]["text"].endswith("[waiting 1/1 dep]"))
        self.assertTrue(queue_rows[1]["text"].endswith("[deps ready]"))
        self.assertIn("1 GPU", queue_rows[0]["text"])
        self.assertTrue(
            self.status._queue_dep_is_waiting(
                waiting,
                snapshot["done_ids"],
                snapshot["failed_ids"],
                snapshot["known_ids"],
            )
        )
        self.assertFalse(
            self.status._queue_dep_is_waiting(
                ready,
                snapshot["done_ids"],
                snapshot["failed_ids"],
                snapshot["known_ids"],
            )
        )

    def test_watch_rows_show_multi_gpu_labels(self):
        rows = self.status._watch_task_rows(
            {
                "running": [
                    {
                        "id": "run_multi",
                        "script": "/work/run.sh",
                        "start_time": "",
                        "gpu_count": 2,
                        "gpu_indices": [0, 1],
                        "gpu_index": 0,
                        "pid": 10,
                    }
                ],
                "queue": [
                    {
                        "id": "queue_multi",
                        "script": "/work/q.sh",
                        "enqueue_time": "",
                        "priority": 0,
                        "gpu_count": 2,
                    }
                ],
                "done": [],
                "failed": [],
                "done_ids": set(),
                "failed_ids": set(),
                "known_ids": {"run_multi", "queue_multi"},
            }
        )

        running_row = next(row for row in rows if row.get("id") == "run_multi")
        queue_row = next(row for row in rows if row.get("id") == "queue_multi")
        self.assertIn("GPUs 0,1", running_row["text"])
        self.assertIn("2 GPUs", queue_row["text"])

    def test_log_detail_lines_show_scheduler_and_task_env(self):
        snapshot = {
            "running": [
                {
                    "id": "run_env",
                    "script": "/work/run.sh",
                    "workdir": "/work",
                    "env": {"BATCH": "64", "MODEL": "best.pt"},
                    "gpu_index": 3,
                },
            ],
            "queue": [
                {
                    "id": "queue_env",
                    "script": "/work/queue.sh",
                    "workdir": "/queued",
                    "env": {"MODE": "eval"},
                },
            ],
            "done": [],
            "failed": [],
        }

        running_lines = self.status._log_detail_lines(snapshot, "run_env")
        self.assertIn("state=running", running_lines[0])
        self.assertIn("Workdir: /work", running_lines[1])
        self.assertIn("CUDA_VISIBLE_DEVICES=(CUDA ordinals not recorded)", running_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_COUNT=1", running_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_INDEX=3", running_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_INDICES=3", running_lines[2])
        self.assertIn("GPU_SCHEDULER_TASK_ID=run_env", running_lines[2])
        self.assertEqual("Task env: BATCH=64  MODEL=best.pt", running_lines[3])

        queued_lines = self.status._log_detail_lines(snapshot, "queue_env")
        self.assertIn("state=queue", queued_lines[0])
        self.assertIn("CUDA_VISIBLE_DEVICES=(assigned at start)", queued_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_COUNT=1", queued_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_INDICES=(assigned at start)", queued_lines[2])
        self.assertEqual("Task env: MODE=eval", queued_lines[3])

        cpu_snapshot = {
            "running": [
                {
                    "id": "cpu_env",
                    "script": "/work/cpu.sh",
                    "workdir": "/cpu",
                    "env": {},
                    "cpu": True,
                    "gpu_count": 0,
                    "gpu_indices": [],
                },
            ],
            "queue": [],
            "done": [],
            "failed": [],
        }
        cpu_lines = self.status._log_detail_lines(cpu_snapshot, "cpu_env")
        self.assertIn("CUDA_VISIBLE_DEVICES=", cpu_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_COUNT=0", cpu_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_INDEX=", cpu_lines[2])
        self.assertIn("GPU_SCHEDULER_GPU_INDICES=", cpu_lines[2])

    def test_log_detail_lines_show_recorded_gpu_metrics(self):
        snapshot = {
            "running": [],
            "queue": [],
            "done": [
                {
                    "id": "metrics_done",
                    "script": "/work/train.sh",
                    "workdir": "/work",
                    "env": {},
                    "gpu_indices": [1],
                    "gpu_metrics": {"peak_mem_mib": 2048, "avg_util": 80.5, "samples": 12},
                },
            ],
            "failed": [],
        }

        lines = self.status._log_detail_lines(snapshot, "metrics_done")
        resources = [line for line in lines if line.startswith("Resources:")]
        self.assertEqual(len(resources), 1)
        self.assertIn("peak GPU mem 2.0 GiB", resources[0])
        self.assertIn("avg util 80%", resources[0])
        self.assertIn("12 samples", resources[0])

        no_metrics = self.status._log_detail_lines(
            {"running": [], "queue": [], "failed": [],
             "done": [{"id": "plain", "script": "/w/x.sh", "workdir": "/w", "env": {}}]},
            "plain",
        )
        self.assertFalse([line for line in no_metrics if line.startswith("Resources:")])

    def test_watch_help_advertises_task_actions(self):
        self.assertIn("e: expand", self.status.WATCH_LIST_HELP)
        self.assertIn("r: retry", self.status.WATCH_LIST_HELP)
        self.assertIn("d: defer", self.status.WATCH_LIST_HELP)
        self.assertIn("x: kill", self.status.WATCH_LIST_HELP)
        self.assertIn("p: priority", self.status.WATCH_LIST_HELP)
        self.assertIn("P: pause/resume", self.status.WATCH_LIST_HELP)

    def test_sparkline_renders_levels_and_unknowns(self):
        spark = self.status._render_sparkline([0, 50, 100, None], width=4)
        self.assertEqual(len(spark), 4)
        self.assertEqual(spark[0], "▁")
        self.assertEqual(spark[2], "█")
        self.assertEqual(spark[3], "·")
        self.assertEqual(self.status._render_sparkline([], width=8), "")

    def test_snapshot_reports_paused_state(self):
        self.write_config()
        snapshot = self.status._load_status_snapshot(done_limit=0, failed_limit=0)
        self.assertFalse(snapshot["paused"])

        (self.sched / "paused").write_text("2026-06-10T00:00:00+00:00\n")
        snapshot = self.status._load_status_snapshot(done_limit=0, failed_limit=0)
        self.assertTrue(snapshot["paused"])

    def test_queue_rows_show_retry_attempts(self):
        rows = self.status._watch_task_rows(
            {
                "running": [],
                "queue": [
                    {
                        "id": "queue_retry",
                        "script": "/work/q.sh",
                        "enqueue_time": "",
                        "priority": 0,
                        "attempt": 2,
                        "max_retries": 5,
                    }
                ],
                "done": [],
                "failed": [],
                "done_ids": set(),
                "failed_ids": set(),
                "known_ids": {"queue_retry"},
            }
        )
        queue_row = next(row for row in rows if row.get("id") == "queue_retry")
        self.assertIn("try 2/5", queue_row["text"])

    def test_task_cache_serves_unchanged_files_and_detects_changes(self):
        self.write_json_task("queue", "cached_one", priority=1, enqueue_time="2026-06-06T00:00:00+00:00")
        first = self.status._TASK_CACHE.list_tasks(self.sched / "queue")
        self.assertEqual(first[0]["priority"], 1)

        # Mutating the returned dict must not poison the cache.
        first[0]["priority"] = 99
        again = self.status._TASK_CACHE.list_tasks(self.sched / "queue")
        self.assertEqual(again[0]["priority"], 1)

        self.write_json_task("queue", "cached_one", priority=-3, enqueue_time="2026-06-06T00:00:00+00:00")
        changed = self.status._TASK_CACHE.list_tasks(self.sched / "queue")
        self.assertEqual(changed[0]["priority"], -3)

        (self.sched / "queue" / "cached_one.json").unlink()
        self.assertEqual(self.status._TASK_CACHE.list_tasks(self.sched / "queue"), [])

    def test_watch_retry_and_priority_actions_update_state_files(self):
        self.write_task(
            "failed",
            "failed_retry",
            priority=3,
            enqueue_time="2026-06-06T00:00:00+00:00",
            end_time="2026-06-06T00:01:00+00:00",
            returncode=2,
            failure_note="boom",
            env={"MODE": "train"},
        )

        state = self.status._WatchState()
        state.snapshot = self.status._load_status_snapshot(done_limit=None, failed_limit=None)
        state.selected_task_id = "failed_retry"

        self.assertTrue(self.status._watch_retry_selected(state))
        with self.status._common_mod.open_store(auto_migrate=False) as store:
            queued = store.get_task("failed_retry")
        self.assertIsNotNone(queued)
        self.assertEqual(queued["_state"], "queue")
        self.assertEqual(queued["priority"], 3)
        self.assertEqual(queued["env"], {"MODE": "train"})
        self.assertNotIn("returncode", queued)
        self.assertNotIn("failure_note", queued)
        self.assertNotEqual(queued["enqueue_time"], "2026-06-06T00:00:00+00:00")

        state.snapshot = self.status._load_status_snapshot(done_limit=None, failed_limit=None)
        state.selected_task_id = "failed_retry"
        self.assertTrue(self.status._watch_change_priority_selected(state, -4))
        with self.status._common_mod.open_store(auto_migrate=False) as store:
            queued = store.get_task("failed_retry")
        self.assertEqual(queued["priority"], -4)


if __name__ == "__main__":
    unittest.main()
