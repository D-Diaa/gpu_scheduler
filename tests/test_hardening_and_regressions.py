import json
import logging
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

from fake_gpus import install_fake_gpus

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import nvidia
import proc as proc_mod
import scheduler as sched_mod
import store as store_mod
import tasks as tasks_mod


class PureUnitRegressionTests(unittest.TestCase):
    def test_ordinal_discovery_matches_pci_addresses_across_domains(self):
        smi = "7, 00000000:CB:00.0\n6, 00000000:C8:00.0\n5, [N/A]\n0, 00000001:CB:00.0\n"
        cuda = "0,0001:cb:00.0\n6,0000:cb:00.0\n"
        log = logging.getLogger("test")
        with mock.patch("nvidia.subprocess.run") as run, self.assertLogs(log, level="ERROR"):
            run.side_effect = [mock.Mock(stdout=smi), mock.Mock(stdout=cuda)]
            self.assertEqual(nvidia.resolve_gpu_ordinals([0, 4, 5, 6, 7], log), {0: 0, 7: 6})
            env = run.call_args.kwargs["env"]
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_ambiguous_pci_matches_are_excluded(self):
        rows = ("1,0000:aa:00.0\n2,00000000:AA:00.0\n3,0000:bb:00.0\n"
                "3,0000:cc:00.0\n4,garbage\n5,0000:dd:00.0\n")
        self.assertEqual(nvidia._pci_devices(rows), {5: "0000:dd:00.0"})

    def test_cuda_probe_failure_does_not_enable_gpu(self):
        log = logging.getLogger("test")
        for error in (subprocess.TimeoutExpired("cuda", 5), subprocess.CalledProcessError(1, "cuda")):
            with mock.patch("nvidia.subprocess.run") as run, self.assertLogs(log, level="ERROR"):
                run.side_effect = [mock.Mock(stdout="0,0000:01:00.0"), error]
                self.assertEqual(nvidia.resolve_gpu_ordinals([0], log), {})

    def test_format_and_parse_duration_edge_cases(self):
        self.assertEqual(tasks_mod.format_duration(3600), "1h")
        self.assertEqual(tasks_mod.format_duration(3605), "1h")
        self.assertEqual(tasks_mod.format_duration(3660), "1h1m")
        self.assertEqual(tasks_mod.format_duration(5400), "1h30m")

        self.assertEqual(tasks_mod.parse_duration("90"), 90.0)
        self.assertEqual(tasks_mod.parse_duration("1h30m"), 5400.0)
        self.assertEqual(tasks_mod.parse_duration("1h 30m"), 5400.0)
        self.assertEqual(tasks_mod.parse_duration("2d"), 172800.0)
        with self.assertRaises(ValueError):
            tasks_mod.parse_duration("1h30")
        with self.assertRaises(ValueError):
            tasks_mod.parse_duration("0")
        with self.assertRaises(ValueError):
            tasks_mod.parse_duration("")

    def test_pid_starttime_verification_rejects_mismatched_identity(self):
        my_pid = os.getpid()
        st = proc_mod.process_starttime(my_pid)
        if st is None:
            self.skipTest("/proc not available")
        self.assertTrue(proc_mod.process_alive(my_pid, expected_starttime=st))
        self.assertFalse(proc_mod.process_alive(my_pid, expected_starttime=st + 1))

    def test_gpu_resize_and_trim_excess_slots(self):
        gpu = sched_mod.GPU(0, tasks_per_gpu=4)
        alloc = sched_mod.Allocation({"id": "t1", "gpu_count": 1}, [0])
        gpu.slots[3].allocation = alloc
        self.assertFalse(gpu.resize_slots(2))
        self.assertEqual(len(gpu.slots), 2)
        self.assertEqual(gpu.running_count, 1)
        self.assertEqual(gpu.free_slot_count, 1)

        extra_alloc = sched_mod.Allocation({"id": "t2", "gpu_count": 1}, [0])
        gpu.slots.append(sched_mod.Slot())
        gpu.slots[-1].allocation = extra_alloc
        gpu.slots[0].allocation = sched_mod.Allocation({"id": "t3", "gpu_count": 1}, [0])
        self.assertEqual(len(gpu.slots), 3)
        gpu.slots[-1].allocation = None
        gpu.trim_excess_free_slots()
        self.assertEqual(len(gpu.slots), 2)

    def test_drain_tracker_pins_gpus_without_flapping(self):
        tracker = sched_mod.DrainTracker(logging.getLogger("test-drain"))
        gpus = {i: sched_mod.GPU(i, tasks_per_gpu=2) for i in range(4)}
        alloc = sched_mod.Allocation({"id": "s", "gpu_count": 1}, [0])
        gpus[0].slots[0].allocation = alloc
        gpus[1].slots[0].allocation = alloc
        gpus[2].slots[0].allocation = alloc
        gpus[2].slots[1].allocation = alloc
        gpus[3].slots[0].allocation = alloc
        gpus[3].slots[1].allocation = alloc

        task = {"id": "multi_1", "gpu_count": 2}
        draining: set[int] = set()
        tracker.maybe_drain(task, 2, exclusive=True, gpus=gpus, drain_after=10.0, draining=draining)
        self.assertEqual(draining, set())
        tracker._blocked_since["multi_1"] -= 20.0

        tracker.maybe_drain(task, 2, exclusive=True, gpus=gpus, drain_after=10.0, draining=draining)
        self.assertEqual(draining, {0, 1})

        gpus[2].slots[0].allocation = None
        gpus[2].slots[1].allocation = None
        draining2: set[int] = set()
        tracker.maybe_drain(task, 2, exclusive=True, gpus=gpus, drain_after=10.0, draining=draining2)
        self.assertEqual(draining2, {0, 1})

    def test_task_dir_cache_detects_same_mtime_same_size_atomic_replace(self):
        import common as common_mod

        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp) / "queue"
            qdir.mkdir()
            cache = common_mod.TaskDirCache()
            p = qdir / "t1.json"
            p.write_text(json.dumps({"id": "t1", "priority": 1}) + "\n")
            fixed_ns = 1_700_000_000_000_000_000
            os.utime(p, ns=(fixed_ns, fixed_ns))

            first = cache.list_tasks(qdir)
            self.assertEqual(first[0]["priority"], 1)

            tmp_file = qdir / ".t1.tmp"
            tmp_file.write_text(json.dumps({"id": "t1", "priority": 2}) + "\n")
            os.utime(tmp_file, ns=(fixed_ns, fixed_ns))
            tmp_file.replace(p)
            os.utime(p, ns=(fixed_ns, fixed_ns))

            second = cache.list_tasks(qdir)
            self.assertEqual(second[0]["priority"], 2)


class HardeningIntegrationTests(unittest.TestCase):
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
        install_fake_gpus(self.fakebin, self.env)
        self.env["PYTHONUNBUFFERED"] = "1"
        (self.fakebin / "torch.py").write_text("raise ImportError('torch disabled in tests')\n")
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
        db_path = self.sched / "state.db"
        if db_path.exists():
            try:
                with store_mod.TaskStore(db_path) as st:
                    for t in st.list_tasks("running"):
                        pid = t.get("pid")
                        if pid:
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass
        self.tmp.cleanup()

    def _open_store(self) -> store_mod.TaskStore:
        return store_mod.TaskStore(self.sched / "state.db")

    def has_task(self, state: str, task_id: str) -> bool:
        with self._open_store() as st:
            return st.get_task_state(task_id) == state

    def task_json(self, state: str, task_id: str) -> dict:
        with self._open_store() as st:
            t = st.get_task(task_id)
            self.assertIsNotNone(t, f"task {task_id} not found in state.db")
            self.assertEqual(t["_state"], state, f"expected {task_id} in {state}, got {t['_state']}")
            t.pop("_state", None)
            return t

    def put_task(self, state: str, record: dict) -> None:
        rec = dict(record)
        rec["_state"] = state
        with self._open_store() as st:
            st.enqueue_tasks([rec])

    def write_config(self, **overrides):
        cfg = {
            "gpu_indices": [0],
            "warmup_gb": 0.0,
            "warmup_enabled": True,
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
        self.wait_for(lambda: (self.sched / "dispatcher.pid").exists(), timeout=5)
        self.assertIsNone(proc.poll())
        return proc

    def stop_dispatcher(self, proc: subprocess.Popen):
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        self.wait_for(lambda: not (self.sched / "dispatcher.pid").exists(), timeout=5)

    def wait_for(self, predicate, timeout=6):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("condition did not become true before timeout")

    def test_manual_retry_resets_retry_budget_and_preserves_array_index(self):
        self.write_config()
        script = self.write_script(
            "flaky_array.sh",
            'n=$(cat count.txt 2>/dev/null || echo 0)\n'
            'n=$((n + 1))\n'
            'printf "%s" "$n" > count.txt\n'
            'echo "run-$n-idx-$GPU_SCHEDULER_ARRAY_INDEX"\n'
            '[ "$n" -ge 4 ] || exit 2\n',
        )

        d = self.start_dispatcher()
        tid = self.run_cli("gpu-enqueue", script, "--array", "1", "--retries", "1").stdout.strip()
        self.wait_for(lambda: self.has_task("failed", tid))
        failed = self.task_json("failed", tid)
        self.assertEqual(failed["array_index"], 0)
        self.assertEqual(failed["attempt"], 1)

        log_text = (self.sched / "logs" / f"{tid}.log").read_text()
        self.assertIn("run-1-idx-0", log_text)
        self.assertIn("run-2-idx-0", log_text)
        self.assertIn("retry attempt 1/1", log_text)

        self.run_cli("gpu-scheduler", "retry", tid)
        self.wait_for(lambda: self.has_task("done", tid))
        done = self.task_json("done", tid)
        self.assertEqual(done["array_index"], 0)
        self.assertEqual(done["attempt"], 1)
        self.assertEqual((self.work / "count.txt").read_text(), "4")
        self.stop_dispatcher(d)

    def test_delete_transitive_multi_hop_cascade_offline_and_live(self):
        self.write_config(gpu_indices=[])
        s = self.write_script("noop.sh", "true\n")

        # Offline: A -> B -> C
        a = self.run_cli("gpu-enqueue", s).stdout.strip()
        b = self.run_cli("gpu-enqueue", s, "--after", a).stdout.strip()
        c = self.run_cli("gpu-enqueue", s, "--after", b).stdout.strip()
        self.run_cli("gpu-delete", a)
        self.assertFalse(self.has_task("queue", a))
        self.assertTrue(self.has_task("failed", b))
        self.assertTrue(self.has_task("failed", c))

        # Live dispatcher: D -> E -> F
        d = self.start_dispatcher()
        t_d = self.run_cli("gpu-enqueue", s).stdout.strip()
        t_e = self.run_cli("gpu-enqueue", s, "--after", t_d).stdout.strip()
        t_f = self.run_cli("gpu-enqueue", s, "--after", t_e).stdout.strip()
        self.run_cli("gpu-delete", t_d)
        self.assertFalse(self.has_task("queue", t_d))
        self.assertTrue(self.has_task("failed", t_e))
        self.assertTrue(self.has_task("failed", t_f))
        self.assertEqual(list((self.sched / "requests").glob("*.json")), [])
        self.stop_dispatcher(d)

    def test_live_delete_releases_pending_gated_launch_immediately(self):
        self.write_config(gpu_ready_free_frac=0.9, gpu_ready_timeout=30.0)
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text('#!/usr/bin/env bash\necho "100, 1000"\n')
        fake_smi.chmod(0o755)
        s = self.write_script("gated.sh", "printf ran > gated.ran\n")

        d = self.start_dispatcher()
        tid = self.run_cli("gpu-enqueue", s).stdout.strip()
        time.sleep(0.4)
        self.assertTrue(self.has_task("queue", tid))
        self.assertFalse((self.work / "gated.ran").exists())

        t0 = time.monotonic()
        self.run_cli("gpu-delete", tid)
        self.assertLess(time.monotonic() - t0, 4.0)
        self.assertFalse(self.has_task("queue", tid))
        self.stop_dispatcher(d)

    def test_malformed_queue_record_does_not_crash_dispatcher(self):
        self.write_config()
        good = self.write_script("good.sh", "echo ok\n")
        # Insert malformed queued records directly into SQLite (empty script, bad env key).
        self.put_task("queue", {"id": "20260101_000000_bad001", "script": "", "priority": -5})
        self.put_task("queue", {"id": "20260101_000000_bad002", "script": str(good), "env": {"": "bad"}})

        d = self.start_dispatcher()
        good_id = self.run_cli("gpu-enqueue", good).stdout.strip()

        self.wait_for(lambda: self.has_task("done", good_id))
        self.wait_for(lambda: self.has_task("failed", "20260101_000000_bad001"))
        self.wait_for(lambda: self.has_task("failed", "20260101_000000_bad002"))
        self.assertIsNone(d.poll(), "dispatcher must stay alive after malformed queue records")
        self.stop_dispatcher(d)

    def test_stale_pidfile_does_not_break_start_command(self):
        self.write_config(gpu_indices=[])
        (self.sched / "dispatcher.pid").write_text("999999\n")

        self.run_cli("gpu-scheduler", "start")
        try:
            pid = int((self.sched / "dispatcher.pid").read_text().strip())
            self.assertNotEqual(pid, 999999)
            self.run_cli("gpu-scheduler", "stop")
        finally:
            if (self.sched / "dispatcher.pid").exists():
                try:
                    os.kill(int((self.sched / "dispatcher.pid").read_text().strip()), signal.SIGTERM)
                except Exception:
                    pass

    def test_gc_protects_running_task_dependencies(self):
        self.write_config()
        old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
        fresh = datetime.now(timezone.utc).isoformat()
        self.put_task("done", {
            "id": "20200101_000000_rundep", "script": "/x.sh", "end_time": old, "returncode": 0,
        })
        self.put_task("running", {
            "id": "20200101_000000_active", "script": "/y.sh", "start_time": fresh,
            "depends_on": ["20200101_000000_rundep"], "gpu_indices": [0],
        })

        self.run_cli("gpu-scheduler", "gc", "--days", "30")
        self.assertTrue(self.has_task("done", "20200101_000000_rundep"))

    def test_logs_zero_lines_and_glob_safety(self):
        self.write_config()
        (self.sched / "dispatcher.log").write_text("line1\nline2\nline3\n")
        (self.sched / "logs" / "warmup_gpu0.log").write_text("warmup\n")
        (self.sched / "logs" / "20260101_000000_abc123.log").write_text("task-output\n")

        out_zero = self.run_cli("gpu-scheduler", "logs", "-n", "0").stdout
        self.assertEqual(out_zero, "")

        glob_attempt = self.run_cli("gpu-scheduler", "logs", "*", check=False)
        self.assertNotEqual(glob_attempt.returncode, 0)

        warmup_attempt = self.run_cli("gpu-scheduler", "logs", "w", check=False)
        self.assertNotEqual(warmup_attempt.returncode, 0)

        ok = self.run_cli("gpu-scheduler", "logs", "20260101_000000_abc").stdout
        self.assertEqual(ok, "task-output\n")

    def test_enqueue_rejects_empty_env_key(self):
        self.write_config()
        s = self.write_script("env_test.sh", "true\n")
        res = self.run_cli("gpu-enqueue", s, "--env", "=val", check=False)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid variable", res.stderr)

    def test_status_displays_disabled_warmup_and_exclusive_badge(self):
        self.run_cli("gpu-scheduler", "init", "--gpus", "0", "--no-warmup", "--metrics-interval", "5")
        cfg = json.loads((self.sched / "config.json").read_text())
        self.assertFalse(cfg["warmup_enabled"])
        self.assertEqual(cfg["metrics_interval"], 5.0)

        s = self.write_script("excl.sh", "true\n")
        self.run_cli("gpu-enqueue", s, "--exclusive")

        st1 = self.run_cli("gpu-status", check=False).stdout
        st2 = self.run_cli("gpu-scheduler", "status").stdout
        self.assertIn("disabled", st1)
        self.assertIn("1 GPU excl", st1)
        self.assertIn("disabled", st2)
        self.assertIn("1 GPU excl", st2)

    def test_stats_gpu_time_weighted_util_and_days_validation(self):
        self.write_config(gpu_indices=[0, 1, 2, 3])
        now = datetime.now(tz=timezone.utc)
        iso = lambda mins: (now - timedelta(minutes=mins)).isoformat()
        self.put_task("done", {
            "id": "20260601_000000_u1", "script": "/a.sh",
            "enqueue_time": iso(70), "start_time": iso(61), "end_time": iso(1),
            "gpu_count": 1, "gpu_indices": [0], "returncode": 0,
            "gpu_metrics": {"avg_util": 10.0, "peak_mem_mib": 1024, "samples": 5},
        })
        self.put_task("done", {
            "id": "20260601_000000_u3", "script": "/b.sh",
            "enqueue_time": iso(70), "start_time": iso(61), "end_time": iso(1),
            "gpu_count": 3, "gpu_indices": [1, 2, 3], "returncode": 0,
            "gpu_metrics": {"avg_util": 90.0, "peak_mem_mib": 2048, "samples": 5},
        })

        stats = json.loads(self.run_cli("gpu-scheduler", "stats", "--json").stdout)
        self.assertAlmostEqual(stats["avg_util"], 70.0)

        bad = self.run_cli("gpu-scheduler", "stats", "--days", "0", check=False)
        self.assertNotEqual(bad.returncode, 0)

    def test_nuke_stops_all_and_cleans_artifacts(self):
        self.write_config()
        s = self.write_script("nuke_target.sh", "sleep 30\n")
        self.start_dispatcher()
        run_id = self.run_cli("gpu-enqueue", s).stdout.strip()
        self.wait_for(lambda: self.has_task("running", run_id))
        q_id = self.run_cli("gpu-enqueue", s).stdout.strip()
        self.run_cli("gpu-scheduler", "pause")

        self.run_cli("gpu-scheduler", "nuke", "--yes")

        self.assertFalse((self.sched / "dispatcher.pid").exists())
        self.assertFalse((self.sched / "paused").exists())
        self.assertFalse((self.sched / "dispatcher.sock").exists())
        self.assertFalse(self.has_task("queue", q_id))
        failed = self.task_json("failed", run_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("nuke", failed["failure_note"])

    def test_recovery_ignores_recycled_pid_with_wrong_starttime(self):
        self.write_config()
        unrelated = subprocess.Popen(["sleep", "30"])
        try:
            real_st = proc_mod.process_starttime(unrelated.pid)
            if real_st is None:
                self.skipTest("/proc not available")
            self.put_task("running", {
                "id": "20260101_000000_stale1",
                "script": "/nonexistent.sh",
                "gpu_indices": [0],
                "gpu_index": 0,
                "gpu_count": 1,
                "pid": unrelated.pid,
                "pid_starttime": real_st + 9999,
            })
            d = self.start_dispatcher()
            self.wait_for(lambda: self.has_task("failed", "20260101_000000_stale1"))
            self.assertIsNone(unrelated.poll())
            self.stop_dispatcher(d)
        finally:
            unrelated.kill()
            unrelated.wait()

    def test_gpu_scheduler_home_env_override(self):
        custom_home = self.home / "custom_sched"
        env = dict(self.env)
        env["GPU_SCHEDULER_HOME"] = str(custom_home)
        self.run_cli("gpu-scheduler", "init", "--gpus", "0", "--no-warmup", env=env)
        self.assertTrue((custom_home / "config.json").exists())
        self.assertTrue((custom_home / "state.db").exists())

    def test_warmup_handles_sigterm_cleanly(self):
        with subprocess.Popen(
            [sys.executable, str(self.lib / "warmup.py")],
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc:
            time.sleep(0.3)
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=3)
            self.assertEqual(rc, 0)

    def test_install_and_uninstall_scripts_and_pid_safety(self):
        inst_home = self.home / "inst_test"
        inst_home.mkdir()
        (inst_home / ".gpu-scheduler").mkdir()
        decoy = subprocess.Popen(["sleep", "30"])
        try:
            (inst_home / ".gpu-scheduler" / "dispatcher.pid").write_text(f"{decoy.pid}\n")
            env = dict(self.env)
            env["HOME"] = str(inst_home)
            env["PATH"] = f"{inst_home}/.local/bin:{self.env['PATH']}"

            res = subprocess.run(
                ["bash", str(REPO / "install.sh")],
                cwd=REPO, env=env, text=True, capture_output=True, timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIsNone(decoy.poll(), "install.sh must not kill unrelated PID")
            for mod in ("common.py", "dispatcher.py", "ipc.py", "migrate.py", "nvidia.py",
                        "proc.py", "scheduler.py", "store.py", "tasks.py", "warmup.py", "watch.py"):
                self.assertTrue((inst_home / ".gpu-scheduler" / "lib" / mod).exists())
            ver = subprocess.run(
                [str(inst_home / ".local/bin/gpu-scheduler"), "--version"],
                env=env, text=True, capture_output=True, timeout=5,
            )
            self.assertEqual(ver.returncode, 0)
            self.assertIn("2.1.0", ver.stdout)

            un = subprocess.run(
                ["bash", str(REPO / "uninstall.sh"), "--purge"],
                cwd=REPO, env=env, text=True, capture_output=True, timeout=15,
            )
            self.assertEqual(un.returncode, 0, un.stderr)
            self.assertFalse((inst_home / ".gpu-scheduler").exists())
            self.assertFalse((inst_home / ".local/bin/gpu-scheduler").exists())
        finally:
            decoy.kill()
            decoy.wait()


class WatchActionSafetyTests(unittest.TestCase):
    def test_captured_task_id_prevents_acting_on_moved_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_home = os.environ.get("HOME")
            old_common = sys.modules.pop("common", None)
            old_watch = sys.modules.pop("watch", None)
            try:
                home = Path(tmp)
                sched = home / ".gpu-scheduler"
                for d in ("logs", "exit-codes"):
                    (sched / d).mkdir(parents=True)
                os.environ["HOME"] = str(home)
                import common as common_mod
                import watch as watch_mod

                with common_mod.open_store(auto_migrate=False) as st:
                    st.enqueue_tasks([
                        {"id": "task_a", "script": "/a.sh", "priority": 0, "enqueue_time": "2026-01-01T00:00:00+00:00"},
                        {"id": "task_b", "script": "/b.sh", "priority": 0, "enqueue_time": "2026-01-01T00:01:00+00:00"},
                    ])

                state = watch_mod.WatchState()
                state.selected_task_id = "task_b"
                ok = watch_mod.watch_change_priority_selected(
                    state, -5, task_id="task_a", row_state="queue"
                )
                self.assertTrue(ok)
                with common_mod.open_store(auto_migrate=False) as st:
                    self.assertEqual(st.get_task("task_a")["priority"], -5)
                    self.assertEqual(st.get_task("task_b")["priority"], 0)

                (sched / "warmup_0.pid").write_text("999999\n")
                self.assertEqual(watch_mod.gpu_activity(0, 0, dispatcher_running=True), "idle")
                self.assertEqual(watch_mod.gpu_activity(0, 0, dispatcher_running=False), "idle")
            finally:
                sys.modules.pop("watch", None)
                sys.modules.pop("common", None)
                if old_common is not None:
                    sys.modules["common"] = old_common
                if old_watch is not None:
                    sys.modules["watch"] = old_watch
                if old_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home


if __name__ == "__main__":
    unittest.main()
