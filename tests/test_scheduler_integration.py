import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fake_gpus import install_fake_gpus

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import store as store_mod


class SchedulerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.sched = self.home / ".gpu-scheduler"
        self.lib = self.sched / "lib"
        self.work = self.home / "work"
        self.fakebin = self.home / "fakebin"
        self.work.mkdir()
        self.fakebin.mkdir()
        for name in (
            "logs",
            "exit-codes",
            "requests",
            "request-results",
            "lib",
        ):
            (self.sched / name).mkdir(parents=True, exist_ok=True)
        for src in (REPO / "src").glob("*.py"):
            shutil.copy2(src, self.lib / src.name)
        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home)
        self.env.pop("GPU_SCHEDULER_HOME", None)
        self.env.pop("GPU_SCHEDULER_DB", None)
        install_fake_gpus(self.fakebin, self.env)
        self.env["PYTHONUNBUFFERED"] = "1"
        # Keep test warmups off real GPUs: warmup.py parks itself when torch
        # is unavailable, which still exercises the spawn/SIGTERM lifecycle.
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

    def write_config(self, *, tasks_per_gpu=1, ready_free_frac=0.0, ready_timeout=0.2,
                     gpu_indices=None, poll_interval=0.05, warmup_enabled=True,
                     metrics_interval=0.0, multi_gpu_drain_sec=None):
        cfg = {
            "gpu_indices": [0] if gpu_indices is None else gpu_indices,
            "warmup_gb": 0.0,
            "warmup_enabled": warmup_enabled,
            "poll_interval": poll_interval,
            "tasks_per_gpu": tasks_per_gpu,
            "gpu_ready_free_frac": ready_free_frac,
            "gpu_ready_timeout": ready_timeout,
            "metrics_interval": metrics_interval,
        }
        if multi_gpu_drain_sec is not None:
            cfg["multi_gpu_drain_sec"] = multi_gpu_drain_sec
        (self.sched / "config.json").write_text(json.dumps(cfg) + "\n")

    def write_script(self, name: str, body: str) -> Path:
        path = self.work / name
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        path.chmod(0o755)
        return path

    def run_cli(self, script: str, *args: str, check=True) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [sys.executable, str(REPO / "bin" / script), *map(str, args)],
            cwd=self.work,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=10,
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
        self.assertIsNone(proc.poll(), "dispatcher exited during startup")
        return proc

    def stop_dispatcher(self, proc: subprocess.Popen):
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        self.wait_for(lambda: not (self.sched / "dispatcher.pid").exists(), timeout=5)

    def wait_for(self, predicate, timeout=5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("condition did not become true before timeout")

    def pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            try:
                after_name = stat.read_text().rsplit(")", 1)[1].strip()
                if after_name.startswith("Z"):
                    return False
            except Exception:
                pass
        return True

    def has_task(self, state: str, task_id: str) -> bool:
        with store_mod.TaskStore(self.sched / "state.db") as st:
            return st.get_task_state(task_id) == state

    def task_ids(self, state: str) -> set[str]:
        with store_mod.TaskStore(self.sched / "state.db") as st:
            return st.all_task_ids(states=(state,))

    def put_task(self, state: str, record: dict) -> None:
        rec = dict(record)
        rec["_state"] = state
        with store_mod.TaskStore(self.sched / "state.db") as st:
            st.enqueue_tasks([rec])

    def task_json(self, state: str, task_id: str) -> dict:
        with store_mod.TaskStore(self.sched / "state.db") as st:
            t = st.get_task(task_id)
            self.assertIsNotNone(t, f"task {task_id} not found")
            self.assertEqual(t["_state"], state, f"expected {task_id} in {state}, got {t['_state']}")
            t.pop("_state", None)
            return t

    def test_restart_recovers_live_task_before_dispatching_more_work(self):
        self.write_config(tasks_per_gpu=2)
        first = self.write_script(
            "first.sh",
            'printf start > first.started\nsleep 1.2\nprintf done > first.done\n',
        )
        second = self.write_script(
            "second.sh",
            'printf start > second.started\n',
        )

        d1 = self.start_dispatcher()
        first_id = self.run_cli("gpu-enqueue", first, "--exclusive").stdout.strip()
        self.wait_for(lambda: self.has_task("running", first_id))
        self.stop_dispatcher(d1)

        d2 = self.start_dispatcher()
        second_id = self.run_cli("gpu-enqueue", second).stdout.strip()
        time.sleep(0.3)
        self.assertFalse((self.work / "second.started").exists())
        self.assertTrue(self.has_task("queue", second_id))

        self.wait_for(lambda: (self.work / "second.started").exists(), timeout=4)
        self.wait_for(lambda: self.has_task("done", first_id), timeout=4)
        self.wait_for(lambda: self.has_task("done", second_id), timeout=4)
        self.stop_dispatcher(d2)

    def test_second_slot_dispatch_does_not_wait_for_full_free_vram(self):
        self.write_config(tasks_per_gpu=2, ready_free_frac=0.9, ready_timeout=0.2, warmup_enabled=False)
        counter = self.home / "nvidia-smi.count"
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            f"count_file={counter}\n"
            'n=$(cat "$count_file" 2>/dev/null || echo 0)\n'
            "n=$((n + 1))\n"
            'printf "%s" "$n" > "$count_file"\n'
            'if [ "$n" -eq 1 ]; then echo "950, 1000"; else echo "100, 1000"; fi\n'
        )
        fake_smi.chmod(0o755)
        a = self.write_script("a.sh", "sleep 0.6\n")
        b = self.write_script("b.sh", "sleep 0.6\n")

        d = self.start_dispatcher()
        a_id = self.run_cli("gpu-enqueue", a).stdout.strip()
        b_id = self.run_cli("gpu-enqueue", b).stdout.strip()
        self.wait_for(
            lambda: self.has_task("running", a_id)
            and self.has_task("running", b_id),
            timeout=3,
        )
        self.stop_dispatcher(d)

    def test_enqueue_gpu_count_defaults_and_validates(self):
        self.write_config(gpu_indices=[0, 1])
        script = self.write_script("gpu_count.sh", "true\n")

        default_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        two_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        exclusive_id = self.run_cli("gpu-enqueue", script, "--exclusive").stdout.strip()
        cpu_id = self.run_cli("gpu-enqueue", script, "--cpu").stdout.strip()
        invalid = self.run_cli("gpu-enqueue", script, "--gpus", "0", check=False)
        oversized = self.run_cli("gpu-enqueue", script, "--gpus", "3", check=False)
        mixed = self.run_cli("gpu-enqueue", script, "--cpu", "--gpus", "1", check=False)
        exclusive_cpu = self.run_cli("gpu-enqueue", script, "--cpu", "--exclusive", check=False)

        self.assertEqual(self.task_json("queue", default_id)["gpu_count"], 1)
        self.assertEqual(self.task_json("queue", two_id)["gpu_count"], 2)
        exclusive_task = self.task_json("queue", exclusive_id)
        self.assertEqual(exclusive_task["gpu_count"], 1)
        self.assertTrue(exclusive_task["exclusive"])
        cpu_task = self.task_json("queue", cpu_id)
        self.assertTrue(cpu_task["cpu"])
        self.assertEqual(cpu_task["gpu_count"], 0)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("--gpus must be >= 1", invalid.stderr)
        self.assertNotEqual(oversized.returncode, 0)
        self.assertIn("exceeds the managed GPU pool", oversized.stderr)
        self.assertNotEqual(mixed.returncode, 0)
        self.assertIn("not allowed with argument", mixed.stderr)
        self.assertNotEqual(exclusive_cpu.returncode, 0)
        self.assertIn("--exclusive cannot be combined with --cpu", exclusive_cpu.stderr)

    def test_cpu_task_runs_without_gpu_assignment_or_slots(self):
        self.write_config(gpu_indices=[])
        cpu = self.write_script(
            "cpu_env.sh",
            'printf "cuda=%s\\nindices=%s\\ncount=%s\\nindex=%s\\n" '
            '"$CUDA_VISIBLE_DEVICES" "$GPU_SCHEDULER_GPU_INDICES" '
            '"$GPU_SCHEDULER_GPU_COUNT" "$GPU_SCHEDULER_GPU_INDEX" > cpu.env\n'
            "sleep 0.6\n",
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", cpu, "--cpu").stdout.strip()
        self.wait_for(lambda: self.has_task("running", task_id))

        running = self.task_json("running", task_id)
        self.assertTrue(running["cpu"])
        self.assertEqual(running["gpu_count"], 0)
        self.assertEqual(running["gpu_indices"], [])
        self.assertNotIn("gpu_index", running)

        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertEqual(status["slots"], {"total": 0, "used": 0, "free": 0})

        self.wait_for(lambda: self.has_task("done", task_id), timeout=4)
        env_lines = (self.work / "cpu.env").read_text().splitlines()
        self.assertEqual(env_lines, ["cuda=", "indices=", "count=0", "index="])
        self.stop_dispatcher(d)

    def test_cpu_tasks_backfill_same_priority_but_not_lower_priority(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        blocker = self.write_script("cpu_prio_blocker.sh", "printf start > blocker.started\nsleep 1.1\n")
        large = self.write_script("cpu_prio_large.sh", "printf start > large.started\nsleep 0.2\n")
        same = self.write_script("cpu_prio_same.sh", "printf start > same_cpu.started\nsleep 0.2\n")
        low = self.write_script("cpu_prio_low.sh", "printf start > low_cpu.started\n")

        d = self.start_dispatcher()
        blocker_id = self.run_cli("gpu-enqueue", blocker, "--priority", "-10").stdout.strip()
        self.wait_for(lambda: self.has_task("running", blocker_id))

        large_id = self.run_cli("gpu-enqueue", large, "--gpus", "2").stdout.strip()
        same_id = self.run_cli("gpu-enqueue", same, "--cpu").stdout.strip()
        low_id = self.run_cli("gpu-enqueue", low, "--cpu", "--priority", "1").stdout.strip()

        self.wait_for(lambda: (self.work / "same_cpu.started").exists(), timeout=3)
        self.assertTrue(self.has_task("queue", large_id))
        time.sleep(0.3)
        self.assertFalse((self.work / "low_cpu.started").exists())
        self.assertTrue(self.has_task("queue", low_id))

        self.wait_for(lambda: (self.work / "large.started").exists(), timeout=4)
        self.wait_for(lambda: (self.work / "low_cpu.started").exists(), timeout=4)
        for task_id in (blocker_id, large_id, same_id, low_id):
            self.wait_for(lambda task_id=task_id: self.has_task("done", task_id), timeout=4)
        self.stop_dispatcher(d)

    def test_faulted_and_missing_gpus_do_not_hide_later_devices(self):
        self.write_config(gpu_indices=[5, 6, 7], warmup_enabled=False)
        (self.home / "gpus.csv").write_text("6, 00000000:06:00.0\n7, 00000000:07:00.0\n")
        script = self.write_script("gpu.sh", 'echo "$CUDA_VISIBLE_DEVICES" > visible\n')
        d = self.start_dispatcher()
        tid = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: self.has_task("done", tid))
        self.assertEqual(self.task_json("done", tid)["gpu_indices"], [7])
        self.assertEqual((self.work / "visible").read_text().strip(), "6")
        self.stop_dispatcher(d)

    def test_missing_pci_match_keeps_job_queued_until_reload(self):
        self.write_config(gpu_indices=[7], warmup_enabled=False)
        script = self.write_script("gpu.sh", 'echo "$CUDA_VISIBLE_DEVICES" > visible\n')
        tid = self.run_cli("gpu-enqueue", script).stdout.strip()
        d = self.start_dispatcher()
        self.wait_for(lambda: "GPU 7: no unique CUDA device" in (self.sched / "dispatcher.log").read_text())
        self.assertTrue(self.has_task("queue", tid))
        (self.home / "gpus.csv").write_text("7, 00000000:07:00.0\n")
        self.write_config(gpu_indices=[7], warmup_enabled=False, tasks_per_gpu=2)
        d.send_signal(signal.SIGHUP)
        self.wait_for(lambda: self.has_task("done", tid))
        self.assertEqual((self.work / "visible").read_text().strip(), "6")
        self.stop_dispatcher(d)

    def test_warmup_uses_validated_ordinal(self):
        self.write_config(gpu_indices=[6, 7])
        (self.home / "gpus.csv").write_text("6, 00000000:06:00.0\n7, 00000000:07:00.0\n")
        (self.lib / "warmup.py").write_text(
            "import os, signal, pathlib\n"
            "pathlib.Path(os.environ['HOME'], 'warmup.env').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
            "signal.pause()\n"
        )
        d = self.start_dispatcher()
        self.wait_for(lambda: (self.home / "warmup.env").exists())
        self.assertEqual((self.home / "warmup.env").read_text(), "6")
        self.assertFalse((self.sched / "warmup_6.pid").exists())
        self.stop_dispatcher(d)

    def test_warmup_waits_for_memory_and_task_rechecks_after_warmup(self):
        self.write_config(ready_free_frac=0.9, ready_timeout=10)
        memory = self.home / "memory"
        memory.write_text("100, 1000")
        smi = self.fakebin / "nvidia-smi"
        smi.write_text('#!/bin/bash\ncat "$HOME/memory"\n')
        smi.chmod(0o755)
        pidfile = self.sched / "warmup_0.pid"
        log = self.sched / "dispatcher.log"
        d = self.start_dispatcher()
        self.wait_for(lambda: "waiting for memory" in log.read_text())
        self.assertFalse(pidfile.exists())
        memory.write_text("950, 1000")
        self.wait_for(pidfile.exists)
        memory.write_text("100, 1000")
        script = self.write_script("gated.sh", "true\n")
        tid = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: log.read_text().count("waiting for memory") >= 2)
        self.assertTrue(self.has_task("queue", tid))
        self.assertFalse(pidfile.exists())
        memory.write_text("950, 1000")
        self.wait_for(lambda: self.has_task("done", tid))
        self.stop_dispatcher(d)

    def test_failed_memory_probe_does_not_start_warmup(self):
        self.write_config(ready_free_frac=0.9)
        smi = self.fakebin / "nvidia-smi"
        smi.write_text("#!/bin/bash\nexit 1\n")
        smi.chmod(0o755)
        d = self.start_dispatcher()
        self.wait_for(lambda: "free memory unavailable" in (self.sched / "dispatcher.log").read_text())
        self.assertFalse((self.sched / "warmup_0.pid").exists())
        self.stop_dispatcher(d)

    def test_multi_gpu_task_gets_env_and_exclusive_gpus(self):
        self.write_config(tasks_per_gpu=2, gpu_indices=[0, 7])
        (self.home / "gpus.csv").write_text("0, 0000:00:00.0\n7, 0000:07:00.0\n")
        multi = self.write_script(
            "multi_env.sh",
            'printf "cuda=%s\\nindices=%s\\ncount=%s\\nindex=%s\\n" '
            '"$CUDA_VISIBLE_DEVICES" "$GPU_SCHEDULER_GPU_INDICES" '
            '"$GPU_SCHEDULER_GPU_COUNT" "$GPU_SCHEDULER_GPU_INDEX" > multi.env\n'
            "sleep 0.7\n",
        )
        single = self.write_script("single_after_multi.sh", "printf start > single.started\n")

        d = self.start_dispatcher()
        multi_id = self.run_cli("gpu-enqueue", multi, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: self.has_task("running", multi_id))
        running = self.task_json("running", multi_id)
        self.assertEqual(running["gpu_count"], 2)
        self.assertEqual(running["gpu_indices"], [0, 7])
        self.assertEqual(running["gpu_index"], 0)

        single_id = self.run_cli("gpu-enqueue", single).stdout.strip()
        time.sleep(0.2)
        self.assertFalse((self.work / "single.started").exists())
        self.assertTrue(self.has_task("queue", single_id))

        self.wait_for(lambda: (self.work / "single.started").exists(), timeout=4)
        env_lines = (self.work / "multi.env").read_text().splitlines()
        self.assertEqual(env_lines, ["cuda=0,6", "indices=0,7", "count=2", "index=0"])
        self.wait_for(lambda: self.has_task("done", multi_id), timeout=4)
        self.wait_for(lambda: self.has_task("done", single_id), timeout=4)
        self.stop_dispatcher(d)

    def test_single_gpu_exclusive_task_reserves_all_slots(self):
        self.write_config(tasks_per_gpu=2)
        exclusive = self.write_script(
            "exclusive.sh", "printf start > exclusive.started\nsleep 0.7\n"
        )
        shared = self.write_script("shared.sh", "printf start > shared.started\n")

        d = self.start_dispatcher()
        exclusive_id = self.run_cli("gpu-enqueue", exclusive, "--exclusive").stdout.strip()
        self.wait_for(lambda: self.has_task("running", exclusive_id))

        running = self.task_json("running", exclusive_id)
        self.assertTrue(running["exclusive"])
        self.assertEqual(running["gpu_indices"], [0])
        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertEqual(status["slots"], {"total": 2, "used": 2, "free": 0})

        # A live capacity increase must not open a shareable slot beside an
        # already-running exclusive task.
        self.write_config(tasks_per_gpu=3)
        os.kill(d.pid, signal.SIGHUP)

        def dispatcher_reloaded_slots():
            log = self.sched / "dispatcher.log"
            return log.exists() and "tasks_per_gpu updated: 2 → 3" in log.read_text()

        self.wait_for(dispatcher_reloaded_slots)
        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertEqual(status["slots"], {"total": 3, "used": 3, "free": 0})

        shared_id = self.run_cli("gpu-enqueue", shared).stdout.strip()
        time.sleep(0.2)
        self.assertFalse((self.work / "shared.started").exists())
        self.assertTrue(self.has_task("queue", shared_id))

        self.wait_for(lambda: (self.work / "shared.started").exists(), timeout=4)
        self.wait_for(lambda: self.has_task("done", exclusive_id), timeout=4)
        self.wait_for(lambda: self.has_task("done", shared_id), timeout=4)
        self.stop_dispatcher(d)

    def test_same_priority_backfill_but_not_lower_priority(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        blocker = self.write_script("blocker.sh", "printf start > blocker.started\nsleep 1.2\n")
        large = self.write_script("large.sh", "printf start > large.started\nsleep 0.2\n")
        same = self.write_script("same_priority.sh", "printf start > same.started\nsleep 0.2\n")
        low = self.write_script("low_priority.sh", "printf start > low.started\n")

        d = self.start_dispatcher()
        blocker_id = self.run_cli("gpu-enqueue", blocker, "--priority", "-10").stdout.strip()
        self.wait_for(lambda: self.has_task("running", blocker_id))

        large_id = self.run_cli("gpu-enqueue", large, "--gpus", "2").stdout.strip()
        same_id = self.run_cli("gpu-enqueue", same).stdout.strip()
        low_id = self.run_cli("gpu-enqueue", low, "--priority", "1").stdout.strip()

        self.wait_for(lambda: (self.work / "same.started").exists(), timeout=3)
        self.assertTrue(self.has_task("queue", large_id))
        time.sleep(0.3)
        self.assertFalse((self.work / "low.started").exists())
        self.assertTrue(self.has_task("queue", low_id))

        self.wait_for(lambda: (self.work / "large.started").exists(), timeout=4)
        self.wait_for(lambda: (self.work / "low.started").exists(), timeout=4)
        for task_id in (blocker_id, large_id, same_id, low_id):
            self.wait_for(lambda task_id=task_id: self.has_task("done", task_id), timeout=4)
        self.stop_dispatcher(d)

    def test_stopped_defer_and_kill_gpu_preserve_multi_gpu_count(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        script = self.write_script("multi_control.sh", "sleep 5\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: self.has_task("running", task_id))
        self.stop_dispatcher(d)

        self.run_cli("gpu-scheduler", "defer", task_id[:12])
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse(self.has_task("running", task_id))

        d = self.start_dispatcher()
        self.wait_for(lambda: self.has_task("running", task_id))
        self.stop_dispatcher(d)

        self.run_cli("gpu-scheduler", "kill-gpu", "1")
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse(self.has_task("running", task_id))

    def test_live_kill_gpu_requeues_whole_multi_gpu_task(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1])
        script = self.write_script("multi_live_kill.sh", "sleep 5\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--gpus", "2").stdout.strip()
        self.wait_for(lambda: self.has_task("running", task_id))

        self.run_cli("gpu-scheduler", "kill-gpu", "1")

        self.wait_for(lambda: self.has_task("queue", task_id), timeout=4)
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertFalse(self.has_task("running", task_id))
        self.stop_dispatcher(d)

    def test_dependencies_resolve_prefixes_and_delete_cascades(self):
        self.write_config()
        parent = self.write_script("parent.sh", "true\n")
        child = self.write_script("child.sh", "true\n")

        parent_id = self.run_cli("gpu-enqueue", parent).stdout.strip()
        child_id = self.run_cli("gpu-enqueue", child, "--after", parent_id[:12]).stdout.strip()
        self.assertEqual(self.task_json("queue", child_id)["depends_on"], [parent_id])

        self.run_cli("gpu-delete", parent_id[:-2])
        self.assertFalse(self.has_task("queue", child_id))
        failed = self.task_json("failed", child_id)
        self.assertEqual(failed["returncode"], -2)
        self.assertIn("dependency deleted", failed["failure_note"])

    def test_retry_failed_task_moves_clean_task_back_to_queue(self):
        script = self.write_script("retry.sh", "true\n")
        task_id = "20260606_000000_retry1"
        failed_task = {
            "id": task_id,
            "script": str(script),
            "workdir": str(self.work),
            "env": {"MODE": "retry"},
            "priority": 5,
            "gpu_count": 2,
            "enqueue_time": "2026-06-06T00:00:00+00:00",
            "start_time": "2026-06-06T00:01:00+00:00",
            "end_time": "2026-06-06T00:02:00+00:00",
            "gpu_index": 0,
            "gpu_indices": [0, 1],
            "pid": 123,
            "returncode": 2,
            "failure_note": "failed for test",
        }
        self.put_task("failed", failed_task)
        (self.sched / "exit-codes" / f"{task_id}.rc").write_text("2\n")

        self.run_cli("gpu-scheduler", "retry", task_id[:12])

        self.assertFalse(self.has_task("failed", task_id))
        self.assertFalse((self.sched / "exit-codes" / f"{task_id}.rc").exists())
        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["script"], str(script))
        self.assertEqual(queued["workdir"], str(self.work))
        self.assertEqual(queued["env"], {"MODE": "retry"})
        self.assertEqual(queued["priority"], 5)
        self.assertEqual(queued["gpu_count"], 2)
        self.assertNotEqual(queued["enqueue_time"], failed_task["enqueue_time"])
        for key in ("start_time", "end_time", "gpu_index", "gpu_indices", "pid", "returncode", "failure_note"):
            self.assertNotIn(key, queued)

    def test_priority_change_is_processed_by_running_dispatcher(self):
        self.write_config(gpu_indices=[])
        script = self.write_script("priority.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        d = self.start_dispatcher()
        self.run_cli("gpu-scheduler", "priority", task_id[:12], "-7")

        self.assertEqual(self.task_json("queue", task_id)["priority"], -7)
        self.assertEqual(list((self.sched / "requests").glob("*.json")), [])
        self.assertEqual(list((self.sched / "request-results").glob("*.json")), [])
        self.stop_dispatcher(d)

    def test_defer_running_task_requeues_with_fresh_fifo_position(self):
        self.write_config(tasks_per_gpu=1)
        first = self.write_script(
            "defer_first.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> starts.log\nsleep 5\n',
        )
        second = self.write_script(
            "defer_second.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" > second.started\nsleep 2\n',
        )

        d = self.start_dispatcher()
        first_id = self.run_cli("gpu-enqueue", first).stdout.strip()
        self.wait_for(lambda: self.has_task("running", first_id))
        second_id = self.run_cli("gpu-enqueue", second).stdout.strip()
        self.wait_for(lambda: self.has_task("queue", second_id))
        second_enqueue_time = self.task_json("queue", second_id)["enqueue_time"]

        self.run_cli("gpu-scheduler", "defer", first_id[:12])

        self.wait_for(
            lambda: self.has_task("queue", first_id)
            and self.has_task("running", second_id),
            timeout=4,
        )
        requeued = self.task_json("queue", first_id)
        self.assertGreater(requeued["enqueue_time"], second_enqueue_time)
        self.assertEqual(requeued["script"], str(first))
        self.assertFalse(self.has_task("failed", first_id))
        self.stop_dispatcher(d)

    def test_kill_live_queued_task_moves_to_failed_without_returncode(self):
        self.write_config(gpu_indices=[])
        script = self.write_script("queued_kill.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        d = self.start_dispatcher()
        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.assertFalse(self.has_task("queue", task_id))
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed before start", failed["failure_note"])
        self.assertIn("end_time", failed)
        self.assertEqual(list((self.sched / "requests").glob("*.json")), [])
        self.assertEqual(list((self.sched / "request-results").glob("*.json")), [])
        self.stop_dispatcher(d)

    def test_kill_stopped_queued_task_moves_to_failed_without_returncode(self):
        self.write_config()
        script = self.write_script("stopped_queued_kill.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.assertFalse(self.has_task("queue", task_id))
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed before start", failed["failure_note"])

    def test_kill_live_running_task_kills_child_tree_and_failed_has_no_returncode(self):
        self.write_config(tasks_per_gpu=1)
        script = self.write_script(
            "running_kill_tree.sh",
            'printf start > parent.started\n'
            'sleep 60 & echo "$!" > child.pid\n'
            "wait\n",
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: self.has_task("running", task_id))
        self.wait_for(lambda: (self.work / "child.pid").exists())
        child_pid = int((self.work / "child.pid").read_text().strip())
        self.assertTrue(self.pid_alive(child_pid))

        self.run_cli("gpu-scheduler", "kill", task_id[:12])

        self.wait_for(lambda: self.has_task("failed", task_id), timeout=4)
        self.wait_for(lambda: not self.pid_alive(child_pid), timeout=4)
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("killed via gpu-scheduler kill", failed["failure_note"])
        self.assertFalse(self.has_task("running", task_id))
        self.assertFalse(self.has_task("queue", task_id))
        self.assertFalse((self.sched / "exit-codes" / f"{task_id}.rc").exists())
        self.stop_dispatcher(d)

    def test_timeout_kills_overrunning_task(self):
        self.write_config(tasks_per_gpu=1)
        script = self.write_script("overrun.sh", "printf start > overrun.started\nsleep 30\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--timeout", "1").stdout.strip()
        self.assertEqual(self.task_json("queue", task_id)["timeout"], 1.0)

        self.wait_for(lambda: (self.work / "overrun.started").exists(), timeout=4)
        self.wait_for(lambda: self.has_task("failed", task_id), timeout=6)
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.assertIn("timed out after 1s", failed["failure_note"])
        self.assertFalse(self.has_task("running", task_id))
        self.stop_dispatcher(d)

    def test_enqueue_timeout_accepts_durations_and_rejects_garbage(self):
        self.write_config()
        script = self.write_script("durations.sh", "true\n")

        task_id = self.run_cli("gpu-enqueue", script, "--timeout", "1h30m").stdout.strip()
        self.assertEqual(self.task_json("queue", task_id)["timeout"], 5400.0)

        bad = self.run_cli("gpu-enqueue", script, "--timeout", "soon", check=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("invalid duration", bad.stderr)

    def test_retries_requeue_failing_task_until_success(self):
        self.write_config(tasks_per_gpu=1)
        script = self.write_script(
            "flaky.sh",
            'n=$(cat flaky.count 2>/dev/null || echo 0)\n'
            "n=$((n + 1))\n"
            'printf "%s" "$n" > flaky.count\n'
            '[ "$n" -ge 3 ] || exit 7\n',
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--retries", "5").stdout.strip()

        self.wait_for(lambda: self.has_task("done", task_id), timeout=8)
        done = self.task_json("done", task_id)
        self.assertEqual(done["attempt"], 2)
        self.assertEqual(done["max_retries"], 5)
        self.assertIn("rc=7", done["last_failure"])
        self.assertEqual((self.work / "flaky.count").read_text(), "3")
        self.assertEqual(self.task_ids("failed"), set())
        self.stop_dispatcher(d)

    def test_retries_exhausted_lands_in_failed(self):
        self.write_config(tasks_per_gpu=1)
        script = self.write_script(
            "always_fail.sh",
            'n=$(cat fail.count 2>/dev/null || echo 0)\n'
            'printf "%s" "$((n + 1))" > fail.count\n'
            "exit 3\n",
        )

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script, "--retries", "2").stdout.strip()

        self.wait_for(lambda: self.has_task("failed", task_id), timeout=8)
        failed = self.task_json("failed", task_id)
        self.assertEqual(failed["returncode"], 3)
        self.assertEqual(failed["attempt"], 2)
        self.assertEqual((self.work / "fail.count").read_text(), "3")  # 1 try + 2 retries
        self.stop_dispatcher(d)

    def test_pause_holds_queue_and_resume_drains_it(self):
        self.write_config()
        script = self.write_script("paused.sh", "printf start > paused.started\n")

        d = self.start_dispatcher()
        self.run_cli("gpu-scheduler", "pause")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        time.sleep(0.5)
        self.assertTrue(self.has_task("queue", task_id))
        self.assertFalse((self.work / "paused.started").exists())
        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertTrue(status["paused"])

        self.run_cli("gpu-scheduler", "resume")
        self.wait_for(lambda: self.has_task("done", task_id), timeout=4)
        status = json.loads(self.run_cli("gpu-status", "--json").stdout)
        self.assertFalse(status["paused"])
        self.stop_dispatcher(d)

    def test_enqueue_wakes_dispatcher_before_poll_interval(self):
        # With a long poll interval, the SIGHUP poke from gpu-enqueue must
        # dispatch the task long before the next scheduled tick.
        self.write_config(poll_interval=10.0)
        script = self.write_script("instant.sh", "printf start > instant.started\n")

        d = self.start_dispatcher()
        time.sleep(0.5)   # let the dispatcher settle into its long sleep
        t0 = time.time()
        self.run_cli("gpu-enqueue", script)
        self.wait_for(lambda: (self.work / "instant.started").exists(), timeout=3)
        self.assertLess(time.time() - t0, 3.0)
        self.stop_dispatcher(d)

    def test_memory_gate_does_not_block_other_dispatch(self):
        # A GPU that never frees memory must not stall the scheduling loop:
        # CPU work keeps flowing while the GPU task waits at its gate.
        self.write_config(ready_free_frac=0.9, ready_timeout=5.0)
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text('#!/usr/bin/env bash\necho "100, 1000"\n')   # 10% free
        fake_smi.chmod(0o755)
        gpu_task = self.write_script("gated.sh", "printf start > gated.started\n")
        cpu_task = self.write_script("cpu_flow.sh", "printf start > cpu_flow.started\n")

        d = self.start_dispatcher()
        gpu_id = self.run_cli("gpu-enqueue", gpu_task).stdout.strip()
        cpu_id = self.run_cli("gpu-enqueue", cpu_task, "--cpu").stdout.strip()

        self.wait_for(lambda: self.has_task("done", cpu_id), timeout=3)
        self.assertFalse((self.work / "gated.started").exists())
        self.assertTrue(self.has_task("queue", gpu_id))
        self.stop_dispatcher(d)

    def test_pending_gated_task_can_be_killed_immediately(self):
        # Killing a task that is stuck behind a memory gate must work right
        # away — with the old blocking loop this request sat for 30 s.
        self.write_config(ready_free_frac=0.9, ready_timeout=30.0)
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text('#!/usr/bin/env bash\necho "100, 1000"\n')
        fake_smi.chmod(0o755)
        script = self.write_script("gated_kill.sh", "true\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        time.sleep(0.6)   # let the launch reserve its slot and start gating

        t0 = time.time()
        self.run_cli("gpu-scheduler", "kill", task_id[:12])
        self.assertLess(time.time() - t0, 5.0)
        self.wait_for(lambda: self.has_task("failed", task_id), timeout=3)
        failed = self.task_json("failed", task_id)
        self.assertNotIn("returncode", failed)
        self.stop_dispatcher(d)

    def test_no_warmup_config_disables_warmup_processes(self):
        self.write_config(warmup_enabled=False)
        script = self.write_script("nowarm.sh", "true\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: self.has_task("done", task_id), timeout=4)
        self.assertFalse((self.sched / "warmup_0.pid").exists())
        self.stop_dispatcher(d)

    def test_dispatcher_lock_rejects_second_instance(self):
        self.write_config()
        d1 = self.start_dispatcher()
        d2 = subprocess.Popen(
            [sys.executable, str(self.lib / "dispatcher.py")],
            cwd=self.work,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        d2.wait(timeout=3)
        self.assertNotEqual(d2.returncode, 0)
        self.stop_dispatcher(d1)

    def test_concurrent_enqueue_restart_stress_completes_each_task_once(self):
        self.write_config(tasks_per_gpu=3)
        script = self.write_script(
            "stress.sh",
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> starts.log\n'
            "sleep 0.3\n"
            'printf "%s\\n" "$GPU_SCHEDULER_TASK_ID" >> finishes.log\n',
        )

        d = self.start_dispatcher()
        with ThreadPoolExecutor(max_workers=6) as pool:
            task_ids = list(pool.map(lambda _: self.run_cli("gpu-enqueue", script).stdout.strip(), range(18)))

        self.wait_for(lambda: len(self.task_ids("running")) > 0)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()
        time.sleep(0.15)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()

        self.wait_for(lambda: len(self.task_ids("done")) == len(task_ids), timeout=8)
        self.assertEqual(self.task_ids("failed"), set())
        self.assertEqual(self.task_ids("queue"), set())
        self.assertEqual(self.task_ids("running"), set())
        self.assertEqual(self.task_ids("done"), set(task_ids))

        starts = (self.work / "starts.log").read_text().splitlines()
        finishes = (self.work / "finishes.log").read_text().splitlines()
        self.assertEqual(sorted(starts), sorted(task_ids))
        self.assertEqual(sorted(finishes), sorted(task_ids))
        self.stop_dispatcher(d)


    def test_daemonized_start_logs_each_line_once(self):
        # Regression: the daemon used to install a FileHandler *and* a stdout
        # StreamHandler with stdout redirected into the same file → every
        # dispatcher.log line was duplicated.
        self.write_config(gpu_indices=[])
        self.run_cli("gpu-scheduler", "start")
        try:
            log = self.sched / "dispatcher.log"
            self.wait_for(lambda: log.exists() and "Dispatcher started" in log.read_text())
            lines = log.read_text().splitlines()
            started = [l for l in lines if "Dispatcher started (PID" in l]
            self.assertEqual(len(started), 1, f"duplicated log lines:\n" + "\n".join(lines))
            managing = [l for l in lines if "Managing GPUs" in l]
            self.assertEqual(len(managing), 1)
        finally:
            pid_file = self.sched / "dispatcher.pid"
            if pid_file.exists():
                try:
                    os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
                except (ValueError, ProcessLookupError):
                    pass
            self.wait_for(lambda: not pid_file.exists(), timeout=5)

    def test_kill_gpu_stopped_path_preserves_timeout_and_retries(self):
        self.write_config(gpu_indices=[0])
        script = self.write_script("limits.sh", "sleep 5\n")

        d = self.start_dispatcher()
        task_id = self.run_cli(
            "gpu-enqueue", script, "--timeout", "60", "--retries", "2"
        ).stdout.strip()
        self.wait_for(lambda: self.has_task("running", task_id))
        original_enqueue_time = self.task_json("running", task_id)["enqueue_time"]
        self.stop_dispatcher(d)

        self.run_cli("gpu-scheduler", "kill-gpu", "0")

        queued = self.task_json("queue", task_id)
        self.assertEqual(queued["timeout"], 60.0)
        self.assertEqual(queued["max_retries"], 2)
        self.assertEqual(queued["enqueue_time"], original_enqueue_time)
        for key in ("pid", "start_time", "gpu_index", "gpu_indices"):
            self.assertNotIn(key, queued)

    def test_stale_request_is_expired_not_executed(self):
        self.write_config(gpu_indices=[])
        script = self.write_script("stale_target.sh", "true\n")
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()

        request_id = "20200101_000000_stale1"
        (self.sched / "requests" / f"{request_id}.json").write_text(json.dumps({
            "id": request_id,
            "action": "kill_task",
            "task_ref": task_id,
            "created_at": "2020-01-01T00:00:00+00:00",
        }) + "\n")

        d = self.start_dispatcher()
        self.wait_for(lambda: not (self.sched / "requests" / f"{request_id}.json").exists())

        # The stale kill must NOT have fired; gpu_indices=[] means the task
        # can never dispatch, so it must still sit in the queue.
        self.assertTrue(self.has_task("queue", task_id))
        self.assertFalse(self.has_task("failed", task_id))
        result = json.loads(
            (self.sched / "request-results" / f"{request_id}.json").read_text()
        )
        self.assertFalse(result["ok"])
        self.assertIn("expired", result["message"])
        self.stop_dispatcher(d)

    def test_task_gpu_metrics_recorded_with_fake_nvidia_smi(self):
        self.write_config(gpu_indices=[0], metrics_interval=0.2)
        fake_smi = self.fakebin / "nvidia-smi"
        fake_smi.write_text(
            "#!/usr/bin/env bash\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            '    *utilization.gpu*) echo "0, 77, 1234"; exit 0;;\n'
            "  esac\n"
            "done\n"
            'echo "950, 1000"\n'
        )
        fake_smi.chmod(0o755)
        script = self.write_script("telemetry.sh", "sleep 1.0\n")

        d = self.start_dispatcher()
        task_id = self.run_cli("gpu-enqueue", script).stdout.strip()
        self.wait_for(lambda: self.has_task("done", task_id), timeout=6)

        done = self.task_json("done", task_id)
        self.assertIn("gpu_metrics", done)
        self.assertEqual(done["gpu_metrics"]["peak_mem_mib"], 1234)
        self.assertEqual(done["gpu_metrics"]["avg_util"], 77.0)
        self.assertGreaterEqual(done["gpu_metrics"]["samples"], 1)
        self.stop_dispatcher(d)

    def test_stats_json_aggregates_history(self):
        self.write_config(gpu_indices=[0, 1])
        now = datetime.now(tz=timezone.utc)

        def iso(minutes_ago: float) -> str:
            return (now - timedelta(minutes=minutes_ago)).isoformat()

        records = [
            ("done", {
                "id": "20260601_000000_statsa", "script": "/work/train.sh",
                "enqueue_time": iso(62), "start_time": iso(61), "end_time": iso(1),
                "gpu_count": 1, "gpu_indices": [0], "returncode": 0,
                "gpu_metrics": {"peak_mem_mib": 2048, "avg_util": 80.0, "samples": 5},
            }),
            ("done", {
                "id": "20260601_000000_statsb", "script": "/work/ddp.sh",
                "enqueue_time": iso(40), "start_time": iso(31), "end_time": iso(1),
                "gpu_count": 2, "gpu_indices": [0, 1], "returncode": 0,
            }),
            ("failed", {
                "id": "20260601_000000_statsc", "script": "/work/eval.sh",
                "enqueue_time": iso(15), "start_time": iso(11), "end_time": iso(1),
                "gpu_count": 1, "gpu_indices": [1], "returncode": 3,
            }),
            ("failed", {
                "id": "20260601_000000_statsd", "script": "/work/eval.sh",
                "enqueue_time": iso(5), "end_time": iso(1),
                "gpu_count": 1, "failure_note": "killed before start",
            }),
        ]
        for state, record in records:
            self.put_task(state, record)

        out = self.run_cli("gpu-scheduler", "stats", "--json", "--days", "7").stdout
        stats = json.loads(out)

        self.assertEqual(stats["done"], 2)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["killed"], 1)
        self.assertEqual(stats["total"], 4)
        self.assertAlmostEqual(stats["success_rate"], 0.5)
        # 60 min × 1 GPU + 30 min × 2 GPUs + 10 min × 1 GPU = 2h10m GPU-hours
        self.assertAlmostEqual(stats["gpu_hours_total"], 2.17, places=2)
        self.assertAlmostEqual(stats["avg_util"], 80.0)
        self.assertEqual(stats["util_tasks"], 1)
        self.assertEqual(stats["per_gpu"]["0"]["tasks"], 2)
        self.assertEqual(stats["per_gpu"]["1"]["tasks"], 2)
        self.assertAlmostEqual(stats["per_gpu"]["0"]["hours"], 1.5, places=2)
        scripts = {s["script"]: s for s in stats["per_script"]}
        self.assertEqual(scripts["/work/eval.sh"]["runs"], 2)
        self.assertEqual(scripts["/work/eval.sh"]["failures"], 2)
        self.assertEqual(scripts["/work/train.sh"]["peak_mem_mib"], 2048)
        # Human-readable mode renders without crashing.
        human = self.run_cli("gpu-scheduler", "stats").stdout
        self.assertIn("GPU scheduler stats", human)
        self.assertIn("Top scripts", human)

    def test_wait_returns_when_tasks_finish_and_propagates_failure(self):
        self.write_config(tasks_per_gpu=2)
        ok = self.write_script("wait_ok.sh", "sleep 0.4\n")
        bad = self.write_script("wait_bad.sh", "sleep 0.4\nexit 5\n")

        d = self.start_dispatcher()
        ok_id = self.run_cli("gpu-enqueue", ok).stdout.strip()
        bad_id = self.run_cli("gpu-enqueue", bad).stdout.strip()

        mixed = self.run_cli("gpu-scheduler", "wait", ok_id, bad_id, check=False)
        self.assertEqual(mixed.returncode, 1)
        self.assertIn(f"{ok_id} done", mixed.stdout)
        self.assertIn("FAILED (rc=5)", mixed.stdout)

        ok_only = self.run_cli("gpu-scheduler", "wait", ok_id)
        self.assertEqual(ok_only.returncode, 0)

        timed_out = self.run_cli(
            "gpu-scheduler", "wait", ok_id, bad_id, "--timeout", "1", check=False
        )
        # Both already finished: even with a timeout this returns immediately.
        self.assertEqual(timed_out.returncode, 1)
        self.stop_dispatcher(d)

    def test_enqueue_follow_streams_log_and_exits_with_task_rc(self):
        self.write_config(tasks_per_gpu=2)
        ok = self.write_script("follow_ok.sh", 'echo "hello-follow-stdout"\n')
        bad = self.write_script("follow_bad.sh", 'echo "follow-bad-ran"\nexit 7\n')

        d = self.start_dispatcher()
        good = self.run_cli("gpu-enqueue", ok, "--follow")
        self.assertEqual(good.returncode, 0)
        self.assertIn("hello-follow-stdout", good.stdout)
        self.assertIn("done (rc=0)", good.stderr)

        failed = self.run_cli("gpu-enqueue", bad, "--follow", check=False)
        self.assertEqual(failed.returncode, 7)
        self.assertIn("follow-bad-ran", failed.stdout)
        self.assertIn("FAILED (rc=7)", failed.stderr)
        self.stop_dispatcher(d)


    def test_multi_gpu_drain_unblocks_starving_task(self):
        self.write_config(tasks_per_gpu=1, gpu_indices=[0, 1], multi_gpu_drain_sec=0.4)
        blocker_a = self.write_script("drain_a.sh", "printf start > a.started\nsleep 1.2\n")
        blocker_b = self.write_script("drain_b.sh", "printf start > b.started\nsleep 1.2\n")
        multi = self.write_script("drain_multi.sh", "printf start > multi.started\nsleep 0.2\n")
        fill_c = self.write_script("drain_c.sh", "printf start > c.started\n")
        fill_d = self.write_script("drain_d.sh", "printf start > d.started\n")

        d = self.start_dispatcher()
        a_id = self.run_cli("gpu-enqueue", blocker_a).stdout.strip()
        b_id = self.run_cli("gpu-enqueue", blocker_b).stdout.strip()
        self.wait_for(
            lambda: (self.work / "a.started").exists() and (self.work / "b.started").exists()
        )

        multi_id = self.run_cli("gpu-enqueue", multi, "--gpus", "2").stdout.strip()
        c_id = self.run_cli("gpu-enqueue", fill_c).stdout.strip()
        d_id = self.run_cli("gpu-enqueue", fill_d).stdout.strip()

        # The blockers run 1.2 s while the drain threshold is 0.4 s, so by the
        # time slots free up, backfill must be suspended and the 2-GPU task
        # must launch before the later same-priority single-GPU tasks.
        self.wait_for(lambda: (self.work / "multi.started").exists(), timeout=6)
        self.assertFalse((self.work / "c.started").exists())
        self.assertFalse((self.work / "d.started").exists())

        for task_id in (a_id, b_id, multi_id, c_id, d_id):
            self.wait_for(
                lambda task_id=task_id: self.has_task("done", task_id),
                timeout=6,
            )
        self.stop_dispatcher(d)

    def test_enqueue_array_creates_indexed_tasks_in_fifo_order(self):
        self.write_config(gpu_indices=[0])
        script = self.write_script(
            "array.sh",
            'echo "idx=$GPU_SCHEDULER_ARRAY_INDEX/$GPU_SCHEDULER_ARRAY_SIZE cfg=$CFG" >> array.out\n',
        )

        out = self.run_cli("gpu-enqueue", script, "--array", "3", "--env", "CFG=cfg_{i}.yaml")
        ids = out.stdout.split()
        self.assertEqual(len(ids), 3)
        for i, task_id in enumerate(ids):
            task = self.task_json("queue", task_id)
            self.assertEqual(task["array_index"], i)
            self.assertEqual(task["env"]["CFG"], f"cfg_{i}.yaml")
            self.assertEqual(task["env"]["GPU_SCHEDULER_ARRAY_INDEX"], str(i))
            self.assertEqual(task["env"]["GPU_SCHEDULER_ARRAY_SIZE"], "3")
        times = [self.task_json("queue", task_id)["enqueue_time"] for task_id in ids]
        self.assertEqual(times, sorted(times))
        self.assertEqual(len(set(times)), 3)

        range_ids = self.run_cli("gpu-enqueue", script, "--array", "2-4").stdout.split()
        self.assertEqual(
            [self.task_json("queue", t)["array_index"] for t in range_ids], [2, 3, 4]
        )

        bad = self.run_cli("gpu-enqueue", script, "--array", "x", check=False)
        self.assertNotEqual(bad.returncode, 0)
        zero = self.run_cli("gpu-enqueue", script, "--array", "0", check=False)
        self.assertNotEqual(zero.returncode, 0)
        followed = self.run_cli("gpu-enqueue", script, "--array", "2", "--follow", check=False)
        self.assertNotEqual(followed.returncode, 0)
        self.assertIn("--follow cannot be combined", followed.stderr)

        for stale in range_ids:
            self.run_cli("gpu-delete", stale)

        d = self.start_dispatcher()
        for task_id in ids:
            self.wait_for(
                lambda task_id=task_id: self.has_task("done", task_id),
                timeout=6,
            )
        lines = (self.work / "array.out").read_text().splitlines()
        self.assertEqual(lines, [f"idx={i}/3 cfg=cfg_{i}.yaml" for i in range(3)])
        self.stop_dispatcher(d)

    def test_gc_prunes_old_history_but_protects_dependencies(self):
        self.write_config()
        old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
        fresh = datetime.now(timezone.utc).isoformat()

        def put(state: str, task_id: str, end_time: str) -> None:
            self.put_task(state, {
                "id": task_id, "script": "/x.sh", "end_time": end_time, "returncode": 0,
            })
            (self.sched / "logs" / f"{task_id}.log").write_text("log\n")

        put("done", "20200101_000000_olddep", old)
        put("done", "20200101_000000_oldfre", old)
        put("done", "20200101_000000_recent", fresh)
        put("failed", "20200101_000000_oldbad", old)

        # A queued task depending on olddep must protect it from gc.
        self.put_task("queue", {
            "id": "20200101_000000_waiter", "script": "/x.sh", "workdir": "/",
            "env": {}, "priority": 0, "enqueue_time": fresh, "gpu_count": 1,
            "depends_on": ["20200101_000000_olddep"],
        })

        orphan = self.sched / "logs" / "20200101_000000_orphan.log"
        orphan.write_text("orphan\n")
        old_ts = time.time() - 40 * 86400
        os.utime(orphan, (old_ts, old_ts))

        dry = self.run_cli("gpu-scheduler", "gc", "--days", "30", "--dry-run")
        self.assertIn("Would remove", dry.stdout)
        self.assertTrue(self.has_task("failed", "20200101_000000_oldbad"))

        self.run_cli("gpu-scheduler", "gc", "--days", "30")
        self.assertFalse(self.has_task("done", "20200101_000000_oldfre"))
        self.assertFalse((self.sched / "logs" / "20200101_000000_oldfre.log").exists())
        self.assertFalse(self.has_task("failed", "20200101_000000_oldbad"))
        self.assertFalse(orphan.exists())
        self.assertTrue(self.has_task("done", "20200101_000000_olddep"))
        self.assertTrue((self.sched / "logs" / "20200101_000000_olddep.log").exists())
        self.assertTrue(self.has_task("done", "20200101_000000_recent"))
        self.assertTrue((self.sched / "logs" / "20200101_000000_recent.log").exists())

    def test_status_shows_most_recent_failures(self):
        self.write_config()
        now = datetime.now(timezone.utc)
        for i in range(7):
            end = (now - timedelta(minutes=7 - i)).isoformat()
            self.put_task("failed", {
                "id": f"20200101_00000{i}_aaaaa{i}", "script": f"/job{i}.sh",
                "end_time": end, "returncode": 1,
            })
        out = self.run_cli("gpu-scheduler", "status").stdout
        self.assertNotIn("job0.sh", out)
        self.assertNotIn("job1.sh", out)
        for i in range(2, 7):
            self.assertIn(f"job{i}.sh", out)

    def test_enqueue_warns_when_dependency_already_failed(self):
        self.write_config()
        script = self.write_script("dep_warn.sh", "true\n")
        failed_id = "20200101_000000_deadfa"
        self.put_task("failed", {
            "id": failed_id, "script": "/x.sh",
            "end_time": datetime.now(timezone.utc).isoformat(), "returncode": 1,
        })
        out = self.run_cli("gpu-enqueue", script, "--after", failed_id)
        self.assertIn("already failed", out.stderr)


if __name__ == "__main__":
    unittest.main()
