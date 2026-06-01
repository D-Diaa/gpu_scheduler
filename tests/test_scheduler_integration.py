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
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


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
        for name in ("queue", "running", "done", "failed", "logs", "exit-codes", "lib"):
            (self.sched / name).mkdir(parents=True, exist_ok=True)
        for src in (REPO / "src").glob("*.py"):
            shutil.copy2(src, self.lib / src.name)
        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home)
        self.env["PATH"] = f"{self.fakebin}:{self.env.get('PATH', '')}"
        self.env["PYTHONUNBUFFERED"] = "1"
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
        for task_file in (self.sched / "running").glob("*.json"):
            try:
                pid = json.loads(task_file.read_text()).get("pid")
                if pid:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass
        self.tmp.cleanup()

    def write_config(self, *, tasks_per_gpu=1, ready_free_frac=0.0, ready_timeout=0.2):
        cfg = {
            "gpu_indices": [0],
            "warmup_gb": 0.0,
            "poll_interval": 0.05,
            "tasks_per_gpu": tasks_per_gpu,
            "gpu_ready_free_frac": ready_free_frac,
            "gpu_ready_timeout": ready_timeout,
        }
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

    def task_json(self, state: str, task_id: str) -> dict:
        return json.loads((self.sched / state / f"{task_id}.json").read_text())

    def test_restart_recovers_live_task_before_dispatching_more_work(self):
        self.write_config(tasks_per_gpu=1)
        first = self.write_script(
            "first.sh",
            'printf start > first.started\nsleep 1.2\nprintf done > first.done\n',
        )
        second = self.write_script(
            "second.sh",
            'printf start > second.started\n',
        )

        d1 = self.start_dispatcher()
        first_id = self.run_cli("gpu-enqueue", first).stdout.strip()
        self.wait_for(lambda: (self.sched / "running" / f"{first_id}.json").exists())
        self.stop_dispatcher(d1)

        d2 = self.start_dispatcher()
        second_id = self.run_cli("gpu-enqueue", second).stdout.strip()
        time.sleep(0.3)
        self.assertFalse((self.work / "second.started").exists())
        self.assertTrue((self.sched / "queue" / f"{second_id}.json").exists())

        self.wait_for(lambda: (self.work / "second.started").exists(), timeout=4)
        self.wait_for(lambda: (self.sched / "done" / f"{first_id}.json").exists(), timeout=4)
        self.wait_for(lambda: (self.sched / "done" / f"{second_id}.json").exists(), timeout=4)
        self.stop_dispatcher(d2)

    def test_second_slot_dispatch_does_not_wait_for_full_free_vram(self):
        self.write_config(tasks_per_gpu=2, ready_free_frac=0.9, ready_timeout=0.2)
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
            lambda: (self.sched / "running" / f"{a_id}.json").exists()
            and (self.sched / "running" / f"{b_id}.json").exists(),
            timeout=3,
        )
        self.stop_dispatcher(d)

    def test_dependencies_resolve_prefixes_and_delete_cascades(self):
        self.write_config()
        parent = self.write_script("parent.sh", "true\n")
        child = self.write_script("child.sh", "true\n")

        parent_id = self.run_cli("gpu-enqueue", parent).stdout.strip()
        child_id = self.run_cli("gpu-enqueue", child, "--after", parent_id[:12]).stdout.strip()
        self.assertEqual(self.task_json("queue", child_id)["depends_on"], [parent_id])

        self.run_cli("gpu-delete", parent_id[:-2])
        self.assertFalse((self.sched / "queue" / f"{child_id}.json").exists())
        failed = self.task_json("failed", child_id)
        self.assertEqual(failed["returncode"], -2)
        self.assertIn("dependency deleted", failed["failure_note"])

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

        self.wait_for(lambda: len(list((self.sched / "running").glob("*.json"))) > 0)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()
        time.sleep(0.15)
        self.stop_dispatcher(d)
        d = self.start_dispatcher()

        self.wait_for(lambda: len(list((self.sched / "done").glob("*.json"))) == len(task_ids), timeout=8)
        self.assertEqual(list((self.sched / "failed").glob("*.json")), [])
        self.assertEqual(list((self.sched / "queue").glob("*.json")), [])
        self.assertEqual(list((self.sched / "running").glob("*.json")), [])
        self.assertEqual({p.stem for p in (self.sched / "done").glob("*.json")}, set(task_ids))

        starts = (self.work / "starts.log").read_text().splitlines()
        finishes = (self.work / "finishes.log").read_text().splitlines()
        self.assertEqual(sorted(starts), sorted(task_ids))
        self.assertEqual(sorted(finishes), sorted(task_ids))
        self.stop_dispatcher(d)


if __name__ == "__main__":
    unittest.main()
