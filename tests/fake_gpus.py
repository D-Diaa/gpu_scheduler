"""GPU discovery for subprocess tests, independent of the host driver."""

from pathlib import Path


def install_fake_gpus(fakebin: Path, env: dict) -> None:
    # Other tests supply their own telemetry responses in fakebin/nvidia-smi.
    discovery = fakebin / "discovery"
    discovery.mkdir()
    smi = discovery / "nvidia-smi"
    smi.write_text('''#!/usr/bin/env bash
if [[ $1 == --query-gpu=index,uuid ]]; then
    cat "$HOME/gpus.csv"
else
    exec "$HOME/fakebin/nvidia-smi" "$@"
fi
''')
    smi.chmod(0o755)
    (fakebin.parent / "gpus.csv").write_text("".join(f"{i}, GPU-{i:04d}\n" for i in range(4)))
    env["PATH"] = f"{discovery}:{fakebin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(fakebin)
    (fakebin / "ctypes.py").write_text('''import os

class c_int:
    value = 0

def byref(obj):
    return obj

class CDLL:
    def __init__(self, name):
        assert name == "libcuda.so.1"

    def cuInit(self, flags):
        return 100 if os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-bad" else 0

    def cuDeviceGetCount(self, count):
        count.value = 1
        return 0
''')
