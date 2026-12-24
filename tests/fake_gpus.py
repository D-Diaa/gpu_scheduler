"""GPU discovery for subprocess tests, independent of the host driver."""

from pathlib import Path


def install_fake_gpus(fakebin: Path, env: dict) -> None:
    # Other tests supply their own telemetry responses in fakebin/nvidia-smi.
    discovery = fakebin / "discovery"
    discovery.mkdir()
    smi = discovery / "nvidia-smi"
    smi.write_text('''#!/usr/bin/env bash
if [[ $1 == --query-gpu=index,pci.bus_id ]]; then
    cat "$HOME/gpus.csv"
else
    exec "$HOME/fakebin/nvidia-smi" "$@"
fi
''')
    smi.chmod(0o755)
    (fakebin.parent / "gpus.csv").write_text("".join(f"{i}, 00000000:{i:02x}:00.0\n" for i in range(4)))
    env["PATH"] = f"{discovery}:{fakebin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(fakebin)
    # Physical GPU 6 is absent from CUDA. GPU 7 has ordinal 6.
    (fakebin / "ctypes.py").write_text('''import os

class c_int:
    value = 0

def byref(obj):
    return obj

class create_string_buffer:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

class CDLL:
    def __init__(self, name):
        assert name == "libcuda.so.1"

    def cuInit(self, flags):
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        return 0

    def cuDeviceGetCount(self, count):
        count.value = 7
        return 0

    def cuDeviceGet(self, device, ordinal):
        device.value = ordinal
        return 0

    def cuDeviceGetPCIBusId(self, bus, size, device):
        index = 7 if device.value == 6 else device.value
        bus.value = f"0000:{index:02x}:00.0".encode()
        return 0
''')
