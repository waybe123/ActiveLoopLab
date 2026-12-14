"""Hardware detection, resource monitoring, and bounded memory helpers."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of CPU, RAM, and optional CUDA GPU capabilities."""

    os_name: str
    os_release: str
    python_version: str
    cpu_count_logical: int
    cpu_count_physical: int | None
    ram_total_mb: float
    ram_available_mb: float
    cuda_available: bool
    gpu_name: str | None
    vram_total_mb: float | None
    vram_free_mb: float | None
    recommended_device: str

    def to_dict(self) -> dict[str, Any]:
        """Convert hardware snapshot to a JSON-serializable dictionary."""
        return asdict(self)


def detect_hardware(prefer_gpu: bool = True) -> HardwareInfo:
    """Detect CPU, RAM, and optional PyTorch CUDA GPU resources."""
    vm = psutil.virtual_memory()
    ram_total_mb = round(vm.total / (1024 * 1024), 2)
    ram_available_mb = round(vm.available / (1024 * 1024), 2)

    cuda_available = False
    gpu_name: str | None = None
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_total_mb = round(props.total_memory / (1024 * 1024), 2)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                vram_free_mb = round(free_bytes / (1024 * 1024), 2)
            except Exception:
                vram_free_mb = None
    except ImportError:
        pass

    recommended = "cuda" if (prefer_gpu and cuda_available) else "cpu"
    return HardwareInfo(
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=platform.python_version(),
        cpu_count_logical=os.cpu_count() or 1,
        cpu_count_physical=psutil.cpu_count(logical=False),
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        recommended_device=recommended,
    )


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size in megabytes."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 3)


def get_peak_vram_mb(device: str | None = None) -> float:
    """Return peak CUDA memory allocated in megabytes, or 0.0 if CUDA is inactive."""
    try:
        import torch

        if torch.cuda.is_available() and (device is None or device.startswith("cuda")):
            return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 3)
    except ImportError:
        pass
    return 0.0


def reset_peak_vram(device: str | None = None) -> None:
    """Reset CUDA peak memory tracker when CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available() and (device is None or device.startswith("cuda")):
            torch.cuda.reset_peak_memory_stats(0)
    except ImportError:
        pass
