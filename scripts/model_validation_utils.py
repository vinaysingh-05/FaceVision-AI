from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def configure_cpu_environment() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")


def discover_images(
    paths: Path | list[Path],
    max_images: int | None = None,
) -> list[Path]:
    if isinstance(paths, Path):
        paths = [paths]

    images = []
    for path in paths:
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(
                item for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
        else:
            raise FileNotFoundError(f"Image path does not exist: {path}")
        images.extend(
            item for item in candidates if item.suffix.lower() in IMAGE_EXTENSIONS
        )

    images = list(dict.fromkeys(item.resolve() for item in images))
    if max_images is not None:
        images = images[:max_images]
    if not images:
        raise ValueError(f"No supported images found in: {paths}")
    return images


def load_project_preprocessor():
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from backend.app import preprocess_image

    return preprocess_image


def outputs_to_numpy(outputs: Any):
    import numpy as np

    if isinstance(outputs, dict):
        outputs = [outputs[name] for name in ("age", "gender", "ethnicity")]
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 3:
        raise ValueError("Expected model outputs in age, gender, ethnicity order.")

    arrays = [
        np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float32)
        for value in outputs
    ]
    expected_shapes = ((None, 1), (None, 1), (None, 5))
    for array, expected in zip(arrays, expected_shapes):
        if array.ndim != len(expected) or any(
            target is not None and actual != target
            for actual, target in zip(array.shape, expected)
        ):
            raise ValueError(f"Unexpected model output shape: {array.shape}")
    return arrays


def _windows_memory() -> tuple[int, int]:
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("Kernel32.dll", use_last_error=True)
    psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def memory_snapshot() -> dict[str, int | None]:
    if os.name == "nt":
        rss, peak = _windows_memory()
    else:
        rss = None
        peak = None
        status_path = Path("/proc/self/status")
        if status_path.exists():
            values = {}
            for line in status_path.read_text(encoding="ascii").splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    name, value, *_ = line.split()
                    values[name.rstrip(":")] = int(value) * 1024
            rss = values.get("VmRSS")
            peak = values.get("VmHWM")
        if rss is None or peak is None:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            multiplier = 1 if sys.platform == "darwin" else 1024
            peak = int(usage.ru_maxrss * multiplier)
            rss = peak

    cgroup = None
    for candidate in (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        if candidate.exists():
            try:
                cgroup = int(candidate.read_text(encoding="ascii").strip())
                break
            except (OSError, ValueError):
                continue

    return {"rss_bytes": rss, "peak_rss_bytes": peak, "cgroup_bytes": cgroup}


class MemorySampler:
    def __init__(self, interval_seconds: float = 0.01):
        self.interval_seconds = interval_seconds
        self.samples: list[dict[str, int | None]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        self.samples.append(memory_snapshot())

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()

    def peak(self, key: str) -> int | None:
        values = [sample[key] for sample in self.samples if sample[key] is not None]
        return max(values) if values else None


def mib(value: int | None) -> float | None:
    return round(value / (1024 * 1024), 2) if value is not None else None
