"""Measure GPU energy, memory and utilization during a timed operation.

NVIDIA metrics come from NVML, the library behind nvidia-smi. Energy is read from
the board's cumulative counter when the GPU has one, and otherwise integrated from
sampled power. Both cover the whole board, including other programs.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Self

try:
    import pynvml
except ImportError:
    pynvml = None

COUNTER_TIMEOUT_SECONDS = 0.5


class GpuMonitor:
    """Context manager that measures one operation on the first NVIDIA GPU.

    With precise_energy the energy window starts and ends exactly on counter
    updates (about every 100 ms), which matters for sub-second requests.
    """

    def __init__(
        self,
        interval_seconds: float = 0.1,
        precise_energy: bool = False,
        idle_watts: float | None = None,
        process_id: int | None = None,
    ) -> None:
        self.interval_seconds = interval_seconds
        self.precise_energy = precise_energy
        self.idle_watts = idle_watts
        self.process_id = process_id
        self.samples: list[dict[str, float | None]] = []
        self._handle = self._open_device()
        self.backend = "nvml" if self._handle is not None else "none"
        self._has_counter = self._handle is not None and self._energy_millijoules() is not None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = (0.0, 0)
        self._end = (0.0, 0)

    @staticmethod
    def _open_device() -> Any:
        if pynvml is None:
            return None
        try:
            pynvml.nvmlInit()
            return pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError:
            return None

    def _energy_millijoules(self) -> int | None:
        try:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
        except pynvml.NVMLError:
            return None

    def _next_counter_update(self) -> tuple[float, int]:
        """Wait until the energy counter changes and return that moment."""
        initial = self._energy_millijoules()
        deadline = time.perf_counter() + COUNTER_TIMEOUT_SECONDS
        value = initial
        while value == initial and time.perf_counter() < deadline:
            time.sleep(0.001)
            value = self._energy_millijoules()
        return time.perf_counter(), value or 0

    def _read_counter(self) -> tuple[float, int]:
        if self.precise_energy:
            return self._next_counter_update()
        return time.perf_counter(), self._energy_millijoules() or 0

    def _process_memory_mib(self) -> float | None:
        if self.process_id is None:
            return None
        try:
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        except pynvml.NVMLError:
            return None
        used = [p.usedGpuMemory for p in processes if p.pid == self.process_id]
        return used[0] / 2**20 if used and used[0] is not None else None

    def _sample(self) -> dict[str, float | None] | None:
        try:
            return {
                "time": time.perf_counter(),
                "utilization_pct": pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu,
                "memory_mib": pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20,
                "power_watts": pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000,
                "process_memory_mib": self._process_memory_mib(),
            }
        except pynvml.NVMLError:
            return None

    def _record_sample(self) -> None:
        sample = self._sample()
        if sample is not None:
            self.samples.append(sample)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._record_sample()

    def __enter__(self) -> Self:
        if self.backend == "none":
            return self
        if self._has_counter:
            self._start = self._read_counter()
        self._record_sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=3)
        self._record_sample()
        if self._has_counter:
            self._end = self._read_counter()

    def _energy(self) -> tuple[float | None, float]:
        """Return joules and the seconds they were measured over."""
        if self._has_counter:
            return (self._end[1] - self._start[1]) / 1000, self._end[0] - self._start[0]
        if len(self.samples) < 2:
            return None, 0.0
        joules = sum(
            (before["power_watts"] + after["power_watts"]) / 2 * (after["time"] - before["time"])
            for before, after in zip(self.samples, self.samples[1:], strict=False)
        )
        return joules, self.samples[-1]["time"] - self.samples[0]["time"]

    def metrics(self) -> dict[str, Any]:
        energy, window = self._energy() if self.samples else (None, 0.0)
        net = (
            max(0.0, energy - self.idle_watts * window)
            if energy is not None and self.idle_watts is not None
            else None
        )
        process_memory = [
            s["process_memory_mib"] for s in self.samples if s["process_memory_mib"] is not None
        ]
        return {
            "gpu_monitor": self.backend,
            "gpu_metrics_available": bool(self.samples),
            "gpu_samples": len(self.samples),
            "gpu_energy_source": (
                None if not self.samples else "counter" if self._has_counter else "sampled_power"
            ),
            "gpu_energy_joules_est": energy,
            "gpu_energy_window_seconds": window,
            "gpu_idle_watts": self.idle_watts,
            "gpu_energy_net_joules": net,
            "gpu_memory_peak_mib": max((s["memory_mib"] for s in self.samples), default=None),
            "gpu_process_memory_peak_mib": max(process_memory, default=None),
            "gpu_utilization_avg_pct": (
                sum(s["utilization_pct"] for s in self.samples) / len(self.samples)
                if self.samples else None
            ),
        }


def require_idle_gpu(max_utilization_pct: float = 10.0, seconds: float = 5.0) -> float | None:
    """Return idle watts, refusing to measure while other programs use the GPU."""
    with GpuMonitor(precise_energy=True) as monitor:
        time.sleep(seconds)
    metrics = monitor.metrics()
    if not metrics["gpu_metrics_available"]:
        return None
    utilization = metrics["gpu_utilization_avg_pct"]
    if utilization > max_utilization_pct:
        raise RuntimeError(
            f"The GPU is {utilization:.0f}% busy before the run. Close games, screen "
            "recording and other GPU programs before measuring resources."
        )
    return metrics["gpu_energy_joules_est"] / metrics["gpu_energy_window_seconds"]


# Backward compatibility
NvidiaGpuMonitor = GpuMonitor
