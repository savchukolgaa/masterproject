"""Background resource monitor: samples system, Ollama-process and GPU metrics."""

import subprocess
import threading
import time
from pathlib import Path
from statistics import mean

import psutil

NVIDIA_SMI_CMD = [
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used",
    "--format=csv,noheader,nounits",
]
N_CPUS = psutil.cpu_count(logical=True)

METRICS = (
    "cpu_percent",         # system-wide CPU, 0-100
    "ram_mb",              # system-wide used RAM
    "ollama_cpu_percent",  # Ollama server + model runner, 0-100 of total CPU
    "ollama_ram_mb",       # Ollama server + model runner, resident memory
    "gpu_util_percent",
    "gpu_mem_mb",
)


def read_gpu() -> tuple[float | None, float | None]:
    """Return (GPU utilization %, GPU memory used MB), or (None, None) on failure."""
    try:
        out = subprocess.run(
            NVIDIA_SMI_CMD, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip().splitlines()[0]
        util, mem = (float(x) for x in out.split(","))
        return util, mem
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def is_ollama_process(proc: psutil.Process) -> bool:
    """The model runner (llama-server.exe) and the `ollama serve` server process.

    Excludes the tray app and `ollama run` CLI clients, which do no inference.
    """
    try:
        name = proc.name().lower()
        if name.startswith("llama-server"):
            return True
        if name.startswith("ollama") and "app" not in name:
            return "serve" in proc.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return False


def ollama_ram_now() -> float:
    """Resident memory (MB) of the Ollama server and model runner processes right now."""
    total = 0.0
    for proc in psutil.process_iter():
        if is_ollama_process(proc):
            try:
                total += proc.memory_info().rss / 2**20
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    return total


class ResourceMonitor:
    """Context manager that samples resources in a background thread."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[dict] = []
        self._procs: dict[int, psutil.Process] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _refresh_procs(self) -> None:
        """Track new Ollama processes; the runner restarts when the model reloads."""
        for proc in psutil.process_iter():
            if proc.pid not in self._procs and is_ollama_process(proc):
                proc.cpu_percent(interval=None)  # prime the per-process counter
                self._procs[proc.pid] = proc

    def _ollama_usage(self) -> tuple[float, float]:
        cpu = ram = 0.0
        for pid, proc in list(self._procs.items()):
            try:
                cpu += proc.cpu_percent(interval=None) / N_CPUS
                ram += proc.memory_info().rss / 2**20
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                del self._procs[pid]
        return cpu, ram

    def _sample(self) -> dict:
        self._refresh_procs()
        ollama_cpu, ollama_ram = self._ollama_usage()
        gpu_util, gpu_mem = read_gpu()
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_mb": psutil.virtual_memory().used / 2**20,
            "ollama_cpu_percent": ollama_cpu,
            "ollama_ram_mb": ollama_ram,
            "gpu_util_percent": gpu_util,
            "gpu_mem_mb": gpu_mem,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.samples.append(self._sample())
            # Keep a steady interval even though nvidia-smi takes some time.
            self._stop.wait(max(0.0, self.interval - (time.perf_counter() - t0)))

    def __enter__(self) -> "ResourceMonitor":
        psutil.cpu_percent(interval=None)  # first call primes the system counter
        self._refresh_procs()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        """Mean and peak of each metric across all samples.

        The first sample is skipped for CPU metrics because a freshly primed
        counter covers almost no time and reads as 0.
        """
        result = {"n_samples": len(self.samples)}
        for key in METRICS:
            samples = self.samples[1:] if "cpu" in key and len(self.samples) > 1 else self.samples
            values = [s[key] for s in samples if s[key] is not None]
            result[f"{key}_mean"] = mean(values) if values else None
            result[f"{key}_peak"] = max(values) if values else None
        return result


def wait_for_idle(threshold: float = 15.0, timeout: float = 60.0,
                  window: float = 2.0) -> tuple[float, float, bool]:
    """Wait until system CPU drops below threshold %, for at most timeout seconds.

    CPU is measured over consecutive windows of `window` seconds.
    Returns (last background CPU %, free RAM MB, whether the threshold was reached).
    """
    start = time.perf_counter()
    while True:
        cpu = psutil.cpu_percent(interval=window)
        idle = cpu < threshold
        if idle or time.perf_counter() - start >= timeout:
            free_mb = psutil.virtual_memory().available / 2**20
            return cpu, free_mb, idle


PROJECT_ROOT = str(Path(__file__).resolve().parent.parent).lower()


def is_excluded_from_background(proc: psutil.Process) -> bool:
    """Processes whose CPU is not counted as background load: all Ollama processes,
    Python processes of this project (its venv or scripts) and Claude Code."""
    try:
        name = proc.name().lower()
        if name.startswith(("ollama", "llama-server", "claude")):
            return True
        if name.startswith("python"):
            exe = (proc.exe() or "").lower()
            cmd = " ".join(proc.cmdline()).lower()
            return PROJECT_ROOT in exe or PROJECT_ROOT in cmd
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return False


def measure_background(window: float = 2.0) -> tuple[float, float]:
    """System CPU % over `window` seconds: (raw, corrected), where corrected excludes
    the CPU of the processes in is_excluded_from_background()."""
    procs = []
    for proc in psutil.process_iter():
        if is_excluded_from_background(proc):
            try:
                proc.cpu_percent(interval=None)  # prime
                procs.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    psutil.cpu_percent(interval=None)
    time.sleep(window)
    raw = psutil.cpu_percent(interval=None)
    excluded = 0.0
    for proc in procs:
        try:
            excluded += proc.cpu_percent(interval=None) / N_CPUS
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return raw, max(0.0, raw - excluded)


def wait_for_idle_corrected(threshold: float = 15.0, timeout: float = 30.0,
                            window: float = 2.0) -> dict:
    """Wait until corrected background CPU < threshold %, for at most timeout seconds.

    Returns raw and corrected background CPU of the last window, free RAM (MB) and
    whether the threshold was reached (idle).
    """
    start = time.perf_counter()
    while True:
        raw, corrected = measure_background(window)
        idle = corrected < threshold
        if idle or time.perf_counter() - start >= timeout:
            return {"raw": raw, "corrected": corrected, "idle": idle,
                    "free_mb": psutil.virtual_memory().available / 2**20}


def print_summary(stats: dict) -> None:
    def fmt(v):
        return "n/a" if v is None else f"{v:.1f}"

    print(f"{'':20}{'mean':>10}{'peak':>10}")
    for key in METRICS:
        print(f"{key:20}{fmt(stats[key + '_mean']):>10}{fmt(stats[key + '_peak']):>10}")
