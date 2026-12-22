"""Measure CUDA graphs on a real GPU, and report the hardware used.

Runs the same chain of jobs with and without a graph, for tiny to huge jobs,
and prints a table you can paste into a README. No GPU? Use benchmark.ipynb,
which runs this on a free Google Colab GPU.

Run:
    python benchmark.py
"""

import platform
import time
from pathlib import Path
from statistics import median

from common import capture, require_cuda  # first, so its warning filter applies

import torch

JOBS = 200  # jobs in the chain
TRIALS = 5  # we report the middle result, so one odd trial doesn't matter
SIZES = [1_000, 100_000, 1_000_000, 10_000_000]  # how many numbers each job works on


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass  # not Linux
    return platform.processor() or platform.machine()


def time_per_run(run, repeats: int) -> float:
    """Average milliseconds per run, including the GPU finishing its work."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000


def measure(size: int, dev: torch.device) -> tuple[float, float, float]:
    """Return milliseconds: (one by one, with a graph, one-time setup)."""
    numbers = torch.randn(size, device=dev)

    def chain():
        y = numbers
        for _ in range(JOBS):
            y = y * 1.0001
        return y

    time_per_run(chain, 3)  # untimed practice runs
    torch.cuda.synchronize()
    start = time.perf_counter()
    graph, _output = capture(chain)
    setup = (time.perf_counter() - start) * 1000
    time_per_run(graph.replay, 3)

    repeats = 100 if size <= 1_000_000 else 10
    eager, replay = [], []
    for _ in range(TRIALS):  # take turns, so slow moments affect both equally
        eager.append(time_per_run(chain, repeats))
        replay.append(time_per_run(graph.replay, repeats))
    return median(eager), median(replay), setup


def main() -> None:
    dev = require_cuda()
    gpu = torch.cuda.get_device_properties(dev)
    print(f"- GPU: {gpu.name} ({gpu.total_memory / 2**30:.0f} GB)")
    print(f"- CPU: {cpu_name()}")
    print(f"- Software: PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"Python {platform.python_version()}")
    print(f"- Test: a chain of {JOBS} jobs, middle result of {TRIALS} trials\n")
    print("| Numbers per job | One by one | With a graph | Speed-up | One-time setup |")
    print("|---:|---:|---:|---:|---:|")
    for size in SIZES:
        eager, replay, setup = measure(size, dev)
        print(f"| {size:,} | {eager:.3f} ms | {replay:.3f} ms | "
              f"{eager / replay:.2f}x | {setup:.1f} ms |", flush=True)


if __name__ == "__main__":
    main()
