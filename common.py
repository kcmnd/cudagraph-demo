"""Helpers shared by the three real-GPU scripts.

Words used here:
  kernel   one job that runs on the GPU
  capture  record jobs into a graph without running them
  replay   run the recorded jobs again with one request
  stream   a queue of GPU work
"""

import sys
import warnings

# PyTorch prints this when the optional NumPy package is missing. We don't use it.
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

import torch  # noqa: E402  (the filter above must come first)


def require_cuda() -> torch.device:
    """Return the GPU, or stop with a friendly message if there isn't one."""
    if not torch.cuda.is_available():
        sys.exit(
            "\nThis script needs an NVIDIA GPU, and PyTorch can't find one here.\n\n"
            "These work on any computer:\n"
            "  python3 main.py      open the interactive page\n"
            "  python3 cpu_sim.py   the same lessons, simulated\n"
        )
    print(f"GPU: {torch.cuda.get_device_name(0)}   PyTorch {torch.__version__}\n")
    return torch.device("cuda:0")


def capture(run, warmups: int = 3):
    """Record the GPU jobs that `run()` sends. Returns (graph, output).

    `output` is the tensor (block of numbers) that every replay writes to.
    """
    # 1. Warm up: do a few normal runs first, so one-time setup inside the GPU
    #    libraries isn't recorded. PyTorch wants this done on a separate stream.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmups):
            run()
    torch.cuda.current_stream().wait_stream(side)

    # 2. Record. Jobs sent inside this block are saved, not run.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    return graph, output
