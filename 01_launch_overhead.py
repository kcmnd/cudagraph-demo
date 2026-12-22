"""Lesson 1 (real GPU): how much time does a graph save?

We run a long chain of small GPU jobs in two ways and time both:
  one by one   the CPU sends every job separately (called "eager")
  graph        the CPU sends one request for the whole recorded chain

Run:
    python 01_launch_overhead.py
    python 01_launch_overhead.py --size 16000000 --ops 20 --iters 20   # big jobs
"""

import argparse
import time

from common import capture, require_cuda  # first, so its warning filter applies

import torch


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def time_per_run(run, iters: int) -> float:
    """Average milliseconds per run, including the GPU finishing its work."""
    run()  # one untimed run, so first-time setup isn't counted
    torch.cuda.synchronize()  # the CPU doesn't wait for the GPU unless we ask
    start = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=positive, default=4096,
                    help="how many numbers each job works on (bigger = longer jobs)")
    ap.add_argument("--ops", type=positive, default=600,
                    help="how many pairs of jobs to run in a row")
    ap.add_argument("--iters", type=positive, default=200,
                    help="how many times to repeat the chain when timing")
    args = ap.parse_args()

    dev = require_cuda()
    numbers = torch.randn(args.size, device=dev)

    def chain():
        y = numbers
        for _ in range(args.ops):
            y = torch.relu(y)  # job 1: turn negative numbers into 0
            y = y * 1.0001     # job 2: multiply
        return y

    eager_ms = time_per_run(chain, args.iters)

    torch.cuda.synchronize()
    start = time.perf_counter()
    graph, _output = capture(chain)
    setup_ms = (time.perf_counter() - start) * 1000

    graph_ms = time_per_run(graph.replay, args.iters)
    saved_ms = eager_ms - graph_ms

    print(f"Jobs in the chain  : {2 * args.ops}")
    print(f"One by one         : {eager_ms:8.3f} ms per run")
    print(f"With a graph       : {graph_ms:8.3f} ms per run")
    print(f"Speed-up           : {eager_ms / graph_ms:8.2f} x")
    print(f"One-time setup     : {setup_ms:8.3f} ms (warm-up and recording)")
    if saved_ms > 0:
        print(f"Setup is paid back after about {int(setup_ms / saved_ms) + 1} runs.")
    else:
        print("The graph didn't save time here, so the setup is never paid back.")


if __name__ == "__main__":
    main()
