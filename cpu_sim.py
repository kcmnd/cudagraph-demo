"""CUDA graphs in plain Python. No GPU needed.

This file builds a pretend GPU and teaches four lessons with it:
  1. Why graphs save time
  2. Why new data must be copied into the original place
  3. Why programs save graphs in several sizes
  4. What to do when only part of the work can be saved

Words used here:
  job (kernel)       one piece of work the GPU runs
  launch             the CPU sending work to the GPU
  capture / replay   record jobs into a graph / run the recorded jobs
  buffer             a place in GPU memory that holds data

The costs below are made up for the example. Run:  python3 cpu_sim.py
"""

from dataclasses import dataclass
from typing import Callable

LAUNCH_US = 7  # CPU time to send one request, in microseconds (millionths of a second)
KERNEL_US = 2  # GPU time to run one small job


class Buffer:
    """A place in pretend GPU memory, with a fixed address."""

    _next_addr = 0x1000

    def __init__(self, data: list[float]) -> None:
        self.data = list(data)
        self.addr = Buffer._next_addr
        Buffer._next_addr += 0x40


@dataclass
class Job:
    """One saved job: which function to run, and on which buffers."""

    fn: Callable[..., None]
    buffers: tuple[Buffer, ...]


class Device:
    """The pretend GPU. It counts launches and jobs run."""

    def __init__(self) -> None:
        self.launches = 0
        self.jobs_run = 0
        self.recording: list[Job] | None = None

    def launch(self, fn: Callable[..., None], *buffers: Buffer) -> None:
        job = Job(fn, buffers)
        if self.recording is not None:
            self.recording.append(job)  # recording: save the job, don't run it
            return
        self.launches += 1
        self.run(job)

    def run(self, job: Job) -> None:
        job.fn(*job.buffers)
        self.jobs_run += 1

    def reset_counts(self) -> None:
        self.launches = self.jobs_run = 0


class Graph:
    """A saved list of jobs that runs with ONE launch."""

    def __init__(self, device: Device, jobs: list[Job]) -> None:
        self.device = device
        self.jobs = jobs

    def replay(self) -> None:
        self.device.launches += 1
        for job in self.jobs:
            self.device.run(job)


def capture(device: Device, work: Callable[[], None]) -> Graph:
    """Record every job that `work` launches."""
    device.recording = []
    try:
        work()
        return Graph(device, device.recording)
    finally:
        device.recording = None


# ---------- The jobs our pretend GPU knows ----------

def add_one(buf: Buffer) -> None:
    buf.data = [x + 1 for x in buf.data]


def times_ten(out: Buffer, inp: Buffer) -> None:
    out.data = [x * 10 for x in inp.data]


def title(number: int, text: str) -> None:
    print(f"\n{'=' * 66}\nLESSON {number}: {text}\n{'=' * 66}")


# ---------- Lessons ----------

def lesson1_launches(jobs: int = 1200) -> None:
    title(1, "why graphs save time")
    dev = Device()
    x = Buffer([0.0])

    def work() -> None:
        for _ in range(jobs):
            dev.launch(add_one, x)

    work()
    eager = dev.launches
    graph = capture(dev, work)
    dev.reset_counts()
    graph.replay()

    print(f"The same {jobs} small jobs, sent two ways:\n")
    print(f"  {'':<14}{'launches':>9}{'CPU sending':>14}{'GPU working':>14}")
    for name, launches in (("one by one", eager), ("with a graph", dev.launches)):
        print(f"  {name:<14}{launches:>9}{launches * LAUNCH_US:>11} µs"
              f"{jobs * KERNEL_US:>11} µs")
    print("\nThe GPU does the same work. The CPU does far less sending.")
    print("(The two overlap in real life. Run viz.py to see that.)")


def lesson2_same_place() -> None:
    title(2, "a graph remembers WHERE its data is")
    dev = Device()
    graph_input = Buffer([1, 2, 3])
    output = Buffer([0, 0, 0])
    graph = capture(dev, lambda: dev.launch(times_ten, output, graph_input))
    print(f"The graph reads address {graph_input.addr:#x} and multiplies by 10.\n")

    graph.replay()
    print("A. First run:                 ", graph_input.data, "->", output.data)

    graph_input.data = [4, 5, 6]
    graph.replay()
    print("B. New numbers, same place:   ", graph_input.data, "->", output.data)

    my_input = Buffer([7, 8, 9])  # our program now uses a different buffer
    graph.replay()
    print("C. New numbers, NEW place:    ", my_input.data, "->", output.data,
          " <- old answer!")

    graph_input.data = list(my_input.data)
    graph.replay()
    print("D. Copied to the first place: ", graph_input.data, "->", output.data)
    print(f"\nIn C the new numbers were at {my_input.addr:#x}, where the graph never looks.")


def lesson3_sizes() -> None:
    title(3, "one graph per size, with padding")
    dev = Device()
    sizes = [1, 2, 4, 8, 16]
    graphs = {}
    for size in sizes:
        graph_input, output = Buffer([0] * size), Buffer([0] * size)
        graph = capture(dev, lambda: dev.launch(times_ten, output, graph_input))
        graphs[size] = (graph_input, output, graph)
    print("A batch is a group of inputs handled together. Padding is filler.")
    print("Saved graph sizes:", sizes, "\n")

    def run(batch: list[int]) -> list[float]:
        real = len(batch)
        size = next((s for s in sizes if s >= real), None)
        if size is None:
            print(f"  {real:2d} inputs -> too big for any graph, sent one by one")
            output = Buffer([0] * real)
            dev.launch(times_ten, output, Buffer(batch))
            return output.data
        graph_input, output, graph = graphs[size]
        padding = size - real
        graph_input.data = batch + [0] * padding
        graph.replay()
        print(f"  {real:2d} inputs -> size {size:2d} graph  {'#' * real}{'.' * padding}")
        return output.data[:real]  # throw the padding away

    for real in (1, 3, 5, 8, 13, 16, 20):
        batch = list(range(1, real + 1))
        assert run(batch) == [x * 10 for x in batch]
    print("\n  # = real input   . = padding")


def lesson4_part_or_whole(layers: int = 8, jobs_per_layer: int = 6) -> None:
    title(4, "saving all of the work, or only parts")
    print("An AI model is a stack of layers. Each layer has some simple jobs plus")
    print("one called attention, which looks back over the earlier text. Some")
    print("versions of attention can't be saved in a graph.\n")
    dev = Device()
    x = Buffer([0])

    def simple_jobs() -> None:
        for _ in range(jobs_per_layer):
            dev.launch(add_one, x)

    def attention() -> None:
        dev.launch(add_one, x)  # a stand-in: here we only count launches

    def whole_model() -> None:
        for _ in range(layers):
            simple_jobs()
            attention()

    # Each layer has its own saved piece, since real layers use different numbers.
    pieces = [capture(dev, simple_jobs) for _ in range(layers)]
    full = capture(dev, whole_model)

    def piecewise() -> None:
        for piece in pieces:
            piece.replay()
            attention()

    print(f"  {'vLLM setting':<14}{'launches':>9}   what is saved in a graph")
    for name, work, saved in (
        ("NONE", whole_model, "nothing"),
        ("PIECEWISE", piecewise, "everything except attention"),
        ("FULL", full.replay, "the whole model"),
    ):
        dev.reset_counts()
        work()
        assert dev.jobs_run == layers * (jobs_per_layer + 1)
        print(f"  {name:<14}{dev.launches:>9}   {saved}")
    print("\nvLLM can also mix the last two, picking one for each batch.")


if __name__ == "__main__":
    lesson1_launches()
    lesson2_same_place()
    lesson3_sizes()
    lesson4_part_or_whole()
