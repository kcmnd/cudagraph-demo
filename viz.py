"""Watch the CPU and GPU over time, in your terminal. No GPU needed.

The CPU sends jobs and the GPU runs them. Time flows left to right. When jobs
are tiny, sending one takes longer than running it, so the GPU keeps waiting.
A CUDA graph sends the whole list at once, so the GPU can work without gaps.

Run:
    python3 viz.py            # animated
    python3 viz.py --static   # just print the pictures
    python3 viz.py --no-color
"""

import argparse
import shutil
import sys
import time

LAUNCH = 7   # time units the CPU spends launching one kernel
KERNEL = 2   # time units the GPU spends running one kernel
N = 8        # kernels to visualize

RESET, CYAN, GREEN, DIM, BOLD, RED = (
    "\033[0m", "\033[36m", "\033[32m", "\033[2m", "\033[1m", "\033[31m",
)


class Seg:
    __slots__ = ("track", "start", "dur", "kind")

    def __init__(self, track: str, start: int, dur: int, kind: str) -> None:
        self.track, self.start, self.dur, self.kind = track, start, dur, kind


def eager_schedule() -> tuple[list[Seg], int]:
    """CPU launches kernels one after another; each GPU kernel starts only once
    its launch has finished (async: CPU can launch k+1 while GPU runs k)."""
    segs: list[Seg] = []
    cpu_t = 0
    gpu_ready = 0
    for _ in range(N):
        segs.append(Seg("cpu", cpu_t, LAUNCH, "launch"))
        launched_at = cpu_t + LAUNCH        # GPU can't start before it's queued
        start = max(launched_at, gpu_ready)  # nor before the previous kernel ends
        segs.append(Seg("gpu", start, KERNEL, "run"))
        gpu_ready = start + KERNEL
        cpu_t += LAUNCH
    total = max(s.start + s.dur for s in segs)
    return segs, total


def graph_schedule() -> tuple[list[Seg], int]:
    """One submission (replay) queues everything; the GPU then runs all N
    kernels back to back with no gaps."""
    segs = [Seg("cpu", 0, LAUNCH, "replay")]
    t = LAUNCH
    for _ in range(N):
        segs.append(Seg("gpu", t, KERNEL, "run"))
        t += KERNEL
    total = max(s.start + s.dur for s in segs)
    return segs, total


def render(segs: list[Seg], span: int, now: int, scale: int, color: bool) -> str:
    """Draw both rows up to time `now`. One character is `scale` time units."""
    cols = -(-span // scale)  # round up

    def row(track: str, fill: str, hue: str) -> tuple[str, float]:
        cells = [" "] * cols
        busy = 0
        for s in segs:
            if s.track != track:
                continue
            for t in range(s.start, s.start + s.dur):
                if t < now:
                    cells[t // scale] = fill
                    busy += 1
        bar = "".join(cells)
        if color:
            bar = bar.replace(fill, f"{hue}{fill}{RESET}")
        util = busy / max(1, min(now, span))
        return bar, util

    cpu_bar, _ = row("cpu", "L", CYAN)
    gpu_bar, gpu_util = row("gpu", "#", GREEN)
    c = (lambda s, h: f"{h}{s}{RESET}") if color else (lambda s, h: s)
    lines = [
        f"  CPU |{cpu_bar}|",
        f"  GPU |{gpu_bar}|",
        f"  GPU busy so far: {c(f'{gpu_util*100:4.0f}%', GREEN if gpu_util>0.7 else RED)}"
        f"   (t={now}/{span})",
    ]
    return "\n".join(lines)


def show(title: str, note: str, schedule, scale: int, color: bool,
         animate: bool) -> None:
    segs, span = schedule()
    head = f"{BOLD}{title}{RESET}" if color else title
    if animate:
        for now in range(0, span + 1):
            sys.stdout.write("\033[H\033[J")  # home + clear
            print(head)
            print(f"  {note}\n")
            print(render(segs, span, now, scale, color))
            sys.stdout.flush()
            time.sleep(0.06)
    else:
        print(head)
        print(f"  {note}\n")
        for now in (span // 3, span):  # a mid frame and the final frame
            print(render(segs, span, now, scale, color))
            print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="no animation")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    color = not args.no_color and sys.stdout.isatty()
    animate = not args.static and sys.stdout.isatty() and sys.stdin.isatty()

    _, eager_span = eager_schedule()
    _, graph_span = graph_schedule()
    # Both pictures share one scale, so their lengths can be compared.
    width = max(10, min(shutil.get_terminal_size((90, 24)).columns - 10, 90))
    scale = -(-max(eager_span, graph_span) // width)  # round up

    print("L = CPU sending    # = GPU working    blank = waiting or finished\n")

    if animate:
        input(f"{N} tiny jobs. Sending one takes {LAUNCH} units, running it takes "
              f"{KERNEL}. Press Enter to send them one by one...")
    show("ONE BY ONE: the CPU sends each job separately ('eager')",
         "The GPU row is mostly blank. It keeps waiting for the CPU.",
         eager_schedule, scale, color, animate)

    if animate:
        input("\nPress Enter to send the same jobs as one CUDA graph...")
    show("CUDA GRAPH: the CPU sends one request for all the jobs",
         "After one send, the GPU works without gaps.",
         graph_schedule, scale, color, animate)

    print(f"{BOLD if color else ''}Result{RESET if color else ''}: "
          f"the same {N} jobs finish at time {graph_span} with a graph and "
          f"{eager_span} one by one ({eager_span/graph_span:.1f}x as fast in this example).")
    print("The GPU didn't get faster. It just stopped waiting.")


if __name__ == "__main__":
    main()
