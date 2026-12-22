"""Watch a CUDA graph being recorded and then run, in your terminal. No GPU needed.

  1. RECORD ("capture")  Each job is written into the plan but NOT run, so the
                         "jobs run" counter stays at 0.
  2. READY               The plan is finished. Memory addresses are saved in it.
  3. RUN ("replay")      One request runs every job, and the counter climbs.

The job names are typical steps inside an AI language model. You don't need to
know what they do. The numbers after @ are memory addresses (where data lives).

Run:
    python3 viz_capture.py            # animated
    python3 viz_capture.py --static   # just print the pictures
    python3 viz_capture.py --no-color
"""

import argparse
import sys
import time

RESET, CYAN, GREEN, DIM, BOLD, YELLOW, RED = (
    "\033[0m", "\033[36m", "\033[32m", "\033[2m", "\033[1m", "\033[33m", "\033[31m",
)

_next_addr = 0x1000


class Buffer:
    """A device allocation with a stable address (our .data_ptr() analog)."""

    def __init__(self, name: str) -> None:
        global _next_addr
        self.name = name
        self.addr = _next_addr
        _next_addr += 0x40


class Node:
    """One recorded kernel launch: op name + frozen in/out addresses."""

    __slots__ = ("op", "in_addr", "out_addr")

    def __init__(self, op: str, inb: Buffer, outb: Buffer) -> None:
        self.op = op
        self.in_addr = inb.addr
        self.out_addr = outb.addr


class RecordingDevice:
    """Launch appends a Node instead of running (capture). Counts real work."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.executed = 0
        self.recording = False

    def launch(self, op: str, inb: Buffer, outb: Buffer) -> None:
        if self.recording:
            self.nodes.append(Node(op, inb, outb))  # record, DO NOT execute
        else:
            self.executed += 1                       # eager: actually run


def forward(dev: RecordingDevice, x: Buffer, tmp: Buffer, layers: int = 2) -> None:
    """A miniature transformer forward pass, in kernel launches."""
    for _ in range(layers):
        dev.launch("rmsnorm",    x,   tmp)
        dev.launch("qkv_matmul", tmp, tmp)
        dev.launch("attention",  tmp, tmp)
        dev.launch("o_proj",     tmp, x)
        dev.launch("mlp_up",     x,   tmp)
        dev.launch("mlp_down",   tmp, x)
    dev.launch("final_norm", x, x)


def clear() -> None:
    sys.stdout.write("\033[H\033[J")


def hue(s: str, h: str, color: bool) -> str:
    return f"{h}{s}{RESET}" if color else s


def render(nodes: list[Node], revealed: int, executed: int, phase: str,
           fired: int, color: bool) -> str:
    lines = []
    title = {
        "capture": "STEP 1  RECORD: save each job without running it",
        "freeze": "STEP 2  READY: the plan is finished, addresses included",
        "replay": "STEP 3  RUN: one request runs every saved job",
    }[phase]
    lines.append(hue(title, BOLD, color))
    lines.append("")

    for i, n in enumerate(nodes[:revealed]):
        marker = "  "
        line_hue = None
        if phase == "capture" and i == revealed - 1:
            marker, line_hue = hue("+>", YELLOW, color), YELLOW  # just recorded
        if phase == "replay":
            if i < fired:
                marker = hue(" .", DIM, color)
            elif i == fired:
                marker, line_hue = hue("=>", GREEN, color), GREEN  # firing now
        body = (f"[{i:2d}] {n.op:<12} "
                f"in @0x{n.in_addr:04x}  ->  out @0x{n.out_addr:04x}")
        if line_hue:
            body = hue(body, line_hue, color)
        lines.append(f"  {marker} {body}")

    if phase == "capture" and revealed < len(nodes):
        lines.append(f"  {hue('..', DIM, color)} recording...")

    lines.append("")
    # the two counters that tell the whole story
    ce = hue(str(len(nodes)) if phase != "capture" else str(revealed),
             CYAN, color)
    ex_col = GREEN if executed > 0 else RED
    ex = hue(str(executed), ex_col, color)
    lines.append(f"  jobs saved in the plan : {ce}")
    lines.append(f"  jobs run by the GPU    : {ex}")
    if phase == "capture":
        lines.append(hue("  (still 0: recording does not run anything)",
                         DIM, color))
    elif phase == "freeze":
        lines.append(hue("  (0: no math has happened yet)",
                         DIM, color))
    else:
        lines.append(hue("  (this is when the math finally happens)",
                         DIM, color))
    return "\n".join(lines)


def frame(nodes, revealed, executed, phase, fired, color, animate, delay):
    if animate:
        clear()
        print(render(nodes, revealed, executed, phase, fired, color))
        sys.stdout.flush()
        time.sleep(delay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    color = not args.no_color and sys.stdout.isatty()
    animate = not args.static and sys.stdout.isatty() and sys.stdin.isatty()

    dev = RecordingDevice()
    x, tmp = Buffer("x"), Buffer("tmp")

    # warmup pass runs eagerly (like vLLM): this is where real execution happens
    forward(dev, x, tmp)
    warmup_executed = dev.executed

    # capture: record the launches
    dev.recording = True
    forward(dev, x, tmp)
    dev.recording = False
    nodes = dev.nodes
    executed_during_capture = 0  # by construction, recording ran nothing

    if animate:
        input(f"A practice run came first ({warmup_executed} jobs really ran). "
              "Press Enter to record...")
        # Phase 1: reveal node by node
        for r in range(1, len(nodes) + 1):
            frame(nodes, r, executed_during_capture, "capture", 0,
                  color, animate, 0.28)
        # Phase 2: freeze
        frame(nodes, len(nodes), 0, "freeze", 0, color, animate, 0.01)
        input("\nThe graph is ready. Press Enter to run it...")
        # Phase 3: fire each node
        for f in range(len(nodes) + 1):
            frame(nodes, len(nodes), f, "replay", f, color, animate, 0.16)
    else:
        print(f"(A practice run came first: {warmup_executed} jobs really ran.)\n")
        # a mid-capture frame, the freeze frame, and a mid-replay frame
        print(render(nodes, len(nodes) // 2, 0, "capture", 0, color)); print()
        print(render(nodes, len(nodes), 0, "freeze", 0, color)); print()
        print(render(nodes, len(nodes), len(nodes), "replay", len(nodes),
                     color)); print()

    print()
    print(hue("Takeaway:", BOLD, color),
          f"recording saved {len(nodes)} jobs and ran none of them.")
    print("Running the graph then did them all with one request, using the")
    print("memory addresses saved in the plan.")


if __name__ == "__main__":
    main()
