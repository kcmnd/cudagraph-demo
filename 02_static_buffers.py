"""Lesson 2 (real GPU): a graph remembers WHERE its data is.

A graph saves the memory address (the location) of its input and output. Every
replay reads and writes those same places. To use new data, copy it into the
original input. Pointing your Python variable at a new tensor does nothing.

A "tensor" is PyTorch's name for a block of numbers.

Run:
    python 02_static_buffers.py
"""

from common import capture, require_cuda  # first, so its warning filter applies

import torch


def main() -> None:
    dev = require_cuda()

    # Keep this tensor alive for as long as the graph is used. If Python freed
    # it, the graph would still read that spot, whatever was stored there next.
    graph_input = torch.tensor([1.0, 2.0, 3.0, 4.0], device=dev)

    graph, output = capture(lambda: graph_input * 10)
    print(f"The graph reads from address  0x{graph_input.data_ptr():x}")
    print(f"The graph writes to address   0x{output.data_ptr():x}\n")

    graph.replay()
    print("A. First run")
    print("   input ", graph_input.tolist())
    print("   output", output.tolist(), "\n")

    graph_input.copy_(torch.tensor([5.0, 6.0, 7.0, 8.0], device=dev))
    graph.replay()
    print("B. Copy new numbers into the SAME place: the graph uses them")
    print("   input ", graph_input.tolist())
    print("   output", output.tolist(), "\n")

    my_input = graph_input  # the name our program uses for "the input"
    my_input = torch.tensor([9.0, 9.0, 9.0, 9.0], device=dev)
    graph.replay()
    print("C. Point our variable at a NEW place: the graph doesn't notice")
    print("   my_input", my_input.tolist(), f"at 0x{my_input.data_ptr():x}")
    print("   output  ", output.tolist(), " <- still from B, not 90s\n")

    graph_input.copy_(my_input)
    graph.replay()
    print("D. The fix: copy the new numbers into the original place")
    print("   output", output.tolist())


if __name__ == "__main__":
    main()
