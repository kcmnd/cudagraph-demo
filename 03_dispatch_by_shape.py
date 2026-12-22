"""Lesson 3 (real GPU): one graph per size, with padding.

A PyTorch graph only fits the data size it was recorded with. But the number of
inputs handled together (the "batch") keeps changing. So we record several
sizes, pick the smallest one that fits, and fill the empty rows with zeros
("padding"). Tools such as vLLM use the same idea.

Run:
    python 03_dispatch_by_shape.py
"""

from common import capture, require_cuda  # first, so its warning filter applies

import torch

CAPTURE_SIZES = [1, 2, 4, 8, 16]
FEATURES = 8  # how many numbers describe each input


def main() -> None:
    dev = require_cuda()

    # A tiny "model". Every graph must share these weights (the model's learned
    # numbers), or the answer would depend on which size we happened to pick.
    weights = torch.randn(FEATURES, FEATURES, device=dev)

    def model(batch: torch.Tensor) -> torch.Tensor:
        return torch.relu(batch @ weights)

    print("Recording one graph for each size:", CAPTURE_SIZES)
    graphs = {}
    for size in CAPTURE_SIZES:
        graph_input = torch.zeros(size, FEATURES, device=dev)
        graph, output = capture(lambda: model(graph_input))
        graphs[size] = (graph_input, output, graph)

    def run(batch: torch.Tensor) -> torch.Tensor:
        real = len(batch)
        size = next((s for s in CAPTURE_SIZES if s >= real), None)
        if size is None:
            print(f"  {real:2d} inputs -> too big for any graph, sent one by one")
            return model(batch)
        graph_input, output, graph = graphs[size]
        graph_input.zero_()             # empty rows become padding
        graph_input[:real].copy_(batch)  # real rows go first
        graph.replay()
        print(f"  {real:2d} inputs -> size {size:2d} graph, {size - real} padding")
        # Drop the padding, and copy: the next replay overwrites `output`.
        return output[:real].clone()

    print("\nBatches arrive:")
    for real in [1, 3, 5, 8, 13, 16, 20]:
        batch = torch.randn(real, FEATURES, device=dev)
        answer = run(batch)
        # Tiny rounding differences are normal when the batch size changes.
        torch.testing.assert_close(answer, model(batch), rtol=1e-4, atol=1e-4)

    print("\nChecked: every answer matches the model run without a graph.")


if __name__ == "__main__":
    main()
