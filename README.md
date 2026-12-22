# CUDA Graphs Lab

### [▶ Open the live demo](https://kcmnd.github.io/cudagraph-demo/)

Learn what CUDA graphs are by playing with them. It runs in your browser, and you don't need a GPU or any background.

## What is a CUDA graph?

A computer's main chip (the **CPU**) sends work to its graphics chip (the **GPU**) one small job at a time. If the jobs are tiny, the GPU spends much of its time waiting for the next one.

A **CUDA graph** is a saved list of those jobs. The CPU sends one request, and the GPU works through the whole list. This helps programs that repeat the same work many times, such as AI chatbots.

## What's in the demo

- Two pretend chatbots race, one with a graph and one without.
- Seven short steps show how graphs work, when they help, and what they cost.
- A word list explains every important term.

The demo is a simulation, and its times are made up to show the idea.

## Real results

These were published by other people. The gain depends a lot on the work being done.

| Test | Hardware | Result with graphs |
|---|---|---|
| [One tiny job, repeated](https://developer.nvidia.com/blog/cuda-graphs/) | 1 NVIDIA Tesla V100 | 3.8 → 3.4 µs per job (11% less time) |
| [Chatbot model in vLLM](https://github.com/vllm-project/vllm/pull/20059#issuecomment-3160858458) | 1 NVIDIA A100 40 GB | 7% to 26% more text per second* |
| [Training Mask R-CNN](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) | 272 NVIDIA GPUs (model not stated) | 1.7x as fast |

\* Compares graphs for part of the model with graphs for the whole model when possible. It isn't a comparison with no graphs at all.

### Measure it yourself

You can borrow a GPU for free from Google Colab. [Open the benchmark in Colab](https://colab.research.google.com/github/kcmnd/cudagraph-demo/blob/master/benchmark.ipynb) and follow the two steps at the top. It prints real timings and the hardware they ran on.

## Run it on your computer

Download this project and open `index.html`. There are also three versions for the terminal, which need only Python:

```bash
python3 viz.py           # watch the CPU and GPU over time
python3 viz_capture.py   # watch a graph being recorded and run
python3 cpu_sim.py       # four short lessons
```

<details>
<summary>I have an NVIDIA GPU</summary>

Install [uv](https://docs.astral.sh/uv/), then run any of these. The first run downloads PyTorch, which is large.

```bash
uv run benchmark.py              # time small and large jobs
uv run 01_launch_overhead.py     # see how much time a graph saves
uv run 02_static_buffers.py      # see that a graph remembers where its data is
uv run 03_dispatch_by_shape.py   # save graphs in several sizes
```

</details>

## Learn more

- [PyTorch's guide to CUDA graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [NVIDIA's guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- [How vLLM uses them](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

## License

[MIT](LICENSE)
