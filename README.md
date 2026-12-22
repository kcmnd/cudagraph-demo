# CUDA Graphs Lab

Learn what CUDA graphs are by playing with them. You don't need a GPU or any background.

**Start here:** open [`index.html`](index.html) in your browser, or run `python3 main.py`. It works offline.

The page opens with a simulated live demo: two copies of a pretend chatbot answer the same question, one with a CUDA graph and one without. The timings are made up to show the idea.

## The idea in one minute

Your computer's main chip (the **CPU**) tells the graphics chip (the **GPU**) what to do, one job at a time. If the jobs are tiny, the GPU finishes each one quickly and then waits for the next.

A **CUDA graph** is a saved list of those jobs. The CPU sends one request and the GPU works through the whole list with far less waiting. AI chatbots benefit because they repeat nearly the same jobs for every piece of text they write.

## Words you'll see

| Word | Meaning |
|---|---|
| **CUDA** | NVIDIA's system for running general work on its GPUs |
| **Kernel** | One job that runs on the GPU |
| **Launch** | The CPU sending work to the GPU |
| **Eager** | Sending jobs one by one, without a graph |
| **Capture** | Recording jobs into a graph without running them |
| **Replay** | Running a saved graph |
| **Batch** | A group of inputs handled together |
| **Padding** | Filler that makes a small batch fit a fixed size |
| **PyTorch** | A popular Python toolkit for AI |
| **vLLM** | A program that runs AI language models for many users |

## In the terminal (no GPU needed)

```bash
python3 viz.py           # watch the CPU and GPU over time
python3 viz_capture.py   # watch a graph being recorded and run
python3 cpu_sim.py       # four short lessons using a pretend GPU
```

Add `--static` to either `viz` script to skip the animation.

## How this connects to vLLM

When vLLM starts, **"Capturing CUDA graphs"** means it is recording graphs in several sizes. That makes startup slower and uses some GPU memory, in exchange for faster replies later.

To read the real code, search the [vLLM repository](https://github.com/vllm-project/vllm) for these names:

| In this lab | In vLLM |
|---|---|
| Recording and replaying | `CUDAGraphWrapper` in `vllm/compilation/cuda_graph.py` |
| Picking a size (step 5) | `dispatch()` in `vllm/v1/worker/gpu/cudagraph_utils.py` |
| Saving all or part of a model (`cpu_sim.py`, lesson 4) | `CUDAGraphMode` in `vllm/config/compilation.py` |

## Optional: real GPU code

**You can skip this.** The page and the scripts above cover the same ideas without a GPU. These files show what the real code looks like. Running them needs an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). `uv run` installs PyTorch the first time, which is a large download.

```bash
uv run 01_launch_overhead.py     # time jobs with and without a graph
uv run 02_static_buffers.py      # see that a graph remembers where its data is
uv run 03_dispatch_by_shape.py   # save several sizes and pad to fit
```

Then make each job much bigger. The graph should help far less:

```bash
uv run 01_launch_overhead.py --size 16000000 --ops 20 --iters 20
```

## Go deeper

- [PyTorch's CUDA graphs guide](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [vLLM's design notes](https://docs.vllm.ai/en/stable/design/cuda_graphs/)
- [NVIDIA's guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- [`LEARNING_LAB.md`](LEARNING_LAB.md): plans for more lessons like this one
