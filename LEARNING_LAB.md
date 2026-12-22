# GPU Internals Learning Lab — vision, status, and how to grow it

> A planning + porting doc. It explains **why** this exists, **what's built so
> far**, **how to fold it into a larger learning repo**, and **how to move from
> text TUIs to a proper visual (browser) GUI** going forward.

---

## 1. The goal

Understand how modern GPU + LLM systems *actually* work — from the silicon up
through training and hosting — by **building small, faithful, runnable models of
each mechanism and visualizing them**. Not reading about it; simulating it,
watching it move, and cross-referencing the real production code (vLLM,
PyTorch) so the toy always points back at the real thing.

### Guiding principles (keep these as the repo grows)

1. **Bottom-up, no forward references.** Every concept is built from primitives
   already established. A module may assume only what earlier modules taught.
2. **GPU-free first.** Each mechanism gets a pure-stdlib model that runs on any
   laptop (no GPU, no deps), so learning is never blocked on hardware. A
   *real*-hardware version (PyTorch/CUDA) is an optional second tier.
3. **Visualize everything.** If bits/bytes/work move, show them moving.
   Text is the fallback; a proper animated GUI is the target (see §6).
4. **Faithful to real code.** Every simulation links to the exact
   file:line in vLLM/PyTorch it models. The toy is a lens on production code.
5. **One mechanism per module.** Small, self-contained, independently runnable.

---

## 2. What's completed — Module 01: CUDA Graphs

Status: **done and verified running (GPU-free parts run anywhere).**

The `Capturing CUDA graphs` log line in `vllm serve` was the entry point. We
now have a full module explaining and visualizing it.

### Files (current standalone folder `~/cudagraph-demo/`)

| File | Tier | Teaches |
|---|---|---|
| `index.html` | GPU-free | Offline browser lab for complete beginners, in 7 steps: CPU/GPU timelines, building a graph, new data at the same address, sizes and padding, setup cost, uses, and a word list. |
| `README.md` | — | Overview, word list, run commands, where to look in vLLM |
| `cpu_sim.py` | GPU-free | 4 lessons: launch overhead, frozen buffers, dispatch-by-shape, PIECEWISE vs FULL. Prints launch counts and example costs. |
| `viz.py` | GPU-free | Animated CPU/GPU **timeline** — see the GPU starve in eager mode vs packed under a graph. |
| `viz_capture.py` | GPU-free | Animated **graph construction** — nodes recorded one-by-one during capture (executed=0), then fired during replay. |
| `common.py` | real GPU | Warmup+capture helper (mirrors vLLM `_warmup_and_capture`). |
| `01_launch_overhead.py` | real GPU | Eager vs `torch.cuda.CUDAGraph` timing. |
| `02_static_buffers.py` | real GPU | Frozen `.data_ptr()`; `.copy_` to feed inputs. |
| `03_dispatch_by_shape.py` | real GPU | One graph per size + padding (vLLM's dispatcher). |

### The core ideas this module nails down (reused by later modules)

- **Kernel / kernel launch** and per-launch CPU overhead.
- **CUDA stream** = ordered queue; async launch; CPU vs GPU timelines.
- **Capture/replay**: record a kernel sequence once, submit it as one unit.
- **Frozen pointers / static buffers**: a graph reads addresses, not arguments.
- **Shape-locked graphs → one graph per batch size + padding.**
- **PIECEWISE vs FULL** and how capture support can vary by attention backend and workload.

### Real-code anchors (in the vLLM checkout at `~/vllm`)

Line numbers are from an older vLLM checkout and will have moved. Search by function name.

- `vllm/v1/worker/gpu_model_runner.py` — `capture_model()` (~L6647), the
  `Capturing CUDA graphs (...)` log (~L6769), `_warmup_and_capture()` (~L6714).
- `vllm/v1/worker/gpu/cudagraph_utils.py` — `torch.cuda.graph(...)` capture
  (~L359), `run_fullgraph()`/`replay()` (~L399), `dispatch()` (~L371).
- `vllm/compilation/cuda_graph.py` — `CUDAGraphWrapper` capture/replay + the
  frozen input-address assertion.
- `vllm/config/compilation.py:53` — `CUDAGraphMode` (NONE/PIECEWISE/FULL).

---

## 3. Target repo structure (the larger learning lab)

Suggested layout for the umbrella repo. Name it whatever you like
(`gpu-lab`, `how-gpus-work`, `ml-systems-lab`); this doc uses `gpu-lab`.

```
gpu-lab/
├── README.md                  # vision + module index (this doc's §1 + §7)
├── LEARNING_LAB.md            # this planning doc (living document)
├── shared/                    # reusable primitives across modules
│   ├── simcore.py             # Device, Buffer, Command, cost model, capture()
│   └── trace.py               # export a run as JSON for the web GUIs
├── modules/
│   ├── 01-cuda-graphs/
│   │   ├── README.md          # concept writeup + vLLM anchors
│   │   ├── sim.py             # headless model (was cpu_sim.py)
│   │   ├── gpu/               # optional real-hardware tier (torch)
│   │   │   ├── launch_overhead.py
│   │   │   ├── static_buffers.py
│   │   │   └── dispatch_by_shape.py
│   │   └── web/               # the GUI (see §6)
│   │       ├── index.html
│   │       ├── app.js
│   │       └── style.css
│   ├── 02-paged-attention/
│   ├── 03-continuous-batching/
│   └── ...
├── web/                       # shared web shell (nav, theme, chart helpers)
│   ├── index.html             # landing page linking every module's GUI
│   └── lib/                   # shared JS: canvas timeline, DAG renderer, etc.
└── data/                      # JSON traces (from sims or real GPU runs)
```

Two tiers per module, mirroring what we already did:
- **`sim.py`** — GPU-free model (the source of truth for behavior).
- **`gpu/`** — optional real-hardware verification (only runs on a GPU box).
- **`web/`** — the visualization, ideally fed by a trace the sim exports.

---

## 4. How to port the current work in

Concrete steps. Assumes you're creating a fresh repo; adapt paths if dropping
into an existing one.

```bash
# 1. Create the umbrella repo
mkdir -p ~/gpu-lab/modules/01-cuda-graphs/gpu ~/gpu-lab/shared ~/gpu-lab/web
cd ~/gpu-lab && git init

# 2. Move the CUDA-graphs work into module 01
cp ~/cudagraph-demo/cpu_sim.py        modules/01-cuda-graphs/sim.py
cp ~/cudagraph-demo/viz.py            modules/01-cuda-graphs/   # keep as TUI ref
cp ~/cudagraph-demo/viz_capture.py    modules/01-cuda-graphs/
cp ~/cudagraph-demo/README.md         modules/01-cuda-graphs/README.md
cp ~/cudagraph-demo/common.py         modules/01-cuda-graphs/gpu/common.py
cp ~/cudagraph-demo/0*_*.py           modules/01-cuda-graphs/gpu/

# 3. First commit
git add -A && git commit -m "Import CUDA graphs module (module 01)"
```

**Refactor to shared primitives (do this once, it pays off every module):**
The `Device` / `Buffer` / `Command` / `capture()` classes in `sim.py` are
generic. Lift them into `shared/simcore.py`, then have each module's `sim.py`
`from shared.simcore import Device, Buffer, capture`. Add a repo-root
`pyproject.toml` (via `uv init`) so `shared` imports cleanly, or just run
modules with `PYTHONPATH=.`.

**Environment (per the GPU-free-first rule):** the `sim.py`/TUI files need only
`python3`. For the `gpu/` tier on a GPU box, use `uv`:
```bash
uv venv --python 3.12 && source .venv/bin/activate && uv pip install torch
```

---

## 5. The Python↔GPU data bridge (what makes this a real tool, not a toy)

The sims *model* costs with constants. To ground them in reality, add
`shared/trace.py` with a tiny schema: a run (sim or real) emits a JSON list of
events the web GUIs render:

```json
{"track": "gpu", "op": "attention", "start_us": 142, "dur_us": 38,
 "in_addr": "0x1040", "out_addr": "0x1040"}
```

- **From the sim:** dump the recorded `Command` list + cost model → JSON.
- **From real hardware (later):** on a GPU box, wrap a `torch.cuda.graph`
  capture with `torch.profiler` / `nsys`, parse its trace into the same schema.

Same schema → the *same* web visualization can show either the idealized model
or a real captured trace. That's the payoff: you eventually watch a **real**
vLLM capture in the browser using the viewer you built against the toy.

---

## 6. GUI direction — move from TUI to a proper visual (recommended)

The CUDA Graphs module now has a standalone GUI at `index.html`. The rest of this section describes options for the larger learning lab, including a possible trace import.

You want real visualization, not ASCII. Recommendation: **a browser-based
front end (HTML + Canvas/SVG + vanilla JS)**, data-driven by the JSON traces
from §5. Rationale:

- **Truly visual & animated** — Canvas/SVG give smooth timelines, moving
  playheads, growing DAGs, colored memory-block grids. Far beyond a TUI.
- **Zero install, runs anywhere** — open a file or `python3 -m http.server`.
  No GPU, no native GUI toolkit, no packaging pain.
- **Composable** — every module's `web/` plugs into one landing site (`web/`).
- **Shareable** — self-contained HTML pages can be published/sent; Claude Code
  can also render them as **Artifacts** for instant preview while iterating.
- **Bridges to real data** — the same page renders a sim trace or a real
  profiler trace (§5).

### How the current TUIs map to web views

| Current TUI | Web version |
|---|---|
| `viz.py` timeline | Canvas **Gantt chart**: CPU/GPU lanes, animated playhead, live GPU-utilization gauge, sliders for LAUNCH/KERNEL/N. |
| `viz_capture.py` | **SVG node-graph** that builds node-by-node during capture (executed counter at 0), then lights up each node on replay. |
| `cpu_sim.py` demos | Interactive panels: a shape-dispatch view (drag a batch size, watch it round up + pad); a PIECEWISE/FULL toggle. |

### Stack options considered (pick per need)

- **Static HTML + Canvas/SVG + vanilla JS** — *recommended default.* Max
  visualization, min friction. Add a small lib like d3 only if a view needs it.
- **Python-served (FastAPI/Flask) + JS front end** — when you want live data
  from a running Python/GPU process (WebSocket streaming a real capture).
- **Jupyter + matplotlib/ipywidgets** — great for exploratory, chart-heavy
  analysis inline with notes; weaker for custom animation.
- **Manim** — beautiful *produced* explainer animations (renders video); not
  interactive. Good for a "polished writeup" later, not the daily tool.
- **Pygame/desktop** — avoid; native-GUI friction with no upside over browser.

> Tip: since I (Claude Code) can render HTML directly as an Artifact, a good
> workflow is: I build a module's `web/index.html`, preview it as an Artifact so
> you see it immediately, then we drop the file into the repo.

---

## 7. Module roadmap (the curriculum)

Ordered so each builds on the last. ✅ = built, ▶ = suggested next.

1. ✅ **CUDA graphs** — launch overhead, capture/replay, static buffers, modes.
2. ▶ **PagedAttention / KV cache** — model the KV cache as fixed blocks; a
   block table maps logical token positions → physical blocks (OS-style
   paging). GUI: an animated block grid filling as tokens generate. Anchors:
   vLLM `vllm/v1/core/` (block manager), PagedAttention kernels.
3. **Continuous batching + scheduler** — requests entering/leaving a batch each
   step; prefill vs decode. Anchor: `vllm/v1/core/sched/scheduler.py`.
4. **Attention from scratch → FlashAttention** — why attention is memory-bound;
   tiling/online-softmax. Anchor: `vllm/v1/attention/backends/`.
5. **The GPU execution model** — SMs, warps (32-thread lockstep), memory
   hierarchy (registers→shared→L2→HBM), occupancy, bandwidth vs FLOPs.
6. **Numeric formats & quantization** — fp32/bf16/fp8, int8/int4, what's traded.
7. **Training basics** — autograd as chain rule over the graph; AdamW; the
   memory budget (params+grads+optimizer state+activations).
8. **Multi-GPU** — data/tensor/pipeline parallelism, ZeRO/FSDP, collectives
   (all-reduce/all-gather). Anchor: `vllm/distributed/`.

---

## 8. Per-module conventions (so it stays consistent)

Each `modules/NN-name/` should contain:
- `README.md` — the concept built bottom-up + real-code anchors (file:line).
- `sim.py` — GPU-free model; importable, also runnable as `__main__`.
- `web/` — the visualization, fed by a `shared/trace.py` JSON export.
- `gpu/` — optional real-hardware tier (only if it adds verification value).
- A one-line entry added to the root `README.md` module index.

Keep the two counters/one-idea discipline: each view should make **one** thing
undeniable (e.g. "GPU idle in the gaps", "executed=0 during capture").

---

## 9. Immediate next steps

1. Create `~/gpu-lab`, port module 01 (§4), extract `shared/simcore.py`.
2. ✅ Built the first **web GUI** for module 01 (`index.html`). Reuse its pattern
   for the others.
3. Add `shared/trace.py` and make `sim.py` export a JSON trace the GUI loads.
4. Start module 02 (PagedAttention) — the highest-leverage next concept for
   understanding vLLM specifically.
