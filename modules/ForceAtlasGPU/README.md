# ForceAtlas GPU

A [ForceAtlas2](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0098679) layout for
Gephi whose iterations run entirely on the graphics card. It is a port of the GPU ForceAtlas2 of
sigma.js ([`@sigma/layout-fa2-gpu`](https://github.com/jacomyal/sigma.js/tree/main/packages/layout-fa2-gpu),
MIT license) from WebGL2 shaders to OpenCL compute kernels.

## Requirements

A GPU with an OpenCL driver. There is no CPU fallback: without one, the layout shows a warning and
doesn't run.

| Platform | GPU | OpenCL driver |
| --- | --- | --- |
| macOS (Apple Silicon or Intel) | Apple M-series, AMD, Intel | Built into macOS |
| Windows / Linux | NVIDIA | Ships with the NVIDIA driver |
| Windows / Linux | AMD, Intel | Ships with the vendor's driver (on Linux, e.g. ROCm, Mesa rusticl or `intel-opencl-icd`) |

The plugin bundles [JOCL](http://www.jocl.org) (MIT license), whose natives cover macOS arm64 and
x86_64, Linux x86_64 and arm64, and Windows x86_64.

When several GPUs are available, a discrete GPU is picked before an integrated one. To force a
device, start Gephi with `-J-Dforceatlasgpu.device=<part of the device name>` (e.g. `RTX`).

To check that the layout really runs on the GPU:

- the layout's description, shown when it is selected in the Layout panel, ends with
  `Runs on: <device>`, or with the reason it can't run;
- Gephi's log (`Help > Show Log`) gets a `ForceAtlas GPU started on <device>` line when the layout
  starts, and a summary when it stops: steps per second, GPU time per step, and the share of the
  run spent waiting for the GPU.

## How it works

Each Gephi layout step:

1. uploads the positions of the nodes moved by the user, and the fixed flags, if they changed;
2. runs *Iterations per step* iterations on the GPU, the positions staying in GPU memory between
   iterations;
3. copies the positions back to the graph.

Each iteration, as in sigma.js:

- **Repulsion** is either exact (all pairs, quadratic) or approximated with a complete quadtree built
  on the GPU: bounding box reduction, atomic splat of the nodes into the finest grid, then summing
  each 2x2 block into the coarser level. For a node, the cells of each level that are more than
  `ceil(1/θ)` cells away, and not already counted at a coarser level, act as single bodies.
- **Gravity**, normal or strong, pulls the nodes towards the origin.
- **Attraction** follows the edges, with LinLog mode, hub dissuasion and edge weight influence.
- **Speed** adapts per node (convergence, swinging and traction), then the displacement is divided by
  *Slow down*.

Fixed nodes don't move but still attract and repulse the others. Adding or removing nodes or edges
while the layout runs rebuilds the GPU buffers, which resets each node's speed.

Differences from Gephi's built-in ForceAtlas 2: the adaptive speed is per node instead of global, and
there is no *Prevent Overlap* option. Approximate repulsion is on by default from 10,000 nodes.

## Settings

| Setting | Default | Description |
| --- | --- | --- |
| Scaling | 10 (< 100 nodes), 2 | Repulsion strength |
| Stronger Gravity | off | Gravity grows with the distance to the center |
| Gravity | 1 | Attraction to the center |
| Slow down | 1 | Divides each iteration's displacement |
| Dissuade Hubs | off | Hubs attract less and are pushed to the borders |
| LinLog mode | off | Lin-log model, tighter clusters |
| Edge Weight Influence | 1 | 0 ignores weights, 1 is normal |
| Approximate Repulsion | on from 10,000 nodes | Quadtree repulsion instead of exact |
| Approximation | 1 | θ, between 0.25 and 1. Lower is more precise, the cost grows as 1/θ² |
| Quadtree depth | 0 (auto) | Levels, 1 to 12. Auto gives about one finest cell per node |
| Iterations per step | 10 | GPU iterations between two updates of the graph |
| Max force | 1000 | Clamp of the force on a node, against numerical blow-ups |

## Performance

Measured on an Apple M4 Pro, random graphs with 5 edges per node:

| Nodes | Approximate repulsion | Exact repulsion |
| --- | --- | --- |
| 10,000 | 0.3 ms / iteration | 1.6 ms / iteration |
| 100,000 | 1 ms / iteration | 112 ms / iteration |
| 1,000,000 | 9.5 ms / iteration | — |

## Building and testing

```
mvn -pl modules/ForceAtlasGPU clean package
```

The tests run the kernels on the machine's GPU, and compare the exact mode against a CPU reference
implementation. They are skipped on machines without an OpenCL GPU.
