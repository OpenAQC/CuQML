# CuQML

**CuQML is a GPU-accelerated quantum simulation engine for CUDA-Q, supporting batched execution
and PyTorch autograd for quantum machine learning**. Circuits stay ordinary
CUDA-Q kernels; cuqml adds the two things CUDA-Q does not give a torch model — a batch
axis over data samples, and gradients that flow into a torch tensor.

```python
import cuqml
import cudaq, torch

cudaq.set_target("cuqml")

@cudaq.kernel
def ansatz(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(4):
        h(q[i])
        ry(theta[i], q[i])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])

hamiltonian = cudaq.spin.z(0) * cudaq.spin.z(1) + cudaq.spin.x(2)   # any CUDA-Q spin operator
params = torch.randn(64, 4, device="cuda", requires_grad=True)

# expectation values -> a scalar loss
cuqml.observe_batch(ansatz, hamiltonian, params).sum().backward()

# or the state itself -> a classical layer
model = torch.nn.Linear(32, 1).cuda()                # 16 amplitudes, as real and imaginary parts
psi = cuqml.get_state_batch(ansatz, params)          # (64, 16) complex, differentiable
model(torch.view_as_real(psi).flatten(1)).sum().backward()

# or measurement outcomes, one state per row
out = cuqml.sample_batch(ansatz, params.detach())    # (64, 1000) int64 bitstrings, no gradient
```

`params.grad` is filled by **one adjoint sweep for the whole batch**, not by
`2 * n_params * batch` circuit evaluations.

## What cuqml adds

A batch axis over data samples, gradients that arrive as torch tensors, measurement outcomes
and a differentiable state for a whole batch, and the kernel as an `nn.Module` — around a
CUDA-Q kernel that stays unchanged. The table, row by row, is in
[`docs/api.md`](docs/api.md#what-cuqml-adds).

## The whole public surface

`observe_batch`, `get_state_batch`, `sample_batch` and `TorchLayer`: that is all
`import cuqml` brings. Their arguments, what they return and what they refuse are in
[`docs/api.md`](docs/api.md), beside CUDA-Q's own calls on the `cuqml` and `cuqml-tensornet`
targets.

### `observe_batch`

Expectation values of a spin operator, one per row, as a tensor that is differentiable in the
kernel's arguments. The gradient arrives as an ordinary tensor, so the optimiser is torch's
own and the whole batch trains from one sweep:

```python
params = torch.randn(32, 4, device="cuda", requires_grad=True)
opt = torch.optim.Adam([params], lr=0.1)

for _ in range(30):
    loss = cuqml.observe_batch(ansatz, hamiltonian, params).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

Its arguments, `shots_count`, `diff_method` and what it refuses:
[`docs/api.md` › `observe_batch`](docs/api.md#observe_batch).

### `get_state_batch`

The circuit's state on the GPU, one per row and differentiable, so a loss or a classical layer
reads it with no host round-trip:

```python
psi = cuqml.get_state_batch(ansatz, params)          # (32, 16) complex, one state per row
amps = psi.amplitudes(["0000", "1111"])              # (32, 2) complex, still differentiable
amps.abs().pow(2).sum().backward()                   # gradients reach params
```

`psi` is a tensor itself, so a loss on the whole state, such as `psi.abs() ** 2`, takes its
gradient the same way. On `cuqml-tensornet` it is a state whose amplitudes are contracted when
they are asked for: [`docs/api.md` › `get_state_batch`](docs/api.md#get_state_batch).

### `sample_batch`

Measurement outcomes, `shots_count` of them per row, as an int64 tensor with no gradient:
[`docs/api.md` › `sample_batch`](docs/api.md#sample_batch).

### Result accessors

`most_probable`, `count`, `expectation` and `get_marginal_counts` on a `sample_batch` result,
and `amplitude`, `amplitudes` and `to_numpy` on a `get_state_batch` one (`to_numpy` on `cuqml`
only), each answering per row: [`docs/api.md` › Result accessors](docs/api.md#result-accessors).

### `TorchLayer`

The same engine as an `nn.Module`, for building a hybrid model:

```python
# block is an ordinary CUDA-Q kernel whose theta is 4 data angles then 2x4 weights
model = torch.nn.Sequential(
    torch.nn.Linear(8, 4),
    cuqml.TorchLayer(block, (2, 4), [cudaq.spin.z(i) for i in range(4)]),
    torch.nn.Linear(4, 2),
).cuda()

model(x).sum().backward()      # reaches both Linears and the layer's own weights
```

Its arguments, its three kinds of output and what it refuses:
[`docs/api.md` › `TorchLayer`](docs/api.md#torchlayer).

### What comes from CUDA-Q unchanged

On `cuqml`, `cudaq.observe`, `sample`, `get_state` and `run` keep working and return CUDA-Q's
own types; on `cuqml-tensornet`, `observe` and `sample` do. State initialisation and noise are
refused on both:
[`docs/api.md`](docs/api.md#cuda-qs-own-calls-on-the-cuqml-targets).

## The tensor-network target

`cudaq.set_target("cuqml-tensornet")`, for circuits too wide for a state vector:
[`docs/api.md` › The tensor-network target](docs/api.md#the-tensor-network-target).

## Install

### With this repository's Docker image

```bash
docker build -t cuqml .
docker run --rm -it --gpus all -v "$PWD":/work -w /work cuqml   # the entrypoint is bash -l
pip install -e .
python verify/build_backend.py   # registers cuqml and cuqml-tensornet with CUDA-Q
```

The host needs an R580 or newer driver, which CUDA 13.0 requires; on an older one CUDA says
so by name. The image removes the CUDA forward-compatibility driver its base image ships,
so the host's own driver is always the one loaded.

### Without Docker

On a machine with CUDA-Q and a CUDA GPU:

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.12.0+cu130
pip install cuda-cccl==1.1.1 nvidia-cutlass==4.2.0.0 nvidia-cuda-nvcc==13.0.88 \
            nvidia-nvvm==13.0.88 nvidia-cuda-crt==13.0.88
apt-get install g++ ninja-build
pip install -e .
python verify/build_backend.py
```

Those are the versions everything here was verified on, alongside CUDA-Q 0.16.0 (cu13),
g++ 13.3 and ninja 1.11. `nvidia-cuda-nvcc` has to be asked for and pinned: torch's cu130
wheels carry the CUDA runtime and nvrtc but no compiler, and the newest nvcc (13.3.x) is
rejected by the 13.0.x toolkit headers torch pins. Its compiler parts, `nvidia-nvvm` and
`nvidia-cuda-crt`, are pinned to the same release: nvcc requires them with no version, and
the newest nvvm emits PTX the 13.0 ptxas rejects.

### In a CUDA container of your own

CUDA-Q comes from pip as well. On
`nvcr.io/nvidia/cuda:13.0.3-devel-ubuntu24.04` this builds, and every script of
[the verification set](docs/procedure.md#a4-the-scripts) passes:

```bash
apt-get update && apt-get install -y python3 python3-dev python3-pip g++ ninja-build
pip install --break-system-packages \
    --index-url https://download.pytorch.org/whl/cu130 torch==2.12.0+cu130
pip install --break-system-packages cudaq nvidia-cutlass==4.2.0.0
pip install --break-system-packages -e .
python3 verify/build_backend.py
```

The targets are then reached exactly as from CUDA-Q's own image. A `-devel` image already
carries nvcc and the CCCL headers at its own CUDA version, so only CUTLASS's CuTe headers
come from pip: the nvcc and CCCL pins above are for a runtime-only CUDA, which a `-devel`
image is not. `python3-dev` is there because the kernels and the plugins both compile
against Python's headers. If every CUDA call then fails with error 804, on a GPU without
forward compatibility, the image's forward-compatibility driver is newer than the host's:
`apt-get purge cuda-compat-13-0`, as this repo's image does.

### What the build needs, and what it does

**No environment variables.** The kernels are JIT-compiled at first use, and the build
finds its own toolchain — the CUDA root that holds `nvcc`, the CCCL and CuTe headers, the
`libcudart` the linker wants, and a job count that fits the host's memory. If something is
genuinely missing, it says which.

`verify/build_backend.py` builds the NVQIR plugins, one per method and precision, and
installs them with their target files into CUDA-Q's own tree, wherever CUDA-Q was installed:
until it has run, neither target can be selected. The plugins compile against the NVQIR
headers of the CUDA-Q they load into. Its container image ships them; its pip wheel, from
0.16 on, does not, so the headers the plugins reach are fetched from CUDA-Q's source on
GitHub, at the exact commit the installed CUDA-Q names, once, into `build/`. That needs
network access the first time, and without it the build says which URL it could not reach.

## Benchmarks

Seven sweeps measure where cuqml is faster than CUDA-Q's own simulators, and in one sweep than
cuTensorNet itself, and where it is not.
The summary, every table and how to read them are in
[`benchmarks/README.md`](benchmarks/README.md).

## How it works

A kernel is captured into a parameterised program, once for each value of its fixed arguments
and of the Python variables it reads, and compiled into a short list of fused GPU operations.
They run on a `(batch, 2**n)` state in which the batch is a tensor dimension,
not a loop, and one adjoint sweep returns every parameter's gradient for every row. On
`cuqml-tensornet` the calls are answered by contracting a tensor network, with no state held.

Each step, in plain words and with schematics, then under the hood for readers who write GPU
code: [`docs/how-it-works.md`](docs/how-it-works.md).

## Layout

```
CuQML/
├── cuqml/
│   ├── __init__.py        # observe_batch, get_state_batch, sample_batch, TorchLayer
│   ├── _torch.py          # capture, parameter mapping, the four symbols
│   ├── _ir.py             # a kernel's angle arithmetic, lifted from CUDA-Q's IR into torch
│   ├── _bridge.py         # Python side of the NVQIR targets
│   ├── core/              # circuit, compiler, adjoint gradient, state, the tensor network
│   └── cute/              # the kernels and the NVQIR plugin: ops.py, csrc/*.cu, nvqir_cuqml.cpp
├── benchmarks/            # the seven sweeps — see its own README
├── docs/                  # api, how it works, known limits, development, procedure and
│                          #   status, beside cuqml-beside-cudaq.md, one run's record, and
│                          #   src/ that makes it
├── skills/                # cuqml-guide: the skill for coding agents, and its evals
└── verify/                # the checks, the two target files and the target build
```

## Where to read more

| You want to | Read |
|---|---|
| use cuqml in your own code | [`skills/cuqml-guide/SKILL.md`](skills/cuqml-guide/SKILL.md) to set up and start |
| look up a call: what it takes, what it returns, what it refuses | [`docs/api.md`](docs/api.md) |
| know what cuqml does not do | [`docs/known-limits.md`](docs/known-limits.md) |
| understand how the engine works | [`docs/how-it-works.md`](docs/how-it-works.md) |
| see the benchmarks | [`benchmarks/README.md`](benchmarks/README.md) |
| see each call run beside CUDA-Q's | [`docs/cuqml-beside-cudaq.md`](docs/cuqml-beside-cudaq.md), generated from one run |
| change cuqml | [`CLAUDE.md`](CLAUDE.md)/[`AGENTS.md`](AGENTS.md), the rules (one text under two names), then [`docs/development.md`](docs/development.md) |
| verify a change or run a benchmark | [`docs/procedure.md`](docs/procedure.md) |
| know the current state before starting | [`docs/status.md`](docs/status.md) |

---

**Disclaimer:** This repository is community-driven and is not an official NVIDIA product.
