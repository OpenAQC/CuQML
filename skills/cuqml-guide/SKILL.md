---
name: "cuqml-guide"
title: "CuQML Guide"
description: 'Use when writing, porting, reviewing or debugging Python that imports cuqml or selects the CUDA-Q target "cuqml" or "cuqml-tensornet" - a CUDA-Q kernel that has to run over a batch of inputs, return gradients as torch tensors, train as a torch layer, or give a differentiable state on the GPU.'
version: "1.0.0"
tags: [cuqml, cuda-quantum, quantum-machine-learning, pytorch, batching, gradients]
tools: [Read, Glob, Grep]
compatibility: "Python 3.10+, CUDA-Q 0.16, PyTorch 2.0+"
metadata:
    short-description: "Write batched, differentiable CUDA-Q code with cuqml"
    tags:
        - cuqml
        - cuda-quantum
        - quantum-machine-learning
        - pytorch
    languages:
        - python
    domain: "quantum"
---

# CuQML Guide

cuqml is a CUDA-Q backend: `@cudaq.kernel` kernels, operators, targets and seeding stay
CUDA-Q's. `README.md` is the reference.

## Set up

cuqml needs a CUDA GPU and CUDA-Q. From a checkout of the repository, with Docker:

```bash
docker build -t cuqml .
docker run --rm -it --gpus all -v "$PWD":/work -w /work cuqml   # the entrypoint is bash -l
pip install -e .
python verify/build_backend.py   # registers cuqml and cuqml-tensornet with CUDA-Q
```

Without Docker, and for the versions everything was verified on, follow `README.md` ›
*Install*. Until `verify/build_backend.py` has run, neither target can be selected. Then check
that the kernels build and run on this machine:

```bash
python verify/build_check.py
```

The kernels are compiled at first use, so a first call is slow; that check gets it out of the
way.

## A correct script

```python
import cuqml                     # FIRST. With cudaq first, the first torch optimiser raises ImportError
import cudaq
import torch

cudaq.set_target("cuqml")        # state vector, float32

@cudaq.kernel
def circuit(data: list[float], weights: list[float]):   # only list[float] and float vary, only as gate angles;
                                                        # int, bool etc.: fixed
    q = cudaq.qvector(4)
    for i in range(4):
        ry(data[i], q[i])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])   # still the gate when an argument is named x
    # computed angle (an index is not one): any loop CUDA-Q can count, no called kernel;
    # captured bool, int or float: read at every call; list or array: refused
    for i in range(4):
        ry(weights[i] * data[3 - i], q[i])

h = cudaq.spin.z(0) * cudaq.spin.z(1) + 0.5 * cudaq.spin.x(2)
data = torch.rand(32, 4, device="cuda")                     # CUDA, the target's dtype
weights = torch.rand(4, device="cuda", requires_grad=True)  # no batch axis: shared by every row
energy = cuqml.observe_batch(circuit, h, data, weights)     # (32,), terms already summed
energy.sum().backward()                                     # weights.grad is (4,)
```

## What comes back

| call | result (no batch axis when no argument has one) |
|---|---|
| `observe_batch(kernel, h, *args)` | `(batch,)` |
| `get_state_batch(kernel, *args)` | `psi.amplitude("0101")` is `(batch,)` and `psi.amplitudes([...])` `(batch, k)`: `cudaq.get_state(kernel, row).amplitude("0101")`'s key, one character per qubit, qubit 0 first. On `cuqml` alone, `psi` is also the `(batch, 2**n)` complex tensor |
| `sample_batch(kernel, *args, shots_count=n)` | `(batch, n)` int64. `format(int(v), f"0{k}b")` is `cudaq.sample`'s key for the `k` measured qubits. `out.most_probable()` lists `batch` keys, `out.count(key)` is `(batch,)` (one vector: str, int); `out.get_marginal_counts([...])` answers per row |
| `TorchLayer(kernel, weight_shape, [obs, ...])` | a module mapping `(*, n_inputs)` to `(*, n_obs)`. Its kernel takes ONE `list[float]`, laid out `[inputs..., weights...]`, beside fixed arguments in `args=(2,)`; a layer per depth |

Use each as returned: no reshape, no sum over terms. Keys list the measured qubits by ascending
index; `explicit_measurements=True`, here and in `cudaq.sample`, gives `mz` order.
`torch.no_grad()` works as in torch; sampling takes `.detach()`.

## Which target

`cuqml-tensornet` for: a circuit too wide for a state vector; a second derivative
(`torch.autograd.grad` twice, `create_graph=True`); a rotation or `u3` under five or more
controls, whose angle is an argument. `cuqml` for everything else, and for the whole state.
Both targets take `option="fp32"` (the default) or `"fp64"`, on every `cudaq.set_target`: a
tensor of the other dtype is refused, never cast, and an unknown option aborts the process, so
do not wrap it in `try`. Use fp64 for tiny amplitudes, checked relative to their size.

## Refused, and what to write instead

| wanted | write |
|---|---|
| a tensor for an `int` (depth, width) or other fixed argument | one plain value in the kernel's order: `observe_batch(ansatz, h, 2, theta)` |
| several observables from one call | `TorchLayer(..., [obs, ...])`, or one `observe_batch` per operator |
| a kernel of two lists as a layer | an `nn.Module` holding `w` as an `nn.Parameter`, returning `observe_batch(kernel, h, x, self.w).unsqueeze(-1)` |
| a gate conditioned on a measurement | the gate controlled on that qubit instead, exact while that qubit is later read in Z alone; `cudaq.run` on `cuqml` gives shots only |
| a state loaded from amplitudes | gates: compute the preparation angles in torch, pass them per row |
| noise | a Pauli channel as rows: `rx`, `rz` after each gate, angle 0 or pi per row, each row weighted by its pattern's probability. Reference: CUDA-Q's `density-matrix-cpu`, a two-qubit channel (`cudaq.Depolarization2`) after two-qubit gates |
| host or NumPy data | `torch.from_numpy(a).to("cuda")`, cast to the target's dtype |

## Checking a result

Take the reference last, under `cudaq.set_target("qpp-cpu")` or, when too wide, CUDA-Q's own
`"tensornet"`. `cudaq.observe`, `cudaq.sample` or `cudaq.get_state` on a cuqml target run
cuqml's own engine and check nothing. Assert 1e-4 at fp32 and 1e-10 at fp64, times
`sum(abs(t.evaluate_coefficient()) for t in cudaq.SpinOperator(h))`; sampled counts agree only
within a few sigma.

When timing, discard the first three calls at every batch size and call
`torch.cuda.synchronize()` around the timed region.

## Where to read more

Paths are from the repository's root.

- `docs/api.md`: every call in full: what it takes, what it returns, what it refuses.
- `README.md`: installing.
- `docs/how-it-works.md`: how it works inside.
- `benchmarks/README.md`: the measurements.
- `docs/known-limits.md`: what cuqml does not do.
- `docs/cuqml-beside-cudaq.md`: each call run beside the CUDA-Q call it sits next to, with the
  messages you will meet.
- `docs/development.md`: for changing cuqml itself, not for using it.
