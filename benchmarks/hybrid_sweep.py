"""A hybrid model's training step: `cuqml.TorchLayer` against a hand-written CUDA-Q layer.

The workload is one training step of `Linear -> circuit -> Linear`: forward, loss, and a
backward that has to reach *both* Linears. That last requirement is what the sweep is
about. A circuit in the middle of a torch model must return a gradient with respect to its
*inputs*, not only its weights, or nothing in front of it can train — and inputs are just
more circuit parameters, so a backend without an adjoint sweep pays parameter shift on
every one of them.

    cuqml        one adjoint sweep for the whole batch and every observable, into
                `params.grad`, through `cuqml.TorchLayer` inside `nn.Sequential`
    nvidia      the layer a user writes today: `cudaq.observe` forward, parameter-shift
                backward over inputs and weights alike — `2 * n_params` circuit
                evaluations per row
    pennylane   `qml.qnn.TorchLayer`, the same circuit and observables, on every
                configuration this machine can build: `lightning.gpu` with
                `diff_method="adjoint"`, which is the algorithm cuqml runs on the hardware
                cuqml runs it on, and `default.qubit` with backprop, which is a different
                algorithm but the only one of the two that broadcasts the batch — and, while
                the state is small, much the faster of them. Reporting one and not the other
                would pick a winner before measuring.

PennyLane is not a dependency of this repo and nothing outside this file and the benchmark
README refers to it. Install it only to run this sweep:

    pip install pennylane==0.45.1 pennylane-lightning-gpu==0.45.0

Without it the column reports `-` and the sweep still measures cuqml against CUDA-Q.

    python3 benchmarks/hybrid_sweep.py --ns 6,10,14,18 --batch 32 --iters 3
    python3 benchmarks/hybrid_sweep.py --n 10 --batches 1,2,4,8,16,32 --iters 3
"""
from __future__ import annotations

import math
import os

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits

#: The third curve's colour lives here, not in _bench.py: the shared module names no
#: framework but the two this repo is about.
PENNYLANE = "#D98A2B"


def _loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """A varied cotangent per row, so a backward that mixes rows cannot cancel out."""
    return ((out - target) ** 2).mean()


def _step(model, x, target) -> None:
    model.zero_grad(set_to_none=True)
    _loss(model(x), target).backward()


def _model(quantum, n: int, weights: dict, device: str,
           dtype: torch.dtype) -> torch.nn.Module:
    """`Linear -> quantum -> Linear`, with the classical halves pinned to one draw.

    All three backends are seeded identically or the agreement check below compares three
    different models and means nothing. The whole model moves to ``dtype``, as a user's
    ``model.double()`` would move it.
    """
    front, back = torch.nn.Linear(n, n), torch.nn.Linear(n, 1)
    with torch.no_grad():
        front.weight.copy_(weights["fw"]); front.bias.copy_(weights["fb"])
        back.weight.copy_(weights["bw"]); back.bias.copy_(weights["bb"])
    return torch.nn.Sequential(front, quantum, back).to(device=device, dtype=dtype)


def _grads(model) -> np.ndarray:
    """The first Linear's gradient and the quantum weights', as one vector.

    The first Linear's half is the point: it exists only if the chain rule crossed the
    circuit.
    """
    return np.concatenate([
        model[0].weight.grad.detach().cpu().numpy().reshape(-1),
        model[0].bias.grad.detach().cpu().numpy().reshape(-1),
        model[1].weights.grad.detach().cpu().numpy().reshape(-1),
    ])


def _layer_output(model, x) -> np.ndarray:
    """The circuit's own `(batch, n_obs)` output, before the second Linear folds it."""
    with torch.no_grad():
        return model[1](model[0](x)).detach().cpu().numpy()


# ------------------------------------------------------------- the CUDA-Q baseline --

def _observe_rows(kernel, observables, theta: torch.Tensor) -> torch.Tensor:
    """`<O_j>` for every row of `theta`.

    One `observe` call per row carrying the whole operator list, so the state is prepared
    once per row rather than once per observable; a baseline charged per observable would
    be a strawman.
    """
    values = [[r.expectation() for r in cudaq.observe(kernel, observables, row)]
              for row in theta.detach().cpu().tolist()]
    return torch.tensor(values, dtype=theta.dtype, device=theta.device)


class _ParameterShift(torch.autograd.Function):
    """The gradient a CUDA-Q user assembles by hand, since `observe` returns a plain float.

    Parameter shift over *every* slot, weights and inputs alike: `2 * n_params` full
    circuit evaluations per row, against one adjoint sweep for the whole batch.
    """

    @staticmethod
    def forward(ctx, theta, kernel, observables):
        ctx.save_for_backward(theta)
        ctx.kernel, ctx.observables = kernel, observables
        return _observe_rows(kernel, observables, theta)

    @staticmethod
    def backward(ctx, grad_out):
        (theta,) = ctx.saved_tensors
        grad = torch.zeros_like(theta)
        shift = torch.zeros_like(theta)
        for k in range(theta.shape[1]):
            shift.zero_()
            shift[:, k] = math.pi / 2
            plus = _observe_rows(ctx.kernel, ctx.observables, theta + shift)
            minus = _observe_rows(ctx.kernel, ctx.observables, theta - shift)
            grad[:, k] = (0.5 * (plus - minus) * grad_out).sum(dim=1)
        return grad, None, None


class CudaqLayer(torch.nn.Module):
    """`cuqml.TorchLayer`'s shape, built out of what CUDA-Q gives a torch model today."""

    def __init__(self, kernel, observables, w0: torch.Tensor):
        super().__init__()
        self.kernel, self.observables = kernel, observables
        self.weights = torch.nn.Parameter(w0.clone())

    def forward(self, x):
        theta = torch.cat(
            [x, self.weights.reshape(1, -1).expand(x.shape[0], -1)], dim=1)
        return _ParameterShift.apply(theta, self.kernel, self.observables)


# ----------------------------------------------------------- the PennyLane baseline --

#: Both are measured, and neither is the obvious choice. `lightning.gpu` runs the same
#: algorithm on the same hardware cuqml does, so it is the algorithm-for-algorithm reading —
#: but `qml.qnn.TorchLayer` executes it one sample at a time, and `default.qubit` broadcasts
#: the batch through torch instead, which while the state is small makes the *different*
#: algorithm the much faster one. Reporting only the first would flatter cuqml; only the
#: second would hide the like-for-like comparison. So both.
_PL_CONFIGS = (("lightning.gpu", "adjoint"), ("default.qubit", "backprop"))

#: Every row carries every column, a refused cell too, so the table still prints.
COLUMNS = ("n", "batch", "params", "cudaq::cuqml ms", "cudaq::nvidia ms",
           *(f"{name} ms" for name, _diff in _PL_CONFIGS), "vs cudaq::nvidia",
           "vs pennylane", "cudaq::cuqml |d|", "pl |d|", "spread")


def _backprop_fits(n: int, batch: int, n_ops: int) -> bool:
    """Whether a backprop tape over this cell fits in host memory.

    `default.qubit` differentiates by keeping every intermediate: `n_ops` copies of a
    `(batch, 2**n)` complex128 state, on the host, since that model is driven with CPU
    tensors. The engine's own rule applies here too — a workload that lands just under
    capacity thrashes for minutes instead of raising — so it is declined up front and the
    cell says so rather than stalling the sweep.
    """
    need = n_ops * batch * (1 << n) * 16
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return need < 0.5 * free


def _pennylane_layers(n: int, reps: int, w0: torch.Tensor) -> list:
    """`[(label, layer), ...]` for every configuration this machine can build."""
    try:
        import pennylane as qml
    except ImportError:
        return []

    built = []
    for name, diff in _PL_CONFIGS:
        try:
            device = qml.device(name, wires=n)
        except Exception:  # noqa: BLE001 -- the plugin is simply not installed
            continue

        @qml.qnode(device, interface="torch", diff_method=diff)
        def circuit(inputs, weights):
            # `weight_shapes` binds every argument but `inputs`, so the signature must
            # carry nothing else -- reps and n close over the enclosing scope instead.
            for w in range(n):
                qml.RY(inputs[..., w], wires=w)
            for r in range(reps):
                for w in range(n - 1):
                    qml.CNOT(wires=[w, w + 1])
                for w in range(n):
                    qml.RY(weights[r, w], wires=w)
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]

        layer = qml.qnn.TorchLayer(circuit, {"weights": (reps, n)})
        with torch.no_grad():
            layer.weights.copy_(w0)
        built.append((f"{name}, {diff}", layer))
    return built


# ------------------------------------------------------------------------- the sweep --

def main() -> int:
    args = _bench.parse(__doc__, ns=[6, 10, 14, 18], n=10, batches=None, batch=32, reps=2,
                        precision="fp32")
    tol = _bench.TOL[args.precision]
    sweep_batches = args.batches is not None
    cells = _bench.cells(args)
    _bench.header("One training step of Linear -> circuit -> Linear, where the gradient "
                  "has to reach the Linear in front of the circuit",
                  against="cudaq::nvidia and PennyLane", precision=args.precision)

    gen = torch.Generator().manual_seed(0)
    rows, points, labels = [], [], set()
    for n, batch in cells:
        _bench.progress(f"  n={n} batch={batch} ...")
        kernel, n_inputs, weight_shape = _circuits.hybrid(n, args.reps)
        observables = [cudaq.spin.z(i) for i in range(n)]
        n_params = n_inputs + weight_shape[0] * weight_shape[1]

        row = dict.fromkeys(COLUMNS, "-") | {"n": n, "batch": batch, "params": n_params}
        if not _bench.fits_in_vram(n, batch, args.dtype.itemsize):
            rows.append(row | {"cudaq::cuqml ms": ">VRAM"})
            continue

        w0 = torch.rand(weight_shape, generator=gen) * (2 * math.pi)
        weights = {"fw": torch.randn(n, n, generator=gen) * 0.3,
                   "fb": torch.randn(n, generator=gen) * 0.3,
                   "bw": torch.randn(1, n, generator=gen) * 0.3,
                   "bb": torch.randn(1, generator=gen) * 0.3}
        x = (torch.rand(batch, n, generator=gen) * 2.0 - 1.0).to(args.dtype)
        target = torch.rand(batch, 1, generator=gen).to(args.dtype)
        x_gpu, t_gpu = x.cuda(), target.cuda()
        one_x, one_t = x_gpu[:1], t_gpu[:1]

        # --- cuqml: one adjoint sweep for the batch and every observable at once
        cudaq.set_target("cuqml", option=args.precision)
        layer = cuqml.TorchLayer(kernel, weight_shape, observables,
                                init=lambda w, w0=w0: w.copy_(w0))
        m_cuqml = _model(layer, n, weights, "cuda", args.dtype)
        ours = _bench.timed(lambda: _step(m_cuqml, x_gpu, t_gpu), args.iters)
        out_cuqml = _layer_output(m_cuqml, x_gpu)
        _step(m_cuqml, x_gpu, t_gpu)
        g_cuqml = _grads(m_cuqml)

        # --- cudaq::nvidia: the hand-written layer. Timed at one row and multiplied by
        # the batch -- parameter shift makes each row independent, exactly as
        # `_bench.cudaq_gradient_ms` argues, and running all B would dominate the sweep.
        cudaq.set_target("nvidia", option=args.precision)
        m_nv = _model(CudaqLayer(kernel, observables, w0), n, weights, "cuda", args.dtype)
        per_row = _bench.timed(lambda: _step(m_nv, one_x, one_t), args.iters)
        ref_ms = _bench.median(per_row) * batch
        out_nv = _layer_output(m_nv, x_gpu)
        _step(m_nv, x_gpu, t_gpu)
        g_nv = _grads(m_nv)

        # --- PennyLane: CPU tensors around it, so the classical halves and the transfer
        # are host-side; the simulation still runs wherever the device puts it.
        pl_ms: dict[str, float] = {}
        pl_declined: dict[str, str] = {}
        pl_err = None
        n_ops = n + args.reps * n + args.reps * (n - 1)
        for label, pl_layer in _pennylane_layers(n, args.reps, w0):
            if "backprop" in label and not _backprop_fits(n, batch, n_ops):
                pl_declined[label] = ">RAM"
                _bench.progress(f"    {label}: tape needs "
                                f"{n_ops * batch * (1 << n) * 16 / 1e9:.1f} GB, declined")
                continue
            try:
                m_pl = _model(pl_layer, n, weights, "cpu", args.dtype)
                pl_ms[label] = _bench.median(
                    _bench.timed(lambda m=m_pl: _step(m, x, target), args.iters))
                out_pl = _layer_output(m_pl, x)
                _step(m_pl, x, target)
                err_pl = max(float(np.abs(out_pl - out_nv).max()),
                             float(np.abs(_grads(m_pl) - g_nv).max()))
                pl_err = err_pl if pl_err is None else max(pl_err, err_pl)
                labels.add(label)
            except Exception as e:  # noqa: BLE001 -- one config failing is a cell, not a run
                pl_declined[label] = "failed"
                _bench.progress(f"    {label}: {type(e).__name__}: {str(e)[:70]}")

        # The worst of the layer's outputs and of the whole batch's gradient, both against
        # CUDA-Q's exact parameter shift. Every row has its own target, so a backward that
        # mixed rows up could not cancel out of the gradient this compares.
        err = max(float(np.abs(out_cuqml - out_nv).max()),
                  float(np.abs(g_cuqml - g_nv).max()))
        t = _bench.median(ours)
        points.append((batch if sweep_batches else n, t, ref_ms, pl_ms))
        best_pl = min(pl_ms.values()) if pl_ms else None
        row.update({"cudaq::cuqml ms": f"{t:.2f}", "cudaq::nvidia ms": f"{ref_ms:.2f}"})
        for name, diff in _PL_CONFIGS:
            key = f"{name}, {diff}"
            ms = pl_ms.get(key)
            row[f"{name} ms"] = (f"{ms:.2f}" if ms is not None
                                 else pl_declined.get(key, "-"))
        row.update({
            "vs cudaq::nvidia": _bench.ratio(ref_ms, t, err < tol),
            "vs pennylane": ("-" if best_pl is None
                             else _bench.ratio(best_pl, t, pl_err < tol)),
            "cudaq::cuqml |d|": f"{err:.1e}",
            "pl |d|": "-" if pl_err is None else f"{pl_err:.1e}",
            "spread": _bench.spread(ours)})
        rows.append(row)

    _bench.report(rows, args.csv)
    if args.png and points:
        series = [("cudaq::cuqml — TorchLayer, one adjoint sweep", [p[1] for p in points]),
                  ("cudaq::nvidia — parameter shift by hand", [p[2] for p in points])]
        # Colour is the backend and dash the variant, as everywhere else here: both
        # PennyLane curves share a colour so the chart still reads as three backends.
        styles = [(_bench.CUQML, "-"), (_bench.NVIDIA, "-"),
                  (PENNYLANE, "-"), (PENNYLANE, "--")]
        note = None
        for name, diff in _PL_CONFIGS:
            label = f"{name}, {diff}"
            if label in labels:
                series.append((f"PennyLane — {label}",
                               [p[3].get(label) for p in points]))
        if len(series) > 2:
            note = ("PennyLane's classical layers and host transfer run on the CPU. "
                    "lightning.gpu is the algorithm cuqml runs; default.qubit is a "
                    "different one, and the only of the two that broadcasts the batch.")
        x_axis, held = _bench.axis(args)
        _bench.figure(
            args.png, [p[0] for p in points], series,
            title="Hybrid model — one training step",
            subtitle=("wall time for forward, loss and a backward that reaches the "
                      "Linear in front of the circuit" + held),
            styles=styles, note=note, **x_axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
