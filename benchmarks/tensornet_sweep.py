"""Tensor network: `cuqml-tensornet` against CUDA-Q's `tensornet`, at widths no state vector holds.

Both targets contract the circuit exactly, at the same precision, so their values agree and
what differs is what each is asked to do in one call:

    cuqml-tensornet   one observe_batch for every row of the batch, and every parameter's
                      gradient in every row from one backward pass through the contractions
    tensornet         one cudaq.observe per row, and the gradient by
                      cudaq.gradients.ParameterShift: 2 * n_params + 1 of them per row

Two scenarios:

    hea    RY/RZ layers and a CNOT chain, `--reps` deep, against Z0 Z1 + 0.5 X(n/2): two
           terms, one at the chain's start and one whose light cone reaches back over half
           of it.
    qaoa   the ring cost/mixer circuit at p = `--reps`, against the ring's Ising
           Hamiltonian: 2n terms, and CUDA-Q's time grows with them -- which is why its
           widths stop sooner.

Every cell is compared as well as timed: every row's <H> against tensornet's, and row 0's
whole gradient against its ParameterShift, with MISMATCH printed in place of a speedup when
either disagrees. tensornet's forward is timed at one row and its gradient run once, each
multiplied by the batch: it has no batch axis, so B rows genuinely are B calls. cuqml's
first call -- capturing the kernel and planning its contractions, once per kernel and
observable -- is a column of its own, since a median taken after warm-up leaves it out; so
is its second, which records the call as CUDA graphs for every later one to replay. The
gradient's first call records its own graph in the same way, inside the warm-up. Every
cell's cuqml-tensornet side runs first and every cell's tensornet side after it, each with
the GPU to itself: tensornet's simulator keeps a scratch pool of about half the GPU's memory
from its first call until the process ends. So cuqml's first call is the first the kernel
meets on either target.

With `--shots N` the sweep times drawing N shots of every measured qubit instead: one
sample_batch for the whole batch against one cudaq.sample per row. Shots cannot be compared
draw for draw, so every row's samples are checked against tensornet's exact expectations of
the same circuit -- each end and the middle of the chain, and their neighbours' correlations
-- by an exact binomial test: a moment near +-1 is far from normal at a hundred shots. The
smallest p-value, times the number of moments the cell tests, is the chance any of them sits
that far out by luck, and under 0.001 the cell prints MISMATCH. tensornet's sampler grows
steeply with width, so where one of its calls takes longer than two seconds it is timed
once, after one warm-up call, and the table says which.

    python3 benchmarks/tensornet_sweep.py --scenarios hea --ns 20,40,60,80,100 --batch 32 --iters 3
    python3 benchmarks/tensornet_sweep.py --scenarios hea --n 60 --batches 1,4,16,64,256 --iters 3
    python3 benchmarks/tensornet_sweep.py --scenarios qaoa --ns 12,20,28,36 --batch 32 --iters 3
    python3 benchmarks/tensornet_sweep.py --scenarios hea --ns 20,30,40,50,60 --batch 32 \
        --shots 100 --iters 3
"""
from __future__ import annotations

import time

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits
from cuqml.core import network as tn

#: Agreement required between the two contractions, per unit of the observable's
#: coefficients: each side rounds at its own precision, in its own contraction order.
TOL = {"fp32": 1e-5, "fp64": 1e-10}

COLUMNS = ["scenario", "n", "batch", "params", "terms", "first call cuqml",
           "second call cuqml", "fwd cuqml", "fwd tensornet", "fwd speedup",
           "grad cuqml", "grad tensornet", "grad speedup", "max |dE|", "max |dg|", "spread"]
SAMPLE_COLUMNS = ["scenario", "n", "batch", "shots", "first call cuqml", "sample cuqml",
                  "sample tensornet", "tensornet timed", "speedup", "min p", "spread"]

#: The chance, over every moment a cell tests, that one sits as far from its exact value as
#: the worst did; below this the shots disagree with the circuit, not with luck.
P_BAR = 1e-3

#: name -> (circuit, observable, what the figure is called).
SCENARIOS = {
    "hea": (_circuits.hea, _circuits.probe,
            "hardware-efficient ansatz, Z0 Z1 + 0.5 X(n/2)"),
    "qaoa": (_circuits.qaoa, _circuits.ising, "QAOA ring, Ising Hamiltonian"),
}


def _expectation_ours(name, n, batch, args, gen) -> dict:
    """cuqml-tensornet's side of one cell of <H> and its gradient: its times and values."""
    circuit, observable, _title = SCENARIOS[name]
    kernel, n_params = circuit(n, args.reps)
    h = observable(n)
    x = torch.rand(batch, n_params, generator=gen, dtype=torch.float64) * 2 - 1
    cell = dict(kernel=kernel, h=h, x=x, params=n_params)

    cudaq.set_target("cuqml-tensornet", option=args.precision)
    xs = x.to("cuda", args.dtype)
    observe = lambda p: cuqml.observe_batch(kernel, h, p)
    cell["e"], cell["first"] = _bench.first_call(lambda: observe(xs).cpu().numpy())
    if cell["first"] is None:
        return cell
    t = time.perf_counter()
    observe(xs)
    torch.cuda.synchronize()
    cell["second"] = (time.perf_counter() - t) * 1e3
    cell["fwd"] = _bench.median(_bench.timed(lambda: observe(xs), args.iters))
    # The timed calls replay a recording; its values are checked as the first call's are.
    cell["e_replayed"] = observe(xs).cpu().numpy()
    cell["grad_trials"], grad = _bench.timed_gradient(observe, xs, args.iters)
    cell["g0"] = grad[0].cpu().numpy()
    return cell


def _expectation_theirs(cell, args) -> None:
    """tensornet's side of the same cell: one row's forward timed, every row's <H>, and row
    0's gradient by ParameterShift, run once."""
    kernel, h, x = cell["kernel"], cell["h"], cell["x"]
    row0 = x[0].tolist()
    cudaq.set_target("tensornet", option=args.precision)
    cell["fwd_ref"] = _bench.median(_bench.timed(lambda: cudaq.observe(kernel, h, row0), 1))
    cell["e_ref"] = np.array([cudaq.observe(kernel, h, r).expectation() for r in x.tolist()])
    t = time.perf_counter()
    cell["g_ref"] = np.array(_bench.cudaq_gradient(kernel, h, row0))
    cell["grad_ref"] = (time.perf_counter() - t) * 1e3


def _expectation_row(name, n, batch, cell, args) -> tuple[dict, tuple | None]:
    """One cell of <H> and its gradient: the table row, and the figure's point."""
    row = dict.fromkeys(COLUMNS, "-")
    row.update(scenario=name, n=n, batch=batch, params=cell["params"],
               terms=len(list(cudaq.SpinOperator(cell["h"]))))
    if cell["first"] is None:
        row["first call cuqml"] = "refused: >VRAM"
        return row, None
    err_e = max(float(np.abs(cell["e"] - cell["e_ref"]).max()),
                float(np.abs(cell["e_replayed"] - cell["e_ref"]).max()))
    err_g = float(np.abs(cell["g0"] - cell["g_ref"]).max())
    bar = TOL[args.precision] * _circuits.scale(cell["h"])
    fwd_r, grad_r = cell["fwd_ref"] * batch, cell["grad_ref"] * batch
    fwd_ours, grad_t = cell["fwd"], _bench.median(cell["grad_trials"])
    row.update({"first call cuqml": f"{cell['first']:.0f}",
                "second call cuqml": f"{cell['second']:.0f}",
                "fwd cuqml": f"{fwd_ours:.2f}", "fwd tensornet": f"{fwd_r:.1f}",
                "fwd speedup": _bench.ratio(fwd_r, fwd_ours, err_e < bar),
                "grad cuqml": f"{grad_t:.2f}", "grad tensornet": f"{grad_r:.0f}",
                "grad speedup": _bench.ratio(grad_r, grad_t, err_g < bar, 0),
                "max |dE|": f"{err_e:.1e}", "max |dg|": f"{err_g:.1e}",
                "spread": _bench.spread(cell["grad_trials"])})
    return row, (fwd_ours, fwd_r, grad_t, grad_r)


def _binomial_p(minus: np.ndarray, shots: int, p_minus: np.ndarray) -> np.ndarray:
    """Two-sided exact binomial p-values: the chance of a count of -1 outcomes no likelier
    than ``minus`` among ``shots``, when each is -1 with probability ``p_minus``."""
    j = torch.arange(shots + 1, dtype=torch.float64)
    p = torch.as_tensor(p_minus, dtype=torch.float64).clamp(1e-300, 1 - 1e-16)[..., None]
    pmf = (torch.lgamma(torch.tensor(shots + 1.0)) - torch.lgamma(j + 1)
           - torch.lgamma(shots - j + 1) + j * torch.log(p)
           + (shots - j) * torch.log1p(-p)).exp()
    at = pmf.gather(-1, torch.as_tensor(minus, dtype=torch.long)[..., None])
    return (pmf * (pmf <= at * (1 + 1e-7))).sum(-1).clamp(max=1.0).numpy()


def _sample_ours(name, n, batch, args, gen) -> dict:
    """cuqml-tensornet's side of one cell of shots: its times and its draws."""
    circuit, _observable, _title = SCENARIOS[name]
    kernel, n_params = circuit(n, args.reps)
    x = torch.rand(batch, n_params, generator=gen, dtype=torch.float64) * 2 - 1
    cell = dict(kernel=kernel, x=x, n=n)
    cudaq.set_target("cuqml-tensornet", option=args.precision)
    xs = x.to("cuda", args.dtype)
    draw = lambda: cuqml.sample_batch(kernel, xs, shots_count=args.shots)
    out, cell["first"] = _bench.first_call(draw)
    if cell["first"] is None:
        return cell
    cell["trials"] = _bench.timed(draw, args.iters)
    cell["bits"] = ((out.cpu()[..., None] >> torch.arange(n - 1, -1, -1)) & 1).numpy()
    return cell


def _sample_theirs(cell, args) -> None:
    """tensornet's side of the same cell: the exact moments the shots are tested against,
    and one row's cudaq.sample timed."""
    kernel, x, n = cell["kernel"], cell["x"], cell["n"]
    # Each end and the middle of the chain, and each with its neighbour.
    cell["probed"] = [(0,), (n // 2,), (n - 1,), (0, 1), (n // 2, n // 2 + 1), (n - 2, n - 1)]
    cudaq.set_target("tensornet", option=args.precision)
    cell["exact"] = np.array([[cudaq.observe(kernel, np.prod([cudaq.spin.z(q) for q in qubits]),
                                             r).expectation() for qubits in cell["probed"]]
                              for r in x.tolist()])
    cell["ref"], cell["once"] = _bench.timed_or_once(
        lambda: cudaq.sample(kernel, x[0].tolist(), shots_count=args.shots), 1)


def _sample_row(name, n, batch, cell, args) -> tuple[dict, tuple | None]:
    """One cell of shots: the table row, and the figure's point."""
    row = dict.fromkeys(SAMPLE_COLUMNS, "-")
    row.update(scenario=name, n=n, batch=batch, shots=args.shots)
    if cell["first"] is None:
        row["first call cuqml"] = "refused: >VRAM"
        return row, None
    # A product of Z's reads -1 exactly when the bits under it have odd parity.
    minus = np.stack([cell["bits"][:, :, list(qubits)].sum(axis=-1) % 2
                      for qubits in cell["probed"]], axis=2).sum(axis=1)
    p = _binomial_p(minus, args.shots, (1 - cell["exact"]) / 2)
    least = min(1.0, float(p.min()) * p.size)
    mine, theirs = _bench.median(cell["trials"]), cell["ref"] * batch
    row.update({"first call cuqml": f"{cell['first']:.0f}", "sample cuqml": f"{mine:.1f}",
                "sample tensornet": f"{theirs:.0f}",
                "tensornet timed": "once" if cell["once"] else "median",
                "speedup": _bench.ratio(theirs, mine, least >= P_BAR),
                "min p": f"{least:.2g}", "spread": _bench.spread(cell["trials"])})
    return row, (mine, theirs)


def main() -> int:
    args = _bench.parse(__doc__, ns=[20, 40, 60], n=60, batches=None, batch=32, reps=1,
                        precision="fp32", scenarios=["hea", "qaoa"], shots=None)
    sweep_batches = args.batches is not None
    cells = _bench.cells(args)
    sampling = args.shots is not None
    _bench.header(f"{args.shots} shots of every measured qubit over a batch, by "
                  f"tensor-network contraction" if sampling
                  else "Expectation values and their gradients over a batch, by "
                       "tensor-network contraction",
                  against="cudaq::tensornet", precision=args.precision,
                  ours="cudaq::cuqml-tensornet")
    gen = torch.Generator().manual_seed(0)

    # Every cell's cuqml-tensornet side first, then every cell's tensornet side, each with
    # the GPU to itself: tensornet's simulator keeps a scratch pool of about half the GPU's
    # memory from its first call to the end of the process, so it goes second, and
    # cuqml-tensornet's recordings and what the allocator caches are let go before it.
    ours, theirs, build = ((_sample_ours, _sample_theirs, _sample_row) if sampling else
                           (_expectation_ours, _expectation_theirs, _expectation_row))
    measured = []
    for name in args.scenarios:
        for n, batch in cells:
            _bench.progress(f"  {name} n={n} batch={batch} ...")
            measured.append((name, n, batch, ours(name, n, batch, args, gen)))
    tn._RECORDINGS.clear()
    torch.cuda.empty_cache()
    rows, points = [], {}
    for name, n, batch, cell in measured:
        if cell["first"] is not None:
            theirs(cell, args)
        row, point = build(name, n, batch, cell, args)
        rows.append(row)
        if point is not None:
            points.setdefault(name, []).append((batch if sweep_batches else n, *point))

    _bench.report(rows, args.csv)
    if not args.png:
        return 0
    axis, where = _bench.axis(args)
    for name, pts in points.items():
        xs = [p[0] for p in pts]
        if sampling:
            _bench.figure(
                _bench.figure_path(args.png, name), xs,
                [("cudaq::cuqml-tensornet — sample_batch, whole batch",
                  [p[1] for p in pts]),
                 ("cudaq::tensornet — cudaq.sample, every row", [p[2] for p in pts])],
                title=f"Tensor network, shots: {SCENARIOS[name][2].split(',')[0]}",
                subtitle=(f"wall time for {args.shots} shots of every qubit, whole batch, "
                          f"{args.precision}, depth {args.reps}{where}"), **axis)
            continue
        _bench.figure(
            _bench.figure_path(args.png, name), xs,
            [("cudaq::cuqml-tensornet — <H> and its gradient, whole batch",
              [p[3] for p in pts]),
             ("cudaq::tensornet — ParameterShift, every row", [p[4] for p in pts]),
             ("cudaq::cuqml-tensornet — <H>, whole batch", [p[1] for p in pts]),
             ("cudaq::tensornet — <H>, every row", [p[2] for p in pts])],
            title=f"Tensor network: {SCENARIOS[name][2]}",
            subtitle=(f"wall time for the whole batch, {args.precision}, depth {args.reps}"
                      f"{where} — solid the gradient, dashed the forward pass"), **axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
