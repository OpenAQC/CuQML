"""QML full gradient: `cuqml` against `cudaq::nvidia`, over a batch of data samples.

A batch here is B data samples, each encoded into the circuit, and training needs all B
gradients — so the batch axis is the workload's own. Every row carries its own angles, as
B different samples genuinely would: identical rows would time the same but would let a
gradient that leaked between rows pass the agreement check below unnoticed.

Both sides compute the same exact gradient, and the comparison is how they get there:
`cuqml` differentiates the whole batch in one adjoint sweep, while `cudaq::nvidia` has no
batch axis, so B samples are B independent runs of `cudaq.gradients.ParameterShift` —
`2 * n_params * B` circuit evaluations in all. One vector's gradient is measured and
multiplied by B, since running every one at large B would dominate the sweep.

    python3 benchmarks/qml_sweep.py --ns 6,10,14,18,20 --batch 32 --iters 3
    python3 benchmarks/qml_sweep.py --n 18 --batches 1,2,4,8,16,32,64,128 --iters 3
"""
from __future__ import annotations

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits

#: Every row carries every column, a refused cell too, so the table still prints.
COLUMNS = ("n", "batch", "params", "cudaq::cuqml ms", "cudaq::nvidia ms", "speedup",
           "max |dE|", "max |dg|", "spread")


def main() -> int:
    args = _bench.parse(__doc__, ns=[6, 10, 14, 18, 20], n=18, batches=None, batch=32,
                        reps=4, precision="fp32")
    sweep_batches = args.batches is not None
    cells = _bench.cells(args)
    _bench.header("QML full gradient over a batch of data samples (cuqml: one batched "
                  "adjoint sweep; nvidia: one parameter shift per sample)",
                  precision=args.precision)

    gen = torch.Generator().manual_seed(0)
    rows, points = [], []
    for n, batch in cells:
        _bench.progress(f"  n={n} batch={batch} ...")
        kernel, n_params = _circuits.hea(n, args.reps)
        hamiltonian = _circuits.ising(n)
        rows_in = (torch.rand(batch, n_params, generator=gen) * 2.0 - 1.0).tolist()

        row = dict.fromkeys(COLUMNS, "-") | {"n": n, "batch": batch, "params": n_params}
        if not _bench.fits_in_vram(n, batch, args.dtype.itemsize):
            rows.append(row | {"cudaq::cuqml ms": ">VRAM"})
            continue

        cudaq.set_target("cuqml", option=args.precision)
        params = torch.tensor(rows_in, device="cuda", dtype=args.dtype)
        ours, grad = _bench.timed_gradient(
            lambda p: cuqml.observe_batch(kernel, hamiltonian, p), params, args.iters)
        g_ours = grad.cpu().numpy()
        values = cuqml.observe_batch(kernel, hamiltonian, params).cpu().numpy()

        cudaq.set_target("nvidia", option=args.precision)
        # Cost does not depend on the angle values, so one row's gradient timed and
        # multiplied by B is the same measurement as running all B.
        ref = _bench.cudaq_gradient_ms(kernel, hamiltonian, rows_in[0], batch,
                                       args.iters)
        # Every row against CUDA-Q's gradient at THAT ROW's OWN ANGLES. Rows differ, so a
        # batch axis whose rows leaked into each other cannot pass, and the reference costs
        # one parameter shift per row -- what timing the baseline above spends once.
        err = float(np.abs(g_ours - np.array(
            [_bench.cudaq_gradient(kernel, hamiltonian, r) for r in rows_in])).max())
        # The forward too, on every row.
        err_fwd = float(np.abs(values - np.array(
            [cudaq.observe(kernel, hamiltonian, r).expectation() for r in rows_in])).max())

        t = _bench.median(ours)
        points.append((batch if sweep_batches else n, t, ref))
        rows.append(row | {
            "cudaq::cuqml ms": f"{t:.2f}", "cudaq::nvidia ms": f"{ref:.2f}",
            "speedup": _bench.ratio(ref, t, max(err, err_fwd) < _bench.TOL[args.precision]),
            "max |dE|": f"{err_fwd:.1e}", "max |dg|": f"{err:.1e}",
            "spread": _bench.spread(ours)})

    _bench.report(rows, args.csv)
    if args.png and points:
        x_axis, held = _bench.axis(args)
        _bench.figure(
            args.png, [p[0] for p in points],
            [("cudaq::cuqml — one batched adjoint sweep", [p[1] for p in points]),
             ("cudaq::nvidia — one ParameterShift per sample", [p[2] for p in points])],
            title="QML batched gradient over data samples",
            subtitle="wall time for one full gradient over the batch" + held, **x_axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
