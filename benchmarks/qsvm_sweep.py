"""QSVM kernel matrix: `cuqml` against `cudaq::nvidia`, over a batch of data samples.

A quantum SVM trains on the Gram matrix `K[i,j] = |<psi(x_i)|psi(x_j)>|^2` — one encoded
state per sample, then every pairwise overlap. The batch axis is the dataset, so it is the
workload's own and not something the benchmark imposed.

Both sides compute the same thing, and the only difference is where the batch lives:

    cuqml     get_state_batch -> (B, 2**n) on the GPU, then one complex matmul
    nvidia   B x cudaq.get_state, each its own circuit execution and host transfer,
             then the same Gram on the host

`cudaq.get_state` has no batch axis and hands back a host-side state, so B executions and
B transfers is what the API costs a user, not a handicap this script adds. The Gram itself
is one matmul either way.

No gradient here: this is the batch axis on its own, before differentiation enters. The
kernel matrices are compared as well as timed, so a speedup is only reported for numbers
that agree.

    python3 benchmarks/qsvm_sweep.py --ns 6,10,14,16,18 --batch 32 --iters 3
    python3 benchmarks/qsvm_sweep.py --n 16 --batches 1,2,4,8,16,32,64,128 --iters 3
"""
from __future__ import annotations

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits

#: Agreement required between the two kernel matrices, per precision. The Gram sums 2**n
#: products, so at fp32 this is the accumulation floor, not a slack tolerance; at fp64 it is
#: a bar no fp32 arithmetic meets, so a path that quietly narrowed prints MISMATCH.
TOL = {"fp32": 2e-4, "fp64": 1e-10}

#: Every row carries every column, a refused cell too, so the table still prints.
COLUMNS = ("n", "batch", "features", "cudaq::cuqml ms", "cudaq::nvidia ms", "speedup",
           "max |dK|", "spread")


def cuqml_gram(kernel, x: torch.Tensor) -> torch.Tensor:
    """The Gram matrix, from one batched state preparation and one matmul."""
    psi = cuqml.get_state_batch(kernel, x)          # (B, 2**n) complex, on the GPU
    return (psi @ psi.conj().T).abs() ** 2


def nvidia_gram(kernel, rows: list[list[float]]) -> np.ndarray:
    """The same, one `cudaq.get_state` per sample."""
    psi = np.stack([np.asarray(cudaq.get_state(kernel, r)) for r in rows])
    return np.abs(psi @ psi.conj().T) ** 2


def main() -> int:
    args = _bench.parse(__doc__, ns=[6, 10, 14, 16, 18], n=16, batches=None, batch=32,
                        reps=2, precision="fp32")
    sweep_batches = args.batches is not None
    cells = _bench.cells(args)
    _bench.header("QSVM kernel matrix over a batch of data samples "
                  "(cuqml: one batched state prep; nvidia: one per sample)",
                  precision=args.precision)

    gen = torch.Generator().manual_seed(0)
    rows_out, points = [], []
    for n, batch in cells:
        _bench.progress(f"  n={n} batch={batch} ...")
        kernel, n_features = _circuits.feature_map(n, args.reps)

        row = dict.fromkeys(COLUMNS, "-") | {"n": n, "batch": batch, "features": n_features}
        if not _bench.fits_in_vram(n, batch, args.dtype.itemsize):
            rows_out.append(row | {"cudaq::cuqml ms": ">VRAM"})
            continue

        x = torch.rand(batch, n_features, generator=gen) * 2.0 - 1.0
        rows = x.tolist()

        cudaq.set_target("cuqml", option=args.precision)
        x_gpu = x.to("cuda", args.dtype)
        ours = _bench.timed(lambda: cuqml_gram(kernel, x_gpu), args.iters)
        k_cuqml = cuqml_gram(kernel, x_gpu).cpu().numpy()

        cudaq.set_target("nvidia", option=args.precision)
        ref = _bench.timed(lambda: nvidia_gram(kernel, rows), args.iters)
        k_ref = nvidia_gram(kernel, rows)

        err = float(np.abs(k_cuqml - k_ref).max())
        t, r = _bench.median(ours), _bench.median(ref)
        points.append((batch if sweep_batches else n, t, r))
        rows_out.append(row | {
            "cudaq::cuqml ms": f"{t:.2f}", "cudaq::nvidia ms": f"{r:.2f}",
            "speedup": _bench.ratio(r, t, err < TOL[args.precision]),
            "max |dK|": f"{err:.1e}", "spread": _bench.spread(ours)})

    _bench.report(rows_out, args.csv)
    if args.png and points:
        x_axis, held = _bench.axis(args)
        _bench.figure(
            args.png, [p[0] for p in points],
            [("cudaq::cuqml — get_state_batch + one matmul", [p[1] for p in points]),
             ("cudaq::nvidia — one get_state per sample", [p[2] for p in points])],
            title="QSVM kernel matrix — batching over data",
            subtitle="wall time for the whole B x B Gram" + held, **x_axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
