"""Variational gradient: `cuqml` against `cudaq::nvidia`, at one parameter vector.

Deliberately no batch axis. A VQA step evaluates `<H>` at exactly one parameter vector, so
a batch here would be an axis the workload does not have — this script isolates the
*algorithm* and the *torch integration* instead, and the other two sweeps cover batching.

Two scenarios, one figure each, and they differ in **both** the circuit and the observable
because that is how the two workloads actually differ:

    qaoa   the ring cost/mixer circuit, against a transverse-field Ising Hamiltonian.
           Every term is diagonal or weight one.
    vqe    a hardware-efficient ansatz — RY/RZ layers and a CNOT chain, the shape a VQE
           is optimised over on hardware — against a random 4-local Pauli Hamiltonian.
           Almost every term is a mixed X/Y/Z string.

Both carry `2 * n * reps` parameters, so the `cudaq::nvidia` baseline does the same number
of circuit evaluations in each and the two figures can be read side by side.

CUDA-Q ships its own ansatz as `cudaq.kernels.hwe`, and it is not used here: it is only
reachable through `cudaq.make_kernel`, which costs 0.49 ms per `cudaq.observe` call against
0.25 ms for the same gates as a `@cudaq.kernel` at n=6, and 1.53 against 1.23 ms at n=22,
on the VQE observable above and an RTX 5090. That tax lands on the baseline and not on
cuqml, which captures the kernel once — so it would inflate this sweep's headline number by
1.2-1.9x for a reason that has nothing to do with the gradient.

Two measures, two different claims:

**forward** — `<H>` once, like for like. A forward pass at a single point has no batch and
no gradient in it, so it is the workload cuqml has nothing to add to; the column stays so
the suite is not read as a selection of its own best cases.

**gradient** — `d<H>/dtheta` for every parameter, computed exactly on all three curves.

    cuqml     one adjoint sweep: each gate is visited once, and the same kernel takes its
             gradient and carries the adjoint back through G-dagger over one read of the
             amplitudes. Every parameter's gradient comes out of O(n_gates) launches, into
             `params.grad` as an ordinary torch tensor.
    cuqml     the same parameter-shift rule CUDA-Q runs, with the shifted evaluations
             folded onto cuqml's batch axis — the control that separates the algorithm
             from the implementation.
    nvidia   `cudaq.gradients.ParameterShift`, CUDA-Q's own gradient. Chosen because it is
             the same mathematical object as the adjoint sweep — the exact analytic
             gradient, not a finite-difference approximation — so the curves are ways of
             computing one number. It costs `2 * n_params` full circuit evaluations,
             because `cudaq.observe` returns a plain float and the gradient has to be
             assembled by re-evaluating the circuit. That plain float is also why
             `torch.optim` cannot consume the result at all.

Every gradient is compared as well as timed, so a speedup is only reported for numbers
that agree.

    python3 benchmarks/vqa_sweep.py --ns 6,10,14,18,20,22 --iters 3 --png figures/vqa.png
"""
from __future__ import annotations

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits

#: Every row carries every column, a refused cell too, so the table still prints.
COLUMNS = ("n", "scenario", "params", "fwd cudaq::cuqml", "fwd cudaq::nvidia", "fwd slower",
           "grad cudaq::cuqml", "grad cudaq::cuqml (shift)", "grad cudaq::nvidia",
           "grad speedup", "shift speedup", "max |dE|", "max |dg|", "spread")

#: (name, circuit, observable, what the figure is called). One figure per entry.
SCENARIOS = (
    ("qaoa", _circuits.qaoa, _circuits.ising,
     "QAOA: ring cost/mixer circuit, Ising Hamiltonian"),
    ("vqe", _circuits.hea, _circuits.mixed,
     "VQE: hardware-efficient ansatz, 4-local Pauli Hamiltonian"),
)


def main() -> int:
    args = _bench.parse(__doc__, ns=[6, 10, 14, 18, 20, 22], reps=2, precision="fp32")
    _bench.header("QAOA and VQE at one parameter vector: forward like for like, and the "
                  "gradient three ways — cuqml's adjoint sweep, cuqml's batched "
                  "parameter shift, and CUDA-Q's parameter shift",
                  precision=args.precision)

    tol = _bench.TOL[args.precision]
    rows, points = [], {}
    for n in args.ns:
        if not _bench.fits_in_vram(n, 1, args.dtype.itemsize):
            rows.append(dict.fromkeys(COLUMNS, "-") | {"n": n, "fwd cudaq::cuqml": ">VRAM"})
            continue

        for name, circuit, observable, _title in SCENARIOS:
            _bench.progress(f"  n={n} {name} ...")
            kernel, n_params = circuit(n, args.reps)
            hamiltonian = observable(n)
            angles = [0.1 + 0.01 * i for i in range(n_params)]

            cudaq.set_target("nvidia", option=args.precision)
            fwd_ref = _bench.timed(lambda: cudaq.observe(kernel, hamiltonian, angles),
                                   args.iters)
            e_ref = cudaq.observe(kernel, hamiltonian, angles).expectation()
            grad_ref = _bench.cudaq_gradient_ms(kernel, hamiltonian, angles, batch=1,
                                                iters=args.iters)
            g_ref = np.array(_bench.cudaq_gradient(kernel, hamiltonian, angles))

            cudaq.set_target("cuqml", option=args.precision)
            fixed = torch.tensor(angles, device="cuda", dtype=args.dtype)
            fwd_ours = _bench.timed(
                lambda: cuqml.observe_batch(kernel, hamiltonian, fixed), args.iters)
            # The forward is compared as well as timed, so its column cannot report a
            # ratio for a value that is wrong.
            err_fwd = abs(float(cuqml.observe_batch(kernel, hamiltonian, fixed)) - e_ref)

            # `observe_batch` on a 1-D vector returns a scalar, and its gradient lands in a
            # torch tensor an optimiser can step on.
            grad_ours, grad = _bench.timed_gradient(
                lambda p: cuqml.observe_batch(kernel, hamiltonian, p), fixed, args.iters)
            err = float(np.abs(grad.cpu().numpy() - g_ref).max())

            # The same algorithm CUDA-Q runs, on cuqml's batch axis. Against `grad_ours`
            # it isolates the ALGORITHM (adjoint against shift, same engine); against
            # `grad_ref` it isolates the IMPLEMENTATION (same shift rule, one batched
            # execution against 2*n_params separate ones).
            grad_shift_ms, grad = _bench.timed_gradient(
                lambda p: cuqml.observe_batch(kernel, hamiltonian, p,
                                              diff_method="parameter-shift"),
                fixed, args.iters)
            err_shift = float(np.abs(grad.cpu().numpy() - g_ref).max())

            fwd_t, fwd_r = _bench.median(fwd_ours), _bench.median(fwd_ref)
            grad_t, grad_s = _bench.median(grad_ours), _bench.median(grad_shift_ms)
            points.setdefault(name, {})[n] = (grad_t, grad_s, grad_ref, fwd_t, fwd_r)
            rows.append({"n": n, "scenario": name, "params": n_params,
                         "fwd cudaq::cuqml": f"{fwd_t:.3f}",
                         "fwd cudaq::nvidia": f"{fwd_r:.3f}",
                         "fwd slower": _bench.ratio(fwd_t, fwd_r, err_fwd < tol, 2),
                         "grad cudaq::cuqml": f"{grad_t:.2f}",
                         "grad cudaq::cuqml (shift)": f"{grad_s:.2f}",
                         "grad cudaq::nvidia": f"{grad_ref:.2f}",
                         "grad speedup": _bench.ratio(grad_ref, grad_t, err < tol),
                         "shift speedup": _bench.ratio(grad_ref, grad_s, err_shift < tol),
                         "max |dE|": f"{err_fwd:.1e}",
                         # The worse of the two, so neither method can disagree unnoticed.
                         "max |dg|": f"{max(err, err_shift):.1e}",
                         "spread": _bench.spread(grad_ours)})

    _bench.report(rows, args.csv)
    if not args.png:
        return 0

    # Colour is the backend, dash the measure. cuqml carries two gradients on the same
    # axis, so the second takes a dotted line: solid against solid is two algorithms,
    # dotted against solid green is one algorithm and two implementations. The forward
    # pair stays dashed.
    styles = [(_bench.CUQML, "-"), (_bench.CUQML, ":"), (_bench.NVIDIA, "-"),
              (_bench.CUQML, "--"), (_bench.NVIDIA, "--")]
    for name, _circuit, _observable, title in SCENARIOS:
        ns = sorted(points.get(name, ()))
        if not ns:
            continue
        curve = lambda k: [points[name][x][k] for x in ns]
        _bench.figure(
            _bench.figure_path(args.png, name), ns,
            [("cudaq::cuqml — gradient (adjoint sweep)", curve(0)),
             ("cudaq::cuqml — gradient (parameter shift)", curve(1)),
             ("cudaq::nvidia — gradient (ParameterShift)", curve(2)),
             ("cudaq::cuqml — forward <H>", curve(3)),
             ("cudaq::nvidia — forward <H>", curve(4))],
            styles=styles, xlabel="qubits", title=title,
            subtitle=(f"wall time per call, depth = {args.reps} fixed, no batch axis "
                      f"— solid the gradient, dotted cuqml's parameter shift, dashed "
                      f"the forward pass"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
