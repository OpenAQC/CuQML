"""Kernels as CUDA-Q writes them: `cuqml` against `cudaq::nvidia`, and against a rewrite.

A CUDA-Q kernel takes its arguments separately and computes angles from them —
``rz(2.0 * gammas[l], q)``, ``ry(xs[i] * ws[k], q)``. cuqml refused both until it took
``*args`` and learned to lift a kernel's angle arithmetic out of its IR, so until then a
kernel had to be rewritten for it: one concatenated vector, the arithmetic moved into
torch. Three ways to the same expectation and gradient are timed:

    as written   cuqml on the kernel CUDA-Q runs, unchanged
    rewritten    cuqml on the rewrite: one list[float], the arithmetic done in torch
    nvidia       cudaq.observe on CUDA-Q's own GPU target, one parameter point at a time

``rewritten`` is the control: the same circuit on the same engine, so against ``as
written`` it measures the lift alone. What the lift costs depends on the shape of the
arithmetic, so every cell runs twice:

    shared     QAOA against an Ising ring. rz(2.0 * gammas[l]) is the angle of every
               gate in a layer, so 2p distinct angles feed 2np gates — each computed
               once and fanned out.
    distinct   Data re-uploading against a 4-local Pauli Hamiltonian. ry(xs[i] * ws[k])
               is a different product at every gate, so nothing is shared and every
               angle is arithmetic of its own.

``batch`` is how many points are evaluated at once — 1 is a single optimisation step,
more is a landscape scan, a multi-start optimiser or a batch of data. CUDA-Q has no batch
axis, so above 1 its time is one point's multiplied out, as the other sweeps do.

Every point's value is compared across all three, and both cuqml gradients against each
other and against CUDA-Q's at the first point, before a speedup is reported. CUDA-Q's
gradient is ``cudaq.gradients.CentralDifference``, not ``ParameterShift``: shifting an
ARGUMENT by pi/2 is the parameter-shift rule only when the angle IS the argument. Through
``2 * gamma`` it becomes a shift of pi, where the cost repeats, and ParameterShift returns
0.0 for every parameter of the QAOA kernel; through ``xs[i] * ws[k]`` it becomes a shift
that depends on the data. Both cost two evaluations per parameter, so the choice moves
the number and not the time.

    python3 kernel_form_sweep.py
    python3 kernel_form_sweep.py --ns 8,12,16,20 --batches 1,256 --reps 2
"""
from __future__ import annotations

import cuqml
import cudaq
import torch

import _bench
import _circuits

#: Agreement required before a speedup is reported, normwise: the largest difference over
#: the largest magnitude compared, magnitudes under 1 counted as 1. On O(1) quantities
#: that is the absolute 1e-4 the other sweeps use — but a gradient here sums over a
#: Hamiltonian whose term count grows with n, and its fp32 rounding grows with it, so an
#: absolute gate would come to fail correct answers at large n. A wrong angle or a broken
#: fan-out lands at O(1) either way.
TOL = 1e-4

#: Every row carries every column, a refused cell too, so the table still prints.
COLUMNS = ("fwd as written", "fwd rewritten", "fwd cudaq::nvidia", "grad as written",
           "grad rewritten", "grad cudaq::nvidia", "speedup", "max |d|", "spread")


def shared(n: int, p: int):
    """QAOA as CUDA-Q's own examples write it — shared angles, the factor of two inside —
    and the rewrite that moves the factor out into torch."""
    def body(cost: str, mixer: str) -> list[str]:
        return [f"        for w in range({n}):",
                f"            x.ctrl(q[w], q[(w + 1) % {n}])",
                f"            rz({cost}, q[(w + 1) % {n}])",
                f"            x.ctrl(q[w], q[(w + 1) % {n}])",
                f"        for w in range({n}):",
                f"            rx({mixer}, q[w])"]

    as_written = _circuits._kernel(f"qaoa_as_written_{n}", "\n".join([
        f"def qaoa_as_written_{n}(gammas: list[float], betas: list[float]):",
        f"    q = cudaq.qvector({n})",
        "    h(q)",
        "    for layer in range(len(gammas)):",
        *body("2.0 * gammas[layer]", "2.0 * betas[layer]")]) + "\n")
    rewritten = _circuits._kernel(f"qaoa_rewritten_{n}_{p}", "\n".join([
        f"def qaoa_rewritten_{n}_{p}(theta: list[float]):",
        f"    q = cudaq.qvector({n})",
        "    h(q)",
        f"    for layer in range({p}):",
        *body("theta[layer]", f"theta[{p} + layer]")]) + "\n")
    return (as_written, rewritten, _circuits.ising(n), (p, p),
            lambda gammas, betas: torch.cat([2 * gammas, 2 * betas], 1))


def distinct(n: int, p: int):
    """Data re-uploading: every gate scales a feature by a weight of its own, and the
    rewrite that takes the products in torch."""
    chain = [f"        for i in range({n - 1}):",
             "            x.ctrl(q[i], q[i + 1])"]
    as_written = _circuits._kernel(f"reupload_as_written_{n}_{p}", "\n".join([
        f"def reupload_as_written_{n}_{p}(xs: list[float], ws: list[float]):",
        f"    q = cudaq.qvector({n})",
        f"    for layer in range({p}):",
        "        for i in range(len(xs)):",
        f"            ry(xs[i] * ws[layer * {n} + i], q[i])",
        *chain]) + "\n")
    rewritten = _circuits._kernel(f"reupload_rewritten_{n}_{p}", "\n".join([
        f"def reupload_rewritten_{n}_{p}(theta: list[float]):",
        f"    q = cudaq.qvector({n})",
        f"    for layer in range({p}):",
        f"        for i in range({n}):",
        f"            ry(theta[layer * {n} + i], q[i])",
        *chain]) + "\n")
    return (as_written, rewritten, _circuits.mixed(n), (n, n * p),
            lambda xs, ws: xs.repeat(1, p) * ws)


SCENARIOS = (("shared", shared), ("distinct", distinct))


def _normwise(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item() / max(1.0, b.abs().max().item())


def cell(n: int, p: int, batch: int, scenario, iters: int) -> dict:
    k_as, k_rw, h, widths, rewrite = scenario(n, p)
    g = torch.Generator().manual_seed(n * 1000 + batch)
    points = [torch.rand(batch, w, generator=g).cuda() for w in widths]

    def as_written(*args):
        return cuqml.observe_batch(k_as, h, *args)

    def rewritten(*args):
        return cuqml.observe_batch(k_rw, h, rewrite(*args))

    def gradient(form):
        leaves = [a.clone().requires_grad_() for a in points]
        form(*leaves).sum().backward()
        return torch.cat([leaf.grad for leaf in leaves], 1)

    def at(i: int) -> list[list[float]]:
        return [a[i].double().tolist() for a in points]

    cut = [sum(widths[:k]) for k in range(len(widths) + 1)]

    def cost(flat: list[float]) -> float:
        return cudaq.observe(k_as, h, *[flat[lo:hi] for lo, hi in zip(cut, cut[1:])]
                             ).expectation()

    # Section 5 first: every comparison is taken before anything is timed.
    v_as, v_rw = as_written(*points).double().cpu(), rewritten(*points).double().cpu()
    g_as, g_rw = gradient(as_written).double().cpu(), gradient(rewritten).double().cpu()
    one = at(0)
    first = sum(one, [])
    cudaq.set_target("nvidia")
    try:
        v_nv = torch.tensor([cudaq.observe(k_as, h, *at(i)).expectation()
                             for i in range(min(batch, 8))], dtype=torch.float64)
        f_nv = _bench.median(_bench.timed(lambda: cudaq.observe(k_as, h, *one), iters))
        b_nv = _bench.median(_bench.timed(
            lambda: cudaq.gradients.CentralDifference().compute(first, cost, cost(first)),
            max(1, iters // 5)))
        # The reference gradient in fp64: a central difference taken in fp32 rounds to
        # more than the tolerance it is checked against.
        cudaq.set_target("nvidia", option="fp64")
        g_cd = torch.tensor(cudaq.gradients.CentralDifference().compute(
            first, cost, cost(first)), dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    worst = max(_normwise(v_as, v_rw), _normwise(v_as[:len(v_nv)], v_nv),
                _normwise(g_as, g_rw), _normwise(g_as[0], g_cd))

    f_as = _bench.median(_bench.timed(lambda: as_written(*points), iters))
    f_rw = _bench.median(_bench.timed(lambda: rewritten(*points), iters))
    b_as_runs = _bench.timed(lambda: gradient(as_written), iters)
    b_as = _bench.median(b_as_runs)
    b_rw = _bench.median(_bench.timed(lambda: gradient(rewritten), iters))
    return {
        "fwd as written": f"{f_as:.3f}", "fwd rewritten": f"{f_rw:.3f}",
        "fwd cudaq::nvidia": f"{f_nv * batch:.3f}",
        "grad as written": f"{b_as:.3f}", "grad rewritten": f"{b_rw:.3f}",
        "grad cudaq::nvidia": f"{b_nv * batch:.3f}",
        "speedup": _bench.ratio(b_nv * batch, b_as, worst < TOL),
        "max |d|": f"{worst:.1e}", "spread": _bench.spread(b_as_runs),
    }


def main() -> int:
    args = _bench.parse(__doc__, ns=[8, 12, 16, 20], batches=[1, 256], reps=2)
    if args.png:
        raise SystemExit("kernel_form_sweep.py draws no figure: its table is the result")
    cudaq.set_target("cuqml")
    _bench.header("Kernels as CUDA-Q writes them, as written and rewritten for cuqml, "
                  "against cudaq::nvidia  (ms, lower is better)")
    rows = []
    for n in args.ns:
        for name, scenario in SCENARIOS:
            for batch in args.batches:
                _bench.progress(f"  n={n} {name} batch={batch} ...")
                row = {"n": n, "scenario": name, "batch": batch}
                if not _bench.fits_in_vram(n, batch):
                    row |= dict.fromkeys(COLUMNS, "-") | {"grad as written": ">VRAM"}
                else:
                    row |= cell(n, args.reps, batch, scenario, args.iters)
                rows.append(row)
    _bench.report(rows, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
