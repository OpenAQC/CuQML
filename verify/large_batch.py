#!/usr/bin/env python3
"""A batch past the GPU's launch limit is computed exactly like a small one.

    python verify/large_batch.py

CUDA caps gridDim.y at 65535, and every kernel carries the batch on .y, so a larger
batch is launched in slices whose offset each kernel adds back to recover its row. The
slicing is invisible when it is right, and wrong in one particular place when it is not:
an offset dropped, or applied twice, leaves the first slice correct and corrupts every
row after the seam. So the rows compared are the ones either side of each seam, not a
random sample -- which would mostly land mid-slice and pass. The batch spans three
slices, so an error that compounds per slice shows at the second seam even if it hides
at the first.

Each of those rows is compared against CUDA-Q on qpp-cpu for the same angles:
cudaq.observe for the value and cudaq.gradients.CentralDifference for the gradient,
neither sharing code with what is under test (section 5). There are three circuits because
the engine takes different kernels for them -- one qubit carrying only rotations, the
shape QKAN produced when this ceiling was found, three qubits with entanglers, a
diagonal and a Pauli sum, and three qubits with rotations under controls, whose kernel
and its gradient each read their row's angle past the seam; that last one is run by
parameter shift and read out as a state as well. On an engine that still has the ceiling
the batched call raises at launch, and that counts as a failure here like any
disagreement does.
"""
from __future__ import annotations

import cuqml  # noqa: F401  -- before cudaq

import cudaq  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

#: The launch limit on gridDim.y. Mirrors kMaxGridY in cuqml/cute/csrc/layout.cuh; it is
#: a CUDA constant, not a tuning choice, so the two cannot drift apart for any reason
#: other than CUDA changing it.
GRID_Y = 65535

#: Three slices: two full, and a short one, so there are two seams and an odd tail.
BATCH = 2 * GRID_Y + 7

#: Either side of both seams, plus the two ends. Row GRID_Y is the first one a dropped
#: offset corrupts; row 2*GRID_Y is where an offset applied twice first reads past the end.
ROWS = [0, GRID_Y - 1, GRID_Y, GRID_Y + 1, 2 * GRID_Y - 1, 2 * GRID_Y, BATCH - 1]

#: fp32 state against a fp64 reference. A slicing error puts a row's output on another
#: row's angles, or leaves it unwritten, which is O(1) -- this gate is loose, and the
#: number printed beside it is exact.
TOL = 1e-4


@cudaq.kernel
def single(p: list[float]):
    q = cudaq.qubit()
    h(q)
    rz(p[0], q)
    ry(p[1], q)
    rz(p[2], q)


@cudaq.kernel
def entangled(p: list[float]):
    q = cudaq.qvector(3)
    ry(p[0], q[0])
    ry(p[1], q[1])
    ry(p[2], q[2])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])
    r1(p[3], q[1])
    z.ctrl(q[0], q[2])
    rx(p[4], q[0])


@cudaq.kernel
def controlled(p: list[float]):
    """A rotation and a phase under two controls and a u3 under one, each at its row's
    own angle, the controls out of ascending order."""
    q = cudaq.qvector(3)
    ry(p[0], q[0])
    ry(p[1], q[1])
    ry(p[2], q[2])
    rx.ctrl(p[3], q[2], q[0], q[1])
    u3.ctrl(p[4], p[5], p[6], q[1], q[2])
    r1.ctrl(p[7], q[2], q[1], q[0])


CIRCUITS = [
    ("1 qubit, rotations", single, 3, lambda: cudaq.spin.z(0)),
    ("3 qubits, entangled", entangled, 5, lambda: (
        0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
        + 0.3 * cudaq.spin.x(0)
        - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(2))),
    ("3 qubits, under controls", controlled, 8, lambda: (
        0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
        + 0.3 * cudaq.spin.x(0)
        - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(2)
        + 0.4 * cudaq.spin.x(2))),
]


def _report(name: str, ok: bool, detail: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<34} {detail}")


def check(label, kernel, n_params, observable) -> bool:
    """One batched call past the limit, then the seam rows against CUDA-Q one by one.

    The value is compared before any backward runs. A slicing error in the forward is
    then reported as what it is -- a wrong value at the seam -- instead of surfacing one
    step later as the backward strategies disagreeing with each other, which the engine
    catches too, but which names the symptom rather than the row.
    """
    h = observable()
    params = torch.randn(BATCH, n_params, generator=torch.Generator().manual_seed(0))

    def objective(t):
        return cudaq.observe(kernel, h, t).expectation()

    cudaq.set_target("cuqml")
    with torch.no_grad():
        got_v = cuqml.observe_batch(kernel, h, params.cuda()).double().cpu()
    cudaq.set_target("qpp-cpu")
    ref_v = {r: objective(params[r].double().tolist()) for r in ROWS}
    worst_v = max(abs(got_v[r].item() - ref_v[r]) for r in ROWS)
    ok_v = worst_v < TOL
    _report(f"{label}: value", ok_v,
            f"max |cuqml - cudaq.observe| = {worst_v:.2e}  over rows {ROWS}")

    cudaq.set_target("cuqml")
    try:
        theta = params.cuda().requires_grad_(True)
        cuqml.observe_batch(kernel, h, theta).sum().backward()
        got_g = theta.grad.detach().double().cpu()
    except Exception as e:  # noqa: BLE001
        _report(f"{label}: gradient", False,
                "raised: " + " ".join(str(e).split())[:120])
        return False
    cudaq.set_target("qpp-cpu")
    worst_g = 0.0
    for r in ROWS:
        angles = params[r].double().tolist()
        ref_g = list(cudaq.gradients.CentralDifference().compute(
            angles, objective, ref_v[r]))
        worst_g = max(worst_g, max(abs(a - b) for a, b in zip(got_g[r].tolist(), ref_g)))
    ok_g = worst_g < TOL
    _report(f"{label}: gradient", ok_g,
            f"max |cuqml - CentralDifference| = {worst_g:.2e}")
    return ok_v and ok_g


def check_other_ways(label, kernel, n_params, observable) -> bool:
    """The same batch by the two other ways a row's angle reaches a kernel, at the same
    seam rows: parameter shift, which runs every row again at each shifted angle, against
    CentralDifference, and ``get_state_batch`` against cudaq.get_state."""
    h = observable()
    params = torch.randn(BATCH, n_params, generator=torch.Generator().manual_seed(0))

    def objective(t):
        return cudaq.observe(kernel, h, t).expectation()

    cudaq.set_target("cuqml")
    theta = params.cuda().requires_grad_(True)
    cuqml.observe_batch(kernel, h, theta, diff_method="parameter-shift").sum().backward()
    got_g = theta.grad.detach().double().cpu()
    with torch.no_grad():
        got_s = cuqml.get_state_batch(kernel, params.cuda())[ROWS].cpu()
    cudaq.set_target("qpp-cpu")
    worst_g = worst_s = 0.0
    for at, r in enumerate(ROWS):
        angles = params[r].double().tolist()
        ref_g = list(cudaq.gradients.CentralDifference().compute(
            angles, objective, objective(angles)))
        worst_g = max(worst_g, max(abs(a - b) for a, b in zip(got_g[r].tolist(), ref_g)))
        ref_s = torch.from_numpy(np.array(cudaq.get_state(kernel, angles), dtype=complex))
        worst_s = max(worst_s, (got_s[at].to(ref_s.dtype) - ref_s).abs().max().item())
    _report(f"{label}: parameter shift", worst_g < TOL,
            f"max |cuqml - CentralDifference| = {worst_g:.2e}")
    _report(f"{label}: state", worst_s < TOL,
            f"max |cuqml - cudaq.get_state| = {worst_s:.2e}")
    return worst_g < TOL and worst_s < TOL


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    print(f"batch {BATCH} = {BATCH // GRID_Y} full slices of {GRID_Y} "
          f"+ {BATCH % GRID_Y}, checked either side of each seam\n")

    failures = 0
    for label, kernel, n_params, observable in CIRCUITS:
        try:
            failures += not check(label, kernel, n_params, observable)
        except Exception as e:  # noqa: BLE001
            failures += 1
            _report(f"{label}: raised", False, " ".join(str(e).split())[:150])
    try:
        failures += not check_other_ways(*CIRCUITS[2])
    except Exception as e:  # noqa: BLE001
        failures += 1
        _report(f"{CIRCUITS[2][0]}: raised", False, " ".join(str(e).split())[:150])

    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
