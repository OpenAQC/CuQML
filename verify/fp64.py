#!/usr/bin/env python3
"""The fp64 target, end to end, against CUDA-Q's own fp64 simulators.

``cudaq.set_target("cuqml", option="fp64")`` selects a second build of the plugin whose
state, kernels and published amplitudes are double. Every check compares it with the
call that means the same thing on a CUDA-Q fp64 simulator -- qpp-cpu, or the nvidia
target's fp64 option for the wide state -- at 1e-10, a bar no fp32 path can meet. A
kernel that quietly ran in float, or an angle, a weight or a gradient rounded to float
on its way through, therefore fails here instead of passing at fp32's 1e-7.

Gradients are compared with CUDA-Q's ParameterShift, which is exact for every
parameterised gate below: each is a rotation or a phase whose generator has two
eigenvalues one apart, and an angle the kernel computes is checked through the chain
rule rather than shifted. (The controlled rotations, whose generators have three, appear
at fixed angles, and under two controls or more at angles of their own in
``under_controls`` -- where the reference is that kernel written out in plain rotations,
on which the rule is exact; verify/gradients.py covers their four-term rule.)

Those gradients are taken once, here by another sweep than fp32's fused one, so a second
derivative is checked to be refused by name at this precision too.

    python verify/fp64.py

Exits non-zero if any check fails.
"""
from __future__ import annotations

import cuqml  # noqa: F401  -- before cudaq; see its module docstring
import cudaq
import numpy as np
import torch

TOL = 1e-10
REFERENCE = "qpp-cpu"

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
cudaq.register_operation("fp64_custom_1q", _H)
cudaq.register_operation("fp64_custom_2q", _ISWAP)


@cudaq.kernel
def fixed_gates():
    """Every fixed and controlled construct the gate set has, at fixed angles."""
    q = cudaq.qvector(4)
    h(q[0]); x(q[1]); y(q[2]); z(q[3]); s(q[0]); t(q[1]); sdg(q[2]); tdg(q[3])
    rx(0.31, q[0]); ry(0.72, q[1]); rz(1.15, q[2]); r1(0.44, q[3]); u3(0.3, 0.4, 0.5, q[0])
    x.ctrl(q[0], q[1]); y.ctrl(q[1], q[2]); z.ctrl(q[2], q[3])
    rx.ctrl(0.3, q[0], q[2]); ry.ctrl(0.4, q[1], q[3]); rz.ctrl(0.5, q[3], q[0])
    r1.ctrl(0.6, q[0], q[3]); x.ctrl(q[0], q[1], q[2]); z.ctrl(q[1], q[2], q[3])
    swap(q[0], q[3]); exp_pauli(0.5, q, "XYZI")
    fp64_custom_1q(q[2]); fp64_custom_2q(q[1], q[3])


@cudaq.kernel
def layers(theta: list[float]):
    """The parameterised paths: a disjoint rotation layer, a same-wire chain, an RZZ
    (CNOT-RZ-CNOT) and a phase pair, each angle its own parameter."""
    q = cudaq.qvector(4)
    h(q)
    for w in range(4):
        ry(theta[w], q[w])
    rx(theta[4], q[0]); rz(theta[5], q[0]); ry(theta[6], q[0])
    x.ctrl(q[1], q[2]); rz(theta[7], q[2]); x.ctrl(q[1], q[2])
    r1.ctrl(theta[8], q[0], q[3]); r1(theta[9], q[1])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])
    for w in range(4):
        rx(theta[10 + w], q[w])


@cudaq.kernel
def written(gammas: list[float], betas: list[float]):
    """Two arguments and computed angles, the way CUDA-Q kernels are written."""
    q = cudaq.qvector(4)
    h(q)
    for layer in range(len(gammas)):
        for w in range(4):
            x.ctrl(q[w], q[(w + 1) % 4])
            rz(2.0 * gammas[layer], q[(w + 1) % 4])
            x.ctrl(q[w], q[(w + 1) % 4])
        for w in range(4):
            rx(2.0 * betas[layer], q[w])


@cudaq.kernel
def written_per_gate(angles: list[float]):
    """``written`` for two layers, every angle it computes passed in bare, one per gate:
    the form CUDA-Q's ParameterShift is exact on, and the chain rule maps back."""
    q = cudaq.qvector(4)
    h(q)
    for layer in range(2):
        for w in range(4):
            x.ctrl(q[w], q[(w + 1) % 4])
            rz(angles[layer * 8 + w], q[(w + 1) % 4])
            x.ctrl(q[w], q[(w + 1) % 4])
        for w in range(4):
            rx(angles[layer * 8 + 4 + w], q[w])


@cudaq.kernel
def wide(theta: list[float]):
    """Eighteen qubits: wide enough for the layer paths an fp32 state takes through
    the large-n kernels, which an fp64 state reaches some other way."""
    q = cudaq.qvector(18)
    for layer in range(2):
        for w in range(18):
            ry(theta[layer * 36 + w], q[w])
        for w in range(18):
            rz(theta[layer * 36 + 18 + w], q[w])
        for w in range(17):
            x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def through_controls(theta: list[float]):
    """Fixed gates under controls that no fused layer holds, between two layers of
    rotations: the angles in front reach the observable only through the gates, and their
    gradient only through the reverse sweep's step for them."""
    q = cudaq.qvector(4)
    for w in range(4):
        rx(theta[w], q[w])
    y.ctrl(q[0], q[1]); h.ctrl(q[2], q[3]); t.ctrl(q[1], q[2]); x.ctrl(q[0], q[1], q[2], q[3])
    for w in range(4):
        ry(theta[4 + w], q[w])


@cudaq.kernel
def flips(xs: list[float]):
    q = cudaq.qvector(3)
    for w in range(3):
        rx(xs[w], q[w])


@cudaq.kernel
def under_controls(theta: list[float]):
    """Rotations under two, three and four controls, a phase under two, and u3 under one
    control and under two, each at an angle of its own and with its controls out of
    ascending order, between two layers of rotations."""
    q = cudaq.qvector(5)
    for w in range(5):
        rx(theta[w], q[w])
    ry.ctrl(theta[5], q[2], q[0], q[1])
    rx.ctrl(theta[6], q[4], q[1], q[3], q[0])
    rz.ctrl(theta[7], q[3], q[0], q[4], q[1], q[2])
    r1.ctrl(theta[8], q[1], q[4], q[2])
    u3.ctrl(theta[9], theta[10], theta[11], q[3], q[0])
    u3.ctrl(theta[12], theta[13], theta[14], q[4], q[2], q[1])
    for w in range(5):
        ry(theta[15 + w], q[w])


@cudaq.kernel
def under_controls_per_gate(a: list[float]):
    """``under_controls`` with each rotation it has under controls written out in plain
    ones, a bare angle each: the form CUDA-Q's ParameterShift is exact on. Under controls
    R(t) is C, R(-t/2), C, R(t/2) in turn, C being the fixed gate under the same controls
    that turns R(-t/2) back -- X for ry and rz, Z for rx -- and u3(t, p, l) is r1(l),
    ry(t), r1(p) in turn. A phase under controls is exact as it stands."""
    q = cudaq.qvector(5)
    for w in range(5):
        rx(a[w], q[w])
    x.ctrl(q[2], q[0], q[1]); ry(a[5], q[1]); x.ctrl(q[2], q[0], q[1]); ry(a[6], q[1])
    z.ctrl(q[4], q[1], q[3], q[0]); rx(a[7], q[0])
    z.ctrl(q[4], q[1], q[3], q[0]); rx(a[8], q[0])
    x.ctrl(q[3], q[0], q[4], q[1], q[2]); rz(a[9], q[2])
    x.ctrl(q[3], q[0], q[4], q[1], q[2]); rz(a[10], q[2])
    r1.ctrl(a[11], q[1], q[4], q[2])
    r1.ctrl(a[12], q[3], q[0])
    x.ctrl(q[3], q[0]); ry(a[13], q[0]); x.ctrl(q[3], q[0]); ry(a[14], q[0])
    r1.ctrl(a[15], q[3], q[0])
    r1.ctrl(a[16], q[4], q[2], q[1])
    x.ctrl(q[4], q[2], q[1]); ry(a[17], q[1]); x.ctrl(q[4], q[2], q[1]); ry(a[18], q[1])
    r1.ctrl(a[19], q[4], q[2], q[1])
    for w in range(5):
        ry(a[20 + w], q[w])


@cudaq.kernel
def flips_under_controls(xs: list[float]):
    q = cudaq.qvector(4)
    rx(xs[0], q[0]); rx(xs[1], q[1])
    ry.ctrl(xs[2], q[1], q[0], q[2])
    u3.ctrl(xs[3], 0.0, 0.0, q[2], q[3])


@cudaq.kernel
def fixed_count(count: int, theta: list[float]):
    """A register a fixed int sizes, and as many parameters twice over read into it."""
    q = cudaq.qvector(count)
    for w in range(count):
        ry(theta[w], q[w])
    for w in range(count - 1):
        x.ctrl(q[w], q[w + 1])
    for w in range(count):
        rx(theta[count + w], q[w])


@cudaq.kernel
def fixed_switch(flag: bool, theta: list[float]):
    """A branch a fixed bool switches, each side of it."""
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    if flag:
        x.ctrl(q[0], q[3])
    else:
        h(q[2])
    for w in range(4):
        rx(theta[4 + w], q[w])


H = (0.5 * cudaq.spin.z(0) * cudaq.spin.z(1) + 0.3 * cudaq.spin.x(2)
     - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(3) + 0.4 * cudaq.spin.x(0) * cudaq.spin.y(2)
     * cudaq.spin.z(3) + 0.1 * cudaq.spin.z(3))
H_WIDE = sum(cudaq.spin.z(w) * cudaq.spin.z(w + 1) for w in range(17)) + 0.5 * cudaq.spin.x(9)

GEN = np.random.default_rng(64)
THETA = GEN.uniform(-np.pi, np.pi, size=(3, 14))
GAMMAS, BETAS = GEN.uniform(0, 1, size=(3, 2)), GEN.uniform(0, 1, size=(3, 2))
THETA_WIDE = GEN.uniform(-np.pi, np.pi, size=72)

#: ``H`` and the fifth wire, for the five-qubit kernel; its rows from a generator of their
#: own, so that the draws above stay what they were.
H_FIVE = H + 0.25 * cudaq.spin.x(4) * cudaq.spin.z(1) - 0.15 * cudaq.spin.y(4)
THETA_CONTROLS = np.random.default_rng(65).uniform(-np.pi, np.pi, size=(3, 20))
#: ``under_controls``' twenty angles as ``under_controls_per_gate``'s twenty-five: a
#: rotation's angle as minus and plus its half, a u3's phases around its rotation.
PER_GATE = np.zeros((25, 20))
PER_GATE[np.arange(5), np.arange(5)] = 1.0
PER_GATE[20 + np.arange(5), 15 + np.arange(5)] = 1.0
for _first, _angle in ((5, 5), (7, 6), (9, 7), (13, 9), (17, 12)):
    PER_GATE[_first, _angle], PER_GATE[_first + 1, _angle] = -0.5, 0.5
for _at, _angle in ((11, 8), (12, 11), (15, 10), (16, 14), (19, 13)):
    PER_GATE[_at, _angle] = 1.0


def _report(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<44} {detail}")
    return ok


def _on(target: str, fn, option: str | None = None):
    """``fn()`` with ``target`` active, then back to cuqml at fp64."""
    if option:
        cudaq.set_target(target, option=option)
    else:
        cudaq.set_target(target)
    try:
        return fn()
    finally:
        cudaq.set_target("cuqml", option="fp64")


def _exact_gradient(kernel, h, args: list[list[float]]) -> np.ndarray:
    """CUDA-Q's ParameterShift over every argument, laid out as the torch path lays them."""
    widths = [len(a) for a in args]

    def cost(flat):
        parts, at = [], 0
        for w in widths:
            parts.append(list(flat[at:at + w]))
            at += w
        return cudaq.observe(kernel, h, *parts).expectation()

    flat = sum((list(a) for a in args), [])
    return np.array(cudaq.gradients.ParameterShift().compute(flat, cost, cost(flat)))


def _cuda(a) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float64, device="cuda")


def check_selection() -> bool:
    cudaq.set_target("cuqml")
    fp32 = (cudaq.get_target().simulator, cudaq.get_target().get_precision())
    cudaq.set_target("cuqml", option="fp64")
    fp64 = (cudaq.get_target().simulator, cudaq.get_target().get_precision())
    ok = (fp32 == ("cuqml_sv_fp32", cudaq.SimulationPrecision.fp32)
          and fp64 == ("cuqml_sv_fp64", cudaq.SimulationPrecision.fp64))
    return _report("option=fp64 selects the fp64 plugin", ok,
                   f"default {fp32[0]}, fp64 {fp64[0]} at {fp64[1]}")


def check_api_state() -> bool:
    got = np.array(cudaq.get_state(fixed_gates))
    ref = _on(REFERENCE, lambda: np.array(cudaq.get_state(fixed_gates), dtype=complex))
    d = float(np.abs(got - ref).max())
    return _report("cudaq.get_state: every construct",
                   got.dtype == np.complex128 and d < TOL,
                   f"max |cuqml - {REFERENCE}| = {d:.1e}, {got.dtype}")


def check_api_state_accessors() -> bool:
    """``cudaq.State``'s accessors at fp64, each against the same call on qpp-cpu.

    They read the plugin's published amplitudes, which are complex128 at fp64: an
    accessor still reading them as complex64 would return garbage, and one narrowing
    them would miss the bar by nine orders of magnitude.
    """
    a, b = list(THETA[0]), list(THETA[1])
    picks = [[1, 0, 1, 1], [0, 0, 0, 0]]

    # Fixed in place: the single amplitude read was of 0110, which is its own reverse, so a
    # read from the wrong end agreed with the reference. 0111 is not, as long as its
    # reverse is another amplitude of the reference state, which is checked; its reverse
    # is read on the target as well. And the picks were in sorted order, where a sorted
    # read passed: they are the other way round.
    def read():
        sa, sb = cudaq.get_state(layers, a), cudaq.get_state(layers, b)
        return (complex(sa.overlap(sb)), np.asarray(sa.amplitudes(picks), dtype=complex),
                complex(sa.amplitude([0, 1, 1, 1])), sa.num_qubits(),
                complex(sa.amplitude([1, 1, 1, 0])))

    got = read()
    ref = _on(REFERENCE, read)
    d = max(abs(got[0] - ref[0]), float(np.abs(got[1] - ref[1]).max()),
            abs(got[2] - ref[2]), abs(got[4] - ref[4]))
    if abs(ref[2] - ref[4]) < TOL:
        return _report("cudaq.State accessors", False,
                       "0111 and its reverse are one amplitude, so a reversed read passes")
    return _report("cudaq.State accessors", d < TOL and got[3] == ref[3],
                   f"overlap, amplitudes, amplitude: max |cuqml - {REFERENCE}| = "
                   f"{d:.1e}; num_qubits {got[3]}")


def check_api_observe() -> bool:
    th = list(THETA[0])
    got = cudaq.observe(layers, H, th).expectation()
    ref = _on(REFERENCE, lambda: cudaq.observe(layers, H, th).expectation())
    return _report("cudaq.observe: mixed Pauli strings", abs(got - ref) < TOL,
                   f"|cuqml - {REFERENCE}| = {abs(got - ref):.1e}")


def check_api_sample() -> bool:
    """Angles of 0 and pi make every shot the same outcome, so the counts match exactly."""
    xs = [np.pi, 0.0, np.pi]
    got = dict(cudaq.sample(flips, xs, shots_count=64).items())
    ref = _on(REFERENCE, lambda: dict(cudaq.sample(flips, xs, shots_count=64).items()))
    return _report("cudaq.sample: a deterministic outcome", got == ref,
                   f"cuqml {got}, {REFERENCE} {ref}")


def check_values_and_gradients(method: str) -> bool:
    """observe_batch at fp64, value and gradient, row by row against CUDA-Q."""
    p = _cuda(THETA).requires_grad_()
    got = cuqml.observe_batch(layers, H, p, diff_method=method)
    got.sum().backward()

    def reference():
        values = [cudaq.observe(layers, H, list(r)).expectation() for r in THETA]
        grads = [_exact_gradient(layers, H, [list(r)]) for r in THETA]
        return np.array(values), np.array(grads)

    rv, rg = _on(REFERENCE, reference)
    dv = float(np.abs(got.detach().cpu().numpy() - rv).max())
    dg = float(np.abs(p.grad.cpu().numpy() - rg).max())
    return _report(f"observe_batch fp64, {method}", got.dtype == torch.float64
                   and max(dv, dg) < TOL, f"value {dv:.1e}, gradient {dg:.1e} vs ParameterShift")


def check_through_controls() -> bool:
    """The adjoint through fixed gates under controls at fp64, value and gradient.

    The reverse sweep hands the generic controlled kernel each gate's conjugate transpose,
    a step verify/gradients.py checks gate by gate at fp32. This is the same step at the
    bar fp32 cannot meet, under each way the sweep stores its states: left to the tuner it
    would be whichever this machine timed faster.
    """
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    rows = THETA[:, :8]
    key = (len(rows), torch.float64)
    compiled = _torch_surface._program(through_controls, _cuda(rows), (8,),
                                       torch.float64).compiled
    names = autograd._feasible(compiled, *key)

    def reference():
        values = [cudaq.observe(through_controls, H, list(r)).expectation() for r in rows]
        grads = [_exact_gradient(through_controls, H, [list(r)]) for r in rows]
        return np.array(values), np.array(grads)

    rv, rg = _on(REFERENCE, reference)
    dv = dg = 0.0
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {key: name}
            p = _cuda(rows).requires_grad_()
            got = cuqml.observe_batch(through_controls, H, p)
            got.sum().backward()
            dv = max(dv, float(np.abs(got.detach().cpu().numpy() - rv).max()))
            dg = max(dg, float(np.abs(p.grad.cpu().numpy() - rg).max()))
    finally:
        compiled.__dict__.pop("_backward_choice", None)
    return _report("adjoint through controlled gates, fp64",
                   {"full", "checkpoint"} <= set(names) and max(dv, dg) < TOL,
                   f"value {dv:.1e}, gradient {dg:.1e} vs ParameterShift, over "
                   f"{', '.join(names)}")


def check_written_kernel() -> bool:
    """Two arguments and lifted angles, at fp64.

    ParameterShift on ``written`` itself would be no reference: each gamma feeds four
    gates, so its generator has more than two eigenvalues. ``written_per_gate`` is the
    same circuit with each angle its own parameter, where the rule is exact, and every
    angle is twice a gamma or a beta -- so d/dgamma is twice the sum over that gamma's
    gates. Exact on both sides, at the same bar as everything else.
    """
    g, b = _cuda(GAMMAS).requires_grad_(), _cuda(BETAS).requires_grad_()
    got = cuqml.observe_batch(written, H, g, b)
    got.sum().backward()
    mine = torch.cat([g.grad, b.grad], dim=1).cpu().numpy()

    def reference():
        values, grads = [], []
        for x, y in zip(GAMMAS, BETAS):
            values.append(cudaq.observe(written, H, list(x), list(y)).expectation())
            angles = [2.0 * v for layer in range(2)
                      for v in [x[layer]] * 4 + [y[layer]] * 4]
            per_gate = _exact_gradient(written_per_gate, H, [angles]).reshape(2, 2, 4)
            grads.append(2.0 * per_gate.sum(axis=2).T.ravel())  # [g0, g1, b0, b1]
        return np.array(values), np.array(grads)

    rv, rg = _on(REFERENCE, reference)
    dv = float(np.abs(got.detach().cpu().numpy() - rv).max())
    dg = float(np.abs(mine - rg).max())
    return _report("two arguments, computed angles, fp64", max(dv, dg) < TOL,
                   f"value {dv:.1e}, gradient {dg:.1e} vs ParameterShift, per gate")


def check_state_batch() -> bool:
    got = cuqml.get_state_batch(layers, _cuda(THETA)).cpu().numpy()
    ref = _on(REFERENCE, lambda: np.stack([np.array(cudaq.get_state(layers, list(r)),
                                                    dtype=complex) for r in THETA]))
    d = float(np.abs(got - ref).max())
    return _report("get_state_batch fp64", d < TOL, f"max |cuqml - {REFERENCE}| = {d:.1e}")


def check_sample_batch() -> bool:
    """Every row deterministic, so each of its shots is the one outcome CUDA-Q draws."""
    rows = [[np.pi, 0.0, 0.0], [0.0, np.pi, np.pi], [np.pi, np.pi, np.pi]]
    got = cuqml.sample_batch(flips, _cuda(rows), shots_count=32).cpu()
    want = _on(REFERENCE, lambda: [int(cudaq.sample(flips, r, shots_count=1)
                                       .most_probable(), 2) for r in rows])
    ok = all(bool((got[r] == want[r]).all()) for r in range(3))
    seen = [sorted(set(got[r].tolist())) for r in range(3)]
    return _report("sample_batch fp64: deterministic outcomes", ok,
                   f"{REFERENCE} gives {want}, cuqml's shots per row {seen}")


def check_layer() -> bool:
    """TorchLayer at fp64: the layer cast with .double(), its output and weight gradient."""
    layer = cuqml.TorchLayer(layers, (10,), [H]).cuda().double()
    x = _cuda(THETA[:, :4])
    out = layer(x).squeeze(-1)
    out.sum().backward()
    w = layer.weights.detach().cpu().numpy().ravel()

    def reference():
        values, grads = [], []
        for row in THETA[:, :4]:
            full = list(row) + list(w)
            values.append(cudaq.observe(layers, H, full).expectation())
            grads.append(_exact_gradient(layers, H, [full])[4:])
        return np.array(values), np.array(grads).sum(axis=0)

    rv, rg = _on(REFERENCE, reference)
    dv = float(np.abs(out.detach().cpu().numpy() - rv).max())
    dg = float(np.abs(layer.weights.grad.cpu().numpy().ravel() - rg).max())
    return _report("TorchLayer.double() at fp64", max(dv, dg) < TOL,
                   f"output {dv:.1e}, weight gradient {dg:.1e}")


def check_wide() -> bool:
    """Eighteen qubits against nvidia's fp64 option: state, value and gradient."""
    p = _cuda(THETA_WIDE).requires_grad_()
    state = cuqml.get_state_batch(wide, _cuda(THETA_WIDE)).cpu().numpy()
    value = cuqml.observe_batch(wide, H_WIDE, p)
    value.backward()

    def reference():
        s = np.array(cudaq.get_state(wide, list(THETA_WIDE)), dtype=complex)
        v = cudaq.observe(wide, H_WIDE, list(THETA_WIDE)).expectation()
        return s, v, _exact_gradient(wide, H_WIDE, [list(THETA_WIDE)])

    rs, rv, rg = _on("nvidia", reference, option="fp64")
    ds = float(np.abs(state - rs).max())
    dv = abs(float(value.detach()) - rv)
    dg = float(np.abs(p.grad.cpu().numpy() - rg).max())
    return _report("18 qubits vs nvidia fp64", max(ds, dv, dg) < TOL,
                   f"state {ds:.1e}, value {dv:.1e}, gradient {dg:.1e}")


def check_strategies() -> bool:
    """Every backward strategy fp64 can run gives the same gradient, to the bit."""
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    probe = _cuda([THETA_WIDE])
    compiled = _torch_surface._program(wide, probe, (72,), torch.float64).compiled
    names = autograd._feasible(compiled, 1, torch.float64)
    grads = {}
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {(1, torch.float64): name}
            runs = []
            for _ in range(2):
                p = _cuda(THETA_WIDE).requires_grad_()
                cuqml.observe_batch(wide, H_WIDE, p).backward()
                runs.append(p.grad.cpu().numpy())
            grads[name] = runs
    finally:
        compiled.__dict__.pop("_backward_choice", None)
    first = next(iter(grads.values()))[0]
    spread = max(float(np.abs(r - first).max()) for runs in grads.values() for r in runs)
    same = all(np.array_equal(r, runs[0]) for runs in grads.values() for r in runs)
    return _report(f"strategies agree, bit-identical ({', '.join(names)})",
                   "mega" not in names and same and spread < 1e-13,
                   f"max spread {spread:.1e}; the fused sweep is fp32-only")


def check_alternating() -> bool:
    """fp32, fp64, fp32, fp64 in one process: every run on its own build's session.

    Every build of the plugin drives one Python module, and each used to start its
    session once. After an fp64 run the fp32 build kept running on the fp64 session and
    read its complex128 amplitudes as complex64: a state came back with the wrong number
    of entries, and one that happened to fit would have been wrong numbers.
    """
    th = list(THETA[0])
    ref_state = _on(REFERENCE, lambda: np.array(cudaq.get_state(fixed_gates), dtype=complex))
    ref_value = _on(REFERENCE, lambda: cudaq.observe(layers, H, th).expectation())
    problems = []
    try:
        for option in ("fp32", "fp64", "fp32", "fp64"):
            cudaq.set_target("cuqml", option=option)
            state = np.array(cudaq.get_state(fixed_gates))
            value = cudaq.observe(layers, H, th).expectation()
            dtype, bar = ((np.complex128, TOL) if option == "fp64" else (np.complex64, 1e-5))
            if state.dtype != dtype or state.shape != ref_state.shape:
                problems.append(f"{option}: {state.dtype} {state.shape}")
                continue
            d = max(float(np.abs(state - ref_state).max()), abs(value - ref_value))
            if d > bar:
                problems.append(f"{option}: {d:.1e} off")
    finally:
        cudaq.set_target("cuqml", option="fp64")
    return _report("fp32 and fp64 alternating", not problems,
                   "; ".join(problems) if problems
                   else f"four runs, each its own dtype, each against {REFERENCE}")


def check_refusals() -> bool:
    ok = True
    f32 = torch.tensor(THETA, dtype=torch.float32, device="cuda")
    for name, call in (("observe_batch", lambda: cuqml.observe_batch(layers, H, f32)),
                       ("get_state_batch", lambda: cuqml.get_state_batch(layers, f32)),
                       ("sample_batch", lambda: cuqml.sample_batch(flips, f32[:, :3]))):
        try:
            call()
            ok &= _report(f"refused: float32 into {name} at fp64", False, "was accepted")
        except TypeError as e:
            msg = str(e)
            ok &= _report(f"refused: float32 into {name} at fp64",
                          "float32" in msg and "float64" in msg, " ".join(msg.split())[:60])
    try:
        cuqml.TorchLayer(layers, (10,), [H]).cuda()(_cuda(THETA[:, :4]))
        ok &= _report("refused: float32 TorchLayer at fp64", False, "was accepted")
    except TypeError as e:
        ok &= _report("refused: float32 TorchLayer at fp64", "float64" in str(e),
                      " ".join(str(e).split())[:60])
    cudaq.set_target("cuqml")
    try:
        cuqml.observe_batch(layers, H, _cuda(THETA))
        ok &= _report("refused: float64 into observe_batch at fp32", False, "was accepted")
    except TypeError as e:
        msg = str(e)
        ok &= _report("refused: float64 into observe_batch at fp32",
                      "float32" in msg and "float64" in msg, " ".join(msg.split())[:60])
    finally:
        cudaq.set_target("cuqml", option="fp64")
    return ok


def check_twice_refused() -> bool:
    """A second derivative is refused by name at fp64 as at fp32: ``observe_batch`` by
    either method and ``get_state_batch``, from the gradient differentiated directly and
    from ``torch.autograd.functional.hessian``, which returned zeros. Each must name its
    call, how its gradient was taken and the remedy that fits -- reverse mode on the
    tensor network, whose Hessians verify/tensornet.py holds to CUDA-Q's at this
    precision, or for a state the amplitudes a loss names there."""
    from torch.autograd import functional

    weights = _cuda(np.cos(np.arange(32) * 1.7))

    def state(p: torch.Tensor) -> torch.Tensor:
        return torch.view_as_real(cuqml.get_state_batch(layers, p)).reshape(-1) @ weights

    def direct(f):
        x = _cuda(THETA[0]).requires_grad_()
        (g,) = torch.autograd.grad(f(x), x, create_graph=True)
        return torch.autograd.grad(g.sum(), x)[0]

    ok = True
    for name, f, names in (
            ("observe_batch, adjoint", lambda p: cuqml.observe_batch(layers, H, p),
             ("cuqml.observe_batch", "adjoint sweep", "diff_method='adjoint'")),
            ("observe_batch, parameter-shift",
             lambda p: cuqml.observe_batch(layers, H, p, diff_method="parameter-shift"),
             ("cuqml.observe_batch", "parameter shift", "diff_method='adjoint'")),
            ("get_state_batch", state,
             ("cuqml.get_state_batch", "adjoint sweep", "amplitudes([...])"))):
        problems = []
        for route, call in (
                ("the gradient's gradient", lambda: direct(f)),
                ("torch's hessian", lambda: functional.hessian(f, _cuda(THETA[0])))):
            try:
                got = call()
                problems.append(f"{route} returned "
                                + ("zeros" if not bool(got.any()) else "values"))
            except RuntimeError as e:
                msg = " ".join(str(e).split())
                missing = [n for n in names + ("second derivative", "cuqml-tensornet")
                           if n not in msg]
                if missing:
                    problems.append(f"{route} does not name {missing}: {msg[:50]}")
        ok &= _report(f"twice refused: {name}", not problems,
                      "; ".join(problems) if problems else
                      "by name and with its remedy, directly and from torch's hessian")
    return ok


def check_under_controls() -> bool:
    """Rotations under two controls or more and u3 under one or more, at angles the
    kernel is given, at fp64: every surface, at the bar fp32 cannot meet.

    The state against cudaq.get_state, phase included. The value against cudaq.observe.
    The gradient by the adjoint, under each way the sweep stores its states, and by
    parameter shift, against CUDA-Q's ParameterShift taken on ``under_controls_per_gate``
    and carried back by the chain rule -- CUDA-Q's two-term rule is not exact on a
    rotation under controls, and is on that kernel, which is first seen to be the same
    state on qpp-cpu. Both again in a batch of one row. TorchLayer.double(), its output
    and its weight gradient. And sample_batch where the outcome is certain: rows in which
    the gates fire or do not.
    """
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    def exact(row) -> np.ndarray:
        """d/dtheta at ``row``: ParameterShift per gate, carried back by the chain rule."""
        per_gate = _exact_gradient(under_controls_per_gate, H_FIVE, [list(PER_GATE @ row)])
        return per_gate @ PER_GATE

    layer = cuqml.TorchLayer(under_controls, (15,), [H_FIVE]).cuda().double()
    weights = layer.weights.detach().cpu().numpy().ravel()
    layer_rows = [np.concatenate([row[:5], weights]) for row in THETA_CONTROLS]
    certain = [[np.pi, np.pi, np.pi, np.pi], [np.pi, 0.0, np.pi, np.pi],
               [np.pi, np.pi, 0.0, np.pi], [np.pi, np.pi, np.pi, 0.0]]

    def reference():
        states = np.stack([np.array(cudaq.get_state(under_controls, list(row)),
                                    dtype=complex) for row in THETA_CONTROLS])
        same = np.stack([np.array(cudaq.get_state(under_controls_per_gate,
                                                  list(PER_GATE @ row)), dtype=complex)
                         for row in THETA_CONTROLS])
        values = [cudaq.observe(under_controls, H_FIVE, list(row)).expectation()
                  for row in THETA_CONTROLS]
        layer = ([cudaq.observe(under_controls, H_FIVE, list(row)).expectation()
                  for row in layer_rows],
                 np.sum([exact(row)[5:] for row in layer_rows], axis=0))
        keys = [cudaq.sample(flips_under_controls, row, shots_count=1).most_probable()
                for row in certain]
        return (states, float(np.abs(states - same).max()), np.array(values),
                np.array([exact(row) for row in THETA_CONTROLS]), layer, keys)

    states, apart, values, grads, (layer_values, layer_grad), keys = _on(REFERENCE, reference)
    ok = _report("under controls: the per-gate kernel is the same", apart < 1e-12,
                 f"max |under_controls - per gate| on {REFERENCE} = {apart:.1e}")

    got = cuqml.get_state_batch(under_controls, _cuda(THETA_CONTROLS)).cpu().numpy()
    d = float(np.abs(got - states).max())
    ok &= _report("under controls: get_state_batch fp64", d < TOL,
                  f"max |cuqml - {REFERENCE}| = {d:.1e}")

    key = (len(THETA_CONTROLS), torch.float64)
    compiled = _torch_surface._program(under_controls, _cuda(THETA_CONTROLS), (20,),
                                       torch.float64).compiled
    names = autograd._feasible(compiled, *key)
    dv = dg = 0.0
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {key: name}
            p = _cuda(THETA_CONTROLS).requires_grad_()
            out = cuqml.observe_batch(under_controls, H_FIVE, p)
            out.sum().backward()
            dv = max(dv, float(np.abs(out.detach().cpu().numpy() - values).max()))
            dg = max(dg, float(np.abs(p.grad.cpu().numpy() - grads).max()))
    finally:
        compiled.__dict__.pop("_backward_choice", None)
    ok &= _report("under controls: observe_batch fp64, adjoint",
                  {"full", "checkpoint"} <= set(names) and max(dv, dg) < TOL,
                  f"value {dv:.1e}, gradient {dg:.1e} vs ParameterShift, per gate, over "
                  f"{', '.join(names)}")

    p = _cuda(THETA_CONTROLS).requires_grad_()
    out = cuqml.observe_batch(under_controls, H_FIVE, p, diff_method="parameter-shift")
    out.sum().backward()
    dv = float(np.abs(out.detach().cpu().numpy() - values).max())
    dg = float(np.abs(p.grad.cpu().numpy() - grads).max())
    ok &= _report("under controls: observe_batch fp64, parameter-shift",
                  max(dv, dg) < TOL, f"value {dv:.1e}, gradient {dg:.1e} vs ParameterShift, "
                  f"per gate")

    dv = dg = 0.0
    for method in ("adjoint", "parameter-shift"):
        p = _cuda(THETA_CONTROLS[:1]).requires_grad_()
        out = cuqml.observe_batch(under_controls, H_FIVE, p, diff_method=method)
        out.sum().backward()
        dv = max(dv, float(np.abs(out.detach().cpu().numpy() - values[:1]).max()))
        dg = max(dg, float(np.abs(p.grad.cpu().numpy() - grads[:1]).max()))
    ok &= _report("under controls: a batch of one, fp64", max(dv, dg) < TOL,
                  f"value {dv:.1e}, gradient {dg:.1e}, by either diff_method")

    out = layer(_cuda(THETA_CONTROLS[:, :5])).squeeze(-1)
    out.sum().backward()
    dv = float(np.abs(out.detach().cpu().numpy() - np.array(layer_values)).max())
    dg = float(np.abs(layer.weights.grad.cpu().numpy().ravel() - layer_grad).max())
    ok &= _report("under controls: TorchLayer.double()", max(dv, dg) < TOL,
                  f"output {dv:.1e}, weight gradient {dg:.1e}")

    shots = cuqml.sample_batch(flips_under_controls, _cuda(certain), shots_count=32).cpu()
    want = [int(k, 2) for k in keys]
    seen = [sorted(set(shots[r].tolist())) for r in range(len(certain))]
    return ok & _report("under controls: sample_batch fp64",
                        len(set(want)) == len(certain) and seen == [[w] for w in want],
                        f"{REFERENCE} gives {want}, cuqml's shots per row {seen}")


def check_fixed_fp64() -> bool:
    """Fixed arguments at fp64: an int that sizes a register and a bool that switches a
    branch, each changed and changed back, as one row with no batch axis and as a batch.
    Values, amplitudes, and gradients by ParameterShift, exact for these bare rotations,
    each against qpp-cpu at that value."""
    ok = True
    for kernel, values in ((fixed_count, (4, 5, 4)), (fixed_switch, (True, False, True))):
        for value in values:
            n = value if kernel is fixed_count else 4
            h = H_FIVE if n == 5 else H
            rows = THETA[:, :2 * n]

            def reference(kernel=kernel, value=value, h=h, rows=rows):
                def cost(t):
                    return cudaq.observe(kernel, h, value, list(t)).expectation()

                states = np.stack([np.array(cudaq.get_state(kernel, value, list(r)),
                                            dtype=complex) for r in rows])
                return (np.array([cost(r) for r in rows]), states,
                        np.array([cudaq.gradients.ParameterShift().compute(
                            list(r), cost, cost(r)) for r in rows]))

            want = _on(REFERENCE, reference)
            for shape, theta, pick in (("one row", rows[0], 0), ("a batch", rows, slice(None))):
                p = _cuda(theta).requires_grad_()
                got = cuqml.observe_batch(kernel, h, value, p)
                got.sum().backward()
                psi = cuqml.get_state_batch(kernel, value, _cuda(theta))
                apart = [float(np.abs(got.detach().cpu().numpy() - want[0][pick]).max()),
                         float(np.abs(psi.cpu().numpy() - want[1][pick]).max()),
                         float(np.abs(p.grad.cpu().numpy() - want[2][pick]).max())]
                shapes = (tuple(got.shape), tuple(psi.shape))
                right = (((), (2 ** n,)) if shape == "one row"
                         else ((len(rows),), (len(rows), 2 ** n)))
                ok &= _report(f"{kernel.name} at a fixed {value}: {shape}",
                              max(apart) < TOL and shapes == right,
                              f"value {apart[0]:.1e}, state {apart[1]:.1e}, gradient "
                              f"{apart[2]:.1e} vs ParameterShift; {shapes[1]}")
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    checks = [check_selection, check_api_state, check_api_state_accessors,
              check_api_observe, check_api_sample,
              lambda: check_values_and_gradients("adjoint"),
              lambda: check_values_and_gradients("parameter-shift"),
              check_written_kernel, check_state_batch, check_sample_batch, check_layer,
              check_wide, check_strategies, check_alternating, check_refusals,
              check_through_controls, check_twice_refused, check_under_controls,
              check_fixed_fp64]
    cudaq.set_target("cuqml", option="fp64")
    failures = 0
    for check in checks:
        try:
            failures += not check()
        except Exception as e:  # noqa: BLE001
            failures += 1
            _report(f"{getattr(check, '__name__', 'check')}: raised", False,
                    " ".join(str(e).split())[:110])
    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
