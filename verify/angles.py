#!/usr/bin/env python3
"""An angle a kernel computes from its arguments is the angle CUDA-Q computes.

    python verify/angles.py

Capture sees what a kernel emitted, not how, so ``rz(2 * gamma, q)`` or
``ry(sin(w) * x, q)`` used to be refused. Such arithmetic is now read out of the kernel's
own IR and run in torch over the whole batch. A wrong translation there would be a
quietly wrong angle -- section 8's worst case -- so every surface that reads angles is
compared here against CUDA-Q on qpp-cpu for the same arguments, and the gradients
against cudaq.gradients.CentralDifference, which knows nothing of the IR (section 5).

The kernels are chosen for what they make the translation do: QAOA's ``2 * gamma``
inside ``range(len(...))`` loops, which only unroll once argument lengths are written
into the IR; a function of one argument times another; an adjoint, which negates; a
multi-parameter gate with one parameter computed; and a bare angle among them, which
must still be read as the plain argument it is.

Capture runs a kernel at two points, and a kernel is not one circuit for every row because
two points agree. A branch on an argument, a loop it bounds, a qubit it picks or an angle
it rounds gives both points one circuit whenever they fall on the same side, so what
follows an argument's VALUE is read from the IR, and the last checks here hold that to
CUDA-Q on rows either side: refused by name where a batch has no one circuit to run,
lifted where the arithmetic has a translation, and never answered from the circuit one
row runs.

A register started from an argument's amplitudes is none of these. The targets take no
state from data, and a batched call says so in the words CUDA-Q's own call gets there.

To read an angle's arithmetic the kernel has to be straight-line code, and CUDA-Q's
unrolling, left to itself, leaves a loop of 50 iterations or more whole: a kernel that
computed an angle was refused from there on. The lift asks it for every loop it can
count, so the last checks hold loops of 50 to 600 iterations -- written three ways,
nested, beside a computed angle, across 60 qubits, at both precisions, on a batch of one
-- to CUDA-Q, for values and for gradients under both diff_methods, and the loop it still
cannot count to a refusal that says so. An angle carried round such a loop is as deep as
the loop is long, deeper than Python's stack: it is held to CUDA-Q as well, and so is the
same depth reached through loops under 50, which were always unrolled.

A kernel that calls another keeps the called kernel's gates out of its own IR, so an angle
``cudaq.adjoint`` negated on the way had nowhere to be read from, and the circuit a
fidelity is written as -- U(a), then U(b) undone -- was refused. Where no angle anywhere
is arithmetic on an argument such an angle is that argument negated, and capture's two
probes say which. The checks after those hold every way CUDA-Q hands an undone kernel
over to CUDA-Q's own answers, and what that reading cannot stand behind -- arithmetic in
a called kernel, rotations CUDA-Q hands over as one -- to a refusal by name. A
measurement in a called kernel is none of that: an expectation refuses it as it does
anywhere, and sample_batch and get_state_batch answer it as cudaq.sample and
cudaq.get_state do.

CUDA-Q does not always hand a simulator the gates a kernel writes: rotations about one
axis that meet on a qubit arrive as one, a constant one that is the identity not at all,
an exp_pauli as the rotations it is made of. The lift counted the written angles against
the delivered ones and refused a kernel where the two differed, which is five shapes of
valid kernel. It lines the two up now, qubit by qubit and operation by operation: what is
handed over on a qubit has to be what is written there, save rotations of one gate that
stand together, each delivered angle a run of them, every one summed in, as CUDA-Q sums
them, and told by its values at capture's probes. The last checks hold that to CUDA-Q:
the five shapes in every batched call, at both precisions; merges that cross between
qubits, on rows of both signs; kernels the count let through because what CUDA-Q dropped
it also added; sums at large angles, float for float; a rotation and its adjoint round a
gate CUDA-Q hands over as written. And they hold to a refusal by name, at every build, what
CUDA-Q may hand over instead and the probes need not tell: constants that cancel or come to
whole turns, a rotation and its adjoint, rotations merged across another gate -- the
kernels found answered wrong for such sums among them, and those of the
generic path, where such a sum read as an argument -- a sum of terms torch computes
otherwise than CUDA-Q, at fp64, and what two probes cannot line up, or CUDA-Q is not known
to do. Constants are told in rows of any length; on the generic path what stands before an
argument's rotation is read through calls, scopes and counted loops -- its constants in order,
whatever argument's rotation stands among them -- and refused by name where it cannot be read; a term the probes leave on either side of a gate that commutes
with its line is refused. And they hold what is not refused for it to CUDA-Q: constants no
argument's rotation meets, gates left out on a qubit no rotation acts on, and a generic
kernel with a constant rotation, which reads nothing past the IR walk every first call makes.

The count by line rests on the lines read being CUDA-Q's, and the last checks hold that to
CUDA-Q: a register allocated after a qubit a called kernel, a loop or a branch allocates, which
CUDA-Q numbers when it reaches it, after the kernel's own -- the sums the count missed there
refused, the kernels it refused for it answered; exp_pauli under cudaq.control, whose quarter
turns NVQIR leaves uncontrolled; lines held by what is read; branches CUDA-Q decides before the
kernel runs, on a remainder, a floor division, an `and`, an assignment either side; and a line
read otherwise than CUDA-Q runs it, with as many rotations either way, refused because each
rotation handed over has to be the one written there.

A kernel that rounds an angle to single precision -- np.float32 of a value, or arithmetic
CUDA-Q then runs in single precision -- had the rounding read as nothing, and was answered
at fp64 up to 6.7e-3 from CUDA-Q near 1e5. The last checks hold each form of it to CUDA-Q,
at fp64's bar, at every build, its angles built as CUDA-Q hands them over, and the
derivative at a rounded argument to CUDA-Q's ParameterShift of the kernel with its rounding
left out, at the argument rounded; a TorchLayer whose input is rounded, forward and
backward; and what cannot be rounded as CUDA-Q rounds it -- at fp64, a function the C
library computes otherwise than torch -- to a refusal by name.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import make_dataclass

import cuqml  # noqa: F401  -- before cudaq

import cudaq  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

#: fp32 state against a fp64 reference, as everywhere in verify/.
TOL = 1e-4
ROWS = 4
#: How many times one kernel text is built where a refusal must not rest on the probes
#: one build happens to draw.
BUILDS = 12


@cudaq.kernel
def qaoa(gammas: list[float], betas: list[float]):
    q = cudaq.qvector(3)
    h(q)
    for layer in range(len(gammas)):
        for i in range(2):
            x.ctrl(q[i], q[i + 1])
            rz(2.0 * gammas[layer], q[i + 1])
            x.ctrl(q[i], q[i + 1])
        for i in range(3):
            rx(2.0 * betas[layer], q[i])


@cudaq.kernel
def arithmetic(xs: list[float], w: list[float]):
    q = cudaq.qvector(2)
    ry(np.sin(w[1]) * xs[0], q[0])
    rz.adj(2.0 * xs[1], q[1])
    u3(xs[0], 2.0 * w[0], 0.5, q[0])
    for i in range(len(xs)):
        ry(xs[i] * w[i], q[i])
    rx(np.pi * xs[1], q[1])
    x.ctrl(q[0], q[1])
    ry(w[0], q[1])


@cudaq.kernel
def scaled(theta: list[float]):
    q = cudaq.qvector(2)
    ry(2.0 * theta[0], q[0])
    ry(0.5 * theta[1] + theta[2], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def flips(xs: list[float]):
    q = cudaq.qvector(2)
    rx(np.pi * xs[0], q[0])
    rx(np.pi * xs[1], q[1])
    mz(q)


@cudaq.kernel
def bare(xs: list[float]):
    q = cudaq.qvector(2)
    ry(xs[0], q[0])
    rz(xs[1], q[1])


@cudaq.kernel
def ceiled(xs: list[float]):
    q = cudaq.qubit()
    ry(np.ceil(xs[0]), q)


@cudaq.kernel
def remainder(xs: list[float]):
    q = cudaq.qubit()
    ry(xs[0] % 2.0, q)


# Fixed in place, the docstring below with the checks that use the kernel. A rotation
# under two controls was a gate the state vector built only from the matrix CUDA-Q
# attaches. It now takes an argument's angle per row, under as many controls as a
# rotation's kernels carry, so ``held`` says what it has become, and ``held_past`` is the
# gate that is held in a matrix still: the same one under five. At a fixed angle the gate
# is the one matrix it was, which ``held_constant`` goes on saying.
@cudaq.kernel
def held(xs: list[float]):
    """An argument's angle on a rotation under two controls, which the state vector held
    in the matrix CUDA-Q attaches until it took such an angle per row."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    rx.ctrl(xs[0], q[0], q[1], q[2])


@cudaq.kernel
def held_constant(xs: list[float]):
    """The same gate at a fixed angle: one matrix serves every row."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    rx.ctrl(0.7, q[0], q[1], q[2])
    ry(xs[0], q[0])


@cudaq.kernel
def held_past(xs: list[float]):
    """``held``'s gate under five controls, one more than a rotation's kernels carry: the
    state vector can build it only from the matrix CUDA-Q attaches."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); x(q[2]); x(q[3]); x(q[4]); ry(xs[1], q[5])
    rx.ctrl(xs[0], q[0], q[1], q[2], q[3], q[4], q[5])


@cudaq.kernel
def held_past_u3(xs: list[float]):
    """A u3 under five controls, two of its three angles the arguments'."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); x(q[2]); x(q[3]); x(q[4]); ry(xs[1], q[5])
    u3.ctrl(xs[0], 0.3, xs[1], q[0], q[1], q[2], q[3], q[4], q[5])


@cudaq.kernel
def held_constant_u3(xs: list[float]):
    """``held_constant`` with a u3 under one control at three fixed angles, and a phase
    under two at another."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    u3.ctrl(0.7, -0.4, 1.1, q[0], q[2])
    r1.ctrl(0.9, q[2], q[0], q[1])
    ry(xs[0], q[0])


@cudaq.kernel
def held_beside_moved(xs: list[float]):
    """Fixed angles under controls beside the arguments' on the same gates: a rotation
    under two controls and a u3 under one, each written once at fixed angles and once at
    angles a batch moves."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    rx.ctrl(0.7, q[0], q[1], q[2])
    rx.ctrl(xs[0], q[1], q[2], q[0])
    u3.ctrl(0.7, -0.4, 1.1, q[0], q[2])
    u3.ctrl(xs[1], 0.5, xs[0], q[2], q[1])


# Fixed in place, the docstring below. It said the fixed angle "has to be a slot for the two
# to line up": the lift counted the IR's angles against the slots. It lines them up with
# every angle CUDA-Q handed over now, a slot's or not, and takes the fixed one for the
# constant the IR writes.
@cudaq.kernel
def held_beside_computed(xs: list[float]):
    """A fixed angle under two controls beside an angle the kernel computes: the IR
    writes both, and the fixed one is a constant there, which needs no slot."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    ry.ctrl(1.0, q[0], q[1], q[2])
    rx.adj(xs[0], q[0])


@cudaq.kernel
def computed_under_controls(xs: list[float]):
    """Angles the kernel computes, on the gates that take one per row under controls: a
    rotation under two, and u3 under one with a bare angle, a computed one and a fixed
    one, which are three operands to the IR and have to be three slots in its order."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    ry.ctrl(2.0 * xs[0], q[1], q[0], q[2])
    u3.ctrl(xs[1], np.sin(xs[0]) + xs[1], 0.5, q[2], q[0])
    rz.ctrl(xs[0] * xs[1], q[0], q[2], q[1])


@cudaq.kernel
def callee(q: cudaq.qubit, a: float):
    ry(2.0 * a, q)


@cudaq.kernel
def caller(xs: list[float]):
    q = cudaq.qubit()
    callee(q, xs[0])


H2 = cudaq.spin.z(0) * cudaq.spin.z(1) + 0.4 * cudaq.spin.x(0) - 0.3 * cudaq.spin.y(1)
H3 = H2 + 0.2 * cudaq.spin.z(2) * cudaq.spin.x(1)


def _report(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<40} {detail}")
    return ok


def _against_cudaq(label, kernel, h, args, rule=cudaq.gradients.CentralDifference,
                   bar=TOL) -> bool:
    """Values row by row against cudaq.observe inside ``bar``, gradients against CUDA-Q's
    ``rule`` inside TOL."""
    # Fixed in place: ``rule`` is new, and CentralDifference without it, as before. A kernel
    # that rounds an argument to single precision is a staircase to a difference of two
    # points 1e-4 apart, which then measures the rounding; ParameterShift, CUDA-Q's as well
    # and as blind to the IR, takes its two points a quarter turn apart. So is ``bar``, and
    # TOL without it, as before: ``check_moved_not_computed`` holds fp64 values to 1e-10.
    leaves = [a.cuda().requires_grad_() for a in args]
    got = cuqml.observe_batch(kernel, h, *leaves)
    got.sum().backward()
    widths = [a.shape[1] for a in args]

    def row(r):
        return [a[r].double().tolist() for a in args]

    def objective(flat):
        parts, at = [], 0
        for n in widths:
            parts.append(flat[at:at + n])
            at += n
        return cudaq.observe(kernel, h, *parts).expectation()

    cudaq.set_target("qpp-cpu")
    try:
        ref = torch.tensor([cudaq.observe(kernel, h, *row(r)).expectation()
                            for r in range(ROWS)], dtype=torch.float64)
        cd = torch.tensor([rule().compute(
            sum(row(r), []), objective, objective(sum(row(r), [])))
            for r in range(ROWS)], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    mine = torch.cat([leaf.grad.double().cpu() for leaf in leaves], dim=1)
    dv = (got.detach().double().cpu() - ref).abs().max().item()
    dg = (mine - cd).abs().max().item()
    return (_report(f"{label}: value", dv < bar, f"max |cuqml - cudaq.observe| = {dv:.2e}")
            & _report(f"{label}: gradient", dg < TOL,
                      f"max |cuqml - {rule.__name__}| = {dg:.2e}"))


def check_qaoa() -> bool:
    g = torch.Generator().manual_seed(1)
    return _against_cudaq("2*gamma in range(len) loops", qaoa, H3,
                          [torch.randn(ROWS, 2, generator=g), torch.randn(ROWS, 2, generator=g)])


def check_arithmetic() -> bool:
    g = torch.Generator().manual_seed(2)
    return _against_cudaq("sin, product, adjoint, u3, pi*x", arithmetic, H2,
                          [torch.randn(ROWS, 2, generator=g), torch.randn(ROWS, 2, generator=g)])


def check_state() -> bool:
    g = torch.Generator().manual_seed(3)
    theta = torch.randn(ROWS, 3, generator=g)
    got = cuqml.get_state_batch(scaled, theta.cuda()).cpu().to(torch.complex128)
    cudaq.set_target("qpp-cpu")
    try:
        ref = torch.from_numpy(np.stack([np.array(cudaq.get_state(
            scaled, theta[r].double().tolist()), dtype=complex) for r in range(ROWS)]))
    finally:
        cudaq.set_target("cuqml")
    d = (got - ref).abs().max().item()
    return _report("get_state_batch: amplitudes", d < TOL,
                   f"max |cuqml - cudaq.get_state| = {d:.2e}")


def check_sample() -> bool:
    xs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    got = cuqml.sample_batch(flips, xs.cuda(), shots_count=16).cpu()
    cudaq.set_target("qpp-cpu")
    try:
        want = [int(cudaq.sample(flips, xs[r].double().tolist(), shots_count=16)
                    .most_probable(), 2) for r in range(4)]
    finally:
        cudaq.set_target("cuqml")
    ok = all(bool((got[r] == want[r]).all()) for r in range(4))
    # On a failure the detail says what cuqml returned, not the success sentence.
    seen = [sorted(set(got[r].tolist())) for r in range(4)]
    return _report("sample_batch: outcomes", ok,
                   f"every shot of every row matches cudaq.sample ({want})" if ok
                   else f"cudaq.sample gives {want}, cuqml's shots per row {seen}")


def check_layer() -> bool:
    """TorchLayer, whose refusal of an unread column must count arithmetic reads."""
    torch.manual_seed(4)
    layer = cuqml.TorchLayer(scaled, (1,), [H2]).cuda()
    x = torch.randn(ROWS, 2)
    got = layer(x.cuda()).detach().double().cpu().squeeze(-1)
    w = layer.weights.detach().double().cpu().tolist()
    cudaq.set_target("qpp-cpu")
    try:
        ref = torch.tensor([cudaq.observe(scaled, H2, x[r].double().tolist() + w)
                            .expectation() for r in range(ROWS)], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    d = (got - ref).abs().max().item()
    return _report("TorchLayer: forward", d < TOL, f"max |cuqml - cudaq.observe| = {d:.2e}")


def check_generic_path_untouched() -> bool:
    """A kernel whose angles are all bare is never lifted: its angles stay the gather they
    always were."""
    # Fixed in place. This said such a kernel "never enters the IR at all", which stopped
    # being so when capture began reading every kernel's IR for what follows its arguments'
    # values. What is checked -- that no lifted function is attached to the program, so a
    # call runs what it ran -- is unchanged.
    cuqml.observe_batch(bare, cudaq.spin.z(0), torch.randn(ROWS, 2, device="cuda"))
    program = next(p for key, p in cuqml._torch._PROGRAMS.items() if key[0] is bare)
    return _report("bare angles: no lift", program.lifted is None,
                   "read by the gather alone, as before")


def _refusals(kernel, h, args, needles: tuple[str, ...]) -> tuple[int, str]:
    """Build ``kernel``'s text ``BUILDS`` times over, each build a kernel of its own whose
    capture draws its own probes, and count the builds refused naming every needle. With
    the count, what a build that was not said -- or, where all were, the refusal."""
    said = []
    for _ in range(BUILDS):
        try:
            cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), h, *args)
            said.append("was accepted")
        except Exception as e:  # noqa: BLE001
            said.append(" ".join(str(e).split()))
    other = [msg for msg in said if not all(needle in msg for needle in needles)]
    return BUILDS - len(other), (other or said)[0]


def check_refusals() -> bool:
    cases = [("ceil, which has no derivative", ceiled, "'math.ceil'"),
             ("a remainder", remainder, "'arith.remf'"),
             ("a called kernel's angle", caller, "calls another kernel")]
    # Fixed in place. Each case was built once, and one build was refused or not by where
    # capture's fixed-seed generator stood when it drew that kernel's two probes: xs[0] in
    # (0.1, 3.0) rounds up to one integer at both of them one time in three, and is its
    # own remainder by 2.0 whenever both are under 2.0, and the angle was then filed as a
    # constant, or as the argument, and the kernel accepted. Each case is now built BUILDS
    # times from the same text, every build drawing probes of its own, and has to be
    # refused by name at all of them.
    ok = True
    for label, kernel, needle in cases:
        refused, said = _refusals(kernel, cudaq.spin.z(0),
                                  [torch.randn(ROWS, 1, device="cuda")], (needle,))
        ok &= _report(f"refused: {label}", refused == BUILDS,
                      f"{refused} of {BUILDS} builds; {said[:50]}")
    return ok


def check_angle_held_by_a_matrix() -> bool:
    """An argument's angle that the state vector can hold only in a fixed matrix.

    It used to be accepted: every row got capture's probe angle and a zero gradient, with
    no error, because the matrix CUDA-Q attaches to the gate holds one call's angles. It is
    refused now, on every surface that captures. A constant angle on the same gate is one
    matrix for every row and still runs; and cudaq.observe, which builds the gate per call,
    is untouched.
    """
    # Fixed in place. The gate this was written on, rx under two controls, is no longer
    # one the state vector can hold only in a matrix: it takes an argument's angle per row
    # there, as rx, ry, rz, r1 and u3 do under up to four controls. So the refusal is
    # checked where it still stands, on ``held_past``, the same gate under five, and on a
    # u3 under five -- by name, the gate's, its controls' and the four that are carried
    # -- and ``held``, where this checked the refusal, is checked against CUDA-Q instead:
    # values and gradients, and the state.
    ok = True
    x = torch.rand(ROWS, 2) * 2 - 1
    for what, gate, kernel in (("a held angle", "rx", held_past),
                               ("a held angle of u3", "u3", held_past_u3)):
        calls = (("observe_batch", lambda: cuqml.observe_batch(kernel, H3, x.cuda())),
                 ("get_state_batch", lambda: cuqml.get_state_batch(kernel, x.cuda())),
                 ("sample_batch", lambda: cuqml.sample_batch(kernel, x.cuda())))
        for name, call in calls:
            try:
                call()
                ok &= _report(f"refused: {what}, {name}", False, "was accepted")
            except Exception as e:  # noqa: BLE001
                msg = " ".join(str(e).split())
                ok &= _report(f"refused: {what}, {name}", f"'{gate}'" in msg
                              and "5 control" in msg and "at most 4 controls" in msg, msg[:72])
    ok &= _against_cudaq("an angle under two controls", held, H3, [x])
    got = cuqml.get_state_batch(held, x.cuda()).cpu().to(torch.complex128)
    cudaq.set_target("qpp-cpu")
    try:
        want = torch.from_numpy(np.stack([np.array(cudaq.get_state(
            held, x[r].double().tolist()), dtype=complex) for r in range(ROWS)]))
    finally:
        cudaq.set_target("cuqml")
    d = (got - want).abs().max().item()
    ok &= _report("an angle under two controls: amplitudes", d < TOL,
                  f"max |cuqml - cudaq.get_state| = {d:.2e}")
    ok &= _against_cudaq("a constant held angle", held_constant, H3, [x])
    row = x[0].double().tolist()
    cudaq.set_target("qpp-cpu")
    try:
        ref = cudaq.observe(held, H3, row).expectation()
    finally:
        cudaq.set_target("cuqml")
    d = abs(cudaq.observe(held, H3, row).expectation() - ref)
    return ok & _report("cudaq.observe on a held angle", d < TOL,
                        f"max |cuqml - qpp-cpu| = {d:.2e}")


def check_shift_beside_a_held_angle() -> bool:
    """Parameter shift on a kernel with a held constant angle. The state vector keeps that
    gate in its matrix and allocates it no slot, so it must take no shift rule there; the
    tensor network makes it a tensor of its angle, a slot, so it must take one. On each
    target, the gradient against the state vector's adjoint."""
    x = torch.rand(ROWS, 2) * 2 - 1

    def grad(target: str, method: str) -> torch.Tensor:
        cudaq.set_target(target)
        leaf = x.cuda().requires_grad_()
        cuqml.observe_batch(held_constant, H3, leaf, diff_method=method).sum().backward()
        return leaf.grad.cpu()

    ok = True
    try:
        want = grad("cuqml", "adjoint")
        for target in ("cuqml", "cuqml-tensornet"):
            d = float((grad(target, "parameter-shift") - want).abs().max())
            ok &= _report(f"parameter shift beside a held angle, {target}", d < TOL,
                          f"max |shift - adjoint| = {d:.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


# ---- what follows an argument's VALUE ---------------------------------------------------

#: Rows either side of every step below: the first argument under 4.0, over it and under
#: zero; the second over 4.0 twice and under zero once. Every kernel steps at 4.0 or
#: beyond, past both of capture's probes wherever its generator stands -- they are drawn
#: from (0.1, 3.0) -- so two captures of it agree and say nothing.
SIDES = torch.tensor([[0.7, 1.0], [0.7, 5.0], [2.9, -1.0], [5.5, 2.0], [-3.0, 6.5]])
#: How far CUDA-Q's rows must stand from the circuit one row runs for the premise to hold.
PREMISE = 0.1
#: An observable every kernel below moves: the first qubit's angle through its cosine and,
#: past the CNOT, through its sine -- with the sign under which a growing angle moves both
#: terms one way -- and the second qubit through whatever it was given.
H_SIDES = (cudaq.spin.z(0) + 0.5 * cudaq.spin.z(1)
           - 0.3 * cudaq.spin.x(0) * cudaq.spin.x(1))
#: Captured from Python by the kernels that say so: a loop bound, a switch and a scale.
REPEATS, BRANCHING, STRETCH = 2, False, 0.5


#: Two angles and, beside them, how many qubits take the first. Made by call, its field
#: types given as types: a class statement's are text under this module's postponed
#: annotations, and CUDA-Q reads a dataclass's field types as types.
Turns = make_dataclass("Turns", [("count", int), ("first", float), ("second", float)],
                       slots=True)


@cudaq.kernel
def branches(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if theta[1] > 4.0:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def three_arms(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if 2.0 * theta[1] + theta[0] > 9.0:
        x(q[1])
    elif theta[1] < 0.0:
        h(q[1])
    else:
        z(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def loops_while(theta: list[float]):
    q = cudaq.qvector(2)
    left = theta[1]
    while left > 3.5:
        ry(theta[0], q[0])
        left = left - 2.0
    x.ctrl(q[0], q[1])


@cudaq.kernel
def loops_for(theta: list[float]):
    q = cudaq.qvector(2)
    for _ in range(int(theta[1] / 4.0)):
        ry(theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def sizes(theta: list[float]):
    q = cudaq.qvector(2 + int(theta[1] / 4.0))
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def picks(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[int(theta[1] / 4.0)])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rounds_up(theta: list[float]):
    q = cudaq.qvector(2)
    ry(np.ceil(theta[0] / 4.0), q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rounds_down(theta: list[float]):
    q = cudaq.qvector(2)
    ry(np.floor(theta[0] / 4.0), q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def truncates(theta: list[float]):
    q = cudaq.qvector(2)
    ry(int(theta[0] / 4.0), q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def compares(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0] > 4.0, q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def wraps(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0] % 4.0, q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def flips_above(q: cudaq.qubit, a: float):
    if a > 4.0:
        x(q)


@cudaq.kernel
def calls_a_branch(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    flips_above(q[1], theta[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rounded(q: cudaq.qubit, a: float):
    ry(np.ceil(a / 4.0), q)


@cudaq.kernel
def calls_a_rounding(theta: list[float]):
    q = cudaq.qvector(2)
    rounded(q[0], theta[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def writes_into(a: list[float], x: float):
    a[0] = np.ceil(x / 4.0)


@cudaq.kernel
def reads_back(theta: list[float]):
    q = cudaq.qvector(2)
    kept = [0.0, 0.0]
    writes_into(kept, theta[0])
    ry(kept[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def overwrites(theta: list[float]):
    q = cudaq.qvector(2)
    theta[0] = np.ceil(theta[0] / 4.0)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def branches_on_a_float(a: float, b: float):
    q = cudaq.qvector(2)
    ry(a, q[0])
    if b > 4.0:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rounds_a_float(a: float, b: float):
    q = cudaq.qvector(2)
    ry(np.ceil(a / 4.0), q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def branches_on_a_second(xs: list[float], ws: list[float]):
    q = cudaq.qvector(2)
    ry(xs[0], q[0])
    if ws[0] > 4.0:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def written(a: list[float]):
    """Every kernel above, written the way its refusal says: one circuit, its angles
    computed in torch and passed in. ``a[1]`` at pi is the X a branch applies and at zero
    is no gate; ``a[2]`` is a rotation on the second qubit, a quarter turn where a branch
    applies H to it, which is the same state from |0>."""
    q = cudaq.qvector(2)
    ry(a[0], q[0])
    rx(a[1], q[1])
    ry(a[2], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def taken(theta: list[float]):
    """``branches`` where it takes its branch."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def skipped(theta: list[float]):
    """``branches`` where it does not."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def magnitude(xs: list[float]):
    """sqrt(x * x): the argument's own value wherever it is positive, which is wherever
    capture's probes fall, and its negative below zero."""
    q = cudaq.qvector(2)
    ry(np.sqrt(xs[0] * xs[0]), q[0])
    rx(xs[1], q[1])


@cudaq.kernel
def saturates(xs: list[float]):
    """atan(1e30 * x): a quarter turn wherever capture's probes fall, to the last bit, and
    the opposite quarter turn below zero."""
    q = cudaq.qvector(2)
    ry(np.arctan(1.0e30 * xs[0]), q[0])
    rx(xs[1], q[1])


@cudaq.kernel
def captures(theta: list[float]):
    """A loop bound the kernel captured from Python, and a switch it captured, off, over a
    branch on an argument that no row then takes."""
    q = cudaq.qvector(2)
    for i in range(REPEATS):
        ry(theta[i], q[i])
    if BRANCHING:
        if theta[1] > 4.0:
            x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def stretched(theta: list[float]):
    """An angle computed from a scale the kernel captured from Python."""
    q = cudaq.qvector(2)
    ry(STRETCH * theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows(theta: list[float]):
    """An argument rounded to single precision on its way to a gate."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(np.float32(theta[1]), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def pairs(theta: list[float]):
    q = cudaq.qvector(2)
    pair = (theta[0], theta[1])
    ry(pair[0], q[0])
    rx(pair[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def packs(theta: list[float]):
    """A dataclass of two arguments and, beside them, the loop bound an integer is."""
    q = cudaq.qvector(2)
    turns = Turns(2, theta[0], theta[1])
    for i in range(turns.count):
        ry(turns.first, q[i])
    rx(turns.second, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def takes_a_pair(q: cudaq.qview, pair: tuple[float, float]):
    ry(pair[0], q[0])
    rx(pair[1], q[1])


@cudaq.kernel
def hands_on_a_pair(theta: list[float]):
    q = cudaq.qvector(2)
    takes_a_pair(q, (theta[0], theta[1]))
    x.ctrl(q[0], q[1])


@cudaq.kernel
def branches_through_a_tuple(theta: list[float]):
    q = cudaq.qvector(2)
    pair = (theta[0], theta[1])
    ry(pair[0], q[0])
    if pair[1] > 4.0:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def held_saturating(xs: list[float]):
    """``held``'s gate at ``saturates``' angle: one number wherever capture's probes fall,
    which the state vector would hold in the matrix of one call, and another below zero."""
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(xs[1], q[2])
    rx.ctrl(np.arctan(1.0e30 * xs[0]), q[0], q[1], q[2])


@cudaq.kernel
def held_past_saturating(xs: list[float]):
    """``held_past``'s gate at the same angle: under five controls the state vector holds
    it in the matrix of one call still."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); x(q[2]); x(q[3]); x(q[4]); ry(xs[1], q[5])
    rx.ctrl(np.arctan(1.0e30 * xs[0]), q[0], q[1], q[2], q[3], q[4], q[5])


@cudaq.kernel
def starts_from(amplitudes: list[float], w: list[float]):
    """A register started from the amplitudes an argument holds."""
    q = cudaq.qvector(amplitudes)
    ry(w[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def starts_from_a_list(theta: list[float]):
    """A register started from amplitudes computed from an argument."""
    q = cudaq.qvector([np.cos(theta[0]), 0.0, 0.0, np.sin(theta[0])])
    ry(theta[1], q[0])


def _three(t: torch.Tensor, *angles) -> torch.Tensor:
    """``written``'s three angles a row, each a column of the batch or one number for all."""
    return torch.stack([torch.as_tensor(a, dtype=t.dtype, device=t.device).expand(len(t))
                        for a in (*angles, 0.0, 0.0)[:3]], dim=1)


def _above(v: torch.Tensor) -> torch.Tensor:
    return (v > 4.0).to(v.dtype)


#: Each construct: the kernel, the columns of a row it reads the value of, what its
#: refusal names, and the same computation in torch, as ``written``'s angles.
_DEPENDENT = [
    ("if on a comparison", branches, (1,), ("a branch",),
     lambda t: _three(t, t[:, 0], torch.pi * _above(t[:, 1]))),
    ("if / elif / else on arithmetic", three_arms, (0, 1), ("a branch",),
     lambda t: _three(t, t[:, 0], torch.pi * (2.0 * t[:, 1] + t[:, 0] > 9.0),
                      torch.pi / 2 * ((2.0 * t[:, 1] + t[:, 0] <= 9.0) & (t[:, 1] < 0.0)))),
    ("a while loop", loops_while, (1,), ("a loop bound",),
     lambda t: _three(t, t[:, 0] * torch.ceil((t[:, 1] - 3.5) / 2.0).clamp(min=0.0))),
    ("a loop bound from int()", loops_for, (1,), ("a loop bound",),
     lambda t: _three(t, t[:, 0] * torch.trunc(t[:, 1] / 4.0).clamp(min=0.0))),
    ("a qubit count from int()", sizes, (1,), ("the number of qubits",),
     lambda t: _three(t, t[:, 0])),
    ("a qubit index from int()", picks, (1,), ("the qubit a gate acts on",),
     lambda t: _three(t, t[:, 0] * (torch.trunc(t[:, 1] / 4.0) == 0), 0.0,
                      t[:, 0] * (torch.trunc(t[:, 1] / 4.0) == 1))),
    ("np.ceil in an angle", rounds_up, (0,), ("'math.ceil'",),
     lambda t: _three(t, torch.ceil(t[:, 0] / 4.0), t[:, 1])),
    ("np.floor in an angle", rounds_down, (0,), ("'math.floor'",),
     lambda t: _three(t, torch.floor(t[:, 0] / 4.0), t[:, 1])),
    ("int() in an angle", truncates, (0,), ("converts an angle to i64",),
     lambda t: _three(t, torch.trunc(t[:, 0] / 4.0), t[:, 1])),
    ("a comparison as an angle", compares, (0,), ("'arith.cmpf'",),
     lambda t: _three(t, _above(t[:, 0]), t[:, 1])),
    ("a remainder in an angle", wraps, (0,), ("'arith.remf'",),
     lambda t: _three(t, torch.fmod(t[:, 0], 4.0), t[:, 1])),
    ("a branch in a called kernel", calls_a_branch, (1,), ("a branch", "'flips_above'"),
     lambda t: _three(t, t[:, 0], torch.pi * _above(t[:, 1]))),
    ("np.ceil in a called kernel", calls_a_rounding, (0,), ("calls another kernel",),
     lambda t: _three(t, torch.ceil(t[:, 0] / 4.0), t[:, 1])),
    ("np.ceil a called kernel writes back", reads_back, (0,), ("calls another kernel",),
     lambda t: _three(t, torch.ceil(t[:, 0] / 4.0), t[:, 1])),
    ("np.ceil written over its argument", overwrites, (0,), ("overwrites one of its own",),
     lambda t: _three(t, torch.ceil(t[:, 0] / 4.0), t[:, 1])),
    ("a branch on a float argument", branches_on_a_float, (1,), ("a branch",),
     lambda t: _three(t, t[:, 0], torch.pi * _above(t[:, 1]))),
    ("np.ceil of a float argument", rounds_a_float, (0,), ("'math.ceil'",),
     lambda t: _three(t, torch.ceil(t[:, 0] / 4.0), t[:, 1])),
    ("a branch on a second list", branches_on_a_second, (1,), ("a branch",),
     lambda t: _three(t, t[:, 0], torch.pi * _above(t[:, 1]))),
]


def _arguments(kernel, rows):
    """A ``(rows, 2)`` block, or one row of it as a list, as ``kernel``'s own arguments:
    all of it for one ``list[float]``, a column each for two arguments."""
    kinds = list(kernel.kernelFunction.__annotations__.values())  # as written: strings
    if len(kinds) == 1:
        return [rows]
    if isinstance(rows, list):
        return [rows[i] if kind == "float" else [rows[i]] for i, kind in enumerate(kinds)]
    return [rows[:, i] if kind == "float" else rows[:, i:i + 1]
            for i, kind in enumerate(kinds)]


def _dependent(label, kernel, reads, needles, angles) -> bool:
    """One construct on rows either side of its step: the premise from CUDA-Q, the refusal
    on both targets at every build, and the remedy the refusal gives, against CUDA-Q.
    Leaves the last target it ran on selected."""
    theta = SIDES.cuda()
    rows = SIDES.double().tolist()  # afresh: a kernel may write to what it is given
    # The first row's circuit at this row's other arguments: this row, with the columns
    # the construct reads set to the first row's.
    first = [[rows[0][c] if c in reads else v for c, v in enumerate(row)] for row in rows]
    cudaq.set_target("qpp-cpu")
    want, one = (torch.tensor([cudaq.observe(kernel, H_SIDES, *_arguments(kernel, row))
                               .expectation() for row in at], dtype=torch.float64)
                 for at in (rows, first))
    widths = {np.array(cudaq.get_state(kernel, *_arguments(kernel, row))).size
              for row in rows}
    apart = (want - one).abs().max().item()
    ok = _report(f"{label}: premise", apart > PREMISE or len(widths) > 1,
                 f"max |cudaq.observe - the first row's circuit| = {apart:.2f}"
                 + (f", widths {sorted(widths)}" if len(widths) > 1 else ""))
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target)
        refused, said = _refusals(kernel, H_SIDES, _arguments(kernel, theta),
                                  (f"'{kernel.name}'", *needles))
        ok &= _report(f"{label}: refused, {target}", refused == BUILDS,
                      f"{refused} of {BUILDS} builds; {said[:44]}")
        d = (cuqml.observe_batch(written, H_SIDES, angles(theta)).double().cpu()
             - want).abs().max().item()
        ok &= _report(f"{label}: in torch, {target}", d < TOL,
                      f"max |cuqml - cudaq.observe| = {d:.2e}")
    return ok


def check_value_dependence() -> bool:
    """A circuit that follows the VALUE of an argument, where two probes cannot see it to.

    For each construct, on rows either side of its step:

    the premise, from CUDA-Q alone and measured each run -- cudaq.observe on qpp-cpu gives
    the rows values, or cudaq.get_state a width, that the circuit the first row runs does
    not give them at their own remaining arguments, so no one circuit is the kernel;

    the refusal -- on both targets, at every one of ``BUILDS`` builds of the same text, by
    name: the kernel's, and what in it follows the argument;

    and the remedy the refusal gives -- the same computation as one circuit whose angles
    are computed in torch, ``written``, agrees with CUDA-Q's rows on both targets.
    """
    theta = SIDES.cuda()
    ok = True
    try:
        for construct in _DEPENDENT:
            ok &= _dependent(*construct)
        # The refusal's other remedy, once: a kernel per branch, the batch split between.
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(branches, H_SIDES, row).expectation()
                             for row in SIDES.double().tolist()])
        cudaq.set_target("cuqml")
        over = theta[:, 1] > 4.0
        got = torch.empty(len(theta), dtype=theta.dtype, device=theta.device)
        got[over] = cuqml.observe_batch(taken, H_SIDES, theta[over])
        got[~over] = cuqml.observe_batch(skipped, H_SIDES, theta[~over])
        d = (got.double().cpu() - want).abs().max().item()
        ok &= _report("if on a comparison: a kernel per branch", d < TOL,
                      f"max |cuqml - cudaq.observe| = {d:.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_arithmetic_the_probes_cannot_see() -> bool:
    """Arithmetic two probes take for something else, which the lifter has operations for.

    ``sqrt(x * x)`` is ``x`` wherever capture's probes fall, so two captures file the angle
    as the bare argument, and a row below zero got the angle's negative. ``atan(1e30 * x)``
    is one number at both, so they file it as a constant, and a row below zero got the
    wrong quarter turn. The IR says each is arithmetic, so each is lifted: values and
    gradients against CUDA-Q on rows of both signs.
    """
    x = torch.tensor([[0.7, 0.3], [-0.7, 1.1], [-2.2, -0.4], [1.9, 2.0]])
    ok = True
    for label, kernel in (("sqrt(x * x)", magnitude), ("atan(1e30 * x)", saturates)):
        ok &= _against_cudaq(f"{label}, below zero too", kernel, H2, [x])
        program = next(p for key, p in cuqml._torch._PROGRAMS.items() if key[0] is kernel)
        ok &= _report(f"{label}: lifted", program.lifted is not None,
                      "read from the IR, not from two probes")
    return ok


def check_captured_values() -> bool:
    """What a kernel captured from Python: a number every row shares, which CUDA-Q makes an
    argument of and binds at each call.

    Where it only shapes the circuit -- a loop bound, a switch that is off over a branch
    on an argument -- it is written into the IR before that is read for what follows the
    arguments' values, as the lengths are, and the kernel runs as it always did: values
    and gradients against CUDA-Q, on rows that would take the branch were it on.

    Where an angle is computed from it the number is written into the IR as well, and the
    angle lifted: at every build, on both targets, against CUDA-Q -- and beside it the same
    angle computed in torch and passed in.
    """
    # Fixed in place. This held ``stretched`` refused, by name and at every build: an angle
    # computed from a captured number was not lifted, because a program was kept by its
    # kernel alone and would have held the number as it stood at capture. A program is now
    # kept for the values bound at its capture (verify/arguments.py changes them between
    # calls), so the reason is gone and the angle is lifted. Every build is still held to
    # one outcome, now CUDA-Q's values; the torch row beside it is as it was.
    ok = _against_cudaq("a captured bound, a captured switch off", captures, H2,
                        [SIDES[:ROWS]])
    theta = SIDES.cuda()
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(stretched, H_SIDES, row).expectation()
                             for row in SIDES.double().tolist()])
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            d = max((cuqml.observe_batch(cudaq.kernel(stretched.kernelFunction), H_SIDES,
                                         theta).double().cpu() - want).abs().max().item()
                    for _ in range(BUILDS))
            ok &= _report(f"an angle from a captured scale: lifted, {target}", d < TOL,
                          f"max |cuqml - cudaq.observe| = {d:.2e}, over {BUILDS} builds")
            angles = _three(theta, STRETCH * theta[:, 0], theta[:, 1])
            d = (cuqml.observe_batch(written, H_SIDES, angles).double().cpu()
                 - want).abs().max().item()
            ok &= _report(f"an angle from a captured scale: in torch, {target}", d < TOL,
                          f"max |cuqml - cudaq.observe| = {d:.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_moved_not_computed() -> bool:
    """An argument moved on its way to a gate, with nothing computed from it.

    Through a tuple or a dataclass, or handed on in one to a called kernel, it is the
    argument still, and an integer kept beside it is not it at all. Rounded to single
    precision it is no probe's value to an fp64 capture, and the IR rounds it as CUDA-Q
    does. Each of these ran before the IR was read for what follows a value, and reading it
    is what could break them -- the rounded one answered from another argument's column, a
    move taken for arithmetic and refused -- so each is held to CUDA-Q: values and
    gradients at fp64 on both targets, the rounded one's values to fp64's bar.

    Moved, a value is followed all the same: a branch it reaches through a tuple is
    refused as ``check_value_dependence`` has every other refused.
    """
    # Fixed in place. The rounded row's values were held to TOL, which hid an answer off by
    # up to 9.7e-8 at these rows: the lift read the rounding as nothing, so the gate took
    # the argument unrounded where CUDA-Q rounds it. It is read now, and the values are held
    # to fp64's bar. The gradient stays at TOL against this kernel's own ParameterShift,
    # which rounds its own shifted angles: f32(t + pi/2), where the derivative at the
    # rounded angle shifts f32(t), so it is not that derivative to fp64's bar. (A difference
    # of two near points, CentralDifference, measures the rounding's step instead.)
    # ``check_rounded_where_cudaq_rounds`` holds that derivative to fp64's bar, against
    # CUDA-Q's ParameterShift of this kernel with its np.float32 left out, at the argument
    # rounded, and holds the other forms of a rounding.
    # Made at float64, so that no value is one single precision holds: rounding moves each.
    x = torch.tensor([[0.7, 1.3], [0.7, 5.1], [2.9, -1.1], [-3.0, 6.3]], dtype=torch.float64)
    ok = True
    try:
        for label, kernel, rule, bar in (
                ("rounded to float32", narrows, cudaq.gradients.ParameterShift, 1e-10),
                ("in a tuple", pairs, cudaq.gradients.CentralDifference, TOL),
                ("in a dataclass", packs, cudaq.gradients.CentralDifference, TOL),
                ("in a tuple, to a callee", hands_on_a_pair, cudaq.gradients.CentralDifference,
                 TOL)):
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target, option="fp64")
                ok &= _against_cudaq(f"{label}, {target}", kernel, H2, [x], rule, bar)
        ok &= _dependent("a branch through a tuple", branches_through_a_tuple, (1,),
                         ("a branch",),
                         lambda t: _three(t, t[:, 0], torch.pi * _above(t[:, 1])))
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_held_angle_that_holds_still() -> bool:
    """A gate the state vector holds in a fixed matrix, at an angle two probes take for a
    constant.

    ``check_angle_held_by_a_matrix`` has the angle that moves between the probes refused.
    ``atan(1e30 * x)`` does not move between them, so the gate kept the matrix of one call
    and every row below zero got the wrong quarter turn, on both targets. The IR says the
    angle is computed. The premise is CUDA-Q's: its rows below zero are not what the
    first row's circuit gives them. Where the state vector has no slot to lift the angle
    into it refuses the kernel by name, at every build; where it has one, and on the
    tensor network, where the gate is a tensor of its angle, the angle is lifted -- values
    and gradients against CUDA-Q.
    """
    # Fixed in place. Under two controls the state vector had no slot for this gate and
    # refused the kernel, which is what was checked. It has one now, so there the angle is
    # lifted as on the tensor network, and is held to CUDA-Q as that is. The refusal is
    # checked where the gate is held in a matrix still: the same angle on
    # ``held_past_saturating``, under five controls, with a premise of its own.
    x = torch.tensor([[0.7, 0.3], [-0.7, 1.1], [-2.2, -0.4], [1.9, 2.0]])
    h = H3 + cudaq.spin.y(2)  # Y on the rotated qubit tells the quarter turn from its negative
    # The same terms where the rotated qubit is the sixth, behind five controls.
    h_past = (cudaq.spin.z(0) * cudaq.spin.z(1) + 0.4 * cudaq.spin.x(0)
              - 0.3 * cudaq.spin.y(1) + 0.2 * cudaq.spin.z(5) * cudaq.spin.x(1)
              + cudaq.spin.y(5))
    rows = x.double().tolist()
    ok = True
    try:
        for label, kernel, obs in (("a held angle that holds still", held_saturating, h),
                                   ("the same, under five controls", held_past_saturating,
                                    h_past)):
            cudaq.set_target("qpp-cpu")
            want, one = (torch.tensor([cudaq.observe(kernel, obs, row).expectation()
                                       for row in at], dtype=torch.float64)
                         for at in (rows, [[rows[0][0], row[1]] for row in rows]))
            apart = (want - one).abs().max().item()
            ok &= _report(f"{label}: premise", apart > PREMISE,
                          f"max |cudaq.observe - the first row's circuit| = {apart:.2f}")
        cudaq.set_target("cuqml")
        refused, said = _refusals(held_past_saturating, h_past, [x.cuda()],
                                  ("cuqml:", "'held_past_saturating'"))
        ok &= _report("a held angle that holds still: refused, cuqml", refused == BUILDS,
                      f"{refused} of {BUILDS} builds; {said[:44]}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            ok &= _against_cudaq(f"a held angle that holds still, {target}",
                                 held_saturating, h, [x])
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_computed_beside_controls() -> bool:
    """Angles the kernel computes, in a kernel that has a rotation under controls.

    The IR writes every angle a gate takes, and the lift lines those up with the angles
    capture was handed, one for one and in order. A rotation under two controls had no
    slot on the state vector, so a kernel with one at a FIXED angle and a computed angle
    anywhere else was refused there for the count alone. And a computed angle on such a
    gate, or on a controlled u3 -- three operands to the IR -- had nowhere to go. Each
    computed one is a slot now: values and gradients against CUDA-Q on both targets, on
    rows of both signs, and the state on the state vector, where a phase under a control
    is in it.
    """
    # Fixed in place, the words alone: "each is a slot now" covered the fixed angle, which
    # was made a slot wherever the lift ran so that its count came out. It is lined up
    # as the constant the IR writes now, and keeps its matrix
    # (``check_constant_under_controls``); what is checked here is unchanged.
    x = torch.tensor([[0.7, 0.3], [-0.7, 1.1], [-2.2, -0.4], [1.9, 2.0]])
    ok = True
    try:
        for label, kernel in (("fixed beside computed", held_beside_computed),
                              ("computed under controls", computed_under_controls)):
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                ok &= _against_cudaq(f"{label}, {target}", kernel, H3, [x])
            cudaq.set_target("cuqml")
            program = next(p for key, p in cuqml._torch._PROGRAMS.items()
                           if key[0] is kernel and p.method == "sv")
            ok &= _report(f"{label}: lifted", program.lifted is not None,
                          "read from the IR, a slot to every computed angle")
            got = cuqml.get_state_batch(kernel, x.cuda()).cpu().to(torch.complex128)
            cudaq.set_target("qpp-cpu")
            want = torch.from_numpy(np.stack([np.array(cudaq.get_state(
                kernel, row), dtype=complex) for row in x.double().tolist()]))
            d = (got - want).abs().max().item()
            ok &= _report(f"{label}: amplitudes", d < TOL,
                          f"max |cuqml - cudaq.get_state| = {d:.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def _from_a_matrix(compiled) -> list:
    """The gates a compiled circuit applies from a matrix it was handed, each as values
    that compare: its name, its qubits and the matrix."""
    return [(op.name, op.controls, op.control_states, op.targets, op.matrix.tolist())
            for op in compiled.kernel_ops if type(op).__name__ == "CustomGateOp"]


def _as_a_session(kernel, row: list[float]):
    """What a session's flush compiles for ``kernel`` at one row: the circuit CUDA-Q's
    own call on this target runs, from the gates as they are handed over."""
    surface = cuqml._torch
    captured = surface._capture(kernel, row, surface._kinds(kernel), (len(row),))
    (run,), _ = surface._segments(captured["ops"])
    return cuqml._bridge.build_circuit(run, captured["n_qubits"], "fp32")[0].compile()


def check_constant_under_controls() -> bool:
    """A rotation under controls at a FIXED angle is, in a batched call, the one matrix
    it is in CUDA-Q's own call on this target.

    Until these gates took an angle per row, each was built from the matrix CUDA-Q
    attaches: one launch, no slot, no shift rule. One no argument reaches is that still,
    so a kernel that ran before compiles to what it did. Held to what a session's flush
    compiles for the same kernel at two rows: the gates it takes from a matrix that is
    the same at both are the fixed ones, and the batched program must apply exactly those
    from a matrix -- and the same gates at an argument's angle, written beside them, from
    their angles. Where the kernel computes an angle the IR writes the fixed ones too, as
    the constants they are, and there as well each stays its matrix. Each kernel's
    values, gradients and state against CUDA-Q, and parameter shift, which has a rule to
    a slot and none to a matrix, against the adjoint.
    """
    # Fixed in place. The last row held the fixed gate of ``held_beside_computed`` to be a
    # slot, "none from a matrix": the lift counted the IR's angles against the slots, so
    # where it ran every such gate was made one. It lines the IR's angles up with what
    # CUDA-Q handed over now, held in a matrix or not, and passes a constant over with no
    # slot, so that kernel is held to what the other three are: the fixed gate from its
    # matrix, as in a session's flush. The flag that told that row from the others went
    # with it; nothing else in the check changed.
    x = torch.rand(ROWS, 2, generator=torch.Generator().manual_seed(6)) * 2 - 1
    rows = x.double().tolist()
    ok = True
    for label, kernel in (
            ("a constant under two controls", held_constant),
            ("constants, a u3 under one", held_constant_u3),
            ("constants beside arguments' angles", held_beside_moved),
            ("a constant beside a computed angle", held_beside_computed)):
        ok &= _against_cudaq(label, kernel, H3, [x])
        got = cuqml.get_state_batch(kernel, x.cuda()).cpu().to(torch.complex128)
        leaf = x.cuda().requires_grad_()
        cuqml.observe_batch(kernel, H3, leaf, diff_method="parameter-shift").sum().backward()
        shift = leaf.grad.cpu()
        leaf = x.cuda().requires_grad_()
        cuqml.observe_batch(kernel, H3, leaf).sum().backward()
        cudaq.set_target("qpp-cpu")
        try:
            want = torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, row),
                                                       dtype=complex) for row in rows]))
        finally:
            cudaq.set_target("cuqml")
        d, ds = (got - want).abs().max().item(), (shift - leaf.grad.cpu()).abs().max().item()
        ok &= _report(f"{label}: amplitudes", d < TOL,
                      f"max |cuqml - cudaq.get_state| = {d:.2e}")
        ok &= _report(f"{label}: parameter shift", ds < TOL,
                      f"max |shift - adjoint| = {ds:.2e}")
        program = next(p for key, p in cuqml._torch._PROGRAMS.items()
                       if key[0] is kernel and p.method == "sv")
        flushed = [_from_a_matrix(_as_a_session(kernel, row)) for row in rows[:2]]
        fixed = [op for op in flushed[0] if op in flushed[1]]
        held = _from_a_matrix(program.compiled)
        # The reference has to hold a fixed gate in a matrix to say anything; and where
        # the kernel moves one of these gates too, a matrix that is not the same twice.
        premise = bool(fixed) and (kernel is not held_beside_moved
                                   or len(flushed[0]) > len(fixed))
        ok &= _report(f"{label}: from a matrix", premise and held == fixed,
                      f"{len(held)} gate(s); a session's flush takes {len(flushed[0])} "
                      f"from one, {len(fixed)} the same at two rows; "
                      f"{program.compiled.num_params} slots")
    return ok


def check_state_from_an_argument() -> bool:
    """A register started from amplitudes an argument holds, or computed from one.

    The premise is CUDA-Q's: on qpp-cpu the rows' values are not what the first row's
    amplitudes give them, so the data cannot be passed over. The cuqml targets take no
    state from data, and CUDA-Q's own call on each says so by name. A batched call has to
    say the same, in those words -- read from cudaq.observe on that target, each run -- at
    observe_batch, get_state_batch and sample_batch.

    The words are what is checked. Read for what follows an argument's value, such a
    kernel was refused as one that picks a qubit by it, and handed the remedy for that.
    """
    amplitudes = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                               [0.6, 0.0, 0.8, 0.0], [0.5, 0.5, 0.5, 0.5]])
    # Each case: the batch, CUDA-Q's arguments a row, and the same with the first row's
    # state under every row.
    held = [(row, [0.3]) for row in amplitudes.double().tolist()]
    made = [(row,) for row in SIDES.double().tolist()]
    cases = [("a state from an argument", starts_from, (amplitudes, torch.tensor([0.3])),
              held, [held[0]] * len(held)),
             ("a state computed from one", starts_from_a_list, (SIDES,),
              made, [([made[0][0][0], row[1]],) for (row,) in made])]
    ok = True
    try:
        for label, kernel, tensors, rows, first in cases:
            cudaq.set_target("qpp-cpu")
            want, one = (torch.tensor([cudaq.observe(kernel, H2, *row).expectation()
                                       for row in at], dtype=torch.float64)
                         for at in (rows, first))
            apart = (want - one).abs().max().item()
            ok &= _report(f"{label}: premise", apart > PREMISE,
                          f"max |cudaq.observe - the first row's state| = {apart:.2f}")
            args = [t.cuda() for t in tensors]
            calls = [("observe_batch", lambda: cuqml.observe_batch(kernel, H2, *args)),
                     ("get_state_batch", lambda: cuqml.get_state_batch(kernel, *args)),
                     ("sample_batch", lambda: cuqml.sample_batch(kernel, *args,
                                                                  shots_count=8))]
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                try:
                    cudaq.observe(kernel, H2, *rows[0])
                    said = None
                except RuntimeError as e:
                    said = " ".join(str(e).split())
                ok &= _report(f"{label}: cudaq.observe, {target}", said is not None,
                              (said or "was accepted")[:60])
                for name, call in calls:
                    try:
                        call()
                        got = "was accepted"
                    except Exception as e:  # noqa: BLE001
                        got = " ".join(str(e).split())
                    ok &= _report(f"{label}: {name}, {target}",
                                  said is not None and said in got,
                                  "in cudaq.observe's words" if said and said in got
                                  else got[:60])
    finally:
        cudaq.set_target("cuqml")
    return ok


# ---- loops of 50 iterations and more ----------------------------------------------------

#: How many times the loops below run: 50 is the first count CUDA-Q 0.16's unrolling
#: leaves whole unless it is asked for more, and three counts past it.
LONG = (50, 60, 200, 600)
#: Rows for those. Their reference is CUDA-Q's central difference, two cudaq.observe
#: calls a parameter a row, so the rows are kept to a batch and no more.
LONG_ROWS = 2
#: Captured from Python by the kernels that say so: a loop bound past 50, and a list as
#: long.
TURNS = 60
LISTED = [0.0] * 60
#: The same bound as a float, which CUDA-Q counts by only as ``int(...)`` of it.
TURNS_AS_FLOAT = 60.0
#: An observable reaching both ends and the middle of 60 qubits, in X, Y and Z.
H_WIDE = (cudaq.spin.z(0) * cudaq.spin.z(1) + 0.5 * cudaq.spin.x(30)
          + 0.25 * cudaq.spin.y(58) * cudaq.spin.x(59))


@cudaq.kernel
def turns50(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(50):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns60(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(60):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns200(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(200):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns600(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(600):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_by_length(theta: list[float]):
    q = cudaq.qvector(4)
    for i in range(len(theta)):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_by_element(theta: list[float]):
    q = cudaq.qvector(2)
    for a in theta:
        ry(2.0 * a, q[0])
        x.ctrl(q[0], q[1])
        rx(0.5 * a, q[1])


@cudaq.kernel
def turn_beside_fixed(theta: list[float]):
    """One computed angle, and a loop of 60 iterations that reads no argument at all."""
    q = cudaq.qvector(4)
    ry(2.0 * theta[0], q[0])
    rx(theta[1], q[1])
    for i in range(60):
        x.ctrl(q[i % 4], q[(i + 1) % 4])
        h(q[i % 4])


@cudaq.kernel
def long_inside(theta: list[float]):
    """Two passes over a loop of 60: the inner one is past 50."""
    q = cudaq.qvector(4)
    for layer in range(2):
        for i in range(60):
            ry(2.0 * theta[60 * layer + i], q[i % 4])
            x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def long_outside(theta: list[float]):
    """Sixty passes over a loop of 2: the outer one is past 50."""
    q = cudaq.qvector(4)
    for layer in range(60):
        for i in range(2):
            ry(2.0 * theta[2 * layer + i], q[(layer + i) % 4])
            x.ctrl(q[(layer + i) % 4], q[(layer + i + 1) % 4])


@cudaq.kernel
def wide_layer(gammas: list[float], betas: list[float]):
    """One layer across 60 qubits, each of its two factors applied in the kernel: a loop
    over the register's neighbours, and one over the register."""
    q = cudaq.qvector(60)
    h(q)
    for i in range(59):
        x.ctrl(q[i], q[i + 1])
        rz(2.0 * gammas[0], q[i + 1])
        x.ctrl(q[i], q[i + 1])
    for i in range(60):
        rx(2.0 * betas[0], q[i])


@cudaq.kernel
def flips_long(xs: list[float]):
    q = cudaq.qvector(4)
    for i in range(60):
        rx(np.pi * xs[i], q[i % 4])
    mz(q)


@cudaq.kernel
def leaves_at_60(theta: list[float]):
    """``turns60``, as a loop of 100 that a ``break`` leaves."""
    q = cudaq.qvector(4)
    for i in range(100):
        if i == 60:
            break
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_captured(theta: list[float]):
    """``turns60``, its bound a variable captured from Python."""
    q = cudaq.qvector(4)
    for i in range(TURNS):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_by_a_captured_list(theta: list[float]):
    """``turns60``, its bound the length of a list captured from Python."""
    q = cudaq.qvector(4)
    for i in range(len(LISTED)):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_to_a_float(theta: list[float]):
    """``turns60``, as a ``while`` that compares its counter with a float captured from
    Python."""
    q = cudaq.qvector(4)
    i = 0
    while i < TURNS_AS_FLOAT:
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])
        i += 1


@cudaq.kernel
def turns_to_its_integer(theta: list[float]):
    """``turns60``, its bound ``int(...)`` of that float."""
    q = cudaq.qvector(4)
    for i in range(int(TURNS_AS_FLOAT)):
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def turns_to_a_square(theta: list[float]):
    """``turns60``, as a ``while`` that tests its counter's square: 60 passes, uncounted."""
    q = cudaq.qvector(4)
    i = 0
    while i * i < 3600:
        ry(2.0 * theta[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])
        i += 1


@cudaq.kernel
def turns_weighted(xs: list[float], ws: list[float]):
    """A loop of 60 over the weights, each angle a weight times one of four features."""
    q = cudaq.qvector(4)
    for i in range(len(ws)):
        ry(xs[i % 4] * ws[i], q[i % 4])
        x.ctrl(q[i % 4], q[(i + 1) % 4])


@cudaq.kernel
def sum_read_after(theta: list[float]):
    """One angle, a sum carried round a loop of 600 and read once the loop has run: an
    expression 600 additions deep."""
    q = cudaq.qvector(2)
    s = 0.0
    for i in range(600):
        s += 0.01 * theta[i % 8]
    ry(s, q[0])
    x.ctrl(q[0], q[1])
    rx(theta[1], q[1])


@cudaq.kernel
def sum_read_each(theta: list[float]):
    """A sum read by a gate at every iteration: 600 angles, each an addition deeper than
    the last. Every argument reaches every gate after its first, so the terms are kept
    small: at 0.01 the gradient is near 90, and CUDA-Q's central difference, whose step
    is 1e-4, is itself 3.6e-3 from it."""
    q = cudaq.qvector(2)
    s = 0.0
    for i in range(600):
        s += 0.0005 * theta[i % 8]
        ry(s, q[i % 2])
        x.ctrl(q[i % 2], q[(i + 1) % 2])


@cudaq.kernel
def sum_through_short_loops(theta: list[float]):
    """A sum of 625 terms through two loops of 25: no loop of 50, and as deep."""
    q = cudaq.qvector(2)
    s = 0.0
    for a in range(25):
        for b in range(25):
            s += 0.01 * theta[(a + b) % 8]
    ry(s, q[0])
    x.ctrl(q[0], q[1])
    rx(theta[1], q[1])


@cudaq.kernel
def read_twice_a_step(theta: list[float]):
    """A value carried round a loop of 60 and read twice by the step that carries it:
    written out as a tree, the last one is 2 ** 60 operations."""
    q = cudaq.qvector(2)
    s = theta[0]
    for i in range(60):
        s = 0.5 * (s + np.sin(s + theta[i % 8]))
    ry(s, q[0])
    x.ctrl(q[0], q[1])
    rx(theta[1], q[1])


def _rows(rows: int, *widths: int, seed: int) -> list[torch.Tensor]:
    """An argument block per width, of angles in (-1, 1)."""
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(rows, width, generator=g) * 2 - 1 for width in widths]


def _own(kernel, parts: list) -> list:
    """``parts``, one an argument, as ``kernel`` takes them: where it takes a ``float``,
    the one number -- of a tensor, the one column -- of what is given as a list of one."""
    kinds = kernel.kernelFunction.__annotations__.values()  # as written: strings
    return [part if kind != "float" else part[..., 0] if isinstance(part, torch.Tensor)
            else part[0] for part, kind in zip(parts, kinds)]


def _on_targets(label, kernel, h, args, targets=("cuqml", "cuqml-tensornet"),
                reference="qpp-cpu", precisions=("fp32",),
                rule=cudaq.gradients.CentralDifference) -> bool:
    """``kernel`` on each target, at each precision, under each diff_method: every row's
    value against cudaq.observe on ``reference`` and its gradient against CUDA-Q's
    ``rule`` there, both taken once. An argument with no batch axis is shared by the rows,
    and its gradient is theirs summed. A refusal is a failure, in the refusal's words.
    Leaves cuqml selected."""
    # Fixed in place: a ``float`` argument of the kernel is taken too, given as a
    # ``(rows, 1)`` block and handed on through ``_own`` as the number it is. A kernel
    # of lists is handed what it was, so every earlier use runs as it did. So is ``rule``,
    # CentralDifference without it, as before: to a kernel that rounds an argument to single
    # precision, a staircase, a difference of two near points measures the rounding.
    batch = max(len(a) for a in args if a.dim() == 2)
    rows = [[(a[r] if a.dim() == 2 else a).double().tolist() for a in args]
            for r in range(batch)]
    widths = [a.shape[-1] for a in args]

    def objective(flat):
        parts, at = [], 0
        for n in widths:
            parts.append(flat[at:at + n])
            at += n
        return cudaq.observe(kernel, h, *_own(kernel, parts)).expectation()

    ok = True
    try:
        cudaq.set_target(reference)
        ref = torch.tensor([cudaq.observe(kernel, h, *_own(kernel, row)).expectation()
                            for row in rows], dtype=torch.float64)
        cd = torch.tensor([rule().compute(
            sum(row, []), objective, objective(sum(row, []))) for row in rows],
            dtype=torch.float64)
        for target, precision, method in itertools.product(
                targets, precisions, ("adjoint", "parameter-shift")):
            name = f"{label}, {target}, {method}" + ", fp64" * (precision == "fp64")
            cudaq.set_target(target, option=precision)
            dtype = torch.float64 if precision == "fp64" else torch.float32
            leaves = [a.to(dtype).cuda().requires_grad_() for a in args]
            try:
                got = cuqml.observe_batch(kernel, h, *_own(kernel, leaves),
                                          diff_method=method)
                got.sum().backward()
            except Exception as e:  # noqa: BLE001
                ok &= _report(name, False, " ".join(str(e).split())[:130])
                continue
            mine = torch.cat([leaf.grad.double().cpu() if leaf.dim() == 2
                              else leaf.grad.double().cpu().expand(batch, -1)
                              for leaf in leaves], dim=1)
            want = torch.cat([part if leaf.dim() == 2 else part.sum(0).expand(batch, -1)
                              for leaf, part in zip(leaves, cd.split(widths, dim=1))], dim=1)
            dv = (got.detach().double().cpu() - ref).abs().max().item()
            dg = (mine - want).abs().max().item()
            ok &= _report(name, dv < TOL and dg < TOL,
                          f"max |value - cudaq.observe| = {dv:.1e}, "
                          f"|gradient - {rule.__name__}| = {dg:.1e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_long_loops() -> bool:
    """A loop of 50, 60, 200 and 600 iterations with a computed angle in it, its bound
    written as a number, as an argument's length and as the argument itself.

    Each was refused, from 50 on, on both targets: CUDA-Q's unrolling left the loop whole
    and the lift had no single order of gates to read. Unrolled, each is held to CUDA-Q:
    values and gradients, on both targets, under both diff_methods.
    """
    ok = True
    for n, kernel in zip(LONG, (turns50, turns60, turns200, turns600)):
        for label, form, h in ((f"range({n})", kernel, H3),
                               (f"range(len(theta)), {n}", turns_by_length, H3),
                               (f"for a in theta, {n}", turns_by_element, H2)):
            ok &= _on_targets(label, form, h, _rows(LONG_ROWS, n, seed=n))
    return ok


def check_long_loops_beside_and_nested() -> bool:
    """A long loop that computes nothing, beside an angle that is computed: the loop has
    to unroll all the same, for the lift to count the gates before and after it. And
    loops nested, where either the inner or the outer one is past 50."""
    ok = _on_targets("a computed angle beside 60 fixed", turn_beside_fixed, H3,
                     _rows(ROWS, 2, seed=5))
    ok &= _on_targets("2 passes over a loop of 60", long_inside, H3,
                      _rows(LONG_ROWS, 120, seed=6))
    return ok & _on_targets("60 passes over a loop of 2", long_outside, H3,
                            _rows(LONG_ROWS, 120, seed=7))


def check_wide_layer() -> bool:
    """A loop over 60 qubits, with the layer's factor applied in the kernel: the width a
    tensor network is for, and no state vector's. The reference is CUDA-Q's own tensornet
    target, at double precision, for values and for the central difference."""
    return _on_targets("60 qubits, rz(2.0 * gamma)", wide_layer, H_WIDE,
                       _rows(ROWS, 1, 1, seed=8), targets=("cuqml-tensornet",),
                       reference="tensornet")


def check_long_loop_surfaces() -> bool:
    """The other three calls that capture, on a loop of 60 iterations, on both targets:
    get_state_batch amplitude for amplitude against cudaq.get_state, sample_batch shot
    for shot against cudaq.sample where the outcome is certain, and TorchLayer's forward
    pass and its weights' gradient against cudaq.observe and CentralDifference."""
    theta, = _rows(ROWS, 60, seed=9)
    rows = theta.double().tolist()
    every = [[(i >> b) & 1 for b in range(4)] for i in range(16)]
    xs = torch.randint(0, 2, (ROWS, 60), generator=torch.Generator().manual_seed(10)).float()

    def cost(weights, x):
        return cudaq.observe(turns60, H3, x + list(weights)).expectation()

    ok = True
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            calls = [("get_state_batch", lambda: cuqml.get_state_batch(
                         turns60, theta.cuda()).amplitudes(every).cpu().to(torch.complex128)),
                     ("sample_batch", lambda: cuqml.sample_batch(
                         flips_long, xs.cuda(), shots_count=16).cpu())]
            got = {}
            for name, call in calls:
                try:
                    got[name] = call()
                except Exception as e:  # noqa: BLE001
                    ok &= _report(f"{name}, 60 iterations, {target}", False,
                                  " ".join(str(e).split())[:130])
            torch.manual_seed(11)
            layer = cuqml.TorchLayer(turns60, (58,), [H3]).cuda()
            x = theta[:, :2]
            try:
                out = layer(x.cuda())
                out.sum().backward()
                got["TorchLayer"] = (out.detach().double().cpu().squeeze(-1),
                                     layer.weights.grad.double().cpu())
            except Exception as e:  # noqa: BLE001
                ok &= _report(f"TorchLayer, 60 iterations, {target}", False,
                              " ".join(str(e).split())[:130])
            w = layer.weights.detach().double().cpu().tolist()

            cudaq.set_target("qpp-cpu")
            if "get_state_batch" in got:
                ref = torch.from_numpy(np.stack([np.array(cudaq.get_state(turns60, row),
                                                          dtype=complex) for row in rows]))
                d = (got["get_state_batch"] - ref).abs().max().item()
                ok &= _report(f"get_state_batch, 60 iterations, {target}", d < TOL,
                              f"max |cuqml - cudaq.get_state| = {d:.2e}")
            if "sample_batch" in got:
                want = [int(cudaq.sample(flips_long, xs[r].double().tolist(), shots_count=16)
                            .most_probable(), 2) for r in range(ROWS)]
                same = all(bool((got["sample_batch"][r] == want[r]).all())
                           for r in range(ROWS))
                seen = [sorted(set(got["sample_batch"][r].tolist())) for r in range(ROWS)]
                ok &= _report(f"sample_batch, 60 iterations, {target}", same,
                              f"every shot of every row matches cudaq.sample ({want})"
                              if same else f"cudaq.sample gives {want}, cuqml {seen}")
            if "TorchLayer" in got:
                ref = torch.tensor([cost(w, x[r].double().tolist()) for r in range(ROWS)],
                                   dtype=torch.float64)
                cd = torch.tensor([cudaq.gradients.CentralDifference().compute(
                    w, lambda v, r=r: cost(v, x[r].double().tolist()), ref[r].item())
                    for r in range(ROWS)], dtype=torch.float64).sum(dim=0)
                dv = (got["TorchLayer"][0] - ref).abs().max().item()
                dg = (got["TorchLayer"][1] - cd).abs().max().item()
                ok &= _report(f"TorchLayer, 60 iterations, {target}", dv < TOL and dg < TOL,
                              f"max |forward - cudaq.observe| = {dv:.1e}, "
                              f"|weights' gradient - CentralDifference| = {dg:.1e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_loops_left_whole() -> bool:
    """The loops CUDA-Q's unrolling cannot count, in a kernel that computes an angle: one
    a ``break`` leaves, one bounded by the length of a list captured from Python, which
    the lift does not write in, a ``while`` that tests something other than its counter,
    and a ``while`` that compares its counter with a float.

    Each is refused on both targets, at every one of ``BUILDS`` builds, in words that name
    the kernel, say the loop stays a loop and say what CUDA-Q unrolls -- a ``for`` over a
    range, a ``while`` on an integer counter, neither left by ``break`` nor bounded by a
    captured list's length or by a float -- and that are not the words for a bound that
    follows an argument's value, which is another refusal, made earlier
    (``check_value_dependence``). Then the remedy those words give: the same 60 iterations
    as a ``for`` over a range, ``turns60``, agrees on both targets with what CUDA-Q makes
    of the kernel that was refused.

    A loop bounded by an INTEGER captured from Python is counted, and so answered: values
    and gradients against CUDA-Q on both targets, at both precisions, and again on the
    same kernel once the bound is another number, on a batch of one. So is one bounded by
    ``int(...)`` of a captured float.
    """
    # ``turns_captured`` is among the kernels answered, not the ones refused: the numbers
    # a kernel captured from Python are written into the IR the lift reads, and a program
    # is kept for the values bound at its capture (verify/arguments.py), so its loop
    # unrolls -- at 60 and, the bound changed between two calls, at 52. The capture that
    # still leaves a loop whole is a list's length, and the words are held to saying which
    # of the two is which.
    #
    # The needles hold the words to an integer, and to a float only as ``int(...)`` of it:
    # that is what CUDA-Q counts by, where "a bool, an int or a float it captured from
    # Python" is what is written into the IR. A ``while`` that compares its counter with a
    # float, captured or written, stays a loop at any length: it is the fourth refusal
    # below, and the last rows are the loop the words send it to, answered.
    theta, = _rows(ROWS, 60, seed=12)
    rows = theta[:LONG_ROWS].double().tolist()
    ok = True
    try:
        for label, kernel in (("a loop a break leaves", leaves_at_60),
                              ("a loop bounded by a captured list's length",
                               turns_by_a_captured_list),
                              ("a while on a counter's square", turns_to_a_square),
                              ("a while that compares its counter with a float",
                               turns_to_a_float)):
            cudaq.set_target("qpp-cpu")
            want = torch.tensor([cudaq.observe(kernel, H3, row).expectation()
                                 for row in theta.double().tolist()], dtype=torch.float64)
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                refused, said = _refusals(
                    kernel, H3, [theta.cuda()],
                    (f"'{kernel.name}'", "stays a loop", "CUDA-Q unrolls", "`for` over a "
                     "range", "`while` that compares an integer counter", "`break`",
                     "each bound an integer", "captured from Python",
                     "not of a list it captured", "a float only as `int(...)` of it"))
                apart = "value of an argument" not in said
                ok &= _report(f"{label}: refused, {target}", refused == BUILDS and apart,
                              f"{refused} of {BUILDS} builds; {said[:44]}")
                try:
                    d = (cuqml.observe_batch(turns60, H3, theta.cuda()).double().cpu()
                         - want).abs().max().item()
                    ok &= _report(f"{label}: written to its end, {target}", d < TOL,
                                  f"max |cuqml - cudaq.observe| = {d:.2e}")
                except Exception as e:  # noqa: BLE001
                    ok &= _report(f"{label}: written to its end, {target}", False,
                                  " ".join(str(e).split())[:130])
        # One kernel object at both bounds, as CUDA-Q binds each at the call. The step
        # shows something only if CUDA-Q's own rows moved at it.
        seen = []
        for turns, args, precisions in ((60, [theta[:LONG_ROWS]], ("fp32", "fp64")),
                                        (52, [theta[:1]], ("fp32",))):
            globals().update(TURNS=turns)
            cudaq.set_target("qpp-cpu")
            seen.append(torch.tensor([cudaq.observe(turns_captured, H3, row).expectation()
                                      for row in rows], dtype=torch.float64))
            ok &= _on_targets(f"a loop bounded by a captured {turns}", turns_captured, H3,
                              args, precisions=precisions)
        moved = (seen[0] - seen[1]).abs().max().item()
        ok &= _report("a captured bound, 60 then 52: premise", moved > PREMISE,
                      f"max |cudaq.observe at 60 - at 52| = {moved:.2f}")
        ok &= _on_targets("a loop bounded by int() of a captured float",
                          turns_to_its_integer, H3, [theta[:LONG_ROWS]])
    finally:
        globals().update(TURNS=60)
        cudaq.set_target("cuqml")
    return ok


def check_long_loop_edges() -> bool:
    """The edges of a loop past 50: the fp64 targets, a batch of one, and weights that
    every row shares beside data each row has its own, at both precisions."""
    ok = _on_targets("range(60)", turns60, H3, _rows(LONG_ROWS, 60, seed=13),
                     precisions=("fp64",))
    ok &= _on_targets("range(200), a batch of one", turns200, H3, _rows(1, 200, seed=14),
                      precisions=("fp32", "fp64"))
    xs, ws = _rows(ROWS, 4, 60, seed=15)
    return ok & _on_targets("data, and 60 shared weights", turns_weighted, H3, [xs, ws[0]],
                            precisions=("fp32", "fp64"))


def check_carried_round_a_loop() -> bool:
    """An angle carried from one iteration to the next: a sum read once the loop has
    run, a sum read at every iteration, and a value its own step reads twice.

    Unrolled, such an angle is an expression as deep as the loop is long. Followed on
    Python's stack it ran out of stack from about 500 iterations, a RecursionError and no
    refusal; told apart by a hash of all that is under it, each of 600 partial sums took
    the whole of the one before to look up, and a value read twice a step took twice the
    work at every step, without end at 60. None of it needed a loop of 50: the same sum
    through two loops of 25, which were always unrolled, ran out of stack as well.
    """
    theta, = _rows(ROWS, 8, seed=16)
    ok = _on_targets("a sum of 600, read after", sum_read_after, H2, [theta],
                     precisions=("fp32", "fp64"))
    ok &= _on_targets("a sum of 600, read each time", sum_read_each, H2, [theta])
    ok &= _on_targets("a sum of 625, loops of 25", sum_through_short_loops, H2, [theta])
    return ok & _on_targets("read twice a step, 60 steps", read_twice_a_step, H2, [theta])

@cudaq.kernel
def rounds_then_sums(theta: list[float]):
    """A rounded argument with a sum of 100 carried on top of it: what has no translation
    stands a hundred values below the angle that reads it."""
    q = cudaq.qvector(2)
    s = np.ceil(theta[0])
    for i in range(100):
        s = s + 0.01 * theta[i % 2]
    ry(s, q[0])
    x.ctrl(q[0], q[1])


def check_loops_past_a_thousand() -> bool:
    """A loop of 1500 iterations with a computed angle in it, against CUDA-Q on both
    targets, under both diff_methods.

    The lift asks CUDA-Q's unrolling for every loop it can count, and the loops above
    stop at 600: a bound of a thousand written there in place of none would have passed
    every one of them.
    """
    return _on_targets("range(len(theta)), 1500", turns_by_length, H3,
                       _rows(LONG_ROWS, 1500, seed=17))


def check_refused_under_a_carried_sum() -> bool:
    """Arithmetic with no translation into torch, under a sum carried round a loop of
    100: refused by name on both targets, at every build.

    An angle that deep is resolved off a list and not on Python's stack, and what one of
    the values under it raises is kept there, for the value that reads it to raise. The
    refusal has to be the one a rounded argument written straight into a gate gets
    (``check_refusals``), naming the operation, and not an error about what was kept.
    """
    theta, = _rows(ROWS, 2, seed=18)
    ok = True
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            refused, said = _refusals(rounds_then_sums, H2, [theta.cuda()],
                                      ("'rounds_then_sums'", "'math.ceil'",
                                       "no translation into torch"))
            ok &= _report(f"ceil under a sum of 100: refused, {target}", refused == BUILDS,
                          f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def _state_refusals(kernel, args, needles: tuple[str, ...]) -> tuple[int, str]:
    """``_refusals`` for get_state_batch, on the target selected."""
    said = []
    for _ in range(BUILDS):
        try:
            cuqml.get_state_batch(cudaq.kernel(kernel.kernelFunction), *args)
            said.append("was accepted")
        except Exception as e:  # noqa: BLE001
            said.append(" ".join(str(e).split()))
    other = [msg for msg in said if not all(needle in msg for needle in needles)]
    return BUILDS - len(other), (other or said)[0]


def _gated_on(label, kernel, args) -> bool:
    """get_state_batch of ``kernel``, which measures a qubit and applies a gate to it
    afterwards: at every one of ``BUILDS`` builds, cudaq.get_state's state row by row on
    the state vector, at both precisions, and refused by name on the tensor network --
    once CUDA-Q's own state is seen to be one state call after call, which is what makes a
    comparison row by row valid, and one that holds more than one amplitude.

    Fixed in place: the state vector's row was the refusal, on every build, of a batched
    call that collapsed once, after the last gate. get_state_batch now collapses a qubit
    where the kernel measures it, as cudaq.get_state does, so the refusal, which guarded
    against the one collapse, is gone, and the row is held to cudaq.get_state instead."""
    rows = [[a[r].double().tolist() for a in args] for r in range(ROWS)]
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        thrice = [np.stack([np.array(cudaq.get_state(kernel, *row), dtype=complex)
                            for row in rows]) for _ in range(3)]
        steady = max(np.abs(thrice[0] - again).max() for again in thrice[1:])
        spread = (1.0 - (np.abs(thrice[0]) ** 2).max(axis=1)).max()
        ok &= _report(f"{label}: premise", steady < 1e-12 and spread > PREMISE,
                      f"cudaq.get_state is one state at three calls, {steady:.1e} apart, "
                      f"with {spread:.2f} of it outside its largest amplitude")
        for precision, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            cudaq.set_target("cuqml", option=precision)
            same, said = 0, "every build agrees"
            for _ in range(BUILDS):
                try:
                    got = cuqml.get_state_batch(cudaq.kernel(kernel.kernelFunction),
                                                *[a.to(dtype).cuda() for a in args])
                    d = float(np.abs(got.cpu().numpy() - thrice[0]).max())
                    same += d < TOL
                    if d >= TOL:
                        said = f"max |cuqml - cudaq.get_state| = {d:.2e}"
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
            ok &= _report(f"{label}, cuqml" + ", fp64" * (precision == "fp64"),
                          same == BUILDS, f"{same} of {BUILDS} builds; {said[:44]}")
        cudaq.set_target("cuqml-tensornet")
        refused, said = _state_refusals(kernel, [a.cuda() for a in args], (
            "cuqml.get_state_batch", "holds no state to collapse"))
        ok &= _report(f"{label}: refused, cuqml-tensornet", refused == BUILDS,
                      f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


@cudaq.kernel
def gates_on_past_sixty(theta: list[float]):
    """A loop of 60 turns with a computed angle in it, then a qubit measured where its
    outcome is certain, turned and controlled on."""
    q = cudaq.qvector(2)
    x(q[0])
    for i in range(60):
        ry(0.05 * theta[0], q[1])
        h(q[1])
    rx(theta[1], q[1])
    mz(q[0])
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measures_last_past_sixty(theta: list[float]):
    """The same loop with the measurement last: no gate follows it on its qubit."""
    q = cudaq.qvector(2)
    x(q[0])
    for i in range(60):
        ry(0.05 * theta[0], q[1])
        h(q[1])
    rx(theta[1], q[1])
    mz(q[0])


@cudaq.kernel
def gates_on_eighty_deep(theta: list[float]):
    """An angle carried round a loop of 40, two values a turn: 80 deep, with no loop
    past CUDA-Q's bound. Then a qubit measured where its outcome is certain, turned and
    controlled on."""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(40):
        v = v * 1.0001 + 0.0001 * theta[1]
    ry(v, q[1])
    mz(q[0])
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def gates_on_past_the_stack(theta: list[float]):
    """The same carried seven times a turn: 560 values deep, deeper than a read on
    Python's stack goes."""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(40):
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
    ry(v, q[1])
    mz(q[0])
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measures_last_past_the_stack(theta: list[float]):
    """The same depth with the measurement last: no gate follows it on its qubit."""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(40):
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
        v = v * 1.0001 + 0.0001 * theta[1]
    ry(v, q[1])
    mz(q[0])


@cudaq.kernel
def gates_on_eighty_deep_carried_second(theta: list[float]):
    """``gates_on_eighty_deep`` with the value carried round the loop written second in
    the sum that takes it."""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(40):
        v = 0.0001 * theta[1] + v * 1.0001
    ry(v, q[1])
    mz(q[0])
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def flips_back_sixty_four_deep(theta: list[float]):
    """An angle 64 values deep as the IR's dataflow counts them -- ``0.01 * theta[1]``
    is four, read off its list in three and scaled, and each of 60 turns, in two loops
    under CUDA-Q's bound, adds one -- on a qubit it only phases. The other is measured
    where its outcome is certain and flipped back: one basis state after the last gate.
    (Fixed in place: it named ``_ir.long_or_deep``, which counted so, and is gone with the
    refusal it served.)"""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(30):
        v = v + 0.01 * theta[1]
    for i in range(30):
        v = v + 0.01 * theta[1]
    rz(v, q[1])
    mz(q[0])
    x(q[0])


@cudaq.kernel
def flips_back_sixty_five_deep(theta: list[float]):
    """The same with one turn more: 65 values deep."""
    q = cudaq.qvector(2)
    x(q[0])
    v = theta[0]
    for i in range(30):
        v = v + 0.01 * theta[1]
    for i in range(31):
        v = v + 0.01 * theta[1]
    rz(v, q[1])
    mz(q[0])
    x(q[0])


def check_gated_on_where_the_lift_reads_on() -> bool:
    """get_state_batch on a kernel that measures a qubit and applies a gate to it
    afterwards, where its angles are lifted past a loop of 60 turns, or from arithmetic
    80 and 560 values deep.

    Past the loop, and past some 500 values, such a kernel had no answer: refused, or
    lost to Python's stack. Here the measured qubit is certain, so CUDA-Q's state is one
    state call after call, and holds several amplitudes. Answered on the state vector,
    cudaq.get_state's state row by row, from get_state_batch at both precisions and from
    a TorchLayer that returns the state -- evaluated with no gradient, since one asked of
    a kernel that measures is refused; on the tensor network, refused as any kernel that
    measures is.

    The same loop and the same depth measured last have no gate after the measurement:
    answered, and cudaq.get_state's state amplitude for amplitude, at both precisions.

    The kernels above that carry a value round a loop write it first in what takes it.
    Written second, 80 deep, the kernel is answered as they are.

    And two kernels one turn of a loop apart, 64 values deep and 65 as the IR's dataflow
    counts them, which flip the measured qubit back: one basis state after the last gate,
    one state call after call, and another from row to row. Both are answered,
    cudaq.get_state's state at both precisions: 64 deep at one build, as it always was,
    and 65 deep at every one of ``BUILDS``, as it was refused at every one.

    Fixed in place: a batched call collapsed once, after the last gate, and was refused
    by name on the state vector from 65 values deep, past the 50-turn loop, and wherever a
    gate on a measured qubit followed it, through get_state_batch and the TorchLayer.
    get_state_batch now collapses a qubit where the kernel measures it, as
    cudaq.get_state does, so that refusal, which guarded against the one collapse, is
    gone, and every row it held is held to cudaq.get_state instead.
    """
    theta, = _rows(ROWS, 2, seed=19)
    rows = theta.double().tolist()
    every = [[(i >> b) & 1 for b in range(2)] for i in range(4)]
    ok = True
    for label, kernel in (("60 turns", gates_on_past_sixty),
                          ("80 values deep", gates_on_eighty_deep),
                          ("560 values deep", gates_on_past_the_stack)):
        ok &= _gated_on(f"gated on after a measurement, {label}", kernel, [theta])
    try:
        # Fixed in place: refused, as get_state_batch refused the kernel, and now held to
        # cudaq.get_state at the layer's inputs beside its own weight, as the rows above.
        cudaq.set_target("cuqml")
        layer = cuqml.TorchLayer(gates_on_past_sixty, (1,)).cuda()
        try:
            with torch.no_grad():  # as a layer is evaluated: no gradient is asked for
                got = layer(theta[:, :1].cuda()).cpu().double()
            weight = float(layer.weights.detach()[0])
            cudaq.set_target("qpp-cpu")
            want = [torch.view_as_real(torch.from_numpy(np.stack(
                [np.array(cudaq.get_state(gates_on_past_sixty, [row[0], weight]),
                          dtype=complex) for row in rows]))).flatten(1) for _ in range(3)]
            steady = max((want[0] - again).abs().max().item() for again in want[1:])
            d = (got - want[0]).abs().max().item()
            said = (f"cudaq.get_state is one state at three calls, {steady:.1e} apart; "
                    f"max |cuqml - cudaq.get_state| = {d:.2e}")
            answered = steady < 1e-12 and d < TOL
        except Exception as e:  # noqa: BLE001
            answered, said = False, " ".join(str(e).split())
        ok &= _report("60 turns, from a TorchLayer, cuqml", answered, said[:90])
        for label, kernel in (("60 turns", measures_last_past_sixty),
                              ("560 values deep", measures_last_past_the_stack)):
            cudaq.set_target("qpp-cpu")
            twice = [torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, row),
                                                         dtype=complex) for row in rows]))
                     for _ in range(2)]
            steady = (twice[0] - twice[1]).abs().max().item()
            ok &= _report(f"{label}, measured last: premise", steady < 1e-12,
                          f"cudaq.get_state is one state at two calls, {steady:.1e} apart")
            for precision, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
                cudaq.set_target("cuqml", option=precision)
                got = cuqml.get_state_batch(kernel, theta.to(dtype).cuda())
                d = (got.amplitudes(every).cpu().to(torch.complex128)
                     - twice[0]).abs().max().item()
                ok &= _report(f"{label}, measured last, cuqml"
                              + ", fp64" * (precision == "fp64"), d < TOL,
                              f"max |cuqml - cudaq.get_state| = {d:.2e}")
        ok &= _gated_on("gated on after a measurement, 80 values deep, carried second",
                        gates_on_eighty_deep_carried_second, [theta])
        for label, kernel, deep in (("64 values deep", flips_back_sixty_four_deep, False),
                                    ("65 values deep", flips_back_sixty_five_deep, True)):
            cudaq.set_target("qpp-cpu")
            thrice = [torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, row),
                                                          dtype=complex) for row in rows]))
                      for _ in range(3)]
            steady = max((thrice[0] - again).abs().max().item() for again in thrice[1:])
            spread = (1.0 - (thrice[0].abs() ** 2).max(dim=1).values).max().item()
            apart = (thrice[0] - thrice[0][0]).abs().max().item()
            ok &= _report(f"{label}, flipped back: premise",
                          steady < 1e-12 and spread < 1e-12 and apart > PREMISE,
                          f"cudaq.get_state is one state at three calls, {steady:.1e} "
                          f"apart, with {spread:.1e} of it outside one amplitude, and "
                          f"{apart:.2f} apart from row to row")
            if deep:
                # Fixed in place: 65 deep was refused on the state vector at every one of
                # BUILDS fresh builds, and is held to cudaq.get_state at every one of them
                # now, at both precisions; see the docstring.
                for precision, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
                    cudaq.set_target("cuqml", option=precision)
                    same, said = 0, "every build agrees"
                    for _ in range(BUILDS):
                        try:
                            got = cuqml.get_state_batch(cudaq.kernel(kernel.kernelFunction),
                                                        theta.to(dtype).cuda())
                            d = (got.amplitudes(every).cpu().to(torch.complex128)
                                 - thrice[0]).abs().max().item()
                            same += d < TOL
                            if d >= TOL:
                                said = f"max |cuqml - cudaq.get_state| = {d:.2e}"
                        except Exception as e:  # noqa: BLE001
                            said = " ".join(str(e).split())
                    ok &= _report(f"{label}, flipped back, cuqml"
                                  + ", fp64" * (precision == "fp64"), same == BUILDS,
                                  f"{same} of {BUILDS} builds; {said[:44]}")
                continue
            for precision, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
                cudaq.set_target("cuqml", option=precision)
                try:
                    got = cuqml.get_state_batch(kernel, theta.to(dtype).cuda())
                    d = (got.amplitudes(every).cpu().to(torch.complex128)
                         - thrice[0]).abs().max().item()
                    said = f"max |cuqml - cudaq.get_state| = {d:.2e}"
                except Exception as e:  # noqa: BLE001
                    d, said = float("inf"), " ".join(str(e).split())[:60]
                ok &= _report(f"{label}, flipped back, cuqml"
                              + ", fp64" * (precision == "fp64"), d < TOL, said)
    finally:
        cudaq.set_target("cuqml")
    return ok


# ---- an argument negated on the way: a called kernel undone -------------------------------

@cudaq.kernel
def encoder(q: cudaq.qview, w: list[float]):
    """What a kernel is called for: bare angles, in a loop over whatever it is handed,
    with fixed gates between its rotations."""
    for i in range(len(w)):
        ry(w[i], q[i % 2])
        x.ctrl(q[0], q[1])
    s(q[0])
    rz(w[0], q[1])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def phased(q: cudaq.qview, w: list[float]):
    """u3, whose three angles CUDA-Q's adjoint negates where they stand; r1 with no
    control, which the state vector runs as rz and a phase it restores; r1 under one."""
    h(q[1])
    u3(w[0], w[1], w[2], q[0])
    r1(w[3], q[1])
    r1.ctrl(w[1], q[1], q[0])
    ry(w[3], q[1])


@cudaq.kernel
def rotates(q: cudaq.qubit, a: float, b: float):
    ry(a, q)
    rz(b, q)


@cudaq.kernel
def undoes_inside(q: cudaq.qview, w: list[float]):
    """A called kernel that itself undoes one kernel and calls another."""
    ry(w[2], q[0])
    cudaq.adjoint(encoder, q, w)
    rotates(q[1], w[0], w[1])


@cudaq.kernel
def controls_inside(q: cudaq.qview, w: list[float]):
    """A called kernel that itself controls one kernel."""
    rx(w[0], q[0])
    cudaq.control(rotates, q[0], q[1], w[1], w[2])
    ry(w[2], q[1])


@cudaq.kernel
def fixed_gates(q: cudaq.qview):
    h(q[0])
    s(q[1])
    x.ctrl(q[0], q[1])
    t(q[0])


@cudaq.kernel
def turns_each(q: cudaq.qview, w: list[float]):
    rx(w[0], q[0])
    rx(w[1], q[1])


@cudaq.kernel
def turn(q: cudaq.qubit, a: float):
    ry(a, q)


@cudaq.kernel
def folds(q: cudaq.qview, w: list[float]):
    """``magnitude``'s angle in a called kernel: sqrt(w * w), which undone is minus the
    argument wherever capture's probes fall, and is the argument itself below zero."""
    ry(np.sqrt(w[0] * w[0]), q[0])
    rx(w[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measures_first(q: cudaq.qview, w: list[float]):
    ry(w[0], q[0])
    rx(w[1], q[1])
    mz(q[0])


@cudaq.kernel
def resets_first(q: cudaq.qview, w: list[float]):
    ry(w[0], q[0])
    reset(q[0])
    rx(w[1], q[1])


@cudaq.kernel
def feeds_back(q: cudaq.qview, w: list[float]):
    ry(w[0], q[0])
    if mz(q[0]):
        x(q[1])
    rx(w[1], q[1])


@cudaq.kernel
def overlap(a: list[float], b: list[float]):
    """U(a), then U(b) undone: the circuit a fidelity or a quantum kernel is written as.
    Its only arithmetic is the negation ``cudaq.adjoint`` makes of every angle it undoes."""
    q = cudaq.qvector(2)
    encoder(q, a)
    cudaq.adjoint(encoder, q, b)


@cudaq.kernel
def overlap_halves(theta: list[float]):
    """``overlap`` on the two halves of one list, each handed on as a slice: the one
    ``list[float]`` a TorchLayer's kernel takes, its inputs then its weights."""
    q = cudaq.qvector(2)
    encoder(q, theta[0:2])
    cudaq.adjoint(encoder, q, theta[2:4])


@cudaq.kernel
def overlap_measured(a: list[float], b: list[float]):
    """An overlap circuit of quarter and half turns, measured second qubit first."""
    q = cudaq.qvector(2)
    turns_each(q, a)
    cudaq.adjoint(turns_each, q, b)
    mz(q[1])
    mz(q[0])


@cudaq.kernel
def undoes_phased(theta: list[float]):
    q = cudaq.qvector(2)
    h(q[0])
    cudaq.adjoint(phased, q, theta)


@cudaq.kernel
def phased_then_undone(theta: list[float]):
    """``phased``, then ``phased`` undone at the same angles."""
    q = cudaq.qvector(2)
    phased(q, theta)
    cudaq.adjoint(phased, q, theta)


@cudaq.kernel
def undoes_an_undoing(theta: list[float]):
    """An adjoint inside an adjoint: the inner kernel's angles are bare again."""
    q = cudaq.qvector(2)
    h(q)
    cudaq.adjoint(undoes_inside, q, theta)


@cudaq.kernel
def controls_an_undoing(theta: list[float]):
    """``cudaq.adjoint`` inside ``cudaq.control``."""
    c = cudaq.qubit()
    q = cudaq.qvector(2)
    h(c)
    cudaq.control(undoes_inside, c, q, theta)


@cudaq.kernel
def undoes_a_controlling(theta: list[float]):
    """``cudaq.control`` inside ``cudaq.adjoint``."""
    q = cudaq.qvector(2)
    h(q)
    cudaq.adjoint(controls_inside, q, theta)


@cudaq.kernel
def undoes_floats(theta: list[float]):
    """Formal ``float`` arguments bound to elements, in a kernel undone twice and called
    once."""
    q = cudaq.qvector(2)
    h(q)
    cudaq.adjoint(rotates, q[0], theta[1], theta[2])
    x.ctrl(q[0], q[1])
    rotates(q[1], theta[2], theta[0])
    cudaq.adjoint(rotates, q[1], theta[0], theta[1])


@cudaq.kernel
def undoes_one(theta: list[float]):
    """Handed one angle, ``encoder`` undone: every slot minus that one argument."""
    q = cudaq.qvector(2)
    h(q)
    cudaq.adjoint(encoder, q, theta)


@cudaq.kernel
def calls_bare(theta: list[float]):
    q = cudaq.qvector(2)
    encoder(q, theta)


@cudaq.kernel
def controls_bare(theta: list[float]):
    c = cudaq.qubit()
    q = cudaq.qvector(2)
    h(c)
    cudaq.control(encoder, c, q, theta)


@cudaq.kernel
def undoes_fixed(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    cudaq.adjoint(fixed_gates, q)


@cudaq.kernel
def undoes_folded(theta: list[float]):
    q = cudaq.qvector(2)
    h(q[1])
    cudaq.adjoint(folds, q, theta)


@cudaq.kernel
def undoes_bare_pair(theta: list[float]):
    """``undoes_folded`` with the bare argument where that has sqrt(w * w)."""
    q = cudaq.qvector(2)
    h(q[1])
    x.ctrl(q[0], q[1])
    rx.adj(theta[1], q[1])
    ry.adj(theta[0], q[0])


@cudaq.kernel
def undoes_beside_arithmetic(theta: list[float]):
    """An undone kernel of bare angles, in a kernel that computes an angle of its own."""
    q = cudaq.qvector(2)
    ry(2.0 * theta[1], q[0])
    cudaq.adjoint(encoder, q, theta)


@cudaq.kernel
def undoes_what_meets(a: float, b: float):
    """U(a), then U(b) undone, where U is one rotation and the angles are ``float``
    arguments: CUDA-Q hands the two over as one, at ``a - b``."""
    q = cudaq.qvector(2)
    h(q[1])
    turn(q[0], a)
    cudaq.adjoint(turn, q[0], b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def calls_a_measurement(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[1], q[1])
    measures_first(q, theta)


@cudaq.kernel
def calls_feedback(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[1], q[1])
    feeds_back(q, theta)


@cudaq.kernel
def calls_a_reset(theta: list[float]):
    """A reset in a called kernel, beside an angle undone: the second qubit is turned back
    by the first argument and on by the second."""
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[1])
    resets_first(q, theta)


#: A constant one kernel below reads from a list it captured from Python.
HELD = [0.4, 1.1]
#: The kernel ``undoes_the_bound`` calls and undoes: rebound by the check that uses it.
part = turns_each


@cudaq.kernel
def quarter_turn() -> float:
    """A called kernel that returns a number, and measures nothing."""
    return 0.7853981633974483


@cudaq.kernel
def measures_and_tells(q: cudaq.qview) -> float:
    """One that measures a qubit on its way to the number."""
    h(q[0])
    mz(q[0])
    return 0.7853981633974483


@cudaq.kernel
def turns_exchanged(q: cudaq.qview, w: list[float]):
    """``turns_each`` with its two angles exchanged."""
    rx(w[1], q[0])
    rx(w[0], q[1])


@cudaq.kernel
def undoes_beside_a_number(theta: list[float]):
    """An angle a called kernel returns, beside one written undone."""
    q = cudaq.qvector(2)
    ry(quarter_turn(), q[0])
    x.ctrl(q[0], q[1])
    rx.adj(theta[0], q[1])
    ry(theta[1], q[0])


@cudaq.kernel
def undoes_beside_a_measured_number(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[1])
    ry(measures_and_tells(q), q[1])
    ry(theta[1], q[0])


@cudaq.kernel
def overlap_on_a_slice(a: list[float], b: list[float]):
    """``overlap`` on two qubits of three, the register handed on as a slice."""
    q = cudaq.qvector(3)
    h(q[2])
    encoder(q[0:2], a)
    cudaq.adjoint(encoder, q[0:2], b)
    x.ctrl(q[1], q[2])


@cudaq.kernel
def written_undone_then_calls(theta: list[float]):
    """u3 written ``.adj``, which CUDA-Q hands over as u3's inverse -- its angles
    negated, the last two exchanged -- before a call."""
    q = cudaq.qvector(2)
    h(q)
    u3.adj(theta[0], theta[1], theta[2], q[0])
    encoder(q, theta)


@cudaq.kernel
def calls_then_written_undone(theta: list[float]):
    """The same gates, the call first."""
    q = cudaq.qvector(2)
    h(q)
    encoder(q, theta)
    u3.adj(theta[0], theta[1], theta[2], q[0])


@cudaq.kernel
def written_undone_alone(theta: list[float]):
    """u3 written ``.adj`` in a kernel that calls no other and computes no angle."""
    q = cudaq.qvector(2)
    h(q)
    u3.adj(theta[0], theta[1], theta[2], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def holds_then_undoes(theta: list[float]):
    """A constant read from a captured list, which the lift does not follow, written
    before a kernel undone."""
    q = cudaq.qvector(2)
    ry(HELD[0], q[1])
    cudaq.adjoint(encoder, q, theta)


@cudaq.kernel
def undoes_then_holds(theta: list[float]):
    """The same gates, the call first."""
    q = cudaq.qvector(2)
    cudaq.adjoint(encoder, q, theta)
    ry(HELD[0], q[1])


@cudaq.kernel
def loops_then_undoes(theta: list[float]):
    """A loop CUDA-Q does not count -- its bound a float -- before a kernel undone: the
    undone angles are read from capture, which runs the loop."""
    q = cudaq.qvector(2)
    i = 0
    while i < 3.0:
        x.ctrl(q[0], q[1])
        h(q[0])
        i += 1
    cudaq.adjoint(encoder, q, theta)


@cudaq.kernel
def undoes_the_bound(a: list[float], b: list[float]):
    """``part`` at one list, then ``part`` undone at another: whichever kernel that name
    is bound to at the call."""
    q = cudaq.qvector(2)
    h(q[0])
    part(q, a)
    x.ctrl(q[0], q[1])
    cudaq.adjoint(part, q, b)


def _both_signs(seed: int, *widths: int, rows: int = ROWS) -> list[torch.Tensor]:
    """``rows`` rows an argument, in (-4, 4): below zero and past 3.0, where no probe of
    capture's falls."""
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(rows, n, generator=g) * 8 - 4 for n in widths]


def _amplitudes(label, kernel, args) -> bool:
    """get_state_batch's every amplitude on both targets against cudaq.get_state on
    qpp-cpu, for the same rows, in this run. Leaves the cuqml target selected."""
    # Fixed in place: a ``float`` argument is taken through ``_own``, as ``_on_targets``
    # takes it; a kernel of lists is handed what it was.
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.from_numpy(np.stack([np.array(cudaq.get_state(
            kernel, *_own(kernel, [a[r].double().tolist() for a in args])), dtype=complex)
            for r in range(len(args[0]))]))
        n = want.shape[1].bit_length() - 1
        # Every basis state, qubit i's bit worth 2**i, as cudaq.get_state orders them.
        basis = ["".join(str(k >> i & 1) for i in range(n)) for k in range(2 ** n)]
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            got = cuqml.get_state_batch(
                kernel, *_own(kernel, [a.cuda() for a in args])).amplitudes(basis)
            d = (got.cpu().to(torch.complex128) - want).abs().max().item()
            ok &= _report(f"{label}, {target}: amplitudes", d < TOL,
                          f"max |cuqml - cudaq.get_state| = {d:.2e}")
    except Exception as e:  # noqa: BLE001
        ok = _report(f"{label}: amplitudes", False, " ".join(str(e).split())[:130])
    finally:
        cudaq.set_target("cuqml")
    return ok


def _certain(kernel, rows, flag: bool):
    """cudaq.sample's one outcome a row, under ``explicit_measurements`` or not, on the
    target selected -- or None where a row has more than one."""
    counts = [cudaq.sample(kernel, *row, shots_count=16, explicit_measurements=flag)
              for row in rows]
    keys = [c.most_probable() for c in counts]
    return keys if all(c.count(k) == 16 for c, k in zip(counts, keys)) else None


def check_overlap() -> bool:
    """U(a), then U(b) undone by ``cudaq.adjoint``: the circuit a fidelity or a quantum
    kernel is written as, which every batched call refused on both targets.

    The adjoint negates the angles it undoes, so none of them is a bare argument, and the
    IR of ``overlap`` holds two calls and no gate to read an angle from. Nothing in it
    or in the kernel it calls is arithmetic on an argument, so each such angle is an
    argument negated, and is read as that. Held to CUDA-Q on qpp-cpu, on rows of both
    signs: values and gradients on both targets, under both diff_methods, at both
    precisions; amplitudes; a batch of one; and one row with no batch axis.
    """
    a, b = _both_signs(31, 2, 2)
    ok = _on_targets("U(a), U(b) undone", overlap, H2, [a, b], precisions=("fp32", "fp64"))
    ok &= _amplitudes("U(a), U(b) undone", overlap, [a, b])
    program = next(p for key, p in cuqml._torch._PROGRAMS.items() if key[0] is overlap)
    ok &= _report("U(a), U(b) undone: lifted", program.lifted is not None,
                  "the undone angles are the arguments' negatives, in torch")
    ok &= _on_targets("U(a), U(b) undone, a batch of one", overlap, H2, [a[:1], b[:1]])
    try:
        cudaq.set_target("qpp-cpu")
        one = cudaq.observe(overlap, H2, a[0].double().tolist(),
                            b[0].double().tolist()).expectation()
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            got = cuqml.observe_batch(overlap, H2, a[0].cuda(), b[0].cuda())
            ok &= _report(f"U(a), U(b) undone, {target}: one row, no batch axis",
                          got.dim() == 0 and abs(got.item() - one) < TOL,
                          f"|cuqml - cudaq.observe| = {abs(got.item() - one):.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_undone_forms() -> bool:
    """Each way CUDA-Q hands over a kernel that is undone, on rows of both signs: values,
    gradients under both diff_methods and amplitudes, on both targets.

    One kernel undone, handed one angle. u3 undone, with r1 bare and under a control:
    CUDA-Q's adjoint of u3 negates its three angles where they stand, which is not u3's
    inverse, and it is CUDA-Q's answer that is followed -- the premise, from CUDA-Q
    alone, is that ``phased`` and then ``phased`` undone does not leave the state it
    started from, so the true inverse would not pass here. An adjoint inside an adjoint,
    whose inner angles are bare again; ``cudaq.adjoint`` inside ``cudaq.control``, and
    ``cudaq.control`` inside ``cudaq.adjoint``; and formal ``float`` arguments, bound to
    elements.

    Then what the kernel's own IR cannot be read for, beside a call: an angle a called
    kernel returns; the register handed on as a slice; u3 written ``.adj``; a constant
    from a captured list; a loop CUDA-Q does not count. None of it is arithmetic on an
    argument, so the undone angles are read from capture all the same -- and whichever
    is written first, the call or the other, which is what two of them are written
    twice for.
    """
    cases = [("one kernel undone", undoes_one, H2, (1,)),
             ("u3 and r1 undone", undoes_phased, H2, (4,)),
             ("u3 and r1, then undone", phased_then_undone, H2, (4,)),
             ("an adjoint inside an adjoint", undoes_an_undoing, H2, (3,)),
             ("an adjoint inside a control", controls_an_undoing, H3, (3,)),
             ("a control inside an adjoint", undoes_a_controlling, H2, (3,)),
             ("float formals, undone and called", undoes_floats, H2, (3,)),
             ("a called kernel's number, beside one undone", undoes_beside_a_number, H2,
              (2,)),
             ("a slice, called and undone", overlap_on_a_slice, H3, (2, 2)),
             ("u3 written undone, then a call", written_undone_then_calls, H2, (3,)),
             ("a call, then u3 written undone", calls_then_written_undone, H2, (3,)),
             ("a captured list's constant, then one undone", holds_then_undoes, H2, (2,)),
             ("one undone, then a captured list's constant", undoes_then_holds, H2, (2,)),
             ("an uncounted loop, then one undone", loops_then_undoes, H2, (2,))]
    ok = True
    for seed, (label, kernel, h, widths) in enumerate(cases, start=40):
        args = _both_signs(seed, *widths)
        ok &= _on_targets(label, kernel, h, args)
        ok &= _amplitudes(label, kernel, args)
    theta = _both_signs(41, 4)[0]
    try:
        cudaq.set_target("qpp-cpu")
        back = max(1.0 - abs(np.array(cudaq.get_state(phased_then_undone, row))[0])
                   for row in theta.double().tolist())
        ok &= _report("u3 undone: premise", back > PREMISE,
                      f"CUDA-Q's adjoint of u3 is not its inverse: 1 - |<00|psi>| = {back:.2f}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_undone_sampled() -> bool:
    """sample_batch on an overlap circuit whose outcome is certain: every angle 0 or pi,
    which leaves a basis state -- qubit i set where ``a[i]`` and ``b[i]`` differ. The rows
    set the first qubit alone, the second alone, both and neither, so an outcome read
    backwards is not the outcome. Every shot of every row against cudaq.sample, on both
    targets, as sampled and under ``explicit_measurements``, where CUDA-Q gives the keys
    in the order the ``mz`` calls ran: the same keys backwards.

    And a reset in a called kernel beside an angle undone, where the state vector's
    sample_batch collapses as it does for any kernel: the second qubit is turned back a
    quarter turn and on by one, a certain outcome only where the first is negated.
    """
    pi = torch.pi
    a = torch.tensor([[pi, 0.0], [0.0, pi], [pi, pi], [pi, 0.0]])
    b = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [pi, 0.0]])
    rows = list(zip(a.double().tolist(), b.double().tolist()))
    quarter = torch.tensor([[pi / 2, pi / 2], [pi / 2, 3 * pi / 2], [pi, 0.0], [0.0, 0.0]])
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = {flag: _certain(overlap_measured, rows, flag) for flag in (False, True)}
        ok &= _report("U(a), U(b) undone, sampled: premise",
                      None not in want.values() and len(set(want[False])) == 4
                      and want[True] == [k[::-1] for k in want[False]]
                      and want[True] != want[False],
                      f"cudaq.sample's keys are {want[False]}, and {want[True]} under the flag")
        reset = _certain(calls_a_reset, [(row,) for row in quarter.double().tolist()], False)
        ok &= _report("a reset in a called kernel, sampled: premise",
                      reset is not None and len(set(reset)) > 1,
                      f"cudaq.sample's outcomes are certain, and are {reset}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            for flag in (False, True):
                got = cuqml.sample_batch(overlap_measured, a.cuda(), b.cuda(), shots_count=16,
                                         explicit_measurements=flag).cpu()
                seen = [sorted(set(got[r].tolist())) for r in range(4)]
                ok &= _report(f"U(a), U(b) undone, sampled, {target}"
                              + ", explicit_measurements" * flag,
                              seen == [[int(w, 2)] for w in want[flag]],
                              f"cudaq.sample gives {want[flag]}, cuqml's shots per row {seen}")
        cudaq.set_target("cuqml")
        got = cuqml.sample_batch(calls_a_reset, quarter.cuda(), shots_count=16).cpu()
        seen = [sorted(set(got[r].tolist())) for r in range(4)]
        ok &= _report("a reset in a called kernel, sampled, cuqml",
                      reset is not None and seen == [[int(w, 2)] for w in reset],
                      f"cudaq.sample gives {reset}, cuqml's shots per row {seen}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_undone_layer() -> bool:
    """TorchLayer on the overlap circuit of one list: the inputs encoded, the layer's
    weights undone. Forward against cudaq.observe, and the gradient that reaches the
    weights against cudaq.gradients, on both targets and under both diff_methods."""
    x = _both_signs(32, 2)[0]
    ok = True
    try:
        for target, method in itertools.product(("cuqml", "cuqml-tensornet"),
                                                ("adjoint", "parameter-shift")):
            cudaq.set_target(target)
            torch.manual_seed(13)
            layer = cuqml.TorchLayer(overlap_halves, (2,), [H2], diff_method=method).cuda()
            out = layer(x.cuda())
            out.sum().backward()
            w = layer.weights.detach().double().cpu().tolist()

            def objective(weights):
                return sum(cudaq.observe(overlap_halves, H2,
                                         x[r].double().tolist() + list(weights))
                           .expectation() for r in range(ROWS))

            cudaq.set_target("qpp-cpu")
            ref = torch.tensor([cudaq.observe(overlap_halves, H2, x[r].double().tolist() + w)
                                .expectation() for r in range(ROWS)], dtype=torch.float64)
            cd = torch.tensor(cudaq.gradients.CentralDifference().compute(
                w, objective, objective(w)), dtype=torch.float64)
            d = (out.detach().double().cpu().squeeze(-1) - ref).abs().max().item()
            dg = (layer.weights.grad.double().cpu() - cd).abs().max().item()
            ok &= _report(f"TorchLayer on the overlap circuit, {target}, {method}",
                          d < TOL and dg < TOL,
                          f"max |forward - cudaq.observe| = {d:.1e}, "
                          f"|weights' gradient - CentralDifference| = {dg:.1e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_calls_untouched() -> bool:
    """A kernel that calls another and has nothing for the probes to leave unexplained
    runs as it always did: a plain call with bare angles, ``cudaq.control`` of one,
    ``cudaq.adjoint`` of fixed gates. Each against CUDA-Q, and none of them lifted --
    read by the gather alone."""
    cases = [("a plain call, bare angles", calls_bare, H2, 2),
             ("a controlled call, bare angles", controls_bare, H3, 2),
             ("fixed gates undone", undoes_fixed, H2, 2)]
    ok = True
    for seed, (label, kernel, h, width) in enumerate(cases, start=50):
        args = _both_signs(seed, width)
        ok &= _on_targets(label, kernel, h, args)
        ok &= _amplitudes(label, kernel, args)
        lifted = [p.lifted for key, p in cuqml._torch._PROGRAMS.items() if key[0] is kernel]
        ok &= _report(f"{label}: no lift", len(lifted) > 0 and not any(lifted),
                      f"{len(lifted)} programs, read by the gather alone, as before")
    return ok


def check_undone_refusals() -> bool:
    """What reading an undone angle from two probes cannot stand behind, refused by name
    on both targets, at every build.

    Arithmetic in a called kernel: undone, sqrt(w * w) is minus the argument wherever
    capture's probes fall -- what the adjoint makes of a bare angle, at both -- and the
    argument itself below zero. The premise is CUDA-Q's: its rows below zero are not
    what minus the argument gives them. The IR of the called kernel says it is
    arithmetic, and the kernel keeps the refusal it had; so does one that computes an
    angle of its own beside a kernel it undoes.

    Two rotations about one axis that CUDA-Q hands over as one, at an angle that is no
    argument and no argument's negative. A branch on a result in a called kernel, in the
    words that has from every batched call. And a reset in one, which observe_batch
    refuses as it refuses any collapse.

    And u3 written ``.adj`` in a kernel that calls no other: the lift does not read it,
    and the refusal does not say the kernel computes an angle, which it does not.

    Beside them, two rows of what is no such case: a measurement in a called kernel, and
    the same in one that returns a number, of which CUDA-Q's check says only that. An
    expectation refuses it as it does anywhere, CUDA-Q's check of the kernel a call is
    handed not seeing it -- the premise is that cudaq.observe on qpp-cpu answers the
    kernel, and not with one value -- and sample_batch and get_state_batch answer it as
    cudaq.sample and cudaq.get_state do (``check_measured_beside_one_undone``).
    """
    theta = torch.tensor([[0.7, 0.3], [-0.7, 1.1], [-2.2, -0.4], [1.9, 2.0]])
    rows = theta.double().tolist()
    cases = [("arithmetic in a kernel undone", undoes_folded, [theta],
              ("'undoes_folded' computes the angle", "calls another kernel")),
             ("an undone kernel beside arithmetic", undoes_beside_arithmetic, [theta],
              ("'undoes_beside_arithmetic' computes the angle", "calls another kernel")),
             ("rotations handed over as one", undoes_what_meets, list(theta.T),
              ("calls another kernel", "nor one negated", "hands over as one",
               "into 'undoes_what_meets' itself")),
             # Fixed in place: the two below named the remedy "Measure in '...' itself",
             # where the refusal was _negated's own, on that path alone. It is the
             # expectation's refusal of any kernel whose called kernel measures now, and a
             # kernel measuring itself is refused as well: it says to pass one without.
             ("a measurement in a called kernel", calls_a_measurement, [theta],
              ("calls 'measures_first', which measures", "without the measurement")),
             ("a measurement in one that returns", undoes_beside_a_measured_number, [theta],
              ("calls 'measures_and_tells', which measures", "without the measurement")),
             ("u3 written undone, no call", written_undone_alone,
              [torch.cat([theta, theta[:, :1]], dim=1)],
              ("'written_undone_alone' hands the simulator at least one angle that is "
               "neither an argument of its own nor a constant", "the adjoint of quake.u3")),
             ("a branch on a result in a called kernel", calls_feedback, [theta],
              ("'calls_feedback' branches on a measurement result",)),
             ("a reset in a called kernel", calls_a_reset, [theta],
              ("this kernel applies reset to qubit 0",))]
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want, bare = (torch.tensor([cudaq.observe(kernel, H2, row).expectation()
                                    for row in rows]) for kernel in (undoes_folded,
                                                                     undoes_bare_pair))
        apart = (want - bare).abs().max().item()
        ok &= _report("arithmetic in a kernel undone: premise", apart > PREMISE,
                      f"max |cudaq.observe - minus the argument's| = {apart:.2f}")
        # Fixed in place: at the rows above, two passes of calls_a_measurement agreed
        # throughout about three runs in a thousand, and the premise failed with them. A
        # quarter turn before each measurement is an even chance at every row, so two
        # passes over sixteen rows agree throughout once in 65,536 runs.
        quarter = torch.pi / 2
        drawn = [[quarter, 0.3], [-quarter, 1.1], [quarter, -0.4], [-quarter, 2.0]]
        for label, kernel in (("a measurement in a called kernel", calls_a_measurement),
                              ("a measurement in one that returns",
                               undoes_beside_a_measured_number)):
            twice = [torch.tensor([cudaq.observe(kernel, H2, row).expectation()
                                   for row in drawn * 4]) for _ in range(2)]
            apart = (twice[0] - twice[1]).abs().max().item()
            ok &= _report(f"{label}: premise", apart > PREMISE,
                          f"cudaq.observe answers it, {apart:.2f} apart from one call to "
                          f"the next")
        for label, kernel, args, needles in cases:
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                refused, said = _refusals(kernel, H2, [a.cuda() for a in args], needles)
                ok &= _report(f"{label}: refused, {target}", refused == BUILDS,
                              f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


class _Scripted:
    """Capture's generator with its first draws scripted; the ones after are its own."""

    def __init__(self, own, script):
        self.own, self.script = own, list(script)

    def uniform(self, low, high):
        return self.script.pop(0) if self.script else self.own.uniform(low, high)


class _Probes:
    """The probes capture draws while this is entered, each draw as ``_probes`` hands it
    back: how a check that scripts the generator sees that the draw it scripted is the
    one a kernel was captured at."""

    def __enter__(self) -> list:
        self.real, drawn = cuqml._torch._probes, []

        def watched(*args):
            drawn.append(self.real(*args))
            return drawn[-1]

        cuqml._torch._probes = watched
        return drawn

    def __exit__(self, *raised) -> None:
        cuqml._torch._probes = self.real


def check_probes_that_hold_still() -> bool:
    """Capture's two probes drawn equal for an argument, as its generator draws them about
    once in ten million at fp32.

    An angle that is minus an argument is told from a constant by moving between the
    probes. With that argument's two values equal it held still, was filed as a constant,
    and every row got the probe's. The generator is made to draw the pair, the first two
    values of a build; capture draws again, and the rows are CUDA-Q's -- which are first
    seen to differ, so that no one angle answers them.
    """
    theta = torch.tensor([[0.7], [-1.9], [2.6], [-0.4]])
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(undoes_one, H2, row).expectation()
                             for row in theta.double().tolist()])
        apart = (want - want[0]).abs().max().item()
        ok &= _report("probes that hold still: premise", apart > PREMISE,
                      f"max |cudaq.observe - the first row's| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cuqml._torch._RNG = scripted = _Scripted(own, [1.25, 1.25])
            with _Probes() as drawn:
                got = cuqml.observe_batch(cudaq.kernel(undoes_one.kernelFunction), H2,
                                          theta.cuda())
            # The premise that the scripted draw took place: without it the check
            # passes on an engine that draws its values in another order, where the pair
            # lands elsewhere and nothing holds still. Both scripted values were drawn,
            # and neither is a probe the kernel was captured at: the pair was the
            # argument's, and was drawn again.
            kept = [probe[0] for probe in drawn[0]]
            ok &= _report(f"probes that hold still, {target}: premise",
                          not scripted.script and 1.25 not in kept,
                          f"1.25 was drawn twice for the argument; its probes are "
                          f"{kept[0]:.4f} and {kept[1]:.4f}")
            d = (got.double().cpu() - want).abs().max().item()
            ok &= _report(f"probes that hold still, {target}", d < TOL,
                          f"max |cuqml - cudaq.observe| = {d:.2e}")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


def check_sums_that_hold_still() -> bool:
    """Capture's two probes drawn so that an angle CUDA-Q makes of two arguments is one
    number at both, as its generator draws them about once in ten million at fp32.

    ``undoes_what_meets`` hands one rotation over at ``a - b``. Held still, that was
    filed as a constant, and every row got the probes' difference: the same hole as an
    argument that holds still, one coincidence wide, and as wrong. The generator is
    made to draw such probes, the first four values of a build. An angle that holds
    still is looked at again at a third probe, where this one is another number: it
    is one the probes cannot explain, and the kernel is refused as it is at any other
    build, by name. The premise is CUDA-Q's: its rows differ, so no one angle answers
    them.
    """
    a, b = torch.tensor([0.7, -1.9, 2.6, -0.4]), torch.tensor([1.3, 0.2, -2.2, 3.1])
    needles = ("calls another kernel", "nor one negated", "hands over as one")
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(undoes_what_meets, H2, x, y).expectation()
                             for x, y in zip(a.double().tolist(), b.double().tolist())])
        apart = (want - want[0]).abs().max().item()
        ok &= _report("a sum that holds still: premise", apart > PREMISE,
                      f"max |cudaq.observe - the first row's| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cuqml._torch._RNG = _Scripted(own, [1.25, 0.5, 2.0, 1.25])
            with _Probes() as drawn:
                try:
                    got = cuqml.observe_batch(
                        cudaq.kernel(undoes_what_meets.kernelFunction), H2, a.cuda(),
                        b.cuda())
                    d = (got.double().cpu() - want).abs().max().item()
                    ok &= _report(f"a sum that holds still: refused, {target}", False,
                                  f"was accepted; max |cuqml - cudaq.observe| = {d:.2e}")
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
                    ok &= _report(f"a sum that holds still: refused, {target}",
                                  all(needle in said for needle in needles), said[:60])
            # The premise that the scripted draw took place. The kernel is refused at
            # any build, so on an engine that draws its values in another order -- where
            # the difference does not hold still -- the row above would pass with the
            # hole open.
            ok &= _report(f"a sum that holds still, {target}: premise",
                          drawn[:1] == [[[1.25, 0.5], [2.0, 1.25]]],
                          f"capture's probes were {drawn[:1]}: a - b is 0.75 at both")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


def check_undone_kernel_rebound() -> bool:
    """The kernel an overlap circuit calls and undoes, rebound between batched calls on
    one kernel object: to one with the same gates and its angles exchanged, to one that
    computes an angle, and back.

    CUDA-Q binds a called kernel at the call, as it binds a captured number, and a
    program is kept for what was bound at its capture (verify/arguments.py). Which
    argument each undone angle is minus is part of that program, so a call that binds
    another kernel has to read it anew: each step against CUDA-Q on both targets, under
    both diff_methods, and the step that binds arithmetic refused by name. A step shows
    something only if CUDA-Q's own rows moved at it, which is the premise.
    """
    a, b = _both_signs(33, 2, 2)
    rows = list(zip(a.double().tolist(), b.double().tolist()))
    ok, before = True, None
    try:
        for label, bound in (("turns_each", turns_each), ("its angles exchanged",
                                                          turns_exchanged),
                             ("arithmetic", folds), ("turns_each again", turns_each)):
            globals().update(part=bound)
            if bound is folds:
                for target in ("cuqml", "cuqml-tensornet"):
                    cudaq.set_target(target)
                    try:
                        cuqml.observe_batch(undoes_the_bound, H2, a.cuda(), b.cuda())
                        said = "was accepted"
                    except Exception as e:  # noqa: BLE001
                        said = " ".join(str(e).split())
                    ok &= _report(f"a kernel undone, rebound to {label}: refused, {target}",
                                  "'undoes_the_bound' computes the angle" in said
                                  and "calls another kernel" in said, said[:60])
                continue
            cudaq.set_target("qpp-cpu")
            now = torch.tensor([cudaq.observe(undoes_the_bound, H2, *row).expectation()
                                for row in rows], dtype=torch.float64)
            if before is not None:
                moved = (now - before).abs().max().item()
                ok &= _report(f"a kernel undone, rebound to {label}: premise",
                              moved > PREMISE, f"max |cudaq.observe - before| = {moved:.2f}")
            before = now
            ok &= _on_targets(f"a kernel undone, bound to {label}", undoes_the_bound, H2,
                              [a, b])
    finally:
        globals().update(part=turns_each)
        cudaq.set_target("cuqml")
    return ok

@cudaq.kernel
def spins(q: cudaq.qubit, a: float):
    rx(a, q)


@cudaq.kernel
def undoes_beside_a_third(a: float, b: float, c: float):
    """``undoes_what_meets`` with a third argument, undone on the other qubit: CUDA-Q
    hands over one rotation at ``a - b`` and one at ``-c``."""
    q = cudaq.qvector(2)
    turn(q[0], a)
    cudaq.adjoint(turn, q[0], b)
    cudaq.adjoint(spins, q[1], c)
    x.ctrl(q[0], q[1])


#: What switches the measurement in ``measures_if_told`` on: off, as captured here.
TOLD = False


@cudaq.kernel
def measures_if_told(q: cudaq.qview):
    if TOLD:
        mz(q[0])


@cudaq.kernel
def measures_in_x(q: cudaq.qview, w: list[float]):
    rx(w[1], q[1])
    mx(q[1])


@cudaq.kernel
def measures_in_a_loop(q: cudaq.qview, w: list[float]):
    """A measurement inside a branch inside a loop: on the second of two passes."""
    rx(w[1], q[1])
    for i in range(2):
        h(q[1])
        if i == 1:
            mz(q[1])


@cudaq.kernel
def measures_only(q: cudaq.qview):
    mz(q[1])


@cudaq.kernel
def calls_one_that_measures(q: cudaq.qview, w: list[float]):
    rx(w[1], q[1])
    measures_only(q)


@cudaq.kernel
def calls_a_measurement_in_x(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[0])
    measures_in_x(q, theta)


@cudaq.kernel
def calls_a_measurement_in_a_loop(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[0])
    measures_in_a_loop(q, theta)


@cudaq.kernel
def calls_a_measurement_two_down(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[0])
    calls_one_that_measures(q, theta)


@cudaq.kernel
def calls_a_measurement_switched_off(theta: list[float]):
    q = cudaq.qvector(2)
    rx.adj(theta[0], q[0])
    measures_if_told(q)
    ry(theta[1], q[1])


@cudaq.kernel
def undoes_after_measuring(theta: list[float]):
    """A qubit measured where its outcome is certain, then controlled on and turned,
    beside a kernel undone."""
    q = cudaq.qvector(2)
    x(q[0])
    turn(q[1], theta[0])
    mz(q[0])
    x.ctrl(q[0], q[1])
    cudaq.adjoint(spins, q[1], theta[1])
    cudaq.adjoint(turn, q[0], theta[0])


def check_a_sum_that_is_an_argument_negated() -> bool:
    """Capture's two probes drawn so that an angle CUDA-Q makes of two arguments is minus
    a third at both, as its generator draws them about twice in 1e16 builds at fp32.

    ``undoes_beside_a_third`` hands one rotation over at ``a - b``. Minus ``c`` at both
    probes, it was read as ``c`` negated -- which is what the adjoint beside it makes of
    ``c`` -- and every row got that. The generator is made to draw such probes, the first
    six values of a build, and the premise is that it did. An angle read as an argument
    negated is looked at again at a third probe, where this one is not minus ``c``: the
    kernel is refused as it is at any other build, by name. CUDA-Q's rows differ, so no
    one reading of the angle answers them.
    """
    args = [torch.tensor(column) for column in ([0.7, -1.9, 2.6, -0.4],
                                                 [1.3, 0.2, -2.2, 3.1],
                                                 [0.4, 1.7, -0.9, 2.2])]
    needles = ("calls another kernel", "nor one negated", "at a third", "hands over as one")
    script = [0.5, 1.75, 1.25, 1.0, 2.5, 1.5]
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(undoes_beside_a_third, H2, *row).expectation()
                             for row in zip(*(a.double().tolist() for a in args))])
        apart = (want - want[0]).abs().max().item()
        ok &= _report("a sum that is an argument negated: premise", apart > PREMISE,
                      f"max |cudaq.observe - the first row's| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cuqml._torch._RNG = _Scripted(own, script)
            with _Probes() as drawn:
                try:
                    got = cuqml.observe_batch(
                        cudaq.kernel(undoes_beside_a_third.kernelFunction), H2,
                        *(a.cuda() for a in args))
                    d = (got.double().cpu() - want).abs().max().item()
                    said = f"was accepted; max |cuqml - cudaq.observe| = {d:.2e}"
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
            ok &= _report(f"a sum that is an argument negated, {target}: premise",
                          drawn[:1] == [[script[:3], script[3:]]],
                          f"capture's probes were {drawn[:1]}: a - b is -c at both")
            ok &= _report(f"a sum that is an argument negated: refused, {target}",
                          all(needle in said for needle in needles), said[:60])
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


def check_measurements_in_called_kernels() -> bool:
    """A measurement in a kernel that another calls, beside an angle read as negated,
    wherever in the called kernel it stands: refused by name on both targets, at every
    build.

    CUDA-Q's check of a kernel is asked of the one a call is handed, so a measurement in
    a kernel that one calls goes unseen, and the answer would be the circuit with nothing
    collapsed. The called kernels' own IR is asked instead: here for a measurement in X,
    for one inside a branch inside a loop, and for one in a kernel the called kernel
    calls in turn. The premise for each is CUDA-Q's: cudaq.observe on qpp-cpu answers
    the kernel, and not with one value from one call to the next.

    A measurement in a branch that a captured value switches off never runs -- the
    premise, CUDA-Q's too, is that its rows are the same call after call -- and the kernel
    is answered as cudaq.observe answers it, at every build.

    (Fixed in place: the refusal was ``_negated``'s, on the path an angle read as negated
    takes, and told the caller to measure in the calling kernel, which an expectation
    refuses too. It is the expectation's own now, on any path, and its remedy a kernel
    without the measurement. It named the kernel that measures as the one called, two
    calls down too, and says now which is called and which measures. And the called
    kernel's IR was asked as it is written, so the kernel whose measurement is switched
    off was refused, in words that said so; whether a called kernel measures is what
    capture sees run now, and that one is answered.)
    """
    # A quarter turn before each measurement: an even chance at every row, so two passes
    # over sixteen rows agree throughout once in 65,000 runs.
    quarter = torch.pi / 2
    theta = torch.tensor([[0.7, quarter], [-0.7, -quarter], [-2.2, quarter],
                          [1.9, -quarter]])
    rows = theta.double().tolist()
    h = H2 + 0.6 * cudaq.spin.x(1)
    cases = [("a measurement in X", calls_a_measurement_in_x, "'measures_in_x'", True),
             ("a measurement in a loop's branch", calls_a_measurement_in_a_loop,
              "'measures_in_a_loop'", True),
             ("a measurement two calls down", calls_a_measurement_two_down,
              "'calls_one_that_measures', which calls 'measures_only'", True),
             ("a measurement switched off", calls_a_measurement_switched_off,
              "'measures_if_told'", False)]
    ok = True
    try:
        for label, kernel, callee, runs in cases:
            cudaq.set_target("qpp-cpu")
            twice = [torch.tensor([cudaq.observe(kernel, h, row).expectation()
                                   for row in rows * 4]) for _ in range(2)]
            apart = (twice[0] - twice[1]).abs().max().item()
            ok &= _report(f"{label}: premise", apart > PREMISE if runs else apart < 1e-12,
                          f"cudaq.observe answers it, {apart:.2f} apart from one call to "
                          f"the next")
            if not runs:
                # Fixed in place: refused at every build, and held to cudaq.observe at every
                # build now; see the docstring.
                for target in ("cuqml", "cuqml-tensornet"):
                    cudaq.set_target(target)
                    same, said = 0, "every build agrees"
                    for _ in range(BUILDS):
                        try:
                            got = cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction),
                                                      h, theta.cuda())
                            d = (got.double().cpu() - twice[0][:len(rows)]).abs().max().item()
                            same += d < TOL
                            if d >= TOL:
                                said = f"max |cuqml - cudaq.observe| = {d:.2e}"
                        except Exception as e:  # noqa: BLE001
                            said = " ".join(str(e).split())
                    ok &= _report(f"{label}, {target}", same == BUILDS,
                                  f"{same} of {BUILDS} builds; {said[:44]}")
                continue
            # Fixed in place: the remedy was f"Measure in '{kernel.name}' itself", the
            # words of _negated's refusal, which is folded into the expectation's own;
            # measured in the kernel itself, it is refused too, so it says to pass one
            # without the measurement. And the callee was the kernel that measures, two
            # calls down too, where the kernel calls another that calls it: it is the
            # kernels the call goes through now, the one that measures last.
            needles = (f"calls {callee}, which measures", "without the measurement")
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                refused, said = _refusals(kernel, h, [theta.cuda()], needles)
                ok &= _report(f"{label}: refused, {target}", refused == BUILDS,
                              f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_measured_beside_one_undone() -> bool:
    """A measurement in a called kernel beside an angle read as an argument negated, as
    the calls that take a measurement read it: sample_batch draws it as cudaq.sample does,
    on both targets, and get_state_batch collapses it as cudaq.get_state does on the state
    vector, at every build -- on rows where the measured qubit is certain, so that each is
    one answer a row, held exactly. On the tensor network get_state_batch refuses it, as
    any kernel that measures: it holds no state to collapse.

    Both calls refused the kernel by name, on that path alone, where the expectation's
    refusal is now; the two answer it as they answer such a kernel anywhere else.
    """
    theta = torch.tensor([[0.0, 0.7], [math.pi, -1.1], [math.pi, 2.2], [0.0, -0.4]])
    rows = theta.double().tolist()
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        keys = _certain(calls_a_measurement, [[row] for row in rows], False)
        thrice = [np.stack([np.array(cudaq.get_state(calls_a_measurement, row), dtype=complex)
                            for row in rows]) for _ in range(3)]
        steady = max(np.abs(thrice[0] - again).max() for again in thrice[1:])
        ok &= _report("measured, called beside one undone: premise",
                      keys is not None and len(set(keys)) == 2 and steady < 1e-12,
                      f"cudaq.sample's outcomes are certain, and are {keys}; "
                      f"cudaq.get_state is one state at three calls, {steady:.1e} apart")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            same, said = 0, "every build agrees"
            for _ in range(BUILDS):
                try:
                    out = cuqml.sample_batch(cudaq.kernel(calls_a_measurement.kernelFunction),
                                             theta.cuda(), shots_count=16).cpu()
                    seen = [sorted(set(out[r].tolist())) for r in range(len(rows))]
                    good = keys is not None and seen == [[int(k, 2)] for k in keys]
                    same += good
                    if not good:
                        said = f"shots {seen} vs cudaq.sample's {keys}"
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
            ok &= _report(f"measured, called beside one undone, sampled, {target}",
                          same == BUILDS, f"{same} of {BUILDS} builds; {said[:50]}")
        cudaq.set_target("cuqml")
        same, said = 0, "every build agrees"
        for _ in range(BUILDS):
            try:
                got = cuqml.get_state_batch(cudaq.kernel(calls_a_measurement.kernelFunction),
                                            theta.cuda())
                d = float(np.abs(got.cpu().numpy() - thrice[0]).max())
                same += d < TOL
                if d >= TOL:
                    said = f"max |cuqml - cudaq.get_state| = {d:.2e}"
            except Exception as e:  # noqa: BLE001
                said = " ".join(str(e).split())
        ok &= _report("measured, called beside one undone, its state, cuqml", same == BUILDS,
                      f"{same} of {BUILDS} builds; {said[:50]}")
        cudaq.set_target("cuqml-tensornet")
        refused, said = _state_refusals(calls_a_measurement, [theta.cuda()], (
            "cuqml.get_state_batch", "holds no state to collapse"))
        ok &= _report("measured, called beside one undone, its state: refused, "
                      "cuqml-tensornet", refused == BUILDS,
                      f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_gated_on_after_a_measurement() -> bool:
    """get_state_batch on a kernel that measures a qubit and applies a gate to it
    afterwards, where its angles are read as arguments negated.

    cudaq.get_state collapses the qubit where the kernel measures it and runs the gates
    after it on what is left, and so does get_state_batch on the state vector: the
    measured qubit is certain, so CUDA-Q's state is one state call after call, and it is
    held to it row by row. Refused on the tensor network, as any kernel that measures is.
    (Fixed in place: refused by name on the state vector, while a batched call collapsed
    once, after its last gate; see ``_gated_on``.)
    """
    return _gated_on("gated on after a measurement, undone", undoes_after_measuring,
                     _both_signs(34, 2))


@cudaq.kernel
def phases(q: cudaq.qubit, a: float):
    rz(a, q)


@cudaq.kernel
def meets_beside_one_undone(a: float, b: float, c: float, d: float):
    """Two called rotations that meet on one qubit; on the other an argument as it is
    and one a kernel undone negates: CUDA-Q hands over a rotation at ``a + b``, one at
    ``c`` and one at ``-d``."""
    q = cudaq.qvector(2)
    turn(q[0], a)
    turn(q[0], b)
    spins(q[1], c)
    cudaq.adjoint(phases, q[1], d)
    x.ctrl(q[0], q[1])


def check_a_sum_that_is_an_argument() -> bool:
    """``check_a_sum_that_is_an_argument_negated`` for a sum that is a third argument as
    it stands: capture's two probes drawn so that ``a + b`` is ``c`` at both.

    ``meets_beside_one_undone`` hands one rotation over at ``a + b``. Equal to ``c`` at
    both probes it was filed as ``c``, an argument as it is written, and the third
    probe -- taken for the angle read as ``d`` negated -- held that slot alone: every
    row got a rotation at ``c``. The generator is made to draw such probes, the first
    eight values of a build, and the premise is that it did. Every slot is held to the
    third probe now, as the argument, the argument negated or the constant two probes
    made of it: the kernel is refused as it is at every build that draws its own
    probes, by name. CUDA-Q's rows differ, so no one reading of the angle answers them.
    """
    args = [torch.tensor(column) for column in ([0.7, -1.9, 2.6, -0.4],
                                                 [1.3, 0.2, -2.2, 3.1],
                                                 [0.4, 1.7, -0.9, 2.2],
                                                 [-1.1, 0.6, 2.9, -2.4])]
    needles = ("calls another kernel", "nor one negated", "at a third", "hands over as one")
    script = [0.5, 0.75, 1.25, 2.0, 1.0, 0.5, 1.5, 0.375]
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(meets_beside_one_undone, H2, *row).expectation()
                             for row in zip(*(a.double().tolist() for a in args))])
        apart = (want - want[0]).abs().max().item()
        ok &= _report("a sum that is an argument: premise", apart > PREMISE,
                      f"max |cudaq.observe - the first row's| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cuqml._torch._RNG = _Scripted(own, script)
            with _Probes() as drawn:
                try:
                    got = cuqml.observe_batch(
                        cudaq.kernel(meets_beside_one_undone.kernelFunction), H2,
                        *(a.cuda() for a in args))
                    d = (got.double().cpu() - want).abs().max().item()
                    said = f"was accepted; max |cuqml - cudaq.observe| = {d:.2e}"
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
            cuqml._torch._RNG = own
            ok &= _report(f"a sum that is an argument, {target}: premise",
                          drawn[:1] == [[script[:4], script[4:]]],
                          f"capture's probes were {drawn[:1]}: a + b is c at both")
            ok &= _report(f"a sum that is an argument: refused, {target}",
                          all(needle in said for needle in needles), said[:60])
            refused, said = _refusals(meets_beside_one_undone, H2, [a.cuda() for a in args],
                                      needles)
            ok &= _report(f"the same at capture's own probes: refused, {target}",
                          refused == BUILDS, f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


# ---- the gates CUDA-Q hands over are not always the gates a kernel writes -----------------

#: A Pauli word the kernel that says so captures from Python.
WORD = cudaq.pauli_word("XY")
#: One qubit's observable, in all three quadratures.
H1 = cudaq.spin.z(0) + 0.5 * cudaq.spin.x(0) - 0.25 * cudaq.spin.y(0)


@cudaq.kernel
def splits(theta: list[float]):
    """exp_pauli at an argument's angle: one angle written, three handed over -- a
    rotation at minus twice it, and a quarter turn before and after for the word's Y."""
    q = cudaq.qvector(3)
    h(q[0])
    exp_pauli(theta[0], q, "XYZ")
    ry(theta[1], q[1])


@cudaq.kernel
def reuploads(x: float, w: list[float]):
    """A feature as a ``float`` beside the weights, layer on layer: each layer's last ry
    meets the next one's first, and CUDA-Q hands the two over as one. 36 angles written,
    25 handed over."""
    q = cudaq.qubit()
    for layer in range(12):
        ry(x, q)
        rz(w[2 * layer], q)
        ry(w[2 * layer + 1], q)


@cudaq.kernel
def merges_constants(theta: list[float]):
    """Two constant rotations that meet, beside a computed angle: three written, two
    handed over."""
    q = cudaq.qvector(2)
    h(q[0])
    rz(0.5, q[0])
    rz(0.3, q[0])
    ry(2.0 * theta[0], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[1], q[0])


@cudaq.kernel
def splits_a_constant(theta: list[float]):
    """exp_pauli at a constant, beside a computed angle: two written, four handed over."""
    q = cudaq.qvector(3)
    h(q[0])
    exp_pauli(0.3, q, "XYZ")
    ry(2.0 * theta[0], q[1])
    rx(theta[1], q[2])


@cudaq.kernel
def splits_by_a_captured_word(theta: list[float]):
    """exp_pauli by a Pauli word the kernel captured from Python, beside a computed angle."""
    q = cudaq.qvector(2)
    h(q[0])
    exp_pauli(theta[0], q, WORD)
    ry(2.0 * theta[1], q[1])


@cudaq.kernel
def flips_handed_over(a: float, b: float):
    """Half turns that leave a basis state: two that meet on the first qubit, which it
    ends flipped by where one argument alone is 1, and an exp_pauli of Y that flips a
    third where the first is, carried to the second. Measured second qubit first."""
    q = cudaq.qvector(2)
    p = cudaq.qvector(1)
    rx(np.pi * a, q[0])
    rx(np.pi * b, q[0])
    exp_pauli(0.5 * np.pi * a, p, "Y")
    x.ctrl(p[0], q[1])
    mz(q[1])
    mz(q[0])


@cudaq.kernel
def layer_handed_over(theta: list[float]):
    """A TorchLayer's one list -- two inputs, then two weights -- on an exp_pauli, on
    constants that merge, in a computed angle, and on two rotations that meet at
    elements of the list, which CUDA-Q hands over as they are written."""
    q = cudaq.qvector(3)
    h(q[0])
    exp_pauli(theta[0], q, "XYZ")
    rz(0.5, q[0])
    rz(0.3, q[0])
    ry(2.0 * theta[1], q[1])
    ry(theta[2], q[2])
    ry(theta[3], q[2])


@cudaq.kernel
def meets_at_zero(a: float, b: float):
    """Two rotations that meet, the second at |b| - b: nothing wherever capture's probes
    fall, so the one angle handed over is the first's there, and their sum everywhere."""
    q = cudaq.qvector(2)
    rx(a, q[0])
    rx(np.sqrt(b * b) - b, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def crosses(t: float, d: float, e: float):
    """Merges on two qubits that cross: ry(d + t) on the first and ry(|t| + e) on the
    second, handed over in that order where d, |t|, t, e is written. Read across the two
    qubits, d + |t| and t + e are the same angles wherever capture's probes fall."""
    q = cudaq.qvector(2)
    ry(d, q[0])
    ry(np.sqrt(t * t), q[1])
    ry(t, q[0])
    ry(e, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def agrees(t: float, d: float):
    """ry(t) on the second qubit is handed over before ry(|t| + d) on the first, where
    |t|, t, d is written."""
    q = cudaq.qvector(2)
    ry(np.sqrt(t * t), q[0])
    ry(t, q[1])
    ry(d, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_across(a: float, b: float):
    """``agrees`` with nothing hidden: two rotations that meet on the first qubit, with
    one on the second written between them."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    ry(2.0 * b, q[1])
    ry(b, q[0])
    x.ctrl(q[0], q[1])


#: A bias the kernels that say so capture from Python: nothing, today.
BIAS = 0.0
#: The qubit one kernel picks by an element of a list it captured.
WIRES = [1, 0]


@cudaq.kernel
def crosses_at_a_bias(t: float):
    """ry(|t|) on the second qubit is handed over first, then ry(t + BIAS) on the first:
    two delivered angles that are each the other's written one wherever the probes
    fall, and the written constant left over."""
    q = cudaq.qvector(2)
    ry(t, q[0])
    ry(np.sqrt(t * t), q[1])
    ry(BIAS, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def flips_that_cross(t: float):
    """``crosses_at_a_bias`` at a quarter turn either way, each qubit read in the X
    basis: the first is set where ``t`` is below zero and the second never, which is
    another outcome with the two angles exchanged."""
    q = cudaq.qvector(2)
    ry(t, q[0])
    ry(np.sqrt(t * t), q[1])
    ry(BIAS, q[0])
    h(q[0])
    h(q[1])
    mz(q)


@cudaq.kernel
def layer_that_crosses(theta: list[float]):
    """A TorchLayer's one list: an input copied to a local, its size on the next qubit,
    a bias, and a weight."""
    q = cudaq.qvector(2)
    a = theta[0]
    ry(a, q[0])
    ry(np.sqrt(a * a), q[1])
    ry(BIAS, q[0])
    h(q[1])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def skips_what_holds_still(b: float, t: float, e: float):
    """|b| - b on the second qubit is nothing wherever the probes fall, and CUDA-Q hands
    it over summed with ry(e), after ry(t) on the first: an angle that holds still is
    summed like any other, not passed over for a constant."""
    q = cudaq.qvector(2)
    ry(np.sqrt(b * b) - b, q[1])
    ry(t, q[0])
    ry(e, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_under_other_controls(t: float, v: float):
    """Two ry under one control meet across a plain ry on their target, which is their
    size wherever the probes fall: CUDA-Q hands the plain one over first."""
    q = cudaq.qvector(2)
    h(q[0])
    ry.ctrl(t, q[0], q[1])
    ry(np.sqrt(t * t), q[1])
    ry.ctrl(v, q[0], q[1])


@cudaq.kernel
def feature_on_every_qubit(x0: float, w: list[float]):
    """A feature as a ``float`` on every qubit, then a weight on every qubit, layer on
    layer: each feature meets the weight after it, and the three qubits' merges cross."""
    q = cudaq.qvector(3)
    for layer in range(4):
        for i in range(3):
            ry(x0, q[i])
        for i in range(3):
            ry(w[layer], q[i])
        x.ctrl(q[0], q[1])
        x.ctrl(q[1], q[2])


@cudaq.kernel
def turns_a_register(t: float, v: float):
    """A rotation written on a register, which arrives as one on each qubit, with one
    that meets it on the second and one that is its size on the first."""
    q = cudaq.qvector(3)
    ry(2.0 * t, q)
    ry(v, q[1])
    ry(np.sqrt(t * t), q[0])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])


@cudaq.kernel
def meets_seven(t: float, u: float):
    """Seven rotations that meet, the seventh at |t| - t: the delivered angle is six
    times ``u`` wherever the probes fall, and the sum of all seven everywhere."""
    q = cudaq.qvector(2)
    for i in range(6):
        ry(u, q[0])
    ry(np.sqrt(t * t) - t, q[0])
    h(q[0])
    ry(t, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_round_a_dropped(t: float, u: float):
    """A constant CUDA-Q drops, written on the other qubit between two rotations that
    meet: the second of them is nothing wherever the probes fall."""
    q = cudaq.qvector(2)
    ry(u, q[0])
    ry(0.0, q[1])
    ry(np.sqrt(t * t) - t, q[0])
    h(q[0])
    ry(t, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_round_a_dropped_plain(t: float, u: float):
    """``meets_round_a_dropped`` with nothing hidden."""
    q = cudaq.qvector(2)
    ry(u, q[0])
    ry(0.0, q[1])
    ry(2.0 * t, q[0])
    h(q[0])
    ry(t, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_round_turns(u: float, t: float, v: float):
    """Two whole turns between two h: CUDA-Q drops the turns, the two h cancel, and the
    first rotation meets the third, which is nothing wherever the probes fall."""
    q = cudaq.qvector(2)
    rx(u, q[0])
    h(q[0])
    rx(2.0 * np.pi, q[0])
    rx(2.0 * np.pi, q[0])
    h(q[0])
    rx(np.sqrt(t * t) - t, q[0])
    h(q[0])
    rx(v, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_round_turns_plain(u: float, t: float, v: float):
    """``meets_round_turns`` with nothing hidden."""
    q = cudaq.qvector(2)
    rx(u, q[0])
    h(q[0])
    rx(2.0 * np.pi, q[0])
    rx(2.0 * np.pi, q[0])
    h(q[0])
    rx(2.0 * t, q[0])
    h(q[0])
    rx(v, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def hinged(t: float, u: float):
    """Two rotations that meet, the second max(t - 1.5, 0) -- nothing where both of
    capture's probes fall under 1.5, as they do about one build in four -- and a third
    of their gate after an h."""
    q = cudaq.qvector(2)
    rx(t, q[0])
    rx(0.5 * ((t - 1.5) + np.sqrt((t - 1.5) * (t - 1.5))), q[0])
    h(q[0])
    rx(u, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def picks_by_a_captured_list(t: float, v: float):
    """A rotation on the qubit an element of a captured list picks, which the IR has no
    number for, beside two that meet."""
    q = cudaq.qvector(2)
    ry(2.0 * t, q[WIRES[0]])
    ry(v, q[0])
    ry(t, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_written(a: float, b: float):
    """Two rotations written on one qubit at two arguments, handed over as one, at
    their sum."""
    q = cudaq.qvector(2)
    h(q[1])
    ry(a, q[0])
    ry(b, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def held_bare_beside_computed(t: float, u: float):
    """A bare argument on a gate the state vector holds in a matrix, beside an angle the
    kernel computes."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); x(q[2]); x(q[3]); x(q[4]); h(q[5])
    rx.ctrl(t, q[0], q[1], q[2], q[3], q[4], q[5])
    ry(2.0 * u, q[0])


@cudaq.kernel
def held_at_twice(t: float, u: float):
    """The same gate at an angle the kernel computes, which moves with its argument."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); x(q[2]); x(q[3]); x(q[4]); h(q[5])
    rx.ctrl(2.0 * t, q[0], q[1], q[2], q[3], q[4], q[5])
    ry(u, q[0])


@cudaq.kernel
def phantoms(t: float, d: float):
    """Four angles written and four handed over, which are not the same four: two
    exp_pauli of the identity, for which a simulator is handed nothing, and one of Y, for
    which it is handed three rotations. Position by position the written and the
    delivered agree wherever capture's probes fall -- pi/2 with the quarter turn, pi with
    minus twice the angle, the angle with the quarter turn back -- and not below zero."""
    p = cudaq.qvector(1)
    q = cudaq.qvector(1)
    exp_pauli(np.pi / 2, p, "I")
    exp_pauli(np.pi, p, "I")
    exp_pauli(-np.arctan(1.0e30 * t), q, "Y")
    ry(d, p[0])
    x.ctrl(q[0], p[0])


@cudaq.kernel
def phantoms_merged(t: float, d: float):
    """Five written and five handed over: one exp_pauli of the identity, two rotations
    that merge, one exp_pauli of Y."""
    p = cudaq.qvector(1)
    q = cudaq.qvector(1)
    r = cudaq.qubit()
    exp_pauli(1.5 * np.pi, p, "I")
    ry(np.arctan(1.0e30 * t), r)
    ry(2.0 * np.arctan(1.0e30 * t), r)
    exp_pauli(-np.arctan(1.0e30 * t), q, "Y")
    ry(d, p[0])
    x.ctrl(q[0], r)
    x.ctrl(r, p[0])


@cudaq.kernel
def drops_then_saturates(theta: list[float]):
    """A whole turn, which CUDA-Q drops, then arithmetic that is one number at both
    probes: taken for a constant CUDA-Q added, a row below zero got the wrong turn."""
    q = cudaq.qvector(2)
    ry(4.0 * np.pi, q[1])
    ry(np.arctan(1.0e30 * theta[0]), q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def splits_beside_a_look_alike(theta: list[float]):
    """exp_pauli of Y, which ends in a quarter turn back, then a rotation at arithmetic
    that is that quarter turn at both probes."""
    q = cudaq.qvector(1)
    r = cudaq.qubit()
    exp_pauli(theta[1], q, "Y")
    rx(-np.arctan(1.0e30 * theta[0]), r)
    x.ctrl(q[0], r)


@cudaq.kernel
def measures_between(a: float, b: float):
    """``meets_at_zero`` with a register measured whole between the two: CUDA-Q hands
    them over as one all the same, past the measurement."""
    r = cudaq.qubit()
    q = cudaq.qvector(2)
    rx(a, r)
    mz(q)
    rx(np.sqrt(b * b) - b, r)
    mz(r)


@cudaq.kernel
def merges_after_the_draw(theta: list[float]):
    """Under explicit_measurements capture ends at the first gate on a measured qubit;
    the constants that merge and the rotations that meet come after it."""
    q = cudaq.qvector(3)
    ry(2.0 * theta[0], q[0])
    ry(theta[1], q[1])
    mz(q[1])
    mz(q[0])
    x(q[0])
    rz(0.5, q[2])
    rz(0.3, q[2])
    ry(theta[2], q[2])
    ry(theta[1], q[2])


def check_what_cudaq_hands_over() -> bool:
    """The five shapes of kernel CUDA-Q hands a simulator in other gates than it writes,
    each of which every batched call refused for the count: an exp_pauli at an argument's
    angle; a ``float`` beside the weights, 12 layers; two constants that merge, beside a
    computed angle; an exp_pauli at a constant, beside one; and a constant on a gate the
    state vector holds in a matrix, beside one.

    Each on both targets, at both precisions, under both diff_methods: values against
    cudaq.observe and gradients against CentralDifference on qpp-cpu, on rows of both
    signs; every amplitude against cudaq.get_state; and the second on a batch of one.
    Then an exp_pauli by a word the kernel captured from Python, which CUDA-Q binds at
    each call: at one word and, the word changed between two calls, at another -- the
    premise, CUDA-Q's own, is that its rows moved.
    """
    cases = [("exp_pauli at an argument's angle", splits, H3, (2,)),
             ("a float beside weights, 12 layers", reuploads, H1, (1, 24)),
             ("constants that merge", merges_constants, H2, (2,)),
             ("exp_pauli at a constant", splits_a_constant, H3, (2,)),
             ("a constant held in a matrix", held_beside_computed, H3, (2,))]
    ok = True
    for seed, (label, kernel, h, widths) in enumerate(cases, start=60):
        args = _both_signs(seed, *widths)
        ok &= _on_targets(label, kernel, h, args, precisions=("fp32", "fp64"))
        ok &= _amplitudes(label, kernel, args)
        program = next(p for key, p in cuqml._torch._PROGRAMS.items() if key[0] is kernel)
        ok &= _report(f"{label}: lifted", program.lifted is not None,
                      "the written angles lined up with the ones handed over")
    ok &= _on_targets("a float beside weights, a batch of one", reuploads, H1,
                      _both_signs(65, 1, 24, rows=1))
    theta = _both_signs(66, 2)
    rows = theta[0].double().tolist()
    try:
        seen = []
        for word in ("XY", "YZ"):
            globals().update(WORD=cudaq.pauli_word(word))
            cudaq.set_target("qpp-cpu")
            seen.append(torch.tensor([cudaq.observe(splits_by_a_captured_word, H2, row)
                                      .expectation() for row in rows], dtype=torch.float64))
            ok &= _on_targets(f"exp_pauli by a captured {word}", splits_by_a_captured_word,
                              H2, theta)
        moved = (seen[0] - seen[1]).abs().max().item()
        ok &= _report("a captured word, XY then YZ: premise", moved > PREMISE,
                      f"max |cudaq.observe by XY - by YZ| = {moved:.2f}")
    finally:
        globals().update(WORD=cudaq.pauli_word("XY"))
        cudaq.set_target("cuqml")
    return ok


def check_handed_over_sampled_and_layered() -> bool:
    """The other calls that capture, on a kernel CUDA-Q hands over in other gates.

    sample_batch where the outcome is certain. Half turns or none, on two rotations that
    meet and an exp_pauli: the rows set the first qubit alone, the second alone, both and
    neither. Every shot of every row against cudaq.sample on both targets, as sampled and
    under ``explicit_measurements``.

    TorchLayer on one list: the forward pass against cudaq.observe and the weights'
    gradient against CentralDifference, on both targets, under both diff_methods. The
    kernels of two qubits whose rotations CUDA-Q hands over in the other order beside a bias
    of nothing are refused now, sampled and layered (``check_constants_that_come_to_turns``).
    """
    ab = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    ok = True
    try:
        rows = [_own(flips_handed_over, [[v] for v in row]) for row in ab.double().tolist()]
        cudaq.set_target("qpp-cpu")
        want = {flag: _certain(flips_handed_over, rows, flag) for flag in (False, True)}
        # Measured second qubit first, the kernel's keys come backwards under the flag.
        ok &= _report("gates handed over, sampled: premise",
                      None not in want.values() and len(set(want[False])) == 4
                      and want[True] == [k[::-1] for k in want[False]]
                      and want[True] != want[False],
                      f"cudaq.sample's keys are {want[False]}, and {want[True]} under the flag")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            for flag in (False, True):
                got = cuqml.sample_batch(flips_handed_over, *ab.cuda().T, shots_count=16,
                                         explicit_measurements=flag).cpu()
                seen = [sorted(set(got[r].tolist())) for r in range(4)]
                ok &= _report(f"gates handed over, sampled, {target}"
                              + ", explicit_measurements" * flag,
                              seen == [[int(w, 2)] for w in want[flag]],
                              f"cudaq.sample gives {want[flag]}, cuqml's shots per row {seen}")
        x = _both_signs(67, 2)[0]
        for target, method in itertools.product(("cuqml", "cuqml-tensornet"),
                                                ("adjoint", "parameter-shift")):
            cudaq.set_target(target)
            torch.manual_seed(14)
            layer = cuqml.TorchLayer(layer_handed_over, (2,), [H3], diff_method=method).cuda()
            out = layer(x.cuda())
            out.sum().backward()
            w = layer.weights.detach().double().cpu().tolist()

            def objective(weights):
                return sum(cudaq.observe(layer_handed_over, H3,
                                         x[r].double().tolist() + list(weights)).expectation()
                           for r in range(ROWS))

            cudaq.set_target("qpp-cpu")
            ref = torch.tensor([cudaq.observe(layer_handed_over, H3,
                                              x[r].double().tolist() + w).expectation()
                                for r in range(ROWS)], dtype=torch.float64)
            cd = torch.tensor(cudaq.gradients.CentralDifference().compute(
                w, objective, objective(w)), dtype=torch.float64)
            d = (out.detach().double().cpu().squeeze(-1) - ref).abs().max().item()
            dg = (layer.weights.grad.double().cpu() - cd).abs().max().item()
            ok &= _report(f"TorchLayer on gates handed over, {target}, {method}",
                          d < TOL and dg < TOL,
                          f"max |forward - cudaq.observe| = {d:.1e}, "
                          f"|weights' gradient - CentralDifference| = {dg:.1e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def _below(kernel, h, rows: list) -> float:
    """How far CUDA-Q's rows stand, on the target selected, from the same rows with every
    argument's sign dropped: what an answer read where capture's probes fall is off by."""
    def dropped(argument):
        return list(map(abs, argument)) if isinstance(argument, list) else abs(argument)

    return max(abs(cudaq.observe(kernel, h, *row).expectation()
                   - cudaq.observe(kernel, h, *map(dropped, row)).expectation())
               for row in rows)


def check_a_run_stands_together() -> bool:
    """Rotations that meet and another of their gate past an h, where capture's probes let
    the angle between them be read either side of the h: a delivered angle is a run of the
    written rotations that stand together, so the h ends every run, and each kernel is
    answered at every build, on both targets.

    Seven that meet, the seventh at |t| - t, which is nothing wherever the probes fall; two
    that meet, the second max(t - 1.5, 0), nothing at both probes about one build in four;
    and a constant beside a rotation at a million times an argument, which float64 does not
    show beside it at the probes. Read past the h, each had a second reading -- refused at
    the builds whose probes allowed it, and, for the constant, answered wrong where only the
    first run was tried. The premises are CUDA-Q's: its rows below zero are not those of the
    same rows with the signs dropped, and its rows for the constant are not those of the
    kernel with it written past the h. Each is held to CUDA-Q at ``BUILDS`` fresh builds a
    target and precision, every amplitude and the value, and its angles as built against
    the ones handed over, float for float; the angle at a million times an argument at fp64
    alone, where single precision holds no such angle to fp32's bar.
    """
    t = torch.tensor([0.7, -0.7, -2.2, 1.9], dtype=torch.float64)
    u = torch.tensor([1.3, 1.9, -0.4, 2.0], dtype=torch.float64)
    hinge = torch.tensor([0.7, -0.7, 2.6, 2.2], dtype=torch.float64)
    large = (torch.tensor([0.5, 1.0, 2.0, 0.25], dtype=torch.float64),
             torch.tensor([1.25, 0.75, 0.3125, 2.5], dtype=torch.float64))
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        for label, kernel, first in (("seven that meet, one of them nothing", meets_seven, t),
                                     ("two that meet, the second a hinge", hinged, hinge)):
            apart = _below(kernel, H_SIDES, list(zip(first.tolist(), u.tolist())))
            ok &= _report(f"{label}: premise", apart > PREMISE,
                          f"max |cudaq.observe - the same row, signs dropped| = {apart:.2f}")
        rows = list(zip(*(column.tolist() for column in large)))
        want, misread = (torch.tensor([cudaq.observe(kernel, H_SIDES, a, b).expectation()
                                       for a, b in rows], dtype=torch.float64)
                         for kernel in (large_beside_small, large_beside_small_misread))
        apart = (want - misread).abs().max().item()
        ok &= _report("a constant beside a large angle: premise", apart > PREMISE,
                      f"max |cudaq.observe - the constant read past the h| = {apart:.2f}")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, columns, bars in (
            ("seven that meet, one of them nothing", meets_seven, (t, u), both),
            ("two that meet, the second a hinge", hinged, (hinge, u), both),
            ("a constant beside a large angle", large_beside_small, large, both[1:]),
            ("the same, the sum written", large_beside_small_summed, large, both[1:])):
        ok &= _held_to_cudaq(label, kernel, columns, bars)
        ok &= _built_as_handed(label, kernel, columns)
    return ok


def check_merges_that_cross() -> bool:
    """Kernels CUDA-Q hands over in another order than they are written, answered:
    against CUDA-Q on both targets, under both diff_methods, on rows of both signs, with
    every amplitude.

    A merged rotation arrives in the later one's place, so merges on two qubits cross.
    Read as one list, written against delivered, the angles of one qubit pair with
    another's wherever the probes fall -- sums of two, one alone. They are read gate by
    gate and qubit by qubit, where the order is the written one. The premise is CUDA-Q's:
    its rows below zero are not what the same rows give with the signs dropped. An angle
    that holds still is summed, not passed over for a constant; and where one of two that
    meet is nothing at the probes and no other delivered angle of the gate is there to
    take it, the sum is the one reading. Then the same shapes with nothing hidden; a
    ``float`` on every qubit, layer on layer, at both precisions and on a batch of one;
    and a rotation written on a register. One gate's rotations under a control that meet
    across one with none, and merges beside a bias of nothing, round a dropped constant or
    round whole turns, are refused now (``check_merged_across_a_gate``,
    ``check_constants_that_come_to_turns``).
    """
    cases = [(80, "sums that cross", crosses, H2, (1, 1, 1), True),
             (81, "an angle that is another's, crossing", agrees, H2, (1, 1), True),
             (84, "an angle that holds still, summed", skips_what_holds_still, H_SIDES,
              (1, 1, 1), True),
             (85, "a sum, one term of it nothing at the probes", meets_at_zero, H_SIDES,
              (1, 1), True),
             (86, "rotations that meet across another", meets_across, H2, (1, 1), False),
             (89, "a rotation on a register", turns_a_register, H3, (1, 1), False)]
    ok = True
    for seed, label, kernel, h, widths, hidden in cases:
        args = _both_signs(seed, *widths)
        if hidden:
            try:
                cudaq.set_target("qpp-cpu")
                apart = _below(kernel, h, [_own(kernel, [a[r].double().tolist()
                                                         for a in args])
                                           for r in range(ROWS)])
                ok &= _report(f"{label}: premise", apart > PREMISE,
                              f"max |cudaq.observe - the same row, signs dropped| = "
                              f"{apart:.2f}")
            finally:
                cudaq.set_target("cuqml")
        ok &= _on_targets(label, kernel, h, args)
        ok &= _amplitudes(label, kernel, args)
    ok &= _on_targets("a float on every qubit, 4 layers", feature_on_every_qubit, H3,
                      _both_signs(90, 1, 4), precisions=("fp32", "fp64"))
    ok &= _amplitudes("a float on every qubit, 4 layers", feature_on_every_qubit,
                      _both_signs(90, 1, 4))
    return ok & _on_targets("a float on every qubit, a batch of one",
                            feature_on_every_qubit, H3, _both_signs(91, 1, 4, rows=1))


def check_held_beside_a_lift() -> bool:
    """A gate the state vector holds in a matrix, at an angle that moves with an
    argument, in a kernel whose angles are read from its IR: refused on the state vector
    in the words that has always had -- the gate takes its angle from the kernel's
    arguments -- whether the angle is the bare argument beside a computed one, or
    computed itself. The words for arithmetic that holds still between the probes are
    another refusal's (``check_held_angle_that_holds_still``), and are not said of
    these. On the tensor network, where the gate is a tensor of its angle, both are
    answered, against CUDA-Q.
    """
    args = _both_signs(92, 1, 1)
    h = H3 + cudaq.spin.y(5)
    ok = True
    for label, kernel in (("a bare held angle beside a computed one",
                           held_bare_beside_computed),
                          ("a computed held angle that moves", held_at_twice)):
        cudaq.set_target("cuqml")
        refused, said = _refusals(
            kernel, h, [a[:, 0].cuda() for a in args],
            ("gate 'rx' under 5 control(s) takes its angle from the kernel's arguments",
             "at most 4 controls"))
        ok &= _report(f"{label}: refused, cuqml", refused == BUILDS
                      and "holds still" not in said,
                      f"{refused} of {BUILDS} builds; {said[:44]}")
        ok &= _on_targets(label, kernel, h, args, targets=("cuqml-tensornet",))
    return ok


def check_what_is_not_followed() -> bool:
    """What the reading of written against delivered angles cannot stand behind, refused
    by name on both targets.

    A rotation on a qubit the IR has no number for -- picked by an element of a
    captured list -- beside two that meet: its delivered gate is not told from
    another's. With the number written it is ``meets_across``, which
    ``check_merges_that_cross`` has answered.

    And what CUDA-Q is not known to do. The reading follows rotations that meet and an
    exp_pauli made into rotations; a delivered angle that is no run of the written ones,
    or a written angle left with no delivered one, is something else, and is refused, not
    guessed at. No kernel here makes CUDA-Q do either, so the
    IR's reading is scripted: ``meets_across`` read with a measurement and a written
    rotation more than it has, right after the two that meet -- the same stretch on the
    qubit, past a measurement, which no gate handed over marks -- and ``crosses`` with one
    rotation fewer.

    The scripted reading is ``_ir.lift``'s ``sites()``, every operation on qubits with the
    angles it takes.
    """
    from cuqml import _ir

    args = _both_signs(93, 1, 1, 1)
    real = _ir.lift

    # Fixed in place: each takes what follows the widths, and hands it on. The IR is read
    # at the values of a kernel's fixed arguments, which the engine hands the lift after
    # the widths since the batched calls took such arguments; read with three, as these
    # were, each raised a TypeError in place of the refusal the row names.
    def one_more(kernel, kinds, widths, *rest):
        exprs, names, sites = real(kernel, kinds, widths, *rest)

        def more():
            ops = sites()
            at = next(k for k, op in enumerate(ops) if op[5] == (2,)) + 1
            return ops[:at] + [("mz", False, (), (0,), None, ()),
                               ("ry", False, (), (0,), None, (len(exprs),))] + ops[at:]
        return exprs + [("col", 0)], names + ["ry"], more

    def one_fewer(kernel, kinds, widths, *rest):
        exprs, names, sites = real(kernel, kinds, widths, *rest)

        def fewer():
            return [op for op in sites() if op[5] != (len(exprs) - 1,)]
        return exprs[:-1], names[:-1], fewer

    cases = [("a qubit picked by a captured list", picks_by_a_captured_list, 2, real,
              ("in kernel 'picks_by_a_captured_list'", "writes 3 angles",
               "gives no number for")),
             ("a written angle left over", meets_across, 2, one_more,
              ("in kernel 'meets_across'", "writes 4 angles",
               "is left with no angle CUDA-Q handed over")),
             ("a delivered angle that is no run", crosses, 3, one_fewer,
              ("in kernel 'crosses'", "writes 3 angles",
               "in a way that is not followed"))]
    ok = True
    try:
        for label, kernel, n, lift, needles in cases:
            _ir.lift = lift
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                refused, said = _refusals(kernel, H2, [a[:, 0].cuda() for a in args[:n]],
                                          needles)
                ok &= _report(f"{label}: refused, {target}", refused == BUILDS,
                              f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        _ir.lift = real
        cudaq.set_target("cuqml")
    return ok


def check_sum_read_where_it_holds_still() -> bool:
    """``check_sums_that_hold_still``'s draw on a kernel that calls no other: two
    rotations written on one qubit at two arguments, handed over as one, with capture's
    probes made to give their sum one number at both.

    Filed as a constant, every row got the probes' sum. It is another number at the
    third probe, so it is one the probes cannot explain, the kernel's IR is read, and
    the rotation is the two written ones summed: the rows are CUDA-Q's, which are first
    seen to differ.
    """
    a, b = torch.tensor([0.7, -1.9, 2.6, -0.4]), torch.tensor([1.3, 0.2, -2.2, 3.1])
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(meets_written, H2, x, y).expectation()
                             for x, y in zip(a.double().tolist(), b.double().tolist())])
        apart = (want - want[0]).abs().max().item()
        ok &= _report("a written sum that holds still: premise", apart > PREMISE,
                      f"max |cudaq.observe - the first row's| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cuqml._torch._RNG = _Scripted(own, [1.25, 0.5, 0.5, 1.25])
            with _Probes() as drawn:
                got = cuqml.observe_batch(cudaq.kernel(meets_written.kernelFunction), H2,
                                          a.cuda(), b.cuda())
            # The premise that the scripted draw took place. The kernel is answered at
            # any build, so on an engine that draws its values in another order -- where
            # the sum does not hold still -- the row below would pass with the hole open.
            ok &= _report(f"a written sum that holds still, {target}: premise",
                          drawn[:1] == [[[1.25, 0.5], [0.5, 1.25]]],
                          f"capture's probes were {drawn[:1]}: a + b is 1.75 at both")
            d = (got.double().cpu() - want).abs().max().item()
            ok &= _report(f"a written sum that holds still, {target}", d < TOL,
                          f"max |cuqml - cudaq.observe| = {d:.2e}")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


def check_what_position_cannot_pair() -> bool:
    """Kernels the count let through, or the probes' values would: answered now, against
    CUDA-Q, on rows of both signs.

    Where an exp_pauli of the identity is handed over as nothing and one of Y as three
    rotations, the written and the delivered angles can be as many and not the same
    ones. Paired by position they agreed wherever capture's probes fall, and a row below
    zero was answered wrong, with no error. And a kernel a pairing by the probes' values
    alone gets wrong: arithmetic that is the quarter turn an exp_pauli ends in. The gate
    each angle is written on, and an exp_pauli's word, say which is which. The premise is
    CUDA-Q's: its rows below zero are not what the same rows give with the signs dropped.
    A whole turn CUDA-Q drops before arithmetic that holds still is refused now
    (``check_constants_that_come_to_turns``).
    """
    cases = [(70, "as many angles, not the same ones", phantoms, H2, (1, 1)),
             (71, "the same, with a merge", phantoms_merged, H3, (1, 1)),
             (73, "exp_pauli beside a look-alike", splits_beside_a_look_alike, H2, (2,))]
    ok = True
    for seed, label, kernel, h, widths in cases:
        args = _both_signs(seed, *widths)
        try:
            cudaq.set_target("qpp-cpu")
            apart = _below(kernel, h, [_own(kernel, [a[r].double().tolist() for a in args])
                                       for r in range(ROWS)])
            ok &= _report(f"{label}: premise", apart > PREMISE,
                          f"max |cudaq.observe - the same row, signs dropped| = {apart:.2f}")
        finally:
            cudaq.set_target("cuqml")
        ok &= _on_targets(label, kernel, h, args)
        ok &= _amplitudes(label, kernel, args)
    return ok


def check_measured_between() -> bool:
    """sample_batch under ``explicit_measurements``, where capture ends before the kernel
    does: at the first gate on a measured qubit.

    The IR's angles were cut to capture's count there before they were counted, so they
    always agreed with it in number, and two rotations CUDA-Q merged past a measurement
    went unnoticed: where the second is nothing at both probes, a row below zero was
    drawn from another state. The premise is CUDA-Q's: on those rows cudaq.sample's
    outcome is certain, and is not the outcome of the same rows with the sign dropped.
    The written angles are lined up with the kernel run to its end now, under the flag
    as without it. The rotation that is nothing at the probes has no delivered angle of
    its own to be, so it is in the sum, and every shot of those rows is cudaq.sample's
    under both.

    And what the cut was for is still answered: a kernel whose capture ends before
    constants that merge and rotations that meet, every shot against cudaq.sample, under
    both flags.
    """
    pi = torch.pi
    ab = torch.tensor([[0.0, -pi / 2], [pi, -pi / 2], [0.0, 1.0], [pi, 2.0]])
    theta = torch.tensor([[0.0, 0.0, 0.0], [pi / 2, 0.0, pi], [0.0, pi, 0.0],
                          [pi / 2, pi, pi]])
    rows, kept = ab.double().tolist(), [(row,) for row in theta.double().tolist()]
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        wants = {}
        for flag in (False, True):
            wants[flag] = want = _certain(measures_between, rows[:2], flag)
            dropped = _certain(measures_between, [list(map(abs, row)) for row in rows[:2]],
                               flag)
            ok &= _report("merged past a measurement: premise"
                          + ", explicit_measurements" * flag,
                          None not in (want, dropped) and want != dropped,
                          f"cudaq.sample gives {want} below zero, {dropped} with the sign "
                          f"dropped")
        answers = {flag: _certain(merges_after_the_draw, kept, flag) for flag in (False, True)}
        ok &= _report("merges after the draw: premise", None not in answers.values()
                      and len(set(answers[True])) > 2 and answers[True] != answers[False],
                      f"cudaq.sample's keys are {answers[False]}, and {answers[True]} under "
                      f"the flag")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            for flag in (False, True):
                under = ", explicit_measurements" * flag
                got = cuqml.sample_batch(measures_between, *ab[:2].cuda().T, shots_count=16,
                                         explicit_measurements=flag).cpu()
                seen = [sorted(set(got[r].tolist())) for r in range(2)]
                ok &= _report(f"merged past a measurement, {target}{under}",
                              seen == [[int(w, 2)] for w in wants[flag]],
                              f"cudaq.sample gives {wants[flag]}, cuqml's shots per row "
                              f"{seen}")
                got = cuqml.sample_batch(merges_after_the_draw, theta.cuda(), shots_count=16,
                                         explicit_measurements=flag).cpu()
                seen = [sorted(set(got[r].tolist())) for r in range(4)]
                ok &= _report(f"merges after the draw, {target}{under}",
                              seen == [[int(w, 2)] for w in answers[flag]],
                              f"cudaq.sample gives {answers[flag]}, cuqml's shots per row "
                              f"{seen}")
    finally:
        cudaq.set_target("cuqml")
    return ok


@cudaq.kernel
def large_beside_small(t: float, u: float):
    """A rotation at a million times its argument, a constant one after it, and another
    of their gate past an h: CUDA-Q hands the first two over as one."""
    q = cudaq.qvector(2)
    rx(1.0e6 * t, q[0])
    rx(0.09, q[0])
    h(q[0])
    rx(1.0e6 * u, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def large_beside_small_summed(t: float, u: float):
    """``large_beside_small`` with the two written as the one CUDA-Q hands over."""
    q = cudaq.qvector(2)
    rx(1.0e6 * t + 0.09, q[0])
    h(q[0])
    rx(1.0e6 * u, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def large_beside_small_misread(t: float, u: float):
    """The same with the constant past the h, where it is not."""
    q = cudaq.qvector(2)
    rx(1.0e6 * t, q[0])
    h(q[0])
    rx(1.0e6 * u + 0.09, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_before_a_pauli(a: float, b: float, c: float):
    """A rotation and its adjoint at one angle, which CUDA-Q hands over as neither; an
    exp_pauli and a rotation that are nothing wherever the probes fall; and one more of
    the gate past an h."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(c, q[1])
    rz.adj(c, q[1])
    exp_pauli(np.sqrt(a * a) - a, q, "ZZ")
    rz(np.sqrt(b * b) - b, q[1])
    h(q[1])
    rz(c, q[1])


@cudaq.kernel
def nothing_before_a_pauli(a: float, b: float, c: float):
    """``undone_before_a_pauli`` without the two that undo each other."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    exp_pauli(np.sqrt(a * a) - a, q, "ZZ")
    rz(np.sqrt(b * b) - b, q[1])
    h(q[1])
    rz(c, q[1])


@cudaq.kernel
def undone_alone(a: float, b: float):
    """A rotation and its adjoint alone on a qubit, beside two that meet on the other."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    ry.adj(a, q[0])
    rx(b, q[1])
    rx(a, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_beside_a_constant(a: float, b: float, c: float):
    """``undone_before_a_pauli``'s pair after a constant that is no whole turn, which
    CUDA-Q hands over; and two that meet past the exp_pauli."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(0.3, q[1])
    rz(c, q[1])
    rz.adj(c, q[1])
    exp_pauli(a, q, "ZZ")
    rz(b, q[1])
    rz(2.0 * b, q[1])
    h(q[1])


@cudaq.kernel
def negated_before_a_pauli(a: float, b: float, c: float):
    """A rotation and one written at minus its angle, which is no adjoint: CUDA-Q hands
    the two over as one rotation, at nothing. Then an exp_pauli, and two that meet."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(c, q[1])
    rz(-c, q[1])
    exp_pauli(a, q, "ZZ")
    rz(b, q[1])
    rz(2.0 * b, q[1])
    h(q[1])


@cudaq.kernel
def undone_past_a_gate(a: float, b: float):
    """A rotation undone past a gate its qubit controls, which CUDA-Q hands over as the
    two rotations it is, beside two that meet."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    x.ctrl(q[0], q[1])
    ry.adj(a, q[0])
    rx(b, q[1])
    rx(2.0 * b, q[1])


@cudaq.kernel
def meets_as_r1(t: float, v: float):
    """Two r1 that meet."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    r1(2.0 * t, q[1])
    r1(v, q[1])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def meets_under_listed_controls(t: float, v: float):
    """Two rotations that meet under controls given as a list."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry.ctrl(2.0 * t, [q[0], q[1]], q[2])
    ry.ctrl(v, [q[0], q[1]], q[2])
    x.ctrl(q[2], q[0])


@cudaq.kernel
def splits_on_listed_qubits(t: float, v: float):
    """An exp_pauli on qubits given as a list, in another order than the register's."""
    q = cudaq.qvector(3)
    h(q[0])
    ry(2.0 * t, q[1])
    exp_pauli(v, [q[2], q[0]], "XY")


@cudaq.kernel
def turns_dropped_and_kept(t: float, v: float):
    """A whole turn of r1, which CUDA-Q drops, and one of rx, which it hands over."""
    q = cudaq.qvector(2)
    h(q[1])
    r1(6.283185307179586, q[1])
    rx(6.283185307179586, q[1])
    ry(2.0 * t, q[0])
    ry(v, q[0])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def stops_at_a_pauli(a: float, t: float, u: float, b: float):
    """A rotation, an exp_pauli that is nothing wherever the probes fall, two rotations
    that are nothing there, and one more, which meets them. The first, the exp_pauli's
    own rotation and the next, summed, are the first delivered angle at both probes,
    and the two after are the other two: a second reading, were a sum to run across
    the rotation an exp_pauli is made into."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(a, q[1])
    exp_pauli(np.sqrt(t * t) - t, q, "ZZ")
    rz(np.sqrt(u * u) - u, q[1])
    rz(np.sqrt(t * t) - t, q[1])
    rz(b, q[1])
    h(q[1])


@cudaq.kernel
def meets_a_turn_that_moves(a: float, t: float, b: float):
    """Two rotations that meet, the second a whole turn wherever the probes fall and
    that turn back below zero, and a third of the gate after an h: no constant is
    written, so no turn is dropped, and the first delivered angle is the two summed."""
    q = cudaq.qvector(2)
    h(q[0])
    rz(a, q[0])
    rz(4.0 * np.arctan(1.0e30 * t), q[0])
    h(q[0])
    rz(b, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def meets_after_a_reset(a: float, b: float):
    """``meets_written`` past a reset, measured: the two that meet stand after the
    collapse."""
    q = cudaq.qvector(2)
    x(q[1])
    reset(q[1])
    ry(a, q[0])
    ry(b, q[0])
    x.ctrl(q[0], q[1])
    mz(q)


@cudaq.kernel
def meets_after_measuring(theta: list[float]):
    """A qubit measured where its outcome is certain, then controlled on and turned,
    beside two rotations that meet: at two elements of the list, each copied first."""
    q = cudaq.qvector(2)
    a = theta[0]
    b = theta[1]
    x(q[0])
    rx(a, q[1])
    rx(b, q[1])
    mz(q[0])
    x.ctrl(q[0], q[1])
    ry(a, q[0])


@cudaq.kernel
def held_past_the_draw(theta: list[float]):
    """A register measured whole, then a gate the state vector holds in a matrix, at
    arithmetic that holds still: under explicit_measurements the gate is past where
    CUDA-Q draws, and in no circuit."""
    q = cudaq.qvector(6)
    ry(2.0 * theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rx.ctrl(np.sqrt(theta[1] * theta[1]) - theta[1] + 0.3, q[1], q[2], q[3], q[4], q[5],
            q[0])


@cudaq.kernel
def sized_by_a_captured_list(t: float, v: float):
    """Two rotations that meet, on a register sized by the length of a captured list."""
    q = cudaq.qvector(len(HELD))
    ry(2.0 * t, q[1])
    ry(v, q[1])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def no_number_at_the_probes(t: float, v: float):
    """Two rotations that meet, the first at the logarithm of a number below zero
    wherever capture's probes fall."""
    q = cudaq.qvector(2)
    ry(np.log(t - 5.0), q[0])
    ry(v, q[0])
    x.ctrl(q[0], q[1])


def check_a_rotation_and_its_adjoint() -> bool:
    """A rotation and its adjoint at one angle among the rotations of one gate on one qubit,
    in a kernel whose angles are lined up: refused by name at every build, on both targets,
    at fp32 and fp64, where nothing but rotations of that gate stands between the two.

    CUDA-Q hands the simulator neither of the two where they stand last together, and sums
    them in where a rotation of their gate meets them after them, or across what stands
    between them, in an order of its own. Each is its answer, and the premises say so: its
    rows are those of the kernel without the pair, or those of the kernel with every angle
    summed, and far from the other. Two probes need not tell which it did, and at large
    angles its float64 rounding of a sum with the pair in it is past fp64's bar from any sum
    of the angles as written -- kernels found answered wrong for nested pairs are here,
    ``nested_pairs_round_a_constant`` and ``twelve_pairs_before_one``. A pair is told by its
    expressions, the one the other's negated -- written ``.adj`` or with a minus, or two
    constants -- never by what they come to at the probes: before an exp_pauli, alone on its
    qubit, after a constant, a rotation and one at minus its angle, past a gate between the
    two, after a rotation, two pairs, the adjoint first, across two h, round a rotation, one
    inside another, before a rotation, an h between, at ten million times an argument, round
    whole turns; on a TorchLayer's column, at its first forward; and past the draw under
    ``explicit_measurements``, where the gate on that qubit has a rotation before it. Across
    two h, or with rz met in two groups across them, CUDA-Q leaves the h out, and the kernel
    is refused as what it hands over on the qubit is not what is written there.

    ``twelve_pairs_before_one`` holds arguments alone, and where CUDA-Q's sum is one of them
    to the last bit at both probes -- about one fp64 build in thirty, and every fp32 build,
    where the angle arrives in single precision -- capture reads it as that argument. Its
    rotations handed over are not those written, so it is lined up all the same, and refused
    at every build. Its fp64 rows also script capture's probes where the sum is no argument.

    What is no such pair is answered, against CUDA-Q: the kernel without it; a rotation and
    one written ``.adj`` at its angle's size, which is that angle where capture's probes fall
    and minus it below zero; a rotation and one written ``.adj`` at sums 20000 values deep,
    told apart by the numbers the lift gives each distinct expression; a rotation undone past
    a gate its qubit controls, and constants c and -c with an h between them, which CUDA-Q
    hands over as written.

    A rotation and its adjoint are not refused wherever they stand on their qubit: that would
    refuse what CUDA-Q hands over as written, a change of basis among them
    (``check_what_is_handed_over_as_written``).
    """
    a = torch.tensor([0.3, 1.1, 0.7, 2.0], dtype=torch.float64)
    b = torch.tensor([0.9, 2.3, 1.7, 0.4], dtype=torch.float64)
    c = torch.tensor([2.2, 1.0e8, 1.0e17, -1.2], dtype=torch.float64)
    d = torch.tensor([-0.7, 3.0e8 + 0.777, 7.0e16 + 8, 1.9], dtype=torch.float64)
    held = torch.tensor([-0.7, 3.0e8, 7.0e16, 1.9], dtype=torch.float64)
    signed = torch.tensor([2.2, -1.2, 0.8, -2.6], dtype=torch.float64)
    big = torch.tensor([98765.4321, 100000.0, 70000.7, 2.5], dtype=torch.float64)
    # The refusal says CUDA-Q "may hand the simulator neither", sum either in, or hand one
    # over as written: where a list element read at its gate stands between the pair, CUDA-Q
    # hands one over as written (``check_a_pair_round_an_element``).
    near = ("a rotation and its adjoint at one angle", "may hand the simulator neither")
    left_out = "the kernel without the pair", "the sum written first to last"
    summed = "the kernel with the sum written", "the kernel without the two"
    args = _both_signs(94, 1, 1, 1)
    rows = [_own(undone_before_a_pauli, [x[r].double().tolist() for x in args])
            for r in range(ROWS)]
    cols = [x[:, 0].double() for x in args]

    def states(kernel, rows) -> torch.Tensor:
        return torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, *row),
                                                   dtype=complex) for row in rows]))

    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        same = max(abs(cudaq.observe(undone_before_a_pauli, H2, *row).expectation()
                       - cudaq.observe(nothing_before_a_pauli, H2, *row).expectation())
                   for row in rows)
        apart = _below(undone_before_a_pauli, H2, rows)
        ok &= _report("a rotation undone before an exp_pauli: premise",
                      same < 1e-12 and apart > PREMISE,
                      f"cudaq.observe is {same:.1e} from the kernel without the pair, and "
                      f"{apart:.2f} from the same row, signs dropped")
        for label, kernel, columns, (same, n), (other, m), (is_, is_not) in (
                ("a pair after a rotation", undone_after_one, (a, b, c), (one_alone, 2),
                 (summed_after_one, 3), left_out),
                ("two pairs after a rotation", two_undone_after_one, (a, b, c, d),
                 (one_alone, 2), (summed_after_two, 4), left_out),
                ("a pair, the adjoint first", undone_first_after_one, (a, b, c),
                 (one_alone, 2), (summed_after_one_undone_first, 3), left_out),
                ("a pair across two h", undone_across_two_h, (a, b, c), (one_alone, 2),
                 (summed_after_one, 3), left_out),
                ("a rotation between a pair", undone_round_one, (a, b, c),
                 (summed_round_one, 3), (one_alone, 2), summed),
                ("a pair inside a pair", undone_inside_one_undone, (a, b, c, held),
                 (one_alone, 2), (summed_after_one_inside, 4), left_out)):
            rows = list(zip(*(column.tolist() for column in columns)))
            want = states(kernel, rows)
            close = (want - states(same, [row[:n] for row in rows])).abs().max().item()
            far = (want - states(other, [row[:m] for row in rows])).abs().max().item()
            ok &= _report(f"{label}: premise", close < 1e-12 and far > PREMISE,
                          f"cudaq.get_state is {close:.1e} from {is_}, and {far:.2f} from "
                          f"{is_not}")
        rows = list(zip(a.tolist(), b.tolist(), c.tolist()))
        apart = (states(undone_before_one, rows)
                 - states(one_alone, [row[:2] for row in rows])).abs().amax(dim=1)
        ok &= _report("a pair before a rotation: premise",
                      bool(apart[:1].max() < 1e-12 and apart[1:3].min() > 1e-10),
                      f"cudaq.get_state is {apart[0]:.1e} from the kernel without the pair "
                      f"at ordinary sizes, and {apart[1]:.1e} and {apart[2]:.1e} with the "
                      f"pair at 1e8 and 1e17: CUDA-Q sums it in")
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, row, written in (
                ("nested pairs round a constant", nested_pairs_round_a_constant,
                 [1.7, 98765.4321], 1.7 + 0.1),
                ("twelve pairs before a rotation", twelve_pairs_before_one,
                 [1.7, 98765.4321], 1.7)):
            seen = [angle for name, _, angle in _handed_over(kernel, row) if name == "rx"]
            ok &= _report(f"{label}: premise", len(seen) == 1 and seen[0] != written,
                          f"CUDA-Q hands over rx at {seen}, at c = {row[1]}: not "
                          f"{written!r}, the angle with the pairs left out")
    finally:
        cudaq.set_target("cuqml")
    # One build per call is all such a refusal needs -- it is read from the kernel's text,
    # not from the probes -- and the kernels that stand for the rest take BUILDS.
    for label, kernel, columns, builds in (
            ("a rotation undone before an exp_pauli", undone_before_a_pauli, cols, BUILDS),
            ("a rotation undone, alone on its qubit", undone_alone, cols[:2], BUILDS),
            ("nested pairs round a constant", nested_pairs_round_a_constant, (b, big), BUILDS),
            ("a rotation undone beside a constant", undone_beside_a_constant, cols, 3),
            ("a rotation and one at minus its angle", negated_before_a_pauli, cols, 3),
            ("a pair after a rotation", undone_after_one, (a, b, c), 3),
            ("two pairs after a rotation", two_undone_after_one, (a, b, c, d), 3),
            ("a pair, the adjoint first", undone_first_after_one, (a, b, c), 3),
            ("a rotation between a pair", undone_round_one, (a, b, c), 3),
            ("a pair inside a pair", undone_inside_one_undone, (a, b, c, held), 3),
            ("a pair before a rotation", undone_before_one, (a, b, c), 3),
            ("a pair, an h, a rotation", undone_then_h_before_one, (a, b, c), 3),
            ("a pair at ten million times an argument", undone_at_ten_million_times,
             (a, b, a), 3),
            ("turns round a pair", turns_round_a_pair, (a, b, c), 3),
            ("a rotation, one and minus it", one_then_minus_it, (a, b, c), 3),
            ("a pair, a rotation and 2 pi to eight digits, then another",
             near_a_turn_after_a_pair_then_another, (a, b, c), 3),
            ("a pair, a rotation and 2 pi and 2e-11, then another",
             barely_past_a_turn_after_a_pair_then_another, (a, b, c), 3),
            ("a million, a pair at ten million times one, a rotation",
             a_million_before_a_pair_at_ten_million_times, (a, b, c), 3)):
        ok &= _refused_everywhere(label, kernel, columns, near, builds=builds)
    across = ("is not what is written there, in order",)
    for label, kernel, columns in (
            ("a pair across two h", undone_across_two_h, (a, b, c)),
            ("four met in two groups, two of them at minus each other", met_in_two_groups,
             (a, b, c, d))):
        ok &= _refused_everywhere(label, kernel, columns, across, builds=3)
    # CUDA-Q's own answer for this one is no number: refused, with no premise beside it.
    ok &= _refused_everywhere("a constant that is no number, after a pair",
                              no_number_after_a_pair, (a, b), near, builds=3, answered=False)

    def layered(fresh, args):
        layer = cuqml.TorchLayer(fresh, (2,), [H2]).cuda().to(args[0].dtype)
        layer(args[0][:, :1])

    def drawn(fresh, args):
        cuqml.sample_batch(fresh, *args, shots_count=16, explicit_measurements=True)

    pi = torch.pi
    ok &= _refused_everywhere("a pair at a layer's column", undone_at_a_column,
                              (torch.stack((a, signed, c), dim=1),), near, layered)
    flagged = (torch.tensor([0.0, pi / 2, 0.0, pi / 2]), torch.tensor([0.0, 0.0, pi, pi]),
               torch.tensor([0.3, -1.2, 1.0e17, 0.8]))
    try:
        cudaq.set_target("qpp-cpu")
        want = _certain(undone_after_one_drawn,
                        list(zip(*(column.double().tolist() for column in flagged))), True)
        ok &= _report("a pair after one drawn: premise", want is not None and len(set(want)) == 4,
                      f"cudaq.sample's keys under the flag are {want}")
    finally:
        cudaq.set_target("cuqml")
    ok &= _refused_everywhere("a pair after one drawn", undone_after_one_drawn, flagged, near,
                              drawn, answered=False)

    # Twelve pairs before a rotation, at fp64 at probes where CUDA-Q's sum is no argument
    # -- the first two draws a probe of b and c each, the second two the second probe's --
    # and at fp32, where it reads as b at every build and is answered.
    own, script = cuqml._torch._RNG, [1.25, 0.7, 1.3, 2.9]
    named = "ValueError: cuqml: in kernel 'twelve_pairs_before_one'"
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target, option="fp64")
            said = []
            for _ in range(BUILDS):
                cuqml._torch._RNG = _Scripted(own, script)
                with _Probes() as probes:
                    try:
                        cuqml.observe_batch(cudaq.kernel(twelve_pairs_before_one.kernelFunction),
                                            H1, b.cuda(), big.cuda())
                        said.append("was accepted")
                    except Exception as e:  # noqa: BLE001
                        said.append(f"{type(e).__name__}: " + " ".join(str(e).split()))
                said[-1] += "" if probes[:1] == [[script[:2], script[2:]]] else " (unscripted)"
            other = [msg for msg in said if not (msg.startswith(named)
                                                 and all(n in msg for n in near)
                                                 and not msg.endswith("(unscripted)"))]
            ok &= _report(f"twelve pairs before a rotation: refused, {target}, fp64",
                          not other, f"{BUILDS - len(other)} of {BUILDS} builds, capture's "
                          f"probes scripted; {(other or said)[0][:70]}")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    ok &= _refused_everywhere("twelve pairs before a rotation, at capture's own probes",
                              twelve_pairs_before_one, (b, big), near, builds=6)
    try:
        cudaq.set_target("cuqml", option="fp64")
        seen = _gates_on(undone_past_a_gate, [0.7, 1.1], 0)
        ok &= _report("a rotation undone past a gate: premise",
                      seen == [("ry", (), (0.7,)), ("x", (0,), ()), ("ry", (), (-0.7,))],
                      f"CUDA-Q hands over on qubit 0: {seen}")
        seen = _gates_on(constants_whose_sum_overflows, [0.7, 1.1], 1)
        ok &= _report("constants c and -c with an h between: premise",
                      [params for name, _, params in seen if name == "rx"]
                      == [(1e308,), (-1.7e308,), (-1e308,)],
                      f"CUDA-Q hands over on qubit 1: {seen}")
    finally:
        cudaq.set_target("cuqml")
    ok &= _held_to_cudaq("a rotation undone past a gate", undone_past_a_gate, (a, b),
                         (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10)))
    ok &= _held_to_cudaq("constants c and -c with an h between", constants_whose_sum_overflows,
                         (a, b), (("fp64", torch.float64, 1e-10),))

    ok &= _on_targets("the same without the pair", nothing_before_a_pauli, H2, args)
    ok &= _amplitudes("the same without the pair", nothing_before_a_pauli, args)
    try:
        cudaq.set_target("qpp-cpu")
        rows = list(zip(a.tolist(), b.tolist(), signed.tolist()))
        want = states(undone_above_zero, rows)
        close = (want - states(summed_above_zero, rows)).abs().max().item()
        far = (want - states(one_alone, [row[:2] for row in rows])).abs().max().item()
        ok &= _report("an adjoint at its angle's size, summed: premise",
                      close < 1e-12 and far > PREMISE,
                      f"cudaq.get_state is {close:.1e} from the kernel with the sum written, "
                      f"and {far:.2f} from the kernel without the two")
    finally:
        cudaq.set_target("cuqml")
    ok &= _held_to_cudaq("an adjoint at its angle's size, summed", undone_above_zero,
                         (a, b, signed), (("fp32", torch.float32, TOL),
                                          ("fp64", torch.float64, 1e-10)))
    deep = _both_signs(103, 1, 1)
    rows = [[column[r, 0].double().item() for column in deep] for r in range(ROWS)]
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.observe(adjoint_past_the_stack, H_SIDES, *row)
                             .expectation() for row in rows], dtype=torch.float64)
        apart = _below(adjoint_past_the_stack, H_SIDES, rows)
        ok &= _report("an adjoint 20000 values deep: premise", apart > PREMISE,
                      f"max |cudaq.observe - the same row, signs dropped| = {apart:.2f}")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            try:
                got = cuqml.observe_batch(adjoint_past_the_stack, H_SIDES,
                                          *(column[:, 0].cuda() for column in deep))
                dv = (got.double().cpu() - want).abs().max().item()
                ok &= _report(f"an adjoint 20000 values deep, {target}", dv < TOL,
                              f"max |cuqml - cudaq.observe| = {dv:.2e}")
            except Exception as e:  # noqa: BLE001
                ok &= _report(f"an adjoint 20000 values deep, {target}", False,
                              " ".join(str(e).split())[:130])
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_what_else_is_handed_over() -> bool:
    """More of what CUDA-Q hands over in other gates than a kernel writes, each against
    CUDA-Q on both targets, under both diff_methods, on rows of both signs, with every
    amplitude.

    Two r1 that meet, as rx, ry and rz do. Rotations that meet under controls given as a
    list, and an exp_pauli on qubits given as one: the qubits are numbered through the
    list. And two bounds on what a run of written angles may be. A run does not cross what
    an exp_pauli is made into: with an exp_pauli that is nothing at the probes between a
    rotation and two that are nothing there too, the sum across the exp_pauli's rotation
    is the first delivered angle at both, and would be a second reading. And a run is its
    angles summed, every one: beside arithmetic that is a whole turn at the probes, that
    sum less the turn would be the angle as well. Each kernel has the one reading, and is
    answered. A whole turn of r1, which CUDA-Q drops, is refused now
    (``check_constants_that_come_to_turns``).
    """
    cases = [(95, "two r1 that meet", meets_as_r1, H2, (1, 1)),
             (96, "two that meet under listed controls", meets_under_listed_controls, H3,
              (1, 1)),
             (97, "an exp_pauli on listed qubits", splits_on_listed_qubits, H3, (1, 1)),
             (99, "a sum that stops at an exp_pauli", stops_at_a_pauli, H2, (1, 1, 1, 1)),
             (100, "a sum beside a turn that moves", meets_a_turn_that_moves, H_SIDES,
              (1, 1, 1))]
    ok = True
    for seed, label, kernel, h, widths in cases:
        args = _both_signs(seed, *widths)
        ok &= _on_targets(label, kernel, h, args)
        ok &= _amplitudes(label, kernel, args)
    return ok


def check_sum_read_past_a_reset() -> bool:
    """``check_sum_read_where_it_holds_still``'s draw on a kernel that collapses a qubit
    before the two rotations that meet: sample_batch on the state vector, where the
    outcome is certain.

    An angle that holds still is looked for among all the angles CUDA-Q handed over,
    past a collapse as before it. Looked for before the reset alone, this sum would be
    filed as a constant and every row drawn from the probes' state. The rows' sums are
    half a turn or none, so each outcome is certain, and is cudaq.sample's.
    """
    pi = torch.pi
    a = torch.tensor([pi / 2, 0.3, 2.0, -1.0])
    b = torch.tensor([pi / 2, -0.3, pi - 2.0, 1.0])
    rows = list(zip(a.double().tolist(), b.double().tolist()))
    own = cuqml._torch._RNG
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = _certain(meets_after_a_reset, rows, False)
        ok &= _report("a sum past a reset, sampled: premise",
                      want is not None and len(set(want)) == 2,
                      f"cudaq.sample's outcomes are certain, and are {want}")
        cudaq.set_target("cuqml")
        cuqml._torch._RNG = _Scripted(own, [1.25, 0.5, 0.5, 1.25])
        with _Probes() as drawn:
            got = cuqml.sample_batch(cudaq.kernel(meets_after_a_reset.kernelFunction),
                                     a.cuda(), b.cuda(), shots_count=16).cpu()
        ok &= _report("a sum past a reset, sampled, cuqml: premise",
                      drawn[:1] == [[[1.25, 0.5], [0.5, 1.25]]],
                      f"capture's probes were {drawn[:1]}: a + b is 1.75 at both")
        seen = [sorted(set(got[r].tolist())) for r in range(4)]
        ok &= _report("a sum past a reset, sampled, cuqml",
                      want is not None and seen == [[int(w, 2)] for w in want],
                      f"cudaq.sample gives {want}, cuqml's shots per row {seen}")
    finally:
        cuqml._torch._RNG = own
        cudaq.set_target("cuqml")
    return ok


def check_met_then_gated_on_after_a_measurement() -> bool:
    """``check_gated_on_after_a_measurement`` on a kernel that calls no other: a qubit
    measured and then turned, beside two rotations CUDA-Q hands over as one, whose
    written angles are lined up with the delivered ones."""
    return _gated_on("gated on after a measurement, two that meet", meets_after_measuring,
                     _both_signs(101, 2))


def check_a_gate_past_the_draw() -> bool:
    """sample_batch under ``explicit_measurements`` on a kernel that measures its whole
    register and then writes a gate the state vector holds in a matrix, at arithmetic
    that holds still.

    Capture ends where CUDA-Q draws, so the gate is in no circuit, and its angle in no
    slot: every shot is cudaq.sample's under the flag, on both targets. The kernel was
    refused there for the gate, which the IR's reading runs on to. Without the flag the
    gate is in the circuit: refused by name on the state vector, as such a gate is
    anywhere, and answered on the tensor network.
    """
    pi = torch.pi
    theta = torch.tensor([[0.0, 0.0], [pi / 2, 0.0], [0.0, pi], [pi / 2, pi]])
    kept = [(row,) for row in theta.double().tolist()]
    needles = ("gate 'rx' under 5 control(s) in kernel 'held_past_the_draw'", "holds still")
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = {flag: _certain(held_past_the_draw, kept, flag) for flag in (False, True)}
        ok &= _report("a gate past the draw: premise",
                      None not in want.values() and len(set(want[True])) == 4,
                      f"cudaq.sample's keys are {want[False]}, and {want[True]} under the "
                      f"flag")
        for target, flag in itertools.product(("cuqml", "cuqml-tensornet"), (True, False)):
            cudaq.set_target(target)
            name = f"a gate past the draw, {target}" + ", explicit_measurements" * flag
            said = []
            for _ in range(BUILDS):
                try:
                    got = cuqml.sample_batch(
                        cudaq.kernel(held_past_the_draw.kernelFunction), theta.cuda(),
                        shots_count=16, explicit_measurements=flag).cpu()
                    said.append([sorted(set(got[r].tolist())) for r in range(4)])
                except Exception as e:  # noqa: BLE001
                    said.append(" ".join(str(e).split()))
            if target == "cuqml" and not flag:
                other = [msg for msg in said if not (isinstance(msg, str) and all(
                    needle in msg for needle in needles))]
                ok &= _report(f"{name}: refused", not other,
                              f"{BUILDS - len(other)} of {BUILDS} builds; "
                              f"{str((other or said)[0])[:44]}")
            else:
                shots = [[int(w, 2)] for w in want[flag]] if want[flag] else None
                other = [msg for msg in said if msg != shots]
                ok &= _report(name, not other,
                              f"{BUILDS - len(other)} of {BUILDS} builds give cudaq.sample's "
                              f"{want[flag]}" + f"; {str(other[:1])[:60]}" * bool(other))
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_refusals_that_say_what_is_so() -> bool:
    """Two kernels the reading of written against delivered angles refuses, in words
    that are true of them, on both targets, at every build.

    A register sized by the length of a captured list, which the IR does not hold as a
    number: its qubits have none, though each is picked by a number written there, and
    the refusal says which it is. And an angle that is no number wherever capture's
    probes fall -- the logarithm of one below zero: CUDA-Q hands over exactly the sum
    that is written, so the refusal is not that its gates arrived in a way that is not
    followed.
    """
    args = _both_signs(102, 1, 1)
    cases = [("a register sized by a captured list", sized_by_a_captured_list,
              ("in kernel 'sized_by_a_captured_list'", "gives no number for",
               "a register sized by something other than one",
               "the length of a list the kernel captured")),
             ("an angle that is no number at the probes", no_number_at_the_probes,
              ("in kernel 'no_number_at_the_probes'", "nan and nan at capture's two probes",
               "is no number there"))]
    ok = True
    try:
        for label, kernel, needles in cases:
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                refused, said = _refusals(kernel, H2, [a[:, 0].cuda() for a in args],
                                          needles)
                ok &= _report(f"{label}: refused, {target}",
                              refused == BUILDS and "not followed" not in said,
                              f"{refused} of {BUILDS} builds; {said[:44]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


@cudaq.kernel
def undone_past_the_draw(a: float, b: float):
    """A register measured whole, then a rotation and its adjoint at one angle, alone on
    their qubit: CUDA-Q hands over neither."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rz(b, q[1])
    rz.adj(b, q[1])


@cudaq.kernel
def two_readings_past_the_draw(a: float, b: float, c: float):
    """A register measured whole, then two rotations that meet, the second at arithmetic
    that is nothing wherever capture's probes fall, and another of their gate past an h."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rz(b, q[1])
    rz(np.sqrt(c * c) - c, q[1])
    h(q[1])
    rz(c, q[1])


@cudaq.kernel
def two_readings_beside_one_drawn(a: float, b: float):
    """``two_readings_past_the_draw``'s rotations as ry on the first qubit, where one ry
    stands before the draw: the gate on its qubit has an angle in the circuit."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    ry(a, q[0])
    ry(np.sqrt(b * b) - b, q[0])
    h(q[0])
    ry(b, q[0])


@cudaq.kernel
def large_past_the_draw(a: float, b: float):
    """A register measured whole, then ``large_beside_small``'s rotations: a constant
    that meets an angle a million times its size, and another of their gate past an h."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rz(1.0e6 * a, q[1])
    rz(0.09, q[1])
    h(q[1])
    rz(1.0e6 * b, q[1])


@cudaq.kernel
def two_readings_before_the_draw(a: float, b: float, c: float):
    """``two_readings_past_the_draw``'s rotations written first: in the circuit, under the
    flag as without it."""
    q = cudaq.qvector(2)
    rz(b, q[1])
    rz(np.sqrt(c * c) - c, q[1])
    h(q[1])
    rz(c, q[1])
    ry(2.0 * a, q[0])
    rx(c, q[1])
    x.ctrl(q[0], q[1])
    mz(q)


#: Pauli words the kernel that says so picks one of, by a number written in it.
WORDS = [cudaq.pauli_word("XZ"), cudaq.pauli_word("ZY")]


@cudaq.kernel
def undone_beside_one_drawn(a: float, b: float, c: float):
    """A register measured whole, then a rotation and its adjoint at one angle and, past
    an h, another of their gate: rx on the second qubit, where one rx stands before the
    draw. That one's angle is its own, or its own with the two after it."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rx(c, q[1])
    rx.adj(c, q[1])
    h(q[1])
    rx(a, q[1])


@cudaq.kernel
def undone_after_a_pauli_past_the_draw(a: float, b: float):
    """A register measured whole, then an exp_pauli and, after the rz CUDA-Q makes of it,
    a rotation and its adjoint at one angle, the last their gate is written on that
    qubit, where one rz stands before the draw -- between two h, so that its angle
    turns the qubit and shows in the shots."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rz(2.0 * a, q[1])
    h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    exp_pauli(a, q, "ZZ")
    rz(b, q[1])
    rz.adj(b, q[1])


@cudaq.kernel
def undone_between_paulis_past_the_draw(a: float, b: float, c: float):
    """The same rotation and its adjoint between the rz of two exp_pauli."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rz(2.0 * a, q[1])
    h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    exp_pauli(c, q, "ZZ")
    rz(b, q[1])
    rz.adj(b, q[1])
    exp_pauli(c, q, "ZZ")


@cudaq.kernel
def no_number_past_the_draw(a: float, b: float):
    """A register measured whole, then an rx on the second qubit, where one stands before
    the draw, at an angle that is a number only from 5 up, past where capture's probes
    fall -- and two rz that meet, so that CUDA-Q hands over other gates than are
    written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rx(np.sqrt(a - 5.0), q[1])
    rz(a, q[0])
    rz(b, q[0])


@cudaq.kernel
def word_from_a_list_past_the_draw(a: float, b: float):
    """A register measured whole, then an exp_pauli by a word picked from a captured
    list, which the IR holds no word for."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    exp_pauli(0.3, q, WORDS[1])


@cudaq.kernel
def picked_by_a_list_past_the_draw(a: float, b: float):
    """A register measured whole, then a constant rotation CUDA-Q drops and a rotation on
    the qubit an element of a captured list picks, which the IR has no number for."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rz(4.0 * np.pi, q[1])
    ry(b, q[WIRES[0]])


def _drawn_or_refused(kernel, args, shots) -> tuple[str, str]:
    """One build of ``kernel`` under ``explicit_measurements`` on the target selected:
    "answered" where every row's shots are ``shots``, "refused" where cuqml refuses it by
    name -- a ValueError or NotImplementedError that begins "cuqml:" and names the kernel
    -- and "other" for anything else; with it, what was drawn or said."""
    try:
        got = cuqml.sample_batch(
            cudaq.kernel(kernel.kernelFunction), *(column.cuda() for column in args),
            shots_count=16, explicit_measurements=True).cpu()
    except Exception as e:  # noqa: BLE001
        said = " ".join(str(e).split())
        named = (isinstance(e, (ValueError, NotImplementedError))
                 and said.startswith("cuqml:") and f"'{kernel.name}'" in said)
        return "refused" if named else "other", f"{type(e).__name__}: {said}"
    seen = [sorted(set(got[r].tolist())) for r in range(4)]
    return "answered" if seen == shots else "other", str(seen)


def check_lines_past_the_draw() -> bool:
    """sample_batch on kernels that measure their whole register and then write rotations
    that meet: a rotation and its adjoint alone on their qubit; two that meet, the second
    nothing at the probes, before another of their gate past an h -- on a qubit of its own,
    and on the gate and qubit of a rotation before the draw; a constant beside an angle a
    million times its size.

    Under ``explicit_measurements`` capture ends where CUDA-Q draws, so those rotations are
    in no circuit, and a gate on its qubits is read for itself: one that none of the
    circuit's angles is on decides nothing of it, and is not read; one that an angle of the
    circuit is on is read whole. Every shot is cudaq.sample's, on both targets, at every
    build. Without the flag they are in the circuit: the pair is refused by name, as it is
    anywhere, and the others are answered, every build drawing the outcomes cudaq.sample
    draws -- a run ends at the h, so the sum before it has one reading. The same two that
    meet written before the draw are answered under the flag.

    Not every kernel answered under the flag before written angles were lined up with
    delivered ones is answered now. The last rows hold six refused for what they write past
    the draw, and say beside them why: each build of each gives cudaq.sample's shots or is
    refused by name, and does nothing else.
    """
    pi = torch.pi
    a = torch.tensor([0.0, pi / 2, 0.0, pi / 2])
    turned = torch.tensor([0.0, 0.0, pi, pi])
    free = torch.tensor([0.3, -1.2, 2.2, 0.8])
    cases = [("a pair past the draw", undone_past_the_draw, (a, turned),
              ("in kernel 'undone_past_the_draw'", "a rotation and its adjoint at one angle")),
             ("two that meet past the draw", two_readings_past_the_draw, (a, free, turned),
              None),
             ("two that meet beside one drawn", two_readings_beside_one_drawn, (a, turned),
              None),
             ("a large angle past the draw", large_past_the_draw, (a, turned), None)]

    def builds(kernel, args, flag, shots=16) -> list:
        """Each of ``BUILDS`` builds on the target selected: the outcomes it draws a row, or
        its refusal."""
        said = []
        for _ in range(BUILDS):
            try:
                got = cuqml.sample_batch(
                    cudaq.kernel(kernel.kernelFunction), *(column.cuda() for column in args),
                    shots_count=shots, explicit_measurements=flag).cpu()
                said.append([sorted(set(got[r].tolist())) for r in range(4)])
            except Exception as e:  # noqa: BLE001
                said.append(" ".join(str(e).split()))
        return said

    def drawn(kernel, args, flag) -> list:
        """cudaq.sample's outcomes a row, on the target selected, in 256 shots."""
        rows = list(zip(*(column.double().tolist() for column in args)))
        return [sorted(int(key, 2) for key, _ in cudaq.sample(
            kernel, *row, shots_count=256, explicit_measurements=flag).items())
            for row in rows]

    def refused(said, needles) -> tuple[bool, str]:
        other = [msg for msg in said if not (isinstance(msg, str) and all(
            needle in msg for needle in needles))]
        return not other, f"{BUILDS - len(other)} of {BUILDS} builds; {str((other or said)[0])[:44]}"

    ok = True
    try:
        for label, kernel, args, needles in cases:
            cudaq.set_target("qpp-cpu")
            want = _certain(kernel, list(zip(*(column.double().tolist() for column in args))),
                            True)
            ok &= _report(f"{label}: premise", want is not None and len(set(want)) == 4,
                          f"cudaq.sample's keys under the flag are {want}")
            shots = [[int(w, 2)] for w in want] if want else None
            unflagged = drawn(kernel, args, False) if needles is None else None
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                other = [msg for msg in builds(kernel, args, True) if msg != shots]
                ok &= _report(f"{label}, {target}, explicit_measurements", not other,
                              f"{BUILDS - len(other)} of {BUILDS} builds give cudaq.sample's "
                              f"{want}" + f"; {str(other[:1])[:60]}" * bool(other))
                if needles is not None:
                    ok &= _report(f"{label}, {target}, without the flag: refused",
                                  *refused(builds(kernel, args, False), needles))
                else:
                    other = [msg for msg in builds(kernel, args, False, 256) if msg != unflagged]
                    ok &= _report(f"{label}, {target}, without the flag", not other,
                                  f"{BUILDS - len(other)} of {BUILDS} builds draw cudaq.sample's "
                                  f"outcomes {unflagged}" + f"; {str(other[:1])[:60]}" * bool(other))
        cudaq.set_target("qpp-cpu")
        flagged = drawn(two_readings_before_the_draw, (a, free, turned), True)
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            other = [msg for msg in builds(two_readings_before_the_draw, (a, free, turned),
                                           True, 256) if msg != flagged]
            ok &= _report(f"two that meet before the draw, {target}, explicit_measurements",
                          not other, f"{BUILDS - len(other)} of {BUILDS} builds draw "
                          f"cudaq.sample's outcomes {flagged}" + f"; {str(other[:1])[:60]}"
                          * bool(other))
        # Kernels answered under the flag before written angles were lined up with
        # delivered ones, when nothing past the draw was read, and refused since. A gate on
        # its qubit is read whole where it has a rotation before the draw, so what is
        # written past the draw can bring a refusal though it is in no circuit: a rotation
        # and its adjoint, after another of their gate -- in the third row here at 1e17 --
        # after the rotation CUDA-Q makes of an exp_pauli, or between two; an angle that is
        # no number at capture's probes. And where CUDA-Q hands over other gates than are
        # written, a written gate is told its qubits and its word before any is read, so
        # one past the draw that the IR holds none for -- a word out of a captured list, a
        # qubit an element of one picks -- is refused wherever it stands. Each build gives
        # cudaq.sample's shots or is refused by cuqml by name, and never anything else.
        far = torch.tensor([0.3, -1.2, 1.0e17, 0.8])
        for label, kernel, args in (
                ("a pair, then another, beside one drawn", undone_beside_one_drawn,
                 (a, turned, far)),
                ("a pair after a pauli past the draw", undone_after_a_pauli_past_the_draw,
                 (a, turned)),
                ("a pair between paulis past the draw", undone_between_paulis_past_the_draw,
                 (a, turned, free)),
                ("no number past the draw", no_number_past_the_draw,
                 (a + 2.0 * pi, turned)),
                ("a word from a list past the draw", word_from_a_list_past_the_draw,
                 (a, turned)),
                ("a qubit a list picks past the draw", picked_by_a_list_past_the_draw,
                 (a, turned))):
            cudaq.set_target("qpp-cpu")
            rows = list(zip(*(column.double().tolist() for column in args)))
            want = _certain(kernel, rows, True)
            ok &= _report(f"{label}: premise", want is not None and len(set(want)) == 4,
                          f"cudaq.sample's keys under the flag are {want}")
            shots = [[int(w, 2)] for w in want] if want else None
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                said = [_drawn_or_refused(kernel, args, shots) for _ in range(BUILDS)]
                kinds = [kind for kind, _ in said]
                shown = min(said, key=lambda build: ("other", "refused", "answered").index(
                    build[0]))
                ok &= _report(f"{label}, {target}, explicit_measurements",
                              "other" not in kinds,
                              f"{kinds.count('answered')} of {BUILDS} builds give "
                              f"cudaq.sample's {want}, {kinds.count('refused')} are "
                              f"refused by name"
                              + f"; {shown[1][:130]}" * (shown[0] != "answered"))
    finally:
        cudaq.set_target("cuqml")
    return ok


@cudaq.kernel
def undone_after_one(a: float, b: float, c: float):
    """A rotation, then a rotation and its adjoint at one angle, beside an angle computed
    on the other qubit: CUDA-Q hands over the first, at its own angle, and neither of
    the two."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_alone(a: float, b: float):
    """``undone_after_one`` without the two that undo each other."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_after_one(a: float, b: float, c: float):
    """``undone_after_one`` with its three angles written as one, summed from the first
    to the last."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b + c - c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_undone_after_one(a: float, b: float, c: float, d: float):
    """``undone_after_one`` with a second rotation and its adjoint after the first."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    rx(d, q[1])
    rx.adj(d, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_after_two(a: float, b: float, c: float, d: float):
    """``two_undone_after_one`` with its five angles written as one, summed from the
    first to the last."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b + c - c + d - d, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_first_after_one(a: float, b: float, c: float):
    """``undone_after_one`` with the adjoint written before the rotation it undoes."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx.adj(c, q[1])
    rx(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_after_one_undone_first(a: float, b: float, c: float):
    """``undone_first_after_one`` with its three angles written as one, summed from the
    first to the last."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b - c + c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_across_two_h(a: float, b: float, c: float):
    """``undone_after_one`` with two h in a row between the rotation and its adjoint,
    which cancel: CUDA-Q hands over neither of the two all the same."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    h(q[1])
    h(q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_round_one(a: float, b: float, c: float):
    """A rotation and its adjoint at one angle with another of their gate between them:
    no pair that stands together, and CUDA-Q hands the three over as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c, q[1])
    rx(b, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_round_one(a: float, b: float, c: float):
    """``undone_round_one`` with its three angles written as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c + b - c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_after_one_drawn(a: float, b: float, c: float):
    """``undone_beside_one_drawn`` less its last two lines: a register measured whole,
    then a rotation and its adjoint at one angle, alone after the rx before the draw."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    rx(c, q[1])
    rx.adj(c, q[1])


@cudaq.kernel
def adjoint_past_the_stack(a: float, b: float):
    """A rotation at a sum carried round a loop of 20000 and, past an h, one written
    ``.adj`` at that sum and a term more: no rotation and its adjoint at one angle, and
    two expressions 20000 values deep to tell apart. Beside them two rz that meet, so
    that the written angles are lined up with the delivered ones."""
    q = cudaq.qvector(2)
    s = 0.0
    for i in range(20000):
        s += 0.00005 * a
    t = s + 0.002 * b
    ry(s, q[0])
    h(q[0])
    ry.adj(t, q[0])
    rz(a, q[1])
    rz(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_inside_one_undone(a: float, b: float, c: float, d: float):
    """``undone_after_one`` with a second rotation and its adjoint between the two: one
    pair inside another."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx(d, q[1])
    rx.adj(d, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_after_one_inside(a: float, b: float, c: float, d: float):
    """``undone_inside_one_undone`` with its five angles written as one, summed from the
    first to the last."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b + c + d - d - c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_above_zero(a: float, b: float, c: float):
    """``undone_after_one`` with the adjoint written at its angle's size: the rotation's
    own angle above zero, where capture's probes fall, and minus it below. No rotation
    and its adjoint at one angle, and CUDA-Q hands the three over as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx.adj(np.sqrt(c * c), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def summed_above_zero(a: float, b: float, c: float):
    """``undone_above_zero`` with its three angles written as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b + c - np.sqrt(c * c), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_at_a_column(theta: list[float]):
    """``undone_after_one`` on a TorchLayer's one list, its last two elements copied to
    locals, as which the rotations meet: the last is the angle of the rotation and its
    adjoint, and of nothing else."""
    q = cudaq.qvector(2)
    b = theta[1]
    c = theta[2]
    ry(2.0 * theta[0], q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_after_two(a: float, b: float):
    """A constant, a rotation and a constant that is 2 pi to eight digits and no more,
    beside an angle computed on the other qubit: CUDA-Q hands the three over as one, at
    their sum as they are written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_after_two(a: float, b: float):
    """``near_a_turn_after_two`` with 2 pi written in full."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nearer_a_turn_after_two(a: float, b: float):
    """``near_a_turn_after_two`` with the constant 5e-10 past 2 pi."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.283185307679586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_after_a_million(a: float, b: float):
    """``near_a_turn_after_two`` with the first constant at a million, where float64
    rounds the sum of the three to 1e-10."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_after_a_million(a: float, b: float):
    """``near_a_turn_after_a_million`` with 2 pi written in full."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(b, q[1])
    rx(6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_turns_after_two(a: float, b: float):
    """The same with 2000 turns and 1e-8 more, after a constant larger than they are."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(13195.0, q[1])
    rx(b, q[1])
    rx(12566.370614369172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_after_two(a: float, b: float):
    """``near_turns_after_two`` with the 2000 turns written in full: the identity, which
    CUDA-Q drops."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(13195.0, q[1])
    rx(b, q[1])
    rx(12566.370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_turns_and_back(a: float, b: float):
    """2000 turns and 1e-8 more, 2000 turns back, then a rotation: CUDA-Q hands the three
    over as one, at their sum as they are written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12566.370614369172, q[1])
    rx(-12566.370614359172, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_nothing_after_one(a: float, b: float):
    """A rotation and a constant of 1e-7 after it, which is nothing to the bar the angles
    are lined up by: CUDA-Q hands the two over as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(1.0e-7, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_nothing_before_a_pauli(a: float, b: float, c: float):
    """An rz, a constant of 5e-8 after it, and an exp_pauli whose word ends on the qubit:
    CUDA-Q hands over the two summed, then the rz it makes of the exp_pauli."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rz(b, q[1])
    rz(5.0e-8, q[1])
    exp_pauli(c, q, "XZ")
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_and_back(a: float, b: float):
    """A rotation, 2 pi to eight digits and the same back: the two constants come to
    nothing, and CUDA-Q hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(6.2831853, q[1])
    rx(-6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_past_an_h(a: float, b: float):
    """A rotation, an h, then 2 pi to eight digits and a constant larger than a turn:
    CUDA-Q hands over the rotation, and the two constants as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    h(q[1])
    rx(6.2831853, q[1])
    rx(10.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_round_a_loop(a: float, b: float):
    """1500 turns three times over in a loop, between two h: float64's 3000 pi is 1.4e-13
    from them, each is the identity to CUDA-Q, and it hands over nothing for the three."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    for i in range(3):
        rx(3000 * np.pi, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_of_both_signs(a: float, b: float):
    """2000 turns and four turns back, between two h: nothing is handed over for them."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rx(12566.370614359172, q[1])
    rx(-25.132741228718345, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_under_the_bound(a: float, b: float):
    """Two constants between two h, each 9e-13 past 4 pi and the two 1.8e-12 past 8 pi:
    CUDA-Q drops each for itself, and hands over nothing for them."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rx(12.566370614360073, q[1])
    rx(12.566370614360073, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_that_come_to_turns(a: float, b: float, c: float):
    """A rotation at a sum, then two constants that come to 4 pi and are no turns
    themselves, an h before each, and a rotation that meets the second: CUDA-Q hands
    over the first, the first constant, and the second summed with the last."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b + c, q[1])
    h(q[1])
    rx(6.0, q[1])
    h(q[1])
    rx(6.566370614359172, q[1])
    rx(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_before_ten_million(a: float, b: float):
    """``near_a_turn_after_two`` with an h and a constant at ten million after it, which
    CUDA-Q hands over by itself."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    h(q[1])
    rx(10000000.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_before_ten_million(a: float, b: float):
    """``near_a_turn_before_ten_million`` with 2 pi written in full."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.283185307179586, q[1])
    h(q[1])
    rx(10000000.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def dropped_before_near_turns(a: float, b: float):
    """A constant 9e-13 past 4 pi, which CUDA-Q drops, a z, then a rotation and a
    constant 1e-8 past 4 pi, which it hands over as one, at their sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614360073, q[1])
    z(q[1])
    rx(b, q[1])
    rx(12.566370624359173, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_after_a_million_and_a_pauli(a: float, b: float):
    """An rz at a million, an exp_pauli whose word ends on its qubit, and an rz at 4 pi
    after them: CUDA-Q hands over the first, the rz it makes of the exp_pauli, and
    nothing for the 4 pi."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rz(1000000.0, q[1])
    exp_pauli(b, q, "XZ")
    rz(12.566370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_constant_past_float64(a: float, b: float):
    """An rx at a constant float64 has no number for, before one that meets it: CUDA-Q
    hands the two over as one, at no number."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e308 * 10.0, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def no_number_after_a_pair(a: float, b: float):
    """A rotation and its adjoint at one angle, then an rx at a constant float64 has no
    number for."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx.adj(b, q[1])
    rx(1.0e308 * 10.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def no_number_before_a_pauli(a: float, b: float):
    """An rz at a constant float64 has no number for, before an exp_pauli whose word ends
    on its qubit."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rz(1.0e308 * 10.0, q[1])
    exp_pauli(b, q, "XZ")
    x.ctrl(q[0], q[1])


@cudaq.kernel
def under_the_bound(a: float, b: float):
    """An rx at a constant 9.98e-13 past 4 pi between two h, the only one of its gate on
    the qubit, beside an angle computed on the other: under the 1e-12 CUDA-Q drops a
    constant by, so it hands over nothing for it."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rx(12.56637061436017, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def past_the_bound(a: float, b: float):
    """``under_the_bound`` with the constant 2e-12 past 4 pi: past the bound, and handed
    over as it is written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rx(12.566370614361173, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_before_a_pauli(a: float, b: float, c: float):
    """``near_nothing_before_a_pauli`` without the constant."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rz(b, q[1])
    exp_pauli(c, q, "XZ")
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_tiny_constant_after_three(a: float, b: float, c: float):
    """A constant, two rotations and a constant of 2.5e-12, which CUDA-Q sums in with
    them; past an h a rotation; and past another 2 pi and a constant, which it hands
    over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(a, q[1])
    rx(b, q[1])
    rx(2.5e-12, q[1])
    h(q[1])
    rx(c, q[1])
    h(q[1])
    rx(6.283185307179586, q[1])
    rx(0.3, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_behind_a_large_angle(a: float, b: float):
    """``near_a_turn_after_two`` behind an rx at a billion times an argument and an h:
    CUDA-Q hands over that one for itself, and the three as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e9 * a, q[1])
    h(q[1])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_constant_beside_a_large_angle(a: float, b: float):
    """An rx at a billion times an argument, one at an argument and one at a constant of
    1e-8, which CUDA-Q hands over as one: at capture's probes float64 holds no 1e-8
    beside the first, and at a row where that argument is nothing it does."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e9 * a, q[1])
    rx(b, q[1])
    rx(1.0e-8, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_constant_that_is_a_rounding(a: float, b: float):
    """An rx at 0.1 and, past an h, one at what single precision rounds 0.1 by, beside
    two ry that CUDA-Q hands over as one: at fp32 the first arrives at the two's sum
    as float64 has it, and the second as it is written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    ry(b, q[0])
    rx(0.1, q[1])
    h(q[1])
    rx(1.4901161138336505e-09, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def constants_whose_sum_overflows(a: float, b: float):
    """Three rx at constants near float64's largest, an h between each two, beside two
    ry that CUDA-Q hands over as one: each is a number, and sums of them are none."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    ry(b, q[0])
    rx(1e+308, q[1])
    h(q[1])
    rx(-1.7e+308, q[1])
    h(q[1])
    rx(-1e+308, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_in_a_loop_before_one(a: float, b: float):
    """4 pi two thousand times over in a loop, then a rotation that meets them: CUDA-Q
    does not unroll the loop to sum them in, and hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(2000):
        rx(12.566370614359172, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_then_another(a: float, b: float, c: float):
    """A constant, four rotations and a constant 4.5e-12 past 2 pi, which CUDA-Q hands
    over as one; past an h, a rotation and 2 pi to eight digits, which it hands over as
    another."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(0.5 * b, q[1])
    rx(0.25 * b, q[1])
    rx(0.125 * b, q[1])
    rx(6.283185307184087, q[1])
    h(q[1])
    rx(c, q[1])
    rx(6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_then_two_more(a: float, b: float, c: float):
    """``near_a_turn_then_another`` with the rotation past the h alone, and past another
    h 200 turns and a constant, which CUDA-Q hands over as a third."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(0.5 * b, q[1])
    rx(0.25 * b, q[1])
    rx(0.125 * b, q[1])
    rx(6.283185307184087, q[1])
    h(q[1])
    rx(c, q[1])
    h(q[1])
    rx(1256.6370614359173, q[1])
    rx(6.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_and_5e9_after_a_million(a: float, b: float):
    """A constant at a million, a rotation and a constant 5e-9 past 2 pi: forty of
    float64's roundings at a million, and CUDA-Q hands the three over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(b, q[1])
    rx(6.283185312179587, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_after_two_that_cancel(a: float, b: float):
    """A constant at a million, one that takes all of it back but 13, two rotations and
    2 pi to eight digits: the five come to twenty, and are summed at a million."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(-999987.0, q[1])
    rx(0.7 * b, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def barely_past_a_turn_after_two_that_cancel(a: float, b: float):
    """A constant at a million, one that takes all of it back but 13, a rotation and a
    constant 1e-10 past 2 pi: less than float64 rounds the sum of the constants by,
    which is summed at a million whatever the rotation's angle."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(-999987.0, q[1])
    rx(b, q[1])
    rx(6.283185307279586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_rounding_past_a_turn_after_two_that_cancel(a: float, b: float):
    """A constant at a million, one that takes all of it back but 13, and one of 0.3,
    beside two ry that CUDA-Q hands over as one: it hands the three over as one, 4.7e-11
    past 13.3 by float64's rounding at a million. Past an h, a constant as far past
    2 pi, which it hands over for itself: the three with it and a turn less are the
    first angle to the last bit, and the three alone are it to that rounding."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    ry(b, q[0])
    rx(1000000.0, q[1])
    rx(-999987.0, q[1])
    rx(0.3, q[1])
    h(q[1])
    rx(6.283185307226152, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def barely_past_turns_twice(a: float, b: float):
    """A constant 5e-10 past 4 pi, a rotation and a constant 5e-10 past 2 pi: neither is
    one CUDA-Q drops, by five hundred times its bound, and it hands the three over as
    one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614859173, q[1])
    rx(b, q[1])
    rx(6.283185307679586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def barely_past_turns_once(a: float, b: float):
    """``barely_past_turns_twice`` with the 2 pi written in full."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614859173, q[1])
    rx(b, q[1])
    rx(6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_kinds_of_near_turns(a: float, b: float, c: float):
    """A constant, a rotation and a constant 7e-7 short of 2 pi; past an h, one 1.2e-6
    past 2 pi, a rotation and a constant. The first is a turn to the bar the angles
    are lined up by, the second is not, and the two together are two turns to it."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.283184607179586, q[1])
    h(q[1])
    rx(6.283186507179586, q[1])
    rx(c, q[1])
    rx(7.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_small_constant_then_turns(a: float, b: float):
    """A constant, a rotation, a constant of 5e-6, which is no turns to the bar the
    angles are lined up by, and 4 pi, which CUDA-Q drops."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(9.0, q[1])
    rx(b, q[1])
    rx(5.0e-6, q[1])
    rx(12.566370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def dropped_before_one_and_a_turn_as_near(a: float, b: float):
    """A constant 9e-13 past 4 pi, which CUDA-Q drops, a z, a rotation, an h, and a
    constant 9e-13 short of 2 pi, which it hands over: the rotation alone is 9e-13
    from the run that takes the first in, and nothing from the run that takes both."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614360073, q[1])
    z(q[1])
    rx(b, q[1])
    h(q[1])
    rx(6.283185307178686, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_past_an_h_before_two(a: float, b: float, c: float):
    """A constant and a rotation; past an h, 2 pi to eight digits, a rotation and a
    constant larger than a turn. The first two with the 2 pi are the first angle
    handed over to the bar the angles are lined up by, and the last two with a turn
    are then the second."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    h(q[1])
    rx(6.2831853, q[1])
    rx(c, q[1])
    rx(7.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_near_turns_after_a_million(a: float, b: float):
    """A constant at a million, a rotation, a constant 9e-7 past 2 pi and one 9e-7 short
    of 4 pi back: each is turns to the bar the angles are lined up by, and the two
    together are not."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.3371, q[1])
    rx(0.7761 * b, q[1])
    rx(6.283186207179586, q[1])
    rx(-12.566369714359173, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_in_a_loop_then_near_turns(a: float, b: float):
    """``turns_in_a_loop_before_one`` with a constant 1e-8 past 4 pi after the rotation:
    CUDA-Q hands over nothing for the loop, and the rotation and the constant as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(2000):
        rx(12.566370614359172, q[1])
    rx(b, q[1])
    rx(12.566370624359173, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_nothing_after_a_hundred_million(a: float, b: float):
    """A constant at a hundred million, a rotation and a constant of 5e-8, three of
    float64's steps at that size: CUDA-Q hands the three over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(100000000.0, q[1])
    rx(b, q[1])
    rx(5.0e-8, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def halves_that_cancel_after_thirty(a: float, b: float):
    """Thirty rotations in a loop, then pi written to twelve digits and minus pi to
    fifteen: constants that are no turns each and come to 2e-13 together. CUDA-Q hands
    the thirty-two over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(30):
        rx(b, q[1])
    rx(3.14159265359, q[1])
    rx(-3.14159265358979, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def halves_that_cancel_after_a_thousand_times(a: float, b: float):
    """``halves_that_cancel_after_thirty`` with an rx at a thousand times an argument
    and one rotation in the loop's place."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000.0 * a, q[1])
    rx(b, q[1])
    rx(3.14159265359, q[1])
    rx(-3.14159265358979, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def pairs_in_a_loop_before_one(a: float, b: float):
    """Two constants that come to 4 pi, two thousand times over in a loop, then a
    rotation: no constant is turns for itself, CUDA-Q does not unroll the loop to sum
    them in, and hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(2000):
        rx(3.0, q[1])
        rx(9.566370614359172, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_z(a: float, b: float):
    """A constant at ten million and it back, a z, and a rotation: CUDA-Q hands over
    nothing for the two, which no rotation meets, and the rotation as it is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    z(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_one(a: float, b: float):
    """``cancelled_before_a_z`` without the z: the rotation meets the two, and CUDA-Q
    hands the three over as one, at a sum that float64 rounds at ten million."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_behind_a_huge_constant(a: float, b: float):
    """A constant, a rotation and a constant 1e-7 past 2 pi, behind an rx at a constant
    of 2e11 and an h: float64 holds the sums from where the gate's angles start to 3e-5."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(200000000000.0, q[1])
    h(q[1])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(6.2831854071795865, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_nothing_between_two_at_a_million(a: float, b: float):
    """A constant, a rotation, a constant 1.2e-9 past a million and a million back:
    CUDA-Q hands the four over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(b, q[1])
    rx(1000000.0000000012, q[1])
    rx(-1000000.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def three_kinds_of_constants(a: float, b: float):
    """A constant, a rotation, a constant of 2e-5 and one 7e-7 short of 2 pi; past an h,
    one 1.2e-6 past 2 pi and a constant."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(19.0, q[1])
    rx(b, q[1])
    rx(2.0e-5, q[1])
    rx(6.283184607179586, q[1])
    h(q[1])
    rx(6.283186507179586, q[1])
    rx(7.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_tiny_constant_after_three_constants(a: float, b: float):
    """Three constants that are no turns, a rotation and a constant of 2.5e-12: CUDA-Q
    hands the five over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0, q[1])
    rx(2.0, q[1])
    rx(4.0, q[1])
    rx(b, q[1])
    rx(2.5e-12, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_between_two_at_a_million(a: float, b: float, c: float):
    """A constant at a million, all of it back but 13, a rotation and a constant 5e-10
    past 2 pi, which CUDA-Q hands over as one; past an h, a rotation and a constant at
    a million, which it hands over as another. To float64's rounding at a million the
    first three with a turn are the first angle, and the constant with the last two
    the second."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(-999987.0, q[1])
    rx(b, q[1])
    rx(6.283185307679586, q[1])
    h(q[1])
    rx(c, q[1])
    rx(1000000.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def three_whole_together(a: float, b: float):
    """A rotation and, past an h, three constants that are no turns each and that
    CUDA-Q's own sum in float64 makes 2230 turns of 4 pi, to 4e-13: it hands over the
    rotation, and nothing for the three. Summed with no rounding they miss the turns
    by 3.2e-12."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    h(q[1])
    rx(9445.418874602094, q[1])
    rx(9360.734798103396, q[1])
    rx(9216.852797315461, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_constant_between_two_large_angles(a: float, b: float, c: float):
    """An rx at a billion times an argument and one at an argument; past an h, a
    constant of 2e-12 and an rx at a billion times another argument. CUDA-Q hands over
    two angles, and float64 holds no 2e-12 beside either as large as they are at
    capture's probes."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e9 * a, q[1])
    rx(b, q[1])
    h(q[1])
    rx(2.0e-12, q[1])
    rx(1.0e9 * c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def near_a_turn_after_a_pair_then_another(a: float, b: float, c: float):
    """A constant, a rotation and its adjoint at a hundred times an argument, a rotation
    and 2 pi to eight digits, which CUDA-Q hands over as one, at a sum that takes the
    pair in and that float64 rounds at the pair's size; past an h, a rotation and a
    constant larger than a turn, which it hands over as another."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(100.0 * c, q[1])
    rx.adj(100.0 * c, q[1])
    rx(b, q[1])
    rx(6.2831853, q[1])
    h(q[1])
    rx(a, q[1])
    rx(7.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def barely_past_a_turn_after_a_pair_then_another(a: float, b: float, c: float):
    """``near_a_turn_after_a_pair_then_another`` with the constant 2e-11 past 2 pi, some
    hundreds of float64's steps at such a sum and some tens of what a run is told by,
    and the rotation past the h at a hundred times an argument too."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(7.0, q[1])
    rx(100.0 * c, q[1])
    rx.adj(100.0 * c, q[1])
    rx(b, q[1])
    rx(6.283185307199586, q[1])
    h(q[1])
    rx(100.0 * a, q[1])
    rx(7.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def dropped_nothing_before_a_z(a: float, b: float):
    """A constant of 5e-13, which CUDA-Q drops, a z, and a rotation, which it hands over
    as it is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(5.0e-13, q[1])
    z(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


def _handed_over(kernel, row: list) -> list:
    """The rotations CUDA-Q hands the simulator for ``kernel`` at one row of its arguments,
    each as its name, its qubits and its angle. Asked on a cuqml target."""
    # Fixed in place: a list argument is taken too, as ``_gates_on`` takes it; a row of
    # numbers is read as it was.
    surface = cuqml._torch
    widths = tuple(len(arg) if isinstance(arg, list) else 1 for arg in row)
    flat = [v for arg in row for v in (arg if isinstance(arg, list) else [arg])]
    captured = surface._capture(kernel, flat, surface._kinds(kernel), widths)
    return [(gate[0], tuple(gate[2]), gate[3][0]) for kind, payload in captured["ops"]
            if kind == "gates" for gate in payload if gate[3]]


def _held_to_cudaq(label, kernel, columns, bars) -> bool:
    """``kernel`` at fresh builds on both targets, at each precision of ``bars``: every
    amplitude and the value of every row against CUDA-Q's on qpp-cpu, inside the
    precision's bar. A refusal is a failure, in the refusal's words. Leaves cuqml
    selected."""
    rows = list(zip(*(column.tolist() for column in columns)))
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, *row),
                                                   dtype=complex) for row in rows]))
        n = want.shape[1].bit_length() - 1
        basis = ["".join(str(k >> i & 1) for i in range(n)) for k in range(2 ** n)]
        h = H2 if n > 1 else H1
        value = torch.tensor([cudaq.observe(kernel, h, *row).expectation()
                              for row in rows], dtype=torch.float64)
        for target in ("cuqml", "cuqml-tensornet"):
            for precision, dtype, bar in bars:
                name = f"{label}, {target}" + ", fp64" * (precision == "fp64")
                cudaq.set_target(target, option=precision)
                args = [column.to(dtype).cuda() for column in columns]
                worst, said = torch.zeros(len(rows), dtype=torch.float64), []
                for _ in range(BUILDS):
                    fresh = cudaq.kernel(kernel.kernelFunction)
                    try:
                        got = cuqml.get_state_batch(fresh, *args).amplitudes(basis)
                        ds = (got.cpu().to(torch.complex128) - want).abs().amax(dim=1)
                        dv = (cuqml.observe_batch(fresh, h, *args).double().cpu()
                              - value).abs()
                        worst = torch.maximum(worst, torch.maximum(ds, dv))
                    except Exception as e:  # noqa: BLE001
                        said.append(" ".join(str(e).split())[:110])
                ok &= _report(name, bool((worst < bar).all()) and not said,
                              f"{BUILDS - len(said)} of {BUILDS} builds answered; max "
                              f"|cuqml - CUDA-Q|, state and value, = {worst.max():.1e}"
                              + "".join(f"; {words}" for words in said[:1]))
    finally:
        cudaq.set_target("cuqml")
    return ok


def _refused_everywhere(label, kernel, columns, needles, call=None, builds=BUILDS,
                        answered=True) -> bool:
    """``kernel`` at ``builds`` fresh builds on both targets, at fp32 and at fp64: refused
    at every one by name -- a ValueError in cuqml's words, naming the kernel -- in words
    that hold every one of ``needles``. ``call`` makes the batched call of a fresh build on
    ``columns``; by default its value of H2, or of H1 on one qubit. Beside it, where
    ``answered``, the premise that CUDA-Q answers the kernel: a number for every row of
    ``columns``, on qpp-cpu. Leaves cuqml selected."""
    rows = list(zip(*(column.tolist() for column in columns)))
    named = f"ValueError: cuqml: in kernel '{kernel.name}'"
    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        h = H2 if len(np.array(cudaq.get_state(kernel, *rows[0]))) > 2 else H1
        if answered:
            values = [cudaq.observe(kernel, h, *row).expectation() for row in rows]
            ok &= _report(f"{label}: premise", all(map(math.isfinite, values)),
                          "cudaq.observe answers every row: "
                          + ", ".join(f"{value:.4f}" for value in values))

        def observed(fresh, args):
            cuqml.observe_batch(fresh, h, *args)

        for target, (precision, dtype) in itertools.product(
                ("cuqml", "cuqml-tensornet"), (("fp32", torch.float32), ("fp64", torch.float64))):
            cudaq.set_target(target, option=precision)
            args = [column.to(dtype).cuda() for column in columns]
            said = []
            for _ in range(builds):
                try:
                    (call or observed)(cudaq.kernel(kernel.kernelFunction), args)
                    said.append("was accepted")
                except Exception as e:  # noqa: BLE001
                    said.append(f"{type(e).__name__}: " + " ".join(str(e).split()))
            other = [msg for msg in said
                     if not (msg.startswith(named) and all(n in msg for n in needles))]
            ok &= _report(f"{label}: refused, {target}" + ", fp64" * (precision == "fp64"),
                          not other, f"{builds - len(other)} of {builds} builds; "
                          f"{(other or said)[0][:70]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def _built_as_handed(label, kernel, columns) -> bool:
    """The angles cuqml builds for ``kernel`` at fp64, at fresh builds, against the ones
    CUDA-Q hands over at each row: the same float64, every one. Leaves cuqml selected."""
    surface = cuqml._torch
    rows = list(zip(*(column.tolist() for column in columns)))
    args = tuple(column.cuda() for column in columns)
    differ, worst, said = 0, 0.0, []
    try:
        cudaq.set_target("cuqml", option="fp64")
        want = [[angle for name, qubits, angle in _handed_over(kernel, list(row))]
                for row in rows]
        for _ in range(BUILDS):
            fresh = cudaq.kernel(kernel.kernelFunction)
            try:
                cuqml.observe_batch(fresh, H2, *args)
                program = next(p for key, p in surface._PROGRAMS.items() if key[0] is fresh)
                built = surface._angles(program, surface._flatten(fresh, args, "verify")[0])
                for mine, theirs in zip(built.double().cpu().tolist(), want):
                    apart = [abs(x - y) for x, y in zip(mine, theirs) if x != y]
                    differ += len(apart) + abs(len(mine) - len(theirs))
                    worst = max([worst] + apart)
            except Exception as e:  # noqa: BLE001
                said.append(" ".join(str(e).split())[:110])
    finally:
        cudaq.set_target("cuqml")
    return _report(f"{label}: built as handed over", not differ and not said,
                   f"{BUILDS - len(said)} of {BUILDS} builds answered; {differ} of the "
                   f"angles built differ from CUDA-Q's, by {worst:.1e} at most"
                   + "".join(f"; {words}" for words in said[:1]))


@cudaq.kernel
def pairs_in_a_loop_then_a_half(a: float, b: float):
    """``pairs_in_a_loop_before_one`` with a constant of a half between the loop and the
    rotation: CUDA-Q hands over the rotation at its sum with the half."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(2000):
        rx(3.0, q[1])
        rx(9.566370614359172, q[1])
    rx(0.5, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def halves_that_cancel_before_a_z(a: float, b: float):
    """Pi written to twelve digits and minus pi to fifteen, 2e-13 together, which
    CUDA-Q drops; then a z, a constant and a rotation, which it hands over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(3.14159265359, q[1])
    rx(-3.14159265358979, q[1])
    z(q[1])
    rx(0.3, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_z_and_two(a: float, b: float):
    """``cancelled_before_a_z`` with a constant before the rotation: CUDA-Q hands the
    two over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    z(q[1])
    rx(0.1, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_with_less_than_a_rounding(a: float, b: float):
    """Ten million, it back, and 1e-10, which float64 does not hold beside ten million:
    CUDA-Q's sum of the three, made from the last, is nothing, and it hands over the
    rotation past the z alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    rx(1.0e-10, q[1])
    z(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def threes_that_come_to_turns_twice(a: float, b: float):
    """Three r1 at constants under a million that CUDA-Q's sum in float64 makes whole
    turns, an x after them, the same three and an h, and a rotation: CUDA-Q drops each
    three for itself, and summed as six they are no turns as near."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    r1(900000.4535239246, q[1])
    r1(-685053.2095902666, q[1])
    r1(0.525424955698756, q[1])
    x(q[1])
    r1(900000.4535239246, q[1])
    r1(-685053.2095902666, q[1])
    r1(0.525424955698756, q[1])
    h(q[1])
    r1(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_z_and_a_large_one(a: float, b: float):
    """``cancelled_before_a_z`` with the rotation at forty million times an argument,
    beside which float64 holds ten million and it back as nothing where capture
    probes: CUDA-Q hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    z(q[1])
    rx(40000000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_large_one(a: float, b: float):
    """``cancelled_before_a_z_and_a_large_one`` without the z: CUDA-Q sums the two in."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    rx(40000000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_it_drops_after_one(a: float, b: float):
    """A rotation and two constants after it, each of which CUDA-Q drops and which
    together are past what it drops one by: it hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(-9.0e-13, q[1])
    rx(-9.0e-13, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nothing_in_three_before_ten_million_times(a: float, b: float):
    """Three constants that come to nothing and a rotation at ten million times an
    argument, where float64 rounds each constant summed in: CUDA-Q sums the four."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(0.1, q[1])
    rx(0.2, q[1])
    rx(-0.3, q[1])
    rx(1.0e7 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nothing_in_three_and_a_z_before_ten_million_times(a: float, b: float):
    """``nothing_in_three_before_ten_million_times`` with a z before the rotation:
    CUDA-Q hands over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(0.1, q[1])
    rx(0.2, q[1])
    rx(-0.3, q[1])
    z(q[1])
    rx(1.0e7 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_tenth_after_ten_million_times(a: float, b: float):
    """An rx at ten million times an argument, a rotation, thirty million and it back
    and a tenth: CUDA-Q sums the five from the last, and float64 rounds the tenth
    beside thirty million."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e7 * a, q[1])
    rx(b, q[1])
    rx(30000000.0, q[1])
    rx(-30000000.0, q[1])
    rx(0.1, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def halves_sixteen_times_after_ten_million(a: float, b: float):
    """An rx at ten million times an argument, a rotation, and sixteen times pi to
    thirteen digits and minus pi, 1.9e-12 the two: CUDA-Q hands the 34 over as one,
    3e-11 past the first two's sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e7 * a, q[1])
    rx(b, q[1])
    for i in range(16):
        rx(3.1415926535917, q[1])
        rx(-3.141592653589793, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nearly_cancelled_sixteen_times_after_a_large_one(a: float, b: float):
    """An rx at a hundred million times an argument and sixteen times one and minus one
    but 1.9e-12: CUDA-Q hands the 33 over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e8 * b, q[1])
    for i in range(16):
        rx(1.0, q[1])
        rx(-0.9999999999981, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_row_and_one_it_drops_after_a_pair_and_one(a: float, b: float, c: float):
    """A rotation and its adjoint at a thousand times an argument, a rotation, one and
    all of it back but 9e-13, and a constant of -6e-13: CUDA-Q hands over nothing for
    the last and the first five as one, at a sum that takes the pair in."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000.0 * c, q[1])
    rx.adj(1000.0 * c, q[1])
    rx(b, q[1])
    rx(1.0, q[1])
    rx(-0.9999999999991, q[1])
    rx(-6.0e-13, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_and_a_little_that_are_turns_together(a: float, b: float):
    """A constant 9e-13 short of 4 pi and one of 1.5e-12, 6e-13 past 4 pi together, a z,
    and a rotation: CUDA-Q hands over nothing for the two, and the rotation as it is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614358272, q[1])
    rx(1.5e-12, q[1])
    z(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_and_a_little_before_a_z_and_a_pair(a: float, b: float, c: float):
    """``a_turn_and_a_little_that_are_turns_together`` with a rotation and its adjoint at
    one angle before the rotation: CUDA-Q hands over nothing for the two constants and
    the last three as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614358272, q[1])
    rx(1.5e-12, q[1])
    z(q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_round_a_pair_then_half_a_turn_past_a_z(a: float, b: float):
    """4 pi, a rotation and its adjoint at one angle, 4 pi again, a z, and minus 2 pi:
    CUDA-Q hands over nothing for the first four, and the last as it is written."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614359172, q[1])
    rx(b, q[1])
    rx.adj(b, q[1])
    rx(12.566370614359172, q[1])
    z(q[1])
    rx(-6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_it_keeps_and_one_it_drops_before_a_pair(a: float, b: float):
    """A constant 1.5e-12 past 4 pi, one 9e-13 short of 4 pi, and a rotation and its
    adjoint at one angle: CUDA-Q hands over the first constant alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614360672, q[1])
    rx(12.566370614358272, q[1])
    rx(b, q[1])
    rx.adj(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_it_drops_between_one_and_a_pair(a: float, b: float, c: float):
    """A rotation, constants of 9e-13 and 6e-13, and a rotation and its adjoint at one
    angle: CUDA-Q hands over the first rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(9.0e-13, q[1])
    rx(6.0e-13, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_half_and_a_large_one(a: float, b: float):
    """``cancelled_before_a_large_one`` with a constant of a half before the rotation:
    CUDA-Q sums the four."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    rx(0.5, q[1])
    rx(40000000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_before_and_after_one(a: float, b: float):
    """4 pi, a rotation and 4 pi again: CUDA-Q hands over one rx, at the rotation's angle
    and 4 pi."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614359172, q[1])
    rx(b, q[1])
    rx(12.566370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_a_tenth_after_a_billion_times(a: float, b: float):
    """An rx at a billion times an argument, thirty million and it back and a tenth:
    CUDA-Q sums the four from the last, and float64 rounds the tenth beside thirty
    million."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e9 * b, q[1])
    rx(30000000.0, q[1])
    rx(-30000000.0, q[1])
    rx(0.1, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_it_drops_between_a_million_and_a_billion_times(a: float, b: float):
    """A constant at minus a million, one of 5e-13 and an rx at a billion times an
    argument: CUDA-Q hands the three over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(-1000000.0, q[1])
    rx(5.0e-13, q[1])
    rx(1.0e9 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_million_then_one_then_thirty_million_and_back(a: float, b: float):
    """A constant at minus a million, a rotation, thirty million and it back and one:
    CUDA-Q hands the five over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(-1000000.0, q[1])
    rx(b, q[1])
    rx(30000000.0, q[1])
    rx(-30000000.0, q[1])
    rx(1.0, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_half_and_nothing_in_three_before_ten_million_times(a: float, b: float):
    """``nothing_in_three_before_ten_million_times`` with a constant of a half before the
    three: CUDA-Q sums the five."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(0.5, q[1])
    rx(0.1, q[1])
    rx(0.2, q[1])
    rx(-0.3, q[1])
    rx(1.0e7 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def dropped_nothing_before_a_z_and_eighty_thousand_times(a: float, b: float):
    """``dropped_nothing_before_a_z`` with the rotation at eighty thousand times an
    argument: CUDA-Q hands over the rotation as it is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(5.0e-13, q[1])
    z(q[1])
    rx(80000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def cancelled_before_five_million_times(a: float, b: float):
    """``cancelled_before_a_large_one`` with the rotation at five million times an
    argument: CUDA-Q sums the two in."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(10000000.0, q[1])
    rx(-10000000.0, q[1])
    rx(5000000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_before_a_z_then_one_and_half_a_turn(a: float, b: float):
    """4 pi, a z, a rotation and 2 pi: CUDA-Q hands over nothing for the 4 pi, and the
    last two as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614359172, q[1])
    z(q[1])
    rx(b, q[1])
    rx(6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_million_before_a_pair_at_ten_million_times(a: float, b: float, c: float):
    """A constant at a million, a rotation and its adjoint at ten million times an
    argument, and a rotation: CUDA-Q hands the four over as one, at a sum that takes the
    pair in and that float64 rounds at the pair's size."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000000.0, q[1])
    rx(1.0e7 * c, q[1])
    rx.adj(1.0e7 * c, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_billionth_and_back_before_a_z(a: float, b: float):
    """A constant of a billionth and it back, a z, and a rotation: CUDA-Q hands over
    nothing for the two, and the rotation as it is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e-9, q[1])
    rx(-1.0e-9, q[1])
    z(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_it_drops_each_side_of_one_before_a_pair(a: float, b: float, c: float):
    """A constant of 4e-13, a rotation, a constant of 6e-13, and a rotation and its
    adjoint at one angle: CUDA-Q hands over one rx, at the first two's sum."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(4.0e-13, q[1])
    rx(b, q[1])
    rx(6.0e-13, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_tiny_constant_after_ten_million_times_then_a_thousand_times(a: float, b: float):
    """An rx at ten million times an argument and a constant of 4e-12, which CUDA-Q hands
    over as one; past a z, an rx at a thousand times another, which it hands over as it
    is."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e7 * a, q[1])
    rx(4.0e-12, q[1])
    z(q[1])
    rx(1000.0 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_before_and_after_ten_million_times(a: float, b: float):
    """A rotation, 4 pi, an rx at ten million times an argument and 4 pi again: CUDA-Q
    hands over one rx, at the two rotations' sum and 4 pi."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(a, q[1])
    rx(12.566370614359172, q[1])
    rx(1.0e7 * b, q[1])
    rx(12.566370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_in_two_before_a_z_and_after_a_billion_times(a: float, b: float):
    """A tenth and 4 pi less a tenth, a z, an rx at a billion times an argument, and the
    two constants again: CUDA-Q hands over nothing for the first two, and the last three
    as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(0.1, q[1])
    rx(12.466370614359172, q[1])
    z(q[1])
    rx(1.0e9 * b, q[1])
    rx(0.1, q[1])
    rx(12.466370614359172, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_turn_before_one_and_a_turn_as_near_after(a: float, b: float):
    """4 pi, a rotation, and a constant 6e-13 past 4 pi: CUDA-Q hands over nothing for the
    last, and the first two as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(12.566370614359172, q[1])
    rx(b, q[1])
    rx(12.566370614359773, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_it_drops_after_a_pair_and_one(a: float, b: float, c: float):
    """``two_it_drops_after_one`` behind a rotation and its adjoint at a thousand times
    an argument: CUDA-Q hands over nothing for the two constants and the first three as
    one, at a sum that takes the pair in."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1000.0 * c, q[1])
    rx.adj(1000.0 * c, q[1])
    rx(b, q[1])
    rx(-9.0e-13, q[1])
    rx(-9.0e-13, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_tiny_constant_after_a_pair_then_a_thousand_and_back(a: float, b: float, c: float):
    """A rotation and its adjoint at ten million times an argument and a constant of
    1.5e-12, which CUDA-Q hands over as one, at nothing; past a z, a thousand and it
    back and a rotation, which it hands over as another."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e7 * c, q[1])
    rx.adj(1.0e7 * c, q[1])
    rx(1.5e-12, q[1])
    z(q[1])
    rx(1000.0, q[1])
    rx(-1000.0, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


def check_constants_that_come_to_turns() -> bool:
    """Constant rotations in a kernel whose angles are lined up. One, or a row of as many
    as sixteen standing together, that comes to whole turns of its gate -- 4 pi about X, Y
    or Z, 2 pi of r1, to within 1e-12, summed as CUDA-Q sums them, from the last to the
    first -- or to nothing, is refused by name at every build, on both targets, at fp32 and
    fp64; every other constant is summed into its run where it stands, and answered.

    CUDA-Q hands over nothing for such constants where no rotation of their gate meets them
    after them, and sums them in where one does. The premises are its own: the angles it
    hands over for each kernel, the constant dropped or summed in, and what it keeps -- an
    rx 2e-12 past 4 pi, 2 pi about an axis. Two probes need not tell which it did, and at
    large angles its float64 rounding of a sum with such constants in it is past fp64's bar
    from the sum without them: kernels found answered wrong for that are among the
    kernels here, ``triples_that_cancel_in_a_loop_before_one`` and
    ``twenty_two_that_cancel_before_one``. A number the kernel captured from Python is a
    constant in its IR: a bias of nothing captured beside two rotations that cross is
    refused, as sampled and on a TorchLayer, though CUDA-Q keeps it.

    Constants that come to no whole turn are summed in where they stand, with the rotations
    they stand together with, as CUDA-Q sums them: 2 pi to eight digits, or written in full,
    or 2000 turns and 1e-8 more, after a rotation and a constant larger than a turn, or a
    million; 1e-7 after a rotation and 5e-8 before an exp_pauli; constants beside angles at
    1e9 and behind one at 2e11; two that come to 4 pi only with a rotation between; sixteen
    pairs that miss nothing by 1.9e-12 after an angle at ten million; and more. The premises
    say which a reading that stopped short of such a constant would answer past fp64's bar.
    Each is held to CUDA-Q at ``BUILDS`` fresh builds a target and precision -- fp32 where
    single precision holds the angles -- and its angles as built are the ones handed over,
    float for float. A constant float64 has no number for is refused by name.
    """
    a = torch.tensor([0.3, 1.1, 0.7, 2.0], dtype=torch.float64)
    b = torch.tensor([0.9, 2.3, 1.7, 0.4], dtype=torch.float64)
    c = torch.tensor([2.2, -1.2, 0.8, -2.6], dtype=torch.float64)
    small = torch.tensor([0.0, 1.0e-9, 0.3, 1.1], dtype=torch.float64)
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    fp64 = both[1:]  # a constant in the thousands is past what fp32 holds to its bar
    rows = list(zip(a.tolist(), b.tolist()))
    wide = list(zip(a.tolist(), b.tolist(), c.tolist()))
    turns = ("constant rotation", "as CUDA-Q sums them, to within 1e-12")

    def states(kernel, rows) -> torch.Tensor:
        return torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, *row),
                                                   dtype=complex) for row in rows]))

    def handed(kernel, row, gate="rx") -> list:
        return [angle for name, qubits, angle in _handed_over(kernel, list(row))
                if name == gate]

    def summed(*angles) -> float:
        total = 0.0
        for angle in reversed(angles):
            total += angle
        return total

    def own(kernel) -> tuple:
        """The rows' columns, as many as ``kernel`` takes."""
        return (a, b, c)[:len(kernel.kernelFunction.__annotations__)]

    ok = True
    try:
        in_full, without = "with the turns written in full", "without the constants"
        for label, kernel, other, which, bars in (
                ("2 pi to eight digits after two", near_a_turn_after_two,
                 a_turn_after_two, in_full, both),
                ("2 pi and 5e-10 after two", nearer_a_turn_after_two,
                 a_turn_after_two, in_full, both),
                ("2000 turns and 1e-8 after two", near_turns_after_two,
                 turns_after_two, in_full, fp64),
                ("1e-7 after a rotation", near_nothing_after_one,
                 one_alone, without, both),
                ("2 pi to eight digits before ten million", near_a_turn_before_ten_million,
                 a_turn_before_ten_million, in_full, fp64),
                ("2 pi to eight digits after a million", near_a_turn_after_a_million,
                 a_turn_after_a_million, in_full, fp64),
                ("2 pi and 5e-10 after 4 pi and 5e-10 and a rotation",
                 barely_past_turns_twice, barely_past_turns_once, in_full, both)):
            cudaq.set_target("qpp-cpu")
            apart = (states(kernel, rows) - states(other, rows)).abs().max().item()
            ok &= _report(f"{label}: premise", 1e-10 < apart < 1e-6,
                          f"cudaq.get_state is {apart:.1e} from the kernel {which}")
            ok &= _held_to_cudaq(label, kernel, (a, b), bars)
            ok &= _built_as_handed(label, kernel, (a, b))
        cudaq.set_target("qpp-cpu")
        apart = (states(near_nothing_before_a_pauli, wide)
                 - states(one_before_a_pauli, wide)).abs().max().item()
        ok &= _report("5e-8 before an exp_pauli: premise", 1e-10 < apart < 1e-6,
                      f"cudaq.get_state is {apart:.1e} from the kernel {without}")
        ok &= _held_to_cudaq("5e-8 before an exp_pauli", near_nothing_before_a_pauli,
                             (a, b, c), both)

        cudaq.set_target("cuqml", option="fp64")
        seen = [handed(kernel, rows[0]) for kernel in (under_the_bound, past_the_bound)]
        ok &= _report("a constant under CUDA-Q's bound, and past it: premise",
                      seen == [[], [12.566370614361173]],
                      f"CUDA-Q hands over rx at {seen[0]} for the one and at "
                      f"{seen[1]} for the other")
        for label, kernel, row, want in (
                ("one it drops before one 1e-8 past 4 pi", dropped_before_near_turns,
                 rows[0], [rows[0][1] + 12.566370624359173]),
                ("one it drops, a rotation, and a turn as near past an h",
                 dropped_before_one_and_a_turn_as_near, rows[0],
                 [rows[0][1], 6.283185307178686]),
                ("2.5e-12 after three, then two more runs", a_tiny_constant_after_three,
                 wide[0], [8.2000000000025, 2.2, 6.583185307179586]),
                ("2 pi and 4.5e-12 after five, then another", near_a_turn_then_another,
                 wide[0], [14.970685307184088, 8.4831853]),
                ("a rounding past 2 pi, after a million and nearly all of it back",
                 a_rounding_past_a_turn_after_two_that_cancel, rows[0],
                 [13.300000000046566, 6.283185307226152]),
                ("2000 turns in a loop before a rotation", turns_in_a_loop_before_one,
                 rows[0], [rows[0][1]]),
                ("2000 turns in a loop, a rotation and 4 pi and 1e-8",
                 turns_in_a_loop_then_near_turns, rows[0],
                 [rows[0][1] + 12.566370624359173]),
                ("two that come to 4 pi, 2000 times in a loop, before a rotation",
                 pairs_in_a_loop_before_one, rows[0], [rows[0][1]]),
                ("ten million and it back, a z, a rotation", cancelled_before_a_z,
                 rows[0], [rows[0][1]]),
                ("5e-13 that it drops, a z, a rotation", dropped_nothing_before_a_z,
                 rows[0], [rows[0][1]]),
                ("three that are whole turns together, past an h", three_whole_together,
                 rows[0], [rows[0][1]]),
                ("5e-8 after a hundred million and a rotation",
                 near_nothing_after_a_hundred_million, rows[0],
                 [(5.0e-8 + rows[0][1]) + 100000000.0]),
                ("two that come to 4 pi, each handed over", two_that_come_to_turns,
                 wide[0], [0.9 + 2.2, 6.0, 6.566370614359172 + 2.2]),
                ("two that come to 4 pi, 2000 times in a loop, a half and a rotation",
                 pairs_in_a_loop_then_a_half, rows[0], [rows[0][1] + 0.5]),
                ("a rotation and two after it that it drops, past its bound together",
                 two_it_drops_after_one, rows[0], [rows[0][1]]),
                ("pi to twelve digits and to fifteen back, a z, a constant and a rotation",
                 halves_that_cancel_before_a_z, rows[0], [rows[0][1] + 0.3]),
                ("ten million and it back, a z, a constant and a rotation",
                 cancelled_before_a_z_and_two, rows[0], [rows[0][1] + 0.1]),
                ("ten million, it back and 1e-10, a z, a rotation",
                 cancelled_with_less_than_a_rounding, rows[0], [rows[0][1]]),
                ("ten million and it back, a z, forty million times an argument",
                 cancelled_before_a_z_and_a_large_one, rows[0], [40000000.0 * rows[0][1]]),
                ("ten million and it back before forty million times an argument",
                 cancelled_before_a_large_one, rows[0],
                 [summed(10000000.0, -10000000.0, 40000000.0 * rows[0][1])]),
                ("three that come to nothing before ten million times an argument",
                 nothing_in_three_before_ten_million_times, rows[0],
                 [summed(0.1, 0.2, -0.3, 1.0e7 * rows[0][1])]),
                ("three that come to nothing, a z, ten million times an argument",
                 nothing_in_three_and_a_z_before_ten_million_times, rows[0],
                 [1.0e7 * rows[0][1]]),
                ("thirty million, it back and a tenth after ten million times one",
                 cancelled_before_a_tenth_after_ten_million_times, rows[0],
                 [summed(1.0e7 * rows[0][0], rows[0][1], 30000000.0, -30000000.0, 0.1)]),
                ("pi to thirteen digits and pi back, sixteen times after ten million times one",
                 halves_sixteen_times_after_ten_million, (0.0, rows[0][1]),
                 [summed(0.0, rows[0][1], *[3.1415926535917, -3.141592653589793] * 16)]),
                ("one and nearly one back, sixteen times after a hundred million times one",
                 nearly_cancelled_sixteen_times_after_a_large_one, (rows[0][0], 0.0),
                 [summed(0.0, *[1.0, -0.9999999999981] * 16)]),
                ("a pair, a rotation, one and nearly one back, and one it drops",
                 a_row_and_one_it_drops_after_a_pair_and_one, wide[0],
                 [summed(1000.0 * wide[0][2], -(1000.0 * wide[0][2]), wide[0][1], 1.0,
                         -0.9999999999991)]),
                ("a turn and a little that are turns together, a z, a rotation",
                 a_turn_and_a_little_that_are_turns_together, rows[0], [rows[0][1]]),
                ("a turn and a little that are turns together, a z, a pair, a rotation",
                 a_turn_and_a_little_before_a_z_and_a_pair, wide[0],
                 [summed(wide[0][2], -wide[0][2], wide[0][1])]),
                ("turns round a pair, a z, and half a turn back",
                 turns_round_a_pair_then_half_a_turn_past_a_z, rows[0],
                 [-6.283185307179586]),
                ("a turn it keeps, one it drops, and a pair",
                 a_turn_it_keeps_and_one_it_drops_before_a_pair, rows[0],
                 [12.566370614360672]),
                ("a rotation, two it drops, and a pair",
                 two_it_drops_between_one_and_a_pair, wide[0], [wide[0][1]]),
                ("ten million and it back, a half, forty million times an argument",
                 cancelled_before_a_half_and_a_large_one, rows[0],
                 [summed(10000000.0, -10000000.0, 0.5, 40000000.0 * rows[0][1])]),
                ("a turn before a rotation and a turn after it",
                 a_turn_before_and_after_one, rows[0],
                 [summed(12.566370614359172, rows[0][1])]),
                ("thirty million, it back and a tenth after a billion times one",
                 cancelled_before_a_tenth_after_a_billion_times, (rows[0][0], 0.0),
                 [summed(0.0, 30000000.0, -30000000.0, 0.1)]),
                ("a million, one it drops, a billion times an argument",
                 one_it_drops_between_a_million_and_a_billion_times, rows[0],
                 [summed(-1000000.0, 5.0e-13, 1.0e9 * rows[0][1])]),
                ("a million, a rotation, thirty million and it back, and one",
                 a_million_then_one_then_thirty_million_and_back, rows[0],
                 [summed(-1000000.0, rows[0][1], 30000000.0, -30000000.0, 1.0)]),
                ("a half, three that come to nothing, ten million times an argument",
                 a_half_and_nothing_in_three_before_ten_million_times, rows[0],
                 [summed(0.5, 0.1, 0.2, -0.3, 1.0e7 * rows[0][1])]),
                ("5e-13 that it drops, a z, eighty thousand times an argument",
                 dropped_nothing_before_a_z_and_eighty_thousand_times, rows[0],
                 [80000.0 * rows[0][1]]),
                ("ten million and it back before five million times an argument",
                 cancelled_before_five_million_times, rows[0],
                 [summed(10000000.0, -10000000.0, 5000000.0 * rows[0][1])]),
                ("a turn, a z, a rotation and half a turn",
                 a_turn_before_a_z_then_one_and_half_a_turn, rows[0],
                 [summed(rows[0][1], 6.283185307179586)]),
                ("a million, a pair at ten million times one, a rotation",
                 a_million_before_a_pair_at_ten_million_times, wide[0],
                 [summed(1000000.0, 1.0e7 * wide[0][2], -(1.0e7 * wide[0][2]), wide[0][1])]),
                ("a billionth and it back, a z, a rotation", a_billionth_and_back_before_a_z,
                 rows[0], [rows[0][1]]),
                ("4e-13, a rotation, 6e-13, and a pair",
                 one_it_drops_each_side_of_one_before_a_pair, wide[0],
                 [summed(4.0e-13, wide[0][1])]),
                ("4e-12 after ten million times one, a z, a thousand times another",
                 a_tiny_constant_after_ten_million_times_then_a_thousand_times, rows[0],
                 [summed(1.0e7 * rows[0][0], 4.0e-12), 1000.0 * rows[0][1]]),
                ("a rotation, a turn, ten million times an argument, a turn",
                 turns_before_and_after_ten_million_times, rows[0],
                 [summed(rows[0][0], 12.566370614359172, 1.0e7 * rows[0][1])]),
                ("turns in two, a z, a billion times an argument, the two again",
                 turns_in_two_before_a_z_and_after_a_billion_times, rows[0],
                 [summed(1.0e9 * rows[0][1], 0.1, 12.466370614359172)]),
                ("a turn, a rotation, and a turn as near",
                 a_turn_before_one_and_a_turn_as_near_after, rows[0],
                 [summed(12.566370614359172, rows[0][1])]),
                ("a pair, a rotation, and two it drops, past its bound together",
                 two_it_drops_after_a_pair_and_one, wide[0],
                 [summed(1000.0 * wide[0][2], -(1000.0 * wide[0][2]), wide[0][1])]),
                ("a pair, 1.5e-12, a z, a thousand and it back, a rotation",
                 a_tiny_constant_after_a_pair_then_a_thousand_and_back, wide[0],
                 [summed(1.0e7 * wide[0][2], -(1.0e7 * wide[0][2]), 1.5e-12),
                  summed(1000.0, -1000.0, wide[0][1])])):
            seen = handed(kernel, row)
            ok &= _report(f"{label}: premise", seen == want,
                          f"CUDA-Q hands over rx at {seen}")
        seen = handed(threes_that_come_to_turns_twice, rows[0], "r1")
        ok &= _report("three that its sum makes whole turns, twice: premise",
                      seen == [rows[0][1]], f"CUDA-Q hands over r1 at {seen}")
        cudaq.set_target("qpp-cpu")
        at_nothing = [(0.0, row[1]) for row in rows]
        apart = (states(a_constant_beside_a_large_angle, at_nothing)
                 - states(one_alone, at_nothing)).abs().max().item()
        ok &= _report("1e-8 beside an angle at 1e9: premise", 1e-10 < apart < 1e-6,
                      f"where the argument is nothing, cudaq.get_state is {apart:.1e} "
                      f"from the kernel {without}")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, columns, bars in (
            ("2 pi written in full after two", a_turn_after_two, (a, b), both),
            ("2 pi written in full after a million", a_turn_after_a_million, (a, b), fp64),
            ("2 pi written in full before ten million", a_turn_before_ten_million, (a, b),
             fp64),
            ("2 pi and 5e-10 after 4 pi and 5e-10 and a rotation, once",
             barely_past_turns_once, (a, b), both),
            ("a constant past CUDA-Q's bound", past_the_bound, (a, b), both),
            ("2 pi to eight digits past an h", near_a_turn_past_an_h, (a, b), both),
            ("2 pi to eight digits past an h, before two", near_a_turn_past_an_h_before_two,
             (a, b, c), both),
            ("two that come to 4 pi, each handed over", two_that_come_to_turns, (a, b, c),
             both),
            ("a rotation before an exp_pauli", one_before_a_pauli, (a, b, c), both),
            ("2 pi and 5e-9 after a million", a_turn_and_5e9_after_a_million, (a, b), fp64),
            ("2 pi to eight digits after a million and nearly all of it back",
             near_a_turn_after_two_that_cancel, (a, b), fp64),
            ("a rounding past 2 pi, after a million and nearly all of it back",
             a_rounding_past_a_turn_after_two_that_cancel, (a, b), fp64),
            ("2 pi to eight digits behind an angle at 1e9", near_a_turn_behind_a_large_angle,
             (small, b), fp64),
            ("2.5e-12 after three, then two more runs", a_tiny_constant_after_three,
             (a, b, c), both),
            ("2 pi and 4.5e-12 after five, then another", near_a_turn_then_another,
             (a, b, c), both),
            ("a turn to six digits, and past an h one to five", two_kinds_of_near_turns,
             (a, b, c), both),
            ("two near turns that come to less, after a million",
             two_near_turns_after_a_million, (a, b), fp64),
            ("a constant that is another's rounding to fp32", a_constant_that_is_a_rounding,
             (a, b), both),
            ("2 pi and 1e-10 after a million and nearly all of it back",
             barely_past_a_turn_after_two_that_cancel, (a, b), fp64),
            ("2 pi and 5e-10 between two sums at a million",
             near_a_turn_between_two_at_a_million, (a, b, c), fp64),
            ("5e-8 after a hundred million and a rotation",
             near_nothing_after_a_hundred_million, (a, b), fp64),
            ("1.2e-9 past a million and a million back, after two",
             near_nothing_between_two_at_a_million, (a, b), fp64),
            ("1e-8 beside an angle at 1e9", a_constant_beside_a_large_angle, (small, b), fp64),
            ("2 pi and 1e-7 behind a constant at 2e11", near_a_turn_behind_a_huge_constant,
             (a, b), fp64),
            ("2.5e-12 after three constants and a rotation",
             a_tiny_constant_after_three_constants, (a, b), both),
            ("2e-5 and a turn to six digits, and past an h one to five",
             three_kinds_of_constants, (a, b), both),
            ("2e-12 between two angles at 1e9", a_constant_between_two_large_angles,
             (a, b, c), fp64),
            ("pi to thirteen digits and pi back, sixteen times after ten million times one",
             halves_sixteen_times_after_ten_million, (small, b), fp64),
            ("one and nearly one back, sixteen times after a hundred million times one",
             nearly_cancelled_sixteen_times_after_a_large_one, (a, small), fp64),
            ("4e-12 after ten million times one, a z, a thousand times another",
             a_tiny_constant_after_ten_million_times_then_a_thousand_times, (a, b), fp64)):
        ok &= _held_to_cudaq(label, kernel, columns, bars)
        ok &= _built_as_handed(label, kernel, columns)

    # The kernels found answered wrong for such constants, and the bias of
    # nothing, take BUILDS builds; one build per call is all the rest need -- the refusal is
    # read from the kernel's text, not from the probes.
    cudaq.set_target("cuqml", option="fp64")
    for label, kernel, row, written in (
            ("triples that cancel, in a loop, before a rotation",
             triples_that_cancel_in_a_loop_before_one, [0.4, 70000.0], 70000.0),
            ("twenty-two that cancel before twice a rotation",
             twenty_two_that_cancel_before_one, [49999.5], 99999.0)):
        seen = handed(kernel, row)
        ok &= _report(f"{label}: premise", len(seen) == 1 and seen[0] != written,
                      f"CUDA-Q hands over rx at {seen}: not {written!r}, the angle with the "
                      f"constants left out")
    cudaq.set_target("cuqml")
    big = torch.tensor([99999.0, 88888.5, 70000.0, 0.9], dtype=torch.float64)
    half = torch.tensor([49999.5, 44444.25, 35000.0, 0.45], dtype=torch.float64)
    ok &= _refused_everywhere("triples that cancel, in a loop, before a rotation",
                              triples_that_cancel_in_a_loop_before_one, (a, big), turns)
    ok &= _refused_everywhere("twenty-two that cancel before twice a rotation",
                              twenty_two_that_cancel_before_one, (half,), turns)
    t = _both_signs(82, 1)[0][:, 0].double()
    try:
        cudaq.set_target("qpp-cpu")
        apart = _below(crosses_at_a_bias, H_SIDES, [(v,) for v in t.tolist()])
        ok &= _report("one beside a bias of nothing, crossing: premise", apart > PREMISE,
                      f"max |cudaq.observe - the same row, signs dropped| = {apart:.2f}")
        quarters = [[pi] for pi in (torch.pi / 2, -torch.pi / 2, -torch.pi / 2, torch.pi / 2)]
        want = _certain(flips_that_cross, quarters, False)
        ok &= _report("quarter turns beside a bias of nothing, sampled: premise",
                      want is not None and len(set(want)) == 2, f"cudaq.sample's keys are {want}")
    finally:
        cudaq.set_target("cuqml")
    ok &= _refused_everywhere("one beside a bias of nothing, crossing", crosses_at_a_bias,
                              (t,), turns)

    def sampled(fresh, args):
        cuqml.sample_batch(fresh, *args, shots_count=16)

    def layered(fresh, args):
        layer = cuqml.TorchLayer(fresh, (1,), [H2]).cuda().to(args[0].dtype)
        layer(args[0][:, :1])

    ok &= _refused_everywhere("quarter turns beside a bias of nothing, sampled",
                              flips_that_cross, (torch.tensor([q[0] for q in quarters]),),
                              turns, sampled, answered=False)
    ok &= _refused_everywhere("a bias of nothing on a TorchLayer's list", layer_that_crosses,
                              (torch.stack((a, b), dim=1),), turns, layered)
    for label, kernel in (
            ("two that meet round a dropped constant", meets_round_a_dropped),
            ("the same, nothing hidden", meets_round_a_dropped_plain),
            ("two that meet round whole turns", meets_round_turns),
            ("the same, nothing hidden", meets_round_turns_plain),
            ("a turn of r1 dropped, one of rx kept", turns_dropped_and_kept),
            ("2000 turns after two", turns_after_two),
            ("2000 turns and 1e-8, and 2000 back", near_turns_and_back),
            ("2 pi to eight digits and back", near_a_turn_and_back),
            ("1500 turns three times in a loop", turns_round_a_loop),
            ("2000 turns and four back", turns_of_both_signs),
            ("two under CUDA-Q's bound, past it together", two_under_the_bound),
            ("one it drops before one 1e-8 past 4 pi", dropped_before_near_turns),
            ("4 pi after a million and a pauli", a_turn_after_a_million_and_a_pauli),
            ("a constant under CUDA-Q's bound", under_the_bound),
            ("2000 turns in a loop before a rotation", turns_in_a_loop_before_one),
            ("2 pi and 4.5e-12 after five, then two more", near_a_turn_then_two_more),
            ("5e-6 and 4 pi after two", a_small_constant_then_turns),
            ("one it drops, a rotation, and a turn as near past an h",
             dropped_before_one_and_a_turn_as_near),
            ("2000 turns in a loop, a rotation and 4 pi and 1e-8",
             turns_in_a_loop_then_near_turns),
            ("pi to twelve digits and to fifteen back, after thirty",
             halves_that_cancel_after_thirty),
            ("pi to twelve digits and to fifteen back, after a thousand times one",
             halves_that_cancel_after_a_thousand_times),
            ("two that come to 4 pi, 2000 times in a loop, before a rotation",
             pairs_in_a_loop_before_one),
            ("ten million and it back, a z, a rotation", cancelled_before_a_z),
            ("ten million and it back before a rotation", cancelled_before_one),
            ("three that are whole turns together, past an h", three_whole_together),
            ("5e-13 that it drops, a z, a rotation", dropped_nothing_before_a_z),
            ("two that come to 4 pi, 2000 times in a loop, a half and a rotation",
             pairs_in_a_loop_then_a_half),
            ("pi to twelve digits and to fifteen back, a z, a constant and a rotation",
             halves_that_cancel_before_a_z),
            ("ten million and it back, a z, a constant and a rotation",
             cancelled_before_a_z_and_two),
            ("ten million, it back and 1e-10, a z, a rotation",
             cancelled_with_less_than_a_rounding),
            ("three that its sum makes whole turns, twice", threes_that_come_to_turns_twice),
            ("ten million and it back, a z, forty million times an argument",
             cancelled_before_a_z_and_a_large_one),
            ("ten million and it back before forty million times an argument",
             cancelled_before_a_large_one),
            ("a rotation and two after it that it drops, past its bound together",
             two_it_drops_after_one),
            ("three that come to nothing before ten million times an argument",
             nothing_in_three_before_ten_million_times),
            ("three that come to nothing, a z, ten million times an argument",
             nothing_in_three_and_a_z_before_ten_million_times),
            ("thirty million, it back and a tenth after ten million times one",
             cancelled_before_a_tenth_after_ten_million_times),
            ("a pair, a rotation, one and nearly one back, and one it drops",
             a_row_and_one_it_drops_after_a_pair_and_one),
            ("a turn and a little that are turns together, a z, a rotation",
             a_turn_and_a_little_that_are_turns_together),
            ("a turn and a little that are turns together, a z, a pair, a rotation",
             a_turn_and_a_little_before_a_z_and_a_pair),
            ("turns round a pair, a z, and half a turn back",
             turns_round_a_pair_then_half_a_turn_past_a_z),
            ("a turn it keeps, one it drops, and a pair",
             a_turn_it_keeps_and_one_it_drops_before_a_pair),
            ("a rotation, two it drops, and a pair", two_it_drops_between_one_and_a_pair),
            ("ten million and it back, a half, forty million times an argument",
             cancelled_before_a_half_and_a_large_one),
            ("a turn before a rotation and a turn after it", a_turn_before_and_after_one),
            ("thirty million, it back and a tenth after a billion times one",
             cancelled_before_a_tenth_after_a_billion_times),
            ("a million, one it drops, a billion times an argument",
             one_it_drops_between_a_million_and_a_billion_times),
            ("a million, a rotation, thirty million and it back, and one",
             a_million_then_one_then_thirty_million_and_back),
            ("a half, three that come to nothing, ten million times an argument",
             a_half_and_nothing_in_three_before_ten_million_times),
            ("5e-13 that it drops, a z, eighty thousand times an argument",
             dropped_nothing_before_a_z_and_eighty_thousand_times),
            ("ten million and it back before five million times an argument",
             cancelled_before_five_million_times),
            ("a turn, a z, a rotation and half a turn",
             a_turn_before_a_z_then_one_and_half_a_turn),
            ("a billionth and it back, a z, a rotation", a_billionth_and_back_before_a_z),
            ("4e-13, a rotation, 6e-13, and a pair", one_it_drops_each_side_of_one_before_a_pair),
            ("a rotation, a turn, ten million times an argument, a turn",
             turns_before_and_after_ten_million_times),
            ("turns in two, a z, a billion times an argument, the two again",
             turns_in_two_before_a_z_and_after_a_billion_times),
            ("a turn, a rotation, and a turn as near",
             a_turn_before_one_and_a_turn_as_near_after),
            ("a pair, a rotation, and two it drops, past its bound together",
             two_it_drops_after_a_pair_and_one),
            ("a pair, 1.5e-12, a z, a thousand and it back, a rotation",
             a_tiny_constant_after_a_pair_then_a_thousand_and_back)):
        ok &= _refused_everywhere(label, kernel, own(kernel), turns, builds=1)
    ok &= _refused_everywhere("a dropped turn, then one that holds still",
                              drops_then_saturates, (torch.stack((a, b), dim=1),), turns,
                              builds=1)
    for label, kernel in (("a constant that is no number, beside a rotation",
                           a_constant_past_float64),
                          ("a constant that is no number, before an exp_pauli",
                           no_number_before_a_pauli)):
        ok &= _refused_everywhere(label, kernel, own(kernel), ("is no number there",),
                                  builds=1, answered=False)
    return ok


@cudaq.kernel
def undone_before_one(a: float, b: float, c: float):
    """A rotation and its adjoint at one angle, then a rotation of their gate, beside an
    angle computed on the other qubit: CUDA-Q hands the three over as one, at a sum that
    takes the pair in."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c, q[1])
    rx.adj(c, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_then_minus_it(a: float, b: float, c: float):
    """A rotation, then one of its gate and one at minus that one's angle, which is no
    rotation and its adjoint: CUDA-Q hands the three over as one, at a sum that is the
    first's angle."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(c, q[1])
    rx(-c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_then_h_before_one(a: float, b: float, c: float):
    """``undone_before_one`` with an h between the pair and the rotation: CUDA-Q hands
    over the rotation alone."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c, q[1])
    rx.adj(c, q[1])
    h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def three_that_meet(a: float, b: float, c: float, d: float):
    """Three rotations of one gate in a row, which CUDA-Q hands over as one: it sums them
    from the last to the first."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c, q[1])
    rx(d, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def thirty_two_that_meet(a: float, b: float, c: float):
    """Thirty-two rotations of one gate in a row, at an argument times 32 factors from a
    half up that float64 does not hold in full, and one more: CUDA-Q hands the 33 over
    as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(32):
        rx(c * (0.5 + 0.017 * i), q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def met_in_two_groups(a: float, b: float, c: float, d: float):
    """Four rz that meet across two h, which cancel, and a control on their qubit, with
    no rotation and its adjoint among them and no constant: CUDA-Q sums the two before
    the h, the two after them, and then the two sums."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rz(d, q[1])
    rz(-c, q[1])
    h(q[1])
    h(q[1])
    rz(c, q[1])
    z.ctrl(q[1], q[0])
    rz(b, q[1])
    h(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def undone_at_ten_million_times(a: float, b: float, c: float):
    """``undone_before_one`` with the pair at ten million times an argument, as large at
    capture's probes as at any row: CUDA-Q's sum takes the pair in and rounds the
    rotation's angle at that size."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(1.0e7 * c, q[1])
    rx.adj(1.0e7 * c, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def five_met_in_two_groups(a: float, b: float, c: float):
    """``met_in_two_groups`` with five rz, at an argument times four factors and at
    another: CUDA-Q sums the two before the h, the three after them, and then the two
    sums."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rz(c * 0.731504, q[1])
    rz(c * 0.686656, q[1])
    h(q[1])
    h(q[1])
    rz(c * 0.56927, q[1])
    rz(c * 0.933281, q[1])
    z.ctrl(q[1], q[0])
    rz(b, q[1])
    h(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_round_a_pair(a: float, b: float, c: float):
    """A rotation, a turn back, a rotation and its adjoint at one angle, and the turn
    again: CUDA-Q hands the five over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(b, q[1])
    rx(-6.283185307179586, q[1])
    rx(c, q[1])
    rx.adj(c, q[1])
    rx(6.283185307179586, q[1])
    x.ctrl(q[0], q[1])


def check_a_sum_at_large_angles() -> bool:
    """Rotations of one gate that meet, at angles from ordinary sizes to 3e8: at fp64, on
    both targets, every row of every build is CUDA-Q's answer for the kernel as written, to
    fp64's bar with nothing allowed for their size, and every angle built is the one
    CUDA-Q hands over, float for float.

    CUDA-Q hands such rotations over as one, at a sum it makes in float64 from the last
    written to the first, and the angle built here is that sum, made the same way from the
    same float64 terms: three that meet, and thirty-three at an argument times factors
    float64 does not hold in full. Where CUDA-Q's sum is made otherwise -- a rotation and
    its adjoint before a rotation, which it sums in at a size that rounds the rotation's
    angle; rz met in two groups across two h and a control on their qubit, summed each side
    and then together -- the kernel is refused by name (``check_a_rotation_and_its_adjoint``,
    ``check_merged_across_a_gate``), and no argument is refused for its size alone.
    """
    a = torch.tensor([0.3, 1.1, 0.7, 2.0, 0.5, 1.4, 0.9, 1.7], dtype=torch.float64)
    b = torch.tensor([0.9, 2.3, 1.7, 0.4, 1.3, 0.6, 2.1, 1.2], dtype=torch.float64)
    c = torch.tensor([2.2, -1.2, 1.0e3, 1.0e5, 1.0e6, 1.0e7, 1.0e8, -3.0e8],
                     dtype=torch.float64)
    d = torch.tensor([-0.7, 1.9, 777.25, -3.0e4, 2.5e6 + 0.777, 1.0e7, -7.0e7, 1.0e8],
                     dtype=torch.float64)
    bars = (("fp64", torch.float64, 1e-10),)
    ok = True
    for label, kernel, columns in (("three that meet", three_that_meet, (a, b, c, d)),
                                   ("thirty-three that meet", thirty_two_that_meet, (a, b, c))):
        ok &= _held_to_cudaq(label, kernel, columns, bars)
        ok &= _built_as_handed(label, kernel, columns)
    return ok


@cudaq.kernel
def triples_that_cancel_in_a_loop_before_one(a: float, b: float):
    """Three constants that cancel, 33 times in a loop, before a
    rotation at an argument: CUDA-Q sums all 100 in, from the last to the first."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    for i in range(33):
        rx(1.5 * np.pi, q[1])
        rx(-np.pi, q[1])
        rx(-0.5 * np.pi, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def twenty_two_that_cancel_before_one(b: float):
    """Twenty-two constants that cancel,
    then a rotation at twice an argument, on one qubit."""
    q = cudaq.qvector(1)
    rx(-7.16227077646181e-11, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(-7.16227077646181e-11, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(7.16227077646181e-12, q[0])
    rx(2.0 * b, q[0])


@cudaq.kernel
def nested_pairs_round_a_constant(b: float, c: float):
    """49 rotations at an argument, a constant, 49 undoing them,
    and a rotation at another: CUDA-Q sums every one in, through sums near 49 times the
    argument."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(49):
        rx(c, q[1])
    rx(0.1, q[1])
    for i in range(49):
        rx.adj(c, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def twelve_pairs_before_one(b: float, c: float):
    """Twelve rotations at an argument,
    twelve undoing them, and a rotation at another, on one qubit."""
    q = cudaq.qvector(1)
    for i in range(12):
        rx(c, q[0])
    for i in range(12):
        rx.adj(c, q[0])
    rx(b, q[0])


@cudaq.kernel
def seven_back_across_two_h_and_a_control(a: float, b: float, c: float):
    """Seven rotations at an argument times
    factors, two h, three of them back, the qubit a control's target, the four others back,
    and a rotation at another argument: CUDA-Q hands the fifteen over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(c * 97229.19236757763, q[1])
    rx(c * 98375.72016694787, q[1])
    rx(c * 95487.45724870493, q[1])
    rx(c * 99202.80812440612, q[1])
    rx(c * 99472.9573801202, q[1])
    rx(c * 99897.02968292555, q[1])
    rx(c * 97417.19196467426, q[1])
    h(q[1])
    h(q[1])
    rx(c * -97229.19236757763, q[1])
    rx(c * -98375.72016694787, q[1])
    rx(c * -95487.45724870493, q[1])
    x.ctrl(q[0], q[1])
    rx(c * -99202.80812440612, q[1])
    rx(c * -99472.9573801202, q[1])
    rx(c * -99897.02968292555, q[1])
    rx(c * -97417.19196467426, q[1])
    rx(b, q[1])


@cudaq.kernel
def ten_back_across_two_h_and_a_control(a: float, b: float, c: float):
    """Ten rotations at an argument times factors, two h, five of
    them back, the qubit a control's target, the five others back, and a rotation at
    another argument: CUDA-Q hands the 21 over as one."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    h(q[1])
    rx(c * 92490.93776711368, q[1])
    rx(c * 98988.42182617508, q[1])
    rx(c * 93865.58180514294, q[1])
    rx(c * 96667.71565636856, q[1])
    rx(c * 92160.99314660871, q[1])
    rx(c * 98738.2779472754, q[1])
    rx(c * 93815.45585599143, q[1])
    rx(c * 99915.40903239492, q[1])
    rx(c * 94750.94611847894, q[1])
    rx(c * 92912.09544452377, q[1])
    h(q[1])
    h(q[1])
    rx(c * -93815.45585599143, q[1])
    rx(c * -94750.94611847894, q[1])
    rx(c * -92912.09544452377, q[1])
    rx(c * -98738.2779472754, q[1])
    rx(c * -92160.99314660871, q[1])
    x.ctrl(q[0], q[1])
    rx(c * -98988.42182617508, q[1])
    rx(c * -99915.40903239492, q[1])
    rx(c * -92490.93776711368, q[1])
    rx(c * -93865.58180514294, q[1])
    rx(c * -96667.71565636856, q[1])
    rx(b, q[1])
    h(q[1])
    x.ctrl(q[0], q[1])


def check_merged_across_a_gate() -> bool:
    """Rotations of one gate on one qubit that CUDA-Q hands over as one across another gate
    written between them on that qubit or a control -- two h in a row, which cancel; the
    qubit a control's target, or the control of an rz; a rotation of the gate under no
    control between two under one -- refused by name at every build, on both targets, at
    fp32 and fp64: what CUDA-Q hands over on the qubit is not what is written there.

    CUDA-Q merges rotations across what commutes with them or cancels, summing each side
    and then adding the two: an order of its own, which is no run of the rotations that
    stand together, and which at large angles is float64's rounding past fp64's bar from
    the sum as written. The premises are CUDA-Q's: ``seven_back_across_two_h_and_a_control``
    and ``ten_back_across_two_h_and_a_control`` arrive as one rotation for all that is written
    across the gates; at 1e6 five rz met in two groups arrive at an angle that is not the five
    summed from the last to the first; and two ry under a control, met across a plain one,
    give rows below zero that the same rows with the signs dropped do not.

    The refusal is the one that holds what is handed over on each qubit to what is written
    there, and its words are those, not a count of angles against stretches, which a rotation
    CUDA-Q never merges can balance (``check_what_each_qubit_is_handed``).
    """
    across = ("is not what is written there, in order",)
    to_a_million = torch.tensor([2.2, 1000.123, 1000000.3371], dtype=torch.float64)
    a = torch.tensor([0.3, 1.1, 0.7], dtype=torch.float64)
    b = torch.tensor([0.9, 2.3, 1.7], dtype=torch.float64)
    rows = (torch.tensor([1.445342722050463, 0.3, -0.8], dtype=torch.float64),
            torch.tensor([-0.5930368264134538, 0.7, -1.1], dtype=torch.float64),
            torch.tensor([-0.8737704416851164, 0.71, -0.93], dtype=torch.float64))
    under = [x[:, 0].double() for x in _both_signs(83, 1, 1)]
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel in (("seven back across two h and a control",
                               seven_back_across_two_h_and_a_control),
                              ("ten back across two h and a control",
                               ten_back_across_two_h_and_a_control)):
            seen = [angle for name, _, angle in _handed_over(
                kernel, [column[0].item() for column in rows]) if name == "rx"]
            ok &= _report(f"{label}: premise", len(seen) == 1,
                          f"CUDA-Q hands over rx at {seen} for all that is written")
        row = [0.7, 1.7, 1000000.3371]
        seen = [angle for name, _, angle in _handed_over(five_met_in_two_groups, row)
                if name == "rz"]
        straight = row[1]
        for factor in (0.933281, 0.56927, 0.686656, 0.731504):
            straight = row[2] * factor + straight
        ok &= _report("five met in two groups: premise",
                      len(seen) == 1 and abs(seen[0] - straight) > 2e-10,
                      f"at 1e6 CUDA-Q hands over rz at {seen}, {abs(seen[0] - straight):.1e} "
                      f"from the five summed from the last to the first")
        cudaq.set_target("qpp-cpu")
        apart = _below(meets_under_other_controls, H2, list(zip(*(x.tolist() for x in under))))
        ok &= _report("one gate under other controls: premise", apart > PREMISE,
                      f"max |cudaq.observe - the same row, signs dropped| = {apart:.2f}")
    finally:
        cudaq.set_target("cuqml")
    ok &= _refused_everywhere("seven back across two h and a control",
                              seven_back_across_two_h_and_a_control, rows, across)
    ok &= _refused_everywhere("ten back across two h and a control",
                              ten_back_across_two_h_and_a_control, rows, across)
    ok &= _refused_everywhere("one gate under other controls", meets_under_other_controls,
                              under, across)
    return ok & _refused_everywhere("five met in two groups", five_met_in_two_groups,
                                    (a, b, to_a_million), across, builds=3)


@cudaq.kernel
def relu_across_two_h(a: float, b: float, t: list[float]):
    """Two h between rx(a) and
    relu(-b) -- sqrt(b * b) - b, nothing at capture's probes, which are positive -- then
    an ry, the term again, and a rotation at a list element read at its gate, which
    CUDA-Q never sums into the one before it."""
    q = cudaq.qvector(1)
    rx(a, q[0])
    h(q[0])
    h(q[0])
    rx(np.sqrt(b * b) - b, q[0])
    ry(0.4, q[0])
    rx(np.sqrt(b * b) - b, q[0])
    rx(t[0], q[0])


@cudaq.kernel
def relu_across_two_h_beside_a_control(a: float, b: float, t: list[float]):
    """``relu_across_two_h`` at half the term, on the target of a later controlled X."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    h(q[1])
    h(q[1])
    rx(0.5 * (np.sqrt(b * b) - b), q[1])
    ry(0.4, q[1])
    rx(0.5 * (np.sqrt(b * b) - b), q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_across_a_controlled_x(a: float, b: float, t: list[float]):
    """The term past a controlled X whose target is the qubit, which commutes with rx."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    x.ctrl(q[0], q[1])
    rx(0.5 * (np.sqrt(b * b) - b), q[1])
    ry(0.4, q[1])
    rx(0.5 * (np.sqrt(b * b) - b), q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_across_two_x(a: float, b: float, t: list[float]):
    """The term past two x, which cancel."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    x(q[1])
    x(q[1])
    rx(np.sqrt(b * b) - b, q[1])
    ry(0.4, q[1])
    rx(np.sqrt(b * b) - b, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_across_a_controlled_rx(a: float, b: float, t: list[float]):
    """The term past an rx under a control, on the same qubit."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    rx.ctrl(0.7, q[0], q[1])
    rx(np.sqrt(b * b) - b, q[1])
    ry(0.4, q[1])
    rx(np.sqrt(b * b) - b, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_across_a_control_of_an_rz(a: float, b: float, t: list[float]):
    """rz on a qubit before and after it controls an X, which commutes with rz."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(a, q[0])
    x.ctrl(q[0], q[1])
    rz(np.sqrt(b * b) - b, q[0])
    rx(0.4, q[0])
    rz(np.sqrt(b * b) - b, q[0])
    rz(t[0], q[0])
    h(q[0])


@cudaq.kernel
def relu_across_two_h_before_a_scaled_element(a: float, b: float, t: list[float]):
    """``relu_across_two_h`` with the list element read into arithmetic at its gate."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    h(q[1])
    h(q[1])
    rx(np.sqrt(b * b) - b, q[1])
    ry(0.4, q[1])
    rx(np.sqrt(b * b) - b, q[1])
    rx(2.0 * t[0] + 0.1, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_across_two_h_on_three(a: float, b: float, t: list[float]):
    """``relu_across_two_h_beside_a_control`` at the full term, beside a third qubit."""
    q = cudaq.qvector(3)
    h(q[0])
    rx(a, q[1])
    h(q[1])
    h(q[1])
    rx(np.sqrt(b * b) - b, q[1])
    ry(0.4, q[1])
    rx(np.sqrt(b * b) - b, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])
    rx(t[1], q[2])


@cudaq.kernel
def tiny_across_two_h(c: float, b: float, t: list[float]):
    """Without a square root, at fp64: a term of 3e-14 times an argument, nothing beside
    30000 times another at capture's probes, and 3e-9 at b = 1e5."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(30000.0 * c, q[1])
    h(q[1])
    h(q[1])
    rx(3e-14 * b, q[1])
    ry(0.4, q[1])
    rx(3e-14 * b, q[1])
    rx(30000.0 * t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def small_across_two_h(a: float, c: float, t: list[float]):
    """At fp32: a term of 1e-7 times an argument, inside fp32's bar of the angles at
    capture's probes, and 0.01 at c = 1e5."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    h(q[1])
    h(q[1])
    rx(1e-07 * c, q[1])
    ry(0.4, q[1])
    rx(1e-07 * c, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def relu_layer(theta: list[float]):
    """A re-uploading layer with a ReLU encoding: rx on a controlled X's target before and
    after it, then trainable weights read at their gates. One input, two weights."""
    x0 = theta[0]
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rx(x0, q[1])
    x.ctrl(q[0], q[1])
    rx(0.5 * (np.sqrt(x0 * x0) - x0), q[1])
    ry(theta[1], q[1])
    rx(0.5 * (np.sqrt(x0 * x0) - x0), q[1])
    rx(theta[2], q[1])


@cudaq.kernel
def small_across_two_h_layer(theta: list[float]):
    """``small_across_two_h`` as a layer: two inputs and a weight."""
    a = theta[0]
    c = theta[1]
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    h(q[1])
    h(q[1])
    rx(1e-07 * c, q[1])
    ry(0.4, q[1])
    rx(1e-07 * c, q[1])
    rx(theta[2], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def reuploads_round_a_target(x0: float, w: float):
    """Re-uploading round a controlled X's target, a plausible QML layer."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(x0, q[1])
    x.ctrl(q[0], q[1])
    rx(w * x0, q[1])
    x.ctrl(q[0], q[1])
    ry(w, q[1])


@cudaq.kernel
def qaoa_round_a_control(g: float, b: float):
    """A QAOA layer whose rz on a qubit stands before and after the qubit controls the
    ZZ term's X."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(g, q[0])
    x.ctrl(q[0], q[1])
    rz(2.0 * g, q[1])
    x.ctrl(q[0], q[1])
    rz(0.5 * g, q[0])
    rx(2.0 * b, q[0])
    rx(2.0 * b, q[1])


@cudaq.kernel
def ucc_block_beside_a_pauli(theta: float):
    """exp(i theta YX) written as gates -- rx(pi/2), a controlled X, rz, the X again,
    rx(-pi/2) -- beside one exp_pauli: a rotation and its adjoint with a gate between
    them that CUDA-Q hands over as written."""
    q = cudaq.qvector(2)
    x(q[0])
    rx(np.pi / 2, q[0])
    h(q[1])
    x.ctrl(q[0], q[1])
    rz(theta, q[1])
    x.ctrl(q[0], q[1])
    rx(-np.pi / 2, q[0])
    h(q[1])
    exp_pauli(0.5 * theta, q, "XY")


@cudaq.kernel
def basis_change(a: float, b: float):
    """rx(pi/2), an rz, rx(-pi/2) on q[1]: a change of basis, which CUDA-Q hands over as
    written. Two ry on q[0] meet, so the angles are lined up."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(np.pi / 2, q[1])
    rz(2.0 * a, q[1])
    rx(-np.pi / 2, q[1])
    ry(b, q[0])
    ry(0.3, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def conjugated_by_an_argument(a: float, b: float, c: float):
    """rx(c), an ry, rx.adj(c) on q[1], which CUDA-Q hands over as written; two ry that
    meet on q[0]."""
    q = cudaq.qvector(2)
    rx(c, q[1])
    ry(2.0 * a, q[1])
    rx.adj(c, q[1])
    ry(b, q[0])
    ry(0.3, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def thirty_three_triples_before_one(b: float):
    """Three constants that cancel, 33 times, then rx(b). CUDA-Q
    hands over one rotation, b to the last bit at capture's probes and not at 1e5."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def atan_back_ordinary(a: float, b: float, c: float):
    """Thirty rotations at constants below 1e5 times arctan of an
    argument, the thirty back, and a rotation at another argument, which CUDA-Q hands
    over as one rotation, every written angle below 1e5."""
    q = cudaq.qvector(2)
    ry(2.0 * a, q[0])
    rx(66665.75239 * np.arctan(c + 0.0), q[1])
    rx(68809.604577 * np.arctan(c + 0.03), q[1])
    rx(67589.686166 * np.arctan(c + 0.06), q[1])
    rx(69227.44027 * np.arctan(c + 0.09), q[1])
    rx(69380.042129 * np.arctan(c + 0.12), q[1])
    rx(65458.702015 * np.arctan(c + 0.15), q[1])
    rx(65092.175941 * np.arctan(c + 0.18), q[1])
    rx(70862.283575 * np.arctan(c + 0.21), q[1])
    rx(66815.4781 * np.arctan(c + 0.24), q[1])
    rx(66640.316727 * np.arctan(c + 0.27), q[1])
    rx(71969.513849 * np.arctan(c + 0.3), q[1])
    rx(68291.844553 * np.arctan(c + 0.33), q[1])
    rx(70855.230159 * np.arctan(c + 0.36), q[1])
    rx(68334.472461 * np.arctan(c + 0.39), q[1])
    rx(69473.476984 * np.arctan(c + 0.42), q[1])
    rx(66054.314968 * np.arctan(c + 0.45), q[1])
    rx(69444.024608 * np.arctan(c + 0.48), q[1])
    rx(71076.31715 * np.arctan(c + 0.51), q[1])
    rx(68662.268473 * np.arctan(c + 0.54), q[1])
    rx(70188.762993 * np.arctan(c + 0.57), q[1])
    rx(69699.880328 * np.arctan(c + 0.6), q[1])
    rx(65448.220068 * np.arctan(c + 0.63), q[1])
    rx(70307.611724 * np.arctan(c + 0.66), q[1])
    rx(69137.697081 * np.arctan(c + 0.69), q[1])
    rx(67108.873617 * np.arctan(c + 0.72), q[1])
    rx(65217.08226 * np.arctan(c + 0.75), q[1])
    rx(71058.690659 * np.arctan(c + 0.78), q[1])
    rx(68309.243621 * np.arctan(c + 0.81), q[1])
    rx(70031.767468 * np.arctan(c + 0.84), q[1])
    rx(71151.689602 * np.arctan(c + 0.87), q[1])
    rx(-71151.689602 * np.arctan(c + 0.87), q[1])
    rx(-70031.767468 * np.arctan(c + 0.84), q[1])
    rx(-68309.243621 * np.arctan(c + 0.81), q[1])
    rx(-71058.690659 * np.arctan(c + 0.78), q[1])
    rx(-65217.08226 * np.arctan(c + 0.75), q[1])
    rx(-67108.873617 * np.arctan(c + 0.72), q[1])
    rx(-69137.697081 * np.arctan(c + 0.69), q[1])
    rx(-70307.611724 * np.arctan(c + 0.66), q[1])
    rx(-65448.220068 * np.arctan(c + 0.63), q[1])
    rx(-69699.880328 * np.arctan(c + 0.6), q[1])
    rx(-70188.762993 * np.arctan(c + 0.57), q[1])
    rx(-68662.268473 * np.arctan(c + 0.54), q[1])
    rx(-71076.31715 * np.arctan(c + 0.51), q[1])
    rx(-69444.024608 * np.arctan(c + 0.48), q[1])
    rx(-66054.314968 * np.arctan(c + 0.45), q[1])
    rx(-69473.476984 * np.arctan(c + 0.42), q[1])
    rx(-68334.472461 * np.arctan(c + 0.39), q[1])
    rx(-70855.230159 * np.arctan(c + 0.36), q[1])
    rx(-68291.844553 * np.arctan(c + 0.33), q[1])
    rx(-71969.513849 * np.arctan(c + 0.3), q[1])
    rx(-66640.316727 * np.arctan(c + 0.27), q[1])
    rx(-66815.4781 * np.arctan(c + 0.24), q[1])
    rx(-70862.283575 * np.arctan(c + 0.21), q[1])
    rx(-65092.175941 * np.arctan(c + 0.18), q[1])
    rx(-65458.702015 * np.arctan(c + 0.15), q[1])
    rx(-69380.042129 * np.arctan(c + 0.12), q[1])
    rx(-69227.44027 * np.arctan(c + 0.09), q[1])
    rx(-67589.686166 * np.arctan(c + 0.06), q[1])
    rx(-68809.604577 * np.arctan(c + 0.03), q[1])
    rx(-66665.75239 * np.arctan(c + 0.0), q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


#: atan_back_ordinary's constants, as written: the one at arctan(c + 0.03 k) first.
ATAN_BACK = (66665.75239, 68809.604577, 67589.686166, 69227.44027, 69380.042129,
             65458.702015, 65092.175941, 70862.283575, 66815.4781, 66640.316727,
             71969.513849, 68291.844553, 70855.230159, 68334.472461, 69473.476984,
             66054.314968, 69444.024608, 71076.31715, 68662.268473, 70188.762993,
             69699.880328, 65448.220068, 70307.611724, 69137.697081, 67108.873617,
             65217.08226, 71058.690659, 68309.243621, 70031.767468, 71151.689602)


def _gates_on(kernel, args: list, qubit: int) -> list:
    """What CUDA-Q hands the simulator on ``qubit`` for ``kernel`` at ``args``, as written
    in the kernel's own order -- a float, or a list for a list -- each gate as its name,
    its controls and its angles. Asked at fp64 on the state vector."""
    surface = cuqml._torch
    widths = tuple(len(arg) if isinstance(arg, list) else 1 for arg in args)
    flat = [v for arg in args for v in (arg if isinstance(arg, list) else [arg])]
    captured = surface._capture(kernel, flat, surface._kinds(kernel), widths)
    return [(gate[0], tuple(gate[1]), tuple(gate[3])) for kind, payload in captured["ops"]
            if kind == "gates" for gate in payload if qubit in (*gate[1], *gate[2])]


def check_what_each_qubit_is_handed() -> bool:
    """Rotations of one gate that CUDA-Q hands over as one across another gate written
    between them -- two h or two x, which it leaves out; a controlled X, or an rx under a
    control, on the qubit; a control on an rz's qubit -- refused by name at every build,
    on both targets, at fp32 and fp64, in kernels where the delivered angles stand in as
    many places as the stretches written: kernels built against counting them.

    A rotation whose angle is a list element read at its gate CUDA-Q never sums into the
    one before it, so it hands over one angle more than it would, and the count of angles
    against stretches balanced what the merge across took away. A term that is nothing at
    capture's probes -- relu(-b), sqrt(b * b) - b, with the probes positive; 3e-14 times an
    argument beside 30000 times another at fp64; 1e-7 times one at fp32 -- then left one
    reading, the wrong one: the term after a gate it does not commute with, where CUDA-Q
    summed it in before. Each premise is CUDA-Q's: at a row where the term is not nothing,
    what it hands over on the qubit, the first rotation the one written before the gate
    with the term summed in, and the gate between gone or before it. What is handed over
    on each qubit is now held to what is written there, operation by operation.
    """
    across = ("is not what is written there, in order",)
    row = [0.7, -0.9, [0.4]]
    relu = math.sqrt(0.81) + 0.9
    cases = (
        ("relu(-b) across two h", relu_across_two_h, row, 0,
         [("rx", (), (0.7 + relu,)), ("ry", (), (0.4,)), ("rx", (), (relu,)),
          ("rx", (), (0.4,))]),
        ("half relu(-b) across two h, beside a control", relu_across_two_h_beside_a_control,
         row, 1, [("rx", (), (0.7 + relu / 2,)), ("ry", (), (0.4,)), ("rx", (), (relu / 2,)),
                  ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("half relu(-b) across a controlled X", relu_across_a_controlled_x, row, 1,
         [("x", (0,), ()), ("rx", (), (0.7 + relu / 2,)), ("ry", (), (0.4,)),
          ("rx", (), (relu / 2,)), ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("relu(-b) across two x", relu_across_two_x, row, 1,
         [("rx", (), (0.7 + relu,)), ("ry", (), (0.4,)), ("rx", (), (relu,)),
          ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("relu(-b) across a controlled rx", relu_across_a_controlled_rx, row, 1,
         [("rx", (0,), (0.7,)), ("rx", (), (0.7 + relu,)), ("ry", (), (0.4,)),
          ("rx", (), (relu,)), ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("relu(-b) across a control of an rz", relu_across_a_control_of_an_rz, row, 0,
         [("h", (), ()), ("x", (0,), ()), ("rz", (), (0.7 + relu,)), ("rx", (), (0.4,)),
          ("rz", (), (relu,)), ("rz", (), (0.4,)), ("h", (), ())]),
        ("relu(-b) across two h, before a scaled element",
         relu_across_two_h_before_a_scaled_element, row, 1,
         [("rx", (), (0.7 + relu,)), ("ry", (), (0.4,)), ("rx", (), (relu,)),
          ("rx", (), (2.0 * 0.4 + 0.1,)), ("x", (0,), ())]),
        ("relu(-b) across two h, on three qubits", relu_across_two_h_on_three,
         [0.7, -0.9, [0.4, 0.6]], 1,
         [("rx", (), (0.7 + relu,)), ("ry", (), (0.4,)), ("rx", (), (relu,)),
          ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("3e-14 times an argument across two h", tiny_across_two_h, [1.2, 1.0e5, [0.9]], 1,
         [("rx", (), (30000.0 * 1.2 + 3e-14 * 1.0e5,)), ("ry", (), (0.4,)),
          ("rx", (), (3e-14 * 1.0e5,)), ("rx", (), (30000.0 * 0.9,)), ("x", (0,), ())]),
        ("1e-7 times an argument across two h", small_across_two_h, [0.7, 1.0e5, [0.4]], 1,
         [("rx", (), (0.7 + 1e-07 * 1.0e5,)), ("ry", (), (0.4,)), ("rx", (), (1e-07 * 1.0e5,)),
          ("rx", (), (0.4,)), ("x", (0,), ())]),
        ("a ReLU layer across a controlled X", relu_layer, [[-0.9, 0.4, 1.1]], 1,
         [("h", (), ()), ("x", (0,), ()), ("rx", (), (-0.9 + relu / 2,)), ("ry", (), (0.4,)),
          ("rx", (), (relu / 2,)), ("rx", (), (1.1,))]),
        ("1e-7 times an input across two h, a layer", small_across_two_h_layer,
         [[0.7, 1.0e5, 0.4]], 1,
         [("rx", (), (0.7 + 1e-07 * 1.0e5,)), ("ry", (), (0.4,)), ("rx", (), (1e-07 * 1.0e5,)),
          ("rx", (), (0.4,)), ("x", (0,), ())]))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, qubit, want in cases:
            seen = _gates_on(kernel, args, qubit)
            ok &= _report(f"{label}: premise", seen == want,
                          f"CUDA-Q hands over on qubit {qubit}: "
                          + " ".join(f"{name}{list(controls) or ''}"
                                     f"{[float(f'{p:.12g}') for p in params] or ''}"
                                     for name, controls, params in seen))
    finally:
        cudaq.set_target("cuqml")

    def columns(rows):
        return [torch.tensor(column, dtype=torch.float64)
                for column in zip(*([x for x in row[:2]] + [row[2]] for row in rows))]

    signed = [(0.7, -0.9, [0.4]), (1.3, -2.0, [1.1]), (0.5, 0.8, [0.3]), (2.1, -0.3, [2.5])]
    for label, kernel, args, _, _ in cases[:8]:
        rows = ([(r[0], r[1], r[2] + [0.6]) for r in signed]
                if kernel is relu_across_two_h_on_three else signed)
        ok &= _refused_everywhere(label, kernel, columns(rows), across,
                                  builds=BUILDS if kernel is relu_across_two_h else 6)
    ok &= _refused_everywhere(cases[8][0], tiny_across_two_h, columns(
        [(1.2, 1.0e5, [0.9]), (0.8, -1.0e5, [1.4]), (3.0, 7.0e4, [2.0]), (0.5, 1.0, [0.5])]),
        across, builds=6)
    ok &= _refused_everywhere(cases[9][0], small_across_two_h, columns(
        [(0.7, 1.0e5, [0.4]), (1.3, -5.0e4, [1.1]), (0.5, 2.0e4, [0.3]), (2.1, 0.8, [2.5])]),
        across, builds=6)

    def layer(inputs, weights):
        def forward(fresh, args):
            layer = cuqml.TorchLayer(fresh, (weights,), [H2]).cuda().to(args[0].dtype)
            layer(args[0][:, :inputs]).sum().backward()
        return forward

    ok &= _refused_everywhere(cases[10][0], relu_layer, (torch.tensor(
        [[-0.9, 0.4, 1.1], [-2.0, 1.2, -0.3], [0.8, 0.5, 0.3], [-0.3, 2.5, 0.7]],
        dtype=torch.float64),), across, layer(1, 2))
    return ok & _refused_everywhere(cases[11][0], small_across_two_h_layer, (torch.tensor(
        [[0.7, 1.0e5, 0.4], [1.3, -5.0e4, 1.1], [0.5, 2.0e4, 0.3], [2.1, 0.8, 2.5]],
        dtype=torch.float64),), across, layer(2, 1), builds=6)


def check_a_sum_of_functions() -> bool:
    """A rotation CUDA-Q hands over as the sum of written ones whose terms go through a
    function -- arctan of an argument, times constants below 1e5, thirty of them and the
    thirty back -- refused by name at fp64 at every build on both targets, and answered at
    fp32, inside its bar.

    The program computes the terms in torch, on the GPU, where CUDA-Q's kernel calls the C
    library; the two differ in the last bit at some rows, and the sum carries that into
    its rounding: lined up float for float with the library's values, the angle was 8e-10
    off CUDA-Q's. The premises are CUDA-Q's and torch's: CUDA-Q hands over
    one rx on qubit 1 for the 61 written, which is the library's terms summed from the
    last written to the first, float for float, at every row; and the same sum of torch's
    terms is another float at some of them.
    """
    ok = True
    gen = torch.Generator().manual_seed(7)
    rows = (torch.rand(40, 3, generator=gen, dtype=torch.float64) * 2.9 + 0.1).tolist()
    try:
        cudaq.set_target("cuqml", option="fp64")
        handed = [[params for name, _, params in _gates_on(atan_back_ordinary, row, 1)
                   if name == "rx"] for row in rows]
        offsets = [round(0.03 * k, 2) for k in range(30)]  # the literals written
        same = differ = 0
        for row, seen in zip(rows, handed):
            c = row[2]
            terms = ([k * math.atan(c + o) for k, o in zip(ATAN_BACK, offsets)]
                     + [-k * math.atan(c + o) for k, o in zip(ATAN_BACK[::-1], offsets[::-1])]
                     + [row[1]])
            ours = (torch.tensor([c + o for o in offsets], dtype=torch.float64,
                                 device="cuda").atan().cpu().tolist())
            mine = ([k * t for k, t in zip(ATAN_BACK, ours)]
                    + [-k * t for k, t in zip(ATAN_BACK[::-1], ours[::-1])] + [row[1]])
            library = torch_sum = 0.0
            for term, other in zip(reversed(terms), reversed(mine)):
                library, torch_sum = term + library, other + torch_sum
            same += len(seen) == 1 and seen[0] == (library,)
            differ += torch_sum != library
        ok &= _report("a sum of arctan terms: premise", same == len(rows) and differ > 0,
                      f"CUDA-Q hands over one rx, the library's terms summed last to "
                      f"first, at {same} of {len(rows)} rows; torch's terms sum to another "
                      f"float at {differ} of them")
    finally:
        cudaq.set_target("cuqml")
    columns = [torch.tensor(column, dtype=torch.float64) for column in zip(*rows[:4])]
    named = "ValueError: cuqml: in kernel 'atan_back_ordinary'"
    needles = ("computed through 'math.atan'", "Compute that angle in torch and pass it in")
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target, option="fp64")
            said = []
            for _ in range(6):
                try:
                    cuqml.observe_batch(cudaq.kernel(atan_back_ordinary.kernelFunction), H2,
                                        *(column.cuda() for column in columns))
                    said.append("was accepted")
                except Exception as e:  # noqa: BLE001
                    said.append(f"{type(e).__name__}: " + " ".join(str(e).split()))
            other = [msg for msg in said
                     if not (msg.startswith(named) and all(n in msg for n in needles))]
            ok &= _report(f"a sum of arctan terms: refused, {target}, fp64", not other,
                          f"{6 - len(other)} of 6 builds; {(other or said)[0][:70]}")
    finally:
        cudaq.set_target("cuqml")
    return ok & _held_to_cudaq("a sum of arctan terms at fp32", atan_back_ordinary, columns,
                               (("fp32", torch.float32, TOL),))


def check_what_is_handed_over_as_written() -> bool:
    """A rotation and its adjoint at one angle with a gate between them that they do not
    commute with -- a change of basis, rx(pi/2) and rx(-pi/2) round an rz; rx(c) and
    rx.adj(c) round an ry -- answered on both targets at fp32 and fp64 as CUDA-Q answers
    them, in kernels whose angles are lined up. So is a hand-written UCC block beside an
    exp_pauli, whose basis rotations a controlled X stands between.

    The premises are CUDA-Q's: it hands over both rotations of the pair, as written, with
    the gate between them. A pair with nothing but rotations of its gate between them is
    still refused (``check_a_rotation_and_its_adjoint``): there CUDA-Q drops both, or sums
    them in.
    """
    ab = [torch.tensor(column, dtype=torch.float64)
          for column in ([0.7, 1.3, 2.9, -1.2], [1.1, -0.4, 0.3, 2.2], [0.3, 2.2, -1.1, 0.9])]
    half = 0.5 * math.pi
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, want in (
                ("a change of basis", basis_change, [0.7, 1.1],
                 [("rx", (), (half,)), ("rz", (), (1.4,)), ("rx", (), (-half,)),
                  ("x", (0,), ())]),
                ("conjugated by an argument", conjugated_by_an_argument, [0.7, 1.1, 0.3],
                 [("rx", (), (0.3,)), ("ry", (), (1.4,)), ("rx", (), (-0.3,)),
                  ("x", (0,), ())]),
                ("a UCC block beside an exp_pauli", ucc_block_beside_a_pauli, [0.7],
                 [("x", (), ()), ("rx", (), (half,)), ("x", (0,), ()), ("x", (0,), ()),
                  ("rx", (), (-half,)), ("h", (), ()), ("x", (0,), ()), ("x", (0,), ()),
                  ("h", (), ())])):
            seen = _gates_on(kernel, args, 1 if kernel is not ucc_block_beside_a_pauli else 0)
            ok &= _report(f"{label}: premise", seen == want,
                          "CUDA-Q hands over on the qubit: "
                          + " ".join(f"{name}{list(controls) or ''}"
                                     f"{[float(f'{p:.12g}') for p in params] or ''}"
                                     for name, controls, params in seen))
    finally:
        cudaq.set_target("cuqml")
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    ok &= _held_to_cudaq("a change of basis", basis_change, ab[:2], both)
    ok &= _held_to_cudaq("conjugated by an argument", conjugated_by_an_argument, ab, both)
    return ok & _held_to_cudaq("a UCC block beside an exp_pauli", ucc_block_beside_a_pauli,
                               ab[:1], both)


def check_what_is_still_merged_across() -> bool:
    """Plausible kernels that CUDA-Q hands over merged across a gate on the
    qubit, held to what the rule does: refused by name at every build, on both targets, at
    fp32 and fp64. A re-uploading layer round a controlled X's target: CUDA-Q sums rx(x0)
    into rx(w * x0) past the X, and the two X, which then meet, it leaves out. A QAOA layer
    whose rz stands on a qubit before and after it controls the ZZ term's X: CUDA-Q sums
    rz(g) into rz(0.5 * g) past it. Both answers are CUDA-Q's to give -- the gates commute --
    but the rotations are no longer where they are written, and the angle that arrives is
    not lined up across a gate. The premises are CUDA-Q's: what it hands over on the qubit.
    """
    across = ("is not what is written there, in order",)
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, qubit, want in (
                ("re-uploading round a target", reuploads_round_a_target, [0.7, 1.1], 1,
                 [("rx", (), (0.7 + 1.1 * 0.7,)), ("ry", (), (1.1,))]),
                ("a QAOA layer round a control", qaoa_round_a_control, [0.7, 1.1], 0,
                 [("h", (), ()), ("x", (0,), ()), ("x", (0,), ()), ("rz", (), (0.7 + 0.5 * 0.7,)),
                  ("rx", (), (2.2,))])):
            seen = _gates_on(kernel, args, qubit)
            ok &= _report(f"{label}: premise", seen == want,
                          f"CUDA-Q hands over on qubit {qubit}: "
                          + " ".join(f"{name}{list(controls) or ''}"
                                     f"{[float(f'{p:.12g}') for p in params] or ''}"
                                     for name, controls, params in seen))
    finally:
        cudaq.set_target("cuqml")
    cols = [x[:, 0].double() for x in _both_signs(131, 1, 1)]
    ok &= _refused_everywhere("re-uploading round a target", reuploads_round_a_target, cols,
                              across, builds=6)
    return ok & _refused_everywhere("a QAOA layer round a control", qaoa_round_a_control,
                                    cols, across, builds=6)


def check_generic_path_lined_up() -> bool:
    """Kernels whose every angle is an argument or a constant where CUDA-Q sums constants
    that cancel, or a rotation and its adjoint, into an argument's rotation: refused by
    name at every build, on both targets, at fp32 and fp64.

    Capture reads such an angle as the argument wherever CUDA-Q's sum is its value to the
    last bit at both probes -- every build of ``thirty_three_triples_before_one``,
    one in thirty of ``twelve_pairs_before_one`` -- and nothing was lined up: the kernel
    ran as one rotation at the argument, 2.5e-10 from CUDA-Q's at b = 1e5. Such a kernel is
    now refused where constants that come to whole turns or nothing, or a rotation and its
    adjoint, stand before a rotation of their gate at an argument's angle on their qubit.
    The premises are CUDA-Q's: one rotation for all that is written, at capture's kind of
    row the argument to the last bit, and at 1e5 not.

    What is written before an argument's rotation is read (``check_generic_path_read_through``,
    ``check_constants_nothing_meets``): holding every rotation CUDA-Q hands over to the ones
    written, one for one, wherever one is written at a constant angle or .adj, would refuse
    constants that no argument's rotation meets, and count the gates written with every loop
    unrolled on a first call.
    """
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, qubit, near, far in (
                ("33 triples that cancel before a rotation", thirty_three_triples_before_one,
                 1, [1.7], [98765.4321]),
                ("twelve pairs before a rotation", twelve_pairs_before_one, 0, [1.7, 0.125],
                 [1.7, 98765.4321])):
            at = [[params for name, _, params in _gates_on(kernel, row, qubit)
                   if name == "rx"] for row in (near, far)]
            ok &= _report(f"{label}: premise",
                          [len(seen) for seen in at] == [1, 1] and at[0][0] == (near[0],)
                          and at[1][0] != (far[0],),
                          f"CUDA-Q hands over one rx, at {at[0][0][0]!r} for {near} and "
                          f"{at[1][0][0]!r} for {far}, b first")
    finally:
        cudaq.set_target("cuqml")
    b = torch.tensor([98765.4321, 70000.123, 65537.3, 0.7], dtype=torch.float64)
    c = torch.tensor([1.7, 2.3, 0.9, 1.1], dtype=torch.float64)
    ok &= _refused_everywhere("33 triples that cancel before a rotation",
                              thirty_three_triples_before_one, (b,),
                              ("3 constant rotations written in a row", "come to nothing"),
                              builds=6)
    return ok & _refused_everywhere("twelve pairs before a rotation", twelve_pairs_before_one,
                                    (c, b), ("a rotation and its adjoint at one angle",),
                                    builds=6)


#: An array and a single-precision number captured from Python, which the IR an angle is
#: lifted from does not hold as numbers: the angles two kernels below read.
PHASES = np.array([0.3, -0.2, 0.15])
SCALE32 = np.float32(0.3)
#: A constant a kernel below reads from a list it captured from Python.
ZEROES = [0.0]


@cudaq.kernel
def entangles(q: cudaq.qview):
    """What ``triples_before_a_call`` calls: one controlled X."""
    x.ctrl(q[0], q[1])


@cudaq.kernel
def ninety_six_that_cancel_before_an_element(t: list[float]):
    """96 constants, each a multiple of 2**-51, that come to nothing only
    together -- no row of sixteen or fewer near it -- then a list element read at its
    gate, which CUDA-Q never sums into the rotation before it."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(3.6562308736165505e-11, q[1])
    rx(3.68967079111826e-11, q[1])
    rx(3.6409986137186934e-11, q[1])
    rx(3.795097569536665e-11, q[1])
    rx(2.2101875885027766e-11, q[1])
    rx(3.779643265033883e-11, q[1])
    rx(2.241984375928041e-11, q[1])
    rx(2.2293278334473143e-11, q[1])
    rx(2.3290702699796384e-11, q[1])
    rx(3.7976732869537955e-11, q[1])
    rx(3.772093748466432e-11, q[1])
    rx(2.1942003769481744e-11, q[1])
    rx(2.197575454943035e-11, q[1])
    rx(2.211875127500207e-11, q[1])
    rx(2.2295942869732244e-11, q[1])
    rx(3.742783860616328e-11, q[1])
    rx(3.702238515757017e-11, q[1])
    rx(3.657874003692996e-11, q[1])
    rx(2.334266113734884e-11, q[1])
    rx(3.661604353055736e-11, q[1])
    rx(2.2387869336171207e-11, q[1])
    rx(3.650768576335395e-11, q[1])
    rx(2.3274715488241782e-11, q[1])
    rx(3.658007230455951e-11, q[1])
    rx(3.6513458923082e-11, q[1])
    rx(2.2815971334466667e-11, q[1])
    rx(3.701705608705197e-11, q[1])
    rx(3.736522202757442e-11, q[1])
    rx(2.262723342028039e-11, q[1])
    rx(3.6568081895893556e-11, q[1])
    rx(2.327338322061223e-11, q[1])
    rx(2.289946010591848e-11, q[1])
    rx(2.198818904730615e-11, q[1])
    rx(2.327027459614328e-11, q[1])
    rx(2.2156054768629474e-11, q[1])
    rx(3.666267289759162e-11, q[1])
    rx(3.667199877099847e-11, q[1])
    rx(2.2105428598706567e-11, q[1])
    rx(2.2587709480603735e-11, q[1])
    rx(3.778799495535168e-11, q[1])
    rx(3.7340797121032665e-11, q[1])
    rx(3.692912642350166e-11, q[1])
    rx(2.2966517576605838e-11, q[1])
    rx(2.1875390388004234e-11, q[1])
    rx(3.764855094345876e-11, q[1])
    rx(3.716538188314189e-11, q[1])
    rx(3.707567586275218e-11, q[1])
    rx(2.3423041284331703e-11, q[1])
    rx(-3.61852769970028e-11, q[1])
    rx(-2.0456969451743134e-11, q[1])
    rx(-3.5224267946887267e-11, q[1])
    rx(-3.6060043839825084e-11, q[1])
    rx(-2.1291413077051402e-11, q[1])
    rx(-2.119859843219274e-11, q[1])
    rx(-3.622346866904991e-11, q[1])
    rx(-3.622169231221051e-11, q[1])
    rx(-3.473710208368175e-11, q[1])
    rx(-3.469180498427704e-11, q[1])
    rx(-2.1256330029473247e-11, q[1])
    rx(-3.4995562003814484e-11, q[1])
    rx(-3.595035380499212e-11, q[1])
    rx(-2.0877521933471144e-11, q[1])
    rx(-2.1399770844254817e-11, q[1])
    rx(-2.041655733364678e-11, q[1])
    rx(-3.625366673531971e-11, q[1])
    rx(-2.0554669077910148e-11, q[1])
    rx(-2.071853799634482e-11, q[1])
    rx(-3.5068836723439745e-11, q[1])
    rx(-3.551825500380801e-11, q[1])
    rx(-2.1651569426239803e-11, q[1])
    rx(-3.624522904033256e-11, q[1])
    rx(-2.1514345860396134e-11, q[1])
    rx(-2.0107915332800985e-11, q[1])
    rx(-3.5845992840677354e-11, q[1])
    rx(-3.615907573362165e-11, q[1])
    rx(-2.1580515152663793e-11, q[1])
    rx(-2.0466295325149986e-11, q[1])
    rx(-2.1516566306445384e-11, q[1])
    rx(-3.54409834812941e-11, q[1])
    rx(-2.0579538073661752e-11, q[1])
    rx(-2.1386892257169166e-11, q[1])
    rx(-2.063682558173241e-11, q[1])
    rx(-3.496847256201363e-11, q[1])
    rx(-3.5434322143146346e-11, q[1])
    rx(-3.636069223489358e-11, q[1])
    rx(-3.608047194347819e-11, q[1])
    rx(-3.6337155506771524e-11, q[1])
    rx(-3.467492959430274e-11, q[1])
    rx(-2.1719070986137012e-11, q[1])
    rx(-3.5366820583249137e-11, q[1])
    rx(-2.1585844223181994e-11, q[1])
    rx(-3.568523254671163e-11, q[1])
    rx(-3.607913967584864e-11, q[1])
    rx(-2.142019894790792e-11, q[1])
    rx(-2.1517898574074934e-11, q[1])
    rx(-9.056222438630357e-11, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def forty_that_cancel_before_an_element(t: list[float]):
    """``ninety_six_that_cancel_before_an_element`` with 40 constants."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(2.3099300250351007e-11, q[1])
    rx(2.241540286718191e-11, q[1])
    rx(3.751132737761509e-11, q[1])
    rx(2.333377935315184e-11, q[1])
    rx(2.3313795338708587e-11, q[1])
    rx(3.715427965289564e-11, q[1])
    rx(3.661160263845886e-11, q[1])
    rx(2.241806740244101e-11, q[1])
    rx(3.6777692002942786e-11, q[1])
    rx(2.2513102493348924e-11, q[1])
    rx(3.723510388908835e-11, q[1])
    rx(3.7331027158415964e-11, q[1])
    rx(2.2854607095723622e-11, q[1])
    rx(3.810685100802402e-11, q[1])
    rx(3.667555148467727e-11, q[1])
    rx(3.729594411083781e-11, q[1])
    rx(2.3362645151792094e-11, q[1])
    rx(3.8117953238270275e-11, q[1])
    rx(2.2034818414340407e-11, q[1])
    rx(2.1962875962344697e-11, q[1])
    rx(-3.558042749318702e-11, q[1])
    rx(-2.1386004078749465e-11, q[1])
    rx(-3.5994762725977125e-11, q[1])
    rx(-2.157163336846679e-11, q[1])
    rx(-2.1241230996338345e-11, q[1])
    rx(-3.629274658578652e-11, q[1])
    rx(-3.595790332155957e-11, q[1])
    rx(-3.6135983094709445e-11, q[1])
    rx(-2.1585844223181994e-11, q[1])
    rx(-2.1743495892678766e-11, q[1])
    rx(-2.0392576516314875e-11, q[1])
    rx(-3.518918489930911e-11, q[1])
    rx(-2.1583623777132743e-11, q[1])
    rx(-3.637712353565803e-11, q[1])
    rx(-2.1397106308995717e-11, q[1])
    rx(-3.600986175911203e-11, q[1])
    rx(-2.0752288776293426e-11, q[1])
    rx(-3.5791813957075647e-11, q[1])
    rx(-3.480105092990016e-11, q[1])
    rx(-5.03410646501834e-11, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def ninety_six_about_y_before_an_element(a: float, t: list[float]):
    """The 96 constants about Y, beside an argument read twice."""
    q = cudaq.qvector(2)
    h(q[0])
    ry(a, q[0])
    ry(3.6562308736165505e-11, q[1])
    ry(3.68967079111826e-11, q[1])
    ry(3.6409986137186934e-11, q[1])
    ry(3.795097569536665e-11, q[1])
    ry(2.2101875885027766e-11, q[1])
    ry(3.779643265033883e-11, q[1])
    ry(2.241984375928041e-11, q[1])
    ry(2.2293278334473143e-11, q[1])
    ry(2.3290702699796384e-11, q[1])
    ry(3.7976732869537955e-11, q[1])
    ry(3.772093748466432e-11, q[1])
    ry(2.1942003769481744e-11, q[1])
    ry(2.197575454943035e-11, q[1])
    ry(2.211875127500207e-11, q[1])
    ry(2.2295942869732244e-11, q[1])
    ry(3.742783860616328e-11, q[1])
    ry(3.702238515757017e-11, q[1])
    ry(3.657874003692996e-11, q[1])
    ry(2.334266113734884e-11, q[1])
    ry(3.661604353055736e-11, q[1])
    ry(2.2387869336171207e-11, q[1])
    ry(3.650768576335395e-11, q[1])
    ry(2.3274715488241782e-11, q[1])
    ry(3.658007230455951e-11, q[1])
    ry(3.6513458923082e-11, q[1])
    ry(2.2815971334466667e-11, q[1])
    ry(3.701705608705197e-11, q[1])
    ry(3.736522202757442e-11, q[1])
    ry(2.262723342028039e-11, q[1])
    ry(3.6568081895893556e-11, q[1])
    ry(2.327338322061223e-11, q[1])
    ry(2.289946010591848e-11, q[1])
    ry(2.198818904730615e-11, q[1])
    ry(2.327027459614328e-11, q[1])
    ry(2.2156054768629474e-11, q[1])
    ry(3.666267289759162e-11, q[1])
    ry(3.667199877099847e-11, q[1])
    ry(2.2105428598706567e-11, q[1])
    ry(2.2587709480603735e-11, q[1])
    ry(3.778799495535168e-11, q[1])
    ry(3.7340797121032665e-11, q[1])
    ry(3.692912642350166e-11, q[1])
    ry(2.2966517576605838e-11, q[1])
    ry(2.1875390388004234e-11, q[1])
    ry(3.764855094345876e-11, q[1])
    ry(3.716538188314189e-11, q[1])
    ry(3.707567586275218e-11, q[1])
    ry(2.3423041284331703e-11, q[1])
    ry(-3.61852769970028e-11, q[1])
    ry(-2.0456969451743134e-11, q[1])
    ry(-3.5224267946887267e-11, q[1])
    ry(-3.6060043839825084e-11, q[1])
    ry(-2.1291413077051402e-11, q[1])
    ry(-2.119859843219274e-11, q[1])
    ry(-3.622346866904991e-11, q[1])
    ry(-3.622169231221051e-11, q[1])
    ry(-3.473710208368175e-11, q[1])
    ry(-3.469180498427704e-11, q[1])
    ry(-2.1256330029473247e-11, q[1])
    ry(-3.4995562003814484e-11, q[1])
    ry(-3.595035380499212e-11, q[1])
    ry(-2.0877521933471144e-11, q[1])
    ry(-2.1399770844254817e-11, q[1])
    ry(-2.041655733364678e-11, q[1])
    ry(-3.625366673531971e-11, q[1])
    ry(-2.0554669077910148e-11, q[1])
    ry(-2.071853799634482e-11, q[1])
    ry(-3.5068836723439745e-11, q[1])
    ry(-3.551825500380801e-11, q[1])
    ry(-2.1651569426239803e-11, q[1])
    ry(-3.624522904033256e-11, q[1])
    ry(-2.1514345860396134e-11, q[1])
    ry(-2.0107915332800985e-11, q[1])
    ry(-3.5845992840677354e-11, q[1])
    ry(-3.615907573362165e-11, q[1])
    ry(-2.1580515152663793e-11, q[1])
    ry(-2.0466295325149986e-11, q[1])
    ry(-2.1516566306445384e-11, q[1])
    ry(-3.54409834812941e-11, q[1])
    ry(-2.0579538073661752e-11, q[1])
    ry(-2.1386892257169166e-11, q[1])
    ry(-2.063682558173241e-11, q[1])
    ry(-3.496847256201363e-11, q[1])
    ry(-3.5434322143146346e-11, q[1])
    ry(-3.636069223489358e-11, q[1])
    ry(-3.608047194347819e-11, q[1])
    ry(-3.6337155506771524e-11, q[1])
    ry(-3.467492959430274e-11, q[1])
    ry(-2.1719070986137012e-11, q[1])
    ry(-3.5366820583249137e-11, q[1])
    ry(-2.1585844223181994e-11, q[1])
    ry(-3.568523254671163e-11, q[1])
    ry(-3.607913967584864e-11, q[1])
    ry(-2.142019894790792e-11, q[1])
    ry(-2.1517898574074934e-11, q[1])
    ry(-9.056222438630357e-11, q[1])
    ry(t[0], q[1])
    x.ctrl(q[0], q[1])
    rz(a, q[1])


@cudaq.kernel
def ninety_six_about_z_before_an_element(t: list[float]):
    """The 96 constants about Z, on a qubit turned by an h."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(3.6562308736165505e-11, q[1])
    rz(3.68967079111826e-11, q[1])
    rz(3.6409986137186934e-11, q[1])
    rz(3.795097569536665e-11, q[1])
    rz(2.2101875885027766e-11, q[1])
    rz(3.779643265033883e-11, q[1])
    rz(2.241984375928041e-11, q[1])
    rz(2.2293278334473143e-11, q[1])
    rz(2.3290702699796384e-11, q[1])
    rz(3.7976732869537955e-11, q[1])
    rz(3.772093748466432e-11, q[1])
    rz(2.1942003769481744e-11, q[1])
    rz(2.197575454943035e-11, q[1])
    rz(2.211875127500207e-11, q[1])
    rz(2.2295942869732244e-11, q[1])
    rz(3.742783860616328e-11, q[1])
    rz(3.702238515757017e-11, q[1])
    rz(3.657874003692996e-11, q[1])
    rz(2.334266113734884e-11, q[1])
    rz(3.661604353055736e-11, q[1])
    rz(2.2387869336171207e-11, q[1])
    rz(3.650768576335395e-11, q[1])
    rz(2.3274715488241782e-11, q[1])
    rz(3.658007230455951e-11, q[1])
    rz(3.6513458923082e-11, q[1])
    rz(2.2815971334466667e-11, q[1])
    rz(3.701705608705197e-11, q[1])
    rz(3.736522202757442e-11, q[1])
    rz(2.262723342028039e-11, q[1])
    rz(3.6568081895893556e-11, q[1])
    rz(2.327338322061223e-11, q[1])
    rz(2.289946010591848e-11, q[1])
    rz(2.198818904730615e-11, q[1])
    rz(2.327027459614328e-11, q[1])
    rz(2.2156054768629474e-11, q[1])
    rz(3.666267289759162e-11, q[1])
    rz(3.667199877099847e-11, q[1])
    rz(2.2105428598706567e-11, q[1])
    rz(2.2587709480603735e-11, q[1])
    rz(3.778799495535168e-11, q[1])
    rz(3.7340797121032665e-11, q[1])
    rz(3.692912642350166e-11, q[1])
    rz(2.2966517576605838e-11, q[1])
    rz(2.1875390388004234e-11, q[1])
    rz(3.764855094345876e-11, q[1])
    rz(3.716538188314189e-11, q[1])
    rz(3.707567586275218e-11, q[1])
    rz(2.3423041284331703e-11, q[1])
    rz(-3.61852769970028e-11, q[1])
    rz(-2.0456969451743134e-11, q[1])
    rz(-3.5224267946887267e-11, q[1])
    rz(-3.6060043839825084e-11, q[1])
    rz(-2.1291413077051402e-11, q[1])
    rz(-2.119859843219274e-11, q[1])
    rz(-3.622346866904991e-11, q[1])
    rz(-3.622169231221051e-11, q[1])
    rz(-3.473710208368175e-11, q[1])
    rz(-3.469180498427704e-11, q[1])
    rz(-2.1256330029473247e-11, q[1])
    rz(-3.4995562003814484e-11, q[1])
    rz(-3.595035380499212e-11, q[1])
    rz(-2.0877521933471144e-11, q[1])
    rz(-2.1399770844254817e-11, q[1])
    rz(-2.041655733364678e-11, q[1])
    rz(-3.625366673531971e-11, q[1])
    rz(-2.0554669077910148e-11, q[1])
    rz(-2.071853799634482e-11, q[1])
    rz(-3.5068836723439745e-11, q[1])
    rz(-3.551825500380801e-11, q[1])
    rz(-2.1651569426239803e-11, q[1])
    rz(-3.624522904033256e-11, q[1])
    rz(-2.1514345860396134e-11, q[1])
    rz(-2.0107915332800985e-11, q[1])
    rz(-3.5845992840677354e-11, q[1])
    rz(-3.615907573362165e-11, q[1])
    rz(-2.1580515152663793e-11, q[1])
    rz(-2.0466295325149986e-11, q[1])
    rz(-2.1516566306445384e-11, q[1])
    rz(-3.54409834812941e-11, q[1])
    rz(-2.0579538073661752e-11, q[1])
    rz(-2.1386892257169166e-11, q[1])
    rz(-2.063682558173241e-11, q[1])
    rz(-3.496847256201363e-11, q[1])
    rz(-3.5434322143146346e-11, q[1])
    rz(-3.636069223489358e-11, q[1])
    rz(-3.608047194347819e-11, q[1])
    rz(-3.6337155506771524e-11, q[1])
    rz(-3.467492959430274e-11, q[1])
    rz(-2.1719070986137012e-11, q[1])
    rz(-3.5366820583249137e-11, q[1])
    rz(-2.1585844223181994e-11, q[1])
    rz(-3.568523254671163e-11, q[1])
    rz(-3.607913967584864e-11, q[1])
    rz(-2.142019894790792e-11, q[1])
    rz(-2.1517898574074934e-11, q[1])
    rz(-9.056222438630357e-11, q[1])
    rz(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def ninety_six_of_r1_before_an_element(t: list[float]):
    """The 96 constants of r1, between two h."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    r1(3.6562308736165505e-11, q[1])
    r1(3.68967079111826e-11, q[1])
    r1(3.6409986137186934e-11, q[1])
    r1(3.795097569536665e-11, q[1])
    r1(2.2101875885027766e-11, q[1])
    r1(3.779643265033883e-11, q[1])
    r1(2.241984375928041e-11, q[1])
    r1(2.2293278334473143e-11, q[1])
    r1(2.3290702699796384e-11, q[1])
    r1(3.7976732869537955e-11, q[1])
    r1(3.772093748466432e-11, q[1])
    r1(2.1942003769481744e-11, q[1])
    r1(2.197575454943035e-11, q[1])
    r1(2.211875127500207e-11, q[1])
    r1(2.2295942869732244e-11, q[1])
    r1(3.742783860616328e-11, q[1])
    r1(3.702238515757017e-11, q[1])
    r1(3.657874003692996e-11, q[1])
    r1(2.334266113734884e-11, q[1])
    r1(3.661604353055736e-11, q[1])
    r1(2.2387869336171207e-11, q[1])
    r1(3.650768576335395e-11, q[1])
    r1(2.3274715488241782e-11, q[1])
    r1(3.658007230455951e-11, q[1])
    r1(3.6513458923082e-11, q[1])
    r1(2.2815971334466667e-11, q[1])
    r1(3.701705608705197e-11, q[1])
    r1(3.736522202757442e-11, q[1])
    r1(2.262723342028039e-11, q[1])
    r1(3.6568081895893556e-11, q[1])
    r1(2.327338322061223e-11, q[1])
    r1(2.289946010591848e-11, q[1])
    r1(2.198818904730615e-11, q[1])
    r1(2.327027459614328e-11, q[1])
    r1(2.2156054768629474e-11, q[1])
    r1(3.666267289759162e-11, q[1])
    r1(3.667199877099847e-11, q[1])
    r1(2.2105428598706567e-11, q[1])
    r1(2.2587709480603735e-11, q[1])
    r1(3.778799495535168e-11, q[1])
    r1(3.7340797121032665e-11, q[1])
    r1(3.692912642350166e-11, q[1])
    r1(2.2966517576605838e-11, q[1])
    r1(2.1875390388004234e-11, q[1])
    r1(3.764855094345876e-11, q[1])
    r1(3.716538188314189e-11, q[1])
    r1(3.707567586275218e-11, q[1])
    r1(2.3423041284331703e-11, q[1])
    r1(-3.61852769970028e-11, q[1])
    r1(-2.0456969451743134e-11, q[1])
    r1(-3.5224267946887267e-11, q[1])
    r1(-3.6060043839825084e-11, q[1])
    r1(-2.1291413077051402e-11, q[1])
    r1(-2.119859843219274e-11, q[1])
    r1(-3.622346866904991e-11, q[1])
    r1(-3.622169231221051e-11, q[1])
    r1(-3.473710208368175e-11, q[1])
    r1(-3.469180498427704e-11, q[1])
    r1(-2.1256330029473247e-11, q[1])
    r1(-3.4995562003814484e-11, q[1])
    r1(-3.595035380499212e-11, q[1])
    r1(-2.0877521933471144e-11, q[1])
    r1(-2.1399770844254817e-11, q[1])
    r1(-2.041655733364678e-11, q[1])
    r1(-3.625366673531971e-11, q[1])
    r1(-2.0554669077910148e-11, q[1])
    r1(-2.071853799634482e-11, q[1])
    r1(-3.5068836723439745e-11, q[1])
    r1(-3.551825500380801e-11, q[1])
    r1(-2.1651569426239803e-11, q[1])
    r1(-3.624522904033256e-11, q[1])
    r1(-2.1514345860396134e-11, q[1])
    r1(-2.0107915332800985e-11, q[1])
    r1(-3.5845992840677354e-11, q[1])
    r1(-3.615907573362165e-11, q[1])
    r1(-2.1580515152663793e-11, q[1])
    r1(-2.0466295325149986e-11, q[1])
    r1(-2.1516566306445384e-11, q[1])
    r1(-3.54409834812941e-11, q[1])
    r1(-2.0579538073661752e-11, q[1])
    r1(-2.1386892257169166e-11, q[1])
    r1(-2.063682558173241e-11, q[1])
    r1(-3.496847256201363e-11, q[1])
    r1(-3.5434322143146346e-11, q[1])
    r1(-3.636069223489358e-11, q[1])
    r1(-3.608047194347819e-11, q[1])
    r1(-3.6337155506771524e-11, q[1])
    r1(-3.467492959430274e-11, q[1])
    r1(-2.1719070986137012e-11, q[1])
    r1(-3.5366820583249137e-11, q[1])
    r1(-2.1585844223181994e-11, q[1])
    r1(-3.568523254671163e-11, q[1])
    r1(-3.607913967584864e-11, q[1])
    r1(-2.142019894790792e-11, q[1])
    r1(-2.1517898574074934e-11, q[1])
    r1(-9.056222438630357e-11, q[1])
    r1(t[0], q[1])
    x.ctrl(q[0], q[1])
    h(q[1])


@cudaq.kernel
def ninety_six_under_a_control_before_an_element(t: list[float]):
    """The 96 constants of rx under a control."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rx.ctrl(3.6562308736165505e-11, q[0], q[1])
    rx.ctrl(3.68967079111826e-11, q[0], q[1])
    rx.ctrl(3.6409986137186934e-11, q[0], q[1])
    rx.ctrl(3.795097569536665e-11, q[0], q[1])
    rx.ctrl(2.2101875885027766e-11, q[0], q[1])
    rx.ctrl(3.779643265033883e-11, q[0], q[1])
    rx.ctrl(2.241984375928041e-11, q[0], q[1])
    rx.ctrl(2.2293278334473143e-11, q[0], q[1])
    rx.ctrl(2.3290702699796384e-11, q[0], q[1])
    rx.ctrl(3.7976732869537955e-11, q[0], q[1])
    rx.ctrl(3.772093748466432e-11, q[0], q[1])
    rx.ctrl(2.1942003769481744e-11, q[0], q[1])
    rx.ctrl(2.197575454943035e-11, q[0], q[1])
    rx.ctrl(2.211875127500207e-11, q[0], q[1])
    rx.ctrl(2.2295942869732244e-11, q[0], q[1])
    rx.ctrl(3.742783860616328e-11, q[0], q[1])
    rx.ctrl(3.702238515757017e-11, q[0], q[1])
    rx.ctrl(3.657874003692996e-11, q[0], q[1])
    rx.ctrl(2.334266113734884e-11, q[0], q[1])
    rx.ctrl(3.661604353055736e-11, q[0], q[1])
    rx.ctrl(2.2387869336171207e-11, q[0], q[1])
    rx.ctrl(3.650768576335395e-11, q[0], q[1])
    rx.ctrl(2.3274715488241782e-11, q[0], q[1])
    rx.ctrl(3.658007230455951e-11, q[0], q[1])
    rx.ctrl(3.6513458923082e-11, q[0], q[1])
    rx.ctrl(2.2815971334466667e-11, q[0], q[1])
    rx.ctrl(3.701705608705197e-11, q[0], q[1])
    rx.ctrl(3.736522202757442e-11, q[0], q[1])
    rx.ctrl(2.262723342028039e-11, q[0], q[1])
    rx.ctrl(3.6568081895893556e-11, q[0], q[1])
    rx.ctrl(2.327338322061223e-11, q[0], q[1])
    rx.ctrl(2.289946010591848e-11, q[0], q[1])
    rx.ctrl(2.198818904730615e-11, q[0], q[1])
    rx.ctrl(2.327027459614328e-11, q[0], q[1])
    rx.ctrl(2.2156054768629474e-11, q[0], q[1])
    rx.ctrl(3.666267289759162e-11, q[0], q[1])
    rx.ctrl(3.667199877099847e-11, q[0], q[1])
    rx.ctrl(2.2105428598706567e-11, q[0], q[1])
    rx.ctrl(2.2587709480603735e-11, q[0], q[1])
    rx.ctrl(3.778799495535168e-11, q[0], q[1])
    rx.ctrl(3.7340797121032665e-11, q[0], q[1])
    rx.ctrl(3.692912642350166e-11, q[0], q[1])
    rx.ctrl(2.2966517576605838e-11, q[0], q[1])
    rx.ctrl(2.1875390388004234e-11, q[0], q[1])
    rx.ctrl(3.764855094345876e-11, q[0], q[1])
    rx.ctrl(3.716538188314189e-11, q[0], q[1])
    rx.ctrl(3.707567586275218e-11, q[0], q[1])
    rx.ctrl(2.3423041284331703e-11, q[0], q[1])
    rx.ctrl(-3.61852769970028e-11, q[0], q[1])
    rx.ctrl(-2.0456969451743134e-11, q[0], q[1])
    rx.ctrl(-3.5224267946887267e-11, q[0], q[1])
    rx.ctrl(-3.6060043839825084e-11, q[0], q[1])
    rx.ctrl(-2.1291413077051402e-11, q[0], q[1])
    rx.ctrl(-2.119859843219274e-11, q[0], q[1])
    rx.ctrl(-3.622346866904991e-11, q[0], q[1])
    rx.ctrl(-3.622169231221051e-11, q[0], q[1])
    rx.ctrl(-3.473710208368175e-11, q[0], q[1])
    rx.ctrl(-3.469180498427704e-11, q[0], q[1])
    rx.ctrl(-2.1256330029473247e-11, q[0], q[1])
    rx.ctrl(-3.4995562003814484e-11, q[0], q[1])
    rx.ctrl(-3.595035380499212e-11, q[0], q[1])
    rx.ctrl(-2.0877521933471144e-11, q[0], q[1])
    rx.ctrl(-2.1399770844254817e-11, q[0], q[1])
    rx.ctrl(-2.041655733364678e-11, q[0], q[1])
    rx.ctrl(-3.625366673531971e-11, q[0], q[1])
    rx.ctrl(-2.0554669077910148e-11, q[0], q[1])
    rx.ctrl(-2.071853799634482e-11, q[0], q[1])
    rx.ctrl(-3.5068836723439745e-11, q[0], q[1])
    rx.ctrl(-3.551825500380801e-11, q[0], q[1])
    rx.ctrl(-2.1651569426239803e-11, q[0], q[1])
    rx.ctrl(-3.624522904033256e-11, q[0], q[1])
    rx.ctrl(-2.1514345860396134e-11, q[0], q[1])
    rx.ctrl(-2.0107915332800985e-11, q[0], q[1])
    rx.ctrl(-3.5845992840677354e-11, q[0], q[1])
    rx.ctrl(-3.615907573362165e-11, q[0], q[1])
    rx.ctrl(-2.1580515152663793e-11, q[0], q[1])
    rx.ctrl(-2.0466295325149986e-11, q[0], q[1])
    rx.ctrl(-2.1516566306445384e-11, q[0], q[1])
    rx.ctrl(-3.54409834812941e-11, q[0], q[1])
    rx.ctrl(-2.0579538073661752e-11, q[0], q[1])
    rx.ctrl(-2.1386892257169166e-11, q[0], q[1])
    rx.ctrl(-2.063682558173241e-11, q[0], q[1])
    rx.ctrl(-3.496847256201363e-11, q[0], q[1])
    rx.ctrl(-3.5434322143146346e-11, q[0], q[1])
    rx.ctrl(-3.636069223489358e-11, q[0], q[1])
    rx.ctrl(-3.608047194347819e-11, q[0], q[1])
    rx.ctrl(-3.6337155506771524e-11, q[0], q[1])
    rx.ctrl(-3.467492959430274e-11, q[0], q[1])
    rx.ctrl(-2.1719070986137012e-11, q[0], q[1])
    rx.ctrl(-3.5366820583249137e-11, q[0], q[1])
    rx.ctrl(-2.1585844223181994e-11, q[0], q[1])
    rx.ctrl(-3.568523254671163e-11, q[0], q[1])
    rx.ctrl(-3.607913967584864e-11, q[0], q[1])
    rx.ctrl(-2.142019894790792e-11, q[0], q[1])
    rx.ctrl(-2.1517898574074934e-11, q[0], q[1])
    rx.ctrl(-9.056222438630357e-11, q[0], q[1])
    rx.ctrl(t[0], q[0], q[1])
    h(q[0])


@cudaq.kernel
def seventeen_that_cancel_before_an_element(t: list[float]):
    """Seventeen constants that cancel only together, at
    sizes up to four, then a list element read at its gate."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(4.069639501856589, q[1])
    rx(1.6923576320504683, q[1])
    rx(-1.7134472531888543, q[1])
    rx(1.7931494554846932, q[1])
    rx(-2.6164425356218866, q[1])
    rx(-1.3207362141562602, q[1])
    rx(-1.9766130913468987, q[1])
    rx(-0.5182960846100144, q[1])
    rx(-1.0851225070907862, q[1])
    rx(-1.0997950721311938, q[1])
    rx(1.2592180638297226, q[1])
    rx(0.8350131922627124, q[1])
    rx(2.029016138126944, q[1])
    rx(-0.3769579500120326, q[1])
    rx(-2.409916665299786, q[1])
    rx(1.894897356017423, q[1])
    rx(-0.4559639661708399, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def forty_between_two_elements(t: list[float]):
    """A list element, the forty constants, and another element."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(t[1], q[1])
    rx(2.3099300250351007e-11, q[1])
    rx(2.241540286718191e-11, q[1])
    rx(3.751132737761509e-11, q[1])
    rx(2.333377935315184e-11, q[1])
    rx(2.3313795338708587e-11, q[1])
    rx(3.715427965289564e-11, q[1])
    rx(3.661160263845886e-11, q[1])
    rx(2.241806740244101e-11, q[1])
    rx(3.6777692002942786e-11, q[1])
    rx(2.2513102493348924e-11, q[1])
    rx(3.723510388908835e-11, q[1])
    rx(3.7331027158415964e-11, q[1])
    rx(2.2854607095723622e-11, q[1])
    rx(3.810685100802402e-11, q[1])
    rx(3.667555148467727e-11, q[1])
    rx(3.729594411083781e-11, q[1])
    rx(2.3362645151792094e-11, q[1])
    rx(3.8117953238270275e-11, q[1])
    rx(2.2034818414340407e-11, q[1])
    rx(2.1962875962344697e-11, q[1])
    rx(-3.558042749318702e-11, q[1])
    rx(-2.1386004078749465e-11, q[1])
    rx(-3.5994762725977125e-11, q[1])
    rx(-2.157163336846679e-11, q[1])
    rx(-2.1241230996338345e-11, q[1])
    rx(-3.629274658578652e-11, q[1])
    rx(-3.595790332155957e-11, q[1])
    rx(-3.6135983094709445e-11, q[1])
    rx(-2.1585844223181994e-11, q[1])
    rx(-2.1743495892678766e-11, q[1])
    rx(-2.0392576516314875e-11, q[1])
    rx(-3.518918489930911e-11, q[1])
    rx(-2.1583623777132743e-11, q[1])
    rx(-3.637712353565803e-11, q[1])
    rx(-2.1397106308995717e-11, q[1])
    rx(-3.600986175911203e-11, q[1])
    rx(-2.0752288776293426e-11, q[1])
    rx(-3.5791813957075647e-11, q[1])
    rx(-3.480105092990016e-11, q[1])
    rx(-5.03410646501834e-11, q[1])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def ninety_six_before_an_input(theta: list[float]):
    """A layer: the 96 constants before its input, a weight after."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(3.6562308736165505e-11, q[1])
    rx(3.68967079111826e-11, q[1])
    rx(3.6409986137186934e-11, q[1])
    rx(3.795097569536665e-11, q[1])
    rx(2.2101875885027766e-11, q[1])
    rx(3.779643265033883e-11, q[1])
    rx(2.241984375928041e-11, q[1])
    rx(2.2293278334473143e-11, q[1])
    rx(2.3290702699796384e-11, q[1])
    rx(3.7976732869537955e-11, q[1])
    rx(3.772093748466432e-11, q[1])
    rx(2.1942003769481744e-11, q[1])
    rx(2.197575454943035e-11, q[1])
    rx(2.211875127500207e-11, q[1])
    rx(2.2295942869732244e-11, q[1])
    rx(3.742783860616328e-11, q[1])
    rx(3.702238515757017e-11, q[1])
    rx(3.657874003692996e-11, q[1])
    rx(2.334266113734884e-11, q[1])
    rx(3.661604353055736e-11, q[1])
    rx(2.2387869336171207e-11, q[1])
    rx(3.650768576335395e-11, q[1])
    rx(2.3274715488241782e-11, q[1])
    rx(3.658007230455951e-11, q[1])
    rx(3.6513458923082e-11, q[1])
    rx(2.2815971334466667e-11, q[1])
    rx(3.701705608705197e-11, q[1])
    rx(3.736522202757442e-11, q[1])
    rx(2.262723342028039e-11, q[1])
    rx(3.6568081895893556e-11, q[1])
    rx(2.327338322061223e-11, q[1])
    rx(2.289946010591848e-11, q[1])
    rx(2.198818904730615e-11, q[1])
    rx(2.327027459614328e-11, q[1])
    rx(2.2156054768629474e-11, q[1])
    rx(3.666267289759162e-11, q[1])
    rx(3.667199877099847e-11, q[1])
    rx(2.2105428598706567e-11, q[1])
    rx(2.2587709480603735e-11, q[1])
    rx(3.778799495535168e-11, q[1])
    rx(3.7340797121032665e-11, q[1])
    rx(3.692912642350166e-11, q[1])
    rx(2.2966517576605838e-11, q[1])
    rx(2.1875390388004234e-11, q[1])
    rx(3.764855094345876e-11, q[1])
    rx(3.716538188314189e-11, q[1])
    rx(3.707567586275218e-11, q[1])
    rx(2.3423041284331703e-11, q[1])
    rx(-3.61852769970028e-11, q[1])
    rx(-2.0456969451743134e-11, q[1])
    rx(-3.5224267946887267e-11, q[1])
    rx(-3.6060043839825084e-11, q[1])
    rx(-2.1291413077051402e-11, q[1])
    rx(-2.119859843219274e-11, q[1])
    rx(-3.622346866904991e-11, q[1])
    rx(-3.622169231221051e-11, q[1])
    rx(-3.473710208368175e-11, q[1])
    rx(-3.469180498427704e-11, q[1])
    rx(-2.1256330029473247e-11, q[1])
    rx(-3.4995562003814484e-11, q[1])
    rx(-3.595035380499212e-11, q[1])
    rx(-2.0877521933471144e-11, q[1])
    rx(-2.1399770844254817e-11, q[1])
    rx(-2.041655733364678e-11, q[1])
    rx(-3.625366673531971e-11, q[1])
    rx(-2.0554669077910148e-11, q[1])
    rx(-2.071853799634482e-11, q[1])
    rx(-3.5068836723439745e-11, q[1])
    rx(-3.551825500380801e-11, q[1])
    rx(-2.1651569426239803e-11, q[1])
    rx(-3.624522904033256e-11, q[1])
    rx(-2.1514345860396134e-11, q[1])
    rx(-2.0107915332800985e-11, q[1])
    rx(-3.5845992840677354e-11, q[1])
    rx(-3.615907573362165e-11, q[1])
    rx(-2.1580515152663793e-11, q[1])
    rx(-2.0466295325149986e-11, q[1])
    rx(-2.1516566306445384e-11, q[1])
    rx(-3.54409834812941e-11, q[1])
    rx(-2.0579538073661752e-11, q[1])
    rx(-2.1386892257169166e-11, q[1])
    rx(-2.063682558173241e-11, q[1])
    rx(-3.496847256201363e-11, q[1])
    rx(-3.5434322143146346e-11, q[1])
    rx(-3.636069223489358e-11, q[1])
    rx(-3.608047194347819e-11, q[1])
    rx(-3.6337155506771524e-11, q[1])
    rx(-3.467492959430274e-11, q[1])
    rx(-2.1719070986137012e-11, q[1])
    rx(-3.5366820583249137e-11, q[1])
    rx(-2.1585844223181994e-11, q[1])
    rx(-3.568523254671163e-11, q[1])
    rx(-3.607913967584864e-11, q[1])
    rx(-2.142019894790792e-11, q[1])
    rx(-2.1517898574074934e-11, q[1])
    rx(-9.056222438630357e-11, q[1])
    rx(theta[0], q[1])
    x.ctrl(q[0], q[1])
    ry(theta[1], q[0])


@cudaq.kernel
def triples_before_a_call(b: float):
    """33 triples of constants that cancel, written out, then a rotation at
    an argument, then a kernel it calls, which CUDA-Q hands over in its place."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    entangles(q)


@cudaq.kernel
def triples_beside_a_loop_and_a_captured_array(b: float, t: list[float]):
    """The triples beside a loop of 60 turns and an angle read from a NumPy
    array captured from Python."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(60):
        ry(t[i], q[0])
    rz(PHASES[0], q[0])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_beside_a_loop_and_a_narrow_scalar(b: float, t: list[float]):
    """``triples_beside_a_loop_and_a_captured_array`` with a captured
    np.float32 where it reads the array."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(60):
        ry(t[i], q[0])
    rz(SCALE32, q[0])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_after_ancillas_in_a_loop(b: float):
    """An ancilla allocated in a loop of two, which leaves a scope in the
    IR, then the triples and a rotation at an argument."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(2):
        anc = cudaq.qubit()
        ry(0.25, anc)
        x.ctrl(anc, q[0])
        ry(-0.25, anc)
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_zero_from_a_list_before_one(b: float):
    """A zero read from a list captured from Python, before a rotation at an argument:
    CUDA-Q hands over one rotation for the two."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(ZEROES[0], q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def no_turn() -> float:
    """A called kernel that returns a zero, and measures nothing."""
    return 0.0


@cudaq.kernel
def a_returned_zero_before_one(b: float):
    """The zero a called kernel returns, before a rotation at an argument: CUDA-Q hands over
    one rotation for the two."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(no_turn(), q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_round_an_uncounted_loop(b: float):
    """A loop CUDA-Q cannot count -- a ``while`` on a float -- with a rotation in it, then
    three constants that cancel and a rotation at an argument, about the same axis."""
    q = cudaq.qvector(2)
    h(q[0])
    i = 0
    while i < 2.0:
        rx(0.5, q[1])
        i += 1
    rx(8.731237954862081e-12, q[1])
    rx(8.731237954862081e-12, q[1])
    rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def zero_beside_an_element(theta: list[float]):
    """rz(0.0) alone on its qubit, before an ry at an element."""
    q = cudaq.qvector(2)
    rx(theta[0], q[0])
    rz(0.0, q[1])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_pair_on_another_gate(theta: list[float]):
    """rz(pi/3) and rz(-pi/3), nothing but each other between them,
    before an ry at an element."""
    q = cudaq.qvector(2)
    rx(theta[0], q[0])
    h(q[1])
    rz(np.pi / 3, q[1])
    rz(-np.pi / 3, q[1])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def constants_alone(a: float):
    """4 pi of rx before an ry, a pair of rx that cancel before
    another ry, and two rz that meet, every rotation of their gate a constant."""
    q = cudaq.qvector(2)
    rx(4.0 * np.pi, q[0])
    ry(a, q[0])
    rx(0.1, q[1])
    rx(-0.1, q[1])
    ry(a, q[1])
    rz(0.25, q[0])
    rz(0.5, q[0])


@cudaq.kernel
def offset_before_each_element(theta: list[float]):
    """A constant ry on the register, then an rx at an element on
    each qubit, which CUDA-Q hands over one for one."""
    q = cudaq.qvector(4)
    ry(np.pi / 4, q)
    for i in range(4):
        rx(theta[i], q[i])
    x.ctrl(q[0], q[1])
    x.ctrl(q[2], q[3])


@cudaq.kernel
def offset_beside_a_long_loop(theta: list[float]):
    """A constant ry, then 400 rx at elements in a loop CUDA-Q's
    default bound leaves whole, handed over one for one."""
    q = cudaq.qvector(4)
    ry(np.pi / 4, q[0])
    for i in range(100):
        for j in range(4):
            rx(theta[4 * i + j], q[j])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_h_beside(a: float, b: float):
    """Two h on a qubit no rotation acts on, which CUDA-Q leaves
    out, beside two rx that meet on another."""
    q = cudaq.qvector(2)
    x(q[0])
    h(q[0])
    h(q[0])
    rx(2.0 * a, q[1])
    rx(b, q[1])


@cudaq.kernel
def s_undone_beside(a: float, b: float):
    """s and s undone on a qubit no rotation acts on."""
    q = cudaq.qvector(2)
    h(q[0])
    s(q[0])
    s.adj(q[0])
    rx(2.0 * a, q[1])
    rx(b, q[1])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def a_term_across_a_control(a: float, b: float, t: list[float]):
    """relu(-t0), read at its gate after rx(a), then the
    qubit a controlled X's target, which commutes with rx, then rx(b)."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    rx(np.sqrt(t[0] * t[0]) - t[0], q[1])
    x.ctrl(q[0], q[1])
    rx(b, q[1])
    ry(0.4, q[1])


@cudaq.kernel
def a_term_across_a_control_of_an_rz(a: float, b: float, t: list[float]):
    """The same on an rz line, round the qubit controlling an
    X, which commutes with rz."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    rz(a, q[0])
    rz(np.sqrt(t[0] * t[0]) - t[0], q[0])
    x.ctrl(q[0], q[1])
    rz(b, q[0])
    rx(0.4, q[0])


@cudaq.kernel
def undone_round_an_element(a: float, c: float, t: list[float]):
    """rx(c), rx at a list element, rx(c) undone, on one
    qubit; two ry that meet on another."""
    q = cudaq.qvector(2)
    h(q[1])
    rx(c, q[1])
    rx(t[0], q[1])
    rx.adj(c, q[1])
    ry(2.0 * a, q[0])
    ry(0.3, q[0])
    x.ctrl(q[0], q[1])


def _layered(inputs: int, weights: int):
    """A call for ``_refused_everywhere`` that builds a TorchLayer of the fresh build, on the
    first ``inputs`` columns of the block it is handed, and runs it forward and backward."""
    def forward(fresh, args):
        layer = cuqml.TorchLayer(fresh, (weights,), [H2]).cuda().to(args[0].dtype)
        layer(args[0][:, :inputs]).sum().backward()
    return forward


def _alone(kernel, args, qubit: int, gate: str, controls: tuple, want: list) -> tuple:
    """What CUDA-Q hands over of ``gate`` under ``controls`` on ``qubit``, at ``args``,
    against ``want``: the angles, and whether they are those."""
    seen = [params[0] for name, under, params in _gates_on(kernel, args, qubit)
            if name == gate and under == controls]
    return seen, seen == want


def check_rows_of_any_length() -> bool:
    """Constants that come to nothing only in a row longer than sixteen -- 96, 40, 17 --
    before a rotation of their gate at a list element read at its gate: refused by name at
    every build, on both targets, at fp32 and fp64 -- about X, Y and Z, of r1, under a
    control, between two elements, and in a layer, forward and backward.

    CUDA-Q drops such a row where the rotation after it is one it never sums into the one
    before, and every angle of the kernel then reads as an argument or a constant. Rows were
    told no more than sixteen long, so these were not, and the lining-up read the dropped
    row into the element's run: the element's value to the last bit at capture's probes,
    and up to 5e-10 from it at rows near 1e5, where CUDA-Q hands the element over as it is.
    Rows of any length are told now, summed as CUDA-Q sums them, and the generic path
    refuses a kernel where one stands before an argument's rotation. The premises are
    CUDA-Q's: at a row near 1e5 it hands over the line's rotations at the elements' values,
    the row in none -- beside an element before the row, at that element summed with it.
    """
    near = [[70000.3], [98765.4321], [65537.3], [99999.4]]
    element = torch.tensor(near, dtype=torch.float64)
    a = torch.tensor([0.3, 1.1, -0.7, 2.0], dtype=torch.float64)
    needles = ("constant rotations written in a row", "come to nothing",
               "before a rotation of that gate at an argument's angle")
    cases = (("96 that cancel before an element", ninety_six_that_cancel_before_an_element,
              [[70000.3]], 1, "rx", (), (element,)),
             ("40 that cancel before an element", forty_that_cancel_before_an_element,
              [[70000.3]], 1, "rx", (), (element,)),
             ("96 about Y before an element", ninety_six_about_y_before_an_element,
              [0.3, [70000.3]], 1, "ry", (), (a, element)),
             ("96 about Z before an element", ninety_six_about_z_before_an_element,
              [[70000.3]], 1, "rz", (), (element,)),
             ("96 of r1 before an element", ninety_six_of_r1_before_an_element,
              [[70000.3]], 1, "r1", (), (element,)),
             ("96 under a control before an element",
              ninety_six_under_a_control_before_an_element, [[70000.3]], 1, "rx", (0,),
              (element,)),
             ("17 that cancel before an element", seventeen_that_cancel_before_an_element,
              [[70000.3]], 1, "rx", (), (element,)))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, qubit, gate, controls, _ in cases:
            seen, alone = _alone(kernel, args, qubit, gate, controls, [70000.3])
            ok &= _report(f"{label}: premise", alone,
                          f"CUDA-Q hands over {gate} on qubit {qubit} at {seen} for the row "
                          f"and the element at 70000.3")
        seen, alone = _alone(forty_between_two_elements, [[70000.3, 0.7]], 1, "rx", (),
                             [0.7, 70000.3])
        ok &= _report("40 between two elements: premise", alone,
                      f"CUDA-Q hands over rx on qubit 1 at {seen} for an element at 0.7, the "
                      f"row and an element at 70000.3")
        seen, alone = _alone(ninety_six_before_an_input, [[70000.3, 0.4]], 1, "rx", (),
                             [70000.3])
        ok &= _report("96 before a layer's input: premise", alone,
                      f"CUDA-Q hands over rx on qubit 1 at {seen} for the row and the input "
                      f"at 70000.3")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, _, _, _, _, columns in cases:
        ok &= _refused_everywhere(label, kernel, columns, needles, builds=6)
    ok &= _refused_everywhere("40 between two elements", forty_between_two_elements,
                              (torch.tensor([[v[0], 0.7] for v in near], dtype=torch.float64),),
                              needles, builds=6)
    return ok & _refused_everywhere(
        "96 before a layer's input", ninety_six_before_an_input,
        (torch.tensor([[v[0], w] for v, w in zip(near, (0.4, 1.1, -0.7, 2.0))],
                      dtype=torch.float64),), needles, _layered(1, 1), builds=6)


def check_generic_path_read_through() -> bool:
    """Kernels whose every angle reads as an argument or a constant, with three constants
    that cancel, 33 times, before a rotation at an argument: refused by name at every
    build, on both targets, at fp32 and fp64, where the kernel calls another, holds a loop
    of 60 turns beside an angle read from a captured NumPy array or np.float32, or
    allocates an ancilla in a loop, which leaves a scope in the IR.

    The rotations CUDA-Q hands over were held to those written where a constant rotation
    is written, and those written were counted with every loop unrolled -- or taken as
    handed over where that reading failed: at a call, a captured array, a scope. Each of
    these ran as the argument, 2e-10 to 4e-10 from CUDA-Q's at b near 1e5. What is written
    is read now through calls, scopes and the loops CUDA-Q counts, and the values captured
    from Python as CUDA-Q binds them; where what stands before an argument's rotation cannot
    be read -- a number a called kernel returns, a loop CUDA-Q cannot count with a rotation
    in it -- the kernel is
    refused for that, by name; a zero read from a captured list is read as the zero it is.
    The premises are CUDA-Q's: at b = 70000.3 it hands over one rotation for what is written
    on the qubit before it, at another number than b -- for a zero, at b.
    """
    sixty = [0.01 * i for i in range(60)]
    b = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    t = torch.tensor([sixty] * 4, dtype=torch.float64)
    triples = ("3 constant rotations written in a row", "come to nothing",
               "before a rotation of that gate at an argument's angle")
    cases = (("the triples before a call", triples_before_a_call, [70000.3], (b,), triples),
             ("the triples beside a loop and a captured array",
              triples_beside_a_loop_and_a_captured_array, [70000.3, sixty], (b, t), triples),
             ("the triples beside a loop and a captured np.float32",
              triples_beside_a_loop_and_a_narrow_scalar, [70000.3, sixty], (b, t), triples),
             ("the triples after ancillas allocated in a loop",
              triples_after_ancillas_in_a_loop, [70000.3], (b,), triples),
             ("a zero from a captured list before a rotation", a_zero_from_a_list_before_one,
              [70000.3], (b,), ("the constant rotation written for 'rx' on qubit 1 at 0",
                                "comes to nothing")),
             ("a zero a called kernel returns before a rotation", a_returned_zero_before_one,
              [70000.3], (b,), ("no argument and no number written in the kernel",)),
             ("the triples after a loop CUDA-Q cannot count",
              triples_round_an_uncounted_loop, [70000.3], (b,),
              ("could not be read to tell whether they meet",)))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, _, _ in cases:
            seen = [params[0] for name, _, params in _gates_on(kernel, args, 1)
                    if name == "rx"]
            last = seen[-1:] if kernel is triples_round_an_uncounted_loop else seen
            # A zero summed in is the argument to the last bit: CUDA-Q sums it in all the
            # same, which the one rotation it hands over for the two shows.
            summed = (last == [70000.3] if kernel in (a_zero_from_a_list_before_one,
                                                      a_returned_zero_before_one) else
                      len(last) == 1 and last[0] != 70000.3)
            ok &= _report(f"{label}: premise", summed,
                          f"CUDA-Q hands over rx on qubit 1 at {seen} for b = 70000.3")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, _, columns, needles in cases:
        ok &= _refused_everywhere(label, kernel, columns, needles, builds=6)
    return ok


def check_constants_nothing_meets() -> bool:
    """Constants that come to whole turns or to nothing where no rotation at an argument's
    angle of their gate stands on their qubit -- rz(0.0) before an ry, a pair of rz before an
    ry, 4 pi of rx, a pair of rx, two rz that meet, beside ry at an argument -- answered on
    both targets at fp32 and at fp64, inside 1e-10, as CUDA-Q answers them.

    These run as read; lining up every kernel whose rotations CUDA-Q does not hand over one
    for one, wherever a constant rotation is written, would refuse them for constants that
    nothing meets. The premises are CUDA-Q's: it hands over none of the constants that cancel
    or come to whole turns, and the rotations at an argument as they are written.
    """
    rows = [torch.tensor(column, dtype=torch.float64) for column in
            ([[0.7, 1.1], [1.3, -0.4], [2.9, 0.3], [-1.2, 2.2]], [0.7, 1.3, -2.1, 2.9])]
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, qubit, want in (
                ("rz(0.0) before an ry", zero_beside_an_element, [[0.7, 1.1]], 1,
                 [("ry", (), (1.1,)), ("x", (0,), ())]),
                ("a pair of rz before an ry", a_pair_on_another_gate, [[0.7, 1.1]], 1,
                 [("h", (), ()), ("ry", (), (1.1,)), ("x", (0,), ())]),
                ("constants alone on their gate", constants_alone, [0.7], 1,
                 [("ry", (), (0.7,))])):
            seen = _gates_on(kernel, args, qubit)
            ok &= _report(f"{label}: premise", seen == want,
                          f"CUDA-Q hands over on qubit {qubit}: "
                          + " ".join(f"{name}{list(controls) or ''}{list(params) or ''}"
                                     for name, controls, params in seen))
    finally:
        cudaq.set_target("cuqml")
    ok &= _held_to_cudaq("rz(0.0) before an ry", zero_beside_an_element, rows[:1], both)
    ok &= _held_to_cudaq("a pair of rz before an ry", a_pair_on_another_gate, rows[:1], both)
    return ok & _held_to_cudaq("constants alone on their gate", constants_alone, rows[1:],
                               both)


def check_generic_path_stays_generic() -> bool:
    """Generic kernels with a constant rotation, which CUDA-Q hands over with every rotation
    one for one -- a constant ry on a register before an rx at an element on each qubit;
    the same beside 400 rx in a loop CUDA-Q's default bound leaves whole -- answered on
    both targets at fp32 and fp64 as CUDA-Q answers them, with nothing read past
    ``_ir.dependence``: no lift into torch, no lining-up, no reading of what is written, on
    any first call (section 7: the generic case costs nothing).

    Where a constant rotation was written, the gates written were counted with every loop
    unrolled on a first call, which cost a kernel with a loop left whole 40 per cent of its
    first call at 400 rotations and doubled it at 1500. Only a rotation that can meet one
    at an argument's angle to nothing is now read for, and these have none.
    """
    surface, ir = cuqml._torch, cuqml._torch._ir
    counted = {"lift": 0, "paired": 0, "ir.lift": 0, "written": 0}
    real = (surface._lift, surface._paired, ir.lift, ir.written)

    def counting(key, fn):
        def wrapped(*args, **kwargs):
            counted[key] += 1
            return fn(*args, **kwargs)
        return wrapped

    gen = torch.Generator().manual_seed(29)
    ok = True
    try:
        surface._lift, surface._paired = counting("lift", real[0]), counting("paired", real[1])
        ir.lift, ir.written = counting("ir.lift", real[2]), counting("written", real[3])
        for label, kernel, width in (("a constant on the register", offset_before_each_element, 4),
                                     ("a constant beside a loop left whole",
                                      offset_beside_a_long_loop, 400)):
            theta = torch.rand(ROWS, width, generator=gen, dtype=torch.float64) * 3.0
            cudaq.set_target("qpp-cpu")
            want = torch.tensor([cudaq.observe(kernel, H2, row).expectation()
                                 for row in theta.tolist()], dtype=torch.float64)
            for target in ("cuqml", "cuqml-tensornet"):
                for precision, dtype, bar in (("fp32", torch.float32, TOL),
                                              ("fp64", torch.float64, 1e-10)):
                    cudaq.set_target(target, option=precision)
                    worst, reads = 0.0, 0
                    for _ in range(3):
                        for key in counted:
                            counted[key] = 0
                        got = cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), H2,
                                                  theta.to(dtype).cuda())
                        worst = max(worst, float((got.double().cpu() - want).abs().max()))
                        reads += sum(counted.values())
                    ok &= _report(f"{label}, {target}" + ", fp64" * (precision == "fp64"),
                                  worst < bar and reads == 0,
                                  f"3 first calls: {reads} reads past _ir.dependence "
                                  f"(_lift, _paired, _ir.lift, _ir.written); max |cuqml - "
                                  f"CUDA-Q| = {worst:.1e}")
    finally:
        surface._lift, surface._paired, ir.lift, ir.written = real
        cudaq.set_target("cuqml")
    return ok


def check_spectators_not_read() -> bool:
    """Lined-up kernels beside gates CUDA-Q leaves out on a qubit no rotation acts on -- two
    h; s and s undone -- answered on both targets at fp32 and at fp64, inside 1e-10, as
    CUDA-Q answers them: what is handed over is held to what is written on each qubit a
    rotation, or a gate that takes an angle, acts on, and only there.

    The two were refused where every qubit was held so. The premises are CUDA-Q's: on the
    spectator it hands over neither h, or neither s, and the two rx that meet as one.
    """
    ab = [torch.tensor(column, dtype=torch.float64)
          for column in ([0.7, 1.3, 2.9, -1.2], [1.1, -0.4, 0.3, 2.2])]
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, want in (("two h beside", two_h_beside, [("x", (), ())]),
                                    ("s undone beside", s_undone_beside,
                                     [("h", (), ()), ("x", (1,), ())])):
            seen = _gates_on(kernel, [0.7, 1.1], 0)
            ok &= _report(f"{label}: premise", seen == want,
                          "CUDA-Q hands over on qubit 0: "
                          + " ".join(f"{name}{list(controls) or ''}" for name, controls, _
                                     in seen))
    finally:
        cudaq.set_target("cuqml")
    ok &= _held_to_cudaq("two h beside", two_h_beside, ab, both)
    return ok & _held_to_cudaq("s undone beside", s_undone_beside, ab, both)


def check_a_term_on_either_side() -> bool:
    """A term that is nothing at capture's probes -- relu(-t0) -- written last before a gate
    that commutes with the rotations of its line, with another of the line after it: on an
    rx line round a controlled X's target, on an rz line round the qubit controlling one.
    Refused by name at every build, on both targets, at fp32 and fp64.

    CUDA-Q sums the term into the rotation past the gate. Read where it is written, the
    angles built were not CUDA-Q's at the rows where the term is not nothing -- the answer
    right only because the gate commutes, and many such terms at 1e5 apart by more than
    rounding. The stretches of a line with nothing but what commutes with it between them
    are now cut together, and a term the probes leave on either side of the gate is two
    ways to read them. The premises are CUDA-Q's: at a row where the term is not nothing,
    it hands the term over summed into the rotation past the gate.
    """
    rows = [(0.7, 1.1, [-0.9]), (1.3, -0.4, [-2.0]), (0.5, 0.8, [0.3]), (2.1, 2.2, [-0.3])]
    columns = [torch.tensor(column, dtype=torch.float64) for column in zip(*rows)]
    relu = 1.8
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, qubit, gate in (("a term across a control's target",
                                            a_term_across_a_control, 1, "rx"),
                                           ("a term across a control of an rz",
                                            a_term_across_a_control_of_an_rz, 0, "rz")):
            seen, alone = _alone(kernel, [0.7, 1.1, [-0.9]], qubit, gate, (),
                                 [0.7, relu + 1.1])
            ok &= _report(f"{label}: premise", alone,
                          f"CUDA-Q hands over {gate} on qubit {qubit} at {seen}: the term, "
                          f"{relu}, summed into the rotation past the gate")
    finally:
        cudaq.set_target("cuqml")
    needles = ("more than one run", "a gate between them that they commute with")
    ok &= _refused_everywhere("a term across a control's target", a_term_across_a_control,
                              columns, needles, builds=6)
    return ok & _refused_everywhere("a term across a control of an rz",
                                    a_term_across_a_control_of_an_rz, columns, needles,
                                    builds=6)


def check_a_pair_round_an_element() -> bool:
    """A rotation and its adjoint at one angle with a list element read at its gate between
    them: refused by name at every build, on both targets, at fp32 and fp64, in words that
    hold for it -- CUDA-Q may hand over neither, sum either into the rotations that meet it,
    or hand one over as written. The premise is CUDA-Q's: it hands the first over as
    written and alone, and sums the second into the element's rotation.
    """
    rows = [(0.7, 1.1, [-0.9]), (1.3, -0.4, [-2.0]), (0.5, 0.8, [0.3]), (2.1, 2.2, [-0.3])]
    columns = [torch.tensor(column, dtype=torch.float64) for column in zip(*rows)]
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        seen, alone = _alone(undone_round_an_element, [0.7, 1.1, [-0.9]], 1, "rx", (),
                             [1.1, -0.9 - 1.1])
        ok &= _report("a pair round an element: premise", alone,
                      f"CUDA-Q hands over rx on qubit 1 at {seen} for c = 1.1 and the element "
                      f"at -0.9")
    finally:
        cudaq.set_target("cuqml")
    return ok & _refused_everywhere(
        "a pair round an element", undone_round_an_element, columns,
        ("a rotation and its adjoint at one angle", "may hand the simulator neither of the "
         "two, sum either into the rotations that meet it, or hand one over as written"),
        builds=6)


@cudaq.kernel
def forty_either_side_of_one(b: float):
    """Forty constants before a rotation at an argument and twenty after it, at minus twice
    as much, which come to nothing only together: CUDA-Q hands the 61 over as one, their sum
    from the last to the first -- the argument's value to the last bit where capture's
    probes fall, and not near 1e5. No two of them are a constant and minus it."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(40):
        rx(8.731237954862081e-12, q[1])
    rx(b, q[1])
    for i in range(20):
        rx(-1.7462475909724162e-11, q[1])
    x.ctrl(q[0], q[1])


def check_constants_either_side() -> bool:
    """Constants that come to nothing only together, on both sides of a rotation at an
    argument's angle -- forty before it, twenty after at minus twice as much, no two of
    them a constant and minus it -- refused by name at every build, on both targets, at fp32
    and fp64.

    CUDA-Q sums the 61 into one from the last to the first, the argument's rotation among
    the terms: at capture's probes that is the argument to the last bit, and near 1e5 it is
    2.3e-10 off. No row of constants standing together comes to nothing here, and no two
    are a rotation and its adjoint, so the generic path read the angle as the argument; its
    constants are now told in order whatever argument's rotation stands between them. The
    premise is CUDA-Q's: at b = 70000.3 it hands over one rx, at another number than b.
    """
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        seen = [params[0] for name, _, params in _gates_on(forty_either_side_of_one,
                                                            [70000.3], 1) if name == "rx"]
        ok &= _report("forty either side of one: premise",
                      len(seen) == 1 and seen[0] != 70000.3,
                      f"CUDA-Q hands over rx on qubit 1 at {seen} for b = 70000.3")
    finally:
        cudaq.set_target("cuqml")
    b = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    return ok & _refused_everywhere(
        "forty either side of one", forty_either_side_of_one, (b,),
        ("constant rotations written either side of a rotation at an argument's angle",
         "come to nothing"), builds=6)



@cudaq.kernel
def turned_back(q: cudaq.qubit, a: float):
    """One ry, for cudaq.adjoint to undo."""
    ry(a, q)


@cudaq.kernel
def one_then_triples(q: cudaq.qview, a: float):
    """rx at an argument, then 33 triples that cancel, on qubit 1."""
    rx(a, q[1])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])


@cudaq.kernel
def triples_before_one_undone(b: float):
    """The triples, then rx(b) written .adj, then a kernel it calls."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx.adj(b, q[1])
    entangles(q)


@cudaq.kernel
def triples_beside_one_undone(b: float, c: float):
    """ry(c) written .adj on another qubit, the triples, rx(b), a call."""
    q = cudaq.qvector(2)
    h(q[0])
    ry.adj(c, q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    entangles(q)


@cudaq.kernel
def triples_beside_a_call_undone(b: float, c: float):
    """cudaq.adjoint of a kernel of one ry at c, the triples, then rx(b)."""
    q = cudaq.qvector(2)
    h(q[0])
    cudaq.adjoint(turned_back, q[0], c)
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_undone_in_a_call(b: float):
    """cudaq.adjoint of ``one_then_triples``, the triples before rx(-b)."""
    q = cudaq.qvector(2)
    h(q[0])
    cudaq.adjoint(one_then_triples, q, b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def an_input_after_triples_undone_beside(theta: list[float]):
    """A layer's input read into a local at the top, its weight in ry
    written .adj, the triples, then rx at the input, and a kernel it calls."""
    q = cudaq.qvector(2)
    a = theta[0]
    h(q[0])
    ry.adj(theta[1], q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(a, q[1])
    entangles(q)


@cudaq.kernel
def an_input_undone_with_triples(theta: list[float]):
    """A layer's input undone in ``one_then_triples``, its weight after."""
    q = cudaq.qvector(2)
    h(q[0])
    cudaq.adjoint(one_then_triples, q, theta[0])
    ry(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_across_three_ry(b: float):
    """The triples, three ry that come to nothing summed last to first and
    not first to last, then rx(b)."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    ry(-87654.444, q[1])
    ry(87654.321, q[1])
    ry(0.123, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_across_three_rz(b: float):
    """The same with three rz."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rz(-87654.444, q[1])
    rz(87654.321, q[1])
    rz(0.123, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_across_a_swap_undone(b: float):
    """The triples, a swap undone with its qubits named in the other
    order, then rx(b)."""
    q = cudaq.qvector(3)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    swap(q[1], q[2])
    swap(q[2], q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_across_swaps_round_two_h(b: float):
    """The same with two h between the two swaps."""
    q = cudaq.qvector(3)
    h(q[0])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    swap(q[1], q[2])
    h(q[2])
    h(q[2])
    swap(q[2], q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_across_a_controlled_swap_undone(b: float):
    """The same with a controlled swap and its qubits in the other order."""
    q = cudaq.qvector(4)
    h(q[0])
    h(q[3])
    for i in range(33):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    swap.ctrl(q[3], q[1], q[2])
    swap.ctrl(q[3], q[2], q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def encode_two(q: cudaq.qview, w: list[float]):
    """ry at a list's two elements, and a controlled X."""
    ry(w[0], q[0])
    ry(w[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def halves_handed_on(theta: list[float]):
    """A layer's inputs, then its weights, each half
    handed to ``encode_two`` as a slice."""
    q = cudaq.qvector(2)
    encode_two(q, theta[0:2])
    encode_two(q, theta[2:4])


@cudaq.kernel
def ry_at_index(q: cudaq.qview, w: list[float], k: int):
    ry(w[k], q[k])


@cudaq.kernel
def element_by_index(theta: list[float]):
    """A called kernel told which element and qubit by an integer."""
    q = cudaq.qvector(2)
    ry_at_index(q, theta, 0)
    ry_at_index(q, theta, 1)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rx_at_index(q: cudaq.qview, i: int, a: float):
    rx(a, q[i])


@cudaq.kernel
def rx_if(q: cudaq.qview, on: bool, a: float):
    if on:
        rx(a, q[1])


@cudaq.kernel
def link_to(q: cudaq.qview, i: int):
    x.ctrl(q[0], q[i])


@cudaq.kernel
def pair_of_ry(q: cudaq.qview, a: list[float]):
    ry(a[0], q[0])
    ry(a[1], q[1])


@cudaq.kernel
def a_constant_and_an_index(b: float):
    """rx(0.3), then rx(b) on the qubit an integer picks, in a call."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(0.3, q[0])
    rx_at_index(q, 1, b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_constant_and_a_flag(b: float):
    """rx(0.3), then rx(b) switched on by a bool handed to a call."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(0.3, q[0])
    rx_if(q, True, b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def links_by_index(t: list[float]):
    """Rotations beside calls that take only an integer."""
    q = cudaq.qvector(3)
    rx(0.3, q[0])
    rx(t[0], q[1])
    link_to(q, 2)
    rx(t[1], q[2])
    link_to(q, 1)


@cudaq.kernel
def a_list_written_in_a_call(t: list[float]):
    """A list of numbers written in the kernel, handed to a call."""
    q = cudaq.qvector(2)
    ry(0.3, q[0])
    x.ctrl(q[0], q[1])
    pair_of_ry(q, [0.5, 0.25])
    ry(t[0], q[1])
    x.ctrl(q[1], q[0])
    ry(t[1], q[0])


@cudaq.kernel
def another_gate_and_an_index(b: float):
    """ry(0.3), then rx(b) on the qubit an integer picks, in a call."""
    q = cudaq.qvector(2)
    h(q[0])
    ry(0.3, q[0])
    rx_at_index(q, 1, b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def layer_by_index(q: cudaq.qview, theta: list[float], l: int):
    for i in range(4):
        ry(theta[4 * l + i], q[i])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def layers_by_index(theta: list[float]):
    """Three layers of a hardware-efficient ansatz, each a call by
    its index."""
    q = cudaq.qvector(4)
    h(q)
    for l in range(3):
        layer_by_index(q, theta, l)


@cudaq.kernel
def cost_term(q: cudaq.qview, i: int, j: int, g: float):
    x.ctrl(q[i], q[j])
    rz(g, q[j])
    x.ctrl(q[i], q[j])


@cudaq.kernel
def cost_terms_by_edge(g: list[float], b: list[float]):
    """One QAOA layer on a ring of four, a cost term by its edge."""
    q = cudaq.qvector(4)
    h(q)
    cost_term(q, 0, 1, g[0])
    cost_term(q, 1, 2, g[0])
    cost_term(q, 2, 3, g[0])
    cost_term(q, 3, 0, g[0])
    for i in range(4):
        rx(b[0], q[i])


@cudaq.kernel
def repeated(q: cudaq.qview, a: float, n: int):
    for i in range(n):
        rx(a, q[i])


@cudaq.kernel
def repeated_by_count(theta: list[float]):
    """A call repeated over the first n qubits, n written in the call."""
    q = cudaq.qvector(3)
    h(q)
    repeated(q, theta[0], 3)
    x.ctrl(q[0], q[1])
    repeated(q, theta[1], 2)


@cudaq.kernel
def two_from_a_list(q: cudaq.qview, a: list[float]):
    rx(a[0], q[0])
    rx(a[1], q[0])


@cudaq.kernel
def an_argument_in_a_list_written(b: float):
    """rx(0.2), then a call handed a list of b and a number."""
    q = cudaq.qvector(2)
    rx(0.2, q[0])
    two_from_a_list(q, [b, 0.5])
    x.ctrl(q[0], q[1])


#: What ``layer_then_captured_weights`` hands its second call, captured from Python.
WEIGHTS4 = [0.1, 0.2, 0.3, 0.4]
#: The flag ``switched_by_a_captured_flag`` and ``switched_layer`` test, captured from Python.
SWITCHED = [1, 0]
#: The np.float32 ``a_narrow_element_beside_one`` reads, captured from Python.
NARROW = [np.float32(0.25)]


@cudaq.kernel
def layer_of_a_list(q: cudaq.qview, w: list[float]):
    for i in range(len(w)):
        ry(w[i], q[i])


@cudaq.kernel
def layer_then_captured_weights(xs: list[float]):
    """A layer at the arguments, then at a captured list, through one
    called kernel that counts the list it is handed."""
    q = cudaq.qvector(4)
    layer_of_a_list(q, xs)
    x.ctrl(q[0], q[1])
    x.ctrl(q[2], q[3])
    layer_of_a_list(q, WEIGHTS4)


@cudaq.kernel
def switched_by_a_captured_flag(theta: list[float]):
    """A captured flag switches on a constant ry beside ry at elements."""
    q = cudaq.qvector(2)
    if SWITCHED[0] == 1:
        ry(0.3, q[0])
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def switched_layer(q: cudaq.qview, w: list[float]):
    for i in range(4):
        if SWITCHED[0] == 1:
            ry(w[i], q[i])


@cudaq.kernel
def calls_a_switched_layer(xs: list[float]):
    """The flag's ``if`` inside a called layer at the arguments."""
    q = cudaq.qvector(4)
    h(q[0])
    switched_layer(q, xs)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_beside_elements_in_a_long_loop(t: list[float]):
    """rz(pi/16) and rz at an element, 64 times, in a loop CUDA-Q's
    default bound leaves whole: the constants are 4 pi only summed across the elements'."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(64):
        rz(np.pi / 16, q[0])
        rz(t[i], q[0])
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_narrow_element_beside_one(t: list[float]):
    """rx at a captured np.float32, beside rx at an element."""
    q = cudaq.qvector(2)
    rx(NARROW[0], q[0])
    rx(t[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rx_on(q: cudaq.qubit, a: float):
    rx(a, q)


@cudaq.kernel
def a_float_loop_beside_a_call(t: list[float]):
    """A call of an rx at an argument, then a `while` on a float."""
    q = cudaq.qvector(2)
    h(q[0])
    rx_on(q[0], t[1])
    i = 0.0
    while i < 2.5:
        ry(t[0], q[1])
        i += 1.0
    x.ctrl(q[0], q[1])


@cudaq.kernel
def one_half() -> float:
    """A called kernel that returns a half, and measures nothing."""
    return 0.5


@cudaq.kernel
def a_returned_number_beside_one(t: list[float]):
    """rx at the number a called kernel returns, beside rx at an element."""
    q = cudaq.qvector(2)
    rx(one_half(), q[0])
    rx(t[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def entangle_ladder(q: cudaq.qview):
    for i in range(3):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def entangle_ring(q: cudaq.qview):
    x.ctrl(q[3], q[0])


@cudaq.kernel
def hadamard_all(q: cudaq.qview):
    h(q)


@cudaq.kernel
def layers_with_helpers(theta: list[float]):
    """Four layers of ry, entangled by kernels it calls with no
    argument's value."""
    q = cudaq.qvector(4)
    hadamard_all(q)
    for layer in range(4):
        for i in range(4):
            ry(theta[4 * layer + i], q[i])
        entangle_ladder(q)
        entangle_ring(q)


@cudaq.kernel
def four_ry(q: cudaq.qview, a: float, b: float, c: float, d: float):
    ry(a, q[0])
    ry(b, q[1])
    ry(c, q[2])
    ry(d, q[3])


@cudaq.kernel
def layers_of_four_angles(theta: list[float]):
    """Each layer's rotations a call handed four angles."""
    q = cudaq.qvector(4)
    h(q)
    for layer in range(4):
        four_ry(q, theta[4 * layer], theta[4 * layer + 1], theta[4 * layer + 2],
                theta[4 * layer + 3])
        for i in range(3):
            x.ctrl(q[i], q[i + 1])
        x.ctrl(q[3], q[0])


@cudaq.kernel
def encode_four(q: cudaq.qview, w: list[float]):
    for i in range(4):
        ry(w[i], q[i])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def a_layer_called_twice(a: list[float], b: list[float]):
    """A layer kernel called with each argument."""
    q = cudaq.qvector(4)
    encode_four(q, a)
    encode_four(q, b)


@cudaq.kernel
def deep_layer(q: cudaq.qview, w: list[float]):
    for i in range(100):
        for j in range(4):
            rx(w[4 * i + j], q[j])


@cudaq.kernel
def a_deep_layer_called(w: list[float]):
    """A called layer of 400 rx at elements in a loop CUDA-Q's
    default bound leaves whole."""
    q = cudaq.qvector(4)
    h(q[0])
    deep_layer(q, w)
    x.ctrl(q[0], q[1])


def _handed_rotations(kernel, args: list) -> int:
    """How many rotations about one axis CUDA-Q hands the simulator for ``kernel`` at
    ``args`` -- in the kernel's own order, a float or a list each. Asked at fp64 on the
    state vector."""
    surface = cuqml._torch
    widths = tuple(len(arg) if isinstance(arg, list) else 1 for arg in args)
    flat = [v for arg in args for v in (arg if isinstance(arg, list) else [arg])]
    captured = surface._capture(kernel, flat, surface._kinds(kernel), widths)
    return sum(gate[0] in ("rx", "ry", "rz", "r1") and not gate[5]
               for kind, payload in captured["ops"] if kind == "gates" for gate in payload)


def _layer_held_to_cudaq(label, kernel, inputs: int, rows: list, builds: int = 3) -> bool:
    """A TorchLayer of ``kernel`` -- a list of its inputs, then its weights -- at fresh
    builds on both targets at fp32 and fp64, its inputs each row's first ``inputs`` numbers
    and its weights the first row's rest: forward against cudaq.observe row by row inside
    the precision's bar, and the weights' gradient against CUDA-Q's CentralDifference of the
    rows' sum, inside TOL. Leaves cuqml selected."""
    weights = list(rows[0][inputs:])
    x = torch.tensor([row[:inputs] for row in rows], dtype=torch.float64)
    ok = True
    try:
        cudaq.set_target("qpp-cpu")

        def objective(w):
            return sum(cudaq.observe(kernel, H2, list(row[:inputs]) + list(w)).expectation()
                       for row in rows)

        want = torch.tensor([cudaq.observe(kernel, H2, list(row[:inputs]) + weights)
                             .expectation() for row in rows], dtype=torch.float64)
        cd = torch.tensor(cudaq.gradients.CentralDifference().compute(
            weights, objective, objective(weights)), dtype=torch.float64)
        for target in ("cuqml", "cuqml-tensornet"):
            for precision, dtype, bar in (("fp32", torch.float32, TOL),
                                          ("fp64", torch.float64, 1e-10)):
                cudaq.set_target(target, option=precision)
                worst, slope, said = 0.0, 0.0, []
                for _ in range(builds):
                    try:
                        layer = cuqml.TorchLayer(cudaq.kernel(kernel.kernelFunction),
                                                 (len(weights),), [H2]).cuda().to(dtype)
                        with torch.no_grad():
                            layer.weights.copy_(torch.tensor(weights, dtype=dtype))
                        out = layer(x.to(dtype).cuda())
                        out.sum().backward()
                        worst = max(worst, (out.detach().double().cpu().reshape(-1)
                                            - want).abs().max().item())
                        slope = max(slope, (layer.weights.grad.double().cpu()
                                            - cd).abs().max().item())
                    except Exception as e:  # noqa: BLE001
                        said.append(" ".join(str(e).split())[:110])
                ok &= _report(f"{label}: a TorchLayer, {target}" + ", fp64" * (
                    precision == "fp64"), not said and worst < bar and slope < TOL,
                              f"{builds - len(said)} of {builds} builds answered; forward "
                              f"{worst:.1e} from cudaq.observe, the weights' gradient "
                              f"{slope:.1e} from CentralDifference"
                              + "".join(f"; {words}" for words in said[:1]))
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_helpers_handed_numbers() -> bool:
    """Kernels that hand a kernel they call an integer, a bool, a list written in them or a
    slice of an argument -- a layer's inputs then its weights, each half a slice; an element
    picked by an integer; a constant rotation beside one at an argument through a call by
    index, by flag, or one only ry; calls that take an integer alone; a list of numbers;
    three layers by index; QAOA's cost terms by edge; a call repeated over n qubits; b
    handed in a list beside a number -- answered at every build, on both targets, at fp32
    and fp64, as CUDA-Q answers them: every amplitude and the value inside the bar; the
    layer kernels as TorchLayers too, forward and backward.

    The reading of what a kernel writes tested an integer constant as an MLIR bool, which
    CUDA-Q 0.16's bindings do not have, and every one of these raised an AttributeError in no
    words of cuqml's where it was read -- most of them because they call a kernel with a
    rotation at an argument's angle. A bool is an i1 among the integers now, and only a
    kernel that writes a rotation at a number beside one of its gate at an argument's angle
    is read. The premises are CUDA-Q's: it hands over every rotation written, one for one.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    four = [[0.3, 0.5, 0.7, 0.9], [1.1, -0.4, 2.2, 0.6], [2.9, 1.3, -1.7, 0.2],
            [-0.8, 2.4, 0.1, 1.5]]
    twelve = [[0.1 * k + v for k in range(12)] for v in (0.3, -1.1, 2.2, 0.7)]
    b = [0.7, 1.3, -2.1, 2.9]
    cases = (("a layer's halves handed on as slices", halves_handed_on, [four], 4),
             ("an element picked by an integer", element_by_index, [[r[:2] for r in four]], 2),
             ("a constant beside a call by index", a_constant_and_an_index, [b], 2),
             ("a constant beside a call by flag", a_constant_and_a_flag, [b], 2),
             ("calls that take an integer alone", links_by_index, [[r[:2] for r in four]], 3),
             ("a list of numbers handed to a call", a_list_written_in_a_call,
              [[r[:2] for r in four]], 5),
             ("another gate beside a call by index", another_gate_and_an_index, [b], 2),
             ("three layers by index", layers_by_index, [twelve], 12),
             ("cost terms by edge", cost_terms_by_edge,
              [[[v] for v in b], [[w] for w in (0.4, -1.1, 2.2, 0.9)]], 8),
             ("a call repeated over n qubits", repeated_by_count, [four], 5),
             ("b handed in a list beside a number", an_argument_in_a_list_written, [b], 3))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, columns, written in cases:
            args = [column[0] for column in columns]
            seen = _handed_rotations(kernel, args)
            ok &= _report(f"{label}: premise", seen == written,
                          f"CUDA-Q hands over {seen} rotations, of {written} written")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, columns, _ in cases:
        ok &= _held_to_cudaq(label, kernel, [torch.tensor(c, dtype=torch.float64)
                                             for c in columns], both)
    for label, kernel, inputs, rows in (("a layer's halves handed on as slices",
                                         halves_handed_on, 2, four),
                                        ("three layers by index", layers_by_index, 4, twelve),
                                        ("a call repeated over n qubits", repeated_by_count, 1,
                                         [r[:2] for r in four])):
        ok &= _layer_held_to_cudaq(label, kernel, inputs, rows)
    return ok


def check_negated_path_held() -> bool:
    """Kernels that call another and have an angle CUDA-Q hands over as an argument negated
    -- one written .adj, or undone by cudaq.adjoint -- with 33 triples of constants that
    cancel before a rotation at an argument on qubit 1: before rx(b) written .adj, beside
    ry(c) written .adj, beside a call undone, inside the undone call itself; and as
    TorchLayers, an input read into a local before the triples, an input undone with them.
    Refused by name at every build, on both targets, at fp32 and fp64.

    The angles the probes could not explain were read as arguments negated, and the
    hidden-sum check was never asked on that path: each ran the triples' sum as the argument
    -- 2e-10 to 4e-10 from CUDA-Q's at b near 1e5. The path asks it now, against what CUDA-Q
    handed over. The premises are CUDA-Q's: at b = 70000.3 it hands over one rx on qubit 1,
    at another number than b or minus b.
    """
    near = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    c = torch.tensor([0.3, 0.7, 1.1, -0.4], dtype=torch.float64)
    weights = torch.tensor([0.4, 1.1, -0.7, 2.0], dtype=torch.float64)
    layered = torch.stack([near, weights], dim=1)
    needles = ("CUDA-Q handed the simulator 1 there", "3 constant rotations written in a row",
               "come to nothing", "before a rotation of that gate at an argument's angle")
    cases = (("the triples before rx(b) written .adj", triples_before_one_undone, [70000.3],
              (near,), None),
             ("the triples beside ry(c) written .adj", triples_beside_one_undone,
              [70000.3, 0.3], (near, c), None),
             ("the triples beside a call undone", triples_beside_a_call_undone,
              [70000.3, 0.3], (near, c), None),
             ("the triples in a call undone", triples_undone_in_a_call, [70000.3], (near,),
              None),
             ("an input read before the triples", an_input_after_triples_undone_beside,
              [[70000.3, 0.4]], (layered,), _layered(1, 1)),
             ("an input undone with the triples", an_input_undone_with_triples,
              [[70000.3, 0.4]], (layered,), _layered(1, 1)))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, _, _ in cases:
            seen = [params[0] for name, _, params in _gates_on(kernel, args, 1)
                    if name == "rx"]
            ok &= _report(f"{label}: premise", len(seen) == 1 and abs(seen[0]) != 70000.3,
                          f"CUDA-Q hands over rx on qubit 1 at {seen} for b = 70000.3")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, _, columns, call in cases:
        ok &= _refused_everywhere(label, kernel, columns, needles, builds=6)
        if call is not None:
            ok &= _refused_everywhere(f"{label}, as a TorchLayer", kernel, columns, needles,
                                      call, builds=6)
    return ok


def check_merged_across_what_cudaq_leaves_out() -> bool:
    """33 triples of constants that cancel, then gates CUDA-Q leaves out, then rx(b) on the
    triples' qubit: three ry, or three rz, that come to nothing as CUDA-Q sums them, last to
    first, and not first to last; a swap undone with its qubits named in the other order;
    the same round two h; a controlled swap undone so. Refused by name at every build, on
    both targets, at fp32 and fp64.

    The hidden-sum check modelled what CUDA-Q merges across, and wrongly for these: it summed
    the gate between from the first to the last, and took a swap's qubits in order. Each ran
    the triples' sum as b, 1.2e-10 to 2.3e-10 from CUDA-Q's near 1e5. Nothing is modelled
    now: on the line of an argument's rotation, fewer rotations handed over than written are
    the sign. The premises are CUDA-Q's: at b = 70000.3 it hands over one rx on qubit 1, at
    another number than b, and none of the gates between.
    """
    near = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    needles = ("CUDA-Q handed the simulator 1 there", "3 constant rotations written in a row",
               "come to nothing")
    cases = (("three ry between", triples_across_three_ry),
             ("three rz between", triples_across_three_rz),
             ("a swap undone in the other order", triples_across_a_swap_undone),
             ("swaps round two h", triples_across_swaps_round_two_h),
             ("a controlled swap undone in the other order",
              triples_across_a_controlled_swap_undone))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel in cases:
            seen = _gates_on(kernel, [70000.3], 1)
            angles = [params[0] for name, _, params in seen if name == "rx"]
            ok &= _report(f"{label}: premise",
                          len(angles) == 1 and angles[0] != 70000.3 and all(
                              name in ("rx", "x") for name, _, _ in seen),
                          "CUDA-Q hands over on qubit 1: " + " ".join(
                              f"{name}{list(controls) or ''}{list(params) or ''}"
                              for name, controls, params in seen))
    finally:
        cudaq.set_target("cuqml")
    for label, kernel in cases:
        ok &= _refused_everywhere(label, kernel, (near,), needles, builds=6)
    return ok


def check_handed_over_one_for_one() -> bool:
    """Kernels whose rotations CUDA-Q hands over one for one, with a constant of a gate an
    argument's rotation is also at, or a loop or a call beside it: a layer at the arguments
    and at a captured list, through one called kernel; a constant switched on by a captured
    flag; that flag inside a called layer; rz(pi/16) and rz at an element 64 times in a loop
    CUDA-Q leaves whole; a captured np.float32; a `while` on a float beside a call; the number
    a called kernel returns. Answered at every build, on both targets, at fp32 and fp64, as
    CUDA-Q answers them: every amplitude and the value inside the bar.

    Each was refused, most in words untrue of it: a captured list handed on had no length, an
    `if` on its element survived, the loop was unrolled and its constants summed across the
    elements' rotations, the np.float32 called a number a kernel returns, the `while` taken for
    a constant beside an argument's rotation. Where CUDA-Q hands every rotation of a line over
    one for one, nothing was summed into one there, and the line is answered unread. The
    premises are CUDA-Q's: it hands over every rotation written, one for one.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    four = [[0.3, 0.5, 0.7, 0.9], [1.1, -0.4, 2.2, 0.6], [2.9, 1.3, -1.7, 0.2],
            [-0.8, 2.4, 0.1, 1.5]]
    sixty_four = [[0.05 * k + v for k in range(64)] for v in (0.3, -1.1, 2.2, 0.7)]
    one = [[0.7], [1.3], [-2.1], [2.9]]
    cases = (("a layer at a captured list, called", layer_then_captured_weights, four, 8),
             ("a constant switched on by a captured flag", switched_by_a_captured_flag,
              [r[:2] for r in four], 3),
             ("a captured flag in a called layer", calls_a_switched_layer, four, 4),
             ("turns beside elements in a loop left whole",
              turns_beside_elements_in_a_long_loop, sixty_four, 128),
             ("a captured np.float32 beside an element", a_narrow_element_beside_one, one, 2),
             ("a while on a float beside a call", a_float_loop_beside_a_call,
              [r[:2] for r in four], 4),
             ("a returned number beside an element", a_returned_number_beside_one, one, 2))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, rows, written in cases:
            seen = _handed_rotations(kernel, [rows[0]])
            ok &= _report(f"{label}: premise", seen == written,
                          f"CUDA-Q hands over {seen} rotations, of {written} written")
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, rows, _ in cases:
        ok &= _held_to_cudaq(label, kernel, [torch.tensor(rows, dtype=torch.float64)], both)
    return ok


def check_helpers_stay_off_the_reader() -> bool:
    """Generic kernels that call kernels -- with no argument's value, with four angles, with
    a list, a layer of 400 rx in a loop left whole, a slice, an index, an edge -- and write no
    rotation at a number beside one of its gate at an argument's angle: answered on both
    targets at fp32 and fp64 as CUDA-Q answers them, with nothing read past
    ``_ir.dependence`` on any first call -- no lift, no lining-up, no reading of what is
    written (section 7: the generic case costs nothing).

    Every kernel that called one with a rotation at an argument's angle was read whole on its
    first call, at a cost of 6 to 66 per cent, and a kernel called with no argument's value
    was reduced to be read for constants. A called kernel's rotation is now a number only
    where some call hands its argument one, and a kernel called with no argument's value is
    looked up in the IR CUDA-Q keeps, unreduced. The premises are CUDA-Q's: it hands over
    every rotation written, one for one.
    """
    surface, ir = cuqml._torch, cuqml._torch._ir
    counted = {"lift": 0, "paired": 0, "ir.lift": 0, "written": 0}
    real = (surface._lift, surface._paired, ir.lift, ir.written)

    def counting(key, fn):
        def wrapped(*args, **kwargs):
            counted[key] += 1
            return fn(*args, **kwargs)
        return wrapped

    gen = torch.Generator().manual_seed(31)
    cases = (("layers entangled by helpers", layers_with_helpers, (16,), 16),
             ("layers of four angles, called", layers_of_four_angles, (16,), 16),
             ("a layer called twice", a_layer_called_twice, (4, 4), 8),
             ("a deep layer called", a_deep_layer_called, (400,), 400),
             ("a layer's halves handed on as slices", halves_handed_on, (4,), 4),
             ("an element picked by an integer", element_by_index, (2,), 2),
             ("three layers by index", layers_by_index, (12,), 12),
             ("cost terms by edge", cost_terms_by_edge, (1, 1), 8))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, widths, written in cases:
            seen = _handed_rotations(kernel, [[0.1 * (k + 1) for k in range(w)]
                                              for w in widths])
            ok &= _report(f"{label}: premise", seen == written,
                          f"CUDA-Q hands over {seen} rotations, of {written} written")
    finally:
        cudaq.set_target("cuqml")
    try:
        surface._lift, surface._paired = counting("lift", real[0]), counting("paired", real[1])
        ir.lift, ir.written = counting("ir.lift", real[2]), counting("written", real[3])
        for label, kernel, widths, _ in cases:
            args = [torch.rand(ROWS, w, generator=gen, dtype=torch.float64) * 3.0
                    for w in widths]
            cudaq.set_target("qpp-cpu")
            want = torch.tensor([cudaq.observe(kernel, H2, *[a[r].tolist() for a in args])
                                 .expectation() for r in range(ROWS)], dtype=torch.float64)
            for target in ("cuqml", "cuqml-tensornet"):
                for precision, dtype, bar in (("fp32", torch.float32, TOL),
                                              ("fp64", torch.float64, 1e-10)):
                    cudaq.set_target(target, option=precision)
                    worst, reads = 0.0, 0
                    for _ in range(3):
                        for key in counted:
                            counted[key] = 0
                        got = cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), H2,
                                                  *[a.to(dtype).cuda() for a in args])
                        worst = max(worst, float((got.double().cpu() - want).abs().max()))
                        reads += sum(counted.values())
                    ok &= _report(f"{label}, {target}" + ", fp64" * (precision == "fp64"),
                                  worst < bar and reads == 0,
                                  f"3 first calls: {reads} reads past _ir.dependence "
                                  f"(_lift, _paired, _ir.lift, _ir.written); max |cuqml - "
                                  f"CUDA-Q| = {worst:.1e}")
    finally:
        surface._lift, surface._paired, ir.lift, ir.written = real
        cudaq.set_target("cuqml")
    return ok


@cudaq.kernel
def hundred_rx_on_an_ancilla(q: cudaq.qview):
    a = cudaq.qubit()
    for i in range(100):
        rx(0.1, a)
        h(a)


@cudaq.kernel
def triples_on_a_register_after_a_called_ancilla(b: float):
    """33 triples that cancel, then rx(b), on a qubit allocated
    after a call whose kernel allocates an ancilla and writes 100 rx on it."""
    q = cudaq.qvector(2)
    h(q[0])
    hundred_rx_on_an_ancilla(q)
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(r, q[1])


@cudaq.kernel
def padded_by_an_ancilla(q: cudaq.qview):
    a = cudaq.qubit()
    for i in range(100):
        rx(0.3, a)
        h(a)
    x.ctrl(a, q[0])


@cudaq.kernel
def triples_after_a_padded_call(b: float):
    """The triples and rx(b) on a register allocated after a call
    that allocates an ancilla."""
    q = cudaq.qvector(1)
    h(q[0])
    padded_by_an_ancilla(q)
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(q[0], r)


@cudaq.kernel
def triples_after_an_ancilla_in_a_loop(b: float):
    """The ancilla allocated inside a loop of one pass."""
    q = cudaq.qvector(1)
    h(q[0])
    for i in range(1):
        a = cudaq.qubit()
        for j in range(100):
            rx(0.3, a)
            h(a)
        x.ctrl(a, q[0])
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(q[0], r)


#: A captured flag, true, that switches on an ancilla's allocation.
ANCILLA_SWITCH = True


@cudaq.kernel
def triples_after_an_ancilla_in_a_branch(b: float):
    """The ancilla allocated inside a branch on a captured True."""
    q = cudaq.qvector(1)
    h(q[0])
    if ANCILLA_SWITCH:
        a = cudaq.qubit()
        for j in range(100):
            rx(0.3, a)
            h(a)
        x.ctrl(a, q[0])
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(q[0], r)


@cudaq.kernel
def ancilla_two_calls_down(q: cudaq.qview):
    c = cudaq.qubit()
    for i in range(100):
        rx(0.3, c)
        h(c)
    x.ctrl(c, q[0])


@cudaq.kernel
def triples_after_a_call_inside_a_call(q: cudaq.qview, b: float):
    ancilla_two_calls_down(q)
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(q[0], r)


@cudaq.kernel
def triples_two_calls_down(b: float):
    """Inside a called kernel, its own register after its call that
    allocates."""
    q = cudaq.qvector(1)
    h(q[0])
    triples_after_a_call_inside_a_call(q, b)


@cudaq.kernel
def an_input_after_a_padded_call(theta: list[float]):
    """The input read into a local, then a weight, the padded call,
    and the triples and rx(input) on a register allocated after it."""
    q = cudaq.qvector(1)
    t = theta[0]
    h(q[0])
    ry(theta[1], q[0])
    padded_by_an_ancilla(q)
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(t, r)
    x.ctrl(q[0], r)


@cudaq.kernel
def triples_after_a_padded_call_negated_beside(b: float, c: float):
    """``triples_after_a_padded_call`` with ry(c) written .adj, on the path that reads an angle
    as an argument negated."""
    q = cudaq.qvector(1)
    h(q[0])
    ry.adj(c, q[0])
    padded_by_an_ancilla(q)
    r = cudaq.qubit()
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(b, r)
    x.ctrl(q[0], r)


@cudaq.kernel
def hadamard_test_of_rx(q: cudaq.qview, a: float):
    anc = cudaq.qubit()
    h(anc)
    rx.ctrl(a, anc, q[0])
    h(anc)


@cudaq.kernel
def a_hadamard_test_then_a_register(t: list[float]):
    """A Hadamard test in a called kernel with its own ancilla, then a
    register the caller allocates."""
    q = cudaq.qvector(2)
    rx(0.3, q[0])
    hadamard_test_of_rx(q, t[0])
    r = cudaq.qvector(1)
    rx(t[1], r[0])
    x.ctrl(r[0], q[1])


@cudaq.kernel
def three_rx_on_an_ancilla(q: cudaq.qview):
    a = cudaq.qubit()
    rx(0.1, a)
    h(a)
    rx(0.2, a)
    h(a)
    rx(0.3, a)


@cudaq.kernel
def a_register_after_a_called_ancilla(b: float):
    """rx(b) and rx(0.3) apart on a qubit allocated after a call
    whose kernel allocates an ancilla."""
    q = cudaq.qvector(2)
    h(q[0])
    three_rx_on_an_ancilla(q)
    r = cudaq.qubit()
    rx(b, r)
    h(r)
    rx(0.3, r)
    x.ctrl(r, q[1])


@cudaq.kernel
def hadamard_test_of_ry(q: cudaq.qview, a: float):
    anc = cudaq.qubit()
    h(anc)
    ry.ctrl(a, anc, q[0])
    h(anc)


@cudaq.kernel
def a_hadamard_test_then_two_registers(theta: list[float]):
    """A Hadamard test with its own ancilla, then a register of two."""
    q = cudaq.qvector(2)
    ry(np.pi / 4, q[0])
    ry(theta[0], q[1])
    hadamard_test_of_ry(q, theta[1])
    out = cudaq.qvector(2)
    ry(np.pi / 4, out[0])
    x.ctrl(q[1], out[1])
    ry(theta[2], out[0])
    x.ctrl(out[0], q[0])


@cudaq.kernel
def swap_test_of_two(a: cudaq.qubit, b: cudaq.qubit):
    anc = cudaq.qubit()
    h(anc)
    swap.ctrl(anc, a, b)
    h(anc)


@cudaq.kernel
def a_swap_test_then_a_qubit(theta: list[float]):
    """A swap test with its ancilla in a helper, then a qubit."""
    q = cudaq.qvector(2)
    ry(np.pi / 3, q[0])
    ry(theta[0], q[1])
    swap_test_of_two(q[0], q[1])
    out = cudaq.qubit()
    ry(theta[1], out)
    x.ctrl(q[0], out)


@cudaq.kernel
def flagged_by_an_ancilla(q: cudaq.qview):
    a = cudaq.qubit()
    ry(0.4, a)
    x.ctrl(a, q[0])


@cudaq.kernel
def a_flag_then_a_register(b: float):
    """An ancilla helper, then a register at a constant and at b."""
    q = cudaq.qvector(2)
    h(q[0])
    ry(0.3, q[1])
    flagged_by_an_ancilla(q)
    r = cudaq.qubit()
    ry(0.5, r)
    x.ctrl(q[0], r)
    ry(b, r)


@cudaq.kernel
def a_flag_then_a_register_layered(theta: list[float]):
    """``a_flag_then_a_register`` as a layer, its input on the register, its weight before
    the call."""
    q = cudaq.qvector(2)
    h(q[0])
    ry(theta[1], q[1])
    flagged_by_an_ancilla(q)
    r = cudaq.qubit()
    ry(0.5, r)
    x.ctrl(q[0], r)
    ry(theta[0], r)


@cudaq.kernel
def pauli_xyi(qs: cudaq.qview, a: float):
    exp_pauli(a, qs, "XYI")


@cudaq.kernel
def pauli_xy(qs: cudaq.qview, a: float):
    exp_pauli(a, qs, "XY")


@cudaq.kernel
def pauli_iy(qs: cudaq.qview):
    exp_pauli(0.25, qs, "IY")


@cudaq.kernel
def triples_after_36_controlled_exp_pauli(b: float):
    """36 exp_pauli by 'XYI' under a control, then 24 triples and
    rx(b) on the Y qubit."""
    q = cudaq.qvector(3)
    for i in range(36):
        cudaq.control(pauli_xyi, q[2], q, 0.3)
    for i in range(24):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])


@cudaq.kernel
def triples_after_48_controlled_exp_pauli(b: float):
    """48 such calls, then 32 triples and rx(b)."""
    q = cudaq.qvector(3)
    for i in range(48):
        cudaq.control(pauli_xyi, q[2], q, 0.3)
    for i in range(32):
        rx(8.731237954862081e-12, q[1])
        rx(8.731237954862081e-12, q[1])
        rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])


@cudaq.kernel
def triples_after_exp_pauli_controlled_apart(b: float):
    """exp_pauli by 'XY' on a register of two, under a control on a
    qubit of its own, 36 times; then 24 triples and rx(b) on the Y qubit."""
    d = cudaq.qvector(2)
    c = cudaq.qubit()
    for i in range(36):
        cudaq.control(pauli_xy, c, d, 0.3)
    for i in range(24):
        rx(8.731237954862081e-12, d[1])
        rx(8.731237954862081e-12, d[1])
        rx(-1.7462475909724162e-11, d[1])
    rx(b, d[1])


@cudaq.kernel
def nothing_before_rx_then_16_controlled_exp_pauli(b: float):
    """32 constants that sum to nothing before rx(b) on q[1], rx(0.3)
    past an h, then 16 exp_pauli with a Y on q[1] under a control."""
    q = cudaq.qvector(2)
    c = cudaq.qubit()
    h(c)
    h(q[0])
    rx(-2.706683766007245e-10, q[1])
    for i in range(31):
        rx(8.731237954862081e-12, q[1])
    rx(b, q[1])
    h(q[1])
    rx(0.3, q[1])
    for i in range(16):
        cudaq.control(pauli_iy, c, q)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nothing_before_rx_then_25_controlled_exp_pauli(b: float):
    """50 constants that sum to nothing before rx(b), rx(0.3) past
    an h, then 25 such calls."""
    q = cudaq.qvector(2)
    c = cudaq.qubit()
    h(c)
    h(q[0])
    rx(-4.2783065978824197e-10, q[1])
    for i in range(49):
        rx(8.731237954862081e-12, q[1])
    rx(b, q[1])
    h(q[1])
    rx(0.3, q[1])
    for i in range(25):
        cudaq.control(pauli_iy, c, q)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_controlled_exp_pauli_beside_rx(b: float):
    """One exp_pauli with a Y on q[1] under a control, beside rx(b) and
    rx(0.3) apart."""
    q = cudaq.qvector(2)
    c = cudaq.qubit()
    h(c)
    h(q[0])
    rx(b, q[1])
    h(q[1])
    rx(0.3, q[1])
    cudaq.control(pauli_iy, c, q)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def exp_pauli_plain_and_controlled_beside_rx(b: float):
    """exp_pauli by 'XYI' plain, then under a control on its I qubit,
    then rx(0.5) and rx(b) apart on the Y qubit."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[2])
    pauli_xyi(q, 0.3)
    cudaq.control(pauli_xyi, q[2], q, 0.3)
    rx(0.5, q[1])
    h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def exp_pauli_controlled_apart_beside_rx(b: float):
    """exp_pauli by 'XY' on a register of two under a control on a
    qubit of its own, beside rx(0.5) and rx(b) apart on the Y qubit."""
    d = cudaq.qvector(2)
    c = cudaq.qubit()
    h(c)
    h(d[0])
    cudaq.control(pauli_xy, c, d, 0.3)
    rx(0.5, d[1])
    h(d[1])
    rx(b, d[1])
    x.ctrl(d[0], d[1])


@cudaq.kernel
def exp_pauli_controlled_apart_layered(theta: list[float]):
    """``exp_pauli_controlled_apart_beside_rx`` as a layer, its input on the Y qubit, its
    weight on the other."""
    d = cudaq.qvector(2)
    c = cudaq.qubit()
    h(c)
    ry(theta[1], d[0])
    cudaq.control(pauli_xy, c, d, 0.3)
    rx(0.5, d[1])
    h(d[1])
    rx(theta[0], d[1])
    x.ctrl(d[0], d[1])


@cudaq.kernel
def a_returned_number_then_a_pair(t: list[float]):
    """rx at a number a called kernel returns, then a constant
    and its negation, on a qubit with no argument's rotation."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(one_half(), q[0])
    rx(0.2, q[0])
    rx(-0.2, q[0])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_returned_number_inside_a_pair(t: list[float]):
    """The returned number between a constant and its negation."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(0.25, q[0])
    rx(one_half(), q[0])
    rx(-0.25, q[0])
    rx(t[0], q[1])
    x.ctrl(q[0], q[1])


#: Numbers a kernel captures, for branches CUDA-Q decides before the kernel runs.
CAPTURED_FLOATS = [0.7, 0.2, -0.9]
CAPTURED_INTS = [3, 2, -5]
CAPTURED_MODE = [1]


@cudaq.kernel
def a_branch_on_an_and(theta: list[float]):
    """A branch on two captured floats joined by `and`."""
    q = cudaq.qvector(2)
    if CAPTURED_FLOATS[0] > 0.5 and CAPTURED_FLOATS[1] < 0.5:
        rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_remainder(theta: list[float]):
    """A branch on a captured integer's remainder."""
    q = cudaq.qvector(2)
    if CAPTURED_INTS[0] % 2 == 1:
        rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_floor_division(theta: list[float]):
    """A branch on a captured negative integer's floor division, which
    CUDA-Q does not take."""
    q = cudaq.qvector(2)
    if CAPTURED_INTS[2] // 2 == -2:
        rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_negative_remainder(theta: list[float]):
    """A branch on a captured negative integer's remainder by two."""
    q = cudaq.qvector(2)
    if CAPTURED_INTS[2] % 2 == 1:
        rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_an_unsigned_remainder(theta: list[float]):
    """-5 % 3 is 2 to CUDA-Q, an unsigned remainder, where Python says 1: the branch CUDA-Q
    takes."""
    q = cudaq.qvector(2)
    if CAPTURED_INTS[2] % 3 == 2:
        rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_the_count_in_a_long_loop(theta: list[float]):
    """rx(0.3) on every fifth of 55 passes of a loop CUDA-Q leaves
    whole."""
    q = cudaq.qvector(2)
    for i in range(55):
        if i % 5 == 0:
            rx(0.3, q[0])
        h(q[0])
    ry(0.5, q[1])
    h(q[1])
    ry(theta[0], q[1])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_an_assignment_either_side(b: float):
    """An if/else assignment on a captured element that a later branch
    reads."""
    q = cudaq.qvector(2)
    h(q[0])
    n = 0
    if CAPTURED_MODE[0] == 1:
        n = 2
    else:
        n = 3
    if n == 2:
        ry(0.5, q[1])
    h(q[1])
    ry(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def returns_one() -> int:
    return 1


@cudaq.kernel
def triples_behind_a_stored_choice(b: float):
    """A choice stored on either side of a branch on a number a called
    kernel returns, then the triples in a branch on what was stored."""
    q = cudaq.qvector(2)
    h(q[0])
    n = [0]
    if returns_one() == 1:
        n[0] = 1
    else:
        n[0] = 2
    if n[0] == 1:
        for i in range(33):
            rx(8.731237954862081e-12, q[1])
            rx(8.731237954862081e-12, q[1])
            rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_behind_a_choice_stored_once(b: float):
    """The choice stored on one side only."""
    q = cudaq.qvector(2)
    h(q[0])
    n = [0]
    if returns_one() == 2:
        n[0] = 1
    if n[0] == 0:
        for i in range(33):
            rx(8.731237954862081e-12, q[1])
            rx(8.731237954862081e-12, q[1])
            rx(-1.7462475909724162e-11, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


#: A captured integer whose product with four literals is past i64.
CAPTURED_FACTOR = [2]


@cudaq.kernel
def a_branch_on_a_product_past_64_bits(t: list[float]):
    """A branch on a captured element times four literals, each at most 1e5: 2e20 to Python's
    integers, where CUDA-Q's i64 product wraps below nothing and takes the other branch; with
    one rx either way on the line of rx(t[0])."""
    q = cudaq.qvector(2)
    n = CAPTURED_FACTOR[0] * 100000 * 100000 * 100000 * 100000
    if n > 0:
        rx(0.3, q[0])
    else:
        rx(0.5, q[0])
    h(q[0])
    rx(t[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_product_inside_64_bits(t: list[float]):
    """The same with a product inside i64, read as CUDA-Q runs it."""
    q = cudaq.qvector(2)
    n = CAPTURED_FACTOR[0] * 100000 * 100000
    if n > 0:
        rx(0.3, q[0])
    else:
        rx(0.5, q[0])
    h(q[0])
    rx(t[0], q[0])
    x.ctrl(q[0], q[1])


def _handed_gates(kernel, args: list) -> list:
    """Every gate CUDA-Q hands the simulator for ``kernel`` at ``args`` -- in the kernel's own
    order, a float or a list each -- as its name, controls, targets and angles. Asked at fp64
    on the state vector."""
    surface = cuqml._torch
    widths = tuple(len(arg) if isinstance(arg, list) else 1 for arg in args)
    flat = [v for arg in args for v in (arg if isinstance(arg, list) else [arg])]
    captured = surface._capture(kernel, flat, surface._kinds(kernel), widths)
    return [(gate[0], tuple(gate[1]), tuple(gate[2]), tuple(gate[3]))
            for kind, payload in captured["ops"] if kind == "gates" for gate in payload]


def _premises(cases) -> bool:
    """Each case's premise, from what CUDA-Q hands over at its arguments: ``(label, kernel,
    args, holds, said)``, where ``holds`` is asked of the gates and ``said`` says what it
    asks."""
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        for label, kernel, args, holds, said in cases:
            gates = _handed_gates(kernel, args)
            ok &= _report(f"{label}: premise", holds(gates), said)
    finally:
        cudaq.set_target("cuqml")
    return ok


def _rx_on(gates, qubit: int) -> list:
    """The angles of the uncontrolled rx handed over on ``qubit``, in order."""
    return [params[0] for name, controls, targets, params in gates
            if name == "rx" and not controls and targets == (qubit,)]


def _held_near_and_small(label, kernel, near: list, small: list) -> bool:
    """``kernel`` held to CUDA-Q as ``_held_to_cudaq`` holds it, at fp64 on arguments ``near``
    1e5, where a sum CUDA-Q made would show past 1e-10, and at fp32 on ``small`` ones, at most
    a few, where single precision's own rounding is inside TOL."""
    return (_held_to_cudaq(label, kernel, [torch.tensor(near, dtype=torch.float64)],
                           (("fp64", torch.float64, 1e-10),))
            & _held_to_cudaq(label, kernel, [torch.tensor(small, dtype=torch.float64)],
                             (("fp32", torch.float32, TOL),)))


def check_qubits_numbered_late() -> bool:
    """33 triples of constants that cancel, then rx at an argument, on a register allocated
    after a qubit allocated elsewhere -- by a called kernel, inside a loop of one pass, inside
    a branch on a captured True, inside a called kernel by the kernel it calls, before an input
    read into a local and a weight, beside an angle written .adj -- refused by name at every
    build, on both targets, at fp32 and fp64, on the line CUDA-Q hands the sum over on; the
    layer as a TorchLayer too.

    The reading numbered qubits in the order the kernel allocates them, through calls, loops and
    branches, and CUDA-Q numbers the kernel's own registers at its top level first: the
    register's line was counted against the ancilla's, which held as many rotations, and the
    triples' sum ran as the argument, 1.3e-10 to 6.4e-10 from CUDA-Q near 1e5. A qubit allocated
    elsewhere has no number now. The premises are CUDA-Q's: at 70000.3 it hands over one rx at
    another number on the register's qubit, and the ancilla's 100 rx on another, after it.
    """
    near = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    c = torch.tensor([0.3, 0.7, 1.1, -0.4], dtype=torch.float64)
    weights = torch.tensor([0.4, 1.1, -0.7, 2.0], dtype=torch.float64)
    layered = torch.stack([near, weights], dim=1)
    cases = (("an ancilla in a called kernel", triples_on_a_register_after_a_called_ancilla,
              [70000.3], (near,), None, 2, 3, 0.1),
             ("a padded call", triples_after_a_padded_call, [70000.3], (near,), None, 1, 2,
              0.3),
             ("an ancilla in a loop of one pass", triples_after_an_ancilla_in_a_loop,
              [70000.3], (near,), None, 1, 2, 0.3),
             ("an ancilla in a branch on a captured True",
              triples_after_an_ancilla_in_a_branch, [70000.3], (near,), None, 1, 2, 0.3),
             ("two calls down", triples_two_calls_down, [70000.3], (near,), None, 1, 2,
              0.3),
             ("an input read into a local", an_input_after_a_padded_call,
              [[70000.3, 0.4]], (layered,), _layered(1, 1), 1, 2, 0.3),
             ("beside an angle written .adj", triples_after_a_padded_call_negated_beside,
              [70000.3, 0.3], (near, c), None, 1, 2, 0.3))
    ok = _premises([(label, kernel, args,
                     lambda gates, mine=mine, theirs=theirs, pad=pad: (
                         len(_rx_on(gates, mine)) == 1 and _rx_on(gates, mine)[0] != 70000.3
                         and _rx_on(gates, theirs) == [pad] * 100),
                     f"CUDA-Q hands over one rx on qubit {mine} at another number than "
                     f"70000.3, and rx({pad}) 100 times on qubit {theirs}")
                    for label, kernel, args, _, _, mine, theirs, pad in cases])
    for label, kernel, _, columns, call, mine, _, _ in cases:
        needles = (("on qubits it gives no number here",
                    "which 'triples_two_calls_down' calls, allocates",
                    "CUDA-Q handed the simulator 101 there") if kernel is triples_two_calls_down
                   else (f"for 'rx' on qubit {mine}, among them one at an argument's angle",
                         "CUDA-Q handed the simulator 1 there",
                         "3 constant rotations written in a row", "come to nothing"))
        ok &= _refused_everywhere(label, kernel, columns, needles, builds=6)
        if call is not None:
            ok &= _refused_everywhere(f"{label}, as a TorchLayer", kernel, columns, needles,
                                      call, builds=6)
    return ok


def check_qubits_numbered_late_answered() -> bool:
    """Kernels with an ancilla in a called kernel and a register the caller allocates after the
    call, whose rotations CUDA-Q hands over one for one: a Hadamard test of rx; rx(b) and a
    constant apart after an ancilla's three; a Hadamard test of ry before a register of two; a
    swap test before a qubit; an ancilla's flag before a register at a constant and at b.
    Answered at every build, on both targets, at fp32 and fp64, as CUDA-Q answers them; those
    that are layers as TorchLayers too, forward and backward.

    Each was refused in untrue words -- "writes 0" on a qubit where it writes as many as CUDA-Q
    runs -- the register's line counted against the ancilla's. The ancilla has no number now:
    its rotations are counted in its gate's pool, against those handed over on qubits the
    reading numbers none of, and each is held there, in order, to the one CUDA-Q handed over.
    The premises are CUDA-Q's: it numbers the register after the call before the called
    kernel's ancilla, and hands over every rotation written.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    pairs = [[0.7, 0.4], [1.3, -1.1], [-2.1, 2.2], [2.9, 0.9]]
    threes = [[0.3, 0.7, 1.1], [1.2, -0.4, 2.2], [2.9, 0.5, -1.3], [0.1, 2.5, 0.8]]
    near = [70000.3, 98765.4321, 65537.3, 1.234]
    cases = (("a Hadamard test of rx", a_hadamard_test_then_a_register, [pairs[0]],
              pairs, lambda gates: ("rx", (), (2,), (0.4,)) in gates
              and any(g[0] == "rx" and g[1] == (3,) for g in gates), "rx(t[1]) on qubit 2, the "
              "test's controlled rx under qubit 3", 3),
             ("three rx on an ancilla", a_register_after_a_called_ancilla, [near[0]],
              near, lambda gates: _rx_on(gates, 2) == [70000.3, 0.3]
              and _rx_on(gates, 3) == [0.1, 0.2, 0.3], "rx(b) and rx(0.3) on qubit 2, the "
              "ancilla's three on qubit 3", 5),
             ("a Hadamard test of ry", a_hadamard_test_then_two_registers, [threes[0]],
              threes, lambda gates: ("ry", (), (2,), (1.1,)) in gates
              and any(g[0] == "ry" and g[1] == (4,) for g in gates), "ry(theta[2]) on qubit 2, "
              "the test's controlled ry under qubit 4", 5),
             ("a swap test", a_swap_test_then_a_qubit, [pairs[0]], pairs,
              lambda gates: ("ry", (), (2,), (0.4,)) in gates
              and any(g[0] == "swap" and g[1] == (3,) for g in gates), "ry(theta[1]) on qubit "
              "2, the controlled swap under qubit 3", 3),
             ("an ancilla's flag", a_flag_then_a_register, [near[0]], near,
              lambda gates: [g[3][0] for g in gates if g[0] == "ry" and g[2] == (2,)]
              == [0.5, 70000.3] and ("ry", (), (3,), (0.4,)) in gates, "ry(0.5) and ry(b) on "
              "qubit 2, the ancilla's ry(0.4) on qubit 3", 4),
             ("an ancilla's flag in a layer", a_flag_then_a_register_layered,
              [pairs[0]], pairs, lambda gates: [g[3][0] for g in gates if g[0] == "ry"
                                                  and g[2] == (2,)] == [0.5, 0.7]
              and ("ry", (), (3,), (0.4,)) in gates, "ry(0.5) and ry(theta[0]) on qubit 2, the "
              "ancilla's ry(0.4) on qubit 3", 4))
    ok = _premises([(label, kernel, args, lambda gates, holds=holds, written=written: (
        holds(gates) and sum(g[0] in ("rx", "ry", "rz", "r1") for g in gates) == written),
                     f"CUDA-Q hands over {said}, and {written} rotations, as many as written")
                    for label, kernel, args, _, holds, said, written in cases])
    small = [0.7, 1.3, -2.1, 2.9]
    for label, kernel, _, rows, _, _, _ in cases:
        ok &= (_held_near_and_small(label, kernel, rows, small) if rows is near else
               _held_to_cudaq(label, kernel, [torch.tensor(rows, dtype=torch.float64)], both))
    for label, kernel, inputs, rows in (("a Hadamard test of ry",
                                         a_hadamard_test_then_two_registers, 1, threes),
                                        ("a swap test", a_swap_test_then_a_qubit, 1, pairs),
                                        ("an ancilla's flag in a layer",
                                         a_flag_then_a_register_layered, 1, pairs)):
        ok &= _layer_held_to_cudaq(label, kernel, inputs, rows)
    return ok


def check_exp_pauli_under_a_control() -> bool:
    """exp_pauli under cudaq.control beside rotations about X on its Y qubit. Refused by name at
    every build, on both targets, at fp32 and fp64, where constants that sum to nothing stand
    before rx at an argument there: 36 or 48 calls by 'XYI' controlled by a qubit of the
    register, 36 by 'XY' controlled by a qubit of its own, 16 or 25 by 'IY' after the constants.
    Answered as CUDA-Q answers them where there are none: one call by 'IY', one by 'XYI' plain
    and one controlled, one by 'XY' -- the last as a TorchLayer too.

    The reading put the call's control on the quarter turns about X that NVQIR makes of the Y,
    which it controls not: two rotations on the qubit's own line went uncounted for each call,
    as many merged there went unseen, and the constants' sum ran as the argument, 1e-10 to
    3.2e-10 from CUDA-Q near 1e5 -- and one such call beside rx(b) was refused, "writes 2". Only
    the rz takes the call's controls now. The premises are CUDA-Q's: it hands the quarter turns
    over with no control, and one rx at another number than b where constants stand before it.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    near = torch.tensor([70000.3, 98765.4321, 65537.3, 0.7], dtype=torch.float64)
    quarter = 0.5 * math.pi

    def uncontrolled_quarters(gates, qubit):
        turns = [g for g in gates if g[0] == "rx" and g[2] == (qubit,)
                 and abs(abs(g[3][0]) - quarter) < 1e-15]
        return bool(turns) and all(not g[1] for g in turns)

    refused = (("36 calls by 'XYI' controlled", triples_after_36_controlled_exp_pauli,
                1, 73, ("CUDA-Q handed the simulator 73 there",
                        "2 constant rotations written in a row for 'rx' on qubit 1, from "
                        "1.57079633, come to nothing")),
               ("48 calls by 'XYI' controlled", triples_after_48_controlled_exp_pauli,
                1, 97, ("CUDA-Q handed the simulator 97 there",
                        "2 constant rotations written in a row for 'rx' on qubit 1, from "
                        "1.57079633, come to nothing")),
               ("36 calls by 'XY' controlled apart",
                triples_after_exp_pauli_controlled_apart, 1, 73,
                ("CUDA-Q handed the simulator 73 there",
                 "2 constant rotations written in a row for 'rx' on qubit 1, from 1.57079633, "
                 "come to nothing")),
               ("32 constants then 16 calls by 'IY'",
                nothing_before_rx_then_16_controlled_exp_pauli, 1, 34,
                ("CUDA-Q handed the simulator 34 there",
                 "32 constant rotations written in a row for 'rx' on qubit 1",
                 "come to nothing")),
               ("50 constants then 25 calls by 'IY'",
                nothing_before_rx_then_25_controlled_exp_pauli, 1, 52,
                ("CUDA-Q handed the simulator 52 there",
                 "50 constant rotations written in a row for 'rx' on qubit 1",
                 "come to nothing")))
    answered = (("one call by 'IY'", a_controlled_exp_pauli_beside_rx, 1, 4),
                ("by 'XYI' plain and controlled", exp_pauli_plain_and_controlled_beside_rx,
                 1, 6),
                ("one call by 'XY' controlled apart", exp_pauli_controlled_apart_beside_rx,
                 1, 4))
    ok = _premises([(label, kernel, [70000.3], lambda gates, qubit=qubit, handed=handed: (
        uncontrolled_quarters(gates, qubit) and len(_rx_on(gates, qubit)) == handed
        and 70000.3 not in _rx_on(gates, qubit)),
                     f"CUDA-Q hands over the quarter turns on qubit {qubit} with no control, "
                     f"and {handed} rx there, none at 70000.3")
                    for label, kernel, qubit, handed, _ in refused]
                   + [(label, kernel, [70000.3], lambda gates, qubit=qubit, handed=handed: (
                       uncontrolled_quarters(gates, qubit)
                       and len(_rx_on(gates, qubit)) == handed
                       and 70000.3 in _rx_on(gates, qubit)),
                       f"CUDA-Q hands over the quarter turns on qubit {qubit} with no control, "
                       f"and {handed} rx there, one of them at 70000.3")
                      for label, kernel, qubit, handed in answered]
                   + [("one call by 'XY' controlled apart, as a layer",
                       exp_pauli_controlled_apart_layered, [[0.3, 0.7]],
                       lambda gates: uncontrolled_quarters(gates, 1)
                       and _rx_on(gates, 1)[2:] == [0.5, 0.3],
                       "CUDA-Q hands over the quarter turns on qubit 1 with no control, then "
                       "rx(0.5) and rx(theta[0])")])
    for label, kernel, _, _, needles in refused:
        ok &= _refused_everywhere(label, kernel, (near,), needles, builds=6)
    rows = [[0.3, 0.7], [1.2, -0.4], [2.9, 0.5], [0.1, 2.5]]
    for label, kernel, _, _ in answered:
        ok &= _held_near_and_small(label, kernel, [70000.3, 98765.4321, 65537.3, 1.234],
                                   [0.7, 1.3, -2.1, 2.9])
    ok &= _held_to_cudaq("one call by 'XY' controlled apart, as a layer",
                         exp_pauli_controlled_apart_layered,
                         [torch.tensor(rows, dtype=torch.float64)], both)
    ok &= _layer_held_to_cudaq("one call by 'XY' controlled apart, as a layer",
                               exp_pauli_controlled_apart_layered, 1, rows)
    return ok


def check_lines_held_by_what_is_read() -> bool:
    """A number a called kernel returns, beside a constant and its negation on a qubit with no
    argument's rotation -- after them, between them -- answered at every build, on both targets,
    at fp32 and fp64, as CUDA-Q answers them.

    A line was held wherever an angle was not read, and these were refused as holding one "at
    an argument's angle". A line is held now where a rotation is written there at an argument's
    angle, or at one not read beside one CUDA-Q handed over there that reads as an argument at
    the probes. The premises are CUDA-Q's: on qubit 0 it hands over one rx, at 0.5, a number at
    every row.
    """
    rows = [[70000.3], [98765.4321], [65537.3], [0.7]]
    cases = (("a returned number then a pair", a_returned_number_then_a_pair),
             ("a returned number inside a pair", a_returned_number_inside_a_pair))
    ok = _premises([(label, kernel, [rows[0]], lambda gates: _rx_on(gates, 0) == [0.5],
                     "CUDA-Q hands over one rx on qubit 0, at 0.5") for label, kernel in cases])
    for label, kernel in cases:
        ok &= _held_near_and_small(label, kernel, rows, [[0.7], [1.3], [-2.1], [2.9]])
    return ok


def check_branches_decided_as_cudaq_decides_them() -> bool:
    """Branches on what a kernel captured, which CUDA-Q decides before the kernel runs: two
    floats joined by `and`; an integer's remainder; a negative one's floor division, not taken;
    its remainder by two; by three, which CUDA-Q takes the unsigned remainder of; the count of a
    loop of 55 passes CUDA-Q leaves whole, every fifth; an assignment on either side that a later
    branch reads. Answered at every build, on both targets, at fp32 and fp64, as CUDA-Q answers
    them. And a choice stored on either side of a branch on a number a called kernel returns, or
    on one side, before triples in a branch on it: refused by name, since the store may not run.

    The reading had no `%`, `//`, `and` or `or` as CUDA-Q emits them -- an unsigned remainder, a
    floor division, a branch that yields -- and refused each as "a branch on what is not known
    before the kernel runs"; and it took a store on either side of a branch it could not decide
    as made, deciding a later branch on it. The premises are CUDA-Q's: how many rx it hands over
    on qubit 0, or ry on qubit 1, which says which way it decided.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    threes = [[0.3, 0.7, 1.1], [1.2, -0.4, 2.2], [2.9, 0.5, -1.3], [0.1, 2.5, 0.8]]
    near = [70000.3, 98765.4321, 65537.3, 0.7]
    cases = (("two floats joined by and", a_branch_on_an_and, 0, 2),
             ("a remainder", a_branch_on_a_remainder, 0, 2),
             ("a floor division not taken", a_branch_on_a_floor_division, 0, 1),
             ("a negative number's remainder by two", a_branch_on_a_negative_remainder, 0, 2),
             ("a negative number's remainder by three, unsigned",
              a_branch_on_an_unsigned_remainder, 0, 2),
             ("every fifth pass of 55", a_branch_on_the_count_in_a_long_loop, 0, 12))
    ok = _premises([(label, kernel, [threes[0]], lambda gates, qubit=qubit, handed=handed: (
        len(_rx_on(gates, qubit)) == handed), f"CUDA-Q hands over {handed} rx on qubit {qubit}")
                    for label, kernel, qubit, handed in cases]
                   + [("an assignment either side", a_branch_on_an_assignment_either_side,
                       [1.234], lambda gates: [g[3][0] for g in gates if g[0] == "ry"]
                       == [0.5, 1.234], "CUDA-Q hands over ry(0.5) and ry(b) on qubit 1")]
                   + [(label, kernel, [70000.3], lambda gates: _rx_on(gates, 1) == [70000.3],
                       "CUDA-Q hands over one rx on qubit 1, at 70000.3")
                      for label, kernel in (("a choice stored either side",
                                             triples_behind_a_stored_choice),
                                            ("a choice stored once",
                                             triples_behind_a_choice_stored_once))])
    for label, kernel, _, _ in cases:
        ok &= _held_to_cudaq(label, kernel, [torch.tensor(threes, dtype=torch.float64)], both)
    ok &= _held_near_and_small("an assignment either side",
                               a_branch_on_an_assignment_either_side, near, [0.7, 1.3, -2.1, 2.9])
    needles = ("could not be read to tell whether they meet",
               "a branch on what is not known before the kernel runs holds it")
    for label, kernel in (("a choice stored either side", triples_behind_a_stored_choice),
                          ("a choice stored once", triples_behind_a_choice_stored_once)):
        ok &= _refused_everywhere(label, kernel, (torch.tensor(near, dtype=torch.float64),),
                                  needles, builds=6)
    return ok


def check_the_reading_held_to_what_is_handed_over() -> bool:
    """A kernel the reading reads otherwise than CUDA-Q runs it, with as many rotations on the
    line of an argument's either way: a branch on a captured element times four literals, which
    Python's integers put past i64 and CUDA-Q's multiplication wraps. Refused by name at every
    build, on both targets, at fp32 and fp64, as what CUDA-Q handed over there is not what the
    kernel writes there. Its twin inside i64 is answered as CUDA-Q answers it.

    The count of rotations by line rests on the lines read being CUDA-Q's, and where the two
    were as many a line was answered unread: this is the check that a line read as another than
    CUDA-Q runs it is refused where what CUDA-Q handed over there differs from what is read.
    Where as many are handed over as written, each has to be the one written there, in order, at
    both probes. Where the reading leaves out just the constants CUDA-Q summed to nothing into
    the argument's rotation -- a called kernel's parameter CUDA-Q folds otherwise than the
    reading, docs/known-limits.md -- the two agree, and such a kernel is answered wrong. The
    premises are CUDA-Q's: it hands over rx(0.5) and rx(t[0]) on qubit 0 where Python's integers
    take the other branch, and rx(0.3) and rx(t[0]) inside i64.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    rows = [[0.7], [1.3], [-2.1], [2.9]]
    product = CAPTURED_FACTOR[0] * 100000 * 100000 * 100000 * 100000
    ok = _report("a product past i64: Python's integers", product > 0 and product >= 2 ** 63,
                 f"{product} is above nothing and past i64's {2 ** 63 - 1}")
    ok &= _premises([("a product past i64", a_branch_on_a_product_past_64_bits, [rows[0]],
                      lambda gates: _rx_on(gates, 0) == [0.5, 0.7],
                      "CUDA-Q hands over rx(0.5) and rx(t[0]) on qubit 0"),
                     ("a product inside i64", a_branch_on_a_product_inside_64_bits, [rows[0]],
                      lambda gates: _rx_on(gates, 0) == [0.3, 0.7],
                      "CUDA-Q hands over rx(0.3) and rx(t[0]) on qubit 0")])
    ok &= _refused_everywhere("a product past i64", a_branch_on_a_product_past_64_bits,
                              (torch.tensor(rows, dtype=torch.float64),),
                              ("CUDA-Q handed the simulator 2 rotations 'rx' on qubit 0, as many "
                               "as the kernel", "is not the one written there",
                               "What CUDA-Q handed over there is not what the kernel writes "
                               "there"), builds=6)
    ok &= _held_to_cudaq("a product inside i64", a_branch_on_a_product_inside_64_bits,
                         [torch.tensor(rows, dtype=torch.float64)], both)
    return ok


@cudaq.kernel
def ry_on_an_ancilla(q: cudaq.qview):
    a = cudaq.qubit()
    ry(0.11, a)
    x.ctrl(q[0], a)


@cudaq.kernel
def a_register_sized_at_run_time_after_an_ancilla(theta: list[float]):
    """A called ancilla, a qubit, then a register sized by an
    argument's length -- which CUDA-Q numbers, with the rest, in the order it reaches them."""
    q = cudaq.qvector(1)
    ry_on_an_ancilla(q)
    r = cudaq.qubit()
    p = cudaq.qvector(len(theta))
    ry(theta[0], r)
    ry(0.41, p[1])
    x.ctrl(r, p[0])


@cudaq.kernel
def triples_beside_a_register_sized_at_run_time(theta: list[float]):
    """The same with an input read into a local, and 33 triples that cancel before rx at it on
    the qubit allocated after the ancilla."""
    q = cudaq.qvector(1)
    t = theta[0]
    ry_on_an_ancilla(q)
    r = cudaq.qubit()
    p = cudaq.qvector(len(theta))
    for i in range(33):
        rx(8.731237954862081e-12, r)
        rx(8.731237954862081e-12, r)
        rx(-1.7462475909724162e-11, r)
    rx(t, r)
    x.ctrl(r, p[0])


def check_qubits_numbered_beside_a_register_sized_at_run_time() -> bool:
    """A register sized by an argument's length beside a called ancilla, which CUDA-Q numbers,
    with every other qubit, in the order it reaches it: a qubit allocated after the ancilla at
    ry(theta[0]) beside a constant on the register, answered at every build, on both targets, at
    fp32 and fp64, as CUDA-Q answers it; the same with 33 triples that cancel before rx at an
    input read into a local, refused by name at every build.

    CUDA-Q numbers a kernel's own registers first only where each has a size written in its IR:
    beside one sized at run time it numbers every qubit as it reaches it, measured. So only the
    kernel's own before the first other one is reached have a number here, and the rest are
    counted in their gate's pool. The premises are CUDA-Q's: the ancilla is qubit 1, before the
    qubit after it, 2; and at 70000.3 one rx on qubit 2, at another number.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    pairs = [[0.7, 0.4], [1.3, -1.1], [-2.1, 2.2], [2.9, 0.9]]
    near = torch.tensor([[70000.3, 0.4], [98765.4321, -1.1], [65537.3, 2.2], [0.7, 0.9]],
                        dtype=torch.float64)
    ok = _premises([("a register sized at run time after an ancilla",
                     a_register_sized_at_run_time_after_an_ancilla, [pairs[0]],
                     lambda gates: [g for g in gates if g[0] == "ry"] == [
                         ("ry", (), (1,), (0.11,)), ("ry", (), (2,), (0.7,)),
                         ("ry", (), (4,), (0.41,))],
                     "CUDA-Q hands over ry(0.11) on qubit 1, ry(theta[0]) on 2, ry(0.41) on 4"),
                    ("the triples beside it", triples_beside_a_register_sized_at_run_time,
                     [[70000.3, 0.4]],
                     lambda gates: len(_rx_on(gates, 2)) == 1 and _rx_on(gates, 2)[0] != 70000.3
                     and ("ry", (), (1,), (0.11,)) in gates,
                     "CUDA-Q hands over ry(0.11) on qubit 1, and one rx on qubit 2 at another "
                     "number than 70000.3")])
    ok &= _held_to_cudaq("a register sized at run time after an ancilla",
                         a_register_sized_at_run_time_after_an_ancilla,
                         [torch.tensor(pairs, dtype=torch.float64)], both)
    ok &= _refused_everywhere("the triples beside it", triples_beside_a_register_sized_at_run_time,
                              (near,), ("on qubits it gives no number here",
                                        "beside a register sized at run time",
                                        "CUDA-Q handed the simulator 1 there"), builds=6)
    return ok


#: Captured lists whose elements a sine is taken of in a kernel: computed by the C library.
CAPTURED_ANGLES = [0.3]
CAPTURED_NOTHING = [0.0]


@cudaq.kernel
def a_sine_of_a_captured_element_apart(t: list[float]):
    """rx at the sine of a captured element, then rx at an element across an h: a constant the
    reading computes through the C library, on a line CUDA-Q hands over one for one."""
    q = cudaq.qvector(2)
    rx(np.sin(CAPTURED_ANGLES[0]), q[0])
    h(q[0])
    rx(t[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_sine_of_nothing_before_an_input(t: list[float]):
    """rx at the sine of a captured element that is nothing, before rx at an input read into a
    local: CUDA-Q hands the two over as one, at the input's value."""
    q = cudaq.qvector(2)
    a = t[0]
    rx(np.sin(CAPTURED_NOTHING[0]), q[0])
    rx(a, q[0])
    x.ctrl(q[0], q[1])


def check_constants_the_c_library_computes() -> bool:
    """A constant the kernel computes through a function the C library rounds as it will -- a
    sine of a captured element -- on the line of rx at an argument: answered as CUDA-Q answers
    it, at every build, on both targets, at fp32 and fp64, where CUDA-Q hands every rotation
    over, each held to the one written within 1e-12; refused by name where CUDA-Q sums one into
    rx at an input -- the sine of nothing -- as a number not read to the bit.

    The reading had no function of numbers but IEEE's arithmetic, and took such an angle for one
    it does not read. It computes one now, as near the C library's number, which the check of
    each rotation handed over against the one written compares within _SAME, and the count by
    line takes for one not read. The premises are CUDA-Q's: it hands over rx at sin(0.3) and rx
    at t[0] on qubit 0 apart, and one rx where the two meet.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    rows = [[0.7], [1.3], [-2.1], [2.9]]
    near = torch.tensor([[70000.3], [98765.4321], [65537.3], [0.7]], dtype=torch.float64)
    ok = _premises([("a sine apart from an element", a_sine_of_a_captured_element_apart,
                     [rows[0]], lambda gates: _rx_on(gates, 0) == [math.sin(0.3), 0.7],
                     "CUDA-Q hands over rx(sin(0.3)) and rx(t[0]) on qubit 0, sin(0.3) as "
                     "Python's math computes it"),
                    ("the sine of nothing before an input", a_sine_of_nothing_before_an_input,
                     [[70000.3]], lambda gates: len(_rx_on(gates, 0)) == 1,
                     "CUDA-Q hands over one rx on qubit 0, where two are written")])
    ok &= _held_to_cudaq("a sine apart from an element", a_sine_of_a_captured_element_apart,
                         [torch.tensor(rows, dtype=torch.float64)], both)
    ok &= _refused_everywhere("the sine of nothing before an input",
                              a_sine_of_nothing_before_an_input, (near,),
                              ("CUDA-Q handed the simulator 1 there",
                               "a function of numbers the C library computes"), builds=6)
    return ok


@cudaq.kernel
def rows_of_rx_and_h_past_an_inner_count(theta: list[float]):
    """rx(0.1) and h on each of 12 qubits, 99 times, by an inner loop
    whose count is used again after the outer one, then rx at an element on each. CUDA-Q carries
    the inner count round the outer loop, and a pass changes it."""
    q = cudaq.qvector(12)
    for i in range(99):
        for j in range(12):
            rx(0.1, q[j])
            h(q[j])
    for j in range(12):
        rx(theta[j], q[j])


@cudaq.kernel
def steps_of_rz_and_a_ring(theta: list[float]):
    """rz(0.05) on each of 8 qubits and a ring of x.ctrl, 60 times,
    then rz and ry at elements on each."""
    q = cudaq.qvector(8)
    for j in range(8):
        h(q[j])
    for step in range(60):
        for j in range(8):
            rz(0.05, q[j])
        for j in range(7):
            x.ctrl(q[j], q[j + 1])
    for j in range(8):
        rz(theta[j], q[j])
        ry(theta[8 + j], q[j])


@cudaq.kernel
def a_while_counting_up(theta: list[float]):
    """rx(0.1) and h 60 times, by a `while` that steps its count at the
    end of its body, then rx at an element."""
    q = cudaq.qvector(2)
    i = 0
    while i < 60:
        rx(0.1, q[0])
        h(q[0])
        i += 1
    rx(theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_while_counting_down_by_twos(theta: list[float]):
    """The same, counted down by twos from 120."""
    q = cudaq.qvector(2)
    i = 120
    while i > 0:
        rx(0.1, q[0])
        h(q[0])
        i -= 2
    rx(theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def triples_if_two_booleans_ordered(q: cudaq.qview, n: int):
    """33 triples that cancel on q[1] where (n > 0) < (n > 5): at n = 2 true below false, as
    CUDA-Q folds two booleans put in order -- signed one-bit integers -- where Python says not."""
    if (n > 0) < (n > 5):
        for i in range(33):
            rx(8.731237954862081e-12, q[1])
            rx(8.731237954862081e-12, q[1])
            rx(-1.7462475909724162e-11, q[1])


@cudaq.kernel
def a_while_beside_two_booleans_ordered(b: float):
    """A `while` on the line of rx(b), then the kernel above, called at 2."""
    q = cudaq.qvector(2)
    h(q[0])
    i = 0
    while i < 60:
        rx(0.1, q[1])
        h(q[1])
        i += 1
    triples_if_two_booleans_ordered(q, 2)
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def an_inner_count_used_again_beside_two_booleans_ordered(b: float):
    """An inner loop's count used again after a loop of 60 passes on the line of rx(b), then the
    kernel above, called at 2."""
    q = cudaq.qvector(2)
    h(q[0])
    for i in range(60):
        for j in range(2):
            rx(0.1, q[j])
            h(q[j])
    for j in range(1):
        h(q[j])
    triples_if_two_booleans_ordered(q, 2)
    rx(b, q[1])
    x.ctrl(q[0], q[1])


#: The loops above beside the called kernel that puts two booleans in order.
BESIDE_TWO_BOOLEANS_ORDERED = (
    ("a while beside two booleans in order", a_while_beside_two_booleans_ordered),
    ("an inner count beside two booleans in order",
     an_inner_count_used_again_beside_two_booleans_ordered))


def check_loops_counted_beside_what_they_carry() -> bool:
    """Loops CUDA-Q counts and leaves whole that carry a value beside their count which a pass
    changes -- an inner loop's count used again after them -- or step their count at the end of
    their body -- a `while`, up by ones and down by twos -- answered at every build, on both
    targets, at fp32 and fp64, as CUDA-Q answers them; and two of them beside a called kernel
    that puts two booleans of its parameter in order, refused by name at every build.

    Each was refused as "a loop CUDA-Q cannot count holds it": a loop was counted only where every
    value it carries went round it as it is and its step stood in its step region. One is counted
    now by what its test reads -- the count, and a bound that is no value carried -- with a step in
    either place, a value a pass changes carried on from pass to pass, and every number the count
    takes inside its type. Where the reading computes a number otherwise than CUDA-Q -- two
    booleans in order, which CUDA-Q takes as signed one-bit integers -- it reads the kernel again
    without such loops, as before: counted, they would have left the triples the called kernel
    runs at 2 uncounted, and the line held to rx(b) alone. The premises are CUDA-Q's: it hands
    over every rotation of the loops one for one, and beside the called kernel one rx at another
    number than b, after the 60 at 0.1.
    """
    twelve = [[0.7 + 0.1 * k for k in range(12)]]
    sixteen = [[0.7 + 0.1 * k for k in range(16)]]
    ok = _premises([("an inner count used again", rows_of_rx_and_h_past_an_inner_count,
                     twelve, lambda gates: _rx_on(gates, 0) == [0.1] * 99 + [0.7],
                     "CUDA-Q hands over 99 rx(0.1), then rx(theta[0]), on qubit 0"),
                    ("steps of rz and a ring", steps_of_rz_and_a_ring, sixteen,
                     lambda gates: [g[3][0] for g in gates if g[0] == "rz" and g[2] == (0,)]
                     == [0.05] * 60 + [0.7], "CUDA-Q hands over 60 rz(0.05), then rz(theta[0]), "
                     "on qubit 0"),
                    ("a while counting up", a_while_counting_up, [[0.7]],
                     lambda gates: _rx_on(gates, 0) == [0.1] * 60 + [0.7],
                     "CUDA-Q hands over 60 rx(0.1), then rx(theta[0]), on qubit 0"),
                    ("a while counting down by twos", a_while_counting_down_by_twos, [[0.7]],
                     lambda gates: _rx_on(gates, 0) == [0.1] * 60 + [0.7],
                     "CUDA-Q hands over 60 rx(0.1), then rx(theta[0]), on qubit 0")]
                   + [(label, kernel, [70000.3], lambda gates: (
                       _rx_on(gates, 1)[:60] == [0.1] * 60 and len(_rx_on(gates, 1)) == 61
                       and _rx_on(gates, 1)[60] != 70000.3),
                       "CUDA-Q hands over 60 rx(0.1), then one rx on qubit 1 at another number "
                       "than 70000.3")
                      for label, kernel in BESIDE_TWO_BOOLEANS_ORDERED])
    near = [70000.3, 98765.4321, 65537.3, 99999.4]
    for label, kernel, width in (("an inner count used again",
                                  rows_of_rx_and_h_past_an_inner_count, 12),
                                 ("steps of rz and a ring", steps_of_rz_and_a_ring, 16),
                                 ("a while counting up", a_while_counting_up, 1),
                                 ("a while counting down by twos", a_while_counting_down_by_twos,
                                  1)):
        ok &= _held_near_and_small(label, kernel,
                                   [[v - 1111.1 * k for k in range(width)] for v in near],
                                   [[0.3 * (r + 1) + 0.2 * k for k in range(width)]
                                    for r in range(4)])
    needles = ("could not be read to tell whether they meet",
               "which this counts only in a kernel where it computes no number otherwise than "
               "CUDA-Q")
    for label, kernel in BESIDE_TWO_BOOLEANS_ORDERED:
        ok &= _refused_everywhere(label, kernel, (torch.tensor(near, dtype=torch.float64),),
                                  needles, builds=6)
    return ok


#: Numbers a kernel captures, for branches on a float's truth, int() of a float and a power.
CAPTURED_HALF = [0.5]
CAPTURED_NAN = [float("nan")]
CAPTURED_MINUS = [-2.5]
CAPTURED_HUGE = [1.0e30]
CAPTURED_TWO = [2]
CAPTURED_ZERO = [0]
CAPTURED_THREE = [3]
CAPTURED_MINUS_ONE = [-1]


@cudaq.kernel
def a_branch_on_a_float_s_truth(b: float):
    """A branch on a captured float's truth."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_HALF[0]:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_no_number_s_truth(b: float):
    """A branch on a captured NaN's truth, which IEEE's unordered comparison takes."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_NAN[0]:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_int_of_a_float(b: float):
    """A branch on int() of a captured float times 4."""
    q = cudaq.qvector(2)
    h(q[0])
    k = int(CAPTURED_HALF[0] * 4.0)
    if k == 2:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_int_of_a_negative_float(b: float):
    """Branches on int() of -2.5: -2, truncated toward nothing, and not -3."""
    q = cudaq.qvector(2)
    h(q[0])
    k = int(CAPTURED_MINUS[0])
    if k == -2:
        rx(0.3, q[1])
        h(q[1])
    if k == -3:
        rx(0.4, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_an_integer_s_power(b: float):
    """A branch on a captured integer squared."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_TWO[0] ** 2 == 4:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_nothing_to_the_power_of_nothing(b: float):
    """A branch on a captured 0 to the power 0, which is 1 to CUDA-Q."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_ZERO[0] ** 0 == 1:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_power_past_64_bits(b: float):
    """A branch on 2 to the power 64, which CUDA-Q's i64 wraps to nothing."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_TWO[0] ** 64 == 0:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_a_negative_power(b: float):
    """A branch on 3 to the power -1."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_THREE[0] ** CAPTURED_MINUS_ONE[0] == 0:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_branch_on_int_of_a_float_past_64_bits(b: float):
    """A branch on int() of 1e30, which lands outside i64, where CUDA-Q leaves it undefined."""
    q = cudaq.qvector(2)
    h(q[0])
    if int(CAPTURED_HUGE[0]) == 5:
        rx(0.3, q[1])
        h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_float_s_truth_beside_two_booleans_ordered(b: float):
    """A branch on a captured float's truth on the line of rx(b), then a called kernel that puts
    two booleans of its parameter in order, called at 2."""
    q = cudaq.qvector(2)
    h(q[0])
    if CAPTURED_HALF[0]:
        rx(0.3, q[1])
        h(q[1])
    triples_if_two_booleans_ordered(q, 2)
    rx(b, q[1])
    x.ctrl(q[0], q[1])


def check_branches_on_a_truth_an_int_and_a_power() -> bool:
    """Branches on what a kernel captured, tested by a float's truth -- a half's, and a NaN's,
    which IEEE's unordered comparison takes -- by int() of a float -- 0.5 times 4, and -2.5,
    truncated toward nothing -- and by a power of an integer -- 2 squared, 0 to the power 0.
    Answered at every build, on both targets, at fp32 and fp64, as CUDA-Q answers them. A power
    past i64, a negative power and int() of a float past i64 refused by name at every build, in
    words that name what is not evaluated; and a float's truth beside a called kernel that puts
    two booleans of its parameter in order, refused at every build.

    The reading had no float's truth (arith.cmpf une), no int() of a float (cc.cast signed) and
    no integer power (math.ipowi), and refused each as "a branch on what is not known before the
    kernel runs", though a captured value is known before the kernel runs. It reads them now as
    CUDA-Q computes them: IEEE's comparisons exactly, and a cast or a power only where it lands
    inside its type; one that does not is refused as such. Where the reading computes a number
    otherwise than CUDA-Q -- two booleans in order -- it reads the kernel again without them. The
    premises are CUDA-Q's: the rx it hands over on qubit 1, which say which way it decided.
    """
    near = [70000.3, 98765.4321, 65537.3, 0.7]
    small = [0.7, 1.3, -2.1, 2.9]
    answered = (("a half's truth", a_branch_on_a_float_s_truth, [0.3]),
                ("a NaN's truth", a_branch_on_no_number_s_truth, [0.3]),
                ("int() of 0.5 times 4", a_branch_on_int_of_a_float, [0.3]),
                ("int() of -2.5", a_branch_on_int_of_a_negative_float, [0.3]),
                ("2 squared", a_branch_on_an_integer_s_power, [0.3]),
                ("0 to the power 0", a_branch_on_nothing_to_the_power_of_nothing, [0.3]))
    refused = (("2 to the power 64", a_branch_on_a_power_past_64_bits,
                "an integer power past i64, which CUDA-Q wraps"),
               ("3 to the power -1", a_branch_on_a_negative_power,
                "an integer power to the negative exponent -1"),
               ("int() of 1e30", a_branch_on_int_of_a_float_past_64_bits,
                "int() of 1e+30, which does not land inside i64"),
               ("a half's truth beside two booleans in order",
                a_float_s_truth_beside_two_booleans_ordered,
                "which this reads only in a kernel where it computes no number otherwise than "
                "CUDA-Q"))
    ok = _premises([(label, kernel, [0.7], lambda gates, taken=taken: (
        _rx_on(gates, 1) == taken + [0.7]), "CUDA-Q hands over "
        + "".join(f"rx({angle}), " for angle in taken) + "rx(b) on qubit 1")
                    for label, kernel, taken in answered])
    for label, kernel, _ in answered:
        ok &= _held_near_and_small(label, kernel, near, small)
    for label, kernel, words in refused:
        ok &= _refused_everywhere(label, kernel, (torch.tensor(near, dtype=torch.float64),),
                                  ("could not be read to tell whether they meet",
                                   "a branch on what this does not evaluate holds it", words),
                                  builds=6)
    return ok


#: Pauli words a kernel captures, as Python's strings.
CAPTURED_WORDS = ["XY", "ZZ"]


@cudaq.kernel
def exp_pauli_by_each_captured_word(b: float):
    """exp_pauli by each of a captured list of words, then rx(0.2), an
    h, and rx at b on the qubit of the first word's Y."""
    q = cudaq.qvector(2)
    h(q[0])
    for w in CAPTURED_WORDS:
        exp_pauli(0.3, q, w)
    rx(0.2, q[1])
    h(q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def captured_words_beside_two_booleans_ordered(b: float):
    """The same, with a called kernel that puts two booleans of its parameter in order, called at
    2, before rx at b."""
    q = cudaq.qvector(2)
    h(q[0])
    for w in CAPTURED_WORDS:
        exp_pauli(0.3, q, w)
    rx(0.2, q[1])
    h(q[1])
    triples_if_two_booleans_ordered(q, 2)
    rx(b, q[1])
    x.ctrl(q[0], q[1])


def check_exp_pauli_by_captured_words() -> bool:
    """exp_pauli by each word of a list the kernel captured, beside rx at an argument on the
    qubit of a word's Y: answered at every build, on both targets, at fp32 and fp64, as CUDA-Q
    answers it; beside a called kernel that puts two booleans of its parameter in order, refused
    by name at every build.

    The reading took a word from a list for one it does not read, and refused the kernel as one
    whose rotations of 'rx' stand "on every qubit -- one is picked from a register by what is not
    read", where no qubit is picked: the word is what was not read. It reads a captured word now,
    as CUDA-Q binds it at the call; where it computes a number otherwise than CUDA-Q, it reads the
    kernel again without such words, and says which. The premises are CUDA-Q's: it hands over the
    quarter turns about X for the first word's Y, then rx(0.2) and rx(b), on qubit 1.
    """
    quarter = 0.5 * math.pi
    ok = _premises([("a captured list of words", exp_pauli_by_each_captured_word, [0.7],
                     lambda gates: _rx_on(gates, 1) == [quarter, -quarter, 0.2, 0.7],
                     "CUDA-Q hands over rx(pi/2), rx(-pi/2), rx(0.2), rx(b) on qubit 1")])
    ok &= _held_near_and_small("a captured list of words", exp_pauli_by_each_captured_word,
                               [70000.3, 98765.4321, 65537.3, 0.7], [0.7, 1.3, -2.1, 2.9])
    ok &= _refused_everywhere("captured words beside two booleans in order",
                              captured_words_beside_two_booleans_ordered,
                              (torch.tensor([70000.3, 98765.4321, 65537.3, 0.7],
                                            dtype=torch.float64),),
                              ("could not be read to tell whether they meet",
                               "an exp_pauli's Pauli word, from a list or a call, which this "
                               "reads only in a kernel where it computes no number otherwise "
                               "than CUDA-Q"), builds=6)
    return ok


def _ry_on(gates, qubit: int) -> list:
    """The angles of the uncontrolled ry handed over on ``qubit``, in order."""
    return [params[0] for name, controls, targets, params in gates
            if name == "ry" and not controls and targets == (qubit,)]


@cudaq.kernel
def a_column_a_long_loop_picks(theta: list[float]):
    """ry(pi/4), h, ry at theta[2i + j] and h on each of two qubits, 100 times: a loop CUDA-Q
    leaves whole, the column of whose argument moves with its count."""
    q = cudaq.qvector(2)
    for i in range(100):
        for j in range(2):
            ry(np.pi / 4, q[j])
            h(q[j])
            ry(theta[2 * i + j], q[j])
            h(q[j])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def a_column_a_while_picks(theta: list[float]):
    """ry(0.25), h, ry at theta[2i + 1] and h, 60 times, by a `while`."""
    q = cudaq.qvector(2)
    i = 0
    while i < 60:
        ry(0.25, q[0])
        h(q[0])
        ry(theta[2 * i + 1], q[0])
        h(q[0])
        i += 1
    x.ctrl(q[0], q[1])


@cudaq.kernel
def columns_of_a_long_loop(q: cudaq.qview, theta: list[float]):
    for i in range(60):
        ry(0.25, q[0])
        h(q[0])
        ry(theta[i], q[0])
        h(q[0])


@cudaq.kernel
def a_column_a_long_loop_picks_undone(theta: list[float]):
    """The loop above, in a called kernel undone by cudaq.adjoint: its passes in reverse."""
    q = cudaq.qvector(2)
    h(q[0])
    cudaq.adjoint(columns_of_a_long_loop, q, theta)
    x.ctrl(q[0], q[1])


def check_loops_read_once_for_all_their_passes() -> bool:
    """Loops CUDA-Q leaves whole on the line of rotations at arguments' angles, the column of
    which their count picks -- theta[2i + j] in a `for` 100 times, theta[2i + 1] in a `while` 60
    times, theta[i] in a called kernel undone by cudaq.adjoint -- answered at every build, on both
    targets, at fp32 and fp64, as CUDA-Q answers them, with the kernel read once on each first
    call.

    Each rotation CUDA-Q hands over is held to the one written at its place, in order, column
    included, and the reading gave a column a count picks as none: the kernel was read a second
    time, pass by pass, on every first call of such a loop. A column a count picks is read now as
    a function of the count, and each pass's taken from it, in the order CUDA-Q runs them -- in
    reverse where the call is undone. The premises are CUDA-Q's: it hands over every rotation one
    for one, at the columns in that order.
    """
    near = [[70000.3 + 101.7 * k + 1234.5 * r for k in range(200)] for r in range(4)]
    small = [[0.01 * k + 0.3 * r for k in range(200)] for r in range(4)]
    row = small[0]
    ok = _premises([("theta[2i + j] in a for", a_column_a_long_loop_picks, [row],
                     lambda gates: _ry_on(gates, 0) == [
                         v for k in range(100) for v in (np.pi / 4, row[2 * k])],
                     "CUDA-Q hands over ry(pi/4) and ry(theta[2i]) on qubit 0, in turn"),
                    ("theta[2i + 1] in a while", a_column_a_while_picks, [row],
                     lambda gates: _ry_on(gates, 0) == [
                         v for k in range(60) for v in (0.25, row[2 * k + 1])],
                     "CUDA-Q hands over ry(0.25) and ry(theta[2i + 1]) on qubit 0, in turn"),
                    ("theta[i] undone", a_column_a_long_loop_picks_undone, [row],
                     lambda gates: _ry_on(gates, 0) == [
                         v for k in reversed(range(60)) for v in (-row[k], -0.25)],
                     "CUDA-Q hands over ry(-theta[i]) and ry(-0.25) on qubit 0, i from 59 down")])
    for label, kernel in (("theta[2i + j] in a for", a_column_a_long_loop_picks),
                          ("theta[2i + 1] in a while", a_column_a_while_picks),
                          ("theta[i] undone", a_column_a_long_loop_picks_undone)):
        ok &= _held_near_and_small(label, kernel, near, small)
    ir = cuqml._torch._ir
    real, reads = ir.written, [0]

    def counting(*args, **kwargs):
        reads[0] += 1
        return real(*args, **kwargs)

    try:
        ir.written = counting
        for label, kernel in (("theta[2i + j] in a for", a_column_a_long_loop_picks),
                              ("theta[i] undone", a_column_a_long_loop_picks_undone)):
            reads[0] = 0
            for _ in range(3):
                cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), H2,
                                    torch.tensor(small, dtype=torch.float32).cuda())
            ok &= _report(f"{label}: read once", reads[0] == 3,
                          f"3 first calls: {reads[0]} readings of what the kernel writes")
    finally:
        ir.written = real
        cudaq.set_target("cuqml")
    return ok


#: A number and an array captured from Python in single precision: two kernels below take
#: an angle from each as it is, two compute one from each.
TURN32 = np.float32(70000.3)
TURNS32 = np.array([0.3, 70000.3], dtype=np.float32)


@cudaq.kernel
def narrows_a_float(a: float, b: float):
    """A ``float`` argument rounded to single precision at its gate."""
    q = cudaq.qvector(2)
    h(q[0])
    ry(a, q[0])
    rz(np.float32(b), q[0])
    x.ctrl(q[0], q[1])
    ry(a, q[1])


@cudaq.kernel
def narrows_a_sum(a: float, b: float):
    """An angle computed from an argument, then rounded to single precision."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float32(2.0 * b + 0.25), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_then_computes(a: float, b: float):
    """An argument rounded to single precision, made float64 again and computed with."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float64(np.float32(b)) - a, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def multiplies_in_single(a: float, b: float):
    """Two arguments rounded to single precision and multiplied there, as CUDA-Q does."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float32(b) * np.float32(a), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def adds_in_single(a: float, b: float):
    """An argument rounded to single precision, and a constant added there."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float32(b) + np.float32(0.1), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def roots_in_single(a: float, b: float):
    """The square root, in single precision, of an argument rounded to it."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.sqrt(np.float32(b)), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_a_constant(a: float, b: float):
    """Constants rounded to single precision, alone and times an argument: CUDA-Q rounds
    both as it compiles the kernel."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float32(0.1), q[1])
    rz(np.float32(1.7) * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_a_counted_constant(theta: list[float]):
    """A constant only once the kernel is unrolled -- of the counter of a loop an argument's
    length bounds -- rounded to single precision."""
    q = cudaq.qvector(2)
    for i in range(len(theta)):
        rx(np.float32(0.1 * i + 0.1) * theta[i], q[i])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def rounds_where_called(q: cudaq.qubit, a: float):
    """What ``narrows_in_a_call`` calls: its argument rounded to single precision."""
    rx(np.float32(a), q)


@cudaq.kernel
def narrows_in_a_call(a: float, b: float):
    """An argument rounded to single precision in a kernel this one calls."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rounds_where_called(q[1], b)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_by_a_captured_single(a: float, b: float):
    """An angle that is a np.float32 the kernel captured from Python."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(TURN32, q[1])
    rz(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def turns_by_an_element_of_singles(a: float, b: float):
    """An angle that is an element of a NumPy array of singles the kernel captured."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(TURNS32[1], q[1])
    rz(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def scales_by_a_captured_single(a: float, b: float):
    """An angle computed from a np.float32 the kernel captured from Python."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(SCALE32 * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def scales_by_an_element_of_singles(a: float, b: float):
    """An angle computed from an element of a NumPy array of singles it captured."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(TURNS32[0] * b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_after_one_it_meets(a: float, b: float):
    """A rotation at an argument, then one at another rounded to single precision, that
    meet: CUDA-Q hands them over as one, at the sum of the two angles as the kernel has
    them."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    rx(np.float32(b), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_before_one_it_meets(a: float, b: float):
    """``narrows_after_one_it_meets`` with the rounded one first."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(np.float32(b), q[1])
    rx(a, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_once_turns_thrice(a: float, b: float):
    """An argument rounded to single precision once, at three rotations that meet."""
    q = cudaq.qvector(2)
    c = np.float32(b)
    ry(a, q[0])
    for i in range(3):
        rx(c, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_an_exp_pauli(a: float, b: float):
    """An exp_pauli at an argument rounded to single precision: CUDA-Q hands it over as rz
    at minus twice that, between the gates of its word."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    exp_pauli(np.float32(b), q, "XY")


@cudaq.kernel
def narrows_a_cosine(a: float, b: float):
    """A cosine CUDA-Q computes in single precision -- the C library's cosf -- of an
    argument rounded to it."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.cos(np.float32(b)), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_a_sine(a: float, b: float):
    """A sine of an argument, in float64, rounded to single precision."""
    q = cudaq.qvector(2)
    ry(a, q[0])
    rx(np.float32(np.sin(b)), q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_an_input(theta: list[float]):
    """A layer whose input, theta[0], is rounded to single precision
    at its gate, beside its weight, theta[1]."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(np.float32(theta[0]), q[1])
    x.ctrl(q[0], q[1])
    ry(theta[1], q[0])


@cudaq.kernel
def narrows_twin(theta: list[float]):
    """``narrows`` with its np.float32 left out, its twin: at theta[1] rounded to single
    precision, the circuit ``narrows`` is at theta[1]."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_after_one_it_meets_twin(a: float, b: float):
    """``narrows_after_one_it_meets`` with its np.float32 left out."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(a, q[1])
    rx(b, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_before_one_it_meets_twin(a: float, b: float):
    """``narrows_before_one_it_meets`` with its np.float32 left out."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(b, q[1])
    rx(a, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def narrows_an_input_twin(theta: list[float]):
    """``narrows_an_input`` with its np.float32 left out."""
    q = cudaq.qvector(2)
    h(q[0])
    rx(theta[0], q[1])
    x.ctrl(q[0], q[1])
    ry(theta[1], q[0])


#: Rows of both signs at ordinary sizes, which every precision holds, and of 7e4 to 1e5,
#: where a single-precision step is 2**-7 and a rounding moves an angle by up to 3.9e-3.
NEAR = (torch.tensor([0.7, 0.4, 2.9, -3.0], dtype=torch.float64),
        torch.tensor([1.3, 5.1, -1.1, 6.3], dtype=torch.float64))
FAR = (torch.tensor([0.7, 1.1, 2.9, -0.4], dtype=torch.float64),
       torch.tensor([70000.3, 81234.5678, -98765.4321, 99999.4], dtype=torch.float64))


def _single(v: float) -> float:
    """``v`` rounded to single precision, as np.float32 rounds it."""
    return float(np.float32(v))


def _rounded_premise(label, kernel, row: list, gate: str, qubit: int, rounded: float,
                     unrounded: float) -> bool:
    """The premise of a kernel that rounds: CUDA-Q hands over ``gate`` on ``qubit`` at
    ``row`` at ``rounded``, the angle with the kernel's rounding made, float for float --
    and that is not ``unrounded``, the angle without it. Asked at fp64."""
    try:
        cudaq.set_target("cuqml", option="fp64")
        seen = [params[0] for name, _, params in _gates_on(kernel, row, qubit)
                if name == gate]
    finally:
        cudaq.set_target("cuqml")
    return _report(f"{label}: premise", seen == [rounded] and rounded != unrounded,
                   f"CUDA-Q hands over {gate} on qubit {qubit} at {seen}: {rounded!r}, the "
                   f"rounded angle, not {unrounded!r}")


def _derivative_at_the_rounding(label, kernel, twin, columns, rounded) -> bool:
    """The gradient of ``kernel`` at fp64, on both targets under both diff_methods, every
    argument's at every row of ``columns``, against CUDA-Q's ParameterShift on qpp-cpu of
    ``twin`` -- the kernel with its np.float32 left out -- at ``rounded``, the same rows with
    what the kernel rounds rounded to single precision: inside fp64's bar. Where every
    argument is one rotation's angle once, that is the derivative at the rounded angle, which
    is what the rounding passed as the identity gives. A refusal is a failure, in the
    refusal's words. Leaves cuqml selected."""
    widths = [column.shape[1] if column.dim() == 2 else 1 for column in columns]
    flats = [[v for part in row for v in (part if isinstance(part, list) else [part])]
             for row in zip(*(column.tolist() for column in rounded))]

    def objective(flat):
        parts, at = [], 0
        for column, n in zip(columns, widths):
            parts.append(flat[at:at + n] if column.dim() == 2 else flat[at])
            at += n
        return cudaq.observe(twin, H2, *parts).expectation()

    ok = True
    try:
        cudaq.set_target("qpp-cpu")
        want = torch.tensor([cudaq.gradients.ParameterShift().compute(
            flat, objective, objective(flat)) for flat in flats], dtype=torch.float64)
        for target, method in itertools.product(("cuqml", "cuqml-tensornet"),
                                                ("adjoint", "parameter-shift")):
            name = f"{label}: gradient as its twin's, {target}, {method}, fp64"
            cudaq.set_target(target, option="fp64")
            leaves = [column.cuda().requires_grad_() for column in columns]
            try:
                cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), H2, *leaves,
                                    diff_method=method).sum().backward()
            except Exception as e:  # noqa: BLE001
                ok &= _report(name, False, " ".join(str(e).split())[:130])
                continue
            mine = torch.cat([leaf.grad.double().cpu().reshape(len(flats), -1)
                              for leaf in leaves], dim=1)
            d = (mine - want).abs().max().item()
            ok &= _report(name, d < 1e-10, f"max |cuqml - ParameterShift of the twin at the "
                          f"argument rounded| = {d:.1e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_rounded_where_cudaq_rounds() -> bool:
    """A kernel that rounds an angle to single precision -- np.float32 of an argument, of
    a list element, of a computed angle, of a constant; arithmetic CUDA-Q then runs in
    single precision; the rounded value made float64 again and computed with; one beside
    rotations CUDA-Q hands over as one, or in an exp_pauli -- answered as CUDA-Q answers it:
    at every build, on both targets, every amplitude and the value, at fp32 and fp64,
    inside each one's bar; and at fp64 its angles built equal to the ones CUDA-Q hands
    over, float for float.

    The lift read the rounding as nothing, so at fp64 the gate took the angle unrounded:
    off by up to 7.6e-7 at these ordinary rows and 6.7e-3 near 1e5, while the angle was
    within one part in a million of the one captured, which is all the lift's own check
    asked of it. Single-precision arithmetic was read as float64's, and rotations that meet
    or an exp_pauli at a rounded angle were refused at fp64. Each is rounded now where
    CUDA-Q rounds. The premises are CUDA-Q's: at a row near 1e5 it hands over each angle
    rounded, float for float, and another number than the angle unrounded.

    Rows near 1e5 are held at fp64, and at fp32 too where each argument reaches the angle
    rounded first and the angle handed over is a single-precision number: an fp32 call is
    handed its arguments so rounded, and computes the same angle. Not where float64
    arithmetic comes before the rounding or after it, which single precision does not hold
    to fp32's bar there. The gradient is held where every argument is one rotation's angle,
    once -- where CUDA-Q's ParameterShift is the derivative at all -- under both
    diff_methods. Against the kernel's own ParameterShift, inside TOL at ordinary rows, as
    ``check_moved_not_computed`` holds it: that ParameterShift rounds its own shifted
    angles, f32(t + pi/2) where the derivative at the rounded angle shifts f32(t), and near
    1e5 a rounding moves an angle by up to 3.9e-3. And, where the angle rounded is an
    argument itself, at fp64 to fp64's bar at ordinary rows and near 1e5, against CUDA-Q's
    ParameterShift of the kernel's twin -- its np.float32 left out -- at the argument
    rounded: the derivative at the rounded angle, which is what the rounding passed as the
    identity gives. The twin's premise is CUDA-Q's: at the argument rounded, it is handed
    the rounded angle the kernel is handed. A constant rounded is folded by CUDA-Q's own
    passes, as it compiles the kernel or as cuqml unrolls it, and those rows held before;
    the rest did not.
    """
    a, b = NEAR
    fa, fb = FAR
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    p, t = 70000.3, 0.7  # the premises' row
    single = _single(p)
    cases = (
        ("an argument rounded", narrows_a_float, [t, p], "rz", 0, single, p, both, False),
        ("a list element rounded", narrows, [[t, p]], "rx", 1, single, p, both, True),
        ("a sum rounded", narrows_a_sum, [t, p], "rx", 1, _single(2.0 * p + 0.25),
         2.0 * p + 0.25, both[1:], False),
        ("rounded, then computed with", narrows_then_computes, [t, p], "rx", 1,
         single - t, p - t, both[1:], False),
        ("a product in single precision", multiplies_in_single, [t, p], "rx", 1,
         float(np.float32(p) * np.float32(t)), p * t, both, False),
        ("a sum in single precision", adds_in_single, [t, p], "rx", 1,
         float(np.float32(p) + np.float32(0.1)), p + 0.1, both, True),
        ("a root in single precision", roots_in_single, [t, p], "rx", 1,
         float(np.sqrt(np.float32(p))), math.sqrt(p), both, False),
        ("rounded beside one it meets, after", narrows_after_one_it_meets, [t, p], "rx", 1,
         single + t, p + t, both[1:], True),
        ("rounded beside one it meets, before", narrows_before_one_it_meets, [t, p], "rx",
         1, t + single, t + p, both[1:], True),
        ("rounded once, three that meet", narrows_once_turns_thrice, [t, p], "rx", 1,
         single + single + single, 3.0 * p, both[1:], False),
        ("an exp_pauli rounded", narrows_an_exp_pauli, [t, p], "rz", 1, -2.0 * single,
         -2.0 * p, both, False))
    ok = True
    for label, kernel, row, gate, qubit, rounded, unrounded, far, shifted in cases:
        ok &= _rounded_premise(label, kernel, row, gate, qubit, rounded, unrounded)
        near, large = NEAR, FAR
        if isinstance(row[0], list):
            near, large = (torch.stack(NEAR, dim=1),), (torch.stack(FAR, dim=1),)
        elif kernel is roots_in_single:  # a root of a positive number
            near, large = (a, b.abs()), (fa, fb.abs())
        ok &= _held_to_cudaq(label, kernel, near, both)
        ok &= _held_to_cudaq(f"{label}, near 1e5", kernel, large, far)
        ok &= _built_as_handed(label, kernel, near)
        ok &= _built_as_handed(f"{label}, near 1e5", kernel, large)
        if shifted:
            ok &= _on_targets(f"{label}: gradient", kernel, H2,
                              [column.reshape(len(column), -1) for column in near],
                              precisions=("fp32", "fp64"),
                              rule=cudaq.gradients.ParameterShift)
    # The derivative at the rounded angle, where the angle rounded is an argument itself:
    # CUDA-Q's ParameterShift of the kernel's twin, its np.float32 left out, at the argument
    # rounded -- each the second argument here.
    for label, kernel, twin, row, rounded, unrounded in (
            ("a list element rounded", narrows, narrows_twin, [[t, single]], single, p),
            ("rounded beside one it meets, after", narrows_after_one_it_meets,
             narrows_after_one_it_meets_twin, [t, single], single + t, p + t),
            ("rounded beside one it meets, before", narrows_before_one_it_meets,
             narrows_before_one_it_meets_twin, [t, single], t + single, t + p)):
        ok &= _rounded_premise(f"{label}, its twin", twin, row, "rx", 1, rounded, unrounded)
        for rows, (first, second) in (("", NEAR), (", near 1e5", FAR)):
            columns = (first, second)
            singles = (first, torch.tensor([_single(v) for v in second.tolist()],
                                           dtype=torch.float64))
            if isinstance(row[0], list):
                columns, singles = ((torch.stack(columns, dim=1),),
                                    (torch.stack(singles, dim=1),))
            ok &= _derivative_at_the_rounding(label + rows, kernel, twin, columns, singles)
    # Constants, rounded as CUDA-Q compiles the kernel or as cuqml unrolls it.
    ok &= _rounded_premise("constants rounded", narrows_a_constant, [t, 1.3], "rz", 1,
                           float(np.float32(1.7)) * 1.3, 1.7 * 1.3)
    ok &= _rounded_premise("a counted constant rounded", narrows_a_counted_constant,
                           [[t, 1.3]], "rx", 1, float(np.float32(0.2)) * 1.3, 0.2 * 1.3)
    for label, kernel, columns in (("constants rounded", narrows_a_constant, NEAR),
                                   ("a counted constant rounded", narrows_a_counted_constant,
                                    (torch.stack(NEAR, dim=1),))):
        ok &= _held_to_cudaq(label, kernel, columns, both)
        ok &= _built_as_handed(label, kernel, columns)
    return ok


def _refused_at(label, kernel, columns, needles, at) -> bool:
    """``kernel`` at ``BUILDS`` fresh builds on both targets at each precision of ``at``:
    refused at every one, in cuqml's words, naming the kernel and every one of
    ``needles``. Leaves cuqml selected."""
    ok = True
    try:
        for target, precision in itertools.product(("cuqml", "cuqml-tensornet"), at):
            cudaq.set_target(target, option=precision)
            dtype = torch.float64 if precision == "fp64" else torch.float32
            args = [column.to(dtype).cuda() for column in columns]
            said = []
            for _ in range(BUILDS):
                try:
                    cuqml.observe_batch(cudaq.kernel(kernel.kernelFunction), H2, *args)
                    said.append("was accepted")
                except Exception as e:  # noqa: BLE001
                    said.append(f"{type(e).__name__}: " + " ".join(str(e).split()))
            other = [msg for msg in said if not (msg.startswith("ValueError: cuqml:")
                                                 and f"'{kernel.name}'" in msg
                                                 and all(n in msg for n in needles))]
            ok &= _report(f"{label}: refused, {target}" + ", fp64" * (precision == "fp64"),
                          not other, f"{BUILDS - len(other)} of {BUILDS} builds; "
                          f"{(other or said)[0][:70]}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_rounded_where_cuqml_refuses() -> bool:
    """A kernel that rounds an angle to single precision where cuqml cannot round it as
    CUDA-Q does, refused by name at every build, on both targets.

    At fp64, a rounding of what torch computes otherwise than the C library CUDA-Q's
    kernel calls: a cosine computed in single precision, cosf's, which at the premise's
    rows is not the float64 cosine rounded; a sine computed in float64 and rounded, which
    can carry torch's last bit into a whole step. At fp32 each is answered, every amplitude
    and the value inside TOL, at every build. At every precision, as before: an angle
    rounded in a kernel this one calls, or computed from a np.float32, or an element of an
    array of them, the kernel captured from Python. The premises are CUDA-Q's: it answers
    every row, each angle handed over rounded; and a captured single taken as an angle,
    with nothing computed from it, is answered at every build.
    """
    both = (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-10))
    near = (NEAR[0], torch.tensor([0.85, 0.8755, 1.0375, 1.069], dtype=torch.float64))
    ok = True
    try:
        cudaq.set_target("cuqml", option="fp64")
        seen = [params[0] for b in near[1].tolist()
                for name, _, params in _gates_on(narrows_a_cosine, [0.7, b], 1) if name == "rx"]
        rounded = [_single(math.cos(_single(b))) for b in near[1].tolist()]
        apart = sum(x != y for x, y in zip(seen, rounded))
        ok &= _report("a cosine in single precision: premise",
                      apart == len(rounded) and seen == [_single(x) for x in seen],
                      f"CUDA-Q hands over rx at {seen}, single-precision numbers, and at "
                      f"{apart} of {len(rounded)} rows not the float64 cosine rounded, "
                      f"{rounded}")
        cudaq.set_target("qpp-cpu")
        for label, kernel, columns in (("a cosine in single precision", narrows_a_cosine, near),
                                       ("a sine rounded", narrows_a_sine, NEAR),
                                       ("rounded in a call", narrows_in_a_call, FAR),
                                       ("a captured single, scaled", scales_by_a_captured_single,
                                        NEAR),
                                       ("an element of singles, scaled",
                                        scales_by_an_element_of_singles, NEAR)):
            rows = list(zip(*(column.tolist() for column in columns)))
            values = [cudaq.observe(kernel, H2, *row).expectation() for row in rows]
            ok &= _report(f"{label}: premise", all(map(math.isfinite, values)),
                          "cudaq.observe answers every row: "
                          + ", ".join(f"{value:.4f}" for value in values))
    finally:
        cudaq.set_target("cuqml")
    ok &= _rounded_premise("rounded in a call", narrows_in_a_call, [0.7, 70000.3], "rx", 1,
                           _single(70000.3), 70000.3)
    ok &= _rounded_premise("a captured single, scaled", scales_by_a_captured_single,
                           [0.7, 1.3], "rx", 1, float(SCALE32) * 1.3, 0.3 * 1.3)
    rounding = ("rounds to single precision a value computed through",)
    ok &= _refused_at("a cosine in single precision", narrows_a_cosine, near,
                      rounding + ("'math.cos'",), ("fp64",))
    ok &= _refused_at("a sine rounded", narrows_a_sine, NEAR, rounding + ("'math.sin'",),
                      ("fp64",))
    ok &= _held_to_cudaq("a cosine in single precision", narrows_a_cosine, near, both[:1])
    ok &= _held_to_cudaq("a sine rounded", narrows_a_sine, NEAR, both[:1])
    captured = ("captured from Python", "np.float32")
    ok &= _refused_at("rounded in a call", narrows_in_a_call, FAR, ("calls another kernel",),
                      ("fp32", "fp64"))
    ok &= _refused_at("a captured single, scaled", scales_by_a_captured_single, NEAR,
                      captured, ("fp32", "fp64"))
    ok &= _refused_at("an element of singles, scaled", scales_by_an_element_of_singles, NEAR,
                      captured, ("fp32", "fp64"))
    for label, kernel, gate_angle in (("a captured single", turns_by_a_captured_single,
                                       float(TURN32)),
                                      ("an element of singles", turns_by_an_element_of_singles,
                                       float(TURNS32[1]))):
        ok &= _rounded_premise(label, kernel, [0.7, 1.3], "rx", 1, gate_angle, 70000.3)
        ok &= _held_to_cudaq(label, kernel, NEAR, both)
        ok &= _built_as_handed(label, kernel, NEAR)
    return ok


def check_a_layer_that_rounds_its_input() -> bool:
    """A TorchLayer whose kernel rounds its input to single precision at its gate --
    ``narrows_an_input`` -- at every build, on both targets, at fp32 and fp64: forward, every
    value and every amplitude, inside each precision's bar, at ordinary rows and near 1e5;
    backward under both diff_methods, against CUDA-Q's ParameterShift of the kernel and, at
    fp64, of its twin.

    The layer's values were off by up to 1.8e-3 at fp64 near 1e5: the input reached its
    gate unrounded. The weight's gradient is held to each precision's bar at every row:
    ParameterShift moves the weight, which the kernel does not round, a quarter turn each
    way and reads the input as the kernel rounds it, so it is the same object as the
    derivative cuqml takes. The input's is held two ways. Against the kernel's own
    ParameterShift, inside TOL at ordinary rows alone, as ``check_moved_not_computed`` holds
    a rounded argument's: that ParameterShift rounds its shifted angles too, and near 1e5
    a rounding moves an angle by up to 3.9e-3. And at fp64, at every row, to fp64's bar,
    against CUDA-Q's ParameterShift of the kernel's twin -- its np.float32 left out -- at
    the input rounded, which is the derivative at the rounded angle the layer takes. The
    premises are CUDA-Q's: it hands the input over rounded, and hands the twin, at the
    input rounded, that angle.
    """
    inputs = torch.cat([NEAR[1], FAR[1]]).reshape(-1, 1)
    weight = 0.4
    near = len(NEAR[1])
    basis = ["00", "10", "01", "11"]
    ok = _rounded_premise("a layer's input rounded", narrows_an_input, [[70000.3, weight]],
                          "rx", 1, _single(70000.3), 70000.3)
    ok &= _rounded_premise("a layer's input rounded, its twin", narrows_an_input_twin,
                           [[_single(70000.3), weight]], "rx", 1, _single(70000.3), 70000.3)
    rows = [[x, weight] for x in inputs[:, 0].tolist()]
    try:
        cudaq.set_target("qpp-cpu")
        values = torch.tensor([cudaq.observe(narrows_an_input, H2, row).expectation()
                               for row in rows], dtype=torch.float64)
        states = torch.from_numpy(np.stack([np.array(cudaq.get_state(narrows_an_input, row),
                                                     dtype=complex) for row in rows]))

        def objective(row, kernel=narrows_an_input):
            return cudaq.observe(kernel, H2, row).expectation()

        def twins(row):
            return objective(row, narrows_an_input_twin)

        shifted = torch.tensor([cudaq.gradients.ParameterShift().compute(
            row, objective, objective(row)) for row in rows], dtype=torch.float64)
        twin = torch.tensor([cudaq.gradients.ParameterShift().compute(
            [_single(x), w], twins, twins([_single(x), w])) for x, w in rows],
            dtype=torch.float64)
        for target, (precision, dtype, bar) in itertools.product(
                ("cuqml", "cuqml-tensornet"), (("fp32", torch.float32, TOL),
                                               ("fp64", torch.float64, 1e-10))):
            cudaq.set_target(target, option=precision)
            name = f"a layer's input rounded, {target}" + ", fp64" * (precision == "fp64")
            x = inputs.to(dtype).cuda()
            worst, said = 0.0, []
            for _ in range(BUILDS):
                fresh = cudaq.kernel(narrows_an_input.kernelFunction)
                try:
                    layer = cuqml.TorchLayer(fresh, (1,), [H2]).cuda().to(dtype)
                    amps = cuqml.TorchLayer(fresh, (1,), amplitudes=basis).cuda().to(dtype)
                    with torch.no_grad():
                        layer.weights.fill_(weight)
                        amps.weights.fill_(weight)
                        got = layer(x)[:, 0].double().cpu()
                        flat = amps(x).double().cpu()
                    state = torch.complex(flat[:, 0::2], flat[:, 1::2])
                    worst = max(worst, (got - values).abs().max().item(),
                                (state - states).abs().max().item())
                except Exception as e:  # noqa: BLE001
                    said.append(" ".join(str(e).split())[:110])
            ok &= _report(f"{name}: forward", worst < bar and not said,
                          f"{BUILDS - len(said)} of {BUILDS} builds answered; max |cuqml - "
                          f"CUDA-Q|, value and amplitudes, = {worst:.1e}"
                          + "".join(f"; {words}" for words in said[:1]))
            for method in ("adjoint", "parameter-shift"):
                layer = cuqml.TorchLayer(cudaq.kernel(narrows_an_input.kernelFunction), (1,),
                                         [H2], diff_method=method).cuda().to(dtype)
                with torch.no_grad():
                    layer.weights.fill_(weight)
                leaf = x.clone().requires_grad_()
                layer(leaf).sum().backward()
                dx = (leaf.grad[:near, 0].double().cpu() - shifted[:near, 0]).abs().max().item()
                dw = abs(layer.weights.grad.double().sum().item() - shifted[:, 1].sum().item())
                ok &= _report(f"{name}: backward, {method}", dx < TOL and dw < bar,
                              f"|input's gradient - ParameterShift| = {dx:.1e} at ordinary "
                              f"rows, |weight's - ParameterShift| = {dw:.1e} at every row")
                if precision == "fp64":
                    d = (leaf.grad[:, 0].double().cpu() - twin[:, 0]).abs().max().item()
                    ok &= _report(f"{name}: backward, {method}, as its twin's", d < bar,
                                  f"|input's gradient - ParameterShift of the twin at the "
                                  f"input rounded| = {d:.1e} at every row")
    finally:
        cudaq.set_target("cuqml")
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    cudaq.set_target("cuqml")
    checks = [check_qaoa, check_arithmetic, check_state, check_sample, check_layer,
              check_generic_path_untouched, check_refusals, check_angle_held_by_a_matrix,
              check_shift_beside_a_held_angle, check_value_dependence,
              check_arithmetic_the_probes_cannot_see, check_captured_values,
              check_moved_not_computed, check_held_angle_that_holds_still,
              check_state_from_an_argument, check_computed_beside_controls,
              check_constant_under_controls, check_long_loops,
              check_long_loops_beside_and_nested, check_wide_layer,
              check_long_loop_surfaces, check_loops_left_whole, check_long_loop_edges,
              check_carried_round_a_loop, check_loops_past_a_thousand,
              check_refused_under_a_carried_sum,
              check_gated_on_where_the_lift_reads_on,
              check_overlap, check_undone_forms,
              check_undone_sampled, check_undone_layer, check_calls_untouched,
              check_undone_refusals, check_probes_that_hold_still,
              check_sums_that_hold_still, check_undone_kernel_rebound,
              check_a_sum_that_is_an_argument_negated,
              check_measurements_in_called_kernels, check_gated_on_after_a_measurement,
              check_a_sum_that_is_an_argument,
              check_what_cudaq_hands_over, check_handed_over_sampled_and_layered,
              check_a_run_stands_together, check_what_position_cannot_pair,
              check_measured_between, check_merges_that_cross, check_held_beside_a_lift,
              check_what_is_not_followed, check_sum_read_where_it_holds_still,
              check_a_rotation_and_its_adjoint, check_what_else_is_handed_over,
              check_sum_read_past_a_reset, check_met_then_gated_on_after_a_measurement,
              check_a_gate_past_the_draw, check_refusals_that_say_what_is_so,
              check_lines_past_the_draw, check_constants_that_come_to_turns,
              check_a_sum_at_large_angles, check_merged_across_a_gate,
              check_what_each_qubit_is_handed, check_a_sum_of_functions,
              check_what_is_handed_over_as_written, check_what_is_still_merged_across,
              check_generic_path_lined_up, check_rows_of_any_length,
              check_generic_path_read_through, check_constants_nothing_meets,
              check_generic_path_stays_generic, check_spectators_not_read,
              check_a_term_on_either_side, check_a_pair_round_an_element,
              check_constants_either_side, check_helpers_handed_numbers,
              check_negated_path_held, check_merged_across_what_cudaq_leaves_out,
              check_handed_over_one_for_one, check_helpers_stay_off_the_reader,
              check_qubits_numbered_late, check_qubits_numbered_late_answered,
              check_exp_pauli_under_a_control, check_lines_held_by_what_is_read,
              check_branches_decided_as_cudaq_decides_them,
              check_the_reading_held_to_what_is_handed_over,
              check_qubits_numbered_beside_a_register_sized_at_run_time,
              check_constants_the_c_library_computes,
              check_loops_counted_beside_what_they_carry,
              check_branches_on_a_truth_an_int_and_a_power, check_exp_pauli_by_captured_words,
              check_loops_read_once_for_all_their_passes,
              check_rounded_where_cudaq_rounds, check_rounded_where_cuqml_refuses,
              check_a_layer_that_rounds_its_input,
              # Last, as checks are added: every build draws capture's probes from one
              # generator, so a check placed before others moves where theirs fall.
              check_measured_beside_one_undone]
    failures = 0
    for check in checks:
        try:
            failures += not check()
        except Exception as e:  # noqa: BLE001
            failures += 1
            _report(f"{check.__name__}: raised", False, " ".join(str(e).split())[:110])
    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
