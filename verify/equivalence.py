#!/usr/bin/env python3
"""Anything cuqml builds that CUDA-Q already has must agree with it.

A standing rule, not a one-off: ``cuqml.observe_batch``, ``cuqml.get_state_batch`` and
``cuqml.TorchLayer`` overlap ``cudaq.observe`` and ``cudaq.get_state``, so a script proves
they produce the same values rather than leaving the paths free to drift apart silently.
Extend this file whenever a new overlapping surface appears.

References come from CUDA-Q's own ``qpp-cpu`` simulator, which needs no GPU memory while
cuqml holds a state vector. ``density-matrix-cpu`` is selected once, to show that the noise
model a refusal is checked under is a real one.

    python verify/equivalence.py

Exits non-zero if any comparison fails.
"""

from __future__ import annotations

import gc

import cuqml  # noqa: F401  -- before cudaq; see its module docstring
import cudaq
import numpy as np
import torch

REFERENCE = "qpp-cpu"
TOL = 2e-4

N_QUBITS = 3
N_PARAMS = 4


@cudaq.kernel
def ansatz(theta: list[float]):
    """Parametric gates on distinct and repeated wires, entanglement, one constant."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])
    rz(0.37, q[2])


# Parity is DETERMINISTIC in both of these, whatever the angle: after ry+cnot the state
# is |00> or |11> (even), and the extra x makes it |01> or |10> (odd). So
# `expectation()` is exactly +1 and exactly -1 with no tolerance, which is what pins the
# sign convention. One of them alone would not: a bug that always answered +1 passes the
# even case.
@cudaq.kernel
def parity_even(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    mz(q)


@cudaq.kernel
def parity_odd(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    x(q[1])
    mz(q)


@cudaq.kernel
def collapsing(theta: list[float]):
    """Collapses part-way through, so explicit_measurements cannot be honoured."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    reset(q[0])
    mz(q)


@cudaq.kernel
def measured(theta: list[float]):
    """The same circuit, measured. CUDA-Q reads a measured kernel differently.

    ``cudaq.get_state`` EXECUTES the kernel, so it returns a post-measurement state --
    a fresh Born-rule draw every call -- while ``cudaq.observe`` refuses such a kernel
    outright. Both are easy to diverge from silently: capture records gates, and a
    terminal measurement contributes none.
    """
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])
    rz(0.37, q[2])
    mz(q)


@cudaq.kernel
def certain_on_one(theta: list[float]):
    """Qubit 0 certain to read 1, beside a turned qubit 1, and measured last."""
    q = cudaq.qvector(2)
    x(q[0])
    ry(theta[0], q[1])
    mz(q[0])


@cudaq.kernel
def certain_on_one_unmeasured(theta: list[float]):
    """``certain_on_one`` before its measurement."""
    q = cudaq.qvector(2)
    x(q[0])
    ry(theta[0], q[1])


@cudaq.kernel
def rare_on_zero(theta: list[float]):
    """Qubit 0 turned nearly to 1, so that it reads 0 rarely, beside a turned qubit 1, and
    measured last."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(0.9, q[1])
    mz(q[0])


@cudaq.kernel
def rare_on_zero_unmeasured(theta: list[float]):
    """``rare_on_zero`` before its measurement."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(0.9, q[1])


@cudaq.kernel
def called_mz(q: cudaq.qubit):
    """A measurement, in a kernel for another to call."""
    mz(q)


# Kernels that measure part-way, or last, for get_state_batch to collapse where they
# measure, as cudaq.get_state does. Each takes the arguments at its row in RANDOM_ROWS.

@cudaq.kernel
def gate_on_measured(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q[0])
    ry(t[2], q[0])


@cudaq.kernel
def flipped_back(t: list[float]):
    """A measured qubit certain to read 1, flipped back: q[1] is never measured."""
    q = cudaq.qvector(2)
    x(q[0])
    ry(t[0], q[1])
    mz(q[0])
    x(q[0])


@cudaq.kernel
def h_measured_h(t: list[float]):
    q = cudaq.qvector(2)
    h(q[0])
    ry(t[0], q[1])
    mz(q[0])
    h(q[0])


@cudaq.kernel
def control_on_measured(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    mz(q[0])
    x.ctrl(q[0], q[1])
    ry(t[2], q[1])


@cudaq.kernel
def rotation_under_measured(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    h(q[1])
    mz(q[0])
    ry.ctrl(t[1], q[0], q[1])


@cudaq.kernel
def measured_turned_measured(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q[0])
    ry(t[2], q[0])
    mz(q[0])


@cudaq.kernel
def two_measured_then_gates(t: list[float]):
    q = cudaq.qvector(3)
    ry(t[0], q[0])
    ry(t[1], q[1])
    ry(t[2], q[2])
    x.ctrl(q[0], q[2])
    x.ctrl(q[1], q[2])
    mz(q[0])
    mz(q[1])
    ry(t[3], q[0])
    x.ctrl(q[1], q[2])


@cudaq.kernel
def meet_across_own(t: list[float]):
    """Two rotations of one qubit, a measurement of it between them."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    mz(q[0])
    ry(t[1], q[0])


@cudaq.kernel
def control_across(t: list[float]):
    q = cudaq.qvector(2)
    h(q[1])
    ry(t[0], q[0])
    mz(q[1])
    ry(t[1], q[0])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def phases_across(t: list[float]):
    """r1 and u3, whose phases this engine drops and restores per row, either side of a
    measurement."""
    q = cudaq.qvector(2)
    h(q[0])
    r1(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    h(q[0])
    mz(q[0])
    u3(t[2], t[1], t[0], q[0])
    r1(t[1], q[1])


#: What switches the measurement in ``switched_off`` on: off, as captured here.
TOLD = False


@cudaq.kernel
def switched_off(t: list[float]):
    """A measurement CUDA-Q's check sees, in a branch a captured value switches off."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    if TOLD:
        mz(q[0])
    ry(t[1], q[0])


@cudaq.kernel
def register_measured(t: list[float]):
    """``mz(q)`` of the whole register part-way through, then gates on it."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q)
    ry(t[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measured_in_x(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mx(q[0])
    ry(t[1], q[0])


@cudaq.kernel
def gate_on_other(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q[0])
    ry(t[2], q[1])


@cudaq.kernel
def measured_twice(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q[0])
    mz(q[0])


@cudaq.kernel
def register_measured_last(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q)


@cudaq.kernel
def one_measured_last(t: list[float]):
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    mz(q[0])


@cudaq.kernel
def two_measured_last_out_of_order(t: list[float]):
    q = cudaq.qvector(3)
    ry(t[0], q[0])
    ry(t[1], q[1])
    ry(t[2], q[2])
    x.ctrl(q[0], q[2])
    mz(q[2])
    mz(q[0])


@cudaq.kernel
def meet_across_other(t: list[float]):
    """Two rotations of one qubit, a measurement of another between them."""
    q = cudaq.qvector(2)
    h(q[1])
    ry(t[0], q[0])
    mz(q[1])
    ry(t[1], q[0])


@cudaq.kernel
def gate_on_called_measured(t: list[float]):
    """``gate_on_measured`` with its measurement in a kernel it calls."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    called_mz(q[0])
    ry(t[2], q[0])


@cudaq.kernel
def called_last(t: list[float]):
    """``one_measured_last`` with its measurement in a kernel it calls."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    called_mz(q[0])


@cudaq.kernel
def other_after_called(t: list[float]):
    """``gate_on_other`` with its measurement in a kernel it calls."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    called_mz(q[0])
    ry(t[2], q[1])


@cudaq.kernel
def undone_beside_called(t: list[float]):
    """A measurement in a called kernel beside an angle written undone, which is read as
    an argument negated."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    rx.adj(t[1], q[1])
    x.ctrl(q[0], q[1])
    called_mz(q[0])
    ry(t[1], q[0])


#: What switches the measurement in ``told_mz`` on: off, as captured here.
TOLD_CALLED = False


@cudaq.kernel
def told_mz(q: cudaq.qubit):
    """A measurement a captured value switches off, in a kernel for another to call."""
    if TOLD_CALLED:
        mz(q)


@cudaq.kernel
def maybe_mz(q: cudaq.qubit, do: bool):
    """A measurement its own argument switches off, in a kernel for another to call."""
    if do:
        mz(q)


@cudaq.kernel
def calls_told(t: list[float]):
    """``switched_off`` with its measurement in a kernel it calls."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    told_mz(q[0])
    ry(t[1], q[0])


@cudaq.kernel
def calls_maybe(t: list[float]):
    """``calls_told``, its called kernel's measurement switched off by the argument."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    maybe_mz(q[0], False)
    ry(t[1], q[0])


@cudaq.kernel
def calls_maybe_on(t: list[float]):
    """``calls_maybe``, switched on."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    maybe_mz(q[0], True)
    ry(t[1], q[0])


@cudaq.kernel
def told_beside_undone(t: list[float]):
    """``calls_told`` beside an angle written undone, which is read as an argument
    negated."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    rx.adj(t[1], q[1])
    x.ctrl(q[0], q[1])
    told_mz(q[0])
    ry(t[1], q[0])


@cudaq.kernel
def calls_maybe_by_row(t: list[float]):
    """``calls_maybe``, its called kernel's measurement switched by a value that follows
    the row."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    maybe_mz(q[0], t[0] > 1.0)
    ry(t[1], q[0])


#: Rows of ``calls_maybe_by_row``: its measurement off at the first, on at the second.
BY_ROW = [[0.5, 0.75], [1.25, 0.75]]
#: How many times its text is built, each build a kernel of its own drawing its own
#: probes, where its refusal must not rest on the probes one build happens to draw.
BUILDS = 12


@cudaq.kernel
def ancilla_mz():
    """A measurement of a fresh qubit of its own, in a kernel for another to call."""
    a = cudaq.qubit()
    mz(a)


@cudaq.kernel
def certain_called(t: list[float]):
    """A called kernel's measurement of a qubit certain to read 1."""
    q = cudaq.qvector(2)
    x(q[0])
    called_mz(q[0])
    ry(t[0], q[1])
    ry(t[1], q[0])
    x.ctrl(q[1], q[0])


@cudaq.kernel
def fresh_ancilla(t: list[float]):
    """A called kernel's measurement of a fresh qubit it takes, in |0>."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    ry(t[1], q[1])
    x.ctrl(q[0], q[1])
    ancilla_mz()


@cudaq.kernel
def product_called(t: list[float]):
    """A called kernel's measurement of qubit 1, in a product state with qubit 0."""
    q = cudaq.qvector(2)
    ry(t[0], q[0])
    h(q[1])
    called_mz(q[1])
    ry(t[1], q[0])


#: Each kernel above at a row of arguments where every outcome CUDA-Q draws has a chance of
#: 0.05 or more, and whether it is answered by one state (``True``) or by several.
RANDOM_ROWS = {
    gate_on_measured: ([1.3, 0.9, 0.6], False),
    flipped_back: ([1.1], True),
    h_measured_h: ([0.9], False),
    control_on_measured: ([1.3, 0.9, 0.6], False),
    rotation_under_measured: ([1.3, 0.9], False),
    measured_turned_measured: ([1.3, 0.9, 1.3], False),
    two_measured_then_gates: ([1.3, 1.9, 0.9, 0.6], False),
    meet_across_own: ([0.9, 0.6], False),
    control_across: ([0.9, 0.6], False),
    phases_across: ([0.7, 1.3, 0.9], False),
    switched_off: ([0.9, 1.3], True),
    register_measured: ([0.9, 1.3], False),
    measured_in_x: ([0.9, 1.3], False),
    gate_on_other: ([1.3, 0.9, 0.6], False),
    measured_twice: ([1.3, 0.9], False),
    register_measured_last: ([1.3, 0.9], False),
    one_measured_last: ([1.3, 0.9], False),
    two_measured_last_out_of_order: ([1.3, 0.9, 1.9], False),
    meet_across_other: ([0.9, 0.6], False),
    gate_on_called_measured: ([1.3, 0.9, 0.6], False),
    called_last: ([1.3, 0.9], False),
    other_after_called: ([1.3, 0.9, 0.6], False),
    undone_beside_called: ([1.3, 0.9], False),
}


#: The angle, of 8192 between 0.1 and 3.0, at which fp32 leaves ``certain_on_one``'s
#: state furthest short of a weight of 1, by 1.0e-7: measured on this engine.
CERTAIN_ANGLE = 1.5710657835006714
#: Rows of it in one call, and the seed they are drawn at. Measured where the collapse read
#: the |1> half alone against 1: 4 rows of these came back zero, and 3 and 4 at seeds 2
#: and 3, 3.4 expected at 1.0e-7 a row.
CERTAIN_ROWS = 1 << 25
CERTAIN_SEED = 1

#: The angle, of 8192 between pi - 0.032 and pi - 0.02, at which fp32 leaves
#: ``rare_on_zero``'s state furthest off a weight of 1 for the weight of its outcome 0:
#: 1.6e-7 over, beside 1.06e-4. Measured on this engine.
RARE_ANGLE = 3.120997905731201
#: Rows of it in one call, the seed they are drawn at, and the calls of cudaq.get_state
#: that show its outcome 0, 29 of them at SEED. Measured where the collapse renormalised
#: outcome 0 by what was left of 1: 880 rows drew it, every one past TOL, up to 8.0e-4.
RARE_ROWS = 1 << 23
RARE_SEED = 1
RARE_DRAWS = 300_000


@cudaq.kernel
def feedback(theta: list[float]):
    """Branches on a measurement result, so there is one circuit per outcome and no
    single one for a batched call to capture."""
    q = cudaq.qvector(3)
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    ry(theta[3], q[1])
    b = mz(q[0])
    if b:
        x(q[2])


@cudaq.kernel
def branch(q: cudaq.qview):
    """``feedback``'s branch, as a kernel for another to call."""
    b = mz(q[0])
    if b:
        x(q[2])


@cudaq.kernel
def feedback_called(theta: list[float]):
    """``feedback`` with its branch inside a kernel it calls. CUDA-Q's predicate for a
    branch reads the entry kernel alone, so ``cudaq.observe`` does not refuse this one;
    only the compiler does, once ``cudaq.sample`` hands it the whole of it."""
    q = cudaq.qvector(3)
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    ry(theta[3], q[1])
    branch(q)


@cudaq.kernel
def feedback_returned(theta: list[float]) -> bool:
    """``feedback`` as ``cudaq.run`` takes it: returning what it measures, here the qubit
    its branch flips."""
    q = cudaq.qvector(3)
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    ry(theta[3], q[1])
    b = mz(q[0])
    if b:
        x(q[2])
    return mz(q[2])


@cudaq.kernel
def feedback_deferred(theta: list[float]):
    """``feedback`` with its measurement deferred: the gate the outcome chose is
    controlled on the qubit instead, which leaves one circuit."""
    q = cudaq.qvector(3)
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    ry(theta[3], q[1])
    x.ctrl(q[0], q[2])


@cudaq.kernel
def unseen(theta: list[float]):
    """``ansatz`` again, under a name no other check captures: what a noise model meets
    on a kernel's first call, where ``ansatz`` is what it meets on a cached one."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])
    rz(0.37, q[2])


@cudaq.kernel
def phased(theta: list[float]):
    """Gates cuqml runs a global phase away from CUDA-Q's matrix, the phase set by angles.

    ``r1`` runs as ``rz`` and ``u3`` through an RZ-RY-RZ form. Each drops a phase that is
    a function of its angles, so every row of a batch drops a different one; the
    constant ``r1`` drops the same one on every row.
    """
    q = cudaq.qvector(3)
    h(q)
    r1(theta[0], q[0])
    u3(theta[1], theta[2], theta[3], q[1])
    x.ctrl(q[0], q[2])
    r1(0.29, q[2])


HAMILTONIAN = (
    0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
    + 0.3 * cudaq.spin.x(0)
    - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(2)
    + 0.7 * cudaq.spin.i(0)
)

#: Weight-3 mixed Pauli strings, which are the general path rather than its corners.
#: Their ``i**ny`` phases cover all four residues -- a sign error in one is invisible in
#: the others -- and two pairs share a support, so terms that group are covered too.
MIXED = (
    0.6 * cudaq.spin.x(0) * cudaq.spin.x(1) * cudaq.spin.z(2)
    + 0.4 * cudaq.spin.x(0) * cudaq.spin.y(1) * cudaq.spin.z(2)
    - 0.3 * cudaq.spin.y(0) * cudaq.spin.y(1) * cudaq.spin.x(2)
    + 0.5 * cudaq.spin.y(0) * cudaq.spin.y(1) * cudaq.spin.y(2)
    + 0.2 * cudaq.spin.x(0) * cudaq.spin.z(2)
)

#: Every term diagonal, including a bare single Z. These have no dedicated kernel -- they
#: are the general one's ``flip = 0`` case -- so this is what catches a Z-only Hamiltonian
#: silently taking the wrong path, which a mixed sum could hide.
DIAGONAL = (
    0.5 * cudaq.spin.z(0)
    - 0.4 * cudaq.spin.z(1) * cudaq.spin.z(2)
    + 0.3 * cudaq.spin.z(0) * cudaq.spin.z(1) * cudaq.spin.z(2)
)

BATCH = [
    [0.31, -0.72, 1.15, 0.44],
    [-1.02, 0.58, -0.27, 2.31],
    [0.00, 3.14159, -0.63, 0.19],
]

#: ``TorchLayer`` splits the same four angles into two that arrive as data and two it owns,
#: which is its whole contract: ``theta`` is ``[inputs..., weights...]``.
WEIGHTS = [0.83, -1.27]
LAYER_ROWS = [row[:2] + WEIGHTS for row in BATCH]

#: One single-Pauli observable, one on another wire, and one multi-term operator carrying
#: an identity constant — so the per-observable regrouping and the constant are both
#: covered, rather than only the easy single-term case.
OBSERVABLES = [cudaq.spin.z(0), cudaq.spin.x(1), HAMILTONIAN]

#: Basis states for ``TorchLayer``'s amplitudes, unsorted and in both spellings: a read
#: that sorted them, or took their bits from the wrong end, would not pass. Fixed in place:
#: the first was "101", which reads the same from either end, so a string read from the
#: wrong one did pass; and with it "110" the last could not stay 011, its reverse, or the
#: whole list read from the wrong end would be the list again.
LAYER_AMPLITUDES = ["110", "000", [0, 0, 1]]


def _report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL':<5} {name:<34} {detail}")
    return ok


def references() -> tuple[list[float], list[np.ndarray], tuple]:
    cudaq.set_target(REFERENCE)
    expectations = [cudaq.observe(ansatz, HAMILTONIAN, row).expectation() for row in BATCH]
    mixed = [cudaq.observe(ansatz, MIXED, row).expectation() for row in BATCH]
    diagonal = [cudaq.observe(ansatz, DIAGONAL, row).expectation() for row in BATCH]
    states = [np.array(cudaq.get_state(ansatz, row), dtype=complex) for row in BATCH]
    # The layer's rows are the data half of BATCH against one shared weight vector, so
    # they are a different point in parameter space and need their own references.
    layer = (
        np.array([[cudaq.observe(ansatz, obs, row).expectation() for obs in OBSERVABLES]
                  for row in LAYER_ROWS]),
        [np.array(cudaq.get_state(ansatz, row), dtype=complex) for row in LAYER_ROWS],
    )
    return expectations, mixed, diagonal, states, layer


def check_observe(params: torch.Tensor, reference: list[float]) -> bool:
    got = cuqml.observe_batch(ansatz, HAMILTONIAN, params)
    worst = max(abs(float(got[i]) - reference[i]) for i in range(len(BATCH)))
    ok = got.shape == (len(BATCH),) and worst < TOL
    return _report("observe, batched", ok, f"max |cuqml - cudaq| = {worst:.2e}")


def check_observe_mixed(params: torch.Tensor, reference: list[float]) -> bool:
    got = cuqml.observe_batch(ansatz, MIXED, params)
    worst = max(abs(float(got[i]) - reference[i]) for i in range(len(BATCH)))
    return _report("observe, mixed Pauli", worst < TOL,
                   f"max |cuqml - cudaq| = {worst:.2e}")


def check_observe_diagonal(params: torch.Tensor, reference: list[float]) -> bool:
    got = cuqml.observe_batch(ansatz, DIAGONAL, params)
    worst = max(abs(float(got[i]) - reference[i]) for i in range(len(BATCH)))
    return _report("observe, Z-only", worst < TOL, f"max |cuqml - cudaq| = {worst:.2e}")


def check_observe_single(params: torch.Tensor, reference: list[float]) -> bool:
    got = cuqml.observe_batch(ansatz, HAMILTONIAN, params[0])
    err = abs(float(got) - reference[0])
    ok = got.shape == () and err < TOL
    return _report("observe, single vector", ok, f"|cuqml - cudaq| = {err:.2e}")


def check_get_state(params: torch.Tensor, reference: list[np.ndarray]) -> bool:
    psi = cuqml.get_state_batch(ansatz, params).detach().cpu().numpy()
    if psi.shape != (len(BATCH), 1 << N_QUBITS):
        return _report("get_state, batched", False, f"shape {psi.shape}")
    worst = max(float(np.abs(psi[i] - reference[i]).max()) for i in range(len(BATCH)))
    # Amplitude-for-amplitude, not up to global phase: the bridge restores the phase
    # its decompositions drop, and a phase-tolerant check would let that rot.
    return _report("get_state, batched", worst < TOL,
                   f"max |psi - cudaq| = {worst:.2e} (exact, not up to phase)")


def check_get_state_single(params: torch.Tensor, reference: list[np.ndarray]) -> bool:
    psi = cuqml.get_state_batch(ansatz, params[0]).detach().cpu().numpy()
    if psi.shape != (1 << N_QUBITS,):
        return _report("get_state, single vector", False, f"shape {psi.shape}")
    worst = float(np.abs(psi - reference[0]).max())
    return _report("get_state, single vector", worst < TOL,
                   f"max |psi - cudaq| = {worst:.2e} (exact, not up to phase)")


def check_get_state_phase(params: torch.Tensor) -> bool:
    """The phase ``phased`` drops, restored row by row.

    A phase worked out once, when the kernel was captured, and applied to every row
    leaves each row off by a global phase of its own: invisible to ``observe`` and to
    sampling, and to any comparison made up to phase.
    """
    cudaq.set_target(REFERENCE)
    ref = np.stack([np.array(cudaq.get_state(phased, row), dtype=complex) for row in BATCH])

    cudaq.set_target("cuqml")
    got = cuqml.get_state_batch(phased, params).detach().cpu().numpy()
    worst = float(np.abs(got - ref).max())
    return _report("get_state, angle-dependent phase", worst < TOL,
                   f"max |psi - cudaq| = {worst:.2e} over {len(BATCH)} rows "
                   f"(exact, not up to phase)")


def check_state_matches_observe(params: torch.Tensor, reference: list[float]) -> bool:
    """<H> read off get_state's amplitudes must equal what observe returns.

    The two share a forward pass but not a measurement path, so this catches a state
    that is right only up to a phase or an ordering the expectation is blind to.
    """
    psi = cuqml.get_state_batch(ansatz, params).detach().cpu().numpy()
    h = HAMILTONIAN.to_matrix()
    worst = max(abs(complex(psi[i].conj() @ (np.array(h) @ psi[i])).real - reference[i])
                for i in range(len(BATCH)))
    return _report("get_state agrees with observe", worst < TOL,
                   f"max |<psi|H|psi> - <H>| = {worst:.2e}")


def _layer(observables) -> "cuqml.TorchLayer":
    """A layer on ``ansatz`` whose weights are pinned to the reference's."""
    return cuqml.TorchLayer(
        ansatz, len(WEIGHTS), observables,
        init=lambda w: w.copy_(torch.tensor(WEIGHTS)),
    ).cuda()


def check_layer_observables(inputs: torch.Tensor, reference: np.ndarray) -> bool:
    """Every observable's column against ``cudaq.observe`` on the same row.

    One column per operator out of a single sweep, so this also checks the regrouping:
    a multi-term operator must sum its own terms and nobody else's.
    """
    got = _layer(OBSERVABLES)(inputs).detach().cpu().numpy()
    if got.shape != (len(BATCH), len(OBSERVABLES)):
        return _report("TorchLayer, observables", False, f"shape {got.shape}")
    worst = float(np.abs(got - reference).max())
    return _report("TorchLayer, observables", worst < TOL,
                   f"max |cuqml - cudaq| = {worst:.2e} over {len(OBSERVABLES)} observables")


def check_layer_state(inputs: torch.Tensor, reference: list[np.ndarray]) -> bool:
    """The state mode against ``cudaq.get_state``, real and imaginary interleaved."""
    got = _layer(None)(inputs).detach().cpu().numpy()
    want = np.stack([np.stack([s.real, s.imag], axis=-1).reshape(-1) for s in reference])
    if got.shape != want.shape:
        return _report("TorchLayer, state", False, f"shape {got.shape} vs {want.shape}")
    worst = float(np.abs(got - want).max())
    return _report("TorchLayer, state", worst < TOL,
                   f"max |psi - cudaq| = {worst:.2e} (exact, not up to phase)")


def check_layer_amplitudes(inputs: torch.Tensor, reference: list[np.ndarray]) -> bool:
    """The amplitudes mode against ``cudaq.get_state``'s amplitudes, in the order asked
    for, real and imaginary interleaved; through a leading axis; and its gradient, in the
    inputs and the weights, against the state mode's -- the same amplitudes' columns of it.

    On the state vector ``amplitudes=`` reads the state and keeps those columns, so it is
    an index into what the state mode returns: a reversed or sorted read would agree with
    the state mode in every number and still hand back the wrong columns.
    """
    index = [sum(int(b) << i for i, b in enumerate(bits)) for bits in LAYER_AMPLITUDES]
    want = np.stack([np.stack([s[index].real, s[index].imag], axis=-1).reshape(-1)
                     for s in reference])
    # What lets the list tell a wrong read: with its bits reversed, its order reversed,
    # both, or sorted, it names other amplitudes of the reference.
    flip = lambda i: sum(((i >> q) & 1) << (N_QUBITS - 1 - q) for q in range(N_QUBITS))
    misreads = {"bits reversed": [flip(i) for i in index], "order reversed": index[::-1],
                "both reversed": [flip(i) for i in index[::-1]], "sorted": sorted(index)}
    blind = [name for name, other in misreads.items()
             if all(np.abs(s[other] - s[index]).max() < TOL for s in reference)]
    columns = [c for i in index for c in (2 * i, 2 * i + 1)]
    weight = torch.tensor(np.random.default_rng(5).normal(size=want.shape),
                          dtype=torch.float32, device="cuda")
    cudaq.set_target("cuqml")
    outs, grads = [], []
    for amplitudes in (LAYER_AMPLITUDES, None):
        layer = cuqml.TorchLayer(ansatz, len(WEIGHTS), amplitudes=amplitudes,
                                 init=lambda w: w.copy_(torch.tensor(WEIGHTS))).cuda()
        x = inputs.detach().clone().requires_grad_(True)
        out = layer(x) if amplitudes is not None else layer(x)[:, columns]
        (out * weight).sum().backward()
        outs.append(out.detach().cpu().numpy())
        grads.append((x.grad.cpu().numpy(), layer.weights.grad.cpu().numpy()))
        if amplitudes is not None:
            sequence = tuple(layer(inputs.reshape(1, *inputs.shape)).shape)
    problems = [f"read {name}, the list names the same amplitudes" for name in blind]
    if outs[0].shape != want.shape:
        problems.append(f"shape {outs[0].shape} vs {want.shape}")
    if sequence != (1, *want.shape):
        problems.append(f"a leading axis gives {sequence}")
    worst = float(np.abs(outs[0] - want).max()) if not problems else float("inf")
    d_grad = max(float(np.abs(a - b).max()) for a, b in zip(*grads))
    ok = worst < TOL and d_grad < TOL and not problems
    return _report("TorchLayer, amplitudes", ok, "; ".join(problems) if problems else
                   f"max |amplitudes - cudaq| = {worst:.2e}; gradient vs the state mode's "
                   f"columns {d_grad:.2e}")


def check_layer_amplitude_refusals() -> bool:
    """What ``amplitudes=`` cannot honour, refused by name: beside observables, as one bare
    string, empty, with parameter shift or a method there is not, and a basis state of the
    wrong width -- that one at the first forward, once capture knows the width."""
    cudaq.set_target("cuqml")
    x = torch.tensor([row[:2] for row in BATCH], dtype=torch.float32, device="cuda")
    problems = []
    for name, kind, call, names in (
            ("observables too", ValueError,
             lambda: cuqml.TorchLayer(ansatz, 2, OBSERVABLES, amplitudes=["000"]),
             ("cuqml.TorchLayer", "observables and amplitudes")),
            ("one bare string", TypeError,
             lambda: cuqml.TorchLayer(ansatz, 2, amplitudes="000"),
             ("cuqml.TorchLayer", "['000']")),
            ("none", ValueError, lambda: cuqml.TorchLayer(ansatz, 2, amplitudes=[]),
             ("cuqml.TorchLayer", "amplitudes is empty")),
            ("parameter shift", ValueError,
             lambda: cuqml.TorchLayer(ansatz, 2, amplitudes=["000"],
                                      diff_method="parameter-shift"),
             ("cuqml.TorchLayer", "'parameter-shift'", "'adjoint'")),
            ("an unknown method", ValueError,
             lambda: cuqml.TorchLayer(ansatz, 2, amplitudes=["000"], diff_method="finite"),
             ("'finite'", "'adjoint'")),
            ("the wrong width", ValueError,
             lambda: cuqml.TorchLayer(ansatz, 2, amplitudes=["0000"]).cuda()(x),
             ("cuqml.TorchLayer", "3 qubit(s)"))):
        try:
            call()
            problems.append(f"{name}: accepted")
        except kind as e:
            msg = " ".join(str(e).split())
            missing = [n for n in names if n not in msg]
            if missing:
                problems.append(f"{name}: does not name {missing}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: raised {type(e).__name__}")
    return _report("TorchLayer, amplitudes refused", not problems,
                   "; ".join(problems) if problems
                   else "six requests it cannot honour, each by name")


def check_layer_state_diff_method() -> bool:
    """The state, like an amplitude, is no expectation value, so a layer returning it takes
    the adjoint alone: parameter shift, and a method there is not, refused by name at
    construction -- where once the state left ``diff_method`` unread."""
    problems = []
    for name, call, names in (
            ("parameter shift", lambda: cuqml.TorchLayer(ansatz, 2, diff_method="parameter-shift"),
             ("cuqml.TorchLayer", "'parameter-shift'", "the state", "'adjoint'")),
            ("an unknown method", lambda: cuqml.TorchLayer(ansatz, 2, diff_method="finite"),
             ("'finite'", "'adjoint'"))):
        try:
            call()
            problems.append(f"{name}: accepted")
        except ValueError as e:
            msg = " ".join(str(e).split())
            missing = [n for n in names if n not in msg]
            if missing:
                problems.append(f"{name}: does not name {missing}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: raised {type(e).__name__}")
    layer = cuqml.TorchLayer(ansatz, 2)
    if layer.diff_method != "adjoint":
        problems.append(f"the default is {layer.diff_method!r}")
    return _report("TorchLayer, state diff_method", not problems,
                   "; ".join(problems) if problems
                   else "parameter shift and an unknown method refused by name; adjoint taken")


#: Draws used to compare two random collapse distributions against each other. 2000, not
#: the 300 this was: at 300 the comparison caught a sampler biased by 0.08 in one of every
#: five runs; at 2000, with the bar below, it catches it in 98 of 100.
DRAWS = 2000

#: Shot counts the sampled expectation is compared at. Two of them, because the spread
#: has to track 1/sqrt(N) as well as match at one value.
SHOT_COUNTS = (1000, 8000)
#: Independent estimates per side. cuqml gets them as rows of ONE call; cudaq needs this
#: many separate calls, which is the difference the batch axis exists to make.
SHOT_REPEATS = 150

#: Base seed for the distribution comparison. Each reference repeat gets its own seed, so
#: the repeats stay independent while the whole run reproduces. Without it the BAR itself
#: is a random variable -- measured, it swung 0.0037 to 0.0081 between runs and failed
#: about one run in six on numbers that were correct. The seed must be set AFTER
#: cudaq.set_target; a seed applied before the switch does not take.
SEED = 20260821


def _spread_bar(values: np.ndarray) -> float:
    """How far CUDA-Q's own repeats disagree about their spread.

    Split them several ways and take the widest gap between the halves' standard
    deviations. That is the bar a second sampler has to land inside -- measured from the
    reference itself, rather than a tolerance written here.
    """
    n, half = len(values), len(values) // 2
    gaps = []
    for i in range(0, n, max(1, n // 8)):
        rotated = np.concatenate([values[i:], values[:i]])
        gaps.append(abs(rotated[:half].std() - rotated[half:].std()))
    return float(max(gaps))


def check_amplitude(params: torch.Tensor, reference: list[np.ndarray]) -> bool:
    """``get_state_batch(...).amplitude(b)`` against ``cudaq.State.amplitude``.

    The convention is the trap. ``amplitude`` is least-significant-first -- ``arg[i]`` is
    qubit ``i`` -- which is the OPPOSITE order to the integer ``sample_batch`` packs an
    outcome into, so a single convention applied to both would be right in one place and
    reversed in the other. Every basis state is checked, not a sample of them, because a
    reversal is invisible on a symmetric one.

    (This said "the keys ``cudaq.sample`` prints". A key reads qubit 0 first, as
    ``amplitude`` does; it is the packed integer that runs the other way, which
    ``check_key_names_amplitude`` holds against CUDA-Q.)

    It is also differentiable, which ``cudaq.State.amplitude`` is not: it hands back a
    plain Python complex.
    """
    cudaq.set_target(REFERENCE)
    states = [cudaq.get_state(ansatz, row) for row in BATCH]

    cudaq.set_target("cuqml")
    psi = cuqml.get_state_batch(ansatz, params)
    worst = 0.0
    for index in range(1 << N_QUBITS):
        bits = [(index >> i) & 1 for i in range(N_QUBITS)]
        got = psi.amplitude(bits)
        as_string = psi.amplitude("".join(str(b) for b in bits))
        if not torch.equal(torch.as_tensor(got), torch.as_tensor(as_string)):
            return _report("amplitude vs cudaq", False,
                           f"the list and string forms disagree at {bits}")
        for r in range(len(BATCH)):
            worst = max(worst, abs(complex(got[r]) - states[r].amplitude(bits)))

    grad_params = params.detach().clone().requires_grad_(True)
    cuqml.get_state_batch(ansatz, grad_params).amplitude([1] * N_QUBITS).abs().sum().backward()
    differentiable = grad_params.grad is not None and float(grad_params.grad.abs().max()) > 0

    ok = worst < TOL and differentiable
    return _report("amplitude vs cudaq", ok,
                   f"max |cuqml - cudaq| = {worst:.2e} over {1 << N_QUBITS} basis "
                   f"states; differentiable: {differentiable}")


def check_amplitudes(params: torch.Tensor) -> bool:
    """``amplitudes([...])`` against ``cudaq.State.amplitudes``, both spellings.

    Checked in a REVERSED order as well as a forward one. An implementation that ignored
    the requested order -- returning the amplitudes sorted, say -- would agree with the
    singular ``amplitude`` on every element and still be wrong, and a forward-only check
    would not see it.
    """
    cudaq.set_target(REFERENCE)
    ref_states = [cudaq.get_state(ansatz, row) for row in BATCH]

    cudaq.set_target("cuqml")
    psi = cuqml.get_state_batch(ansatz, params)
    every = [[(i >> b) & 1 for b in range(N_QUBITS)] for i in range(1 << N_QUBITS)]

    problems, worst = [], 0.0
    for label, order in (("forward", every), ("reversed", every[::-1])):
        got = psi.amplitudes(order)
        as_string = psi.amplitudes(["".join(str(b) for b in st) for st in order])
        if not torch.equal(torch.as_tensor(got), torch.as_tensor(as_string)):
            problems.append(f"{label}: list and string spellings disagree")
        if tuple(got.shape) != (len(BATCH), len(order)):
            problems.append(f"{label}: shape {tuple(got.shape)}")
            continue
        for r in range(len(BATCH)):
            ref = np.asarray(ref_states[r].amplitudes(order), dtype=complex)
            worst = max(worst, float(np.abs(got[r].detach().cpu().numpy() - ref).max()))

    single = cuqml.get_state_batch(ansatz, params[0]).amplitudes(["0" * N_QUBITS])
    if tuple(single.shape) != (1,):
        problems.append(f"1-D result gave shape {tuple(single.shape)}, expected (1,)")

    grad_params = params.detach().clone().requires_grad_(True)
    cuqml.get_state_batch(ansatz, grad_params).amplitudes(
        ["0" * N_QUBITS, "1" * N_QUBITS]).abs().sum().backward()
    differentiable = (grad_params.grad is not None
                      and float(grad_params.grad.abs().max()) > 0)
    if not differentiable:
        problems.append("not differentiable")

    ok = worst < TOL and not problems
    return _report("amplitudes vs cudaq", ok,
                   "; ".join(problems) if problems
                   else f"max |cuqml - cudaq| = {worst:.2e} over {1 << N_QUBITS} basis "
                        f"states, forward and reversed; differentiable: True")


def check_basis_states_strict(params: torch.Tensor) -> bool:
    """A basis state is bits, or it is refused by name: ``amplitude`` and ``amplitudes``
    take ``'0'``/``'1'`` characters and the integers 0 and 1, of any integer or bool kind,
    every spelling the same amplitude -- of a basis state that is not its own reverse, so
    that a spelling read back to front could not agree; and refuse what ``int`` once read
    as a bit and answered for the wrong basis state -- strings in a list, signs and spaces,
    floats, infinity, non-ASCII digits -- and one string handed to ``amplitudes``, which is
    one basis state rather than several."""
    cudaq.set_target("cuqml")
    psi = cuqml.get_state_batch(ansatz, params)
    # Fixed in place: the spellings were of 101, which reads the same back to front, so one
    # read in reverse would have agreed with the rest. 110 does not, as long as its reverse
    # is another amplitude, which is checked on every row.
    want = psi.amplitude([1, 1, 0])
    problems = [f"{s!r} read differently" for s in
                ("110", [True, True, False], np.array([1, 1, 0]), torch.tensor([1, 1, 0]),
                 [np.int64(1), 1, np.bool_(False)])
                if not torch.equal(psi.amplitude(s), want)]
    if bool(torch.isclose(psi.amplitude([0, 1, 1]), want).any()):
        problems.append("110 and its reverse are one amplitude here, so a spelling read "
                        "back to front would pass")
    for name, kind, call, names in (
            ("strings in a list", ValueError, lambda: psi.amplitude(["00", "01", "1"]),
             ("is bits",)),
            ("spaces and signs", ValueError, lambda: psi.amplitude([" 1", "+0", "1"]),
             ("is bits",)),
            ("floats", ValueError, lambda: psi.amplitude([0.7, 0, -0.5]), ("is bits",)),
            ("infinity", ValueError, lambda: psi.amplitude([float("inf"), 0, 1]),
             ("is bits",)),
            ("non-ASCII digits", ValueError, lambda: psi.amplitude("١٠١"), ("is bits",)),
            ("one string to amplitudes", TypeError, lambda: psi.amplitudes("101"),
             ("['101']",))):
        try:
            call()
            problems.append(f"{name}: accepted")
        except kind as e:
            msg = " ".join(str(e).split())
            missing = [n for n in ("cuqml.get_state_batch", *names) if n not in msg]
            if missing:
                problems.append(f"{name}: does not name {missing}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: raised {type(e).__name__}")
    return _report("basis states: bits or refused", not problems,
                   "; ".join(problems) if problems else
                   "five spellings agree; five malformed and one bare string refused by name")


def check_to_numpy(params: torch.Tensor) -> bool:
    """``get_state_batch(...).to_numpy()`` against ``np.array(cudaq.get_state(...))``."""
    cudaq.set_target(REFERENCE)
    ref = np.stack([np.array(cudaq.get_state(ansatz, row), dtype=complex)
                    for row in BATCH])

    cudaq.set_target("cuqml")
    got = cuqml.get_state_batch(ansatz, params).to_numpy()
    problems = []
    if not isinstance(got, np.ndarray):
        problems.append(f"returned {type(got).__name__}, not ndarray")
    elif got.shape != ref.shape:
        problems.append(f"shape {got.shape} vs {ref.shape}")
    worst = float(np.abs(got - ref).max()) if not problems else float("inf")

    single = cuqml.get_state_batch(ansatz, params[0]).to_numpy()
    if not problems and single.shape != (1 << N_QUBITS,):
        problems.append(f"1-D result gave shape {single.shape}")

    ok = worst < TOL and not problems
    return _report("to_numpy vs cudaq", ok,
                   "; ".join(problems) if problems
                   else f"max |cuqml - cudaq| = {worst:.2e}, dtype {got.dtype}")


def check_sample_expectation(params: torch.Tensor) -> bool:
    """``sample_batch(...).expectation()`` against ``cudaq.sample(...).expectation()``.

    The two deterministic-parity kernels give exactly +1 and exactly -1, so those cells
    are compared with no tolerance and pin the sign. A third, ordinary kernel is compared
    statistically, since an expectation over shots is a draw and cannot match exactly.
    """
    rows = [row[:1] for row in BATCH]

    cudaq.set_target(REFERENCE)
    ref = {name: [cudaq.sample(k, r, shots_count=2000).expectation() for r in rows]
           for name, k in (("parity_even", parity_even), ("parity_odd", parity_odd))}

    cudaq.set_target("cuqml")
    theta = torch.tensor(rows, dtype=torch.float32, device="cuda")
    problems = []
    for name, kernel in (("parity_even", parity_even), ("parity_odd", parity_odd)):
        got = cuqml.sample_batch(kernel, theta, shots_count=2000).expectation()
        want = ref[name]
        if [float(v) for v in got] != [float(v) for v in want]:
            problems.append(f"{name}: {[round(float(v), 4) for v in got]} vs {want}")

    # A 1-D result answers once, with a plain float, as cudaq.sample does.
    single = cuqml.sample_batch(parity_even, theta[0], shots_count=512).expectation()
    if not isinstance(single, float):
        problems.append(f"1-D gave {type(single).__name__}, not float")

    # And the ordinary case, within sampling error of CUDA-Q's own estimate.
    cudaq.set_target(REFERENCE)
    ordinary = [cudaq.sample(measured, row, shots_count=4000).expectation()
                for row in BATCH]
    cudaq.set_target("cuqml")
    got = cuqml.sample_batch(measured, params, shots_count=4000).expectation()
    drift = max(abs(float(g) - w) for g, w in zip(got, ordinary))
    if drift > 0.05:
        problems.append(f"ordinary kernel drifted {drift:.3f} (> 0.05)")

    return _report("sample expectation vs cudaq", not problems,
                   "; ".join(problems) if problems
                   else f"parities exact at +1/-1; ordinary kernel within {drift:.3f}")


def check_explicit_measurements(params: torch.Tensor) -> bool:
    """The flag is accepted where it is already true, and refused where it is not.

    Fixed in place: the two messages below said "terminal-only", which is not what makes
    the flag a no-op. Under it CUDA-Q keys a shot in the order the mz calls ran, so it
    changes nothing where a kernel ends in them and they ran in ascending qubit order, as
    ``measured``'s ``mz(q)`` does. A kernel measured out of that order is held to CUDA-Q's
    flagged keys in verify/sampling.py; the comparison made here is unchanged.
    """
    cudaq.set_target("cuqml")
    problems = []

    cudaq.set_random_seed(11)
    plain = cuqml.sample_batch(measured, params, shots_count=256)
    cudaq.set_random_seed(11)
    flagged = cuqml.sample_batch(measured, params, shots_count=256,
                                 explicit_measurements=True)
    if not torch.equal(torch.as_tensor(plain), torch.as_tensor(flagged)):
        problems.append("mz in ascending order: the flag changed the result")

    try:
        cuqml.sample_batch(collapsing, params, shots_count=8,
                           explicit_measurements=True)
        problems.append("a collapsing kernel did not raise")
    except NotImplementedError as e:
        if "per shot" not in str(e):
            problems.append(f"raised without naming the reason: {str(e)[:60]}")

    return _report("explicit_measurements", not problems,
                   "; ".join(problems) if problems
                   else "no-op on mz in ascending order, refused by name on a collapse")


def check_measured_refuses_grad() -> bool:
    """A collapsed state has no gradient, and says so rather than dropping the edge."""
    cudaq.set_target("cuqml")
    grad_params = torch.tensor([BATCH[0]], dtype=torch.float32, device="cuda",
                               requires_grad=True)
    try:
        cuqml.get_state_batch(measured, grad_params)
        return _report("measured state refuses requires_grad", False, "it did not raise")
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        return _report("measured state refuses requires_grad",
                       "projection" in msg and "gradient" in msg, msg[:66] + "...")


def check_shots_default_is_exact(params: torch.Tensor,
                                 reference: list[float]) -> bool:
    """shots_count=0 is the exact path, bit for bit, and still matches CUDA-Q."""
    cudaq.set_target("cuqml")
    default = cuqml.observe_batch(ansatz, HAMILTONIAN, params)
    explicit = cuqml.observe_batch(ansatz, HAMILTONIAN, params, shots_count=0)
    same = torch.equal(default, explicit)
    worst = float((default.detach().cpu() - torch.tensor(reference)).abs().max())
    ok = same and worst < TOL
    return _report("shots_count=0 is exact", ok,
                   f"default == shots_count=0: {same}; max |cuqml - cudaq| = {worst:.2e}")


def check_shots_distribution(_params=None) -> bool:
    """The sampled estimate is unbiased, and spreads exactly as CUDA-Q's does."""
    row = BATCH[0]
    cudaq.set_target(REFERENCE)
    exact = cudaq.observe(ansatz, HAMILTONIAN, row).expectation()

    details, ok = [], True
    for shots in SHOT_COUNTS:
        ref = []
        for i in range(SHOT_REPEATS):
            cudaq.set_random_seed(SEED + i)
            ref.append(cudaq.observe(ansatz, HAMILTONIAN, row,
                                     shots_count=shots).expectation())
        ref = np.array(ref)
        cudaq.set_target("cuqml")
        cudaq.set_random_seed(SEED)
        rows = torch.tensor([row] * SHOT_REPEATS, dtype=torch.float32, device="cuda")
        got = cuqml.observe_batch(ansatz, HAMILTONIAN, rows,
                                  shots_count=shots).cpu().numpy()
        cudaq.set_target(REFERENCE)

        # Unbiased: the mean sits within a few standard errors of the exact value.
        sem = got.std() / np.sqrt(SHOT_REPEATS)
        unbiased = abs(got.mean() - exact) <= 4.0 * sem
        # And the spread matches, against CUDA-Q's own repeat-to-repeat disagreement.
        bar = _spread_bar(ref) * 2.0
        matched = abs(got.std() - ref.std()) <= bar
        ok = ok and unbiased and matched
        details.append(f"N={shots}: std {got.std():.5f} vs cudaq {ref.std():.5f} "
                       f"(bar {bar:.5f}), bias {got.mean() - exact:+.5f} vs 4sem "
                       f"{4 * sem:.5f}")
    return _report("sampled expectation vs cudaq", ok, "; ".join(details))


def check_shots_rows_independent() -> bool:
    """Each row's estimate centres on its OWN parameters, not a neighbour's."""
    rows = [BATCH[0], BATCH[1]]
    cudaq.set_target(REFERENCE)
    exact = [cudaq.observe(ansatz, HAMILTONIAN, r).expectation() for r in rows]

    cudaq.set_target("cuqml")
    stacked = torch.tensor([rows[0]] * SHOT_REPEATS + [rows[1]] * SHOT_REPEATS,
                           dtype=torch.float32, device="cuda")
    got = cuqml.observe_batch(ansatz, HAMILTONIAN, stacked,
                              shots_count=SHOT_COUNTS[1]).cpu().numpy()
    means = [got[:SHOT_REPEATS].mean(), got[SHOT_REPEATS:].mean()]
    own = [abs(means[i] - exact[i]) for i in (0, 1)]
    other = [abs(means[i] - exact[1 - i]) for i in (0, 1)]
    ok = all(o < x for o, x in zip(own, other))
    return _report("sampled rows are independent", ok,
                   f"means {[round(m, 4) for m in means]} vs exact "
                   f"{[round(e, 4) for e in exact]}")


def check_shots_refusals() -> bool:
    """An estimate has no gradient, and a non-integer shot count is not a request.

    A NEGATIVE count is not refused: CUDA-Q reads any non-positive value as exact, so
    refusing it here would contradict both ``cudaq.observe`` and this target's own
    plugin. ``check_shots_non_positive_is_exact`` is what pins that.
    """
    cudaq.set_target("cuqml")
    grad_params = torch.tensor([BATCH[0]], dtype=torch.float32, device="cuda",
                               requires_grad=True)
    ok = True
    try:
        cuqml.observe_batch(ansatz, HAMILTONIAN, grad_params, shots_count=100)
        ok = _report("shots refuse requires_grad", False, "it did not raise") and ok
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        ok = _report("shots refuse requires_grad",
                     "shots_count=100" in msg and "gradient" in msg, msg[:66] + "...") and ok
    try:
        cuqml.observe_batch(ansatz, HAMILTONIAN, grad_params.detach(), shots_count=1.5)
        ok = _report("non-integer shots_count refused", False, "it did not raise") and ok
    except ValueError as e:
        msg = " ".join(str(e).split())
        ok = _report("non-integer shots_count refused", "integer" in msg,
                     msg[:66] + "...") and ok
    return ok


def check_shots_non_positive_is_exact(params: torch.Tensor) -> bool:
    """Any non-positive shots_count is the exact expectation, as CUDA-Q reads it.

    Measured on CUDA-Q 0.15.0 and 0.16.0: ``cudaq.observe`` returns the exact value for
    0, -1 and -5 alike, so it is not a special -1 sentinel. This target's plugin already agrees --
    ``nvqir_cuqml.cpp``'s ``sample()`` takes the exact path on ``shots <= 0`` -- and this
    is what stops ``observe_batch`` disagreeing with the plugin underneath it.

    ``sample_batch`` is deliberately NOT covered: ``cudaq.sample(shots_count=-1)`` raises
    at the binding layer, so refusing there is correct alignment rather than the same bug.
    """
    cudaq.set_target(REFERENCE)
    ref = cudaq.observe(ansatz, HAMILTONIAN, BATCH[0], shots_count=-1).expectation()

    cudaq.set_target("cuqml")
    default = cuqml.observe_batch(ansatz, HAMILTONIAN, params)
    same = {n: torch.equal(default,
                           cuqml.observe_batch(ansatz, HAMILTONIAN, params, shots_count=n))
            for n in (0, -1, -5)}
    worst = abs(float(default[0]) - ref)
    ok = all(same.values()) and worst < TOL
    return _report("non-positive shots_count is exact", ok,
                   f"default == {{0: {same[0]}, -1: {same[-1]}, -5: {same[-5]}}}; "
                   f"|cuqml(-1) - cudaq(-1)| = {worst:.2e}")


def check_observe_measured() -> bool:
    """A measured kernel is refused, in the same words CUDA-Q refuses it."""
    row = BATCH[0]
    cudaq.set_target(REFERENCE)
    try:
        cudaq.observe(measured, HAMILTONIAN, row)
        return _report("observe refuses a measured kernel", False,
                       "cudaq.observe accepted it, so there is nothing to match")
    except RuntimeError as e:
        reference_msg = " ".join(str(e).split())

    cudaq.set_target("cuqml")
    try:
        cuqml.observe_batch(measured, HAMILTONIAN,
                            torch.tensor([row], dtype=torch.float32, device="cuda"))
        return _report("observe refuses a measured kernel", False, "cuqml accepted it")
    except RuntimeError as e:
        got = " ".join(str(e).split())
    # The same complaint word for word, naming the same kernel -- not merely both raising.
    ok = got == reference_msg
    return _report("observe refuses a measured kernel", ok, got[:78])


def check_get_state_measured() -> bool:
    """A measured kernel collapses, and to the same distribution CUDA-Q collapses to.

    Fixed in place: the outcomes were held to CUDA-Q's within 1.5 times the widest of
    eight half-splits of CUDA-Q's own draws, unseeded. That bar failed CUDA-Q held against
    itself in 4 to 10% of pairs, measured over 200,000 calls of a two-outcome kernel. Both
    sides are seeded now, and the frequencies are held to CUDA-Q's by a chi-squared test
    of homogeneity, ``_homogeneity`` at ``P_FAIL``, which failed none of 1520 such pairs.
    """
    row = BATCH[0]
    cudaq.set_target(REFERENCE)
    cudaq.set_random_seed(SEED)
    ref = np.stack([np.abs(np.array(cudaq.get_state(measured, row), dtype=complex)) ** 2
                    for _ in range(DRAWS)])

    cudaq.set_target("cuqml")
    cudaq.set_random_seed(SEED)
    params = torch.tensor([row] * DRAWS, dtype=torch.float32, device="cuda")
    got = (cuqml.get_state_batch(measured, params).abs() ** 2).detach().cpu().numpy()

    # Exact, no statistics: an uncollapsed state would peak well below 1, so this alone
    # catches a path that forgot to measure.
    collapsed = bool(np.allclose(got.max(axis=1), 1.0, atol=1e-5))
    if not collapsed:
        return _report("get_state collapses a measured kernel", False,
                       f"rows are not basis states; largest |amp|^2 = {got.max(1).min():.4f}")

    # Then the outcomes themselves, against CUDA-Q's own, over the outcomes either drew.
    counts = lambda a: np.bincount(a.argmax(axis=1), minlength=ref.shape[1])
    mine, theirs = counts(got), counts(ref)
    drawn = (mine + theirs) > 0
    p = _homogeneity(mine[drawn], theirs[drawn])
    return _report("get_state collapses a measured kernel", p >= P_FAIL,
                   f"{DRAWS} draws a side, seeded; counts {mine[drawn].tolist()} vs cudaq "
                   f"{theirs[drawn].tolist()}, p = {p:.2g}, failing below {P_FAIL:.0e}")


def check_certain_outcome_at_fp32() -> bool:
    """A measurement whose outcome is certain, at fp32 over ``CERTAIN_ROWS`` rows, seeded:
    every row is ``cudaq.get_state``'s one state.

    fp32 leaves this state's weight short of 1, which the premise shows on this engine's
    own state before the measurement. The collapse read the measured qubit's |1> half
    alone, against 1, so that shortfall was the other outcome's chance: drawn, that half
    held nothing, and the row came back zero with nothing raised -- 4 rows of these. Both
    halves are weighed together now, each row drawing against its own total and
    renormalised by the half it keeps. A zero row is a whole amplitude from CUDA-Q's
    state, and a row renormalised by anything else is its error away.
    """
    row = [CERTAIN_ANGLE]
    cudaq.set_target(REFERENCE)
    thrice = [np.array(cudaq.get_state(certain_on_one, row), dtype=complex) for _ in range(3)]
    steady = max(float(np.abs(thrice[0] - again).max()) for again in thrice[1:])

    cudaq.set_target("cuqml")
    before = cuqml.get_state_batch(certain_on_one_unmeasured,
                                   torch.tensor(row, device="cuda")).cpu()
    short = 1.0 - float((before.abs().double() ** 2).sum())
    ok = _report("certain at fp32: premise", steady < 1e-12 and short > 0,
                 f"cudaq.get_state is one state at three calls, {steady:.1e} apart; fp32 "
                 f"leaves it {short:.1e} short of a weight of 1 here")

    cudaq.set_random_seed(CERTAIN_SEED)
    got = cuqml.get_state_batch(certain_on_one,
                                torch.full((CERTAIN_ROWS, 1), row[0], device="cuda"))
    want = torch.tensor(thrice[0], dtype=torch.complex64, device="cuda")
    far = (got - want).abs().amax(dim=1)
    zero = int((got.abs().amax(dim=1) == 0).sum())
    past, worst = int((far > TOL).sum()), float(far.max())
    del got, far
    return _report("certain at fp32, every row", past == 0, f"{CERTAIN_ROWS} rows: "
                   f"{past} past TOL of cudaq.get_state, {zero} of them zero; max "
                   f"|psi - cudaq| = {worst:.2e}") and ok


def check_rare_outcome_at_fp32() -> bool:
    """A measurement whose outcome 0 is rare, at fp32 over ``RARE_ROWS`` rows, seeded: every
    row is one of the two states ``cudaq.get_state`` returns, and as often.

    fp32 leaves this state's weight off 1 by a part of its outcome 0's own weight, which
    the premise shows on this engine's own state before the measurement. The collapse
    renormalised outcome 0 by what was left of 1 beside outcome 1's weight, so every row
    that drew it was off by half that part. Each row is renormalised by the weight of the
    half it keeps now. ``check_certain_outcome_at_fp32`` cannot see this: its kernel's
    other outcome has no weight at all.
    """
    row = [RARE_ANGLE]
    cudaq.set_target(REFERENCE)
    cudaq.set_random_seed(SEED)
    states = np.stack([np.array(cudaq.get_state(rare_on_zero, row), dtype=complex)
                       for _ in range(RARE_DRAWS)])
    groups, counts = [], []
    while len(states):
        same = np.abs(states - states[0]).max(axis=1) < 1e-9
        groups.append(states[0])
        counts.append(int(same.sum()))
        states = states[~same]
    # Outcome 0 is the state that holds |00>, qubit 0 reading 0 in the even amplitudes.
    rare = next((k for k, g in enumerate(groups) if abs(g[0]) > 0), None)
    rare = rare if len(groups) == 2 else None

    cudaq.set_target("cuqml")
    before = cuqml.get_state_batch(rare_on_zero_unmeasured,
                                   torch.tensor(row, device="cuda")).cpu().double()
    weight = before.abs() ** 2
    weight0, weight1 = float(weight[0::2].sum()), float(weight[1::2].sum())
    # Renormalised by what is left of 1 beside outcome 1, a row of outcome 0 is this far
    # from the state its own weight gives.
    wrong = 0.0 if rare is None else (abs(np.sqrt(weight0 / (1.0 - weight1)) - 1.0)
                                      * float(np.abs(groups[rare]).max()))
    ok = _report("rare at fp32: premise",
                 rare is not None and counts[rare] == min(counts) >= MIN_GROUP
                 and wrong > TOL,
                 f"cudaq.get_state gave {len(groups)} states in {RARE_DRAWS} calls, "
                 f"{counts} times, outcome 0 the fewer; fp32 leaves this engine's state "
                 f"{weight0 + weight1 - 1.0:.1e} off a weight of 1 here, beside outcome "
                 f"0's {weight0:.2e}: renormalised by what is left of 1, a row of it would "
                 f"be {wrong:.1e} off")

    cudaq.set_random_seed(RARE_SEED)
    got = cuqml.get_state_batch(rare_on_zero,
                                torch.full((RARE_ROWS, 1), row[0], device="cuda"))
    want = torch.tensor(np.array(groups), dtype=torch.complex64, device="cuda")
    far = (got[:, None, :] - want[None, :, :]).abs().amax(dim=2)
    del got
    nearest, far = far.argmin(dim=1), far.amin(dim=1)
    past, worst = int((far > TOL).sum()), float(far.max())
    mine = torch.bincount(nearest[far <= TOL], minlength=len(groups)).tolist()
    del far, nearest
    p = _homogeneity(mine, counts)
    return _report("rare at fp32, every row", past == 0 and p >= P_FAIL,
                   f"{RARE_ROWS} rows: {past} past TOL of cudaq.get_state's states, max "
                   f"{worst:.2e}; counts {mine} vs cudaq's {counts}, p = {p:.2f}") and ok


#: Calls of cudaq.get_state on the reference, and rows of one batched call, a kernel. At
#: 10,000 a side, a group near 0.2 shifted by 0.05 fails the test below almost always, and
#: one shifted by 0.02 about one time in three: computed, not measured.
RANDOM_DRAWS = 10_000
#: Where the test of homogeneity fails. CUDA-Q against itself, at 500 to 10,000 calls a
#: side, gave no p-value below it in 1520 pairs, the smallest 9.7e-4: measured.
P_FAIL = 1e-4
#: How often CUDA-Q must draw each of its states for the reference to have shown it.
MIN_GROUP = 20
#: How far an fp64 row may sit from CUDA-Q's state: fp64.py's TOL, as an fp64 row is held
#: there. Rows were measured within 1.9e-15 of qpp-cpu's.
TOL_FP64 = 1e-10

#: CUDA-Q's grouped states by kernel and row, taken once for both precisions.
_DRAWN: dict = {}


def _cudaq_states(kernel, row: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """qpp-cpu's cudaq.get_state at ``row`` over RANDOM_DRAWS calls, seeded: each distinct
    state once, and how many calls gave it. The grouping is exact: qpp-cpu's states of one
    outcome agree to 1.1e-16, and two outcomes' were 0.0378 apart or more."""
    key = (kernel.name, tuple(row))
    if key not in _DRAWN:
        cudaq.set_target(REFERENCE)
        cudaq.set_random_seed(SEED)
        states = np.stack([np.array(cudaq.get_state(kernel, row), dtype=complex)
                           for _ in range(RANDOM_DRAWS)])
        groups, counts = [], []
        while len(states):
            same = np.abs(states - states[0]).max(axis=1) < 1e-9
            groups.append(states[0])
            counts.append(int(same.sum()))
            states = states[~same]
        _DRAWN[key] = np.array(groups), np.array(counts)
    return _DRAWN[key]


def _homogeneity(a, b) -> float:
    """The p-value of a chi-squared test of homogeneity: that counts ``a`` and ``b`` over
    the same groups are drawn from one distribution. 1 where there is one group."""
    a, b = (torch.tensor(np.asarray(c), dtype=torch.float64) for c in (a, b))
    total = a + b
    if len(total) < 2:
        return 1.0
    chi2 = sum(((c - e) ** 2 / e).sum()
               for c, e in ((c, total * c.sum() / total.sum()) for c in (a, b)))
    dof = torch.tensor((len(total) - 1) / 2, dtype=torch.float64)
    return float(torch.special.gammaincc(dof, chi2 / 2))


def _held_to_cudaq(label: str, got: np.ndarray, kernel, row: list[float], certain: bool,
                   bar: float, index=None) -> bool:
    """Every row of ``got`` within ``bar`` of one of the states cudaq.get_state returns for
    ``kernel`` at ``row``, amplitude for amplitude and phase included -- the amplitudes at
    ``index`` where it is given -- and each as often, by ``_homogeneity`` at P_FAIL.

    The premise, CUDA-Q's: one state where the outcomes are ``certain``, and otherwise more
    than one, each drawn MIN_GROUP times or more."""
    groups, counts = _cudaq_states(kernel, row)
    if index is not None:
        groups = groups[:, index]
    problems = []
    if certain != (len(groups) == 1) or counts.min() < MIN_GROUP:
        problems.append(f"premise: CUDA-Q gave {len(groups)} state(s), drawn "
                        f"{counts.tolist()} times")
    far = np.abs(got[:, None, :] - groups[None, :, :]).max(axis=2)
    nearest, far = far.argmin(axis=1), far.min(axis=1)
    past = int((far > bar).sum())
    if past:
        problems.append(f"{past} of {len(got)} rows are none of CUDA-Q's states, up to "
                        f"{far.max():.2e} away")
    mine = np.bincount(nearest[far <= bar], minlength=len(groups))
    p = _homogeneity(mine, counts)
    if p < P_FAIL:
        problems.append(f"counts {mine.tolist()} against CUDA-Q's {counts.tolist()}: "
                        f"p = {p:.1e}")
    return _report(label, not problems, "; ".join(problems) or
                   f"{len(got)} rows, each one of CUDA-Q's {len(groups)} state(s), within "
                   f"{far.max():.1e}; counts {mine.tolist()} vs {counts.tolist()}, p = {p:.2f}")


def check_random_states(option: str) -> bool:
    """get_state_batch of a kernel that measures, against the states cudaq.get_state
    returns at random: each kernel of ``RANDOM_ROWS`` at RANDOM_DRAWS identical rows, seeded,
    held to RANDOM_DRAWS seeded calls of cudaq.get_state on qpp-cpu at the same row.

    Every row must be one of CUDA-Q's states, amplitude for amplitude and phase included,
    which takes no statistics; and as often, by a chi-squared test of homogeneity. A gate
    on a measured qubit, or one controlled on it, after its measurement; a qubit measured
    again; several measured, then gates; rotations that meet across a measurement; r1 and
    u3, whose phases are restored per row, either side of one; a whole register measured
    part-way; a measurement in X; one CUDA-Q's check sees but a captured value switches
    off, which never runs; measurements after the last gate, out of ascending order too;
    and one in a called kernel, which CUDA-Q's check does not see, with a gate on its
    qubit after, with none, with one on another qubit, and beside an angle read as an
    argument negated.

    A batched call collapsed once, after the last gate, the qubits cudaq.sample reported:
    every qubit, where a gate followed a measurement on its qubit. Each kernel with such a
    gate failed here, as did the one whose measurement never runs. Measured last, the one
    collapse gave CUDA-Q's states already, and these rows held it then too. Measured in a
    called kernel, with nothing after it or a gate on another qubit, the kernel was not
    collapsed at all; and beside an angle read as negated it was refused.
    """
    dtype, bar = (torch.float32, TOL) if option == "fp32" else (torch.float64, TOL_FP64)
    ok = True
    for kernel, (row, certain) in RANDOM_ROWS.items():
        _cudaq_states(kernel, row)
        cudaq.set_target("cuqml", option=option)
        cudaq.set_random_seed(SEED)
        try:
            got = cuqml.get_state_batch(kernel, torch.tensor(
                [row] * RANDOM_DRAWS, dtype=dtype, device="cuda")).cpu().numpy()
        except Exception as e:  # noqa: BLE001
            ok = _report(f"{kernel.name}, {option}", False,
                         " ".join(str(e).split())[:120]) and ok
            continue
        ok = _held_to_cudaq(f"{kernel.name}, {option}", got, kernel, row, certain, bar) and ok
    cudaq.set_target("cuqml")
    return ok


def check_random_state_calls() -> bool:
    """get_state_batch of a kernel that measures part-way, called otherwise than with
    RANDOM_DRAWS identical rows: one row with no batch axis; two rows of different
    arguments in one batch, each half held to its own row's states and counts; a second
    call, which captures nothing; a TorchLayer returning the state, and one returning
    amplitudes, evaluated under ``torch.no_grad()``, held to cudaq.get_state at the layer's
    inputs beside its weight; and, refused by name, the layer in training, an argument that
    requires grad, and a dual. All of it failed or was answered wrong before the change."""
    kernel = gate_on_measured
    row, _ = RANDOM_ROWS[kernel]
    other = [2.1, 0.4, 1.7]
    n = RANDOM_DRAWS
    ok = True
    _cudaq_states(kernel, row)
    _cudaq_states(kernel, other)
    cudaq.set_target("cuqml")
    surface = cuqml._torch
    capture, said = surface._capture, []
    surface._capture = lambda *a, **k: said.append(k.get("state", False)) or capture(*a, **k)
    try:
        fresh = cudaq.kernel(kernel.kernelFunction)
        one = cuqml.get_state_batch(fresh, torch.tensor(row, device="cuda"))
        first = list(said)
        said.clear()
        cudaq.set_random_seed(SEED)
        got = cuqml.get_state_batch(fresh, torch.tensor([row] * n + [other] * n,
                                                        device="cuda")).cpu().numpy()
        second = list(said)
    finally:
        surface._capture = capture
    groups, _ = _cudaq_states(kernel, row)
    d = float(np.abs(one.cpu().numpy()[None, :] - groups).max(axis=1).min())
    ok = _report("measured part-way: one row", tuple(one.shape) == (4,) and d < TOL,
                 f"shape {tuple(one.shape)}, {d:.1e} from the nearest of CUDA-Q's states") and ok
    ok = _report("measured part-way: kept", first.count(True) == 2 and not second,
                 f"the first call captured {first.count(False)} times as cudaq.sample runs "
                 f"it and {first.count(True)} as cudaq.get_state does; the second, "
                 f"{len(second)} times") and ok
    ok = _held_to_cudaq("two rows in one batch: the first", got[:n], kernel, row, False,
                        TOL) and ok
    ok = _held_to_cudaq("two rows in one batch: the second", got[n:], kernel, other, False,
                        TOL) and ok

    x = torch.tensor([row[:2]] * n, device="cuda")
    for amplitudes, index in ((None, None), (["10", "00", "11", "01"], [1, 0, 3, 2])):
        layer = cuqml.TorchLayer(kernel, 1, amplitudes=amplitudes,
                                 init=lambda w: w.fill_(row[2])).cuda()
        name = "a TorchLayer's " + ("state" if amplitudes is None else "amplitudes")
        cudaq.set_random_seed(SEED)
        with torch.no_grad():
            out = layer(x)
        got = torch.view_as_complex(out.reshape(n, -1, 2).contiguous()).cpu().numpy()
        ok = _held_to_cudaq(f"{name}, under no_grad", got, kernel, row, False, TOL,
                            index) and ok
    for label, kind, call, names in (
            ("a TorchLayer in training", RuntimeError, lambda: layer(x[:2]),
             ("cuqml.get_state_batch", "projection", "gradient")),
            ("an argument that requires grad", RuntimeError,
             lambda: cuqml.get_state_batch(kernel, torch.tensor(
                 [row], device="cuda", requires_grad=True)),
             ("cuqml.get_state_batch", "projection", "gradient")),
            ("a dual", NotImplementedError, lambda: _dual_state(kernel, row),
             ("cuqml.get_state_batch", "projection", "forward-mode"))):
        try:
            call()
            ok = _report(f"measured part-way: {label}", False, "it did not raise") and ok
        except kind as e:
            msg = " ".join(str(e).split())
            missing = [n for n in names if n not in msg]
            ok = _report(f"measured part-way: {label}", not missing,
                         f"missing {missing}" if missing else msg[:66] + "...") and ok
    return ok


def _dual_state(kernel, row: list[float]):
    """get_state_batch of ``kernel`` handed a dual, asking for a tangent by forward mode."""
    import torch.autograd.forward_ad as fwAD

    primal = torch.tensor([row], device="cuda")
    with fwAD.dual_level():
        return cuqml.get_state_batch(kernel, fwAD.make_dual(primal, torch.ones_like(primal)))


def check_empty_batch_measured() -> bool:
    """get_state_batch of an empty batch of a kernel that measures, part-way, last or in a
    kernel it calls, at fp32 and fp64: answered as a kernel that does not measure is, with
    no row.

    CUDA-Q has no batch to hold this to, so the same call of a kernel of as many qubits
    that measures nothing is the reference. The collapse viewed each row's state with a
    size left for torch to work out, which no element of an empty batch gives, and raised
    torch's own reshape error.
    """
    ok = True
    try:
        for option, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            cudaq.set_target("cuqml", option=option)
            plain = cuqml.get_state_batch(rare_on_zero_unmeasured,
                                          torch.empty(0, 1, dtype=dtype, device="cuda"))
            for label, kernel in (("measured part-way", gate_on_measured),
                                  ("measured last", one_measured_last),
                                  ("measured in a called kernel", other_after_called)):
                empty = torch.empty(0, len(RANDOM_ROWS[kernel][0]), dtype=dtype, device="cuda")
                try:
                    got = cuqml.get_state_batch(kernel, empty)
                    same = got.shape == plain.shape and got.dtype == plain.dtype
                    said = f"{tuple(got.shape)} {got.dtype}"
                except Exception as e:  # noqa: BLE001
                    same, said = False, " ".join(str(e).split())[:80]
                ok = _report(f"an empty batch, {label}" + ", fp64" * (option == "fp64"), same,
                             f"{said}; measuring nothing, {tuple(plain.shape)} "
                             f"{plain.dtype}") and ok
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_switched_off_refusals() -> bool:
    """A measurement CUDA-Q's check sees, in a branch a captured value switches off: the
    two refusals of such a kernel say what is true of it. cudaq.get_state collapses
    nothing there -- the premise, one state at three calls -- so they say why the kernel
    is read as one that measures, and that a state it returns may be a projection.

    They said the kernel measures and its state is a random projection, or the state a
    measurement collapses it to, which is untrue of this one.
    """
    row, _ = RANDOM_ROWS[switched_off]
    cudaq.set_target(REFERENCE)
    thrice = [np.array(cudaq.get_state(switched_off, row), dtype=complex) for _ in range(3)]
    steady = max(float(np.abs(thrice[0] - again).max()) for again in thrice[1:])
    ok = _report("switched off: premise", steady < 1e-12,
                 f"cudaq.get_state is one state at three calls, {steady:.1e} apart")
    written = "as it is written: a branch that a captured value switches off is read with the rest"
    try:
        for target, kind, grad, names in (
                ("cuqml", RuntimeError, True, ("cuqml.get_state_batch", written,
                                               "may be a random projection")),
                ("cuqml-tensornet", NotImplementedError, False,
                 ("cuqml.get_state_batch", written, "may hand back the state a measurement "
                  "collapses it to", "holds no state to collapse"))):
            cudaq.set_target(target)
            try:
                cuqml.get_state_batch(switched_off, torch.tensor([row], device="cuda",
                                                                 requires_grad=grad))
                msg, missing = "it did not raise", list(names)
            except kind as e:
                msg = " ".join(str(e).split())
                missing = [n for n in names if n not in msg]
            ok = _report(f"switched off: refused, {target}", not missing,
                         f"missing {missing}" if missing else msg[:66] + "...") and ok
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_called_measurement_refused() -> bool:
    """An expectation of a kernel that calls one that measures, which CUDA-Q's check of the
    kernel it is handed does not see: refused by name, by observe_batch on both targets and
    by a TorchLayer with observables -- once cudaq.observe on qpp-cpu is seen to answer it,
    collapsing the state call by call, so that its value is not one value from one call to
    the next. A batched expectation was that of the circuit with nothing collapsed."""
    z0 = cudaq.spin.z(0)
    cases = [gate_on_called_measured, called_last]
    ok = True
    cudaq.set_target(REFERENCE)
    cudaq.set_random_seed(SEED)
    for kernel in cases:
        values = [cudaq.observe(kernel, z0, RANDOM_ROWS[kernel][0]).expectation()
                  for _ in range(20)]
        apart = max(values) - min(values)
        ok = _report(f"{kernel.name}, observed: premise", apart > 0.5,
                     f"cudaq.observe answers it, its 20 values {apart:.2f} apart") and ok
    names = ("calls 'called_mz', which measures", "without the measurement")
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            calls = [(f"{kernel.name}, observe_batch",
                      lambda k=kernel: cuqml.observe_batch(
                          k, z0, torch.tensor([RANDOM_ROWS[k][0]], device="cuda")),
                      "cuqml.observe_batch") for kernel in cases]
            calls.append((f"{gate_on_called_measured.name}, a TorchLayer",
                          lambda: cuqml.TorchLayer(gate_on_called_measured, 1, [z0]).cuda()(
                              torch.tensor([[1.3, 0.9]], device="cuda")), "cuqml.TorchLayer"))
            for label, call, what in calls:
                try:
                    call()
                    ok = _report(f"{label}, {target}: refused", False, "it was answered") and ok
                except NotImplementedError as e:
                    msg = " ".join(str(e).split())
                    missing = [n for n in (what, *names) if n not in msg]
                    ok = _report(f"{label}, {target}: refused", not missing,
                                 f"missing {missing}" if missing else msg[:60] + "...") and ok
                except Exception as e:  # noqa: BLE001
                    ok = _report(f"{label}, {target}: refused", False,
                                 f"{type(e).__name__}: {' '.join(str(e).split())[:60]}") and ok
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_called_measurement_switched_off() -> bool:
    """A kernel whose called kernel holds a measurement that never runs -- switched off by
    a value the callee captured, or by the argument the kernel passes it, and so beside an
    angle read as an argument negated -- answered by every call, on both targets and at
    both precisions, as CUDA-Q answers it: observe_batch and a TorchLayer with observables
    held to cudaq.observe, get_state_batch with an argument that requires grad held to
    cudaq.get_state on the state vector, and get_state_batch and a TorchLayer's amplitudes
    held to it on the tensor network. The premise: cudaq.get_state is one state at three
    calls, cudaq.observe one value at two.

    Switched on, the same kernels are refused by name by an expectation, and collapsed
    where they measure by get_state_batch on the state vector, held to cudaq.get_state's
    random states as ``check_random_states`` holds them; the tensor network refuses their
    state, there being none to collapse.

    Switched by a value that follows the row, it is refused by get_state_batch,
    observe_batch and sample_batch on both targets, at every one of BUILDS builds, naming
    the branch in the called kernel: one circuit cannot be every row's, as for any branch
    on an argument. The premise is CUDA-Q's: cudaq.observe answers the row where the
    measurement is off with one value, and the row where it is on with several.

    A called kernel's measurement was read from its IR as it is written, and these were
    refused on all five paths, though nothing in them is ever measured.
    """
    global TOLD_CALLED
    row = [1.25, 0.75]  # exact at fp32, so that a layer's weight is the row's at fp64
    h = cudaq.spin.z(0) + 0.5 * cudaq.spin.x(1) + 0.3 * cudaq.spin.z(0) * cudaq.spin.z(1)
    basis = ["00", "10", "01", "11"]  # in the order of the state's own amplitudes
    ok = True
    try:
        for kernel in (calls_told, calls_maybe, told_beside_undone):
            cudaq.set_target(REFERENCE)
            thrice = [np.array(cudaq.get_state(kernel, row), dtype=complex) for _ in range(3)]
            twice = [cudaq.observe(kernel, h, row).expectation() for _ in range(2)]
            steady = max(max(float(np.abs(thrice[0] - again).max()) for again in thrice[1:]),
                         abs(twice[0] - twice[1]))
            ok = _report(f"{kernel.name}: premise", steady < 1e-12,
                         f"cudaq.get_state one state at three calls and cudaq.observe one "
                         f"value at two, {steady:.1e} apart") and ok
            want = torch.from_numpy(thrice[0])
            for option, dtype, bar in (("fp32", torch.float32, TOL),
                                       ("fp64", torch.float64, TOL_FP64)):
                for target in ("cuqml", "cuqml-tensornet"):
                    cudaq.set_target(target, option=option)
                    x = torch.tensor([row], dtype=dtype, device="cuda")
                    far, said = {}, []
                    try:
                        far["observe_batch"] = abs(
                            float(cuqml.observe_batch(kernel, h, x)[0]) - twice[0])
                        layer = cuqml.TorchLayer(kernel, 1, [h], init=lambda w: w.fill_(
                            row[1])).cuda().to(dtype)
                        far["TorchLayer"] = abs(float(layer(x[:, :1])[0, 0]) - twice[0])
                        if target == "cuqml":
                            grad = x.clone().requires_grad_()
                            psi = cuqml.get_state_batch(kernel, grad)
                            psi.abs().pow(2)[:, 0].sum().backward()
                            if grad.grad is None or not bool(grad.grad.isfinite().all()):
                                said.append("no gradient reached the argument")
                            far["get_state_batch, grad"] = float(
                                (psi[0].detach().cpu().to(torch.complex128) - want).abs().max())
                        else:
                            got = cuqml.get_state_batch(kernel, x).amplitudes(basis)
                            far["get_state_batch"] = float(
                                (got[0].cpu().to(torch.complex128) - want).abs().max())
                            amps = cuqml.TorchLayer(kernel, 1, amplitudes=basis, init=(
                                lambda w: w.fill_(row[1]))).cuda().to(dtype)(x[:, :1])
                            got = torch.view_as_complex(amps.reshape(1, -1, 2).contiguous())
                            far["TorchLayer, amplitudes"] = float(
                                (got[0].cpu().to(torch.complex128) - want).abs().max())
                    except Exception as e:  # noqa: BLE001
                        said.append(" ".join(str(e).split())[:90])
                    said += [f"{path} {d:.1e}" for path, d in far.items() if d >= bar]
                    ok = _report(f"{kernel.name}, answered, {target}"
                                 + ", fp64" * (option == "fp64"), not said,
                                 "; ".join(said) or "; ".join(
                                     f"{path} {d:.1e}" for path, d in far.items()) + " from CUDA-Q")
        TOLD_CALLED = True
        for kernel, callee in ((calls_told, "told_mz"), (calls_maybe_on, "maybe_mz")):
            names = (f"calls '{callee}', which measures", "without the measurement")
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                x = torch.tensor([row], device="cuda")
                missing = []
                for what, call in (
                        ("cuqml.observe_batch", lambda: cuqml.observe_batch(kernel, h, x)),
                        ("cuqml.TorchLayer", lambda: cuqml.TorchLayer(kernel, 1, [h]).cuda()(
                            x[:, :1]))):
                    try:
                        call()
                        missing.append(f"{what} answered")
                    except NotImplementedError as e:
                        msg = " ".join(str(e).split())
                        missing += [n for n in (what, *names) if n not in msg]
                ok = _report(f"{kernel.name}, switched on: refused, {target}", not missing,
                             f"missing {missing}" if missing else
                             "observe_batch and a TorchLayer, by name") and ok
            for option, dtype, bar in (("fp32", torch.float32, TOL),
                                       ("fp64", torch.float64, TOL_FP64)):
                _cudaq_states(kernel, row)
                cudaq.set_target("cuqml", option=option)
                cudaq.set_random_seed(SEED)
                try:
                    got = cuqml.get_state_batch(kernel, torch.tensor(
                        [row] * RANDOM_DRAWS, dtype=dtype, device="cuda")).cpu().numpy()
                except Exception as e:  # noqa: BLE001
                    ok = _report(f"{kernel.name}, switched on, {option}", False,
                                 " ".join(str(e).split())[:120]) and ok
                    continue
                ok = _held_to_cudaq(f"{kernel.name}, switched on, {option}", got, kernel, row,
                                    False, bar) and ok
            cudaq.set_target("cuqml-tensornet")
            try:
                cuqml.get_state_batch(kernel, torch.tensor([row], device="cuda"))
                msg = "it was answered"
            except NotImplementedError as e:
                msg = " ".join(str(e).split())
            missing = [n for n in (names[0], "holds no state to collapse") if n not in msg]
            ok = _report(f"{kernel.name}, switched on, its state: refused, cuqml-tensornet",
                         not missing, f"missing {missing}" if missing else msg[:60] + "...") and ok
        cudaq.set_target(REFERENCE)
        cudaq.set_random_seed(SEED)
        spread = [max(values) - min(values) for values in (
            [cudaq.observe(calls_maybe_by_row, h, by_row).expectation() for _ in range(20)]
            for by_row in BY_ROW)]
        ok = _report("calls_maybe_by_row: premise", spread[0] < 1e-12 and spread[1] > 0.5,
                     f"cudaq.observe is one value at twenty calls of {BY_ROW[0]}, "
                     f"{spread[0]:.1e} apart, and {spread[1]:.2f} apart at {BY_ROW[1]}") and ok
        names = ("('cc.if' in 'maybe_mz', which it calls)", "depends on the value of an argument")
        rows = torch.tensor(BY_ROW, device="cuda")
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            missing, msg = [], ""
            for _ in range(BUILDS):
                built = cudaq.kernel(calls_maybe_by_row.kernelFunction)
                for what, call in (
                        ("get_state_batch", lambda: cuqml.get_state_batch(built, rows)),
                        ("observe_batch", lambda: cuqml.observe_batch(built, h, rows)),
                        ("sample_batch", lambda: cuqml.sample_batch(built, rows, shots_count=8))):
                    try:
                        call()
                        missing.append(f"{what} answered")
                    except ValueError as e:
                        msg = " ".join(str(e).split())
                        missing += [f"{what}: {n}" for n in names if n not in msg]
                    except Exception as e:  # noqa: BLE001
                        missing.append(f"{what}: {type(e).__name__}")
            ok = _report(f"calls_maybe_by_row, by the row: refused, {target}", not missing,
                         f"missing {missing[:3]}" if missing else
                         f"3 calls at each of {BUILDS} builds; {msg[:60]}...") and ok
    finally:
        TOLD_CALLED = False
        cudaq.set_target("cuqml")
    return ok


def check_called_measurement_changing_nothing() -> bool:
    """A called kernel's measurement that runs and changes nothing CUDA-Q returns: of a
    qubit certain to read 1, of a fresh qubit the called kernel takes, and of a qubit in a
    product state with the one observed. The premise is CUDA-Q's: cudaq.observe on
    qpp-cpu answers each with one value at twelve calls, and cudaq.get_state the first two
    with one state at RANDOM_DRAWS calls, the third with more.

    Each is refused all the same, by name: by observe_batch and a TorchLayer with
    observables on both targets, and the first two by get_state_batch with an argument
    that requires grad on the state vector and by get_state_batch on the tensor network.
    A called kernel's measurement that runs is refused for an expectation whatever it
    changes, as cudaq.observe's check refuses one written inline: capture records that it
    runs, not what it changes. These rows hold that decision where it costs most:
    cudaq.observe answers each, and so did the expectations here, right, before a called
    kernel's measurement was read.
    """
    row = [0.7, 1.1]
    h = cudaq.spin.z(0) + 0.5 * cudaq.spin.x(1) + 0.3 * cudaq.spin.z(0) * cudaq.spin.z(1)
    cases = [(certain_called, "called_mz", h, True),
             (fresh_ancilla, "ancilla_mz", h, True),
             (product_called, "called_mz", cudaq.spin.z(0), False)]
    ok = True
    try:
        for kernel, callee, observable, one_state in cases:
            cudaq.set_target(REFERENCE)
            cudaq.set_random_seed(SEED)
            values = [cudaq.observe(kernel, observable, row).expectation() for _ in range(12)]
            apart = max(values) - min(values)
            groups, _ = _cudaq_states(kernel, row)
            ok = _report(f"{kernel.name}: premise",
                         apart < 1e-12 and (len(groups) == 1) == one_state,
                         f"cudaq.observe one value at twelve calls, {apart:.1e} apart; "
                         f"cudaq.get_state {len(groups)} state(s)") and ok
            names = (f"calls '{callee}', which measures",)
            x = torch.tensor([row], device="cuda")
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                calls = [("cuqml.observe_batch", NotImplementedError,
                          lambda: cuqml.observe_batch(kernel, observable, x),
                          "without the measurement"),
                         ("cuqml.TorchLayer", NotImplementedError,
                          lambda: cuqml.TorchLayer(kernel, 1, [observable]).cuda()(x[:, :1]),
                          "without the measurement")]
                if one_state and target == "cuqml":
                    grad = x.clone().requires_grad_()
                    calls.append(("cuqml.get_state_batch", RuntimeError,
                                  lambda: cuqml.get_state_batch(kernel, grad),
                                  "may be a random projection"))
                elif one_state:
                    calls.append(("cuqml.get_state_batch", NotImplementedError,
                                  lambda: cuqml.get_state_batch(kernel, x),
                                  "holds no state to collapse"))
                for what, kind, call, why in calls:
                    try:
                        call()
                        missing = ["it was answered"]
                    except kind as e:
                        msg = " ".join(str(e).split())
                        missing = [n for n in (what, *names, why) if n not in msg]
                    except Exception as e:  # noqa: BLE001
                        missing = [type(e).__name__]
                    ok = _report(f"{kernel.name}, {what[6:]}: refused, {target}", not missing,
                                 f"missing {missing}" if missing else msg[:60] + "...") and ok
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_observe_feedback() -> bool:
    """A kernel that branches on a measurement result is refused as the call beside it
    refuses it: in ``cudaq.observe``'s words where the call is an expectation value and
    ``cudaq.observe`` has words for the kernel, as a kernel that only measures is, and by
    the call's own name everywhere else. What that refusal says to do instead is then
    done, against CUDA-Q.

    Capture runs the kernel through ``cudaq.sample``, and CUDA-Q's refusal there -- that
    ``cudaq.sample`` no longer supports such a kernel -- was what every batched call
    said: words about a call its caller never made. ``cudaq.observe`` has none for a
    branch inside a kernel the kernel calls -- it runs that one, down whichever branch
    the one shot took -- so there the expectation calls refuse by name too.
    """
    row = BATCH[0]
    # The branch certain to be taken, then certain not to be: no statistics in what follows.
    certain = [[np.pi, row[1], 0.0, row[3]], [0.0, row[1], 0.0, row[3]]]
    z2 = cudaq.spin.z(2)
    cudaq.set_target(REFERENCE)
    said = {}
    for kernel in (feedback, feedback_called):
        try:
            cudaq.observe(kernel, HAMILTONIAN, row)
            said[kernel.name] = None
        except RuntimeError as e:
            said[kernel.name] = " ".join(str(e).split())
    if said["feedback"] is None:
        return _report("a kernel that branches on mz", False,
                       "cudaq.observe accepted it, so there is nothing to match")
    taken = [cudaq.run(feedback_returned, r, shots_count=16) for r in certain]
    deferred = [cudaq.observe(feedback_deferred, z2, r).expectation() for r in certain + BATCH]

    cudaq.set_target("cuqml")
    x = torch.tensor([row], dtype=torch.float32, device="cuda")
    problems = []
    for kernel in (feedback, feedback_called):
        for name, given, words, call in (
                ("cuqml.observe_batch", "", said[kernel.name],
                 lambda: cuqml.observe_batch(kernel, HAMILTONIAN, x)),
                ("cuqml.TorchLayer", " with observables", said[kernel.name],
                 lambda: cuqml.TorchLayer(kernel, 2, OBSERVABLES).cuda()(x[:, :2])),
                ("cuqml.get_state_batch", "", None,
                 lambda: cuqml.get_state_batch(kernel, x)),
                ("cuqml.sample_batch", "", None,
                 lambda: cuqml.sample_batch(kernel, x, shots_count=8)),
                ("cuqml.sample_batch", " under explicit_measurements", None,
                 lambda: cuqml.sample_batch(kernel, x, shots_count=8,
                                            explicit_measurements=True)),
                ("cuqml.TorchLayer", " without", None,
                 lambda: cuqml.TorchLayer(kernel, 2).cuda()(x[:, :2]))):
            label = f"{name}{given} on '{kernel.name}'"
            try:
                call()
                problems.append(f"{label}: accepted")
                continue
            except Exception as e:  # noqa: BLE001
                kind, msg = type(e), " ".join(str(e).split())
            if words is not None:
                # Word for word, as check_observe_measured holds a kernel that only measures.
                if kind is not RuntimeError or msg != words:
                    problems.append(f"{label}: not cudaq.observe's words: "
                                    f"{kind.__name__}: {msg[:50]}")
                continue
            missing = [n for n in (name, f"'{kernel.name}' branches on a measurement",
                                   "captures one circuit", "return what it measures",
                                   'cudaq.run on the "cuqml" target',
                                   "control the later gate") if n not in msg]
            if kind is not NotImplementedError:
                problems.append(f"{label}: raised {kind.__name__}: {msg[:40]}")
            elif missing:
                problems.append(f"{label}: does not name {missing}")
            if "cudaq.sample" in msg or "cudaq::sample" in msg:
                problems.append(f"{label}: speaks of cudaq.sample, which nobody called")

    # Instead, for shots: the kernel returning what it measures, through cudaq.run.
    ran = [cudaq.run(feedback_returned, r, shots_count=16) for r in certain]
    if not (all(taken[0]) and not any(taken[1])):
        problems.append(f"{REFERENCE}'s cudaq.run is not certain where it was meant to be")
    if ran != taken:
        problems.append(f"cudaq.run on cuqml does not take the branch {REFERENCE} takes")
    # Instead, for values: the measurement deferred, which is the branch cudaq.run took.
    values = cuqml.observe_batch(feedback_deferred, z2, torch.tensor(
        certain + BATCH, dtype=torch.float32, device="cuda")).tolist()
    d = max(abs(v - want) for v, want in zip(values, deferred))
    if d > TOL:
        problems.append(f"the deferred measurement is {d:.1e} from cudaq.observe")
    if any(abs(v - (1 - 2 * sum(t) / len(t))) > TOL for v, t in zip(values, taken)):
        problems.append("the deferred measurement is not the branch cudaq.run took")
    return _report("a kernel that branches on mz", not problems,
                   "; ".join(problems) if problems
                   else f"cudaq.observe's words where it has them, by name elsewhere; "
                        f"instead, cudaq.run and the deferred measurement: {d:.1e}")


def _noise_model() -> cudaq.NoiseModel:
    """Depolarizing noise after every rotation and entangler ``ansatz`` applies."""
    model = cudaq.NoiseModel()
    for gate in ("ry", "rz", "rx"):
        model.add_all_qubit_channel(gate, cudaq.DepolarizationChannel(0.02))
    model.add_all_qubit_channel("x", cudaq.Depolarization2(0.02), num_controls=1)
    return model


def check_noise_model_refused(params: torch.Tensor, inputs: torch.Tensor) -> bool:
    """While CUDA-Q holds a noise model every batched call refuses by name, on both
    targets, a kernel captured before the model as one first seen under it; and once the
    model is unset the same calls answer as they did.

    The plugin refuses noise where a kernel runs through CUDA-Q, which a batched call
    does only to capture it. A program already captured never ran through CUDA-Q again,
    so under a model it answered, with the noiseless values. ``density-matrix-cpu`` is
    here for one thing: to show the model is real, by how far it moves ``<H>`` -- which
    is how far off those answers were. ``cudaq.observe``'s own refusal on these targets,
    the plugin's, had no check either, so it is held here too.

    A model comes to be held three ways. ``cudaq.set_noise`` sets it. A ``cudaq.observe``
    handed ``noise_model=`` leaves it set, since the plugin refuses that call and CUDA-Q
    0.16 unsets a model only on the way out of one that returned; under it CUDA-Q's own
    next call is refused too, which is why these calls are. And so does a ``cudaq.run``,
    which points CUDA-Q at a copy gone by the time the call has raised -- as the model of
    that ``cudaq.observe`` is once nothing else owns it. Asking CUDA-Q's Python binding
    for a model that is no longer there ends the process: when the object it hands back
    is released, or, if it never is, when the next model is made where the dead one was.
    So the refusal is held there as well, and a model made after it.
    """
    model = _noise_model()      # kept alive to the end: CUDA-Q holds a pointer to it
    cudaq.set_target("density-matrix-cpu")
    clean = np.array([cudaq.observe(ansatz, HAMILTONIAN, row).expectation()
                      for row in BATCH])
    noisy = np.array([cudaq.observe(ansatz, HAMILTONIAN, row, noise_model=model).expectation()
                      for row in BATCH])
    moved = float(np.abs(noisy - clean).max())
    problems = []
    if moved < 10 * TOL:
        problems.append(f"the model moves <H> by only {moved:.1e}, so it shows nothing")

    def layer(kernel):
        return cuqml.TorchLayer(kernel, len(WEIGHTS), OBSERVABLES,
                                init=lambda w: w.copy_(torch.tensor(WEIGHTS))).cuda()

    def sample(kernel):
        cudaq.set_random_seed(SEED)
        return cuqml.sample_batch(kernel, params, shots_count=64)

    calls = (
        ("cuqml.observe_batch", lambda k: cuqml.observe_batch(k, HAMILTONIAN, params)),
        ("cuqml.get_state_batch",
         lambda k: cuqml.get_state_batch(k, params).amplitudes(LAYER_AMPLITUDES)),
        ("cuqml.sample_batch", sample),
        ("cuqml.TorchLayer", lambda k: layer(k)(inputs)),
    )

    def refused(where: str, kernel) -> None:
        """Every call on ``kernel`` refuses by name, saying how a model comes to be held
        and how to be rid of it."""
        for name, call in calls:
            try:
                call(kernel)
                problems.append(f"{where}: {name} answered under the model")
            except RuntimeError as e:
                msg = " ".join(str(e).split())
                if not msg.startswith(f"{name}: a noise model is active") or any(
                        n not in msg for n in ("cudaq.set_noise", "noise_model=",
                                               "cudaq.unset_noise()", "density-matrix-cpu")):
                    problems.append(f"{where}: {name} refused as {msg[:50]}")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{where}: {name} raised {type(e).__name__}")

    def plugin_refuses(where: str, call: str = "observe", **noise) -> None:
        """CUDA-Q's own call, under the model: the plugin's refusal."""
        try:
            if call == "run":
                cudaq.run(feedback_returned, BATCH[0], shots_count=2, **noise)
            else:
                cudaq.observe(ansatz, HAMILTONIAN, BATCH[0], **noise)
            problems.append(f"{where}: cudaq.{call} answered under the model")
        except RuntimeError as e:
            if "cuqml target: noisy simulation is not supported" not in str(e):
                problems.append(f"{where}: cudaq.{call} refused as {str(e)[:50]}")

    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            before = {name: torch.as_tensor(call(ansatz)).detach() for name, call in calls}
            d = float(np.abs(before["cuqml.observe_batch"].cpu().numpy() - clean).max())
            if d > TOL:
                problems.append(f"{target}: with no model, {d:.1e} from density-matrix-cpu")

            def answers_as_before(where: str) -> None:
                for name, call in calls:
                    if not torch.equal(torch.as_tensor(call(ansatz)).detach(), before[name]):
                        problems.append(f"{where}: {name} answers differently, the model unset")
                one = abs(cudaq.observe(ansatz, HAMILTONIAN, BATCH[0]).expectation() - clean[0])
                if one > TOL:
                    problems.append(f"{where}: cudaq.observe {one:.1e} off, the model unset")

            cudaq.set_noise(model)
            try:
                refused(f"{target}, a kernel captured", ansatz)
                refused(f"{target}, a kernel first seen", unseen)
                plugin_refuses(target)
            finally:
                cudaq.unset_noise()
            answers_as_before(target)
            # The kernel refused on first sight is captured now, and is the same circuit.
            late = cuqml.observe_batch(unseen, HAMILTONIAN, params)
            d = float((late - before["cuqml.observe_batch"]).abs().max())
            if d > TOL:
                problems.append(f"{target}: the kernel first seen under the model, "
                                f"captured once it is unset, is {d:.1e} off")

            for by, owner in (("observe", "alive"), ("observe", "collected"),
                              ("run", "alive")):
                where = f"{target}, left by cudaq.{by}, its model {owner}"
                left = _noise_model()
                plugin_refuses(where, by, noise_model=left)
                if owner == "collected":
                    del left
                    gc.collect()
                try:
                    # On the captured kernel alone, and CUDA-Q's own call only where the
                    # model is still there: anything run through CUDA-Q is handed it.
                    refused(where, ansatz)
                    if (by, owner) == ("observe", "alive"):
                        plugin_refuses(where)
                finally:
                    cudaq.unset_noise()
                answers_as_before(where)
    finally:
        cudaq.set_target("cuqml")
    return _report("a noise model is refused", not problems,
                   "; ".join(problems) if problems
                   else f"4 calls x 2 targets by name: set, on a kernel captured and first "
                        f"seen; left by a refused cudaq.observe, its model alive and "
                        f"collected, and by a refused cudaq.run; it moves <H> by "
                        f"{moved:.1e}; unset, the same answers")


@cudaq.kernel
def flips(theta: list[float]):
    """``rx(theta[i])`` on qubit ``i`` alone: at angles of 0 and pi, a basis state."""
    q = cudaq.qvector(4)
    for i in range(4):
        rx(theta[i], q[i])


#: Basis states of four qubits, each a different state read from the far end, so that a key
#: or an index taken in the wrong direction names another one.
FLIPPED = ([1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1])


def check_key_names_amplitude() -> bool:
    """A key ``cudaq.sample`` prints is the basis state ``amplitude`` takes; the integers
    behind them run opposite ways.

    (At the default flag, which is all this samples at: under ``explicit_measurements=True``
    a key reads the qubits in the order the ``mz`` calls ran, and
    ``check_explicit_key_order`` holds that one against CUDA-Q.)

    Both read qubit 0 first, so the key of a kernel that measures every qubit is the
    argument that asks for its own amplitude -- on CUDA-Q, which is seen first, and here.
    What differs is the pair of integers: ``sample_batch`` packs qubit 0 into an outcome's
    most significant bit, as the key reads, and the state's index holds it in its least, as
    ``cudaq.get_state``'s does, so an outcome used as an index reads another amplitude.
    Every row is a basis state that is a different one read backwards, so neither direction
    can pass for the other.
    """
    rows = [[np.pi * bit for bit in bits] for bits in FLIPPED]
    cudaq.set_target(REFERENCE)
    keys, problems = [], []
    for bits, row in zip(FLIPPED, rows):
        counts = dict(cudaq.sample(flips, row, shots_count=20).items())
        key = next(iter(counts))
        keys.append(key)
        # The premise, seen rather than assumed: one key, reading qubit 0 first, which is
        # the argument CUDA-Q's own amplitude accessor takes for that state.
        if (len(counts) != 1 or key != "".join(map(str, bits))
                or abs(abs(cudaq.get_state(flips, row).amplitude(key)) - 1) > TOL):
            problems.append(f"{REFERENCE}: {counts} for qubits {bits}, or its key does not "
                            f"name its own amplitude")

    cudaq.set_target("cuqml")
    params = torch.tensor(rows, dtype=torch.float32, device="cuda")
    out = cuqml.sample_batch(flips, params, shots_count=20)
    psi = cuqml.get_state_batch(flips, params)
    pairs = []
    for r, key in enumerate(keys):
        outcome = int(out[r, 0])
        index = int(torch.as_tensor(psi)[r].abs().argmax())
        pairs.append(f"{outcome} and {index}")
        if bool((out[r] != outcome).any()) or format(outcome, f"0{len(key)}b") != key:
            problems.append(f"row {r}: sample_batch's outcomes are not cudaq.sample's {key}")
        if abs(abs(complex(psi.amplitude(key)[r])) - 1) > TOL:
            problems.append(f"row {r}: amplitude({key!r}) is not the state's one amplitude")
        if index != int(key[::-1], 2) or index == outcome:
            problems.append(f"row {r}: outcome {outcome} and state index {index} are not "
                            f"each other's bits reversed")
    return _report("a key names its amplitude", not problems, "; ".join(problems) or
                   f"{len(keys)} basis states, on {REFERENCE} and here: keys "
                   f"{', '.join(keys)}; outcome and state index, bit-reversed: "
                   f"{'; '.join(pairs)}")


#: The order ``flips_out_of_order``'s ``mz`` calls run in: ascending nowhere.
MZ_ORDER = (2, 0, 3, 1)


@cudaq.kernel
def flips_out_of_order(theta: list[float]):
    """``flips``, every qubit measured, in ``MZ_ORDER``."""
    q = cudaq.qvector(4)
    for i in range(4):
        rx(theta[i], q[i])
    mz(q[2])
    mz(q[0])
    mz(q[3])
    mz(q[1])


def _in_qubit_order(key: str) -> str:
    """A key read in ``MZ_ORDER``, with each character put back at its qubit."""
    bits = [""] * len(key)
    for position, qubit in enumerate(MZ_ORDER):
        bits[qubit] = key[position]
    return "".join(bits)


def check_explicit_key_order() -> bool:
    """Under ``explicit_measurements=True`` a key reads the qubits in the order the ``mz``
    calls ran, so it is the basis state ``amplitude`` takes only once put back in qubit
    order -- on CUDA-Q, which is seen first, and here.

    ``check_key_names_amplitude`` holds the default flag, where a key reads qubit 0 first
    whatever order the ``mz`` calls ran in. This holds the other one, on a kernel that
    measures every qubit out of ascending order: the flagged key is the state's bits in
    ``MZ_ORDER``, asks for another basis state's amplitude as it stands, and for the
    state's own once each character is put back at its qubit. The default key of the same
    kernel still names the state.
    """
    rows = [[np.pi * bit for bit in bits] for bits in FLIPPED]
    cudaq.set_target(REFERENCE)
    keys, problems = [], []
    for bits, row in zip(FLIPPED, rows):
        counts = dict(cudaq.sample(flips_out_of_order, row, shots_count=20,
                                   explicit_measurements=True).items())
        key = next(iter(counts))
        keys.append(key)
        state = cudaq.get_state(flips, row)
        # The premise, seen rather than assumed: one key, the bits in the order the mz
        # calls ran, which CUDA-Q's own amplitude accessor takes for another state.
        if (len(counts) != 1 or key != "".join(str(bits[q]) for q in MZ_ORDER)
                or abs(state.amplitude(key)) > TOL
                or abs(abs(state.amplitude(_in_qubit_order(key))) - 1) > TOL):
            problems.append(f"{REFERENCE}: {counts} for qubits {bits}, or its key names "
                            f"its own amplitude as it stands")

    cudaq.set_target("cuqml")
    params = torch.tensor(rows, dtype=torch.float32, device="cuda")
    plain = cuqml.sample_batch(flips_out_of_order, params, shots_count=20)
    flagged = cuqml.sample_batch(flips_out_of_order, params, shots_count=20,
                                 explicit_measurements=True)
    psi = cuqml.get_state_batch(flips, params)
    for r, (bits, key) in enumerate(zip(FLIPPED, keys)):
        if plain.most_probable()[r] != "".join(map(str, bits)):
            problems.append(f"row {r}: the default key is not the state's bits, qubit 0 first")
        if flagged.most_probable()[r] != key or bool((flagged[r] != int(key, 2)).any()):
            problems.append(f"row {r}: sample_batch's flagged outcomes are not "
                            f"cudaq.sample's {key}")
        if abs(complex(psi.amplitude(key)[r])) > TOL:
            problems.append(f"row {r}: amplitude({key!r}) is the state's amplitude, though "
                            f"the key reads the qubits in the order {MZ_ORDER}")
        if abs(abs(complex(psi.amplitude(_in_qubit_order(key))[r])) - 1) > TOL:
            problems.append(f"row {r}: the key put back in qubit order does not name the "
                            f"state's one amplitude")
    return _report("a flagged key, in mz order", not problems, "; ".join(problems) or
                   f"{len(keys)} basis states, mz order {MZ_ORDER}, on {REFERENCE} and "
                   f"here: flagged keys {', '.join(keys)}, each naming its state once in "
                   f"qubit order: {', '.join(_in_qubit_order(k) for k in keys)}")


@cudaq.kernel
def one_wire(theta: list[float]):
    """As many rotations in a row on one wire as it is given angles -- RY, RZ and RX by
    turns, which do not commute -- and a CNOT that carries the wire's state onto a second."""
    q = cudaq.qvector(2)
    for i in range(len(theta)):
        if i % 3 == 0:
            ry(theta[i], q[0])
        elif i % 3 == 1:
            rz(theta[i], q[0])
        else:
            rx(theta[i], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def wire_by_wire(theta: list[float]):
    """Thirty-six rotations in a row on each of three wires, one wire after another with
    no gate between, and then a CNOT chain."""
    q = cudaq.qvector(3)
    for w in range(3):
        for i in range(36):
            if i % 3 == 0:
                ry(theta[36 * w + i], q[w])
            elif i % 3 == 1:
                rz(theta[36 * w + i], q[w])
            else:
                rx(theta[36 * w + i], q[w])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])


#: How many rotations in a row: what the state vector's fused same-wire kernel carries in
#: one launch, one more, a one-qubit re-uploading circuit of twelve layers of three, two
#: launches full, one more than that, and a remainder past them.
RUNS = (32, 33, 36, 64, 65, 70)
#: Past the CNOT the two qubits hold the wire's state between them, and these three terms
#: read its Z, its X and its Y.
ONE_WIRE = (cudaq.spin.z(0) + 0.5 * cudaq.spin.x(0) * cudaq.spin.x(1)
            - 0.3 * cudaq.spin.x(0) * cudaq.spin.y(1))
WIRES = (cudaq.spin.z(0) * cudaq.spin.z(2) + 0.5 * cudaq.spin.x(0) * cudaq.spin.x(1)
         - 0.3 * cudaq.spin.y(1) * cudaq.spin.x(2) + 0.2 * cudaq.spin.y(2))


def _rotations_against_cudaq(kernel, h, widths: tuple[int, ...]) -> tuple[list[str], str]:
    """``kernel`` at two rows of each width, at fp32 and at fp64: the amplitudes against
    cudaq.get_state, the value against cudaq.observe and the adjoint's gradient against
    cudaq.gradients.ParameterShift -- exact for the bare angle of a rotation, and blind
    to how this engine launches one -- all on qpp-cpu. What disagreed, and the largest
    differences. Leaves "cuqml" selected."""
    generator = torch.Generator().manual_seed(11)
    rows = {n: (torch.rand(2, n, generator=generator, dtype=torch.float64) * 2 - 1) * np.pi
            for n in widths}
    problems, worst = [], {}
    try:
        cudaq.set_target(REFERENCE)
        want = {}
        for n, block in rows.items():
            def objective(row):
                return cudaq.observe(kernel, h, row).expectation()
            lists = block.tolist()
            want[n] = (np.array([np.array(cudaq.get_state(kernel, row), dtype=complex)
                                 for row in lists]),
                       np.array([objective(row) for row in lists]),
                       np.array([cudaq.gradients.ParameterShift().compute(
                           row, objective, objective(row)) for row in lists]))
        for option, dtype, tol in (("fp32", torch.float32, TOL), ("fp64", torch.float64, 1e-9)):
            cudaq.set_target("cuqml", option=option)
            for n, block in rows.items():
                theta = block.to(dtype).cuda().requires_grad_()
                try:
                    got = cuqml.observe_batch(kernel, h, theta)
                    got.sum().backward()
                    psi = cuqml.get_state_batch(kernel, theta.detach())
                except Exception as e:  # noqa: BLE001
                    problems.append(f"{option}, {n}: {' '.join(str(e).split())[:70]}")
                    continue
                d = tuple(float(np.abs(mine.detach().cpu().numpy() - theirs).max())
                          for mine, theirs in zip((psi, got, theta.grad), want[n]))
                if not max(d) <= tol:
                    problems.append(f"{option}, {n}: state {d[0]:.1e}, value {d[1]:.1e}, "
                                    f"gradient {d[2]:.1e} off")
                worst[option] = tuple(max(pair) for pair in zip(worst.get(option, d), d))
    finally:
        cudaq.set_target("cuqml")
    return problems, "; ".join(f"{o} {w[0]:.1e}, {w[1]:.1e}, {w[2]:.1e}"
                               for o, w in worst.items())


def check_long_run_on_one_wire() -> bool:
    """A run of rotations standing alone on one wire, longer than one launch carries, is
    the run CUDA-Q applies: the state, the value and the gradient, at fp32 and at fp64.

    The state vector hands consecutive rotations on a wire, with no rotation on another
    wire beside them, to one kernel, which carries 32. Such a run of 33 was refused: a
    one-qubit data re-uploading circuit of twelve layers did not run. It is now cut into
    as many launches as it takes, and every length here is held to CUDA-Q.
    """
    problems, worst = _rotations_against_cudaq(one_wire, ONE_WIRE, RUNS)
    return _report("a long run on one wire", not problems, "; ".join(problems) or
                   f"{', '.join(map(str, RUNS))} rotations in a row: state, value, "
                   f"gradient {worst}")


def check_long_runs_wire_by_wire() -> bool:
    """Long runs of rotations on neighbouring wires, written wire by wire, are the runs
    CUDA-Q applies.

    With a rotation on another wire beside it a run goes into a layer, whose kernel takes
    a run of any length; such a circuit ran before a lone long run did, and the cut that
    lets the lone one run comes after the layer is made, so as to leave this one what it
    was. Nothing held it to CUDA-Q past 32 rotations a wire. This does.
    """
    problems, worst = _rotations_against_cudaq(wire_by_wire, WIRES, (108,))
    return _report("long runs, wire by wire", not problems, "; ".join(problems) or
                   f"36 rotations in a row on each of 3 wires: state, value, gradient "
                   f"{worst}")


#: What the gates of the two kernels below act on: h on the first wire and four rotations
#: at unequal fixed angles, so that every wire is in a state of its own and a control
#: taken for another qubit, or a target for a control, changes the amplitudes.
@cudaq.kernel
def spread_wires(q: cudaq.qview):
    h(q[0]); ry(0.7, q[1]); rx(1.1, q[2]); ry(1.9, q[3]); rx(0.4, q[4])


@cudaq.kernel
def under_controls(theta: list[float]):
    """rx, ry, rz and r1 under two, three and four controls, u3 under one and under two,
    each at an angle of its own from the arguments: the controls out of ascending order,
    and one of them firing on |0> in the last two gates."""
    q = cudaq.qvector(5)
    spread_wires(q)
    rx.ctrl(theta[0], q[3], q[0], q[1]); ry.ctrl(theta[1], q[4], q[2], q[0])
    rz.ctrl(theta[2], q[1], q[0], q[3]); r1.ctrl(theta[3], q[2], q[4], q[1])
    rx.ctrl(theta[4], q[3], q[0], q[4], q[1]); ry.ctrl(theta[5], q[4], q[2], q[0], q[3])
    rz.ctrl(theta[6], q[1], q[0], q[3], q[2]); r1.ctrl(theta[7], q[2], q[4], q[1], q[0])
    rx.ctrl(theta[8], q[3], q[0], q[4], q[1], q[2])
    ry.ctrl(theta[9], q[4], q[2], q[0], q[3], q[1])
    rz.ctrl(theta[10], q[1], q[0], q[3], q[2], q[4])
    r1.ctrl(theta[11], q[2], q[4], q[1], q[0], q[3])
    u3.ctrl(theta[12], theta[13], theta[14], q[3], q[1])
    u3.ctrl(theta[15], theta[16], theta[17], q[4], q[0], q[2])
    ry.ctrl(theta[18], ~q[2], q[4], q[3])
    u3.ctrl(theta[19], theta[20], theta[21], q[1], ~q[3], q[0])


@cudaq.kernel
def under_controls_fixed(theta: list[float]):
    """Gates of ``under_controls`` at angles written into the kernel, between two angles
    that are arguments: under two controls and under four, and a u3 under one."""
    q = cudaq.qvector(5)
    spread_wires(q)
    ry(theta[0], q[2])
    rx.ctrl(0.83, q[3], q[0], q[1]); r1.ctrl(-1.27, q[2], q[4], q[1])
    rz.ctrl(0.61, q[1], q[0], q[3], q[2], q[4])
    u3.ctrl(1.15, -0.44, 0.72, q[3], q[1])
    rz(theta[1], q[1])


@cudaq.kernel
def body_with_angles(q: cudaq.qview, theta: list[float]):
    ry(theta[0], q[0]); u3(theta[1], theta[2], theta[3], q[1])
    rz.ctrl(theta[4], q[0], q[1]); r1(theta[5], q[0])


@cudaq.kernel
def control_of_a_kernel(theta: list[float]):
    """cudaq.control: how a kernel meets these gates without writing one. Every gate of
    the body gains the two outer controls, which sit either side of its qubits: its
    rotation, its u3 and its phase come under two, its controlled rotation under three."""
    q = cudaq.qvector(4)
    h(q[3]); ry(1.9, q[0]); ry(0.6, q[1]); ry(1.2, q[2])
    cudaq.control(body_with_angles, [q[3], q[0]], q[1:3], theta)


#: Every wire in X, Y and Z, so that no gate's target goes unread.
CONTROLS_H = (0.5 * cudaq.spin.z(0) * cudaq.spin.z(1) + 0.3 * cudaq.spin.x(2)
              - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(3)
              + 0.4 * cudaq.spin.x(0) * cudaq.spin.y(2) * cudaq.spin.z(3)
              + 0.6 * cudaq.spin.x(4) * cudaq.spin.z(0) + 0.1 * cudaq.spin.y(4))


def check_rotations_under_controls() -> bool:
    """A rotation under two controls or more, and u3 under one or more, at angles the
    kernel is given, is the gate CUDA-Q applies -- in every row of a batch.

    The state vector refused these in a batched call: it held such a gate in the one
    matrix CUDA-Q attaches. It takes an angle per row now, so each call that reads them is
    held to CUDA-Q row by row. The amplitudes against cudaq.get_state, phase included: a
    phase under a control is relative, and u3 and r1 are built there with none dropped.
    The value against cudaq.observe, in a batch, in a batch of one row, and for one
    vector with no batch axis. TorchLayer's column against cudaq.observe at its weights.
    The same gates at fixed angles, each the one matrix it was. A kernel under
    cudaq.control, whose every gate comes under the outer controls. And cudaq.get_state
    on this target, which applies each gate from its matrix as it did, against qpp-cpu
    still.
    """
    generator = torch.Generator().manual_seed(23)
    rows = (torch.rand(3, 22, generator=generator, dtype=torch.float64) * 2 - 1) * np.pi
    lists = rows.tolist()
    n_inputs = 14
    worst = {}
    try:
        cudaq.set_target(REFERENCE)
        states = np.array([np.array(cudaq.get_state(under_controls, row), dtype=complex)
                           for row in lists])
        values = np.array([cudaq.observe(under_controls, CONTROLS_H, row).expectation()
                           for row in lists])
        fixed_states = np.array([np.array(cudaq.get_state(under_controls_fixed, row[:2]),
                                          dtype=complex) for row in lists])
        fixed_values = np.array([cudaq.observe(under_controls_fixed, CONTROLS_H, row[:2])
                                 .expectation() for row in lists])
        layered = np.array([cudaq.observe(under_controls, CONTROLS_H,
                                          row[:n_inputs] + lists[0][n_inputs:])
                            .expectation() for row in lists])
        control_states = np.array([np.array(cudaq.get_state(control_of_a_kernel, row[:6]),
                                            dtype=complex) for row in lists])
        control_values = np.array([cudaq.observe(control_of_a_kernel, HAMILTONIAN, row[:6])
                                   .expectation() for row in lists])

        cudaq.set_target("cuqml")
        theta = rows.float().cuda()
        psi = cuqml.get_state_batch(under_controls, theta)
        worst["state"] = float(np.abs(psi.cpu().numpy() - states).max())
        got = cuqml.observe_batch(under_controls, CONTROLS_H, theta)
        worst["value"] = float(np.abs(got.cpu().numpy() - values).max())
        one = cuqml.observe_batch(under_controls, CONTROLS_H, theta[1:2])
        single = cuqml.observe_batch(under_controls, CONTROLS_H, theta[2])
        shapes = (tuple(got.shape), tuple(one.shape), tuple(single.shape))
        worst["a batch of one"] = abs(float(one[0]) - values[1])
        worst["one vector"] = abs(float(single) - values[2])
        one = cuqml.get_state_batch(under_controls, theta[1:2])
        worst["state, a batch of one"] = float(np.abs(one.cpu().numpy() - states[1:2]).max())
        layer = cuqml.TorchLayer(
            under_controls, 22 - n_inputs, [CONTROLS_H],
            init=lambda w: w.copy_(theta[0, n_inputs:])).cuda()
        out = layer(theta[:, :n_inputs]).detach().cpu().numpy()[:, 0]
        worst["TorchLayer"] = float(np.abs(out - layered).max())
        fixed = theta[:, :2]
        worst["fixed angles, state"] = float(np.abs(cuqml.get_state_batch(
            under_controls_fixed, fixed).cpu().numpy() - fixed_states).max())
        worst["fixed angles, value"] = float(np.abs(cuqml.observe_batch(
            under_controls_fixed, CONTROLS_H, fixed).cpu().numpy() - fixed_values).max())
        worst["cudaq.control, state"] = float(np.abs(cuqml.get_state_batch(
            control_of_a_kernel, theta[:, :6]).cpu().numpy() - control_states).max())
        worst["cudaq.control, value"] = float(np.abs(cuqml.observe_batch(
            control_of_a_kernel, HAMILTONIAN, theta[:, :6]).cpu().numpy()
            - control_values).max())
        own = np.array([np.array(cudaq.get_state(under_controls, row), dtype=complex)
                        for row in lists])
        worst["cudaq.get_state here"] = float(np.abs(own - states).max())
    finally:
        cudaq.set_target("cuqml")
    ok = max(worst.values()) < TOL and shapes == ((3,), (1,), ())
    return _report("rotations under controls", ok, f"shapes {shapes}; max |cuqml - cudaq| "
                   + ", ".join(f"{d:.1e} ({what})" for what, d in worst.items()))


def main() -> int:
    print(f"reference simulator: {REFERENCE}")
    expectations, mixed, diagonal, states, (layer_values, layer_states) = references()
    print(f"  <H> over {len(BATCH)} rows: "
          f"{', '.join(f'{e:.6f}' for e in expectations)}\n")

    cudaq.set_target("cuqml")
    params = torch.tensor(BATCH, dtype=torch.float32, device="cuda")
    inputs = torch.tensor([row[:2] for row in BATCH], dtype=torch.float32, device="cuda")

    print("cuqml:")
    checks = [
        lambda: check_observe(params, expectations),
        lambda: check_observe_mixed(params, mixed),
        lambda: check_observe_diagonal(params, diagonal),
        lambda: check_observe_single(params, expectations),
        lambda: check_get_state(params, states),
        lambda: check_get_state_single(params, states),
        lambda: check_get_state_phase(params),
        lambda: check_state_matches_observe(params, expectations),
        lambda: check_layer_observables(inputs, layer_values),
        lambda: check_layer_state(inputs, layer_states),
        lambda: check_layer_amplitudes(inputs, layer_states),
        check_layer_amplitude_refusals,
        check_layer_state_diff_method,
        check_observe_measured,
        check_get_state_measured,
        check_certain_outcome_at_fp32,
        check_rare_outcome_at_fp32,
        lambda: check_random_states("fp32"),
        lambda: check_random_states("fp64"),
        check_random_state_calls,
        check_empty_batch_measured,
        check_switched_off_refusals,
        check_called_measurement_refused,
        check_called_measurement_switched_off,
        check_called_measurement_changing_nothing,
        check_measured_refuses_grad,
        lambda: check_shots_default_is_exact(params, expectations),
        check_shots_distribution,
        check_shots_rows_independent,
        check_shots_refusals,
        lambda: check_shots_non_positive_is_exact(params),
        lambda: check_amplitude(params, states),
        lambda: check_amplitudes(params),
        lambda: check_basis_states_strict(params),
        lambda: check_to_numpy(params),
        lambda: check_sample_expectation(params),
        lambda: check_explicit_measurements(params),
        check_observe_feedback,
        lambda: check_noise_model_refused(params, inputs),
        check_key_names_amplitude,
        check_explicit_key_order,
        check_long_run_on_one_wire,
        check_long_runs_wire_by_wire,
        check_rotations_under_controls,
    ]
    failures = 0
    for check in checks:
        try:
            failures += not check()
        except Exception as e:  # noqa: BLE001
            failures += 1
            _report("raised", False, " ".join(str(e).split())[:150])

    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
