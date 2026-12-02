#!/usr/bin/env python3
"""Gradient correctness for both torch entry points, over both kinds of layer.

Every reference is one of CUDA-Q's own gradient classes, so it shares no code with the
thing under test: ``cudaq.gradients.CentralDifference`` throughout, and
``cudaq.gradients.ParameterShift`` where its two-term rule is valid. Three properties,
each with its own way of being silently wrong:

* **value** — the analytic gradient equals the numerical one;
* **independence** — a batch is B separate data samples, so the gradient of ``sum()``
  must equal the per-row gradients taken one row at a time. A batch axis whose rows have
  leaked into each other still produces plausible numbers;
* **convergence** — an Adam loop through each path actually descends.

Each property is checked over three symbols: ``observe`` and ``get_state`` on a rotation
ansatz, and ``diagonal`` on the RZZ/CPHASE shape a QAOA circuit compiles to. That third
one is not decoration — its adjoint is a negated pass over the state rather than a
per-gate rotation, it went unchecked here, and it was broken.

``get_state`` is differentiated through a linear layer over the real view of the
amplitudes, which is the QML use case and the case that pins down the complex-cotangent
convention; a ``|psi_0|^2`` objective would pass under a wrong conjugation.

``TorchLayer`` is then checked inside a ``Sequential`` with a classical layer on *each*
side, because that is the one property none of the above reaches: a gradient for the layer
in front of the circuit exists only if the chain rule crossed it.

Where torch's compiler stack cannot be loaded on top of CUDA-Q -- a control process finds
out -- an optimiser can be constructed only if cuqml was imported before cudaq. So each
order of the three imports is run in a process of its own: one that can train has to step
as CUDA-Q's gradient says, and one that cannot has to say so by name, not die on a signal.

A fixed gate under controls that no fused layer holds -- CY, CH, a controlled S or T or
its adjoint, X, Y or Z under three controls or four -- runs through one generic kernel, and
the reverse sweep needs a step of its own to carry the adjoint back through it. It had
none, so every angle in front of such a gate came back with the gradient of a circuit
without it. Each is now differentiated through on its own, an angle on every wire either
side of it, from an expectation and from the state, under each way the sweep stores its
states; then four in a row, where a state is replayed through one; and controls of
different polarity, which no kernel reaches, through the circuit builder. And what a
path has no step or kernel for -- an op; within a step, a gate's name, a layer's entry
or a replayed descriptor; in the sweep's seed, a measurement basis -- is checked to stop
it by name rather than be passed over.

A rotation under two controls or more, and u3 under one or more, takes its angle from the
kernel's arguments through the same kernel a controlled rotation does, handed every
control, and the reverse sweep has a step for it. Each -- rx, ry, rz and r1 under two,
three and four controls, u3 under one and under two -- is differentiated in its own angle
and in the angles either side of it: by the adjoint under each way the sweep stores its
states, from an expectation and from the state; by parameter shift, whose rule for the
angle follows the gate's spectrum under controls; against the tensor network's reverse
mode; in a batch of one; in a batch run in slices; and, through the circuit builder,
under controls of different polarity.

Neither the adjoint sweep's gradient nor parameter shift's can be differentiated again, so
every way to one -- a batch run in slices among them -- is checked to refuse a second
derivative by name, with the remedy that fits the call: from the gradient differentiated
directly and from ``torch.autograd.functional.hessian``, which returned zeros. And a first
derivative that keeps its graph is checked to be the plain one, bit for bit.

Forward-mode AD has no rule in the adjoint sweep. Torch refuses a dual tensor in the angles
itself; one in the cotangent -- a gradient taken under a dual weight -- came back without
its tangent, so it is checked refused by name, with parameter shift, which does carry it,
against CUDA-Q beside it; and so are the calls that carry no gradient at all.

    python verify/gradients.py

Exits non-zero if any check fails.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys

import cuqml  # noqa: F401  -- before cudaq; see its module docstring
import cudaq
import numpy as np
import torch

REFERENCE = "qpp-cpu"
TOL = 2e-3

N_PARAMS = 4
N_QUBITS = 3
THETA = [0.31, -0.72, 1.15, 0.44]
BATCH = [THETA, [-1.02, 0.58, -0.27, 2.31], [0.63, 1.41, -1.77, 0.05]]

#: Weights for the classical layer over the amplitudes: fixed, and mixing real with
#: imaginary parts so a dropped conjugation cannot cancel out.
WEIGHTS = np.cos(np.arange(2 << N_QUBITS) * 1.7)


def _fixed(shape: tuple[int, ...], phase: float) -> np.ndarray:
    """A deterministic array, so the reference process builds the same one this does."""
    return np.cos(np.arange(int(np.prod(shape))) * phase + 0.3).reshape(shape)


#: A hybrid model, Linear -> TorchLayer -> Linear, whose every weight is fixed so the two
#: processes agree on the point being differentiated. Two of ``ansatz``'s four angles come
#: from the first Linear and two are the layer's own, so the gradient has to travel
#: *through* the circuit to reach HYBRID_W1 -- which is the property this checks.
HYBRID_X = _fixed((3, 3), 0.9)
HYBRID_W1 = _fixed((2, 3), 1.3)
HYBRID_B1 = _fixed((2,), 2.1)
HYBRID_WQ = _fixed((2,), 0.7)
HYBRID_W2 = _fixed((1, 2), 1.9)
HYBRID_B2 = _fixed((1,), 0.5)
HYBRID_OBS = [cudaq.spin.z(0), cudaq.spin.x(1)]


# A caller-supplied unitary in the middle of a differentiated circuit. Its adjoint is
# the conjugate transpose of a matrix the engine was handed rather than one it knows, so
# the reverse sweep has to carry a gate it cannot name.
cudaq.register_operation("grad_c1q",
                         np.array([1, 1, 1, -1], dtype=complex) / np.sqrt(2.0))
cudaq.register_operation("grad_c2q", np.eye(4, dtype=complex)[[0, 2, 1, 3]].reshape(-1))


@cudaq.kernel
def custom_ansatz(theta: list[float]):
    """Rotations around a custom 1Q and a custom 2Q gate, one of them mid-circuit."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    grad_c1q(q[2])
    x.ctrl(q[0], q[1])
    grad_c2q(q[1], q[2])
    rx(theta[2], q[2])
    ry(theta[3], q[1])


@cudaq.kernel
def ansatz(theta: list[float]):
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])


@cudaq.kernel
def inference_ansatz(theta: list[float]):
    """``ansatz`` again, under a name no other check builds: the first call to build its
    program is the one ``check_after_inference_mode`` makes under inference mode."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])


@cudaq.kernel
def measured_ansatz(theta: list[float]):
    """``ansatz``, measured at its end: a state that collapses, and outcomes to draw,
    neither of which carries a gradient."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])
    mz(q)


@cudaq.kernel
def diagonal_ansatz(theta: list[float]):
    """The diagonal layers, which ``ansatz`` above never reaches.

    CNOT-RZ-CNOT is fused into an RZZ diagonal pass and ``r1.ctrl`` into a CPHASE one, so
    these are the two layer classes whose adjoint is a negated pass over the state rather
    than a per-gate rotation. They had no gradient check: this ansatz is the QAOA shape,
    and its absence let the adjoint sweep call a raising stub for both classes.
    """
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); h(q[2])
    x.ctrl(q[0], q[1]); rz(theta[0], q[1]); x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2]); rz(theta[1], q[2]); x.ctrl(q[1], q[2])
    r1.ctrl(theta[2], q[0], q[2])
    rx(theta[3], q[0])


@cudaq.kernel
def same_wire_ansatz(theta: list[float]):
    """Consecutive rotations on ONE wire, plus a ``u3``, which lowers to three of them.

    Neither shape had a gradient check. Both compile to a ``FusedSameWireOp``, and a bare
    one had no branch in the per-op sweep at all -- so every parameter in a run came back
    with a zero gradient unless the fused C++ sweep happened to be the chosen strategy.
    """
    q = cudaq.qvector(3)
    h(q[2])
    rz(theta[0], q[0])
    ry(theta[1], q[0])
    u3(theta[2], theta[3], 0.41, q[1])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])


@cudaq.kernel
def ctrl_rot_ansatz(theta: list[float]):
    """Controlled rotations, whose generators have three distinct eigenvalues {0, +-1/2}.

    The two-term shift rule is wrong for these -- and ``cudaq.gradients.ParameterShift``
    applies it anyway, so it is not a valid reference here. No other verify circuit
    contains one, which would leave the four-term rule untested.
    """
    q = cudaq.qvector(3)
    h(q[0])
    ry(theta[0], q[1])
    cry(theta[1], q[0], q[1])
    crz(theta[2], q[1], q[2])
    crx(theta[3], q[0], q[2])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def phased_ansatz(theta: list[float]):
    """``r1`` and ``u3``, which cuqml runs a global phase away from CUDA-Q's matrix.

    The phase is a function of their angles, so read through the amplitudes it is part
    of the gradient: restoring it as a constant leaves out its derivative, which no
    expectation value shows.
    """
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); h(q[2])
    r1(theta[0], q[0])
    u3(theta[1], theta[2], theta[3], q[1])
    x.ctrl(q[0], q[2])
    r1(0.29, q[2])


@cudaq.kernel
def layered(theta: list[float]):
    """Layers whose gates read one angle each, on a state that spans many blocks.

    Sixteen qubits, two layers of RY then RZ and a CNOT chain. Every gate keeps its own
    parameter, so CUDA-Q's parameter shift is exact for each; the angles below tie each
    layer to one value, the way a variational ansatz often shares them.
    """
    q = cudaq.qvector(16)
    for layer in range(2):
        for w in range(16):
            ry(theta[layer * 32 + w], q[w])
        for w in range(16):
            rz(theta[layer * 32 + 16 + w], q[w])
        for w in range(15):
            x.ctrl(q[w], q[w + 1])


LAYERED_H = (sum(cudaq.spin.z(w) * cudaq.spin.z((w + 1) % 16) for w in range(16))
             + sum(0.5 * cudaq.spin.x(w) for w in range(16)))
#: One angle per layer -- RY, RZ, RY, RZ -- rounded to the fp32 the engine computes in, so
#: the reference sees exactly the angles cuqml does.
LAYERED_THETA = [float(np.float32(a)) for a in (0.40591, 0.74796, 0.359404, 0.980392)
                 for _ in range(16)]


HAMILTONIAN = (
    0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
    + 0.3 * cudaq.spin.x(0)
    - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(2)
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


# -- one fixed gate under controls per kernel, an angle on every wire either side of it --
#
# The angles behind the gate reach the observable directly; the ones in front reach it
# only through the gate, so their gradient is right only if the reverse sweep carried the
# adjoint back through it. Five qubits, so that four controls fit. The last kernel holds
# four such gates in a row, for the reason its docstring gives.

@cudaq.kernel
def angles_in(q: cudaq.qview, theta: list[float]):
    for w in range(5):
        rx(theta[w], q[w])


@cudaq.kernel
def angles_out(q: cudaq.qview, theta: list[float]):
    for w in range(5):
        ry(theta[5 + w], q[w])


@cudaq.kernel
def through_cy(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(q[0], q[1]); angles_out(q, theta)


@cudaq.kernel
def through_ch(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); h.ctrl(q[3], q[0]); angles_out(q, theta)


@cudaq.kernel
def through_cs(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); s.ctrl(q[1], q[4]); angles_out(q, theta)


@cudaq.kernel
def through_ct(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); t.ctrl(q[2], q[1]); angles_out(q, theta)


# CUDA-Q spells neither sdg.ctrl nor tdg.ctrl; the adjoint of a controlled S or T is how a
# kernel reaches them, and it arrives as sdg or tdg under that control.

@cudaq.kernel
def controlled_s(control: cudaq.qubit, target: cudaq.qubit):
    s.ctrl(control, target)


@cudaq.kernel
def controlled_t(control: cudaq.qubit, target: cudaq.qubit):
    t.ctrl(control, target)


@cudaq.kernel
def through_csdg(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); cudaq.adjoint(controlled_s, q[0], q[2]); angles_out(q, theta)


@cudaq.kernel
def through_ctdg(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); cudaq.adjoint(controlled_t, q[4], q[3]); angles_out(q, theta)


@cudaq.kernel
def through_negated_cy(theta: list[float]):
    """A control that fires on |0>, which CUDA-Q hands over as an X either side of CY."""
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(~q[0], q[1]); angles_out(q, theta)


@cudaq.kernel
def through_negated_ccy(theta: list[float]):
    """Two controls of which the second fires on |0>, so the polarities differ and which
    control each belongs to shows."""
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(q[0], ~q[2], q[1]); angles_out(q, theta)


@cudaq.kernel
def through_ccx(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); x.ctrl(q[0], q[1], q[2]); angles_out(q, theta)


@cudaq.kernel
def through_ccy(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(q[1], q[3], q[2]); angles_out(q, theta)


@cudaq.kernel
def through_ccy_unordered(theta: list[float]):
    """The controls listed out of ascending order, which the generic kernel is handed as
    they are listed, by the forward and by the reverse step alike."""
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(q[3], q[1], q[2]); angles_out(q, theta)


@cudaq.kernel
def through_ccz(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); z.ctrl(q[2], q[4], q[0]); angles_out(q, theta)


@cudaq.kernel
def through_cccx(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); x.ctrl(q[0], q[1], q[2], q[3]); angles_out(q, theta)


@cudaq.kernel
def through_cccy(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); y.ctrl(q[0], q[2], q[4], q[1]); angles_out(q, theta)


@cudaq.kernel
def through_cccz(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); z.ctrl(q[1], q[2], q[3], q[0]); angles_out(q, theta)


@cudaq.kernel
def through_ccccx(theta: list[float]):
    q = cudaq.qvector(5)
    angles_in(q, theta); x.ctrl(q[0], q[1], q[2], q[3], q[4]); angles_out(q, theta)


@cudaq.kernel
def through_several(theta: list[float]):
    """Four of them in a row. A kernel holding one compiles to three ops, and a sweep that
    keeps checkpoints then keeps one in front of each; this one compiles to six, a
    checkpoint in front of every second, so the state in front of its closing rotations
    is rebuilt by replaying the gate before them."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    y.ctrl(q[0], q[1]); h.ctrl(q[3], q[0]); t.ctrl(q[2], q[4]); x.ctrl(q[0], q[1], q[2], q[3])
    angles_out(q, theta)


#: (gate, kernel, the ops the compiler must give it). X and Z under two controls are CCX and
#: CCZ, with a step of their own; every other row takes the generic multi-controlled path,
#: and a row that stopped compiling to its ops would no longer be checking that path.
CONTROLLED = (
    ("y, 1 control", through_cy, "MultiControlledOp[Y]"),
    ("h, 1 control", through_ch, "MultiControlledOp[H]"),
    ("s, 1 control", through_cs, "MultiControlledOp[S]"),
    ("t, 1 control", through_ct, "MultiControlledOp[T]"),
    ("sdg, 1 control", through_csdg, "MultiControlledOp[Sdg]"),
    ("tdg, 1 control", through_ctdg, "MultiControlledOp[Tdg]"),
    ("y, 1 negated control", through_negated_cy, "MultiControlledOp[Y]"),
    ("y, 2 controls, 1 negated", through_negated_ccy, "MultiControlledOp[Y]"),
    ("x, 2 controls", through_ccx, "ThreeQubitOp[CCX]"),
    ("y, 2 controls", through_ccy, "MultiControlledOp[Y]"),
    ("y, 2 controls out of order", through_ccy_unordered, "MultiControlledOp[Y]"),
    ("z, 2 controls", through_ccz, "ThreeQubitOp[CCZ]"),
    ("x, 3 controls", through_cccx, "MultiControlledOp[X]"),
    ("y, 3 controls", through_cccy, "MultiControlledOp[Y]"),
    ("z, 3 controls", through_cccz, "MultiControlledOp[Z]"),
    ("x, 4 controls", through_ccccx, "MultiControlledOp[X]"),
    ("y, h, t and x, in a row", through_several,
     "MultiControlledOp[Y] MultiControlledOp[H] MultiControlledOp[T] MultiControlledOp[X]"),
)

#: (what is held, the controls and the polarities ``Circuit.mcu`` is given, the kernel that
#: writes the same gate with ``~q``). The second has two controls of different polarity:
#: with one control, or with every polarity the same, a step that handed the kernel the
#: polarities in another order than the controls would give the same gradient. The third
#: is the second with its controls listed out of ascending order, where each polarity has
#: to move with its control.
POLARITIES = (
    ("a control held at |0>", [0], [0], through_negated_cy),
    ("1 of 2 controls held at |0>", [0, 2], [1, 0], through_negated_ccy),
    ("the same two, out of order", [2, 0], [0, 1], through_negated_ccy),
)

#: Every wire in X, Y and Z, so that no gate's target goes unread.
CONTROLLED_H = (
    0.5 * cudaq.spin.z(0) * cudaq.spin.z(1)
    + 0.3 * cudaq.spin.x(2)
    - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(3)
    + 0.4 * cudaq.spin.x(0) * cudaq.spin.y(2) * cudaq.spin.z(3)
    + 0.6 * cudaq.spin.x(4) * cudaq.spin.z(0)
    + 0.1 * cudaq.spin.y(4)
)
#: Three rows of ten angles, wide enough that every control fires with some weight.
CONTROLLED_BATCH = (2.0 * _fixed((3, 10), 1.3)).tolist()
#: ``WEIGHTS``, over five qubits' amplitudes.
CONTROLLED_WEIGHTS = np.cos(np.arange(2 << 5) * 1.7)


# ---- rotations under controls, at angles the kernel is given ---------------------------
#
# Written as the fixed gates above are, an angle on every wire either side, and with the
# controls out of ascending order. The angle of each gate under test is the kernel's own
# argument, past the ten of the two layers.

@cudaq.kernel
def rotated_two(theta: list[float]):
    """rx, ry, rz and r1, each under two controls."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    rx.ctrl(theta[10], q[3], q[0], q[1]); ry.ctrl(theta[11], q[4], q[2], q[0])
    rz.ctrl(theta[12], q[1], q[0], q[3]); r1.ctrl(theta[13], q[2], q[4], q[1])
    angles_out(q, theta)


@cudaq.kernel
def rotated_three(theta: list[float]):
    """rx, ry, rz and r1, each under three controls."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    rx.ctrl(theta[10], q[3], q[0], q[4], q[1]); ry.ctrl(theta[11], q[4], q[2], q[0], q[3])
    rz.ctrl(theta[12], q[1], q[0], q[3], q[2]); r1.ctrl(theta[13], q[2], q[4], q[1], q[0])
    angles_out(q, theta)


@cudaq.kernel
def rotated_four(theta: list[float]):
    """rx, ry, rz and r1, each under four controls: as many as a rotation's kernels
    carry."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    rx.ctrl(theta[10], q[3], q[0], q[4], q[1], q[2])
    ry.ctrl(theta[11], q[4], q[2], q[0], q[3], q[1])
    rz.ctrl(theta[12], q[1], q[0], q[3], q[2], q[4])
    r1.ctrl(theta[13], q[2], q[4], q[1], q[0], q[3])
    angles_out(q, theta)


@cudaq.kernel
def rotated_u3(theta: list[float]):
    """u3 under one control, and under two of which the first fires on |0>."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    u3.ctrl(theta[10], theta[11], theta[12], q[3], q[1])
    u3.ctrl(theta[13], theta[14], theta[15], ~q[4], q[0], q[2])
    angles_out(q, theta)


@cudaq.kernel
def rotated_phases(theta: list[float]):
    """r1 under two, three and four controls, and nothing else under one: every angle's
    generator then has two eigenvalues one apart, so CUDA-Q's own ParameterShift is exact
    for the whole kernel."""
    q = cudaq.qvector(5)
    angles_in(q, theta)
    r1.ctrl(theta[10], q[3], q[0], q[1]); r1.ctrl(theta[11], q[2], q[4], q[1], q[0])
    r1.ctrl(theta[12], q[2], q[4], q[1], q[0], q[3])
    angles_out(q, theta)


@cudaq.kernel
def rotated_ansatz(theta: list[float]):
    """Four angles, as ``ansatz`` has, on a rotation under two controls and a u3 under
    one: the gates of the kernels above, at the width the second-derivative checks use."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry.ctrl(theta[0], q[1], q[0], q[2])
    u3.ctrl(theta[1], theta[2], theta[3], q[2], q[0])


_ROTATIONS = " ".join(f"MultiControlledRotationOp[{gate}]" for gate in ("RX", "RY", "RZ", "PHASE"))

#: (gates, kernel, how many angles it reads, the ops the compiler must give it, whether
#: CUDA-Q's ParameterShift is exact for every one of its angles).
ROTATED = (
    ("rx, ry, rz, r1 under 2 controls", rotated_two, 14, _ROTATIONS, False),
    ("rx, ry, rz, r1 under 3 controls", rotated_three, 14, _ROTATIONS, False),
    ("rx, ry, rz, r1 under 4 controls", rotated_four, 14, _ROTATIONS, False),
    ("u3 under 1 control and under 2", rotated_u3, 16,
     "MultiControlledRotationOp[PHASE] MultiControlledRotationOp[RY]", False),
    ("r1 under 2, 3 and 4 controls", rotated_phases, 13,
     "MultiControlledRotationOp[PHASE]", True),
)
#: Three rows, each kernel reading as many of the sixteen angles as it has. Between 1.8
#: and 3.0, so that every wire is nearer |1> than |0> where the gates begin and four
#: controls fire together with weight enough to show.
ROTATED_BATCH = (2.4 + 0.6 * _fixed((3, 16), 0.7)).tolist()
#: How large the reference gradient in a gate's own angle has to be, in some row, for a
#: missing or misplaced step to show: twenty times the bar it is then compared at.
ROTATED_PREMISE = 20 * TOL


def _report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL':<5} {name:<38} {detail}")
    return ok


# ------------------------------------------------------------- CUDA-Q reference --

def _expectation(theta: list[float]) -> float:
    return cudaq.observe(ansatz, HAMILTONIAN, theta).expectation()


def _mixed_expectation(theta: list[float]) -> float:
    return cudaq.observe(ansatz, MIXED, theta).expectation()


def _diagonal_expectation(theta: list[float]) -> float:
    return cudaq.observe(diagonal_ansatz, HAMILTONIAN, theta).expectation()


def _same_wire_expectation(theta: list[float]) -> float:
    return cudaq.observe(same_wire_ansatz, HAMILTONIAN, theta).expectation()


def _ctrl_rot_expectation(theta: list[float]) -> float:
    return cudaq.observe(ctrl_rot_ansatz, HAMILTONIAN, theta).expectation()


def _custom_expectation(theta: list[float]) -> float:
    return cudaq.observe(custom_ansatz, HAMILTONIAN, theta).expectation()


def _layered_expectation(theta: list[float]) -> float:
    return cudaq.observe(layered, LAYERED_H, theta).expectation()


def _linear_readout(theta: list[float], kernel=ansatz) -> float:
    """The scalar the torch path computes, from CUDA-Q's own amplitudes."""
    psi = np.array(cudaq.get_state(kernel, theta), dtype=complex)
    return float(np.stack([psi.real, psi.imag], axis=-1).reshape(-1) @ WEIGHTS)


def _controlled_expectation(kernel):
    return lambda theta: cudaq.observe(kernel, CONTROLLED_H, theta).expectation()


def _controlled_readout(kernel):
    """``_linear_readout`` for one of the five-qubit kernels."""
    def readout(theta: list[float]) -> float:
        psi = np.array(cudaq.get_state(kernel, theta), dtype=complex)
        return float(np.stack([psi.real, psi.imag], axis=-1).reshape(-1)
                     @ CONTROLLED_WEIGHTS)
    return readout


def _reference_gradient(objective, theta: list[float]) -> list[float]:
    """CUDA-Q's own central difference, not one written here.

    A hand-rolled loop only encodes the author's belief about a step size, and CUDA-Q
    ships the exact mapping. In fp64 its h=1e-4 has truncation ~1e-8 and roundoff ~1e-12,
    both far under TOL -- measured agreeing with the loop this replaced to 4.0e-08.
    """
    return list(cudaq.gradients.CentralDifference().compute(
        theta, objective, objective(theta)))


def _reference_shift(objective, theta: list[float]) -> list[float]:
    """CUDA-Q's parameter shift, for the circuits where its two-term rule is valid."""
    return list(cudaq.gradients.ParameterShift().compute(
        theta, objective, objective(theta)))


def _hybrid_loss(flat: np.ndarray) -> float:
    """The whole Linear -> circuit -> Linear model, computed on CUDA-Q and numpy.

    The same arithmetic the torch model does, sharing none of its code: the circuit's
    angles are the first Linear's outputs followed by the layer's weights, exactly the
    ``[inputs..., weights...]`` vector ``TorchLayer`` builds.
    """
    flat = np.asarray(flat, dtype=float)
    n_w1, n_b1 = HYBRID_W1.size, HYBRID_B1.size
    w1 = flat[:n_w1].reshape(HYBRID_W1.shape)
    b1 = flat[n_w1:n_w1 + n_b1]
    wq = flat[n_w1 + n_b1:]

    z = HYBRID_X @ w1.T + b1
    theta = np.concatenate([z, np.tile(wq, (z.shape[0], 1))], axis=1)
    q = np.array([[cudaq.observe(ansatz, obs, row.tolist()).expectation()
                   for obs in HYBRID_OBS] for row in theta])
    return float((q @ HYBRID_W2.T + HYBRID_B2).sum())


def _hybrid_flat() -> np.ndarray:
    """The parameters the hybrid check differentiates, in one vector."""
    return np.concatenate([HYBRID_W1.reshape(-1), HYBRID_B1, HYBRID_WQ])


def emit_reference() -> int:
    cudaq.set_target(REFERENCE)
    flat = _hybrid_flat()
    json.dump({
        "observe": [_reference_gradient(_expectation, row) for row in BATCH],
        "state": [_reference_gradient(_linear_readout, row) for row in BATCH],
        "phased_state": [_reference_gradient(lambda t: _linear_readout(t, phased_ansatz), row)
                         for row in BATCH],
        "mixed": [_reference_gradient(_mixed_expectation, row) for row in BATCH],
        "diagonal": [_reference_gradient(_diagonal_expectation, row) for row in BATCH],
        "same_wire": [_reference_gradient(_same_wire_expectation, row) for row in BATCH],
        "ctrl_rot": [_reference_gradient(_ctrl_rot_expectation, row) for row in BATCH],
        "custom": [_reference_gradient(_custom_expectation, row) for row in BATCH],
        # CUDA-Q's own parameter shift, twice: where its two-term rule is valid it is the
        # direct API match, and where it is not it is the divergence this file records.
        "observe_shift": [_reference_shift(_expectation, row) for row in BATCH],
        "ctrl_rot_shift": [_reference_shift(_ctrl_rot_expectation, row) for row in BATCH],
        # Exact here: every gate of `layered` is a single-parameter rotation of its own.
        "layered": _reference_shift(_layered_expectation, LAYERED_THETA),
        "hybrid": _reference_gradient(_hybrid_loss, list(flat)),
        # Each fixed gate under controls, from an expectation and from the state.
        "controlled_observe": {
            kernel.name: [_reference_gradient(_controlled_expectation(kernel), row)
                          for row in CONTROLLED_BATCH] for _, kernel, _ in CONTROLLED},
        "controlled_state": {
            kernel.name: [_reference_gradient(_controlled_readout(kernel), row)
                          for row in CONTROLLED_BATCH] for _, kernel, _ in CONTROLLED},
        # The values themselves and the amplitudes behind them, as (real, imaginary) pairs:
        # what a batch run in slices, or admitted by the budget, is compared with.
        "observe_value": [_expectation(row) for row in BATCH],
        "amplitudes": [np.array(cudaq.get_state(ansatz, row), dtype=complex)
                       .view(float).reshape(-1, 2).tolist() for row in BATCH],
    }, sys.stdout)
    return 0


def reference() -> dict:
    done = subprocess.run([sys.executable, __file__, "--reference"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"reference process failed:\n{done.stderr[-800:]}")
    return json.loads(done.stdout)


# ------------------------------------------------------------------- objectives --

def _observe_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(ansatz, HAMILTONIAN, params)


def _mixed_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(ansatz, MIXED, params)


def _diagonal_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(diagonal_ansatz, HAMILTONIAN, params)


def _same_wire_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(same_wire_ansatz, HAMILTONIAN, params)


def _ctrl_rot_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(ctrl_rot_ansatz, HAMILTONIAN, params)


def _custom_loss(params: torch.Tensor) -> torch.Tensor:
    return cuqml.observe_batch(custom_ansatz, HAMILTONIAN, params)


def _shift_loss(kernel):
    """The same expectation, differentiated by the parameter-shift rule instead."""
    return lambda p: cuqml.observe_batch(kernel, HAMILTONIAN, p,
                                         diff_method="parameter-shift")


def _state_loss(params: torch.Tensor, kernel=ansatz) -> torch.Tensor:
    psi = cuqml.get_state_batch(kernel, params)
    weights = torch.as_tensor(WEIGHTS, dtype=psi.real.dtype, device=psi.device)
    return torch.view_as_real(psi).flatten(1) @ weights


def _state_one(params: torch.Tensor, kernel=ansatz) -> torch.Tensor:
    """``_state_loss`` for a single parameter vector, where psi has no batch axis."""
    psi = cuqml.get_state_batch(kernel, params)
    weights = torch.as_tensor(WEIGHTS, dtype=psi.real.dtype, device=psi.device)
    return torch.view_as_real(psi).reshape(-1) @ weights


def _controlled_state_loss(params: torch.Tensor, kernel) -> torch.Tensor:
    """``_state_loss`` for one of the five-qubit kernels."""
    psi = cuqml.get_state_batch(kernel, params)
    weights = torch.as_tensor(CONTROLLED_WEIGHTS, dtype=psi.real.dtype, device=psi.device)
    return torch.view_as_real(psi).flatten(1) @ weights


def check_shift_vs_cudaq(expected: dict) -> bool:
    """Against cudaq.gradients.ParameterShift, where CUDA-Q's two-term rule is valid."""
    worst = float(np.abs(_grad(_shift_loss(ansatz), BATCH)
                         - np.array(expected["observe_shift"])).max())
    return _report("parameter-shift vs cudaq", worst < TOL,
                   f"max |cuqml - cudaq.gradients.ParameterShift| = {worst:.2e}")


def check_shift_four_term(expected: dict) -> bool:
    """Controlled rotations: right against CentralDifference, and CUDA-Q is not.

    Two assertions in one, because the second is what stops the first being "fixed" by
    someone making it agree with ParameterShift. cuqml uses the four-term rule here;
    ``cudaq.gradients.ParameterShift`` uses the two-term one on every gate, which those
    generators do not satisfy.
    """
    ref = np.array(expected["ctrl_rot"])
    got = _grad(_shift_loss(ctrl_rot_ansatz), BATCH)
    worst = float(np.abs(got - ref).max())
    cudaq_off = float(np.abs(np.array(expected["ctrl_rot_shift"]) - ref).max())
    ok = worst < TOL and cudaq_off > TOL
    return _report("parameter-shift, four-term", ok,
                   f"cuqml {worst:.2e} vs CentralDifference; "
                   f"cudaq ParameterShift is {cudaq_off:.2e} off, as expected")


def check_shift_matches_adjoint(symbol: str, kernel) -> bool:
    """The two methods are the same gradient by different routes."""
    worst = float(np.abs(_grad(_shift_loss(kernel), BATCH)
                         - _grad(lambda p: cuqml.observe_batch(kernel, HAMILTONIAN, p),
                                 BATCH)).max())
    return _report(f"{symbol}, shift == adjoint", worst < TOL,
                   f"max |parameter-shift - adjoint| = {worst:.2e}")


def check_shift_independence(symbol: str, kernel) -> bool:
    """The folded shift axis must not leak one row's angles into another's gradient."""
    obj = _shift_loss(kernel)
    batched = _grad(obj, BATCH)
    rows = np.stack([_grad(obj, [row])[0] for row in BATCH])
    worst = float(np.abs(batched - rows).max())
    return _report(f"{symbol}, shift rows independent", worst < TOL,
                   f"max |batched - one at a time| = {worst:.2e}")


def check_shift_layer(expected: dict) -> bool:
    """TorchLayer carries the method, and the multi-observable contraction holds."""
    adj = _hybrid_torch_grad("adjoint")
    shift = _hybrid_torch_grad("parameter-shift")
    ref = np.array(expected["hybrid"])
    ok = (np.abs(shift - ref).max() < TOL) and (np.abs(shift - adj).max() < TOL)
    return _report("TorchLayer, parameter-shift", ok,
                   f"vs reference {np.abs(shift - ref).max():.2e}, "
                   f"vs adjoint {np.abs(shift - adj).max():.2e}")


def check_shift_unknown_method() -> bool:
    """An unrecognised method names itself rather than silently picking one."""
    p = torch.tensor([THETA], dtype=torch.float32, device="cuda", requires_grad=True)
    try:
        cuqml.observe_batch(ansatz, HAMILTONIAN, p, diff_method="finite-difference")
        return _report("unknown diff_method raises", False, "it did not raise")
    except ValueError as e:
        msg = " ".join(str(e).split())
        return _report("unknown diff_method raises",
                       "finite-difference" in msg and "parameter-shift" in msg,
                       msg[:70] + "...")


def _grad(objective, rows: list[list[float]]) -> np.ndarray:
    params = torch.tensor(rows, dtype=torch.float32, device="cuda",
                          requires_grad=True)
    objective(params).sum().backward()
    return params.grad.cpu().numpy()


# ----------------------------------------------------------------------- checks --

def check_single(symbol: str, objective, expected: list[float]) -> bool:
    params = torch.tensor(THETA, dtype=torch.float32, device="cuda",
                          requires_grad=True)
    objective(params).backward()
    worst = float(np.abs(params.grad.cpu().numpy() - np.array(expected)).max())
    return _report(f"{symbol}, single vector", worst < TOL,
                   f"max |analytic - central diff| = {worst:.2e}")


def check_batched(symbol: str, objective, expected: list[list[float]]) -> bool:
    worst = float(np.abs(_grad(objective, BATCH) - np.array(expected)).max())
    return _report(f"{symbol}, batched", worst < TOL,
                   f"max |analytic - central diff| = {worst:.2e}")


def check_after_inference_mode(expected: list[list[float]]) -> bool:
    """A program first built under torch.inference_mode still serves a gradient.

    The first call builds and keeps the kernel's program, index tensors with it. Built
    under inference mode they were inference tensors, which autograd cannot save, so every
    call after it that differentiated failed. So ``ansatz``, under a name nothing else
    builds, is called first under inference mode and then differentiated, against CUDA-Q.
    """
    with torch.inference_mode():
        cuqml.observe_batch(inference_ansatz, HAMILTONIAN,
                            torch.tensor(BATCH, dtype=torch.float32, device="cuda"))
    return check_batched("after a first call under inference mode",
                         lambda p: cuqml.observe_batch(inference_ansatz, HAMILTONIAN, p),
                         expected)


def check_independence(symbol: str, objective) -> bool:
    batched = _grad(objective, BATCH)
    rows = np.stack([_grad(objective, [row])[0] for row in BATCH])
    worst = float(np.abs(batched - rows).max())
    return _report(f"{symbol}, batch == row by row", worst < 1e-5,
                   f"max |batched - one at a time| = {worst:.2e}")


def check_convergence(symbol: str, objective) -> bool:
    torch.manual_seed(0)
    params = torch.randn(4, N_PARAMS, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([params], lr=0.1)
    first = last = None
    for _ in range(60):
        opt.zero_grad()
        loss = objective(params).sum()
        loss.backward()
        opt.step()
        last = float(loss.detach())
        first = last if first is None else first
    return _report(f"{symbol}, Adam descends", last < first - 0.1,
                   f"{first:.4f} -> {last:.4f} over 60 steps")


def _hybrid_model(diff_method: str = "adjoint") -> torch.nn.Module:
    """``Linear -> TorchLayer -> Linear``, pinned to the reference's weights."""
    lin1 = torch.nn.Linear(HYBRID_W1.shape[1], HYBRID_W1.shape[0])
    layer = cuqml.TorchLayer(ansatz, HYBRID_WQ.size, HYBRID_OBS,
                            init=lambda w: w.copy_(torch.from_numpy(HYBRID_WQ)),
                            diff_method=diff_method)
    lin2 = torch.nn.Linear(HYBRID_W2.shape[1], HYBRID_W2.shape[0])
    with torch.no_grad():
        lin1.weight.copy_(torch.from_numpy(HYBRID_W1))
        lin1.bias.copy_(torch.from_numpy(HYBRID_B1))
        lin2.weight.copy_(torch.from_numpy(HYBRID_W2))
        lin2.bias.copy_(torch.from_numpy(HYBRID_B2))
    return torch.nn.Sequential(lin1, layer, lin2).cuda()


def _hybrid_torch_grad(diff_method: str) -> np.ndarray:
    """The Sequential's flat gradient, under one differentiation method."""
    model = _hybrid_model(diff_method)
    x = torch.tensor(HYBRID_X, dtype=torch.float32, device="cuda")
    model(x).sum().backward()
    return np.concatenate([model[0].weight.grad.cpu().numpy().reshape(-1),
                           model[0].bias.grad.cpu().numpy().reshape(-1),
                           model[1].weights.grad.cpu().numpy().reshape(-1)])


def check_hybrid(expected: list[float]) -> bool:
    """The gradient through a Sequential, against central differences on CUDA-Q.

    The claim being measured is that backward reaches the classical layer *in front of*
    the circuit: HYBRID_W1's gradient exists only if the chain rule crossed the quantum
    layer, so a circuit that differentiated only its own weights would fail here while
    passing every other check in this file.
    """
    model = _hybrid_model()
    x = torch.tensor(HYBRID_X, dtype=torch.float32, device="cuda")
    model(x).sum().backward()
    got = np.concatenate([model[0].weight.grad.cpu().numpy().reshape(-1),
                          model[0].bias.grad.cpu().numpy().reshape(-1),
                          model[1].weights.grad.cpu().numpy().reshape(-1)])
    worst = float(np.abs(got - np.array(expected)).max())
    return _report("TorchLayer in nn.Sequential", worst < TOL,
                   f"max |analytic - central diff| = {worst:.2e} over "
                   f"{got.size} classical and quantum parameters")


def check_strategies_agree() -> bool:
    """Every feasible backward strategy must return the same gradient.

    The sweep chooses between a fused C++ sweep, full state storage and sqrt-checkpointing
    by measuring which is faster, so *which* one runs is a property of the machine rather
    than of the code. Nothing else in this file would notice if they diverged: each check
    above sees only whichever path the tuner happened to pick.
    """
    from cuqml.core import autograd

    import cuqml._torch as _torch_surface

    key = (len(BATCH), torch.float32)
    probe = torch.tensor(BATCH, dtype=torch.float32, device="cuda")
    # _program takes each kernel argument's width since it learned *args; this kernel's
    # one list[float] is the whole of probe's.
    compiled = _torch_surface._program(ansatz, probe, (probe.shape[1],),
                                       torch.float32).compiled
    names = autograd._feasible(compiled, len(BATCH), torch.float32)

    grads = {}
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {key: name}
            params = torch.tensor(BATCH, dtype=torch.float32, device="cuda",
                                  requires_grad=True)
            _observe_loss(params).sum().backward()
            grads[name] = params.grad.cpu().numpy()
    finally:
        compiled.__dict__.pop("_backward_choice", None)

    reference = grads[names[0]]
    worst = max(float(np.abs(g - reference).max()) for g in grads.values())
    return _report(f"backward strategies agree ({len(names)})", len(names) > 1
                   and worst < 1e-5, f"max spread over {', '.join(names)} = {worst:.2e}")


def _layered_grads(runs: int) -> dict[str, list[np.ndarray]]:
    """``layered``'s gradient at ``LAYERED_THETA``, ``runs`` times under each strategy."""
    from cuqml.core import autograd

    import cuqml._torch as _torch_surface

    probe = torch.tensor([LAYERED_THETA], dtype=torch.float32, device="cuda")
    compiled = _torch_surface._program(layered, probe, (probe.shape[1],),
                                       torch.float32).compiled
    grads: dict[str, list[np.ndarray]] = {}
    try:
        for name in autograd._feasible(compiled, 1, torch.float32):
            compiled.__dict__["_backward_choice"] = {(1, torch.float32): name}
            grads[name] = []
            for _ in range(runs):
                p = torch.tensor(LAYERED_THETA, dtype=torch.float32, device="cuda",
                                 requires_grad=True)
                cuqml.observe_batch(layered, LAYERED_H, p).backward()
                grads[name].append(p.grad.double().cpu().numpy())
    finally:
        compiled.__dict__.pop("_backward_choice", None)
    return grads


def check_bit_reproducible() -> bool:
    """The same backward, run again, gives the same bits -- under every strategy.

    Blocks adding into one gradient with atomics summed in a different order on every
    run, so the last digits moved (by up to 1e-6 here); each block now stores its own
    partial and they are summed in a fixed order. Sixteen qubits, because on a few-qubit
    state one block holds everything and the order was never in question.
    """
    grads = _layered_grads(3)
    same = all(np.array_equal(g, runs[0]) for runs in grads.values() for g in runs)
    return _report(f"bit-identical gradients ({len(grads)} strategies)",
                   same and len(grads) > 1, ", ".join(grads))


def check_mega_refuses_what_it_cannot_express() -> bool:
    """The fused sweep refuses an op it has no descriptor for, rather than skipping it.

    Its descriptor builder used to pass over any op it did not know -- a diagonal layer, a
    controlled rotation -- and the sweep then ran and returned a gradient for a circuit
    with those ops missing. Only an eligibility list kept beside the builder stood in the
    way. The strategy is forced here past eligibility, and must stop by name; an ordinary
    circuit must stay eligible, so asking the builder has not made the sweep unreachable.
    """
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    def compiled_for(kernel):
        probe = torch.tensor([THETA], dtype=torch.float32, device="cuda")
        return _torch_surface._program(kernel, probe, (N_PARAMS,), torch.float32).compiled

    diag = compiled_for(diagonal_ansatz)
    eligible = (autograd._can_use_mega_backward(compiled_for(ansatz), torch.float32),
                autograd._can_use_mega_backward(diag, torch.float32))
    try:
        diag.__dict__["_backward_choice"] = {(1, torch.float32): "mega"}
        p = torch.tensor(THETA, dtype=torch.float32, device="cuda", requires_grad=True)
        cuqml.observe_batch(diagonal_ansatz, HAMILTONIAN, p).backward()
        refused, detail = False, "a forced sweep ran over ops it has no descriptor for"
    except NotImplementedError as e:
        refused, detail = "no descriptor for" in str(e), " ".join(str(e).split())[:70]
    finally:
        diag.__dict__.pop("_backward_choice", None)
    ok = refused and eligible == (True, False)
    return _report("fused sweep refuses, by name", ok,
                   detail if eligible == (True, False)
                   else f"eligibility (ansatz, diagonal) = {eligible}, want (True, False)")


def check_shared_angle_layer(expected: dict) -> bool:
    """Each layer's summed gradient against CUDA-Q's exact parameter shift.

    Gates reading one angle make the same rounding errors, so those add up over a layer
    instead of averaging out, and the layer's sum -- what a parameter tied across it
    receives -- carries all of them. Built from __sincosf, whose rotations are not quite
    unitary, the sums were up to 2.4e-4 off here (1.3e-4 under the fused sweep); with
    accurate trig they measure 2.1e-5 at worst, so 5e-5 tells the two apart. Every
    strategy is checked, because each has kernels of its own.
    """
    want = np.array(expected["layered"]).reshape(4, 16).sum(axis=1)
    grads = _layered_grads(1)
    worst = max(float(np.abs(runs[0].reshape(4, 16).sum(axis=1) - want).max())
                for runs in grads.values())
    return _report("one angle per layer, summed", worst < 5e-5,
                   f"max |d| over the layers' sums = {worst:.1e} ({', '.join(grads)})")


def check_input_rank() -> bool:
    """Leading axes are carried through, and the gradient does not care how many there are.

    ``nn.Linear`` takes ``(*, H_in)`` and returns ``(*, H_out)``; a layer that caps the
    rank at 2 cannot sit between two of them once a sequence axis is in play. The
    property that makes the generalisation safe is that rows are independent, so a 3-D
    input must give exactly what the same rows give flattened by hand -- forward AND
    backward.
    """
    torch.manual_seed(3)
    lead, n_in = (2, 3), 2
    layer = cuqml.TorchLayer(ansatz, 2, HYBRID_OBS,
                             init=lambda w: w.copy_(torch.tensor([0.4, -0.9]))).cuda()
    x = torch.rand(*lead, n_in, device="cuda", requires_grad=True)

    nd = layer(x)
    nd.sum().backward()
    g_nd, gw_nd = x.grad.clone(), layer.weights.grad.clone()

    x2 = x.detach().reshape(-1, n_in).requires_grad_(True)
    layer.zero_grad(set_to_none=True)
    flat = layer(x2)
    flat.sum().backward()

    shape_ok = nd.shape == (*lead, len(HYBRID_OBS))
    val = float((nd.detach().reshape(-1, len(HYBRID_OBS)) - flat.detach()).abs().max())
    gin = float((g_nd.reshape(-1, n_in) - x2.grad).abs().max())
    gwt = float((gw_nd - layer.weights.grad).abs().max())
    ok = shape_ok and max(val, gin, gwt) == 0.0
    return _report("3-D input == flattened 2-D", ok,
                   f"shape {tuple(nd.shape)}; value {val:.1e}, d/dinput {gin:.1e}, "
                   f"d/dweights {gwt:.1e}")


def check_input_rank_1d() -> bool:
    """A 1-D input still drops the axis -- the old special case, now a lead of ()."""
    layer = cuqml.TorchLayer(ansatz, 2, HYBRID_OBS,
                             init=lambda w: w.copy_(torch.tensor([0.4, -0.9]))).cuda()
    one = layer(torch.rand(2, device="cuda"))
    row = layer(torch.rand(1, 2, device="cuda"))
    ok = one.shape == (len(HYBRID_OBS),) and row.shape == (1, len(HYBRID_OBS))
    return _report("1-D drops the axis, 2-D keeps it", ok,
                   f"1-D -> {tuple(one.shape)}, (1,2) -> {tuple(row.shape)}")


def check_weights_dtype_refused() -> bool:
    """``model.double()`` must raise rather than compute fp32 under an fp64 label.

    The failure this pins is the quiet one. ``nn.Module._apply`` casts the layer's
    Parameter and nothing downstream refuses: ``torch.cat`` promotes the angles, the
    forward RUNS, and the layer hands back single-precision values from a model the
    caller believes is double. It is not garbage -- it is the correct fp32 answer for
    fp32-rounded weights -- so it reads as right.

    Checked under ``no_grad`` as well, because the backward guard that exists today only
    protects the training path; an eval loop never reaches it.
    """
    # ansatz reads four angles: two arrive as data, two are the layer's own weights.
    model = torch.nn.Sequential(cuqml.TorchLayer(ansatz, 2, HYBRID_OBS)).cuda().double()
    x = torch.rand(2, 2, dtype=torch.float32, device="cuda")
    ok = True
    for label, ctx in (("with grad", torch.enable_grad()), ("no_grad", torch.no_grad())):
        try:
            with ctx:
                model(x)
            ok = _report(f"double() weights refused, {label}", False,
                         "it did not raise") and ok
        except TypeError as e:
            msg = " ".join(str(e).split())
            named = ("TorchLayer" in msg and "float32" in msg and "float64" in msg)
            ok = _report(f"double() weights refused, {label}", named,
                         msg[:70] + "...") and ok
        except Exception as e:  # noqa: BLE001
            ok = _report(f"double() weights refused, {label}", False,
                         f"{type(e).__name__}: {' '.join(str(e).split())[:60]}") and ok
    return ok


def check_unread_slot() -> bool:
    """A parameter vector the kernel does not read must be named, not silently ignored."""
    layer = cuqml.TorchLayer(ansatz, 2).cuda()      # ansatz reads theta[0:4]
    try:
        layer(torch.zeros(1, 5, dtype=torch.float32, device="cuda"))
    except ValueError as e:
        text = " ".join(str(e).split())
        informative = "theta[" in text and "weight_shape" in text
        return _report("unread parameter slot is named", informative, text[:88])
    except Exception as e:  # noqa: BLE001
        return _report("unread parameter slot is named", False,
                       f"{type(e).__name__}: {' '.join(str(e).split())[:70]}")
    return _report("unread parameter slot is named", False, "it ran anyway")


@cudaq.kernel
def unordered_ctrl_ansatz(theta: list[float]):
    """Controlled gates whose controls are listed out of ascending order, mid-circuit.

    A controlled gate does not depend on the order its controls are listed in, and CUDA-Q
    takes them in any. Rotations sit on both sides of each gate, so the reverse sweep has
    to carry the adjoint back through all three -- the controlled swap as the CX-CCX-CX it
    runs as, whose CCX is controlled by qubits 2 and 0, in that order.
    """
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[1], q[0], q[2])
    rx(theta[2], q[2])
    z.ctrl(q[2], q[0], q[1])
    ry(theta[3], q[1])
    swap.ctrl(q[2], q[0], q[1])


def check_unordered_controls() -> bool:
    """The adjoint gradient through controls listed out of order, by both torch entry
    points, against CUDA-Q's central difference.

    Self-contained, so the reference is taken here rather than in the reference process:
    the same ``cudaq.gradients.CentralDifference`` on the same simulator.
    """
    got = {"observe": _grad(lambda p: cuqml.observe_batch(unordered_ctrl_ansatz,
                                                          HAMILTONIAN, p), BATCH),
           "get_state": _grad(lambda p: _state_loss(p, unordered_ctrl_ansatz), BATCH)}
    objectives = {
        "observe": lambda t: cudaq.observe(unordered_ctrl_ansatz, HAMILTONIAN,
                                           t).expectation(),
        "get_state": lambda t: _linear_readout(t, unordered_ctrl_ansatz)}
    cudaq.set_target(REFERENCE)
    try:
        want = {symbol: np.array([_reference_gradient(objective, row) for row in BATCH])
                for symbol, objective in objectives.items()}
    finally:
        cudaq.set_target("cuqml")
    ok = True
    for symbol in got:
        worst = float(np.abs(got[symbol] - want[symbol]).max())
        ok &= _report(f"unordered controls, {symbol}", worst < TOL,
                      f"max |analytic - central diff| = {worst:.2e}")
    return ok


@cudaq.kernel
def oversized(theta: list[float]):
    q = cudaq.qvector(34)
    ry(theta[0], q[0])


@cudaq.kernel
def roomy(theta: list[float]):
    q = cudaq.qvector(24)
    ry(theta[0], q[0])


def check_oversized_state() -> bool:
    """An impossible get_state must say what it needs, not raise a bare CUDA OOM."""
    params = torch.zeros(1, N_PARAMS, device="cuda")
    try:
        cuqml.get_state_batch(oversized, params)
    except torch.cuda.OutOfMemoryError as e:
        text = " ".join(str(e).split())
        informative = all(t in text for t in ("qubits", "batch", "GB", "free"))
        return _report("oversized get_state raises clearly", informative, text[:92])
    except Exception as e:  # noqa: BLE001
        return _report("oversized get_state raises clearly", False,
                       f"{type(e).__name__}: {' '.join(str(e).split())[:76]}")
    return _report("oversized get_state raises clearly", False, "it allocated")


def check_oversized_remedy() -> bool:
    """A refusal for memory names the remedy that fits, judged by one row, through each of
    ``memory.require``'s three callers, and prints the figures it judged by. With both
    readings stood in for -- the driver's free memory, short of letting the call through by
    itself, and the budget, a byte either side of the least that lets one 24-qubit row be
    claimed: ``get_state_batch`` names a smaller batch where one row fits, and where it
    does not the qubit count, with what one row needs and never the batch; ``sample_batch``
    the same where no row fits; and parameter shift's slicing when not one shifted row
    fits -- a case that pins that caller's name, batch and remedy, its figures being too
    small to print, and through ``TorchLayer`` names the layer instead. And as the driver
    really reports it, 34 qubits -- past any GPU in one row -- is refused the same way.
    What the readings admit runs: by the driver's alone, the budget not asked; by the
    budget, where the driver's alone would refuse; and a sample of which one row fits, a
    byte short of two rows' states being claimable, a row at a time."""
    from cuqml.core import memory

    def least(nbytes: int) -> int:
        """The least free memory in which the driver's reading alone lets ``nbytes`` be
        claimed."""
        free = int(nbytes / memory.HEADROOM)
        while not nbytes < memory.HEADROOM * free:
            free += 1
        return free

    rows = lambda n: torch.zeros(n, N_PARAMS, device="cuda")
    claim = lambda n, count: memory.state_bytes(n, 1, 4) * count      # by one fp32 row
    gb = lambda nbytes: f"{nbytes / 1e9:.2f} GB"
    state, sample = claim(24, memory.GET_STATE), claim(24, memory.SAMPLE)
    fewer_qubits, smaller_batch = "reduce the qubit count", "reduce the batch"
    no_batch = "a smaller batch cannot help"
    shifted = cuqml.observe_batch(
        ansatz, HAMILTONIAN, torch.tensor(BATCH, device="cuda", requires_grad=True),
        diff_method="parameter-shift")
    layered_shift = cuqml.TorchLayer(ansatz, 2, HYBRID_OBS, diff_method="parameter-shift"
                                     ).cuda()(torch.zeros(3, 2, device="cuda"))
    # (name, the free memory stood in or None for the driver's, the budget likewise, the
    # call, what the refusal must say, what it must not).
    #
    # Fixed in place for the two things this used to follow the engine in without settling.
    # memory.require now asks memory.budget -- which also counts what torch has cached --
    # wherever the driver's free memory alone would refuse, so a case that stood in for the
    # driver's reading alone would be decided by whatever this process happens to have
    # cached: each stands in for both, the byte either side is the budget's, and the
    # figures expected are the budget's, "free or cached". And a sample_batch whose batch
    # does not fit while one row does is no longer refused but run in slices, so it is
    # among the calls that must run, below; its refusal stays, where no row fits.
    cases = (
        ("get_state, one row of three fits", least(state), state,
         lambda: cuqml.get_state_batch(roomy, rows(3)),
         (f"cuqml.get_state_batch: 24 qubits x batch 3 needs about {gb(3 * state)}",
          f"{smaller_batch} or the qubit count"), ("cannot help",)),
        ("get_state, no row of three fits", least(state) - 1, state - 1,
         lambda: cuqml.get_state_batch(roomy, rows(3)),
         ("24 qubits x batch 3 ", fewer_qubits, no_batch,
          f"one row alone needing about {gb(state)}"), (smaller_batch,)),
        ("get_state, its one row does not fit", least(state) - 1, state - 1,
         lambda: cuqml.get_state_batch(roomy, rows(1)),
         (f"24 qubits x batch 1 needs about {gb(state)}", fewer_qubits, no_batch),
         (smaller_batch,)),
        ("sample, no row of three fits", least(sample) - 1, sample - 1,
         lambda: cuqml.sample_batch(roomy, rows(3), shots_count=10),
         ("cuqml.sample_batch", "24 qubits x batch 3 ", fewer_qubits,
          f"one row alone needing about {gb(sample)}"), (smaller_batch,)),
        ("parameter shift, not one shifted row fits", 1, 0,
         lambda: shifted.sum().backward(),
         ("parameter-shift", "3 qubits x batch 1 ", fewer_qubits, no_batch),
         (smaller_batch,)),
        ("parameter shift through TorchLayer, the same", 1, 0,
         lambda: layered_shift.sum().backward(),
         ("cuqml.TorchLayer(diff_method='parameter-shift'): 3 qubits x batch 1 ",
          fewer_qubits, no_batch), (smaller_batch,)),
        ("get_state, 34 qubits in one row", None, None,
         lambda: cuqml.get_state_batch(oversized, rows(1)),
         (f"34 qubits x batch 1 needs about {gb(claim(34, memory.GET_STATE))}",
          fewer_qubits, no_batch), (smaller_batch,)),
        ("get_state, 34 qubits in each of three rows", None, None,
         lambda: cuqml.get_state_batch(oversized, rows(3)),
         ("34 qubits x batch 3 ", fewer_qubits,
          f"one row alone needing about {gb(claim(34, memory.GET_STATE))}"),
         (smaller_batch,)),
        ("sample, 34 qubits in one row", None, None,
         lambda: cuqml.sample_batch(oversized, rows(1), shots_count=10),
         ("cuqml.sample_batch", "34 qubits x batch 1 ", fewer_qubits, no_batch),
         (smaller_batch,)),
        ("sample, 34 qubits in each of three rows", None, None,
         lambda: cuqml.sample_batch(oversized, rows(3), shots_count=10),
         ("cuqml.sample_batch", "34 qubits x batch 3 ", fewer_qubits,
          f"one row alone needing about {gb(claim(34, memory.SAMPLE))}"),
         (smaller_batch,)))
    # (name, the free memory stood in, the budget stood in, the call, how often the budget
    # is asked or None for however often): what must run, and by which reading.
    admitted = (
        ("get_state, the driver's reading admits it", least(3 * state), 0,
         lambda: cuqml.get_state_batch(roomy, rows(3)), 0),
        ("get_state, the budget admits it", least(3 * state) - 1, 3 * state,
         lambda: cuqml.get_state_batch(roomy, rows(3)), 1),
        ("sample, one row of three fits", least(sample), 2 * sample - 1,
         lambda: cuqml.sample_batch(roomy, rows(3), shots_count=10), None))
    info, budget = torch.cuda.mem_get_info, memory.budget
    total = info()[1]
    problems = []
    try:
        for name, free, room, call, names, absent in cases:
            readings = []
            read = lambda *_, free=free: readings.append(free) or (free, total)
            torch.cuda.mem_get_info = info if free is None else read
            memory.budget = budget if room is None else lambda room=room: room
            # The figures: the budget that decided, and what it is HEADROOM of.
            names += ("free or cached of",) if room is None else (
                f"only {gb(room)} may be claimed, {memory.HEADROOM:.0%} of the "
                f"{gb(room / memory.HEADROOM)} free or cached of {gb(total)}",)
            try:
                call()
                problems.append(f"{name}: it ran")
            except torch.cuda.OutOfMemoryError as e:
                text = " ".join(str(e).split())
                missing = [t for t in names if t not in text]
                wrong = [t for t in absent if t in text]
                if missing or wrong:
                    problems.append(f"{name}: lacks {missing}, has {wrong}: {text[-90:]}")
                if free is not None and len(readings) != 1:
                    problems.append(f"{name}: {len(readings)} readings of the free memory")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{name}: {type(e).__name__}: {' '.join(str(e).split())[:60]}")
        for name, free, room, call, asks in admitted:
            asked = []
            torch.cuda.mem_get_info = lambda *_, free=free: (free, total)
            memory.budget = lambda room=room: asked.append(room) or room
            try:
                call()
                if asks is not None and len(asked) != asks:
                    problems.append(f"{name}: the budget was asked {len(asked)} time(s)")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{name}: {type(e).__name__}: {' '.join(str(e).split())[:60]}")
    finally:
        torch.cuda.mem_get_info, memory.budget = info, budget
    return _report("oversized refusals say what helps", not problems,
                   "; ".join(problems) if problems else
                   f"{len(cases)} refusals through get_state, sample and parameter shift: "
                   f"the batch where one row fits, the qubit count where none does; "
                   f"{len(admitted)} calls the readings admit run")


@cudaq.kernel
def oversized_layer(theta: list[float]):
    """``oversized`` reading two angles: an input and a weight, as a layer's kernel does."""
    q = cudaq.qvector(34)
    ry(theta[0], q[0])
    ry(theta[1], q[1])


def check_oversized_observe(expected: dict) -> bool:
    """An expectation value whose one row cannot be held is refused by name, before
    anything is allocated, and one that can be held runs as it did.

    At 34 qubits -- past any GPU in one row -- every path to an expectation value raised
    torch's bare out-of-memory error: with no gradient, with the adjoint, with parameter
    shift, from shots, through ``TorchLayer`` under either method, and at fp64. Each must
    name the call that was made, the qubits, the batch asked for and what one row's state
    needs, and say that a smaller batch cannot help.

    The test is made where the slicer falls to a row at a time and keeps nothing back, a
    forward pass holding 1.00 of its state: with both readings stood in for, one 24-qubit
    row is refused where a byte less than its state is free or cached, and runs in exactly
    its state. And a batch that has to be sliced still is: three rows, two to a slice, one
    to a slice and at the floor -- where alone the budget is asked, so that a call given
    a row or more reads what it always read -- against ``cudaq.observe``'s values and
    CUDA-Q's central difference, by the adjoint and by parameter shift."""
    from cuqml.core import memory
    from cuqml.core.compiler import CompiledCircuit

    z0 = cudaq.spin.z(0)
    rows = lambda n, grad=False: torch.zeros(n, N_PARAMS, device="cuda", requires_grad=grad)
    gb = lambda nbytes: f"{nbytes / 1e9:.2f} GB"
    alone = lambda n, itemsize=4: (f"needs about {gb(memory.state_bytes(n, 1, itemsize))} "
                                   f"for the state of one row alone")
    layer = lambda method: cuqml.TorchLayer(oversized_layer, 1, [z0],
                                            diff_method=method).cuda()
    feature = lambda: torch.zeros(1, 1, device="cuda")

    def at_fp64():
        cudaq.set_target("cuqml", option="fp64")
        try:
            cuqml.observe_batch(oversized, z0, rows(1).double())
        finally:
            cudaq.set_target("cuqml")

    # (name, the call, what the refusal must say beside the remedy)
    refused = (
        ("no gradient", lambda: cuqml.observe_batch(oversized, z0, rows(1)),
         ("cuqml.observe_batch: 34 qubits x batch 1 ", alone(34))),
        ("adjoint", lambda: cuqml.observe_batch(oversized, z0, rows(1, True)),
         ("cuqml.observe_batch: 34 qubits x batch 1 ", alone(34))),
        ("parameter shift", lambda: cuqml.observe_batch(
            oversized, z0, rows(1, True), diff_method="parameter-shift"),
         ("cuqml.observe_batch: 34 qubits x batch 1 ", alone(34))),
        ("shots", lambda: cuqml.observe_batch(oversized, z0, rows(1), shots_count=100),
         ("cuqml.observe_batch: 34 qubits x batch 1 ", alone(34))),
        ("three rows", lambda: cuqml.observe_batch(oversized, z0, rows(3, True)),
         ("cuqml.observe_batch: 34 qubits x batch 3 ", alone(34))),
        ("TorchLayer", lambda: layer("adjoint")(feature()),
         ("cuqml.TorchLayer: 34 qubits x batch 1 ", alone(34))),
        ("TorchLayer, parameter shift", lambda: layer("parameter-shift")(feature()),
         ("cuqml.TorchLayer: 34 qubits x batch 1 ", alone(34))),
        ("fp64", at_fp64, ("cuqml.observe_batch: 34 qubits x batch 1 ", alone(34, 8))))
    remedy = ("free or cached of", "reduce the qubit count", "a smaller batch cannot help")
    problems = []

    def refusal(name: str, call, names: tuple) -> None:
        try:
            call()
            problems.append(f"{name}: it ran")
        except torch.cuda.OutOfMemoryError as e:
            text = " ".join(str(e).split())
            missing = [t for t in names + remedy if t not in text]
            if missing or "reduce the batch" in text:
                problems.append(f"{name}: lacks {missing}: {text[:90]}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: {type(e).__name__}: {' '.join(str(e).split())[:60]}")

    for name, call, names in refused:
        refusal(name, call, names)

    info, budget = torch.cuda.mem_get_info, memory.budget
    single = CompiledCircuit._forward_single
    total, room = info()[1], budget()
    sizes = []

    def counted(self, params, batch_size, device, dtype):
        sizes.append(batch_size)
        return single(self, params, batch_size, device, dtype)

    # The least budget that is, with its headroom given back, all of one 24-qubit state.
    state = memory.state_bytes(24, 1, 4)
    fits = int(state * memory.HEADROOM)
    while not state <= fits / memory.HEADROOM:
        fits += 1
    values, grads = np.array(expected["observe_value"]), np.array(expected["observe"])
    worst_v = worst_g = 0.0
    try:
        # One byte of free memory, so that the slicer is at its floor whatever the row.
        torch.cuda.mem_get_info = lambda *_: (1, total)
        memory.budget = lambda: fits - 1
        refusal("a byte short of one row's state",
                lambda: cuqml.observe_batch(roomy, z0, rows(1)),
                ("cuqml.observe_batch: 24 qubits x batch 1 ", alone(24), f"and only "
                 f"{gb((fits - 1) / memory.HEADROOM)} is free or cached of {gb(total)}"))
        memory.budget = lambda: fits
        try:
            cuqml.observe_batch(roomy, z0, rows(1))
        except Exception as e:  # noqa: BLE001
            problems.append(f"exactly one row's state free or cached: {type(e).__name__}: "
                            f"{' '.join(str(e).split())[:60]}")

        # Three rows of 64 bytes each, which the slicer counts four times over against
        # 40% of the free memory: 640 bytes free a row. The budget is as it really is, and
        # asked only at the floor: a call the slicer gives a row or more to reads nothing
        # it did not read before.
        asked = []
        memory.budget = lambda: asked.append(room) or room
        CompiledCircuit._forward_single = counted
        for free, want, asks in ((1280, [2, 1], 0), (640, [1, 1, 1], 0), (639, [1, 1, 1], 1)):
            torch.cuda.mem_get_info = lambda *_, free=free: (free, total)
            sizes.clear()
            asked.clear()
            with torch.no_grad():
                got = cuqml.observe_batch(ansatz, HAMILTONIAN, torch.tensor(
                    BATCH, dtype=torch.float32, device="cuda")).cpu().numpy()
            if sizes != want:
                problems.append(f"{free} bytes free: slices of {sizes}, not {want}")
            if len(asked) != asks:
                problems.append(f"{free} bytes free: the budget was asked {len(asked)} "
                                f"time(s) in the forward, not {asks}")
            worst_v = max(worst_v, float(np.abs(got - values).max()))
            for objective in (_observe_loss, _shift_loss(ansatz)):
                worst_g = max(worst_g, float(np.abs(_grad(objective, BATCH) - grads).max()))
    except Exception as e:  # noqa: BLE001
        problems.append(f"in slices: {type(e).__name__}: {' '.join(str(e).split())[:60]}")
    finally:
        torch.cuda.mem_get_info, memory.budget = info, budget
        CompiledCircuit._forward_single = single
    if worst_v > 1e-5 or worst_g > TOL:
        problems.append(f"in slices: value {worst_v:.1e} off cudaq.observe, gradient "
                        f"{worst_g:.1e} off central differences")
    return _report("one row too large is refused by name", not problems,
                   "; ".join(problems) if problems else
                   f"{len(refused)} paths at 34 qubits, and a byte short of one state; in "
                   f"slices, value {worst_v:.1e} and gradient {worst_g:.1e} off CUDA-Q")


def check_warm_allocator(expected: dict) -> bool:
    """A warm allocator is not read as a full GPU. What torch has cached the driver counts
    as taken, so a call judged by the driver's reading alone was refused, after large
    allocations in the same process, on a card with nothing else on it; ``memory.budget``
    counts the cache, and decides wherever the driver's reading would refuse.

    Blocks are freed into torch's cache, and the driver's reading stood in for as it is
    once the cache holds the rest: no more than the call claims, and then no more than its
    state, where the forward itself splits the batch. Either way ``get_state_batch`` must
    run, and every amplitude agree with ``cudaq.get_state``."""
    from cuqml.core import memory
    from cuqml.core.compiler import CompiledCircuit

    ballast = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    del ballast                        # into torch's cache, not back to the driver
    cached = memory.reserved() - torch.cuda.memory_allocated()
    state = memory.state_bytes(N_QUBITS, len(BATCH), 4)
    want = np.array(expected["amplitudes"])
    want = want[..., 0] + 1j * want[..., 1]
    params = torch.tensor(BATCH, dtype=torch.float32, device="cuda")

    info, single = torch.cuda.mem_get_info, CompiledCircuit._forward_single
    total = info()[1]
    sizes = []

    def counted(self, params, batch_size, device, dtype):
        sizes.append(batch_size)
        return single(self, params, batch_size, device, dtype)

    problems, worst = [], 0.0
    if cached < 2 * state * memory.GET_STATE:
        problems.append(f"the allocator is not warm: {cached} bytes cached")
    try:
        CompiledCircuit._forward_single = counted
        # (the driver's reading, the slices the forward must then run in)
        for free, slices in ((state * memory.GET_STATE, [3]), (state, [2, 1])):
            torch.cuda.mem_get_info = lambda *_, free=free: (free, total)
            sizes.clear()
            try:
                psi = cuqml.get_state_batch(ansatz, params).cpu().numpy()
            except torch.cuda.OutOfMemoryError as e:
                problems.append(f"{free} bytes free: refused: "
                                f"{' '.join(str(e).split())[:90]}")
                continue
            if sizes != slices:
                problems.append(f"{free} bytes free: the forward ran in slices of {sizes}, "
                                f"not {slices}")
            worst = max(worst, float(np.abs(psi - want).max()))
    finally:
        torch.cuda.mem_get_info = info
        CompiledCircuit._forward_single = single
    if worst > 1e-5:
        problems.append(f"amplitudes {worst:.1e} off cudaq.get_state")
    return _report("a warm allocator is not a full GPU", not problems,
                   "; ".join(problems) if problems else
                   f"{cached / 1e6:.0f} MB cached: admitted by the budget, whole and where "
                   f"the forward splits; max |psi - cudaq.get_state| = {worst:.1e}")


# ---------------------------------------------------------------- import orders --

#: The step each import order is asked to take. SGD's is linear in the gradient, so the
#: stepped parameters are held to the bar the gradient is.
STEP_LR = 0.1

#: After a process's own imports: this file, by path, and the step out of it.
_STEP = f"import runpy\nrunpy.run_path({__file__!r})['emit_step']()\n"

#: What a refusal rests on, measured where the orders then run: whether triton is there to
#: load, and whether torch's compiler stack on top of CUDA-Q, with no cuqml in the process,
#: dies. The process is made non-dumpable first (PR_SET_DUMPABLE, 4, off), so that a death
#: leaves no core behind.
_CONTROL = """\
import ctypes, importlib.util
ctypes.CDLL(None).prctl(4, 0)
print(importlib.util.find_spec("triton") is not None, flush=True)
import cudaq
import torch._dynamo
"""

#: A session that is CUDA-Q's alone, on the targets it is handed: it imports neither cuqml
#: nor torch, and CUDA-Q loads cuqml itself when a kernel first runs on that target. The
#: kernel is built, not decorated, because a decorated one is read from its source file
#: and ``-c`` has none.
_PURE = f"""\
import json, sys
import cudaq
kernel, theta = cudaq.make_kernel(list)
q = kernel.qalloc(2)
kernel.h(q[0])
kernel.ry(theta[0], q[1])
kernel.cx(q[0], q[1])
kernel.rx(theta[1], q[0])
h = cudaq.spin.z(0) * cudaq.spin.z(1) + 0.3 * cudaq.spin.x(0) - 0.2 * cudaq.spin.y(1)
out = {{}}
for target in sys.argv[1:]:
    cudaq.set_target(target)
    out[target] = cudaq.observe(kernel, h, {THETA[:2]!r}).expectation()
out["loaded"] = [m for m in ("cuqml", "torch._dynamo") if m in sys.modules]
json.dump(out, sys.stdout)
"""


def emit_step() -> int:
    """A gradient, then one optimiser step, in a process whose imports are already made.

    The gradient is written before the optimiser exists, so an order in which the
    optimiser is refused still shows whether everything short of it ran as it should.
    """
    cudaq.set_target("cuqml")
    params = torch.tensor(BATCH, dtype=torch.float32, device="cuda", requires_grad=True)
    _observe_loss(params).sum().backward()
    print(json.dumps(params.grad.tolist()), flush=True)
    torch.optim.SGD([params], lr=STEP_LR).step()
    print(json.dumps(params.tolist()), flush=True)
    return 0


def _fresh(code: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True)


def check_import_orders(expected: list[list[float]]) -> bool:
    """Every order of the three imports trains, or stops at an exception saying why not.

    torch loads its compiler stack when an optimiser is constructed, and once CUDA-Q's
    LLVM is registered that load aborts the process. Importing cuqml first is what
    prevents it, and a script whose imports a sorter had put in alphabetical order died
    at ``torch.optim.Adam(...)`` on a signal, with no word from cuqml. So each order runs
    in a process of its own. With cuqml before cudaq, the step has to be the one torch
    takes from CUDA-Q's own gradient. With cuqml after it, the gradient still has to be
    CUDA-Q's -- nothing short of the optimiser may change -- and the optimiser has to end
    in an ImportError that names cuqml and the order to import in, never in a signal.

    That the load aborts is a property of the torch, triton and CUDA-Q installed, not of
    cuqml, so it is measured before anything is expected: a control process with no cuqml
    in it loads the stack on top of CUDA-Q. Where that dies, the above holds. Where it
    survives there is nothing to refuse, and every order has to train -- a refusal that
    had outlived its reason would otherwise turn working sessions away with this passing.

    The refusal is for the one load that aborts, so two sessions it must leave alone are
    run as well: with triton loaded before CUDA-Q, or not there to load, cuqml after
    cudaq trains as it always did. And a session that is CUDA-Q's alone, in which CUDA-Q
    loads cuqml itself, has to agree with the reference and say nothing of its own: no
    line on stderr that the same session prints without cuqml in it, on the reference
    target alone. What CUDA-Q prints on import differs from one installation to the next,
    and a path in it can hold the package's name, so silence is measured against CUDA-Q's
    own and not by looking for a word.
    """
    ref = torch.tensor(BATCH, dtype=torch.float32, requires_grad=True)
    ref.grad = torch.tensor(expected, dtype=torch.float32)
    torch.optim.SGD([ref], lr=STEP_LR).step()
    wanted = [np.array(expected), ref.detach().numpy()]      # the gradient, then the step

    control = _fresh(_CONTROL)
    if control.returncode > 0:
        raise RuntimeError(f"control process failed:\n{control.stderr[-800:]}")
    collides, triton = control.returncode < 0, control.stdout.startswith("True")
    found = "without cuqml, torch._dynamo after cudaq " + (
        f"dies on signal {-control.returncode}" if collides else "loads")

    # (name, the statements the process opens with, whether an optimiser may follow)
    cases = [(", ".join(order), "".join(f"import {m}\n" for m in order),
              not collides or order.index("cuqml") < order.index("cudaq"))
             for order in itertools.permutations(("cudaq", "cuqml", "torch"))]
    late = "import cudaq\nimport cuqml\nimport torch\n"
    if triton:
        cases.append(("triton, cudaq, cuqml, torch", "import triton\n" + late, True))
    cases.append(("no triton, cudaq, cuqml, torch",
                  "import sys\nsys.modules['triton'] = None\n" + late, True))

    problems, worst, refused = [], 0.0, 0
    for name, imports, right in cases:
        done = _fresh(imports + _STEP)
        if done.returncode < 0:
            problems.append(f"{name}: killed by signal {-done.returncode}")
            continue
        got = [np.array(json.loads(line)) for line in done.stdout.splitlines()]
        said = " ".join(done.stderr.strip().splitlines()[-1:])
        if len(got) != 1 + right or bool(done.returncode) == right:
            problems.append(f"{name}: exit {done.returncode} after {len(got)} of "
                            f"{1 + right} results: {said[:80]}")
            continue
        worst = max([worst] + [float(np.abs(g - w).max()) for g, w in zip(got, wanted)])
        if not right and not (said.startswith("ImportError: cuqml: ")
                              and "import cuqml before cudaq" in said):
            problems.append(f"{name}: stopped without naming cuqml and the fix: {said[:80]}")
        refused += not right
    if worst > TOL:
        problems.append(f"max |cuqml - CUDA-Q's gradient and step| = {worst:.2e}")

    done, quiet = _fresh(_PURE, REFERENCE, "cuqml"), _fresh(_PURE, REFERENCE)
    for session in (done, quiet):
        if session.returncode:
            problems.append(f"CUDA-Q alone: exit {session.returncode}: "
                            f"{' '.join(session.stderr.split())[-80:]}")
    if not (done.returncode or quiet.returncode):
        out = json.loads(done.stdout)
        if abs(out["cuqml"] - out[REFERENCE]) > TOL or out["loaded"] != ["cuqml"]:
            problems.append(f"CUDA-Q alone: {out}")
        if json.loads(quiet.stdout)["loaded"]:
            problems.append("CUDA-Q alone: the session to compare with loaded cuqml")
        spoke = [ln for ln in done.stderr.splitlines()
                 if ln not in quiet.stderr.splitlines()]
        if spoke:
            problems.append(f"CUDA-Q alone: cuqml spoke: {spoke[0][:80]}")
    stopped = (f"the {refused} with cuqml after cudaq stop at an ImportError naming the "
               f"fix, gradient intact" if collides else "no order is refused")
    passed = (f"{len(cases) - refused} sessions step as CUDA-Q's gradient does, max |d| = "
              f"{worst:.2e}; {stopped}; CUDA-Q alone is silent")
    return _report("import orders", not problems, f"{found}: {'; '.join(problems) or passed}")


# ------------------------------------------------------------ checks, continued --

def check_through_controlled(gate: str, kernel, takes: str, expected: dict) -> bool:
    """The adjoint through fixed gates under controls, against CentralDifference.

    From an expectation and from the state, whose backward is the same sweep from another
    seed, and under every strategy that fits -- which must include both ways the per-op
    sweep stores its states, all of them or checkpoints. The tuner picks one by timing, so
    left to it this would see whichever the machine preferred. A row holding one gate
    compiles to so few ops that no state the sweep reads is rebuilt by replaying the
    gate; ``through_several`` is the row where one is. The kernel must also have compiled
    to the ops it is here for.
    """
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    key = (len(CONTROLLED_BATCH), torch.float32)
    probe = torch.tensor(CONTROLLED_BATCH, dtype=torch.float32, device="cuda")
    compiled = _torch_surface._program(kernel, probe, (probe.shape[1],),
                                       torch.float32).compiled
    ops = {f"{type(op).__name__}[{getattr(op, 'gate_name', '')}]"
           for op in compiled.kernel_ops}
    names = autograd._feasible(compiled, *key)
    surfaces = (("observe", lambda p: cuqml.observe_batch(kernel, CONTROLLED_H, p),
                 expected["controlled_observe"][kernel.name]),
                ("get_state", lambda p: _controlled_state_loss(p, kernel),
                 expected["controlled_state"][kernel.name]))
    worst = {surface: 0.0 for surface, _, _ in surfaces}
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {key: name}
            for surface, objective, rows in surfaces:
                d = np.abs(_grad(objective, CONTROLLED_BATCH) - np.array(rows)).max()
                worst[surface] = max(worst[surface], float(d))
    finally:
        compiled.__dict__.pop("_backward_choice", None)

    if not set(takes.split()) <= ops:
        return _report(f"through {gate}", False,
                       f"compiled to {', '.join(sorted(ops))}, not {takes}")
    ok = {"full", "checkpoint"} <= set(names) and max(worst.values()) < TOL
    return _report(f"through {gate}", ok,
                   "max |analytic - central diff| = "
                   + ", ".join(f"{d:.2e} ({surface})" for surface, d in worst.items())
                   + f", over {', '.join(names)}")


def check_control_polarity(held: str, controls: list[int], states: list[int], kernel,
                           expected: dict) -> bool:
    """Controls that fire on |0>, held as polarities, against the kernel that writes ~q.

    CUDA-Q hands ``~q`` over as an X either side of the gate, so no kernel reaches the
    polarities ``Circuit.mcu`` takes and the generic kernel applies. Built with them, the
    circuit is ``kernel``'s, and must have that kernel's gradient -- which, where the
    controls differ in polarity, it has only if the reverse step gives each control its
    own, as the forward does.
    """
    from cuqml.core.autograd import execute
    from cuqml.core.circuit import Circuit
    import cuqml._torch as _torch_surface

    circuit = Circuit(5)
    for w in range(5):
        circuit.rx(w)
    circuit.mcu("Y", controls, 1, control_states=states)
    for w in range(5):
        circuit.ry(w)
    terms, _ = _torch_surface._pauli_terms(CONTROLLED_H)
    got = _grad(lambda p: execute(p, circuit.compile(), terms,
                                  what="cuqml.observe_batch").sum(dim=1), CONTROLLED_BATCH)
    want = np.array(expected["controlled_observe"][kernel.name])
    worst = float(np.abs(got - want).max())
    return _report(f"through y, {held}", worst < TOL,
                   f"max |analytic - central diff| = {worst:.2e}")


def _refusals(cases) -> list[str]:
    """What is wrong among ``(name, call, words)``, where each call must stop with a
    NotImplementedError whose message holds every one of ``words``."""
    problems = []
    for name, call, words in cases:
        try:
            call()
            problems.append(f"{name}: it ran")
        except NotImplementedError as e:
            msg = " ".join(str(e).split())
            if not all(word in msg for word in words):
                problems.append(f"{name}: {msg[:60]}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: {type(e).__name__}: {' '.join(str(e).split())[:60]}")
    return problems


def check_unknown_op_refused() -> bool:
    """An op with no step stops, by name, every path that walks a circuit's ops.

    Each walks them with a chain of type tests, and a chain with no last branch passes
    over what it does not know: the compiler left the op out, the forward left the state
    as it was, and the reverse sweep left the adjoint -- which is how every angle in front
    of a fixed gate under controls came back with a wrong gradient. So an op type none of
    them knows is put where each would meet it. For the reverse sweep the forward is made
    to take it, as the identity: an op with a kernel and no reverse step is the case that
    was missed, and there the sweep is the only thing left to refuse. That is asked of it
    under each way it stores its states, from an expectation and from the state.
    """
    from cuqml.core import autograd
    from cuqml.core.circuit import Circuit

    class Unknown:
        """An op type no chain in the engine has a branch for."""

    def circuit() -> Circuit:
        return Circuit(2).ry(0).cnot(0, 1).rx(1)

    def angles() -> torch.Tensor:
        return torch.tensor([row[:2] for row in BATCH], dtype=torch.float32,
                            device="cuda", requires_grad=True)

    def holding(forward_takes_it: bool):
        compiled = circuit().compile()
        compiled.kernel_ops.insert(1, Unknown())
        if forward_takes_it:
            apply = compiled._apply_single_op
            compiled._apply_single_op = lambda sv, op, params=None: (
                None if isinstance(op, Unknown) else apply(sv, op, params))
        return compiled

    def uncompiled():
        held = circuit()
        held.ops.insert(1, Unknown())
        held.compile()

    def swept(strategy: str, from_state: bool):
        compiled = holding(forward_takes_it=True)
        compiled.__dict__["_backward_choice"] = {(len(BATCH), torch.float32): strategy}
        if from_state:
            out = torch.view_as_real(
                autograd.StateFunction.apply(angles(), compiled, torch.float32))
        else:
            out = autograd.execute(angles(), compiled, [("Z", 0)], what="cuqml.observe_batch")
        out.sum().backward()

    # (the path, the call, what its refusal must name: the op and the path)
    cases = [
        ("the compiler", uncompiled, ("Unknown", "compiler")),
        ("the forward", lambda: autograd.execute(angles(), holding(False), [("Z", 0)],
                                                 what="cuqml.observe_batch"),
         ("Unknown", "forward")),
        ("parameter shift", lambda: autograd.execute(
            angles(), holding(False), [("Z", 0)], diff_method="parameter-shift",
            shift_rules=[2, 2], what="cuqml.observe_batch"), ("Unknown", "forward"))]
    cases += [(f"the sweep, {strategy}, from {'the state' if from_state else 'a value'}",
               lambda s=strategy, f=from_state: swept(s, f), ("Unknown", "adjoint sweep"))
              for strategy in ("full", "checkpoint") for from_state in (False, True)]
    problems = _refusals(cases)
    return _report("an op with no step is refused", not problems,
                   "; ".join(problems) if problems else
                   f"by name, on {len(cases)} paths: the compiler, the forward, parameter "
                   f"shift, and the sweep")


def check_unknown_case_refused() -> bool:
    """What a step has no kernel for stops it by name, as an op with no step does.

    The chains inside the steps were open the same way as the chain over the ops. A
    rotation under a name other than RX, RY or RZ got no gradient and left the adjoint
    where it was; a three-qubit op that is neither CCX nor CCZ left the adjoint where it
    was; an entry of another type in a parametric layer was left out of the layer by the
    forward and out of its gradient by the sweep; and the fused sweep's replay passed
    over a descriptor it has no kernel for, leaving the refusal to the sweep behind it.
    No circuit the builder makes holds one of these, so each is put where its step would
    meet it -- the forward taking it as the identity where it would otherwise refuse
    first, or building its layer's descriptor before the entry is there.
    """
    from cuqml.core import autograd
    from cuqml.core.circuit import Circuit
    from cuqml.core.compiler import ParametricGateOp, ThreeQubitOp
    from cuqml.core.state import BatchedStateVector

    class Unknown:
        """An entry type no parametric layer holds."""

    def angles() -> torch.Tensor:
        return torch.tensor([row[:2] for row in BATCH], dtype=torch.float32,
                            device="cuda", requires_grad=True)

    def swept(compiled, strategy: str):
        compiled.__dict__["_backward_choice"] = {(len(BATCH), torch.float32): strategy}
        autograd.execute(angles(), compiled, [("Z", 0)],
                         what="cuqml.observe_batch").sum().backward()

    def holding(op, n_qubits: int = 2):
        """A circuit with ``op`` among its ops, which its forward takes as the identity."""
        compiled = Circuit(n_qubits).ry(0).cnot(0, 1).rx(1).compile()
        compiled.kernel_ops.insert(1, op)
        apply = compiled._apply_single_op
        compiled._apply_single_op = lambda sv, o, params=None: (
            None if o is op else apply(sv, o, params))
        return compiled

    def layer_holding(descriptor_first: bool):
        """A circuit whose rotation layer holds an entry of another type, put there
        before the forward has built the layer's descriptor or after."""
        compiled = Circuit(2).ry(0).rx(1).cnot(0, 1).compile()
        if descriptor_first:
            autograd.execute(angles(), compiled, [("Z", 0)], what="cuqml.observe_batch")
        compiled.kernel_ops[0].entries.append(Unknown())
        return compiled

    def replayed():
        compiled = Circuit(2).ry(0).cnot(0, 1).rx(1).compile()
        autograd._get_mega_descriptors(compiled).insert(1, (99, 0, -1, -1, [0.0] * 8))
        swept(compiled, "mega")

    def adjoint_of(op):
        adj = BatchedStateVector(2, len(BATCH), device="cuda", dtype=torch.float32)
        autograd._apply_gate_adjoint(adj.real, adj.imag, op, angles(), 2)

    # (the place, the call, what its refusal must name: the case and the step)
    cases = [("a rotation's adjoint", lambda: adjoint_of(ParametricGateOp("RQ", 0, [0])),
              ("'RQ'", "adjoint kernel")),
             ("a layer entry, the forward",
              lambda: autograd.execute(angles(), layer_holding(False), [("Z", 0)],
                                       what="cuqml.observe_batch"),
              ("Unknown", "fused parametric layer")),
             ("a descriptor, the replay", replayed, ("descriptor 99", "replay"))]
    for strategy in ("full", "checkpoint"):
        cases += [
            (f"a rotation, {strategy}",
             lambda s=strategy: swept(holding(ParametricGateOp("RQ", 1, [0])), s),
             ("'RQ'", "gradient kernel")),
            (f"a three-qubit op, {strategy}",
             lambda s=strategy: swept(holding(ThreeQubitOp("CCY", 0, 1, 2), 3), s),
             ("'CCY'", "three-qubit adjoint kernel")),
            (f"a layer entry, {strategy}",
             lambda s=strategy: swept(layer_holding(True), s),
             ("Unknown", "adjoint sweep", "parametric layer"))]
    problems = _refusals(cases)
    return _report("a case with no kernel is refused", not problems,
                   "; ".join(problems) if problems else
                   f"by name, in {len(cases)} places: a rotation's name, a three-qubit "
                   f"op's, a layer's entry, a descriptor in the fused sweep's replay")


def check_unknown_basis_refused() -> bool:
    """The adjoint's seed refuses a measurement basis it has no term for.

    The same chain with no last branch, over bases rather than ops: for anything but X, Y
    or Z the seed added nothing, and that measurement's gradient would have come back as
    zero. The forward refuses such a basis by name, so no call reaches the seed with one;
    it is changed between the forward and the backward here, which is the one way to.
    """
    from cuqml.core import autograd
    from cuqml.core.circuit import Circuit

    name = "an unknown basis stops the seed"
    spec = autograd.MeasurementSpec("Z", 0)
    params = torch.tensor([row[:2] for row in BATCH], dtype=torch.float32, device="cuda",
                          requires_grad=True)
    out = autograd.execute(params, Circuit(2).ry(0).cnot(0, 1).rx(1).compile(), [spec],
                           what="cuqml.observe_batch")
    spec.basis = "W"
    try:
        out.sum().backward()
    except ValueError as e:
        msg = " ".join(str(e).split())
        return _report(name, "'W'" in msg and "Pauli basis" in msg, msg[:70])
    except Exception as e:  # noqa: BLE001
        return _report(name, False, f"{type(e).__name__}: {' '.join(str(e).split())[:60]}")
    return _report(name, False, "it ran, and gave a gradient of "
                   f"{float(params.grad.abs().max()):.1e} at most")


@cudaq.kernel
def computed_ansatz(theta: list[float]):
    """``ansatz`` with two of its angles computed from the arguments, arithmetic the
    surface runs in torch. The gradient then has a history already -- that arithmetic's --
    and nothing behind the sweep's own half of it, so differentiated again it gave a
    Hessian with that half left out: not zeros, and not an error."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    ry(theta[0] * theta[1], q[0])
    rz(theta[1], q[1])
    x.ctrl(q[0], q[1])
    rx(2.0 * theta[2], q[2])
    x.ctrl(q[1], q[2])
    ry(theta[3], q[1])


def _taken_once() -> list[tuple]:
    """``(name, the call a refusal names, f, shifted)`` for every way to a gradient that
    cannot be differentiated again: ``f`` maps one parameter vector to a scalar, and
    ``shifted`` says the gradient is parameter shift's. A layer without observables reads
    its state through ``get_state_batch``, so that is the call its refusal names."""
    def layer(diff_method: str = "adjoint", **output):
        # ansatz reads four angles: two arrive as data, two are the layer's own weights.
        made = cuqml.TorchLayer(ansatz, 2, diff_method=diff_method, **output,
                                init=lambda w: w.copy_(torch.tensor(THETA[2:]))).cuda()

        def readout(p: torch.Tensor) -> torch.Tensor:
            out = made(p[:2])
            return out @ torch.cos(1.7 * torch.arange(len(out), device="cuda"))

        return readout

    return [
        ("observe_batch, adjoint", "cuqml.observe_batch", _observe_loss, False),
        ("observe_batch, parameter shift", "cuqml.observe_batch", _shift_loss(ansatz), True),
        ("observe_batch, computed angles", "cuqml.observe_batch",
         lambda p: cuqml.observe_batch(computed_ansatz, HAMILTONIAN, p), False),
        ("TorchLayer, adjoint", "cuqml.TorchLayer", layer(observables=HYBRID_OBS), False),
        ("TorchLayer, parameter shift", "cuqml.TorchLayer",
         layer("parameter-shift", observables=HYBRID_OBS), True),
        ("get_state_batch", "cuqml.get_state_batch", _state_one, False),
        ("get_state_batch, restored phase", "cuqml.get_state_batch",
         lambda p: _state_one(p, phased_ansatz), False),
        ("TorchLayer, amplitudes", "cuqml.get_state_batch",
         layer(amplitudes=["000", "110", "011"]), False),
        # Rotations under controls, whose gradient is the sweep's or the shift rule's too.
        ("observe_batch, under controls", "cuqml.observe_batch",
         lambda p: cuqml.observe_batch(rotated_ansatz, HAMILTONIAN, p), False),
        ("observe_batch, under controls, shift", "cuqml.observe_batch",
         _shift_loss(rotated_ansatz), True),
        ("get_state_batch, under controls", "cuqml.get_state_batch",
         lambda p: _state_one(p, rotated_ansatz), False),
    ]


def _one_vector(grad: bool = False) -> torch.Tensor:
    return torch.tensor(THETA, dtype=torch.float32, device="cuda", requires_grad=grad)


def _twice_outcome(call, names: tuple, absent: tuple = ()) -> str | None:
    """None if ``call`` was refused in words that say every one of ``names`` and none of
    ``absent``; otherwise what it did instead."""
    try:
        got = call()
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        lacks, has = [n for n in names if n not in msg], [n for n in absent if n in msg]
        return f"raised, lacking {lacks}, saying {has}: {msg[:60]}" if lacks or has else None
    return ("returned zeros" if not bool(got.any())
            else f"returned values up to {float(got.abs().max()):.2f}")


def check_second_derivative_refused() -> bool:
    """A gradient taken once says so, by name, when it is differentiated again.

    The adjoint sweep and parameter shift compute a gradient outside autograd's graph, so
    there is no second derivative behind it. Asked for one, torch reported "does not
    require grad" from the direct route, and ``torch.autograd.functional.hessian`` returned
    all zeros -- or, where the arguments' arithmetic or a restored phase gave the gradient
    a history of its own, a Hessian with the engine's half missing. Each way to such a
    gradient must now raise naming the call, what was asked, how the gradient was taken
    and the tensor network as what takes one: from the gradient differentiated directly,
    from torch's Hessian helper, from a jacobian of a jacobian, and -- but for parameter
    shift, whose product with the cotangent autograd does differentiate -- from torch's
    jvp, which differentiates the gradient in its cotangent and used to return zero.

    The remedy must be the one that fits the call. An expectation's is reverse mode there,
    ``diff_method='adjoint'``, and parameter shift here for the jvp the sweep refuses and
    it takes. A state's is the amplitudes a loss names: ``get_state_batch`` has no
    ``diff_method`` to change, and the tensor network no whole state, so that the remedy
    an expectation is given led a state to a second refusal. And parameter shift's must
    not list the jvp among what asks too much of it.
    """
    from torch.autograd import functional

    def says(what: str, shifted: bool) -> tuple[tuple, tuple]:
        """What a path's refusal must say, and what it must not."""
        if what == "cuqml.get_state_batch":
            fits, absent = ("adjoint sweep", "jvp", "amplitudes([...])"), ("diff_method",)
        elif shifted:
            fits, absent = ("parameter shift", "diff_method='adjoint'"), ("jvp",)
        else:
            fits, absent = ("adjoint sweep", "jvp", "diff_method='adjoint'",
                            "diff_method='parameter-shift'"), ()
        return (what, "second derivative", 'cudaq.set_target("cuqml-tensornet")') + fits, absent

    def direct(f):
        x = _one_vector(grad=True)
        (g,) = torch.autograd.grad(f(x), x, create_graph=True)
        return torch.autograd.grad(g.sum(), x)[0]

    ok = True
    for name, what, f, shifted in _taken_once():
        routes = [
            ("the gradient's gradient", lambda: direct(f)),
            ("functional.hessian", lambda: functional.hessian(f, _one_vector())),
            ("a jacobian's jacobian", lambda: functional.jacobian(
                lambda p: functional.jacobian(f, p, create_graph=True), _one_vector()))]
        if not shifted:
            routes.append(("functional.jvp", lambda: functional.jvp(
                f, _one_vector(), torch.ones(N_PARAMS, device="cuda"))[1]))
        problems = [f"{route} {did}" for route, call in routes
                    if (did := _twice_outcome(call, *says(what, shifted))) is not None]
        ok = _report(f"twice refused: {name}", not problems,
                     "; ".join(problems) if problems else
                     f"{what}, by name and with its remedy, from {len(routes)} routes") and ok
    return ok


def check_first_derivative_keeps_graph() -> bool:
    """A first derivative that keeps its graph is the plain one, bit for bit.

    ``create_graph=True`` is where a second derivative is refused from, so it is also
    where the refusal could cost a first derivative something -- by raising before anyone
    differentiates again, or by handing back other numbers. For each way to a gradient
    that is taken once: ``create_graph=True``, ``retain_graph=True`` and torch's jacobian
    with ``create_graph=True`` must each give the plain gradient's bits, and the kept
    gradient must still take an in-place update. And parameter shift's jvp -- a first
    derivative, which torch takes by differentiating the gradient in its cotangent, the
    half of it autograd does see -- must still be that gradient's product with the tangent.
    """
    from torch.autograd import functional

    tangent = torch.cos(torch.arange(N_PARAMS, dtype=torch.float32, device="cuda") + 0.3)
    problems, worst = [], 0.0
    paths = _taken_once()
    for name, _what, f, shifted in paths:
        x = _one_vector(grad=True)
        (plain,) = torch.autograd.grad(f(x), x)
        (kept,) = torch.autograd.grad(f(x), x, create_graph=True)
        (retained,) = torch.autograd.grad(f(x), x, retain_graph=True)
        jacobian = functional.jacobian(f, _one_vector(), create_graph=True)
        different = [how for how, got in (("create_graph=True", kept),
                                          ("retain_graph=True", retained),
                                          ("jacobian(create_graph=True)", jacobian))
                     if not torch.equal(got.detach(), plain)]
        if different:
            problems.append(f"{name}: other bits from {', '.join(different)}")
        kept *= 0.5
        if not torch.equal(kept.detach(), plain * 0.5):
            problems.append(f"{name}: the kept gradient did not take an in-place update")
        if shifted:
            jvp = functional.jvp(f, _one_vector(), tangent)[1]
            worst = max(worst, abs(float(jvp) - float(plain @ tangent)))
    if worst > 1e-5:
        problems.append(f"parameter shift's jvp is {worst:.1e} from its gradient's")
    return _report("a kept graph leaves the gradient alone", not problems,
                   "; ".join(problems) if problems else
                   f"{len(paths)} paths: create_graph, retain_graph and jacobian give the "
                   f"plain bits; parameter shift's jvp within {worst:.1e}")


def check_sliced_twice_refused(expected: list[list[float]]) -> bool:
    """The adjoint sweep's gradient over a batch run in slices is taken once as well.

    A batch whose states do not fit at once is run in slices, forward and backward, and
    that backward returns from a place of its own, which no batch above is large enough to
    reach. So the free memory the driver reports is stood in for while the forward sizes
    itself, at 1 KiB: room, as it budgets, for one of ``BATCH``'s three rows at a time.
    The forward must then have saved its angles alone -- what a batch in slices keeps, its
    backward recomputing each slice's state -- or nothing here was sliced. Its gradient
    must be CUDA-Q's, and the same bits with its graph kept; and differentiated again it
    must be refused as the whole batch's is: from the gradient directly, from
    ``torch.autograd.functional.hessian`` and from torch's jvp.
    """
    from torch.autograd import functional

    info = torch.cuda.mem_get_info
    total = info()[1]

    def sliced(p: torch.Tensor) -> torch.Tensor:
        torch.cuda.mem_get_info = lambda *_: (1024, total)
        try:
            return cuqml.observe_batch(ansatz, HAMILTONIAN, p).sum()
        finally:
            torch.cuda.mem_get_info = info

    def saved(out: torch.Tensor) -> int:
        """How many tensors the adjoint sweep behind ``out`` saved for its backward."""
        nodes = [out.grad_fn]
        for node in nodes:
            if type(node).__name__ == "AdjointFunctionBackward":
                return len(node.saved_tensors)
            nodes.extend(fn for fn, _ in node.next_functions if fn is not None)
        return 0

    def rows(grad: bool = False) -> torch.Tensor:
        return torch.tensor(BATCH, dtype=torch.float32, device="cuda", requires_grad=grad)

    x = rows(grad=True)
    out = sliced(x)
    kept_by_forward = saved(out)
    (plain,) = torch.autograd.grad(out, x)
    x = rows(grad=True)
    (kept,) = torch.autograd.grad(sliced(x), x, create_graph=True)
    worst = float(np.abs(plain.cpu().numpy() - np.array(expected)).max())
    problems = []
    if kept_by_forward != 1:
        problems.append(f"not run in slices: the forward saved {kept_by_forward} tensors")
    if worst > TOL:
        problems.append(f"gradient {worst:.2e} from central differences")
    if not torch.equal(kept.detach(), plain):
        problems.append("other bits from create_graph=True")
    names = ("cuqml.observe_batch", "second derivative", "adjoint sweep",
             'cudaq.set_target("cuqml-tensornet")', "diff_method='adjoint'")
    routes = (("the gradient's gradient", lambda: torch.autograd.grad(kept.sum(), x)[0]),
              ("functional.hessian", lambda: functional.hessian(sliced, rows())),
              ("functional.jvp", lambda: functional.jvp(sliced, rows(), torch.ones_like(x))[1]))
    problems += [f"{route} {did}" for route, call in routes
                 if (did := _twice_outcome(call, names)) is not None]
    return _report("twice refused: a batch in slices", not problems,
                   "; ".join(problems) if problems else
                   f"{len(BATCH)} rows a slice at a time: gradient {worst:.2e} from central "
                   f"differences, kept or not; by name from {len(routes)} routes")


def _refused(call, kind: type[Exception], *names: str) -> str | None:
    """None if ``call`` raises ``kind`` with every one of ``names`` in its message;
    otherwise what it did instead."""
    try:
        call()
    except kind as e:
        msg = " ".join(str(e).split())
        missing = [n for n in names if n not in msg]
        return f"does not name {missing}: {msg[:60]}" if missing else None
    except Exception as e:  # noqa: BLE001
        return f"raised {type(e).__name__}: {' '.join(str(e).split())[:60]}"
    return "was accepted"


def check_forward_mode(expected: dict) -> bool:
    """Forward-mode AD is refused by name wherever it would come back without its tangent.

    A dual tensor in the angles torch refuses itself, the sweep's two being
    ``autograd.Function``s with no ``jvp``. What torch does not see is one in the
    cotangent: the gradient of the outputs weighed by a dual tensor, taken by reverse mode
    inside the dual level, came back right and without the tangent it was asked for --
    through ``observe_batch``, ``get_state_batch`` and ``TorchLayer`` alike. Each must
    refuse it by name -- the call's, forward-mode AD, the cotangent, and what does
    provide the derivative -- and then, still inside a dual level, give the gradient
    CUDA-Q's central difference does: a cotangent that carries no tangent must be taken.
    (This asked for the target's name, "cuqml:", which was all a backward pass knew. It
    is handed the call it serves now, as its memory and second-derivative refusals name
    it, so the same name is asked of this one.)
    Parameter shift is what the refusal names for an expectation, its gradient being
    torch's arithmetic on the cotangent, so it must answer where the sweep refuses: the
    gradient and its tangent both, each against that central difference.

    The calls that carry no gradient -- a state that collapses, an estimate from shots, a
    measurement outcome -- refuse a dual as they refuse angles that require grad: each by
    its own name and reason, in the class the sweep's refusal and torch's own have, taking
    the primal its refusal names.
    """
    import torch.autograd.forward_ad as forward_ad

    def angles() -> torch.Tensor:
        return torch.tensor(BATCH, dtype=torch.float32, device="cuda", requires_grad=True)

    def observed(diff_method: str):
        params = angles()
        return (lambda: cuqml.observe_batch(ansatz, HAMILTONIAN, params,
                                            diff_method=diff_method)), [params]

    def state(_diff_method: str):
        params = angles()
        return (lambda: _state_loss(params)), [params]

    def hybrid(diff_method: str):
        model = _hybrid_model(diff_method)
        x = torch.tensor(HYBRID_X, dtype=torch.float32, device="cuda")
        return (lambda: model(x)), [model[0].weight, model[0].bias, model[1].weights]

    def flat(tensors) -> np.ndarray:
        return np.concatenate([t.detach().cpu().numpy().reshape(-1) for t in tensors])

    def weighed(objective, wrt: list) -> tuple[np.ndarray, list]:
        """The gradient of ``objective``'s outputs weighed by a dual tensor whose tangent
        is the weight itself -- so that the gradient's tangent is the gradient."""
        with forward_ad.dual_level():
            out = objective()
            weight = forward_ad.make_dual(torch.ones_like(out), torch.ones_like(out))
            grads = [forward_ad.unpack_dual(g)
                     for g in torch.autograd.grad((out * weight).sum(), wrt)]
            return flat(g.primal for g in grads), [g.tangent for g in grads]

    ok = True
    # Each call: how it is made under a diff_method, CUDA-Q's gradient of its summed
    # outputs, what its refusal names as providing the derivative, and whether that is
    # parameter shift on this target.
    for name, make, want, provided, shift in (
            ("observe_batch", observed, expected["observe"],
             "diff_method='parameter-shift'", True),
            ("get_state_batch", state, expected["state"], "cuqml-tensornet", False),
            ("TorchLayer", hybrid, expected["hybrid"], "diff_method='parameter-shift'", True)):
        want = np.array(want).reshape(-1)
        objective, wrt = make("adjoint")
        problem = _refused(lambda: weighed(objective, wrt), NotImplementedError,
                           f"cuqml.{name}: forward-mode AD", "cotangent", provided,
                           "dual level has closed")
        with forward_ad.dual_level():
            worst = float(np.abs(flat(torch.autograd.grad(objective().sum(), wrt))
                                 - want).max())
        detail = (f"a dual cotangent {problem or 'refused by name'}; then the gradient in "
                  f"an open dual level vs central diff {worst:.2e}")
        if shift:
            grad, tangents = weighed(*make("parameter-shift"))
            if any(t is None for t in tangents):
                problem = problem or "parameter shift answered without a tangent"
            else:
                shifted = max(float(np.abs(grad - want).max()),
                              float(np.abs(flat(tangents) - want).max()))
                worst = max(worst, shifted)
                detail += f"; parameter shift's gradient and its tangent {shifted:.2e}"
        ok &= _report(f"forward mode, {name}", problem is None and worst < TOL, detail)

    params = torch.tensor(BATCH, dtype=torch.float32, device="cuda")
    problems = []
    for name, call, names in (
            ("get_state_batch of a kernel that measures",
             lambda p: cuqml.get_state_batch(measured_ansatz, p),
             ("cuqml.get_state_batch", "projection")),
            ("observe_batch with shots",
             lambda p: cuqml.observe_batch(ansatz, HAMILTONIAN, p, shots_count=100),
             ("cuqml.observe_batch", "shots_count=100", "reverse mode")),
            ("sample_batch", lambda p: cuqml.sample_batch(measured_ansatz, p, shots_count=8),
             ("cuqml.sample_batch", "discrete"))):
        with forward_ad.dual_level():
            made = forward_ad.make_dual(params, torch.ones_like(params))
            problem = _refused(lambda: call(made), NotImplementedError, *names,
                               "forward-mode AD", "unpack_dual(params).primal")
            call(forward_ad.unpack_dual(made).primal)
        if problem:
            problems.append(f"{name}: {problem}")
    return ok & _report("forward mode, calls with no gradient", not problems,
                        "; ".join(problems) if problems else
                        "a collapsed state, an estimate from shots and sample_batch: a dual "
                        "refused by name, and its primal taken")


def _rotated_references(kernel, rows: list[list[float]], shift_exact: bool) -> dict:
    """CUDA-Q's gradients for one of the ``ROTATED`` kernels, taken here as
    ``check_unordered_controls`` takes its own: CentralDifference from an expectation and
    from the state, and ParameterShift where it is exact. Leaves "cuqml" selected."""
    observe = _controlled_expectation(kernel)
    cudaq.set_target(REFERENCE)
    try:
        return {
            "observe": np.array([_reference_gradient(observe, row) for row in rows]),
            "get_state": np.array([_reference_gradient(_controlled_readout(kernel), row)
                                   for row in rows]),
            "shift": (np.array([_reference_shift(observe, row) for row in rows])
                      if shift_exact else None)}
    finally:
        cudaq.set_target("cuqml")


def check_through_rotation(gates: str, kernel, width: int, takes: str,
                           shift_exact: bool) -> bool:
    """A rotation under controls at an angle per row, by every way to its gradient.

    Against CUDA-Q's CentralDifference: the adjoint, from an expectation and from the
    state, under every strategy that fits -- both ways the per-op sweep stores its states
    among them -- and parameter shift, whose rule for a rotation under controls is the
    four-term one and for a phase the two-term. Against CUDA-Q's ParameterShift where that
    is exact, a kernel of phases. Against the tensor network's reverse mode, which shares
    no gate code with the sweep. And in a batch of one row. The kernel must have compiled
    to the ops it is here for, and the reference must move in each gate's own angle by
    enough that a step left out, or taken at another angle's slot, shows.
    """
    from cuqml.core import autograd
    import cuqml._torch as _torch_surface

    rows = [row[:width] for row in ROTATED_BATCH]
    want = _rotated_references(kernel, rows, shift_exact)
    moves = float(np.abs(want["observe"][:, 10:]).max(axis=0).min())

    key = (len(rows), torch.float32)
    probe = torch.tensor(rows, dtype=torch.float32, device="cuda")
    compiled = _torch_surface._program(kernel, probe, (width,), torch.float32).compiled
    ops = {f"{type(op).__name__}[{getattr(op, 'gate_name', '')}]"
           for op in compiled.kernel_ops}
    names = autograd._feasible(compiled, *key)
    observe = lambda p: cuqml.observe_batch(kernel, CONTROLLED_H, p)  # noqa: E731
    surfaces = (("observe", observe),
                ("get_state", lambda p: _controlled_state_loss(p, kernel)))
    # Each figure named for what is differentiated and what it is held to: CUDA-Q's
    # central difference unless it says otherwise.
    worst = {f"adjoint, {surface}": 0.0 for surface, _ in surfaces}
    try:
        for name in names:
            compiled.__dict__["_backward_choice"] = {key: name}
            for surface, objective in surfaces:
                d = np.abs(_grad(objective, rows) - want[surface]).max()
                worst[f"adjoint, {surface}"] = max(worst[f"adjoint, {surface}"], float(d))
    finally:
        compiled.__dict__.pop("_backward_choice", None)

    adjoint = _grad(observe, rows)
    shift = _grad(lambda p: cuqml.observe_batch(kernel, CONTROLLED_H, p,
                                                diff_method="parameter-shift"), rows)
    worst["parameter shift"] = float(np.abs(shift - want["observe"]).max())
    if shift_exact:
        worst["both vs cudaq's ParameterShift"] = float(max(
            np.abs(adjoint - want["shift"]).max(), np.abs(shift - want["shift"]).max()))
    worst["both, one row"] = float(max(
        np.abs(_grad(objective, rows[:1]) - want["observe"][:1]).max()
        for objective in (observe, lambda p: cuqml.observe_batch(
            kernel, CONTROLLED_H, p, diff_method="parameter-shift"))))
    cudaq.set_target("cuqml-tensornet")
    try:
        worst["adjoint vs cuqml-tensornet's"] = float(
            np.abs(adjoint - _grad(observe, rows)).max())
    finally:
        cudaq.set_target("cuqml")

    if not set(takes.split()) <= ops:
        return _report(f"through {gates}", False,
                       f"compiled to {', '.join(sorted(ops))}, not {takes}")
    if moves < ROTATED_PREMISE:
        return _report(f"through {gates}", False,
                       f"the reference moves by only {moves:.1e} in one gate's own angle")
    ok = {"full", "checkpoint"} <= set(names) and max(worst.values()) < TOL
    return _report(f"through {gates}", ok, "max |d| = "
                   + ", ".join(f"{d:.1e} ({what})" for what, d in worst.items())
                   + f"; the adjoint over {', '.join(names)}; the reference moves "
                   f"{moves:.2f} in each gate's own angle")


def check_rotation_polarity() -> bool:
    """A rotation under controls of different polarity, held as polarities, against the
    kernel that writes ``~q``.

    As ``check_control_polarity`` has it for a fixed gate: CUDA-Q hands ``~q`` over as an
    X either side, so no kernel reaches the polarities ``Circuit.mcr`` takes. Built with
    them -- ``rotated_u3``'s two gates, the second under one control firing on |0> and
    one on |1>, listed in that order -- the circuit is that kernel's, and must have its
    gradient by the adjoint and by parameter shift: which it has only if the forward and
    the reverse step each give every control its own polarity. And the builder, reached
    this way, has the limit of the kernels behind it to refuse by name: a fifth control.
    """
    from cuqml.core.autograd import execute
    from cuqml.core.circuit import Circuit
    from cuqml.core.gates import shift_terms
    import cuqml._torch as _torch_surface

    circuit = Circuit(5)
    for w in range(5):
        circuit.rx(w)
    circuit.mcr("U3", [3], 1)
    circuit.mcr("U3", [4, 0], 2, control_states=[0, 1])
    for w in range(5):
        circuit.ry(w)
    # The builder's slots are in gate order; the kernel reads its two layers first.
    order = list(range(5)) + list(range(10, 16)) + list(range(5, 10))
    rules = [2] * 5 + [*shift_terms("u3", 1), *shift_terms("u3", 2)] + [2] * 5
    terms, _ = _torch_surface._pauli_terms(CONTROLLED_H)
    rows = [row[:16] for row in ROTATED_BATCH]
    want = _rotated_references(rotated_u3, rows, False)["observe"][:, order]
    slots = [[row[k] for k in order] for row in rows]
    compiled = circuit.compile()
    worst = {}
    for method in ("adjoint", "parameter-shift"):
        got = _grad(lambda p: execute(p, compiled, terms, diff_method=method,
                                      shift_rules=rules,
                                      what="cuqml.observe_batch").sum(dim=1), slots)
        worst[method] = float(np.abs(got - want).max())
    try:
        Circuit(6).mcr("RY", [0, 1, 2, 3, 4], 5)
        said = "was accepted"
    except ValueError as e:
        said = str(e)
    refused = "'RY'" in said and "5 controls" in said and "at most 4" in said
    return _report("through u3, 1 of 2 controls held at |0>",
                   max(worst.values()) < TOL and refused,
                   "max |analytic - central diff| = "
                   + ", ".join(f"{d:.2e} ({method})" for method, d in worst.items())
                   + f"; a fifth control: {said[:44]}")


def check_rotation_in_slices() -> bool:
    """Rotations under controls in a batch run in slices, forward and backward.

    As ``check_oversized_observe`` slices ``ansatz``: the free memory the driver reports
    is stood in for, so that three rows are run two to a slice and then one, and one to a
    slice, with the budget left as it really is. The values against cudaq.observe, and
    the gradient by the adjoint and by parameter shift against CentralDifference.
    """
    from cuqml.core import memory
    from cuqml.core.compiler import CompiledCircuit

    kernel, width = rotated_u3, 16
    rows = [row[:width] for row in ROTATED_BATCH]
    want = _rotated_references(kernel, rows, False)["observe"]
    cudaq.set_target(REFERENCE)
    try:
        values = np.array([_controlled_expectation(kernel)(row) for row in rows])
    finally:
        cudaq.set_target("cuqml")

    info, budget, single = (torch.cuda.mem_get_info, memory.budget,
                            CompiledCircuit._forward_single)
    total, room = info()[1], budget()
    sizes, problems = [], []

    def counted(self, params, batch_size, device, dtype):
        sizes.append(batch_size)
        return single(self, params, batch_size, device, dtype)

    worst_v = worst_g = 0.0
    # A five-qubit fp32 row is 256 bytes, which the slicer counts four times over against
    # 40% of the free memory: 2560 bytes free a row.
    row_free = 4 * memory.state_bytes(5, 1, 4) * 5 // 2
    try:
        memory.budget = lambda: room
        CompiledCircuit._forward_single = counted
        for free, slices in ((2 * row_free, [2, 1]), (row_free, [1, 1, 1])):
            torch.cuda.mem_get_info = lambda *_, free=free: (free, total)
            sizes.clear()
            with torch.no_grad():
                got = cuqml.observe_batch(kernel, CONTROLLED_H, torch.tensor(
                    rows, dtype=torch.float32, device="cuda")).cpu().numpy()
            if sizes != slices:
                problems.append(f"{free} bytes free: slices of {sizes}, not {slices}")
            worst_v = max(worst_v, float(np.abs(got - values).max()))
            for method in ("adjoint", "parameter-shift"):
                d = np.abs(_grad(lambda p: cuqml.observe_batch(
                    kernel, CONTROLLED_H, p, diff_method=method), rows) - want).max()
                worst_g = max(worst_g, float(d))
    finally:
        torch.cuda.mem_get_info, memory.budget = info, budget
        CompiledCircuit._forward_single = single
    # The value at the bar ``check_oversized_observe`` holds a sliced one to.
    if worst_v > 1e-5 or worst_g > TOL:
        problems.append(f"value {worst_v:.1e} off cudaq.observe, gradient {worst_g:.1e} "
                        f"off central differences")
    return _report("rotations under controls, in slices", not problems,
                   "; ".join(problems) if problems else
                   f"3 rows, two to a slice and one: value {worst_v:.1e} off cudaq.observe, "
                   f"gradient {worst_g:.1e} off central differences, by either method")


def main() -> int:
    print(f"reference simulator: {REFERENCE}  (cudaq.gradients, own process)")
    expected = reference()
    print("  d<H>/dtheta at row 0: "
          f"{np.array2string(np.array(expected['observe'][0]), precision=4, floatmode='fixed')}\n")

    cudaq.set_target("cuqml")
    print("cuqml:")

    # (name, batched objective, single-vector objective, reference gradients)
    symbols = (
        ("observe", _observe_loss, _observe_loss, expected["observe"]),
        ("get_state", _state_loss, _state_one, expected["state"]),
        ("phased_state", lambda p: _state_loss(p, phased_ansatz),
         lambda p: _state_one(p, phased_ansatz), expected["phased_state"]),
        ("mixed", _mixed_loss, _mixed_loss, expected["mixed"]),
        ("diagonal", _diagonal_loss, _diagonal_loss, expected["diagonal"]),
        ("same_wire", _same_wire_loss, _same_wire_loss, expected["same_wire"]),
        ("ctrl_rot", _ctrl_rot_loss, _ctrl_rot_loss, expected["ctrl_rot"]),
        ("custom", _custom_loss, _custom_loss, expected["custom"]),
    )
    checks = []
    for symbol, batched, single, rows in symbols:
        checks.append(lambda s=symbol, o=single, r=rows: check_single(s, o, r[0]))
        checks.append(lambda s=symbol, o=batched, r=rows: check_batched(s, o, r))
    for symbol, batched, _single, _rows in symbols:
        checks.append(lambda s=symbol, o=batched: check_independence(s, o))
    for symbol, batched, _single, _rows in symbols:
        checks.append(lambda s=symbol, o=batched: check_convergence(s, o))
    checks.append(lambda: check_hybrid(expected["hybrid"]))
    checks.append(lambda: check_after_inference_mode(expected["observe"]))

    # --- diff_method="parameter-shift" ---------------------------------------
    checks.append(lambda: check_shift_vs_cudaq(expected))
    checks.append(lambda: check_shift_four_term(expected))
    for symbol, kernel in (("observe", ansatz), ("diagonal", diagonal_ansatz),
                           ("same_wire", same_wire_ansatz),
                           ("ctrl_rot", ctrl_rot_ansatz),
                           ("custom", custom_ansatz)):
        checks.append(lambda s=symbol, k=kernel: check_shift_matches_adjoint(s, k))
    checks.append(lambda: check_shift_independence("observe", ansatz))
    checks.append(lambda: check_shift_independence("ctrl_rot", ctrl_rot_ansatz))
    checks.append(lambda: check_shift_layer(expected))
    checks.append(check_shift_unknown_method)

    checks.append(check_strategies_agree)
    checks.append(check_bit_reproducible)
    checks.append(check_mega_refuses_what_it_cannot_express)
    checks.append(lambda: check_shared_angle_layer(expected))
    checks.append(check_input_rank)
    checks.append(check_input_rank_1d)
    checks.append(check_weights_dtype_refused)
    checks.append(check_unread_slot)
    checks.append(check_oversized_state)
    checks.append(check_oversized_remedy)
    checks.append(check_unordered_controls)
    checks.append(lambda: check_import_orders(expected["observe"]))

    # --- fixed gates under controls, and ops no path has a step for ----------
    for gate, kernel, takes in CONTROLLED:
        checks.append(lambda g=gate, k=kernel, t=takes:
                      check_through_controlled(g, k, t, expected))
    for held, controls, states, kernel in POLARITIES:
        checks.append(lambda h=held, c=controls, s=states, k=kernel:
                      check_control_polarity(h, c, s, k, expected))
    checks.append(check_unknown_op_refused)
    checks.append(check_unknown_case_refused)
    checks.append(check_unknown_basis_refused)

    # --- memory, second derivatives and forward mode -------------------------
    checks.append(lambda: check_oversized_observe(expected))
    checks.append(lambda: check_warm_allocator(expected))
    checks.append(check_second_derivative_refused)
    checks.append(check_first_derivative_keeps_graph)
    checks.append(lambda: check_sliced_twice_refused(expected["observe"]))
    checks.append(lambda: check_forward_mode(expected))

    # --- rotations under controls, at angles the kernel is given -------------
    for row in ROTATED:
        checks.append(lambda r=row: check_through_rotation(*r))
    checks.append(check_rotation_polarity)
    checks.append(check_rotation_in_slices)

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
    raise SystemExit(emit_reference() if "--reference" in sys.argv else main())
