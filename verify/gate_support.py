#!/usr/bin/env python3
"""Print the gate-support matrix for the cuqml target.

Every row is *measured*, not asserted: each construct is run on the target and, where
it has a deterministic state, checked amplitude-for-amplitude against CUDA-Q's own
`qpp-cpu` simulator. A gate that runs but returns the wrong state reports `WRONG`, not
`ok` -- silently wrong is the failure mode that matters here, and it is invisible to a
support table built by reading code.

    python verify/gate_support.py            # table
    python verify/gate_support.py --markdown # table as markdown

Regenerate this after any dispatch change; the README table is a copy of its output.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import cudaq
import numpy as np

# A caller-supplied unitary, which is what `cudaq.register_operation` is for. Registered
# at import because a kernel referring to one has to resolve it at decoration time.
_H = 1.0 / np.sqrt(2.0) * np.array([1, 1, 1, -1], dtype=complex)
# H on the high bit, then a CNOT it controls: not symmetric under exchanging its targets,
# and not the identity on any input. This was a SWAP, which is symmetric -- applied in the
# wrong target order it gave the same state, so k_custom_2q_desc, the row that exists to
# catch exactly that, could not fail.
_BELL2Q = (np.eye(4, dtype=complex)[[0, 1, 3, 2]]
           @ np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2.0), np.eye(2))).reshape(-1)
_NON_UNITARY = np.array([1.0, 0.0, 0.0, 2.0], dtype=complex)      # diag(1, 2)

cudaq.register_operation("custom_1q", _H)
cudaq.register_operation("custom_2q", _BELL2Q)
cudaq.register_operation("custom_bad", _NON_UNITARY)
# Custom operations under built-in gates' names in another case, which CUDA-Q takes for
# the custom operation: a kernel's gates are s, x, y, rx, r1 and swap. The matrix is none
# of those gates', so the gate applied in its place gives another state.
_OFF_NAME = np.array([0, 1j, 1, 0], dtype=complex)
for _name in ("S", "X", "Y", "Rx", "R1"):
    cudaq.register_operation(_name, _OFF_NAME)
cudaq.register_operation("Swap", _BELL2Q)

TARGETS = ["cuqml"]
REFERENCE = "qpp-cpu"
TOL = 1e-4

# ---------------------------------------------------------------- kernels --
# One kernel per construct. @cudaq.kernel needs source `inspect` can recover, so these
# have to be module-level functions in a real file.


@cudaq.kernel
def k_fixed_1q():
    q = cudaq.qvector(2)
    h(q[0]); x(q[1]); y(q[0]); z(q[1]); s(q[0]); t(q[1]); sdg(q[0]); tdg(q[1])


@cudaq.kernel
def k_rot_1q():
    q = cudaq.qvector(2)
    h(q[0]); h(q[1])
    rx(0.3, q[0]); ry(0.5, q[1]); rz(0.7, q[0])


@cudaq.kernel
def k_r1():
    q = cudaq.qvector(2)
    h(q[0]); h(q[1]); r1(0.4, q[0])


@cudaq.kernel
def k_u3():
    q = cudaq.qvector(2)
    h(q[0]); h(q[1]); u3(0.3, 0.4, 0.5, q[0])


@cudaq.kernel
def k_u3_fused():
    """u3 beside another rotation on a different wire, so the layer fuses them.

    Standing alone, u3 takes a path of its own; beside a neighbour it is swept into a
    fused parametric layer, and that is the shape that has to give the same amplitudes.
    """
    q = cudaq.qvector(2)
    h(q[0]); h(q[1]); u3(0.3, 0.4, 0.5, q[0]); rz(0.6, q[1])


@cudaq.kernel
def k_swap():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); swap(q[0], q[2])


@cudaq.kernel
def k_exp_pauli():
    q = cudaq.qvector(2)
    h(q[0]); exp_pauli(0.5, q, "XY")


@cudaq.kernel
def k_cx():
    q = cudaq.qvector(2)
    h(q[0]); x.ctrl(q[0], q[1])


@cudaq.kernel
def k_cy():
    q = cudaq.qvector(2)
    h(q[0]); ry(0.4, q[1]); y.ctrl(q[0], q[1])


@cudaq.kernel
def k_cz():
    q = cudaq.qvector(2)
    h(q[0]); h(q[1]); z.ctrl(q[0], q[1])


@cudaq.kernel
def k_crot():
    q = cudaq.qvector(2)
    h(q[0]); rx.ctrl(0.3, q[0], q[1]); ry.ctrl(0.4, q[0], q[1]); rz.ctrl(0.5, q[0], q[1])


@cudaq.kernel
def k_cr1():
    q = cudaq.qvector(2)
    h(q[0]); h(q[1]); r1.ctrl(0.4, q[0], q[1])


@cudaq.kernel
def k_ccx():
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); x.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def k_ccy():
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); ry(0.3, q[2]); y.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def k_ccz():
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); h(q[2]); z.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def k_neg_ctrl():
    q = cudaq.qvector(2)
    h(q[0]); x.ctrl(~q[0], q[1])


@cudaq.kernel
def k_mcx3():
    q = cudaq.qvector(4)
    h(q[0]); h(q[1]); h(q[2]); x.ctrl(q[0], q[1], q[2], q[3])


@cudaq.kernel
def k_ch():
    q = cudaq.qvector(2)
    h(q[0]); h.ctrl(q[0], q[1])


@cudaq.kernel
def k_cswap():
    q = cudaq.qvector(3)
    h(q[0]); x(q[1]); swap.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def k_reset():
    """Reset a qubit in a product state, so the result is deterministic.

    Resetting an *entangled* qubit is measure-then-flip, so the surviving branch is
    random and no single state can be compared against a reference. That belongs in a
    distribution test, not here.
    """
    q = cudaq.qvector(2)
    x(q[0]); reset(q[0]); h(q[1])


@cudaq.kernel
def k_mz():
    q = cudaq.qvector(2)
    h(q[0]); x.ctrl(q[0], q[1]); mz(q)


@cudaq.kernel
def k_mid_circuit():
    q = cudaq.qvector(2)
    h(q[0])
    if mz(q[0]):
        x(q[1])
    mz(q)


# (label, kernel, uses_measurement)
@cudaq.kernel
def k_qaoa_layer():
    """RZZ chain then an RX mixer -- the compiler fuses these into one QAOA layer."""
    q = cudaq.qvector(4)
    h(q[0]); h(q[1]); h(q[2]); h(q[3])
    for j in range(3):
        x.ctrl(q[j], q[j + 1]); rz(0.3 + 0.2 * j, q[j + 1]); x.ctrl(q[j], q[j + 1])
    rx(0.9, q[0]); rx(0.9, q[1]); rx(0.9, q[2]); rx(0.9, q[3])


@cudaq.kernel
def k_bsp():
    """An H layer and two QAOA layers -- the shape the compiler fuses into one op."""
    q = cudaq.qvector(4)
    h(q[0]); h(q[1]); h(q[2]); h(q[3])
    for r in range(2):
        for j in range(3):
            x.ctrl(q[j], q[j + 1]); rz(0.2 + 0.1 * (3 * r + j), q[j + 1])
            x.ctrl(q[j], q[j + 1])
        rx(0.4 + 0.3 * r, q[0]); rx(0.4 + 0.3 * r, q[1])
        rx(0.4 + 0.3 * r, q[2]); rx(0.4 + 0.3 * r, q[3])


@cudaq.kernel
def k_custom_1q():
    q = cudaq.qvector(2)
    h(q[0]); custom_1q(q[1])


@cudaq.kernel
def k_custom_2q():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); custom_2q(q[0], q[2])


@cudaq.kernel
def k_custom_2q_desc():
    """The same gate with its targets listed high-to-low.

    CUDA-Q indexes the matrix by the order the kernel wrote the targets in; the kernels
    index by ascending qubit. This is the row that fails if the matrix is not permuted
    into that order -- and it cannot be caught by an ascending case, where the two
    conventions agree.
    """
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); custom_2q(q[2], q[0])


@cudaq.kernel
def k_custom_1q_ctrl():
    q = cudaq.qvector(3)
    h(q[0]); h(q[1]); custom_1q.ctrl(q[0], q[2])


@cudaq.kernel
def k_custom_2q_ctrl():
    q = cudaq.qvector(4)
    h(q[0]); h(q[1]); custom_2q.ctrl(q[0], q[1], q[3])


@cudaq.kernel
def k_custom_non_unitary():
    q = cudaq.qvector(1)
    h(q[0]); custom_bad(q[0])


CASES = [
    ("h x y z s t sdg tdg", k_fixed_1q, False),
    ("rx ry rz", k_rot_1q, False),
    ("r1", k_r1, False),
    ("u3", k_u3, False),
    ("swap", k_swap, False),
    ("exp_pauli", k_exp_pauli, False),
    ("x.ctrl (1 control)", k_cx, False),
    ("y.ctrl (1 control)", k_cy, False),
    ("z.ctrl (1 control)", k_cz, False),
    ("rx/ry/rz.ctrl", k_crot, False),
    ("r1.ctrl", k_cr1, False),
    ("x.ctrl (2 controls)", k_ccx, False),
    ("y.ctrl (2 controls)", k_ccy, False),
    ("z.ctrl (2 controls)", k_ccz, False),
    ("negated control ~q", k_neg_ctrl, False),
    ("x.ctrl (3 controls)", k_mcx3, False),
    ("h.ctrl", k_ch, False),
    ("swap.ctrl", k_cswap, False),
    ("reset", k_reset, False),
    ("u3 in a fused layer", k_u3_fused, False),
    ("mz", k_mz, True),
    ("mid-circuit mz + branch", k_mid_circuit, True),
    # Shapes the compiler fuses into a single op. Gate-by-gate coverage does not reach
    # them: the fusion is chosen at compile time, so only a circuit of the right shape
    # exercises it.
    ("fused QAOA layer", k_qaoa_layer, False),
    ("fused BSP (H + 2 QAOA)", k_bsp, False),
    # cudaq.register_operation: a matrix rather than a named gate, so the shape is the
    # whole dispatch. The descending-target row is the one that pins the basis order.
    ("register_operation, 1 qubit", k_custom_1q, False),
    ("register_operation, 2 qubits", k_custom_2q, False),
    ("register_operation, descending targets", k_custom_2q_desc, False),
    ("register_operation, 1 control", k_custom_1q_ctrl, False),
    ("register_operation, 2Q + 1 control", k_custom_2q_ctrl, False),
]


# Why a row is not "yes" on both. Keyed by construct label; absent means no blocker.
BLOCKERS = {
    "mid-circuit mz + branch":
        "CUDA-Q API restriction, not a backend gap - use cudaq.run",
    "swap.ctrl":
        "expanded to x.ctrl/ccx (3 passes): SWAP is a 4x4 on two targets, so the "
        "multi-controlled kernel cannot express it",
}


# --------------------------------------------------- controls, in any order --
# A controlled gate does not depend on the order its controls are listed in, and CUDA-Q's
# simulators take them in any. One kernel per path a control list travels, each with its
# controls out of ascending order and every wire in a state of its own, so a control taken
# for another qubit changes the amplitudes rather than hiding behind a symmetry.


@cudaq.kernel
def k_ctrl_above():
    """One control has no order to be out of, only a side of its target to be on."""
    q = cudaq.qvector(3)
    h(q[2]); ry(0.4, q[1]); ry(0.9, q[0])
    x.ctrl(q[2], q[1]); y.ctrl(q[2], q[0]); z.ctrl(q[1], q[0]); h.ctrl(q[2], q[1])


@cudaq.kernel
def k_crot_above():
    q = cudaq.qvector(2)
    h(q[1]); ry(0.6, q[0])
    rx.ctrl(0.3, q[1], q[0]); ry.ctrl(0.4, q[1], q[0]); rz.ctrl(0.5, q[1], q[0])
    r1.ctrl(0.7, q[1], q[0])


@cudaq.kernel
def k_ccx_unordered():
    q = cudaq.qvector(3)
    h(q[0]); ry(1.9, q[1]); ry(0.3, q[2])
    x.ctrl(q[1], q[0], q[2]); x.ctrl(q[2], q[1], q[0])


@cudaq.kernel
def k_ccy_unordered():
    q = cudaq.qvector(4)
    h(q[3]); ry(1.9, q[1]); ry(0.3, q[0])
    y.ctrl(q[3], q[1], q[0])


@cudaq.kernel
def k_ccz_unordered():
    q = cudaq.qvector(3)
    h(q[0]); ry(1.9, q[1]); ry(0.3, q[2])
    z.ctrl(q[2], q[0], q[1])


@cudaq.kernel
def k_mcx3_unordered():
    q = cudaq.qvector(4)
    h(q[0]); ry(1.9, q[2]); ry(1.2, q[3]); ry(0.3, q[1])
    x.ctrl(q[2], q[0], q[3], q[1])


@cudaq.kernel
def k_ccrot_unordered():
    """Rotations under two controls, which are built from the matrix CUDA-Q hands over."""
    q = cudaq.qvector(3)
    h(q[2]); ry(1.9, q[0]); ry(0.6, q[1])
    rx.ctrl(0.3, q[2], q[0], q[1]); ry.ctrl(0.4, q[2], q[0], q[1])
    rz.ctrl(0.5, q[2], q[0], q[1]); r1.ctrl(0.7, q[2], q[0], q[1])


@cudaq.kernel
def k_cswap_above():
    """The Fredkin expansion lists controls of its own: the control, then a target."""
    q = cudaq.qvector(3)
    h(q[2]); x(q[0]); ry(0.6, q[1])
    swap.ctrl(q[2], q[0], q[1])


@cudaq.kernel
def k_ccswap_unordered():
    q = cudaq.qvector(4)
    h(q[3]); ry(1.9, q[0]); x(q[1]); ry(0.6, q[2])
    swap.ctrl(q[3], q[0], q[1], q[2])


@cudaq.kernel
def k_custom_1q_ctrl_unordered():
    q = cudaq.qvector(3)
    h(q[2]); ry(1.9, q[0]); ry(0.6, q[1])
    custom_1q.ctrl(q[2], q[0], q[1])


@cudaq.kernel
def k_custom_2q_ctrl_unordered():
    q = cudaq.qvector(4)
    h(q[3]); ry(1.9, q[1]); ry(0.6, q[0])
    custom_2q.ctrl(q[3], q[1], q[0], q[2])


@cudaq.kernel
def k_mcx4_unordered():
    q = cudaq.qvector(5)
    h(q[0]); ry(1.9, q[2]); ry(1.2, q[4]); ry(2.2, q[1]); ry(0.3, q[3])
    x.ctrl(q[2], q[0], q[4], q[1], q[3])


@cudaq.kernel
def k_controlled_body(q: cudaq.qview):
    h(q[0]); x.ctrl(q[1], q[0]); ry(0.37, q[1]); t(q[0]); y.ctrl(q[0], q[1]); x(q[1])
    rz(0.4, q[0]); z.ctrl(q[0], q[1]); s(q[1]); custom_2q(q[1], q[0]); z(q[0])
    rx.ctrl(0.9, q[1], q[0]); swap(q[0], q[1])


@cudaq.kernel
def k_control_kernel():
    """cudaq.control: how a kernel meets an unordered control list without writing one.

    Every gate of the body gains the outer controls, ahead of any of its own. Here they
    sit on either side of the body's qubits, so every list arrives out of order: two
    controls on the body's plain gates, three on its controlled ones.
    """
    q = cudaq.qvector(4)
    h(q[3]); ry(1.9, q[0]); ry(0.6, q[1]); ry(1.2, q[2])
    cudaq.control(k_controlled_body, [q[3], q[0]], q[1:3])


ORDER_CASES = [
    ("x/y/z/h.ctrl, control above target", k_ctrl_above, False),
    ("rx/ry/rz/r1.ctrl, control above target", k_crot_above, False),
    ("x.ctrl (2 controls), unordered", k_ccx_unordered, False),
    ("y.ctrl (2 controls), unordered", k_ccy_unordered, False),
    ("z.ctrl (2 controls), unordered", k_ccz_unordered, False),
    ("x.ctrl (3 controls), unordered", k_mcx3_unordered, False),
    ("rx/ry/rz/r1.ctrl (2 controls), unordered", k_ccrot_unordered, False),
    ("swap.ctrl, control above its targets", k_cswap_above, False),
    ("swap.ctrl (2 controls), unordered", k_ccswap_unordered, False),
    ("register_operation, 2 unordered controls", k_custom_1q_ctrl_unordered, False),
    ("register_operation, 2Q, unordered controls", k_custom_2q_ctrl_unordered, False),
    ("x.ctrl (4 controls), unordered", k_mcx4_unordered, False),
    ("cudaq.control, controls around the body", k_control_kernel, False),
]
CASES += ORDER_CASES


# -------------------------------------- custom operations, by matrix not name --
# A custom operation is the matrix it was registered with, whatever it is called. One
# kernel for each table the target reads a gate's name from. Each wire the operation acts
# on is turned and phased first, unevenly: on an even superposition the operation and the
# gate its name folds to can leave one state, as _OFF_NAME's adjoint and sdg do. These are
# no rows of the table above, which has register_operation's: _check_custom_names judges
# them.
@cudaq.kernel
def k_named_s():
    q = cudaq.qvector(2)
    ry(0.6, q[0]); rz(1.1, q[0]); h(q[1]); S(q[0])


@cudaq.kernel
def k_named_cx():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); rz(1.1, q[1]); h(q[2]); X.ctrl(q[0], q[1])


@cudaq.kernel
def k_named_cy():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); rz(1.1, q[1]); h(q[2]); Y.ctrl(q[0], q[1])


@cudaq.kernel
def k_named_rx():
    q = cudaq.qvector(2)
    ry(0.6, q[0]); rz(1.1, q[0]); h(q[1]); Rx(q[0])


@cudaq.kernel
def k_named_r1():
    q = cudaq.qvector(2)
    ry(0.6, q[0]); rz(1.1, q[0]); h(q[1]); R1(q[0])


@cudaq.kernel
def k_named_cswap():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); rz(1.1, q[1]); ry(1.3, q[2]); Swap.ctrl(q[0], q[1], q[2])


#: (the operation and the gate its name folds to, kernel), a table of names to each.
NAME_CASES = [
    ("operation S, not gate s", k_named_s),
    ("operation X.ctrl, not gate x", k_named_cx),
    ("operation Y.ctrl, not gate y", k_named_cy),
    ("operation Rx, not gate rx", k_named_rx),
    ("operation R1, not gate r1", k_named_r1),
    ("operation Swap.ctrl, not gate swap", k_named_cswap),
]


# The same under a built-in gate's own name. sdg.ctrl, sdg.adj and swap.adj spell no
# built-in gate: CUDA-Q compiles them only once the name is registered, and then hands
# the registered matrix over under the gate's name, while plain sdg and swap stay the
# gates. A registration lasts the process, so these run in one of their own, which
# _own_names is, and never in this one.
@cudaq.kernel
def k_own_sdg_ctrl():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); rz(1.1, q[1]); h(q[2]); sdg(q[2]); sdg.ctrl(q[0], q[1])


@cudaq.kernel
def k_own_sdg_adj():
    q = cudaq.qvector(2)
    ry(0.6, q[0]); rz(1.1, q[0]); h(q[1]); sdg(q[1]); sdg.adj(q[0])


@cudaq.kernel
def k_own_tdg_ctrl():
    q = cudaq.qvector(3)
    h(q[0]); ry(0.6, q[1]); rz(1.1, q[1]); h(q[2]); tdg(q[2]); tdg.ctrl(q[0], q[1])


@cudaq.kernel
def k_own_tdg_adj():
    q = cudaq.qvector(2)
    ry(0.6, q[0]); rz(1.1, q[0]); h(q[1]); tdg(q[1]); tdg.adj(q[0])


@cudaq.kernel
def k_own_swap_adj():
    q = cudaq.qvector(3)
    ry(0.6, q[0]); rz(1.1, q[0]); ry(1.3, q[1]); h(q[2]); swap(q[1], q[2])
    swap.adj(q[0], q[1])


#: (the operation and the gate it runs beside in its kernel, kernel).
OWN_CASES = [
    ("operation sdg.ctrl, beside gate sdg", k_own_sdg_ctrl),
    ("operation sdg.adj, beside gate sdg", k_own_sdg_adj),
    ("operation tdg.ctrl, beside gate tdg", k_own_tdg_ctrl),
    ("operation tdg.adj, beside gate tdg", k_own_tdg_adj),
    ("operation swap.adj, beside gate swap", k_own_swap_adj),
]


# A control listed twice. These two kernels stay exactly as written, and no other is added
# before it has run alone under a memory cap. In every case measured, CUDA-Q 0.16 refused
# a repeated control only where the gate just before acted on that qubit -- the h(q[0])
# here. With that h on another qubit or absent, or another qubit repeated, cudaq.get_state
# did not return: the process grew until the cap killed it, and uncapped that is the
# host's memory. The same on qpp-cpu with cuqml not imported as on cuqml, whose engine
# was never handed the gate.
@cudaq.kernel
def k_ccx_repeated():
    q = cudaq.qvector(3)
    h(q[0]); x.ctrl(q[0], q[0], q[2])


@cudaq.kernel
def k_ccy_repeated():
    q = cudaq.qvector(3)
    h(q[0]); y.ctrl(q[0], q[0], q[2])


def evaluate(target: str, kernel, uses_measurement: bool, ref):
    """Return (status, detail) for one construct on one target."""
    cudaq.set_target(target)
    try:
        if uses_measurement:
            counts = cudaq.sample(kernel, shots_count=400)
            return "ok", f"{len(counts)} outcomes"
        state = np.array(cudaq.get_state(kernel), dtype=complex)
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())
        return "unsupported", msg
    if ref is None:
        return "ok", ""
    if state.shape != ref.shape:
        return "WRONG", f"shape {state.shape} vs {ref.shape}"
    worst = float(np.abs(state - ref).max())
    return ("ok", f"{worst:.1e}") if worst < TOL else ("WRONG", f"max err {worst:.1e}")


def _check_non_unitary_refused(markdown: bool) -> int:
    """A non-unitary custom operation must be refused, and CUDA-Q must not be.

    A deliberate divergence, so it is asserted in both directions rather than assumed.
    ``qpp-cpu`` accepts ``diag(1, 2)`` and hands back a state of norm^2 = 2.5; every
    probability and expectation taken from it is then wrong with nothing to signal it.
    Rule 2 says match CUDA-Q's error behaviour and rule 5 says refuse rather than compute
    under a false label -- here rule 5 wins, and this records that it was a choice.
    """
    cudaq.set_target(REFERENCE)
    try:
        st = np.array(cudaq.get_state(k_custom_non_unitary), dtype=complex)
        norm = float((np.abs(st) ** 2).sum())
        cudaq_accepts = abs(norm - 1.0) > 1e-6
    except Exception:  # noqa: BLE001
        cudaq_accepts, norm = False, float("nan")

    cudaq.set_target("cuqml")
    try:
        cudaq.get_state(k_custom_non_unitary)
        refused, detail = False, "cuqml accepted it"
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())
        refused = "not unitary" in msg
        detail = msg[msg.find("cuqml target: custom"):][:78]

    ok = refused and cudaq_accepts
    if not markdown:
        print(f"\n{'non-unitary custom op refused':<40} "
              f"{'ok' if ok else 'FAILED':<8} {detail}")
        print(f"{'  (qpp-cpu accepts it, norm^2 = ' + f'{norm:.2f})':<40} "
              f"{'':8} deliberate divergence: rule 5 over rule 2")
    return 0 if ok else 1


def _check_control_order(rows: list, markdown: bool) -> int:
    """On ORDER_CASES a refusal is a failure too, not a cell of the table.

    The table prints a construct cuqml refuses as `unsupported` and moves on, which is
    right for a gate with no kernel. These have one, and qpp-cpu takes each of them: the
    only thing a refusal here could be about is the order the kernel listed its controls
    in. A wrong state is counted with the rest of the table.
    """
    labels = {label for label, _, _ in ORDER_CASES}
    refused = [label for label, results in rows
               if label in labels and results["cuqml"][0] not in ("ok", "WRONG")]
    if not markdown:
        print(f"\n{'controls in any order':<40} {'FAILED' if refused else 'ok':<8} "
              + (f"not run: {'; '.join(refused)}" if refused else
                 f"{len(labels)} constructs, none refused"))
    return len(refused)


def _check_repeated_control_refused(markdown: bool) -> int:
    """A control listed twice is not an order to put right: it must still be refused.

    CUDA-Q refuses these two kernels too -- measured, ``qpp-cpu`` raises from
    ``qpp::applyCTRL`` -- so for them this matches its error behaviour, and is asserted
    on both sides. For them only: the note beside the kernels says what CUDA-Q does with
    their neighbours. cuqml's refusal has to say which qubits, on each path one reaches:
    the dense binding for ``x``, and the multi-controlled builder for ``y``, which has the
    gate's name to give as well.
    """
    failed = 0
    for label, kernel, names in (
            ("x.ctrl(q0, q0, q2) refused", k_ccx_repeated, ("[0, 0]", "[2]")),
            ("y.ctrl(q0, q0, q2) refused", k_ccy_repeated, ("[0, 0]", "'Y'"))):
        said = {}
        for target in (REFERENCE, "cuqml"):
            cudaq.set_target(target)
            try:
                cudaq.get_state(kernel)
                said[target] = None
            except Exception as e:  # noqa: BLE001
                said[target] = " ".join(str(e).split())
        mine = said["cuqml"]
        ok = (said[REFERENCE] is not None and mine is not None
              and all(name in mine for name in names))
        failed += not ok
        if not markdown:
            detail = "cuqml accepted it" if mine is None else mine.split("raised: ")[-1]
            print(f"{label:<40} {'ok' if ok else 'FAILED':<8} {detail[:78]}"
                  f"{'' if said[REFERENCE] else ' -- and qpp-cpu ACCEPTS it'}")
    return failed


def _named(cases: list) -> list:
    """``(label, status, detail)`` for each case: ``evaluate`` on cuqml, against the state
    qpp-cpu returns for the same kernel."""
    out = []
    for label, kernel in cases:
        cudaq.set_target(REFERENCE)
        ref = np.array(cudaq.get_state(kernel), dtype=complex)
        out.append((label, *evaluate("cuqml", kernel, False, ref)))
    return out


def _own_names() -> int:
    """The process ``_check_custom_names`` starts: OWN_CASES, with their names registered.
    The answer is its last line, whatever CUDA-Q prints before it."""
    for name in ("sdg", "tdg"):
        cudaq.register_operation(name, _OFF_NAME)
    cudaq.register_operation("swap", _BELL2Q)
    print(json.dumps(_named(OWN_CASES)))
    return 0


def _check_custom_names(markdown: bool) -> int:
    """A custom operation is its matrix under any name, a built-in gate's among them.

    Anything but ``ok`` fails, a refusal as much as a wrong state, as on ORDER_CASES.
    Each is a custom operation, which the target has a kernel for and qpp-cpu takes: the
    only thing a refusal here could be about is the name.
    """
    rows = _named(NAME_CASES)
    done = subprocess.run([sys.executable, __file__, "--own-names"],
                          capture_output=True, text=True)
    try:
        rows += [tuple(row) for row in json.loads(done.stdout.strip().split("\n")[-1])]
    except ValueError:
        said = " ".join((done.stderr or done.stdout).split())
        rows.append(("operations under a gate's own name", "unsupported", said[-78:]))
    if not markdown:
        print()
        for label, status, detail in rows:
            note = f"max err vs {REFERENCE}: {detail}" if status == "ok" else detail[:78]
            print(f"{label:<40} {'ok' if status == 'ok' else 'FAILED':<8} {note}")
    return sum(status != "ok" for _, status, _ in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markdown", action="store_true", help="emit a markdown table")
    args = ap.parse_args()

    # Reference states from qpp-cpu, for every construct that has a deterministic one.
    cudaq.set_target(REFERENCE)
    refs = {}
    unsupported_by_reference = set()
    for label, kernel, uses_measurement in CASES:
        if uses_measurement:
            refs[label] = None
            try:
                cudaq.sample(kernel, shots_count=10)
            except Exception:  # noqa: BLE001
                unsupported_by_reference.add(label)
            continue
        try:
            refs[label] = np.array(cudaq.get_state(kernel), dtype=complex)
        except Exception:  # noqa: BLE001
            refs[label] = None
            unsupported_by_reference.add(label)

    rows = []
    for label, kernel, uses_measurement in CASES:
        results = {t: evaluate(t, kernel, uses_measurement, refs[label]) for t in TARGETS}
        if label in unsupported_by_reference:
            # CUDA-Q itself refuses this; not a cuqml limitation.
            results = {t: ("n/a", f"{REFERENCE} refuses it too") for t in TARGETS}
        rows.append((label, results))

    if args.markdown:
        print("| construct | `cuqml` (CuTe) | blocker |")
        print("|---|---|---|")
        for label, results in rows:
            cells = []
            for t in TARGETS:
                st = results[t][0]
                cells.append({"ok": "yes", "WRONG": "**wrong**",
                              "n/a": "n/a"}.get(st, "**no**"))
            print(f"| `{label}` | {cells[0]} | {BLOCKERS.get(label, '-')} |")
    else:
        w = max(len(label) for label, _ in rows) + 2
        print(f"{'construct':<{w}} {'cuqml (CuTe)':<16} note")
        print("-" * (w + 60))
        for label, results in rows:
            status, detail = results[TARGETS[0]]
            note = ""
            if status == "unsupported":
                note = detail[:70]
            elif status == "ok" and detail:
                note = f"max err vs {REFERENCE}: {detail}"
            print(f"{label:<{w}} {status:<16} {note}")

    bad = sum(1 for _, r in rows
              if any(r[t][0] == "WRONG" for t in TARGETS))
    # Before the refusals below: qpp-cpu keeps the qubits of a kernel it has refused, and
    # the next state it returns is that much wider than its kernel.
    names = _check_custom_names(args.markdown)
    bad += _check_non_unitary_refused(args.markdown)
    order = (_check_control_order(rows, args.markdown)
             + _check_repeated_control_refused(args.markdown))
    print(f"\n{bad} construct(s) produced a WRONG result" if bad else
          "\nno construct produced a wrong result")
    # The control-order checks fail the run as a wrong result does, without being counted
    # as one: the line above stays a statement about the states that were returned. Their
    # failure gets a line of its own, so that no run -- the markdown one prints none of
    # their detail -- exits 1 without saying why.
    if order:
        print(f"{order} control-order check(s) FAILED"
              + ("; run without --markdown for each" if args.markdown else ""))
    # The same for a custom operation taken for the gate of its name, or refused over it.
    if names:
        print(f"{names} custom-operation name check(s) FAILED"
              + ("; run without --markdown for each" if args.markdown else ""))
    return 1 if bad or order or names else 0


if __name__ == "__main__":
    raise SystemExit(_own_names() if "--own-names" in sys.argv else main())
