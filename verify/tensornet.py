#!/usr/bin/env python3
"""The cuqml-tensornet target: selection, expectations and gradients, and its refusals.

``cudaq.set_target("cuqml-tensornet")`` selects the tensor-network build of the plugin,
and ``option="fp64"`` its fp64 build. Expectation values -- ``cudaq.observe``,
``cuqml.observe_batch`` and ``cuqml.TorchLayer`` -- are contractions, compared with the
call that means the same thing on CUDA-Q at the same precision: ``qpp-cpu`` where a state
vector fits, and CUDA-Q's own ``tensornet`` at widths where it does not. Every gate is
checked through all 255 Pauli expectations of a four-qubit state, which fix the state up
to a global phase. Gradients, by reverse mode and by parameter shift alike, are compared
with cuqml's state-vector adjoint where both fit -- the same object computed two ways --
and with CUDA-Q's ParameterShift on ``tensornet`` at width, where every angle is a
single-qubit rotation's and the shift is exact. Under a control, where that two-term rule
is wrong, parameter shift is compared with CUDA-Q's CentralDifference instead; and it is
checked run in slices, as it runs when its shifted rows do not fit at once.

Sampling is checked exactly where the outcome is a basis state -- at 4 qubits against
qpp-cpu, at 100 against tensornet -- and statistically elsewhere: a small distribution
within the spread qpp-cpu shows against the exact one, and at widths no state vector
holds, the marginals at each end and the middle of the chain and their neighbours'
correlations within five standard errors of tensornet's exact expectations. Under
``explicit_measurements`` CUDA-Q keys a shot in the order the ``mz`` calls ran, not by
ascending qubit, so a kernel measured out of that order is held to qpp-cpu under each flag:
to the bit on basis states whose two keys differ, and within qpp-cpu's own spread on a
state whose two orders are two distributions.

A call made a second time is recorded and replayed from then on, so the same calls are
checked again on that path, with PyTorch's gradcheck and gradgradcheck through it; and a
gradient summed over many terms is checked the same bit for bit on every call.

Forward-mode AD, which the target has no rule for, must be refused rather than answered
with no tangent, for expectations, amplitudes and ``TorchLayer``'s of each. A dual in the
angles -- a dual tensor, or torch's forward-mode jacobian -- by torch on a call's first
run, and by name once the call is recorded, where a replay left the tangent behind. A dual
in the cotangent -- a gradient taken under a dual weight, its graph kept or not, and a
gradient's own -- by name on both, where a backward pass's kernels read its values alone.
A call that carries no gradient refuses a dual as it refuses angles that require grad.
Reverse mode on that same recording is then checked as every replay is.

Each step is one of three launches: the original kernel, a tiled one for a large matrix
product, or a group of independent small steps in one launch, as an unrecorded call makes
them. Steps drawn at random of both sizes are checked against torch.einsum in complex128 on
operands made awkward at the precision they are read in; steps built to tile in shapes from
8 to 64 a side, with partial tiles and part-empty blocks, the same way; calls large enough
to tile against the state vector's adjoint, one at an odd batch on rows across it; and a
call's first run, grouped, against its replay bit for bit -- each seen by the names of the
kernels it launched to have taken the path it checks.

Amplitudes -- ``get_state_batch(...).amplitudes``, which here contracts the basis states it
is asked for, as ``cudaq.get_state`` does on ``tensornet`` -- are compared amplitude for
amplitude, global phase included, with qpp-cpu's state for every group of constructs, and at
widths no state vector holds with tensornet's own amplitudes. Their derivatives are compared
with the state vector's adjoint where it holds the kernel, and otherwise with exact rules
taken from CUDA-Q's amplitudes themselves; and ``TorchLayer``'s amplitudes with both. An
amplitude call's first run, grouped, is checked against its replay bit for bit, as an
expectation's is.

Reverse mode is the one gradient that can be differentiated again, so its Hessians -- an
expectation's and an amplitude's, on a first call and on a replayed one -- are compared
with second central differences of CUDA-Q's own values on qpp-cpu; and parameter shift,
whose gradient is taken once, is checked to refuse a second derivative by name.

What the target does not do yet -- measure or reset within a kernel -- and what it never
will -- hold every amplitude of a state at once -- is refused by name. A refusal must also
leave nothing behind: every build of the plugin drives one Python session, and CUDA-Q
keeps a failed kernel's qubits, so a clean kernel runs after each refusal, and the state
vector between them. What the surface refuses before either engine sees it -- a tensor not
on the GPU, an array, a list of operators, a kernel that branches on a measurement -- is
refused here by the call's name too, as on ``cuqml``.

A custom operation is the matrix CUDA-Q hands over for it, whatever else is the same. Its
name registered again with another matrix and a kernel written after -- the operation
plain, under a control, on two qubits, or inside a kernel the kernel calls, each alone in
its kernel -- and an operation beside its adjoint on the same qubits, are held to qpp-cpu
through ``cudaq.observe``, ``cudaq.sample`` and amplitudes, where the session finds
another kernel's network kept. So is an operation registered under a built-in gate's
name: in another case, one kernel for each table a target reads a gate's name from; and
under the gate's own name, where it runs beside the gate itself, in a process of its own.
The networks the session builds are counted: one for a kernel at any angles, one for each
matrix.

    python verify/tensornet.py

Exits non-zero if any check fails.
"""
from __future__ import annotations

import itertools
import json
import re
import subprocess
import sys

import cuqml  # noqa: F401  -- before cudaq; see its module docstring
import cudaq
import numpy as np
import torch

REFERENCE = "qpp-cpu"
#: Agreement with an exact reference at each precision, per unit of the observable's
#: coefficients: fp32's floor, and fp64's.
BAR = {"fp32": 1e-5, "fp64": 1e-10}
DTYPE = {"fp32": torch.float32, "fp64": torch.float64}

#: (target, option, the plugin it must select, at what precision). No option is fp32, as
#: on cuqml, though CUDA-Q's own tensornet defaults to fp64.
SELECTIONS = [
    ("cuqml-tensornet", None, "cuqml_tn_fp32", "fp32"),
    ("cuqml-tensornet", "fp64", "cuqml_tn_fp64", "fp64"),
    ("cuqml", None, "cuqml_sv_fp32", "fp32"),
    ("cuqml", "fp64", "cuqml_sv_fp64", "fp64"),
]

_H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
# Not symmetric under exchanging its targets, as SWAP and iSWAP are, so applied in the
# wrong target order it gives another state.
_rng = np.random.default_rng(11)
_U2 = np.linalg.qr(_rng.normal(size=(4, 4)) + 1j * _rng.normal(size=(4, 4)))[0]
cudaq.register_operation("tn_custom_1q", _H1)
cudaq.register_operation("tn_custom_2q", _U2)
# Two matrices for one name. On a basis state each leaves one certain outcome, and not the
# other's: the first flips the qubit, the second keeps it, so one shot tells them apart.
# Their entries are 0, 1 and i, which every precision holds exactly. On two qubits, each
# beside a ``_KEEP``: the first is then not symmetric under exchanging its targets either.
_FLIP = np.array([[0, 1j], [1, 0]])
_KEEP = np.array([[1j, 0], [0, 1]])
# ``_KEEP`` differs from its adjoint by more than a phase. ``_FLIP`` does not: its adjoint
# is -i times it, and the two leave one state.
cudaq.register_operation("tn_custom_keep", _KEEP)
# Names that are a built-in gate's in another case, which CUDA-Q takes for the custom
# operation: a kernel's gates are s, x, y, rx, r1 and swap. None is registered as the gate
# it nearly names.
cudaq.register_operation("S", _FLIP)
cudaq.register_operation("X", _KEEP)
cudaq.register_operation("Y", _KEEP)
cudaq.register_operation("Rx", _FLIP)
cudaq.register_operation("R1", _FLIP)
cudaq.register_operation("Swap", np.kron(_FLIP, _KEEP))


@cudaq.kernel
def ansatz(theta: list[float]):
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])
    for w in range(4):
        rx(theta[4 + w], q[w])


@cudaq.kernel
def inference_ansatz(theta: list[float]):
    """``ansatz`` again, under a name no other check builds: its first calls are the ones
    ``check_after_inference_mode`` makes under inference mode."""
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])
    for w in range(4):
        rx(theta[4 + w], q[w])


@cudaq.kernel
def forward_ansatz(theta: list[float]):
    """``ansatz`` once more, under a name no other check builds: which of its calls are
    first ones, and which recorded, is ``check_forward_mode``'s alone to decide."""
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])
    for w in range(4):
        rx(theta[4 + w], q[w])


@cudaq.kernel
def prep(q: cudaq.qview, theta: list[float]):
    """A generic four-qubit state for a gate to act on: every amplitude and phase in play."""
    for w in range(4):
        ry(theta[w], q[w])
        rz(theta[4 + w], q[w])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])


# -- one kernel per group of constructs, each after `prep`, its own angles theta[8:] --

@cudaq.kernel
def g_fixed(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    h(q[0]); x(q[1]); y(q[2]); z(q[3]); s(q[0]); t(q[1]); sdg(q[2]); tdg(q[3])


@cudaq.kernel
def g_rotations(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    rx(theta[8], q[0]); ry(theta[9], q[1]); rz(theta[10], q[2]); r1(theta[11], q[3])
    u3(theta[12], theta[13], theta[14], q[1])


@cudaq.kernel
def g_swap(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    swap(q[0], q[2]); swap(q[3], q[1])


@cudaq.kernel
def g_exp_pauli(theta: list[float]):
    # A fixed angle. Fixed in place, the reason alone: this said that from an argument
    # the angles exp_pauli's decomposition computes are arithmetic the torch surface
    # cannot lift, and that it refuses them by name on either target. It lines them up
    # with the ones CUDA-Q hands over now, and verify/angles.py holds an argument's angle
    # on an exp_pauli to CUDA-Q (check_what_cudaq_hands_over). The kernel is as it was.
    q = cudaq.qvector(4)
    prep(q, theta)
    exp_pauli(0.5, q, "XYZI")


@cudaq.kernel
def g_one_control(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    x.ctrl(q[0], q[1]); y.ctrl(q[1], q[2]); z.ctrl(q[2], q[3]); h.ctrl(q[3], q[0])
    s.ctrl(q[0], q[2]); t.ctrl(q[1], q[3])


@cudaq.kernel
def g_controlled_rotations(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    rx.ctrl(theta[8], q[0], q[1]); ry.ctrl(theta[9], q[1], q[2])
    rz.ctrl(theta[10], q[2], q[3]); r1.ctrl(theta[11], q[3], q[0])


@cudaq.kernel
def g_many_controls(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    x.ctrl(q[0], q[1], q[2]); y.ctrl(q[1], q[2], q[3]); z.ctrl(q[2], q[3], q[0])
    x.ctrl(q[0], q[1], q[2], q[3]); rx.ctrl(theta[8], q[0], q[1], q[2])
    r1.ctrl(theta[9], q[1], q[2], q[3])


@cudaq.kernel
def g_negated_control(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    x.ctrl(~q[0], q[1]); ry.ctrl(theta[8], ~q[2], q[3])


@cudaq.kernel
def g_cswap(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    swap.ctrl(q[0], q[1], q[3])


@cudaq.kernel
def g_custom(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_1q(q[0]); tn_custom_2q(q[1], q[3]); tn_custom_2q(q[2], q[0])


@cudaq.kernel
def g_custom_controlled(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_1q.ctrl(q[0], q[1]); tn_custom_2q.ctrl(q[0], q[2], q[3])


# Fixed in place, the wording of this docstring and of the three further down that say
# the same: they called a controlled u3, and a rotation under two controls at an angle
# from the arguments, gates the state vector does not hold. It holds them now, an angle
# per row, and verify/gradients.py compares its gradients with this target's. The checks
# here are as they were: for these kernels the reference is still this target's reverse
# mode, or the exact rules, which is what they were written to pin.
@cudaq.kernel
def g_controlled_u3(theta: list[float]):
    """u3 under a control: its theta, a rotation, takes the four-term shift rule there,
    and its two phases the two-term."""
    q = cudaq.qvector(4)
    prep(q, theta)
    u3.ctrl(theta[8], theta[9], theta[10], q[0], q[2])


#: (kernel, how many angles it reads past prep's eight).
GROUPS = [(g_fixed, 0), (g_rotations, 7), (g_swap, 0), (g_exp_pauli, 0),
          (g_one_control, 0), (g_controlled_rotations, 4), (g_many_controls, 2),
          (g_negated_control, 1), (g_cswap, 0), (g_custom, 0), (g_custom_controlled, 0),
          (g_controlled_u3, 3)]


@cudaq.kernel
def g_many_controls_fixed(theta: list[float]):
    """``g_many_controls`` without its two rotations: the fixed gates under two and three
    controls. The rotations take their angles from the arguments under two controls,
    which the state vector's batch surface refused when this was written, so the kernel
    that holds them is compared with this target's own reverse mode and this one with
    the state vector's adjoint."""
    q = cudaq.qvector(4)
    prep(q, theta)
    x.ctrl(q[0], q[1], q[2]); y.ctrl(q[1], q[2], q[3]); z.ctrl(q[2], q[3], q[0])
    x.ctrl(q[0], q[1], q[2], q[3])


# -- a custom operation beside its adjoint, which CUDA-Q hands over under the operation's
#    own name: the same name on the same qubits, and another matrix. One operation to a
#    kernel, so that it alone is what a pair differs in --

@cudaq.kernel
def g_custom_plain(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_keep(q[0])


@cudaq.kernel
def g_custom_adjoint(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_keep.adj(q[0])


@cudaq.kernel
def g_custom_plain_wide(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_2q(q[1], q[3])


@cudaq.kernel
def g_custom_adjoint_wide(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_custom_2q.adj(q[1], q[3])


#: (the operation, its adjoint), on one qubit and on two.
ADJOINT_PAIRS = [(g_custom_plain, g_custom_adjoint),
                 (g_custom_plain_wide, g_custom_adjoint_wide)]


# -- a custom operation under a built-in gate's name in another case: one kernel for each
#    table a target reads a gate's name from --

@cudaq.kernel
def g_named_s(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    S(q[0])


@cudaq.kernel
def g_named_cx(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    X.ctrl(q[0], q[2])


@cudaq.kernel
def g_named_cy(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    Y.ctrl(q[1], q[3])


@cudaq.kernel
def g_named_rx(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    Rx(q[1])


@cudaq.kernel
def g_named_r1(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    R1(q[2])


@cudaq.kernel
def g_named_cswap(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    Swap.ctrl(q[0], q[1], q[3])


#: (kernel, its operation, and what the name in lower case is to a target).
NAMED = [(g_named_s, "S", "a fixed gate"),
         (g_named_cx, "X under a control", "a controlled gate with a builder of its own"),
         (g_named_cy, "Y under a control", "a gate taken under any controls"),
         (g_named_rx, "Rx", "a rotation, where this takes no angle"),
         (g_named_r1, "R1", "a gate rewritten as another, with a phase to restore"),
         (g_named_cswap, "Swap under a control", "a gate expanded into others")]


# -- the same under a built-in gate's own name. ``sdg.adj``, ``sdg.ctrl`` and ``swap.adj``
#    spell no built-in gate, nor do ``tdg``'s: CUDA-Q compiles them only once the name is
#    registered, and then hands the registered matrix over under the gate's name, while
#    plain ``sdg``, ``tdg`` and ``swap`` stay the gates. These kernels run in the process
#    ``own_names`` is, the one place those names are registered, and never in this one --

@cudaq.kernel
def g_own_gate(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    sdg(q[1])


@cudaq.kernel
def g_own_adjoint(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    sdg.adj(q[1])


@cudaq.kernel
def g_own_gate_wide(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    swap(q[1], q[3])


@cudaq.kernel
def g_own_adjoint_wide(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    swap.adj(q[1], q[3])


@cudaq.kernel
def g_own_controlled(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    sdg.ctrl(q[0], q[2]); tdg.ctrl(q[1], q[3])


@cudaq.kernel
def g_own_both(theta: list[float]):
    q = cudaq.qvector(4)
    prep(q, theta)
    tdg(q[0]); tdg.adj(q[2])


#: (the gate, the operation of its name on the same qubits), on one qubit and on two.
OWN_PAIRS = [(g_own_gate, g_own_adjoint), (g_own_gate_wide, g_own_adjoint_wide)]


@cudaq.kernel
def g_calls_holder(theta: list[float]):
    """A kernel whose custom operation is in the kernel it calls, ``tn_holder``, which
    ``_written_again`` writes."""
    q = cudaq.qvector(4)
    prep(q, theta)
    tn_holder(q)


def _written_again(matrix: np.ndarray) -> dict:
    """``tn_again`` and ``tn_again_wide`` registered as ``matrix``, and kernels written
    after: new kernels each time, of the same bodies, as a caller makes who registers a
    name again and writes the kernel again. CUDA-Q compiles a kernel when it is first
    called and keeps what it compiled, so the matrix a kernel holds is the one registered
    at its first call.

    Each kernel holds one custom gate, so each kind -- plain, under a control, on two
    qubits -- is what its own two kernels differ in. The last is ``g_calls_holder``, the
    same kernel each time: what is written again is the kernel it calls.
    """
    global tn_holder
    cudaq.register_operation("tn_again", matrix)
    cudaq.register_operation("tn_again_wide", np.kron(matrix, _KEEP))

    @cudaq.kernel
    def again_plain(theta: list[float]):
        q = cudaq.qvector(4)
        prep(q, theta)
        tn_again(q[1])

    @cudaq.kernel
    def again_controlled(theta: list[float]):
        q = cudaq.qvector(4)
        prep(q, theta)
        tn_again.ctrl(q[0], q[2])

    @cudaq.kernel
    def again_wide(theta: list[float]):
        q = cudaq.qvector(4)
        prep(q, theta)
        tn_again_wide(q[3], q[1])

    @cudaq.kernel
    def tn_holder(q: cudaq.qview):
        tn_again(q[1])

    return {"plain": again_plain, "under a control": again_controlled,
            "on two qubits": again_wide, "in a called kernel": g_calls_holder}


@cudaq.kernel
def written(gammas: list[float], betas: list[float]):
    """Two arguments and computed angles, the way CUDA-Q kernels are written."""
    q = cudaq.qvector(5)
    h(q)
    for layer in range(len(gammas)):
        for w in range(5):
            x.ctrl(q[w], q[(w + 1) % 5])
            rz(2.0 * gammas[layer], q[(w + 1) % 5])
            x.ctrl(q[w], q[(w + 1) % 5])
        for w in range(5):
            rx(2.0 * betas[layer], q[w])


@cudaq.kernel
def resets(theta: list[float]):
    q = cudaq.qvector(3)
    ry(theta[0], q[0]); reset(q[0]); rx(theta[1], q[1])


@cudaq.kernel
def measures(theta: list[float]) -> bool:
    """A measurement the kernel returns, which cudaq.run collapses the state for. In
    cudaq.sample a measurement is drawn as a shot instead -- by NVQIR, on every target --
    and cudaq.sample refuses a kernel that branches on one."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    return mz(q[0])


@cudaq.kernel
def branches(theta: list[float]):
    """Branches on a measurement result: a circuit per outcome, and no one circuit for a
    batched call to capture."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    b = mz(q[0])
    if b:
        rx(theta[1], q[1])


@cudaq.kernel
def branch(q: cudaq.qview, angle: float):
    """``branches``' branch, as a kernel for another to call."""
    b = mz(q[0])
    if b:
        rx(angle, q[1])


@cudaq.kernel
def branches_called(theta: list[float]):
    """``branches`` with its branch inside a kernel it calls, where CUDA-Q's predicate for
    one does not look: cudaq.observe runs this, and only the compiler refuses it."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    branch(q, theta[1])


@cudaq.kernel
def subset():
    """A basis state, measured on one qubit of four."""
    q = cudaq.qvector(4)
    x(q[1]); x(q[3])
    mz(q[1])


@cudaq.kernel
def sampled(theta: list[float]):
    """The ansatz, measured explicitly at its end."""
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    for w in range(3):
        x.ctrl(q[w], q[w + 1])
    for w in range(4):
        rx(theta[4 + w], q[w])
    mz(q)


@cudaq.kernel
def measured_part_way(theta: list[float]):
    """A qubit measured, then turned."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    mz(q[0])
    ry(theta[1], q[0])


@cudaq.kernel
def measures_one(q: cudaq.qubit):
    mz(q)


@cudaq.kernel
def called_then_turned(theta: list[float]):
    """``measured_part_way`` with its measurement in a kernel it calls."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    measures_one(q[0])
    ry(theta[1], q[0])


@cudaq.kernel
def called_last(theta: list[float]):
    """A measurement in a kernel it calls, and nothing after it."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    measures_one(q[0])


@cudaq.kernel
def called_then_other(theta: list[float]):
    """A measurement in a kernel it calls, then a gate on another qubit."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    measures_one(q[0])
    ry(theta[1], q[1])


@cudaq.kernel
def unordered(theta: list[float]):
    """Three qubits of four, measured as 2, then 0, then 3: CUDA-Q keys a shot by ascending
    qubit all the same, and in that order under explicit_measurements."""
    q = cudaq.qvector(4)
    for w in range(4):
        ry(theta[w], q[w])
    x.ctrl(q[0], q[3])
    mz(q[2]); mz(q[0]); mz(q[3])


@cudaq.kernel
def remeasured(theta: list[float]):
    """One qubit measured twice, which CUDA-Q draws twice under explicit_measurements."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0]); ry(theta[1], q[1])
    mz(q[1]); mz(q[0]); mz(q[1])


@cudaq.kernel
def reset_remeasured(theta: list[float]):
    """A qubit measured, reset and measured again: a collapse, and a key drawn twice."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0]); ry(theta[1], q[1])
    mz(q[0]); reset(q[0]); mz(q[0])


@cudaq.kernel
def measured_first(theta: list[float]):
    """Every mz before any gate, which is where CUDA-Q then draws under
    explicit_measurements: from the state no gate has touched, whatever the angles."""
    q = cudaq.qvector(2)
    mz(q[1]); mz(q[0])
    ry(theta[0], q[0]); ry(theta[1], q[1])


@cudaq.kernel
def computed_then_gate(theta: list[float]):
    """An angle computed from the arguments before the mz calls and a parametric gate on a
    measured qubit after them, which CUDA-Q draws before under explicit_measurements: the
    gates drawn from then stop short of the IR a computed angle is read from."""
    q = cudaq.qvector(3)
    ry(2.0 * theta[0], q[0]); ry(theta[1], q[1]); ry(theta[2], q[2])
    mz(q[2]); mz(q[0])
    rx(theta[1], q[0])


@cudaq.kernel
def basis4():
    q = cudaq.qvector(4)
    x(q[0]); x(q[2]); x.ctrl(q[2], q[3])


@cudaq.kernel
def flipped(theta: list[float]):
    """A basis state chosen per row: ry(0) leaves qubit 2 at 0, ry(pi) sends it to 1."""
    q = cudaq.qvector(4)
    x(q[0]); ry(theta[0], q[2])


@cudaq.kernel
def basis100():
    """A hundred qubits in one basis state: wider than one int64 holds."""
    q = cudaq.qvector(100)
    for w in range(0, 100, 3):
        x(q[w])
    for w in range(99):
        x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def five(theta: list[float]):
    """Five qubits, where the refused kernels have four or three."""
    q = cudaq.qvector(5)
    prep(q, theta)
    h(q[4])


@cudaq.kernel
def hea40(theta: list[float]):
    """One layer of RY/RZ and a CNOT chain: the shape tensornet_sweep.py sweeps."""
    q = cudaq.qvector(40)
    for w in range(40):
        ry(theta[2 * w], q[w])
        rz(theta[2 * w + 1], q[w])
    for w in range(39):
        x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def hea60(theta: list[float]):
    q = cudaq.qvector(60)
    for w in range(60):
        ry(theta[2 * w], q[w])
        rz(theta[2 * w + 1], q[w])
    for w in range(59):
        x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def hea80(theta: list[float]):
    """Past 63 qubits, where a state vector's index overflows and NVQIR's own bound on its
    dimension would stop a tensor network too."""
    q = cudaq.qvector(80)
    for w in range(80):
        ry(theta[2 * w], q[w])
        rz(theta[2 * w + 1], q[w])
    for w in range(79):
        x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def deep20(theta: list[float]):
    """``hea40``'s shape four layers deep on 20 qubits: deep enough that at a large batch
    its contractions are matrix products the tiled kernel takes, and narrow enough that
    the state vector holds it."""
    q = cudaq.qvector(20)
    for layer in range(4):
        for w in range(20):
            ry(theta[40 * layer + 2 * w], q[w])
            rz(theta[40 * layer + 2 * w + 1], q[w])
        for w in range(19):
            x.ctrl(q[w], q[w + 1])


@cudaq.kernel
def brickwork(theta: list[float]):
    """Sixty qubits sixty layers deep: its light cones are the whole circuit, and its
    contractions far past any GPU."""
    q = cudaq.qvector(60)
    for layer in range(60):
        for w in range(60):
            ry(theta[w], q[w])
        for w in range(layer % 2, 59, 2):
            x.ctrl(q[w], q[w + 1])


H = (0.5 * cudaq.spin.z(0) * cudaq.spin.z(1) + 0.3 * cudaq.spin.x(2)
     - 0.2 * cudaq.spin.y(1) * cudaq.spin.y(3) + 0.4 * cudaq.spin.x(0) * cudaq.spin.y(2)
     * cudaq.spin.z(3) + 0.1 * cudaq.spin.z(3) + 0.7)
H5 = H + 0.6 * cudaq.spin.x(4) * cudaq.spin.z(0)
THETA = np.random.default_rng(7).uniform(-np.pi, np.pi, size=(3, 8))
GROUP_THETA = np.random.default_rng(8).uniform(-np.pi, np.pi, size=(3, 15))
GAMMAS = np.random.default_rng(9).uniform(0, 1, size=(3, 2))
BETAS = np.random.default_rng(10).uniform(0, 1, size=2)
_SPIN = {"X": cudaq.spin.x, "Y": cudaq.spin.y, "Z": cudaq.spin.z}
#: Every non-identity Pauli string on four qubits.
PAULIS = [np.prod([_SPIN[p](w) for w, p in enumerate(word) if p != "I"])
          for word in itertools.product("IXYZ", repeat=4) if set(word) != {"I"}]


def _wide(n: int):
    """An observable reaching both ends and the middle of ``n`` qubits, in X, Y and Z."""
    return (cudaq.spin.z(0) * cudaq.spin.z(1) + 0.5 * cudaq.spin.x(n // 2)
            + 0.25 * cudaq.spin.y(n - 2) * cudaq.spin.x(n - 1))


def _scale(h) -> float:
    """The sum of an observable's coefficient magnitudes: the bound on its value, and
    what its rounding scales with."""
    return sum(abs(term.evaluate_coefficient()) for term in cudaq.SpinOperator(h))


def _report(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<48} {detail}")
    return ok


def _select(target: str, option: str | None) -> None:
    if option:
        cudaq.set_target(target, option=option)
    else:
        cudaq.set_target(target)


def _refused(call, kind: type[Exception], *names: str, absent: tuple[str, ...] = ()
             ) -> str | None:
    """None if ``call`` raises ``kind`` with every one of ``names`` in its message and none
    of ``absent``; otherwise what it did instead."""
    try:
        call()
    except kind as e:
        msg = " ".join(str(e).split())
        missing = [n for n in names if n not in msg]
        if missing:
            return f"does not name {missing}: {msg[:70]}"
        wrong = [n for n in absent if n in msg]
        return f"names {wrong}: {msg[:70]}" if wrong else None
    except Exception as e:  # noqa: BLE001
        return f"raised {type(e).__name__}: {' '.join(str(e).split())[:70]}"
    return "was accepted"


def _cuda(a, option: str, grad: bool = False) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=DTYPE[option], device="cuda",
                        requires_grad=grad)


def _values_grads(kernel, h, args, option: str,
                  diff_method: str = "adjoint") -> tuple[np.ndarray, list[np.ndarray]]:
    """One differentiated call on the current target: every row's value, and the gradient
    in each argument."""
    xs = [_cuda(a, option, grad=True) for a in args]
    values = cuqml.observe_batch(kernel, h, *xs, diff_method=diff_method)
    values.sum().backward()
    return values.detach().cpu().numpy(), [x.grad.cpu().numpy() for x in xs]


def check_selection() -> bool:
    ok = True
    for target, option, simulator, precision in SELECTIONS:
        _select(target, option)
        got = (cudaq.get_target().simulator, cudaq.get_target().get_precision())
        want = (simulator, getattr(cudaq.SimulationPrecision, precision))
        ok &= _report(f"{target}, option={option}", got == want,
                      f"{got[0]} at {got[1]}")
    return ok


def check_cudaq_refusals(option: str) -> bool:
    """CUDA-Q's calls the target refuses -- a measurement within a kernel, which cudaq.run
    makes, and cudaq.get_state -- each three times: a refusal that left the simulator
    holding the kernel's qubits, or the bridge a half-made session, would answer the next
    call with some other error, or none."""
    cudaq.set_target("cuqml-tensornet", option=option)
    th = list(THETA[0])
    ok = True
    for name, call, names in (
            ("cudaq.run's measurement", lambda: cudaq.run(measures, th[:1], shots_count=2),
             ("does not measure",)),
            ("cudaq.get_state", lambda: cudaq.get_state(ansatz, th),
             ("holds no state vector",))):
        problems = [p for p in (_refused(call, RuntimeError, "cuqml-tensornet", *names)
                                for _ in range(3)) if p]
        ok &= _report(f"{option}: {name} refused", not problems,
                      problems[0] if problems else "by name, three times running")
    return ok


def check_torch_refusals(option: str) -> bool:
    """The torch surface refuses, naming the call and the target, what the target does not
    do: hand over every amplitude of a state, sample a kernel that collapses part-way, or
    pack an outcome wider than the int64 sample_batch returns. Parameter shift, once refused
    here too, is now taken, and checked here to be."""
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(THETA, option)
    layer = cuqml.TorchLayer(ansatz, (4,)).to(device="cuda", dtype=DTYPE[option])
    ok = True
    for name, kind, call, names in (
            ("cuqml.sample_batch", NotImplementedError,
             lambda: cuqml.sample_batch(resets, x[:, :2]), ("applies reset",)),
            ("cuqml.sample_batch", ValueError,
             lambda: cuqml.sample_batch(hea80, _cuda(np.zeros((1, 160)), option)),
             ("at most 63 measured qubits",)),
            # get_state_batch itself was refused here, pointing at the target with a state
            # vector. It returns a state now whose amplitudes are contracted when asked for,
            # as cudaq.get_state's are on tensornet, so this entry checks the refusal that
            # remains in its place: what needs every one of the 2**n amplitudes, still
            # pointing at the target that holds them.
            ("cuqml.get_state_batch", RuntimeError,
             lambda: cuqml.get_state_batch(ansatz, x).to_numpy(),
             ("to_numpy()", 'set_target("cuqml")')),
            ("cuqml.TorchLayer", RuntimeError, lambda: layer(x[:, :4]),
             ("without observables",))):
        problem = _refused(call, kind, name, "cuqml-tensornet", *names)
        ok &= _report(f"{option}: {name} refused", problem is None,
                      problem or f"{kind.__name__}, by name")
    # diff_method="parameter-shift" was refused here until the tensor network had shift
    # rules of its own. It is built now, so this entry checks that it is taken -- and
    # gives reverse mode's gradient -- where it checked that it was refused; an unknown
    # method is still refused by name, on this target as on cuqml.
    _, (want,) = _values_grads(ansatz, H, (THETA,), option)
    _, (got,) = _values_grads(ansatz, H, (THETA,), option, "parameter-shift")
    d = float(np.abs(got - want).max())
    ok &= _report(f"{option}: parameter-shift taken", d < BAR[option] * _scale(H),
                  f"was refused; now reverse mode's gradient to {d:.1e}")
    problem = _refused(lambda: cuqml.observe_batch(ansatz, H, x, diff_method="finite"),
                       ValueError, "'finite'", "'adjoint'", "'parameter-shift'")
    return ok & _report(f"{option}: unknown diff_method refused", problem is None,
                        problem or "ValueError, naming the methods there are")


def check_after_refusal(option: str) -> bool:
    """Each refusal the plugin makes, then a kernel of another width.

    These refusals come after a sync, from the bridge's measure, reset and state calls,
    and CUDA-Q keeps a failed kernel's qubits. Unless the plugin resets on them as it
    does on a failed sync, the next kernel starts on top of those qubits: through
    observe_batch, a capture whose width differs from the one after it, refused as a
    circuit that changes with its parameters.
    """
    th = list(THETA[0])
    h = cudaq.spin.x(2) + cudaq.spin.z(4)
    rows = GROUP_THETA[:, :8]
    _select(REFERENCE, None)
    ref = np.array([cudaq.observe(five, h, list(r)).expectation() for r in rows])
    problems = []
    refusals = (("cudaq.run's measurement",
                 lambda: cudaq.run(measures, th[:1], shots_count=2)),
                ("cudaq.get_state", lambda: cudaq.get_state(ansatz, th)),
                ("a reset", lambda: cudaq.observe(resets, cudaq.spin.z(1), th[:2])))
    for name, refuse in refusals:
        cudaq.set_target("cuqml-tensornet", option=option)
        problem = _refused(refuse, RuntimeError, "cuqml-tensornet")
        if problem:
            problems.append(f"{name}: {problem}")
            continue
        try:
            got = cuqml.observe_batch(five, h, _cuda(rows, option)).cpu().numpy()
            one = cudaq.observe(five, h, list(rows[0])).expectation()
        except Exception as e:  # noqa: BLE001
            problems.append(f"after {name}: {type(e).__name__}: {str(e)[:60]}")
            continue
        d = max(float(np.abs(got - ref).max()), abs(one - ref[0]))
        if d > BAR[option] * _scale(h):
            problems.append(f"after {name}: {d:.1e} off")
    return _report(f"{option}: a clean kernel after each refusal", not problems,
                   "; ".join(problems) if problems
                   else f"{len(refusals)} refusals, each then five qubits against "
                        f"{REFERENCE}")


def check_gates(option: str) -> bool:
    """Every group of constructs, through all 255 Pauli expectations of its state.

    Through TorchLayer, which takes its observables in one call: the data a row of its
    own, the weights shared, each row against qpp-cpu's value for that row.
    """
    ok = True
    everything = sum(PAULIS[1:], PAULIS[0])
    for kernel, extra in GROUPS:
        theta = GROUP_THETA[:, :8 + extra].copy()
        theta[:, 4:] = theta[0, 4:]
        _select(REFERENCE, None)
        ref = []
        for row in theta:
            result = cudaq.observe(kernel, everything, list(row))
            ref.append([result.expectation(p) for p in PAULIS])
        cudaq.set_target("cuqml-tensornet", option=option)
        layer = cuqml.TorchLayer(kernel, (4 + extra,), PAULIS).to(
            device="cuda", dtype=DTYPE[option])
        with torch.no_grad():
            layer.weights.copy_(_cuda(theta[0, 4:], option))
            got = layer(_cuda(theta[:, :4], option)).cpu().numpy()
        d = float(np.abs(got - np.array(ref)).max())
        ok &= _report(f"{option}: {kernel.name}", d < BAR[option],
                      f"255 Pauli strings x {len(theta)} rows, max |d| = {d:.1e}")
    return ok


def check_cudaq_observe(option: str) -> bool:
    """``cudaq.observe`` on the target: the value and every term's, against qpp-cpu's.

    The plugin takes the whole observable at once (``canHandleObserve``) and keeps each
    term's value under its id, so ``expectation(term)`` must read as on qpp-cpu, which
    gets there term by term. An observable that is the identity, whole or in part, is a
    constant and a term contracted without its identity factors.
    """
    ok = True
    partly = (2.5 * cudaq.spin.i(0) + 0.5 * cudaq.spin.z(0) * cudaq.spin.i(2)
              + 0.25 * cudaq.spin.i(3))
    for kernel, extra, h in ((*GROUPS[1], H), (*GROUPS[6], H), (*GROUPS[10], H),
                             (*GROUPS[0], partly), (*GROUPS[0], 1.5 * cudaq.spin.i(1))):
        terms = list(cudaq.SpinOperator(h))
        row = list(GROUP_THETA[0, :8 + extra])
        _select(REFERENCE, None)
        ref = cudaq.observe(kernel, h, row)
        cudaq.set_target("cuqml-tensornet", option=option)
        got = cudaq.observe(kernel, h, row)
        d = max([abs(got.expectation() - ref.expectation())]
                + [abs(got.expectation(t) - ref.expectation(t)) for t in terms
                   if not t.is_identity()])
        ok &= _report(f"{option}: cudaq.observe, {kernel.name}", d < BAR[option] * _scale(h),
                      f"<H> and its {len(terms)} terms, max |d| = {d:.1e}")
    return ok


def check_rows(option: str) -> bool:
    """Two arguments, one per-row and one shared, and angles computed from them: every
    row against qpp-cpu's value for that row."""
    _select(REFERENCE, None)
    ref = np.array([cudaq.observe(written, H5, list(g), list(BETAS)).expectation()
                    for g in GAMMAS])
    cudaq.set_target("cuqml-tensornet", option=option)
    got = cuqml.observe_batch(written, H5, _cuda(GAMMAS, option),
                              _cuda(BETAS, option)).cpu().numpy()
    d = float(np.abs(got - ref).max())
    return _report(f"{option}: rows, arguments, computed angles",
                   d < BAR[option] * _scale(H5),
                   f"{len(GAMMAS)} rows of observe_batch(written, h, gammas, betas), "
                   f"max |d| = {d:.1e}")


def check_gradients(option: str) -> bool:
    """Every row's gradient, in every argument, against the state vector's adjoint."""
    cases = [(ansatz, H, (THETA,)), (g_rotations, H, (GROUP_THETA,)),
             (g_controlled_rotations, H, (GROUP_THETA[:, :12],)),
             (g_exp_pauli, H, (GROUP_THETA[:, :8],)),
             (g_negated_control, H, (GROUP_THETA[:, :9],)),
             (written, H5, (GAMMAS, BETAS)),
             # Fixed gates under controls were left out of this list, and the state
             # vector's adjoint was wrong for them: its sweep had no step for the generic
             # multi-controlled gate -- CY, CH, a controlled S or T, X under three controls
             # -- and passed over it. g_many_controls itself stays out, for the reason its
             # fixed part's docstring gives.
             (g_one_control, H, (GROUP_THETA[:, :8],)),
             (g_many_controls_fixed, H, (GROUP_THETA[:, :8],))]
    ok = True
    for kernel, h, args in cases:
        grads = {}
        for target in ("cuqml-tensornet", "cuqml"):
            cudaq.set_target(target, option=option)
            grads[target] = _values_grads(kernel, h, args, option)[1]
        d = max(float(np.abs(a - b).max())
                for a, b in zip(grads["cuqml-tensornet"], grads["cuqml"]))
        ok &= _report(f"{option}: gradient, {kernel.name}", d < BAR[option] * _scale(h),
                      f"every row, {len(args)} argument(s), max |d| vs the adjoint "
                      f"= {d:.1e}")
    return ok


def check_wide(option: str) -> bool:
    """At widths no state vector holds, against CUDA-Q's tensornet at the same precision:
    every row's value, and at forty qubits the gradient against its ParameterShift."""
    ok = True
    for kernel, n in ((hea40, 40), (hea60, 60), (hea80, 80)):
        h = _wide(n)
        rows = np.random.default_rng(n).uniform(-np.pi, np.pi, size=(3, 2 * n))
        cudaq.set_target("tensornet", option=option)
        ref = np.array([cudaq.observe(kernel, h, list(r)).expectation() for r in rows])
        cudaq.set_target("cuqml-tensornet", option=option)
        got = cuqml.observe_batch(kernel, h, _cuda(rows, option)).cpu().numpy()
        one = cudaq.observe(kernel, h, list(rows[0])).expectation()
        d = max(float(np.abs(got - ref).max()), abs(one - ref[0]))
        ok &= _report(f"{option}: {n} qubits vs tensornet", d < BAR[option] * _scale(h),
                      f"{len(rows)} rows, and cudaq.observe on one, max |d| = {d:.1e}")

    h = _wide(40)
    row = list(np.random.default_rng(40).uniform(-np.pi, np.pi, size=80))
    cudaq.set_target("tensornet", option=option)

    def cost(theta):
        return cudaq.observe(hea40, h, list(theta)).expectation()

    ref = np.array(cudaq.gradients.ParameterShift().compute(row, cost, cost(row)))
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(row, option, grad=True)
    cuqml.observe_batch(hea40, h, x).backward()
    d = float(np.abs(x.grad.cpu().numpy() - ref).max())
    ok &= _report(f"{option}: 40-qubit gradient vs ParameterShift",
                  d < BAR[option] * _scale(h) * 10,
                  f"80 parameters on tensornet, max |d| = {d:.1e}")
    # And by parameter shift: the same algorithm as the reference, its shifted rows one
    # contraction's batch here.
    x = _cuda(row, option, grad=True)
    cuqml.observe_batch(hea40, h, x, diff_method="parameter-shift").backward()
    d = float(np.abs(x.grad.cpu().numpy() - ref).max())
    ok &= _report(f"{option}: 40-qubit parameter shift vs ParameterShift",
                  d < BAR[option] * _scale(h) * 10,
                  f"{2 * len(row)} shifted rows, one contraction, max |d| = {d:.1e}")
    return ok


def check_shift_gradients(option: str) -> bool:
    """Parameter shift: every row's gradient, in every argument, against the state
    vector's adjoint, and against this target's reverse mode for the two kernels with
    rotations under two controls and a controlled u3.
    Then TorchLayer's, in its inputs and its weights, against the same layer in reverse
    mode."""
    cases = [(ansatz, H, (THETA,), "cuqml"), (g_rotations, H, (GROUP_THETA,), "cuqml"),
             (g_controlled_rotations, H, (GROUP_THETA[:, :12],), "cuqml"),
             (g_exp_pauli, H, (GROUP_THETA[:, :8],), "cuqml"),
             (g_negated_control, H, (GROUP_THETA[:, :9],), "cuqml"),
             (written, H5, (GAMMAS, BETAS), "cuqml"),
             (g_many_controls, H, (GROUP_THETA[:, :10],), "cuqml-tensornet"),
             (g_controlled_u3, H, (GROUP_THETA[:, :11],), "cuqml-tensornet")]
    ok = True
    for kernel, h, args, reference in cases:
        cudaq.set_target(reference, option=option)
        want = _values_grads(kernel, h, args, option)[1]
        cudaq.set_target("cuqml-tensornet", option=option)
        got = _values_grads(kernel, h, args, option, "parameter-shift")[1]
        d = max(float(np.abs(a - b).max()) for a, b in zip(got, want))
        against = "the adjoint" if reference == "cuqml" else "reverse mode"
        ok &= _report(f"{option}: parameter shift, {kernel.name}",
                      d < BAR[option] * _scale(h),
                      f"every row, {len(args)} argument(s), max |d| vs {against} = {d:.1e}")

    grads = []
    for method in ("adjoint", "parameter-shift"):
        torch.manual_seed(0)
        layer = cuqml.TorchLayer(ansatz, (4,), [H], diff_method=method).to(
            device="cuda", dtype=DTYPE[option])
        x = _cuda(THETA[:, :4], option, grad=True)
        layer(x).sum().backward()
        grads.append((x.grad.cpu().numpy(), layer.weights.grad.cpu().numpy()))
    d = max(float(np.abs(a - b).max()) for a, b in zip(*grads))
    return ok & _report(f"{option}: TorchLayer, parameter shift",
                        d < BAR[option] * _scale(H),
                        f"inputs and weights vs reverse mode, max |d| = {d:.1e}")


def check_shift_four_term(option: str) -> bool:
    """Rotations under one control and under two: parameter shift right against CUDA-Q's
    CentralDifference on qpp-cpu, and CUDA-Q's ParameterShift not. The second is what
    stops the first being "fixed" by making it agree with ParameterShift, whose two-term
    rule these generators, eigenvalues {0, +-1/2}, do not satisfy. CentralDifference's
    h = 1e-4 truncates at ~1e-8, so the bar is no tighter than 1e-6."""
    ok = True
    for kernel, width in ((g_controlled_rotations, 12), (g_many_controls, 10)):
        row = list(GROUP_THETA[0, :width])
        _select(REFERENCE, None)

        def cost(theta, kernel=kernel):
            return cudaq.observe(kernel, H, list(theta)).expectation()

        ref = np.array(cudaq.gradients.CentralDifference().compute(row, cost, cost(row)))
        two_term = np.array(cudaq.gradients.ParameterShift().compute(row, cost, cost(row)))
        cudaq.set_target("cuqml-tensornet", option=option)
        x = _cuda(row, option, grad=True)
        cuqml.observe_batch(kernel, H, x, diff_method="parameter-shift").backward()
        bar = max(BAR[option], 1e-6) * _scale(H)
        d = float(np.abs(x.grad.cpu().numpy() - ref).max())
        off = float(np.abs(two_term - ref).max())
        ok &= _report(f"{option}: four-term, {kernel.name}", d < bar and off > bar,
                      f"{d:.1e} vs CentralDifference; ParameterShift {off:.1e} off, "
                      f"as expected")
    return ok


def check_shift_chunked(option: str) -> bool:
    """Shifted rows that do not fit at once run in slices. largest_batch finds the most
    rows a budget holds beside what the caller holds a row -- exactly, at the boundary, and
    refusing by name where not one row fits. Then a budget that falls as memory is taken,
    as the real one does: slices sized to the budget alone would leave no room for the
    shifted angles the loop builds for them, and the contraction would refuse one; sized
    as they are, the gradient taken in them is the gradient taken whole."""
    import cuqml._torch as surface
    from cuqml.core import memory, network

    cudaq.set_target("cuqml-tensornet", option=option)
    rows = np.random.default_rng(12).uniform(-np.pi, np.pi, size=(64, 8))
    _, (whole,) = _values_grads(ansatz, H, (rows,), option, "parameter-shift")
    net = surface._PROGRAMS[(ansatz, (8,), "cuda:0", DTYPE[option], "tn")].compiled
    terms, _ = surface._pauli_terms(H)
    cdtype = torch.complex128 if option == "fp64" else torch.complex64
    plans = [net._plan_terms(network._term_key(term)) for term in terms]
    per_row = 1000

    def need(rows: int) -> int:
        return net._need(plans, rows, cdtype, False) + rows * per_row

    budget = memory.budget
    problems = []
    try:
        for room, want in ((need(7), 7), (need(7) - 1, 6), (need(100), 100)):
            memory.budget = lambda room=room: room
            got = net.largest_batch(terms, DTYPE[option], "check", 100, per_row)
            if got != want:
                problems.append(f"a budget of need({want}) holds {got} rows")
        memory.budget = lambda: need(1) - 1
        refusal = _refused(
            lambda: net.largest_batch(terms, DTYPE[option], "check", 100, per_row),
            torch.cuda.OutOfMemoryError, "check", "does not slice")
        if refusal:
            problems.append(f"not one row fitting: {refusal}")
        start, room = torch.cuda.memory_allocated(), net._need(plans, 300, cdtype, False)
        memory.budget = lambda: room - (torch.cuda.memory_allocated() - start)
        _, (sliced,) = _values_grads(ansatz, H, (rows,), option, "parameter-shift")
    finally:
        memory.budget = budget
    d = float(np.abs(sliced - whole).max())
    if d > BAR[option] * _scale(H):
        problems.append(f"in slices the gradient is {d:.1e} off")
    return _report(f"{option}: parameter shift in slices", not problems,
                   "; ".join(problems) if problems else
                   f"largest_batch exact at the boundary; sliced under a falling budget "
                   f"vs whole, max |d| = {d:.1e}")


def check_replay(option: str) -> bool:
    """A call made again is recorded and then replayed, so the same call is checked as
    each: four calls -- the first run, or recorded where an earlier check made it already,
    the rest recorded or replayed -- every row's value against
    qpp-cpu and every gradient against the state vector's adjoint; two calls before one
    backward, which must each keep their own angles; ``cudaq.observe`` made again at 60
    qubits, against tensornet; and, at fp64, PyTorch's own gradcheck and gradgradcheck
    through replayed calls. Each case must actually have been recorded, so that none of
    this passes on the unrecorded path alone."""
    from cuqml.core import network

    ok = True
    for kernel, h, args in ((ansatz, H, (THETA,)), (g_controlled_rotations, H,
                                                    (GROUP_THETA[:, :12],)),
                            (written, H5, (GAMMAS, BETAS))):
        _select(REFERENCE, None)
        rows = [[list(a[r]) if a.ndim > 1 else list(a) for a in args]
                for r in range(len(args[0]))]
        ref = np.array([cudaq.observe(kernel, h, *row).expectation() for row in rows])
        cudaq.set_target("cuqml", option=option)
        adjoint = _values_grads(kernel, h, args, option)[1]
        cudaq.set_target("cuqml-tensornet", option=option)
        # Earlier checks may have made this call twice already, and so recorded it; the
        # recordings are dropped so that these calls must record their own.
        network._RECORDINGS.clear()
        d = 0.0
        for _ in range(4):
            values, grads = _values_grads(kernel, h, args, option)
            d = max(d, float(np.abs(values - ref).max()),
                    *(float(np.abs(g - a).max()) for g, a in zip(grads, adjoint)))
        recorded = bool(network._RECORDINGS)
        ok &= _report(f"{option}: calls 1-4, {kernel.name}", recorded and
                      d < BAR[option] * _scale(h),
                      f"run, recorded, replayed: value vs {REFERENCE}, gradient vs the "
                      f"adjoint, max |d| = {d:.1e}" + ("" if recorded else "; never recorded"))

    # Two calls before one backward. The second replays the recording the first made, and
    # each gradient must still be its own call's.
    first, second = THETA, THETA[::-1] * 0.5
    grads = {}
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target, option=option)
        if target == "cuqml-tensornet":
            for _ in range(2):
                cuqml.observe_batch(ansatz, H, _cuda(first, option))
        a, b = _cuda(first, option, grad=True), _cuda(second, option, grad=True)
        (cuqml.observe_batch(ansatz, H, a).sum()
         + 2 * cuqml.observe_batch(ansatz, H, b).sum()).backward()
        grads[target] = (a.grad.cpu().numpy(), b.grad.cpu().numpy())
    d = max(float(np.abs(x - y).max()) for x, y in zip(grads["cuqml-tensornet"], grads["cuqml"]))
    ok &= _report(f"{option}: two calls, then one backward", d < BAR[option] * _scale(H),
                  f"each call's gradient vs the adjoint, max |d| = {d:.1e}")

    h = _wide(60)
    row = list(np.random.default_rng(61).uniform(-np.pi, np.pi, size=120))
    cudaq.set_target("tensornet", option=option)
    ref = cudaq.observe(hea60, h, row).expectation()
    cudaq.set_target("cuqml-tensornet", option=option)
    network._RECORDINGS.clear()
    d = max(abs(cudaq.observe(hea60, h, row).expectation() - ref) for _ in range(4))
    recorded = bool(network._RECORDINGS)
    ok &= _report(f"{option}: cudaq.observe made again, 60 qubits", recorded and
                  d < BAR[option] * _scale(h),
                  f"four calls vs tensornet, max |d| = {d:.1e}"
                  + ("" if recorded else "; never recorded"))

    if option == "fp64":
        cudaq.set_target("cuqml-tensornet", option=option)
        x = _cuda(THETA[:2], option, grad=True)

        def f(theta):
            return cuqml.observe_batch(ansatz, H, theta)

        problems = [name for name, check in (("gradcheck", torch.autograd.gradcheck),
                                             ("gradgradcheck", torch.autograd.gradgradcheck))
                    if not check(f, (x,), raise_exception=False)]
        ok &= _report(f"{option}: gradcheck and gradgradcheck", not problems,
                      f"failed: {problems}" if problems
                      else "PyTorch's finite differences, first and second derivatives")
    return ok


def check_after_inference_mode(option: str) -> bool:
    """Calls under torch.inference_mode first -- one builds the program, one records it,
    one replays it -- and then gradients. What is kept across calls must be ordinary
    tensors: autograd cannot save an inference tensor, and none can be written outside
    that mode. Every row's value and gradient against the state vector's adjoint."""
    cudaq.set_target("cuqml", option=option)
    ref_v, (ref_g,) = _values_grads(inference_ansatz, H, (THETA,), option)
    cudaq.set_target("cuqml-tensornet", option=option)
    with torch.inference_mode():
        for _ in range(3):
            v = cuqml.observe_batch(inference_ansatz, H, _cuda(THETA, option))
    d = float(np.abs(v.cpu().numpy() - ref_v).max())
    for _ in range(3):
        _, (g,) = _values_grads(inference_ansatz, H, (THETA,), option)
        d = max(d, float(np.abs(g - ref_g).max()))
    return _report(f"{option}: after calls under inference mode", d < BAR[option] * _scale(H),
                   f"three calls under it, then three gradients, max |d| vs the adjoint "
                   f"= {d:.1e}")


def check_many_terms(option: str) -> bool:
    """A gradient summed over many terms: a ring's 2n terms on ``written``, every gate in
    the light cones of several, so each gate's gradient is the sum over every copy of it.
    Four calls -- run, recorded, replayed -- every row's gradient against the state
    vector's adjoint, and all four the same bit for bit: the sum runs in a fixed order."""
    n = 5
    terms = ([cudaq.spin.z(w) * cudaq.spin.z((w + 1) % n) for w in range(n)]
             + [0.5 * cudaq.spin.x(w) for w in range(n)])
    h = sum(terms[1:], terms[0])
    grads = {}
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target, option=option)
        grads[target] = [_values_grads(written, h, (GAMMAS, BETAS), option)[1]
                         for _ in range(4 if target == "cuqml-tensornet" else 1)]
    adjoint = grads["cuqml"][0]
    d = max(float(np.abs(g - a).max()) for call in grads["cuqml-tensornet"]
            for g, a in zip(call, adjoint))
    same = all(np.array_equal(g, first) for call in grads["cuqml-tensornet"][1:]
               for g, first in zip(call, grads["cuqml-tensornet"][0]))
    return _report(f"{option}: a gradient over {len(terms)} terms", d < BAR[option] * _scale(h)
                   and same, f"calls 1-4 vs the adjoint, max |d| = {d:.1e}; "
                   + ("bit for bit alike" if same else "NOT bit for bit alike"))


def check_zero_rows(option: str) -> bool:
    """A batch of no rows, three calls with a gradient -- the first, and the two that
    would record and replay it -- against the state vector: the same shapes and dtypes,
    values and gradient alike; and nothing recorded, there being nothing to replay."""
    from cuqml.core import network

    got = {}
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target, option=option)
        network._RECORDINGS.clear()
        got[target] = set()
        for _ in range(3):
            x = _cuda(np.zeros((0, THETA.shape[1])), option, grad=True)
            values = cuqml.observe_batch(ansatz, H, x)
            values.sum().backward()
            got[target].add(f"values {tuple(values.shape)} {values.dtype}, gradient "
                            f"{tuple(x.grad.shape)} {x.grad.dtype}")
    tn, sv = got["cuqml-tensornet"], got["cuqml"]
    recorded = bool(network._RECORDINGS)
    detail = (f"three calls, as the state vector: {min(tn)}" if tn == sv
              else f"{sorted(tn)} vs the state vector's {sorted(sv)}")
    return _report(f"{option}: a batch of no rows", tn == sv and len(sv) == 1 and not recorded,
                   detail + ("; recorded" if recorded else ""))


def check_calls_in_turn(option: str) -> bool:
    """Calls taking turns. Twelve observables, each a call of its own, made in rotation
    four rounds over, each with its gradient: every value and gradient against the state
    vector's adjoint, and all twelve recorded, since nothing but their memory limits how
    many are. Then, with room for one recording only, two calls in turn: the one whose
    recording is dropped for the other's is not recorded again at its next sighting but at
    its fourth -- so that calls taking turns at too little room do not record each other
    away on every turn -- and every value is right throughout."""
    from cuqml.core import memory, network

    observables = PAULIS[::21][:12]
    cudaq.set_target("cuqml", option=option)
    refs = [_values_grads(ansatz, h, (THETA,), option) for h in observables]
    cudaq.set_target("cuqml-tensornet", option=option)
    network._RECORDINGS.clear()
    d = 0.0
    for _ in range(4):
        for h, (ref_v, ref_g) in zip(observables, refs):
            v, g = _values_grads(ansatz, h, (THETA,), option)
            d = max(d, float(np.abs(v - ref_v).max()), float(np.abs(g[0] - ref_g[0]).max()))
    recorded = len(network._RECORDINGS)
    ok = _report(f"{option}: twelve calls taking turns", recorded == 12 and d < BAR[option],
                 f"four rounds vs the adjoint, max |d| = {d:.1e}; {recorded} of 12 recorded")

    a, b = observables[:2]
    share = network._RECORDED_SHARE
    problems = []

    def call(h, times: int) -> None:
        nonlocal d
        for _ in range(times):
            v = cuqml.observe_batch(ansatz, h, _cuda(THETA, option)).cpu().numpy()
            d = max(d, float(np.abs(v - refs[observables.index(h)][0]).max()))

    try:
        network._RECORDINGS.clear()
        d = 0.0
        call(a, 2)
        (first,) = network._RECORDINGS.values()
        network._RECORDED_SHARE = int(memory.budget() // (1.5 * first.keeps))
        call(b, 2)
        if list(network._RECORDINGS.values()) in ([], [first]):
            problems.append("the second call did not take the first's room")
        held = list(network._RECORDINGS.values())
        call(a, 1)
        if list(network._RECORDINGS.values()) != held:
            problems.append("the dropped call was recorded again at its next sighting")
        call(a, 3)
        if list(network._RECORDINGS.values()) in (held, []):
            problems.append("the dropped call was not recorded again at its fourth")
    finally:
        network._RECORDED_SHARE = share
    return ok & _report(f"{option}: two calls in turn, room for one", not problems
                        and d < BAR[option], "; ".join(problems) if problems else
                        f"the dropped call recorded again at its fourth sighting, not its "
                        f"next; max |d| = {d:.1e}")


#: Repeats of the small distribution, and how far past qpp-cpu's own largest distance
#: from the exact distribution the tensor network may sit -- the margin absorbs only the
#: variation of a maximum over a handful of repeats, as verify/sampling.py's does.
REPEATS, SHOTS, MARGIN = 6, 20000, 2.0


def _tv(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def _packed_key(key: str) -> int:
    """cudaq.sample's bitstring as sample_batch packs it: its first character most
    significant."""
    return int(key, 2)


def _within(samples: np.ndarray, exact: float) -> tuple[float, float]:
    """How far a mean of +-1 samples sits from its exact value, and five standard errors."""
    return abs(samples.mean() - exact), 5 * max(np.sqrt((1 - exact ** 2) / len(samples)),
                                               1 / len(samples))


def check_sampling(option: str) -> bool:
    """Shots, through cudaq.sample and sample_batch, against CUDA-Q.

    A basis state has one outcome, so there both must equal CUDA-Q's to the bit: at four
    qubits against qpp-cpu, and at a hundred -- past what one int64 packs -- against
    tensornet. A five-qubit distribution must sit as close to the exact one as qpp-cpu's
    own shots do. At forty and eighty qubits, where no exact distribution can be written
    out, the marginals at each end and the middle of the chain and their neighbours'
    correlations must sit within five standard errors of tensornet's exact expectations.
    A seed must reproduce the shots, the per-shot sequence must add up to the counts, and
    an observe with shots must estimate the exact value.
    """
    ok = True
    _select(REFERENCE, None)
    want4 = dict(cudaq.sample(basis4, shots_count=50).items())
    want_subset = dict(cudaq.sample(subset, shots_count=50).items())
    want_rows = [dict(cudaq.sample(flipped, [a], shots_count=1).items())
                 for a in (0.0, np.pi)]
    cudaq.set_target("tensornet", option=option)
    want100 = dict(cudaq.sample(basis100, shots_count=20).items())
    cudaq.set_target("cuqml-tensornet", option=option)
    got4 = dict(cudaq.sample(basis4, shots_count=50).items())
    got_subset = dict(cudaq.sample(subset, shots_count=50).items())
    got100 = dict(cudaq.sample(basis100, shots_count=20).items())
    got_rows = cuqml.sample_batch(flipped, _cuda([[0.0], [np.pi]], option), shots_count=8)
    rows_ok = all(set(row.tolist()) == {_packed_key(k) for k in want}
                  for row, want in zip(got_rows, want_rows))
    ok &= _report(f"{option}: basis states, exactly", got4 == want4 and got100 == want100
                  and got_subset == want_subset and rows_ok,
                  f"4 qubits {got4}, one of them {got_subset}, 100 qubits one outcome of "
                  f"{len(next(iter(got100)))} bits, rows {got_rows[:, 0].tolist()}")

    row = list(THETA[1])
    _select(REFERENCE, None)
    amps = np.array(cudaq.get_state(ansatz, row), dtype=complex)
    exact = {format(i, "04b")[::-1]: abs(a) ** 2 for i, a in enumerate(amps)}
    own = []
    for rep in range(REPEATS):
        cudaq.set_random_seed(1000 + rep)
        counts = cudaq.sample(ansatz, row, shots_count=SHOTS)
        own.append(_tv({k: v / SHOTS for k, v in counts.items()}, exact))
    bar = MARGIN * max(own)
    cudaq.set_target("cuqml-tensornet", option=option)
    mine = []
    for rep in range(REPEATS):
        cudaq.set_random_seed(2000 + rep)
        counts = cudaq.sample(ansatz, row, shots_count=SHOTS)
        mine.append(_tv({k: v / SHOTS for k, v in counts.items()}, exact))
    out = cuqml.sample_batch(ansatz, _cuda([row] * REPEATS, option), shots_count=SHOTS)
    for r in out:
        values, counts = r.unique(return_counts=True)
        mine.append(_tv({format(int(v), "04b"): int(c) / SHOTS
                         for v, c in zip(values, counts)}, exact))
    ok &= _report(f"{option}: a distribution, within qpp-cpu's spread", max(mine) < bar,
                  f"max TV {max(mine):.4f} against qpp-cpu's own {max(own):.4f}, "
                  f"{len(mine)} runs of {SHOTS} shots")

    for kernel, n, through in ((hea40, 40, "sample_batch"), (hea80, 80, "cudaq.sample")):
        theta = list(np.random.default_rng(n).uniform(-np.pi, np.pi, size=2 * n))
        cudaq.set_target("tensornet", option=option)
        singles = {a: cudaq.observe(kernel, cudaq.spin.z(a), theta).expectation()
                   for a in (0, n // 2, n - 1)}
        pairs = {(a, a + 1): cudaq.observe(kernel, cudaq.spin.z(a) * cudaq.spin.z(a + 1),
                                           theta).expectation()
                 for a in (0, n // 2, n - 2)}
        cudaq.set_target("cuqml-tensornet", option=option)
        shots = 4000
        if through == "sample_batch":
            packed = cuqml.sample_batch(kernel, _cuda(theta, option), shots_count=shots)
            bits = ((packed[:, None].cpu() >> torch.arange(n - 1, -1, -1)) & 1).numpy()
        else:
            counts = cudaq.sample(kernel, theta, shots_count=shots)
            bits = np.array([[int(c) for c in key] for key, m in counts.items()
                             for _ in range(m)])
        z = 1 - 2 * bits
        worst = max([(*_within(z[:, a], e), f"<Z{a}>") for a, e in singles.items()]
                    + [(*_within(z[:, a] * z[:, b], e), f"<Z{a} Z{b}>")
                       for (a, b), e in pairs.items()], key=lambda w: w[0] / w[1])
        ok &= _report(f"{option}: {n} qubits through {through}", worst[0] < worst[1],
                      f"{shots} shots; worst {worst[2]} {worst[0]:.4f} off, within "
                      f"{worst[1]:.4f}")

    cudaq.set_target("cuqml-tensornet", option=option)
    runs = []
    for seed in (7, 7, 8):
        cudaq.set_random_seed(seed)
        runs.append(dict(cudaq.sample(ansatz, row, shots_count=500).items()))
    cudaq.set_random_seed(7)
    first = cuqml.sample_batch(ansatz, _cuda([row], option), shots_count=500)
    cudaq.set_random_seed(7)
    second = cuqml.sample_batch(ansatz, _cuda([row], option), shots_count=500)
    ok &= _report(f"{option}: a seed reproduces the shots",
                  runs[0] == runs[1] and runs[0] != runs[2] and torch.equal(first, second),
                  "the same seed twice, the same shots; another seed, others")

    result = cudaq.sample(sampled, row, shots_count=300, explicit_measurements=True)
    sequence = result.get_sequential_data()
    tally = {k: sequence.count(k) for k in set(sequence)}
    ok &= _report(f"{option}: the per-shot sequence", len(sequence) == 300
                  and tally == dict(result.items()), f"{len(sequence)} shots, adding up to "
                  f"the counts")

    _select(REFERENCE, None)
    exact_h = cudaq.observe(ansatz, H, row).expectation()
    cudaq.set_target("cuqml-tensornet", option=option)
    estimate = cudaq.observe(ansatz, H, row, shots_count=SHOTS).expectation()
    spread = 5 * sum(abs(t.evaluate_coefficient()) for t in cudaq.SpinOperator(H)
                     if not t.is_identity()) / np.sqrt(SHOTS)
    ok &= _report(f"{option}: an observe with shots", abs(estimate - exact_h) < spread,
                  f"{estimate:.4f} against the exact {exact_h:.4f}, within {spread:.4f}")
    return ok


#: Shots of a distribution drawn under explicit_measurements, where cudaq.sample executes
#: the kernel once per shot on qpp-cpu: 0.05 ms on an idle machine, but measured at 0.2 s
#: on one loaded past its cores, so fewer than SHOTS are drawn, and the bar is qpp-cpu's
#: own spread at that count. Under the flag the qubits are drawn in another order, which
#: no other check here reaches: this one holds that draw as well as the order of the key.
EXPLICIT_SHOTS = 2000
_EXPLICIT: dict = {}


def _explicit_reference() -> dict:
    """What cudaq.sample gives under explicit_measurements on qpp-cpu, taken once for both
    precisions: basis rows of ``unordered`` and of ``computed_then_gate`` under each flag,
    the flagged accessors on the former, a spread row's flagged shots over seeded repeats,
    a qubit measured twice, measurements made before any gate on two rows, and the words a
    kernel with no mz is refused in."""
    if _EXPLICIT:
        return _EXPLICIT
    pi = np.pi
    rows = [[pi, 0.0, 0.0, 0.0], [0.0, 0.0, pi, 0.0], [pi, pi, 0.0, pi], [0.0, pi, pi, pi]]
    computed_rows = [[pi / 2, 0.0, 0.0], [0.0, pi, pi]]
    marginals = ([0], [1], [2], [0, 2], [1, 2])
    spread, basis = [0.9, 1.7, 2.4, 0.5], [pi, 0.0]
    _select(REFERENCE, None)

    def counts_of(kernel, of, flag: bool) -> list[dict]:
        return [dict(cudaq.sample(kernel, r, shots_count=8,
                                  explicit_measurements=flag).items()) for r in of]

    results = {flag: [cudaq.sample(unordered, r, shots_count=8, explicit_measurements=flag)
                      for r in rows] for flag in (False, True)}
    runs = []
    for rep in range(REPEATS):
        cudaq.set_random_seed(3000 + rep)
        counts = cudaq.sample(unordered, spread, shots_count=EXPLICIT_SHOTS,
                              explicit_measurements=True)
        runs.append({k: v / EXPLICIT_SHOTS for k, v in counts.items()})
    try:
        cudaq.sample(ansatz, list(THETA[0]), shots_count=8, explicit_measurements=True)
        unmeasured = f"{REFERENCE} accepted it"
    except RuntimeError as e:
        unmeasured = " ".join(str(e).split())
    _EXPLICIT.update(
        rows=rows, computed_rows=computed_rows, marginals=marginals, spread=spread,
        basis=basis, runs=runs, unmeasured=unmeasured,
        keys={flag: [dict(r.items()) for r in results[flag]] for flag in results},
        computed_keys={flag: counts_of(computed_then_gate, computed_rows, flag)
                       for flag in (False, True)},
        top=[r.most_probable() for r in results[True]],
        marginal_keys=[[dict(r.get_marginal_counts(idx).items()) for r in results[True]]
                       for idx in marginals],
        twice=counts_of(remeasured, [basis], True)[0],
        first={flag: counts_of(measured_first, [basis, basis[::-1]], flag)
               for flag in (False, True)})
    return _EXPLICIT


def check_explicit_measurements(option: str) -> bool:
    """sample_batch under explicit_measurements, against cudaq.sample under it on qpp-cpu.

    What cannot be given comes first, so that what follows runs after a refusal. A qubit
    measured twice is drawn twice by CUDA-Q, each where the state stood, so its key holds
    more bits than the kernel has measured qubits: one draw per row cannot give it, and it
    is refused by name, while the call the refusal names gives CUDA-Q's key. Measurements
    made before any gate CUDA-Q draws before any gate, one key on rows whose states
    differ: there is no circuit to batch, and that is refused the same way. A reset keeps
    the refusal this target gives it under either flag, also where its qubit is then
    measured again. A kernel with no mz is refused by cudaq.sample itself, and here in its
    words.

    Then the order. On basis states where the key by ascending qubit and the key in the
    order the mz calls ran are different keys -- which qpp-cpu is held to first -- each
    flag must give CUDA-Q's to the bit, and under the flag the accessors CUDA-Q's own. So
    must a kernel that computes an angle from its arguments and applies a parametric gate
    after its mz calls, whose gates under the flag end where CUDA-Q drew while the IR the
    angle is read from runs on. On a state whose two orders are two distributions, the
    flagged shots must sit within the spread qpp-cpu's own runs show against one another,
    and the unflagged ones outside it.
    """
    def tally(shots: torch.Tensor, width: int) -> dict:
        values, counts = shots.unique(return_counts=True)
        return {format(int(v), f"0{width}b"): int(c) for v, c in zip(values, counts)}

    def batch(kernel, rows, flag: bool, shots: int = 8) -> torch.Tensor:
        return cuqml.sample_batch(kernel, _cuda(rows, option), shots_count=shots,
                                  explicit_measurements=flag)

    def keyed(kernel, rows, want: dict) -> tuple[bool, dict]:
        """Whether each flag's rows are qpp-cpu's keys -- one a row, and another under the
        flag, or the reference could not tell the orders apart -- and the rows."""
        got = {flag: batch(kernel, rows, flag) for flag in (False, True)}
        apart = all(len(a) == 1 and len(b) == 1 and a != b
                    for a, b in zip(want[False], want[True]))
        return apart and all([tally(shots, len(out._measured)) for shots in out]
                             == want[flag] for flag, out in got.items()), got

    def shown(got: dict, want: dict) -> str:
        return (f"flagged rows {got[True][:, 0].tolist()} for {REFERENCE}'s "
                f"{[next(iter(w)) for w in want[True]]}, unflagged "
                f"{got[False][:, 0].tolist()} for {[next(iter(w)) for w in want[False]]}")

    ok = True
    ref = _explicit_reference()
    basis, remedy = ref["basis"], ("explicit_measurements=True", "cudaq.sample(")
    cudaq.set_target("cuqml-tensornet", option=option)
    own = {kernel.name: dict(cudaq.sample(kernel, basis, shots_count=8,
                                          explicit_measurements=True).items())
           for kernel in (remeasured, measured_first)}
    problems = [f"{name}: {problem}" for name, problem in (
        ("a qubit measured twice", _refused(
            lambda: batch(remeasured, [basis], True),
            NotImplementedError, *remedy, "measures a qubit again")),
        ("mz before any gate", _refused(
            lambda: batch(measured_first, [basis], True),
            NotImplementedError, *remedy, "before any gate")),
        ("a reset, then mz again", _refused(
            lambda: batch(reset_remeasured, [basis], True),
            NotImplementedError, "applies reset", "holds none to collapse")),
        ("no mz", _refused(
            lambda: batch(ansatz, [THETA[0]], True),
            RuntimeError, ref["unmeasured"]))) if problem]
    if len(next(iter(ref["twice"]))) <= 2 or own["remeasured"] != ref["twice"]:
        problems.append(f"measured twice, cudaq.sample gives {own['remeasured']} here and "
                        f"{ref['twice']} on {REFERENCE}")
    first = ref["first"]
    one_key = first[True][0] == first[True][1] == own["measured_first"]
    if not one_key or first[False][0] == first[False][1]:
        problems.append(f"mz before any gate, cudaq.sample gives {own['measured_first']} "
                        f"here and {first} on {REFERENCE}")
    ok &= _report(f"{option}: explicit_measurements, refusals", not problems,
                  "; ".join(problems) if problems else
                  f"a qubit measured twice, which CUDA-Q keys {sorted(ref['twice'])}; mz "
                  f"before any gate, {sorted(first[True][0])} on every row; a reset, as "
                  f"ever; and no mz, as cudaq.sample refuses it")

    keys_ok, got = keyed(unordered, ref["rows"], ref["keys"])
    got_marginals = [[tally(shots, len(idx)) for shots in got[True].get_marginal_counts(idx)]
                     for idx in ref["marginals"]]
    ok &= _report(f"{option}: explicit_measurements, basis states", keys_ok
                  and got[True].most_probable() == ref["top"]
                  and got_marginals == ref["marginal_keys"], shown(got, ref["keys"]))

    keys_ok, got = keyed(computed_then_gate, ref["computed_rows"], ref["computed_keys"])
    ok &= _report(f"{option}: explicit_measurements, a computed angle", keys_ok,
                  shown(got, ref["computed_keys"]))

    bar = MARGIN * max(_tv(a, b) for a, b in itertools.combinations(ref["runs"], 2))
    cudaq.set_random_seed(4000)
    mine = {}
    for flag in (True, False):
        out = batch(unordered, [ref["spread"]] * REPEATS, flag, EXPLICIT_SHOTS)
        mine[flag] = [_tv({k: c / EXPLICIT_SHOTS for k, c in tally(shots, 3).items()}, run)
                      for shots in out for run in ref["runs"]]
    ok &= _report(f"{option}: explicit_measurements, a distribution",
                  max(mine[True]) < bar < min(mine[False]),
                  f"max TV {max(mine[True]):.4f} against {REFERENCE}'s runs, within its own "
                  f"{bar:.4f}; unflagged, at least {min(mine[False]):.4f}")
    return ok


def check_too_large(option: str) -> bool:
    """A contraction past the GPU is refused before anything is allocated, by name."""
    cudaq.set_target("cuqml-tensornet", option=option)
    problem = _refused(
        lambda: cuqml.observe_batch(brickwork, cudaq.spin.z(30), _cuda(np.full(60, 0.3), option)),
        torch.cuda.OutOfMemoryError, "cuqml.observe_batch", "does not slice")
    return _report(f"{option}: too large to contract, refused", problem is None,
                   problem or "OutOfMemoryError before allocating, by name")


def check_state_vector_between() -> bool:
    """The state vector between tensor-network runs and refusals, every precision after
    every other: each run on its own build's session, against qpp-cpu, through CUDA-Q and
    through the torch surface. The tensor network's turn is a refused cudaq.get_state
    and then an observe that must be right.
    """
    _select(REFERENCE, None)
    ref_state = np.array(cudaq.get_state(ansatz, list(THETA[0])), dtype=complex)
    ref_values = np.array([cudaq.observe(ansatz, H, list(t)).expectation() for t in THETA])
    problems = []
    for tn, sv in (("fp32", "fp32"), ("fp64", "fp64"), ("fp64", "fp32"), ("fp32", "fp64")):
        cudaq.set_target("cuqml-tensornet", option=tn)
        refusal = _refused(lambda: cudaq.get_state(ansatz, list(THETA[0])), RuntimeError,
                           "cuqml-tensornet")
        if refusal:
            problems.append(f"tn {tn}: {refusal}")
        d = abs(cudaq.observe(ansatz, H, list(THETA[1])).expectation() - ref_values[1])
        if d > BAR[tn] * _scale(H):
            problems.append(f"tn {tn}: <H> {d:.1e} off")
        cudaq.set_target("cuqml", option=sv)
        state = np.array(cudaq.get_state(ansatz, list(THETA[0])))
        want = np.complex128 if sv == "fp64" else np.complex64
        if state.dtype != want or state.shape != ref_state.shape:
            problems.append(f"sv {sv} after tn {tn}: {state.dtype} {state.shape}")
            continue
        values = cuqml.observe_batch(ansatz, H, _cuda(THETA, sv)).cpu().numpy()
        d = max(float(np.abs(state - ref_state).max()),
                abs(cudaq.observe(ansatz, H, list(THETA[0])).expectation() - ref_values[0]),
                float(np.abs(values - ref_values).max()))
        if d > BAR[sv] * _scale(H):
            problems.append(f"sv {sv} after tn {tn}: {d:.1e} off")
    return _report("state vector between tensor-network runs", not problems,
                   "; ".join(problems) if problems
                   else f"four orders, each against {REFERENCE}")


def _launched(call) -> set[str]:
    """The name of every CUDA kernel ``call`` launched."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    return {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}


def _kinds(names: set[str]) -> set[str]:
    """Which contraction kernels ``names`` hold: ``tiled``, ``original``, ``grouped``."""
    return ({"tiled"} if any("tiled_kernel" in name for name in names) else set()) | (
        {"original"} if any("contract_kernel" in name for name in names) else set()) | (
        {"grouped"} if any("group_kernel" in name for name in names) else set())


def _tiles(names: set[str]) -> set[tuple[int, int]]:
    """The tile of every tiled kernel in ``names``, ``(BM, BN)``: the last two of its
    template's arguments, as ``tiled_kernel<float, float2, 16, 64>`` names them."""
    return {(int(a), int(b)) for name in names
            for a, b in re.findall(r"tiled_kernel<[^<>]*?(\d+),\s*(\d+)>", name)}


def _kernels_run(call) -> set[str]:
    """Which contraction kernels ``call`` launched, by name: ``tiled``, ``original``,
    ``grouped``."""
    return _kinds(_launched(call))


def _step(rng, m: int, n: int, k: int, l: int, batch: str, rows: int, dtype: torch.dtype,
          fastest: str | None = None):
    """A random contraction step: ``m`` modes only x holds, ``n`` only y, ``l`` both keep
    and ``k`` both sum, and the batch in ``batch`` ("x", "y" or "both") at ``rows`` -- each
    operand made in ``dtype``, its modes shuffled, and made awkward at random: a permuted
    layout, a zero-stride mode, a slice of a larger tensor. ``fastest`` ("x" or "y"), where
    given, puts the result's fastest leg among the modes only that operand holds, which
    decides which way round the tiled kernel takes the product. Returns the operands,
    whether each is to be read conjugated, the legs, and the einsum of exactly the values
    read, in complex128."""
    labels = list(range(1, 1 + m + n + l + k))
    rng.shuffle(labels)
    lm, ln, ll, lk = labels[:m], labels[m:m + n], labels[m + n:m + n + l], labels[m + n + l:]
    if fastest is not None:
        # The result keeps its legs in order, so its fastest is its largest: traded with
        # the largest of those only ``fastest`` holds.
        own = lm if fastest == "x" else ln
        trade = {max(lm + ln + ll): max(own), max(own): max(lm + ln + ll)}
        lm, ln, ll = ([trade.get(g, g) for g in group] for group in (lm, ln, ll))
    legs_x = lm + ll + lk + ([0] if batch in ("x", "both") else [])
    legs_y = ln + ll + lk + ([0] if batch in ("y", "both") else [])
    rng.shuffle(legs_x)
    rng.shuffle(legs_y)
    legs_out = [0] + sorted(lm + ln + ll)
    operands, conj = [], []
    for legs in (legs_x, legs_y):
        t = torch.randn([rows if leg == 0 else 2 for leg in legs], dtype=dtype, device="cuda")
        way = rng.integers(4)
        d = int(rng.integers(t.dim()))
        if way == 0:
            perm = list(rng.permutation(t.dim()))
            t = t.permute(perm).contiguous().permute([perm.index(i) for i in range(t.dim())])
        elif way == 1 and t.shape[d] == 2:
            t = t.narrow(d, 0, 1).expand(*t.shape)
        elif way == 2:
            t = torch.cat([t, torch.randn_like(t)], dim=d).narrow(d, 0, t.shape[d])
        operands.append(t)
        conj.append(bool(rng.random() < 0.3))
    letter = {leg: chr(ord("a") + i) for i, leg in enumerate(sorted(set(legs_x + legs_y)))}
    eq = ",".join("".join(letter[g] for g in legs) for legs in (legs_x, legs_y))
    wide = [t.to(torch.complex128) for t in operands]     # the same values, exactly
    ref = torch.einsum(eq + "->" + "".join(letter[g] for g in legs_out),
                       *(t.conj() if c else t for t, c in zip(wide, conj)))
    return operands, conj, (tuple(legs_x), tuple(legs_y), tuple(legs_out)), ref


def check_contraction_kernels(option: str) -> bool:
    """Each step is one of two kernels: the original for any contraction, and a tiled one
    for a matrix product -- C[l, m, n] = sum_k X[l, m, k] Y[l, k, n] -- with work enough to
    fill the GPU. Steps drawn at random of both sizes, against torch.einsum in complex128 on
    awkward operands, each seen by name to run the kernel its shape asks for: the large
    ones sized by this GPU's multiprocessor count, so they tile on any GPU."""
    from cuqml.core.network import _kernel

    dtype = {"fp32": torch.complex64, "fp64": torch.complex128}[option]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rng = np.random.default_rng({"fp32": 31, "fp64": 32}[option])
    ok = True
    for size, want in (("large", {"tiled"}), ("small", {"original"})):
        worst, ran = 0.0, set()
        for case in range(8):
            batch = ("both", "x", "y")[case % 3]
            # Large: M and N at least 64 and K 256, with a row per multiprocessor and three
            # more, so the tiled kernel has at least that many blocks of 64 x 64 outputs.
            # Small: K under 8, which only the original kernel takes.
            m, n, k = (6, 6, 8) if size == "large" else ((2, 6, 2), (6, 2, 2), (6, 6, 2))[case % 3]
            rows = sms + 3 if size == "large" else 5
            operands, conj, legs, ref = _step(rng, m, n, k, int(rng.integers(2)), batch, rows,
                                              dtype)
            # Made in the precision read and conjugated as a view, so the kernel is handed the
            # awkward layout itself. Fixed in place: the operands were made in complex128 and
            # cast here, and at fp32 the cast copied a zero-stride mode or a slice into a dense
            # tensor, so only fp64 ever handed the kernel those layouts.
            operands = [t.conj() if c else t for t, c in zip(operands, conj)]
            out = []
            ran |= _kernels_run(lambda: out.append(_kernel(*operands, legs, rows)))
            scale = max(1.0, float(ref.abs().max()))
            worst = max(worst, float((out[0].to(torch.complex128).reshape(ref.shape) - ref)
                                     .abs().max()) / scale)
        ok &= _report(f"{option}: {size} steps vs einsum", worst < BAR[option] and ran == want,
                      f"8 awkward steps, ran {sorted(ran)}, max relative |d| = {worst:.1e}")
    return ok


def check_tiled_end_to_end(option: str) -> bool:
    """A call whose contractions tile -- ``deep20`` at 1,024 rows, seen to run the tiled
    kernel -- against the state vector's adjoint on its first rows alone: every value and
    every gradient, the same object computed two ways."""
    h = _wide(20)
    rows = np.random.default_rng(20).uniform(-np.pi, np.pi, size=(1024, 160))
    cudaq.set_target("cuqml", option=option)
    ref_values, (ref_grad,) = _values_grads(deep20, h, [rows[:3]], option)
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(rows, option, grad=True)
    values = []

    def call():
        out = cuqml.observe_batch(deep20, h, x)
        out.sum().backward()
        values.append(out.detach())

    ran = _kernels_run(call)
    got_values = values[0][:3].cpu().numpy()
    got_grad = x.grad[:3].cpu().numpy()
    dv = float(np.abs(got_values - ref_values).max())
    dg = float(np.abs(got_grad - ref_grad).max())
    return _report(f"{option}: tiled call vs state vector",
                   "tiled" in ran and dv < BAR[option] * _scale(h)
                   and dg < BAR[option] * _scale(h) * 10,
                   f"1024 rows, ran {sorted(ran)}; rows 0-2 |d| value {dv:.1e}, "
                   f"gradient {dg:.1e}")


def check_tiled_shapes(option: str) -> bool:
    """The tiled kernel at each of its sixteen tile shapes, 8 to 64 a side, against
    torch.einsum in complex128 on awkward operands: a step of 2**m by 2**n for each, the
    batch a dimension of its own and sized so the launch has a block for every
    multiprocessor and one more -- the last block part-empty where several tiles share one
    -- and two steps whose batch is folded into M, then N, at a row count no tile divides,
    so that the last tile is partial. Each step's fastest output leg is one only y holds,
    where the kernel takes the product as built rather than transposed. Each seen by name
    to run tiled, and the shapes it ran read from the same names."""
    from cuqml.core.network import _kernel

    dtype = {"fp32": torch.complex64, "fp64": torch.complex128}[option]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rng = np.random.default_rng({"fp32": 41, "fp64": 42}[option])

    def per_block(m: int, n: int) -> int:
        """Tiles of 2**m by 2**n a 256-thread block holds: a thread keeps 2 outputs a
        side, 4 at 64."""
        side = lambda e: (1 << e) // (4 if e >= 6 else 2)
        return 256 // (side(m) * side(n))

    # (m, n, batch, rows): M is 2**m, times the rows where x alone holds the batch; N
    # likewise for y; K is 2**8.
    cases = [(m, n, "both", per_block(m, n) * sms + 1)
             for m in range(3, 7) for n in range(3, 7)]
    cases += [(2, 6, "x", 16 * sms + 3),        # M = 4 rows: the last 64-row tile partial
              (6, 1, "y", 32 * sms + 3)]        # N = 2 rows: likewise in N
    worst, ran, tiles = 0.0, set(), set()
    for m, n, batch, rows in cases:
        operands, conj, legs, ref = _step(rng, m, n, 8, 0, batch, rows, dtype, fastest="y")
        operands = [t.conj() if c else t for t, c in zip(operands, conj)]
        out = []
        names = _launched(lambda: out.append(_kernel(*operands, legs, rows)))
        ran |= _kinds(names)
        tiles |= _tiles(names)
        scale = max(1.0, float(ref.abs().max()))
        worst = max(worst, float((out[0].to(torch.complex128).reshape(ref.shape) - ref)
                                 .abs().max()) / scale)
    every = {(a, b) for a in (8, 16, 32, 64) for b in (8, 16, 32, 64)}
    return _report(f"{option}: tiled steps, every tile shape, vs einsum",
                   worst < BAR[option] and ran == {"tiled"} and tiles == every,
                   f"{len(cases)} steps, {len(tiles & every)} of the 16 tile shapes, "
                   f"max relative |d| = {worst:.1e}")


def check_tiled_odd_batch(option: str) -> bool:
    """A call that tiles at a batch no tile divides -- ``deep20`` at 1,003 rows -- against
    the state vector's adjoint on rows across it, the first, the middle and the last: every
    value and every gradient, at the bars ``check_tiled_end_to_end`` holds the same object
    to."""
    h = _wide(20)
    rows = np.random.default_rng(21).uniform(-np.pi, np.pi, size=(1003, 160))
    pick = [0, 501, 1002]
    cudaq.set_target("cuqml", option=option)
    ref_values, (ref_grad,) = _values_grads(deep20, h, [rows[pick]], option)
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(rows, option, grad=True)
    values = []

    def call():
        out = cuqml.observe_batch(deep20, h, x)
        out.sum().backward()
        values.append(out.detach())

    names = _launched(call)
    dv = float(np.abs(values[0][pick].cpu().numpy() - ref_values).max())
    dg = float(np.abs(x.grad[pick].cpu().numpy() - ref_grad).max())
    return _report(f"{option}: tiled call at an odd batch",
                   "tiled" in _kinds(names) and dv < BAR[option] * _scale(h)
                   and dg < BAR[option] * _scale(h) * 10,
                   f"1003 rows, {len(_tiles(names))} tile shapes; rows 0, 501, 1002 |d| "
                   f"value {dv:.1e}, gradient {dg:.1e}")


def check_grouped_launches(option: str) -> bool:
    """An unrecorded call -- here its first, before it is recorded -- launches each wave of
    its independent steps together, several to a launch, where a replay runs every step on
    its own: the two must agree bit for bit, values and gradient, and so must a call with
    no gradient, which runs its terms in runs that fit memory. The first call is seen by
    name to have launched grouped kernels, so this cannot pass on the per-step path alone."""
    from cuqml.core import network

    h = _wide(20)
    # A batch no other check uses, so the first call here is a first sighting.
    rows = np.random.default_rng(61).uniform(-np.pi, np.pi, size=(61, 160))
    cudaq.set_target("cuqml-tensornet", option=option)
    network._RECORDINGS.clear()
    calls = []

    def call():
        x = _cuda(rows, option, grad=True)
        values = cuqml.observe_batch(deep20, h, x)
        values.sum().backward()
        calls.append((values.detach(), x.grad))

    ran = _kernels_run(call)
    for _ in range(3):
        call()
    recorded = bool(network._RECORDINGS)
    same = all(torch.equal(a, b) for a, b in zip(calls[0], calls[-1]))
    network._RECORDINGS.clear()
    x = _cuda(rows[::-1].copy(), option)
    with torch.no_grad():
        plain = [cuqml.observe_batch(deep20, h, x) for _ in range(4)]
    same_plain = torch.equal(plain[0], plain[-1]) and bool(network._RECORDINGS)
    return _report(f"{option}: grouped launches vs replay",
                   "grouped" in ran and recorded and same and same_plain,
                   f"61 rows, ran {sorted(ran)}; first call == replayed: values and gradient "
                   f"{same}, without a gradient {same_plain}")


def _every(n: int) -> list[list[int]]:
    """Every basis state of ``n`` qubits as amplitudes take them, least-significant-first:
    entry ``i`` is index ``i``'s bits, so it lines up with a state vector's index."""
    return [[(i >> b) & 1 for b in range(n)] for i in range(1 << n)]


def _rows(args) -> list[list]:
    """Each row's arguments, as cudaq takes them one call at a time."""
    return [[list(a[r]) if a.ndim > 1 else list(a) for a in args] for r in range(len(args[0]))]


def _amplitude_jacobians(kernel, args, states, option: str) -> list[np.ndarray]:
    """Every amplitude's derivative, its real and its imaginary part, in every element of
    each argument, on the current target: ``(rows, k, 2, *argument's shape)`` per argument."""
    xs = tuple(_cuda(a, option) for a in args)

    def f(*theta):
        return torch.view_as_real(cuqml.get_state_batch(kernel, *theta).amplitudes(states))

    return [j.cpu().numpy() for j in torch.autograd.functional.jacobian(f, xs)]


def _exact_derivatives(kernel, row: list, phases: set[int]) -> np.ndarray:
    """``(2**n, len(row))`` complex: every amplitude's derivative in each angle of ``row``,
    from qpp-cpu's state by the exact rules in ``check_amplitude_gradients`` -- ``phases``
    naming the angles that are phases; the rest are rotations."""
    _select(REFERENCE, None)

    def state(theta) -> np.ndarray:
        return np.array(cudaq.get_state(kernel, list(theta)), dtype=complex)

    base = state(row)
    out = []
    for i, angle in enumerate(row):
        up, down = list(row), list(row)
        up[i], down[i] = angle + np.pi, angle - np.pi
        out.append(0.5j * (base - state(up)) if i in phases
                   else 0.25 * (state(up) - state(down)))
    return np.stack(out, axis=1)


def check_amplitudes(option: str) -> bool:
    """``get_state_batch(...).amplitudes``, amplitude for amplitude against qpp-cpu's
    ``cudaq.get_state``: every basis state of every row, the global phase included, for
    every group of constructs and for a kernel of two arguments with computed angles. Then
    the accessors among themselves: the list and string spellings alike, a reversed order
    reversed, ``amplitude`` the column ``amplitudes`` gives, and a 1-D result ``(k,)`` and
    0-dim, as ``BatchState``'s are."""
    ok = True
    cases = [(kernel, (GROUP_THETA[:, :8 + extra],)) for kernel, extra in GROUPS]
    cases.append((written, (GAMMAS, BETAS)))
    for kernel, args in cases:
        n = 5 if kernel is written else 4
        _select(REFERENCE, None)
        ref = np.array([np.array(cudaq.get_state(kernel, *row), dtype=complex)
                        for row in _rows(args)])
        cudaq.set_target("cuqml-tensornet", option=option)
        xs = [_cuda(a, option) for a in args]
        got = cuqml.get_state_batch(kernel, *xs).amplitudes(_every(n)).cpu().numpy()
        d = float(np.abs(got - ref).max())
        ok &= _report(f"{option}: amplitudes, {kernel.name}", d < BAR[option],
                      f"all {1 << n} basis states x {len(ref)} rows vs {REFERENCE}, "
                      f"max |d| = {d:.1e}")

    cudaq.set_target("cuqml-tensornet", option=option)
    every = _every(4)
    psi = cuqml.get_state_batch(ansatz, _cuda(THETA, option))
    forward = psi.amplitudes(every)
    problems = []
    for name, got, want in (
            ("the string spelling", psi.amplitudes(["".join(map(str, b)) for b in every]),
             forward),
            ("a reversed order", psi.amplitudes(every[::-1]), forward.flip(1)),
            ("amplitude", psi.amplitude(every[5]), forward[:, 5])):
        d = float((got - want).abs().max())
        if d > BAR[option]:
            problems.append(f"{name} {d:.1e} off")
    one = cuqml.get_state_batch(ansatz, _cuda(THETA[0], option))
    shapes = (tuple(one.amplitudes(every[:3]).shape), tuple(one.amplitude(every[0]).shape))
    if shapes != ((3,), ()):
        problems.append(f"a 1-D result gives {shapes}")
    return ok & _report(f"{option}: amplitude accessors", not problems,
                        "; ".join(problems) if problems else
                        "spellings, order, amplitude vs amplitudes, and 1-D shapes agree")


def check_amplitude_gradients(option: str) -> bool:
    """Every amplitude's derivative, real and imaginary parts, in every argument of every
    row: against the state vector's -- the same object by its adjoint sweep -- and, for
    the two kernels with rotations under two controls and a controlled u3, against exact
    rules taken from qpp-cpu's own amplitudes.

    The rules. A rotation ``R(t) = exp(-i t P / 2)`` has ``dR/dt = R(t + pi) / 2`` and
    ``R(t - pi) = -R(t + pi)``; under controls it is ``P0 x I + P1 x R(t)``, so
    ``A(t + pi) - A(t - pi)`` keeps the ``P1`` half alone, twice over: ``dA/dt =
    (A(t + pi) - A(t - pi)) / 4``, with any number of controls. A phase -- r1's, or u3's
    two, since ``u3(t, p, l) = r1(p) ry(t) r1(l)`` -- has ``r1(l) - r1(l + pi) =
    diag(0, 2 e^{il})``, which is ``-2i`` times ``dr1/dl``, and the controlled half alone
    again under controls: ``dA/dl = i (A(l) - A(l + pi)) / 2``.
    """
    ok = True
    for kernel, args, n in ((ansatz, (THETA,), 4), (g_rotations, (GROUP_THETA,), 4),
                            (g_controlled_rotations, (GROUP_THETA[:, :12],), 4),
                            (g_exp_pauli, (GROUP_THETA[:, :8],), 4),
                            (g_negated_control, (GROUP_THETA[:, :9],), 4),
                            (written, (GAMMAS, BETAS), 5),
                            # As in check_gradients: the state vector's sweep, seeded
                            # here from the amplitudes, now carries these gates back.
                            (g_one_control, (GROUP_THETA[:, :8],), 4),
                            (g_many_controls_fixed, (GROUP_THETA[:, :8],), 4)):
        jac = {}
        for target in ("cuqml-tensornet", "cuqml"):
            cudaq.set_target(target, option=option)
            jac[target] = _amplitude_jacobians(kernel, args, _every(n), option)
        d = max(float(np.abs(a - b).max()) for a, b in zip(jac["cuqml-tensornet"], jac["cuqml"]))
        ok &= _report(f"{option}: amplitude gradient, {kernel.name}", d < BAR[option],
                      f"{1 << n} amplitudes x {len(args[0])} rows, {len(args)} argument(s), "
                      f"vs the adjoint, max |d| = {d:.1e}")
    for kernel, args, phases in ((g_many_controls, GROUP_THETA[:, :10], {9}),
                                 (g_controlled_u3, GROUP_THETA[:, :11], {9, 10})):
        cudaq.set_target("cuqml-tensornet", option=option)
        (j,) = _amplitude_jacobians(kernel, (args,), _every(4), option)
        got = np.stack([j[r, :, 0, r] + 1j * j[r, :, 1, r] for r in range(len(args))])
        want = np.stack([_exact_derivatives(kernel, list(row), phases) for row in args])
        d = float(np.abs(got - want).max())
        ok &= _report(f"{option}: amplitude gradient, {kernel.name}", d < BAR[option],
                      f"16 amplitudes x {len(args)} rows, every angle, vs the exact rules "
                      f"on {REFERENCE}, max |d| = {d:.1e}")
    return ok


def check_amplitudes_wide(option: str) -> bool:
    """At widths no state vector holds, against CUDA-Q's tensornet at the same precision:
    its ``cudaq.get_state(...).amplitudes`` for several rows and basis states, and at forty
    qubits each amplitude's derivative in a spread of angles against ``A(t + pi) / 2`` --
    every angle there a rotation's and alone in it, where the rule of
    ``check_amplitude_gradients`` is that, ``A(t - pi)`` being ``-A(t + pi)``. Measured
    against the largest amplitude asked for, so that a small one cannot pass on its size."""
    ok = True
    for kernel, n in ((hea40, 40), (hea60, 60), (hea80, 80)):
        rows = np.random.default_rng(n + 1).uniform(-0.5, 0.5, size=(3, 2 * n))

        def flip(*qubits, n=n) -> list[int]:
            return [int(q in qubits) for q in range(n)]

        states = [flip(), flip(0), flip(n // 2), flip(n - 1), flip(0, 1),
                  [int(b) for b in np.random.default_rng(n).integers(0, 2, size=n)]]
        cudaq.set_target("tensornet", option=option)
        ref = np.array([cudaq.get_state(kernel, list(r)).amplitudes(states) for r in rows])
        cudaq.set_target("cuqml-tensornet", option=option)
        got = cuqml.get_state_batch(kernel, _cuda(rows, option)).amplitudes(states)
        d = float(np.abs(got.cpu().numpy() - ref).max()) / float(np.abs(ref).max())
        ok &= _report(f"{option}: {n}-qubit amplitudes vs tensornet", d < BAR[option],
                      f"{len(states)} basis states x {len(rows)} rows, max |d| / max |A| "
                      f"= {d:.1e}")

    row = list(np.random.default_rng(41).uniform(-0.5, 0.5, size=80))
    states = [[0] * 40, [1] + [0] * 39, [0] * 20 + [1] + [0] * 19]
    angles = [0, 1, 38, 39, 40, 41, 78, 79]
    cudaq.set_target("tensornet", option=option)
    base = np.asarray(cudaq.get_state(hea40, row).amplitudes(states), dtype=complex)
    want = []
    for i in angles:
        up = list(row)
        up[i] += np.pi
        want.append(0.5 * np.asarray(cudaq.get_state(hea40, up).amplitudes(states),
                                     dtype=complex))
    want = np.stack(want, axis=1)
    cudaq.set_target("cuqml-tensornet", option=option)
    (j,) = _amplitude_jacobians(hea40, (np.array(row),), states, option)
    got = j[:, 0, angles] + 1j * j[:, 1, angles]
    d = float(np.abs(got - want).max()) / float(np.abs(base).max())
    return ok & _report(f"{option}: 40-qubit amplitude gradient", d < BAR[option],
                        f"{len(states)} amplitudes x {len(angles)} angles vs A(t + pi) / 2 on "
                        f"tensornet, max |d| / max |A| = {d:.1e}")


def check_amplitude_refusals(option: str) -> bool:
    """What the tensor network's state cannot honour, refused by name: what needs every
    amplitude -- ``to_numpy``, a torch operation on the state, a NumPy array of it -- and a
    kernel that collapses, by measuring or by a reset; and, as the state vector refuses
    them, basis states that are not one."""
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(THETA, option)
    psi = cuqml.get_state_batch(ansatz, x)
    ok = True
    for name, kind, call, names in (
            ("to_numpy()", RuntimeError, psi.to_numpy,
             ("cuqml-tensornet", "to_numpy()", 'set_target("cuqml")')),
            ("a torch operation", RuntimeError, lambda: torch.view_as_real(psi),
             ("cuqml-tensornet", "torch.view_as_real")),
            ("a NumPy array", RuntimeError, lambda: np.asarray(psi),
             ("cuqml-tensornet", "NumPy")),
            ("a kernel that measures", NotImplementedError,
             lambda: cuqml.get_state_batch(sampled, x), ("cuqml-tensornet", "measures")),
            ("a kernel that measures part-way", NotImplementedError,
             lambda: cuqml.get_state_batch(measured_part_way, x[:, :2]),
             ("cuqml-tensornet", "measures")),
            ("a measurement in a called kernel, then a gate", NotImplementedError,
             lambda: cuqml.get_state_batch(called_then_turned, x[:, :2]),
             ("cuqml-tensornet", "measures")),
            ("a measurement in a called kernel, last", NotImplementedError,
             lambda: cuqml.get_state_batch(called_last, x[:, :1]),
             ("cuqml-tensornet", "measures")),
            ("a measurement in a called kernel, then another qubit's gate",
             NotImplementedError, lambda: cuqml.get_state_batch(called_then_other, x[:, :2]),
             ("cuqml-tensornet", "measures")),
            ("a reset", NotImplementedError,
             lambda: cuqml.get_state_batch(resets, x[:, :2]), ("applies reset",)),
            ("a basis state of the wrong width", ValueError,
             lambda: psi.amplitudes(["000"]), ("4 qubit(s)",)),
            ("a basis state that is not bits", ValueError,
             lambda: psi.amplitude("0120"), ("is bits",)),
            ("no basis states", ValueError, lambda: psi.amplitudes([]), ("at least one",))):
        problem = _refused(call, kind, "cuqml.get_state_batch", *names)
        ok &= _report(f"{option}: amplitudes, {name} refused", problem is None,
                      problem or f"{kind.__name__}, by name")
    return ok


def check_amplitude_replay(option: str) -> bool:
    """An amplitude call made again is recorded and replayed, as an expectation is: four
    calls with a gradient -- run, recorded, replayed -- every amplitude and the gradient
    of a loss weighting each one's real and imaginary parts against the state vector's,
    each time, and the call actually recorded. Then a batch of no rows, with the state
    vector's shapes and dtypes. At fp64, PyTorch's gradcheck and gradgradcheck through
    replayed amplitudes."""
    from cuqml.core import network

    states = [_every(4)[i] for i in (0, 5, 10, 15, 3)]
    gen = np.random.default_rng(13)
    weight = gen.normal(size=(len(THETA), len(states))) + 1j * gen.normal(size=(len(THETA),
                                                                               len(states)))

    def call() -> tuple[np.ndarray, np.ndarray]:
        x = _cuda(THETA, option, grad=True)
        a = cuqml.get_state_batch(ansatz, x).amplitudes(states)
        (a * torch.tensor(weight, dtype=a.dtype, device="cuda")).real.sum().backward()
        return a.detach().cpu().numpy(), x.grad.cpu().numpy()

    cudaq.set_target("cuqml", option=option)
    ref_v, ref_g = call()
    cudaq.set_target("cuqml-tensornet", option=option)
    network._RECORDINGS.clear()
    d = 0.0
    for _ in range(4):
        v, g = call()
        d = max(d, float(np.abs(v - ref_v).max()), float(np.abs(g - ref_g).max()))
    recorded = any(key[1] == network._AMPLITUDES for key in network._RECORDINGS)
    ok = _report(f"{option}: amplitude calls 1-4", recorded and d < BAR[option],
                 f"run, recorded, replayed: values and gradient vs the adjoint, max |d| = "
                 f"{d:.1e}" + ("" if recorded else "; never recorded"))

    shapes = {}
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target, option=option)
        x = _cuda(np.zeros((0, THETA.shape[1])), option, grad=True)
        a = cuqml.get_state_batch(ansatz, x).amplitudes(states)
        # A real loss of the amplitudes: view_as_real's backward is view_as_complex, which
        # refuses the expanded gradient a sum of no elements hands it, on either target.
        a.abs().sum().backward()
        shapes[target] = (f"amplitudes {tuple(a.shape)} {a.dtype}, gradient "
                          f"{tuple(x.grad.shape)} {x.grad.dtype}")
    ok &= _report(f"{option}: amplitudes of no rows", len(set(shapes.values())) == 1,
                  f"as the state vector: {shapes['cuqml']}" if len(set(shapes.values())) == 1
                  else f"{shapes['cuqml-tensornet']} vs the state vector's {shapes['cuqml']}")

    if option == "fp64":
        cudaq.set_target("cuqml-tensornet", option=option)
        x = _cuda(THETA[:2], option, grad=True)

        def f(theta):
            return torch.view_as_real(cuqml.get_state_batch(ansatz, theta).amplitudes(states))

        problems = [name for name, check in (("gradcheck", torch.autograd.gradcheck),
                                             ("gradgradcheck", torch.autograd.gradgradcheck))
                    if not check(f, (x,), raise_exception=False)]
        ok &= _report(f"{option}: amplitudes, gradcheck and gradgradcheck", not problems,
                      f"failed: {problems}" if problems
                      else "PyTorch's finite differences, first and second derivatives")
    return ok


def check_layer_amplitudes(option: str) -> bool:
    """``TorchLayer(..., amplitudes=...)`` on the tensor network: its output against
    ``get_state_batch(...).amplitudes`` viewed as real, which it is, and against the same
    layer on the state vector -- values, and the gradient in its inputs and its weights;
    and the layer without observables or amplitudes still refused here, by
    ``check_torch_refusals``."""
    states = ["0101", [1, 1, 0, 0], "0000"]
    init = torch.tensor(THETA[0, 4:])
    gen = np.random.default_rng(17)
    weight = gen.normal(size=(len(THETA), 2 * len(states)))
    outs, grads = {}, {}
    for target in ("cuqml-tensornet", "cuqml"):
        cudaq.set_target(target, option=option)
        layer = cuqml.TorchLayer(ansatz, (4,), amplitudes=states,
                                 init=lambda w: w.copy_(init)).to(device="cuda",
                                                                  dtype=DTYPE[option])
        x = _cuda(THETA[:, :4], option, grad=True)
        out = layer(x)
        (out * _cuda(weight, option)).sum().backward()
        outs[target] = out.detach().cpu().numpy()
        grads[target] = (x.grad.cpu().numpy(), layer.weights.grad.cpu().numpy())
    # The layer's own weights, not THETA's: they start float32, as an nn.Linear's do, so
    # at fp64 they hold THETA's angles rounded to float32.
    cudaq.set_target("cuqml-tensornet", option=option)
    theta = torch.cat([_cuda(THETA[:, :4], option),
                       layer.weights.detach().expand(len(THETA), -1)], dim=1)
    direct = torch.view_as_real(cuqml.get_state_batch(ansatz, theta)
                                .amplitudes(states)).flatten(1).cpu().numpy()
    d = max(float(np.abs(outs["cuqml-tensornet"] - direct).max()),
            float(np.abs(outs["cuqml-tensornet"] - outs["cuqml"]).max()),
            *(float(np.abs(a - b).max())
              for a, b in zip(grads["cuqml-tensornet"], grads["cuqml"])))
    shape_ok = outs["cuqml-tensornet"].shape == (len(THETA), 2 * len(states))
    named = "out=3 amplitude(s)" in repr(layer)
    return _report(f"{option}: TorchLayer, amplitudes", d < BAR[option] and shape_ok and named,
                   f"(rows, 2k) vs get_state_batch and vs the state vector's layer, inputs "
                   f"and weights' gradients too, max |d| = {d:.1e}"
                   + ("" if shape_ok else f"; shape {outs['cuqml-tensornet'].shape}")
                   + ("" if named else f"; repr {layer!r}"))


def check_amplitude_waves(option: str) -> bool:
    """An unrecorded amplitude call -- here its first, before it is recorded -- goes a wave
    at a time, as an expectation's does, and must agree with its replay bit for bit: the
    complex value whole, and the gradient. A wave that kept the real part alone would differ
    in every amplitude whose imaginary part is not zero, and these have one. The first call
    is seen by name to have launched grouped kernels, so this cannot pass on the per-step
    path alone."""
    from cuqml.core import network

    states = [[0] * 40, [1] + [0] * 39, [0] * 20 + [1] + [0] * 19]
    # Rows no other check uses, so the first call here is a first sighting.
    rows = np.random.default_rng(73).uniform(-0.5, 0.5, size=(9, 80))
    cudaq.set_target("cuqml-tensornet", option=option)
    network._RECORDINGS.clear()
    calls = []

    def call():
        x = _cuda(rows, option, grad=True)
        a = cuqml.get_state_batch(hea40, x).amplitudes(states)
        torch.view_as_real(a).sum().backward()
        calls.append((a.detach(), x.grad))

    ran = _kernels_run(call)
    for _ in range(3):
        call()
    recorded = any(key[1] == network._AMPLITUDES for key in network._RECORDINGS)
    same = all(torch.equal(a, b) for a, b in zip(calls[0], calls[-1]))
    imaginary = bool(calls[0][0].imag.abs().max() > 0)
    return _report(f"{option}: amplitude waves vs replay",
                   "grouped" in ran and recorded and same and imaginary,
                   f"9 rows x {len(states)} basis states, ran {sorted(ran)}; first call == "
                   f"replayed: values and gradient {same}"
                   + ("" if imaginary else "; no imaginary part to compare")
                   + ("" if recorded else "; never recorded"))


def check_amplitude_basis_strict(option: str) -> bool:
    """The tensor network's accessors read a basis state as the state vector's do -- one
    parser, ``'0'``/``'1'`` characters and the integers 0 and 1, of any integer or bool
    kind, every spelling the same amplitude, of a basis state whose reverse is another --
    and refuse by name what ``int`` would have read as a bit, and one string handed to
    ``amplitudes``."""
    cudaq.set_target("cuqml-tensornet", option=option)
    psi = cuqml.get_state_batch(ansatz, _cuda(THETA, option))
    want = psi.amplitude([1, 0, 1, 1])
    problems = [f"{s!r} read differently" for s in
                ("1011", [True, False, True, True], np.array([1, 0, 1, 1]),
                 torch.tensor([1, 0, 1, 1]), [np.int64(1), np.bool_(False), 1, True])
                if not torch.equal(psi.amplitude(s), want)]
    if bool(torch.isclose(psi.amplitude([1, 1, 0, 1]), want).any()):
        problems.append("1011 and its reverse are one amplitude here, so a spelling read "
                        "back to front would pass")
    for name, kind, call, names in (
            ("strings in a list", ValueError, lambda: psi.amplitude(["00", "01", "1", "1"]),
             ("is bits",)),
            ("spaces and signs", ValueError, lambda: psi.amplitude([" 1", "+0", "1", "1"]),
             ("is bits",)),
            ("floats", ValueError, lambda: psi.amplitude([0.7, 0, 1, -0.5]), ("is bits",)),
            ("infinity", ValueError, lambda: psi.amplitude([float("inf"), 0, 1, 1]),
             ("is bits",)),
            ("non-ASCII digits", ValueError, lambda: psi.amplitude("١٠١١"), ("is bits",)),
            ("one string to amplitudes", TypeError, lambda: psi.amplitudes("1011"),
             ("['1011']",))):
        problem = _refused(call, kind, "cuqml.get_state_batch", *names)
        if problem:
            problems.append(f"{name}: {problem}")
    return _report(f"{option}: amplitudes, basis states bits or refused", not problems,
                   "; ".join(problems) if problems else
                   "five spellings agree; five malformed basis states and one bare string "
                   "refused by name")


def check_amplitude_too_large(option: str) -> bool:
    """An amplitude call too large for the GPU is refused before anything is allocated, by
    name, saying what was asked -- so many basis states for so many rows -- and what would
    help: fewer of them, where one basis state for one row fits; and where not even that
    does -- the amplitude network has no light cone, so a wide, deep circuit outgrows the
    GPU however few it is asked for -- that no smaller call helps, rather than advice that
    cannot."""
    cudaq.set_target("cuqml-tensornet", option=option)
    rows, states = 2 ** 18, 2 ** 14     # a small circuit, past any GPU only at this count
    problems = []
    for name, call, names, absent in (
            ("too many", lambda: cuqml.get_state_batch(ansatz, _cuda(
                np.full((rows, 8), 0.3), option)).amplitudes([[0, 1, 1, 0]] * states),
             (f"{states} basis state(s)", f"{rows} row(s)", "fewer basis states"),
             ("no smaller call",)),
            ("too large", lambda: cuqml.get_state_batch(brickwork, _cuda(
                np.full((2, 60), 0.3), option)).amplitudes([[0] * 60, [1] * 60]),
             ("2 basis state(s)", "2 row(s)", "no smaller call helps",
              "one basis state for one row"), ("fewer basis states",))):
        problem = _refused(call, torch.cuda.OutOfMemoryError, "cuqml.get_state_batch",
                           "does not slice", *names, absent=absent)
        if problem:
            problems.append(f"{name}: {problem}")
    return _report(f"{option}: amplitudes too large to contract, refused", not problems,
                   "; ".join(problems) if problems else
                   "OutOfMemoryError before allocating, by name: fewer basis states where "
                   "one fits, and where none does, that no smaller call helps")


def check_refusal_remedies(option: str) -> bool:
    """A call too large for the GPU is refused with what would help, judged by what one row
    needs: for an observable, a smaller batch where one row fits; fewer terms at a time, or
    parameter shift, where one row fits only without the intermediates a gradient keeps;
    and where not even its largest term fits one row, a shallower circuit around the
    terms -- never a smaller batch that cannot help. Sampling and amplitudes have two ways
    to ask for less -- fewer rows or fewer shots, fewer basis states or fewer rows -- and
    name a way only where taking it alone would fit: both, either one, or both together
    where neither alone would, and for sampling a shallower circuit around the measured
    qubits where not one prefix fits. Each budget is set at a boundary, as a smaller GPU's
    would be -- and once in gigabytes and once below nothing, for the figures a refusal
    prints, which are the ones it judged by -- and the circuits too large for any GPU are
    refused at the budget as it is."""
    import cuqml._torch as surface
    from cuqml.core import memory, network

    cudaq.set_target("cuqml-tensornet", option=option)
    cuqml.observe_batch(ansatz, H, _cuda(THETA, option))
    net = surface._PROGRAMS[(ansatz, (8,), "cuda:0", DTYPE[option], "tn")].compiled
    terms, _ = surface._pauli_terms(H)
    cdtype = torch.complex128 if option == "fp64" else torch.complex64
    plans = [net._plan_terms(network._term_key(term)) for term in terms]
    # Sampling's plans for its first three draws: qubit 0, then 1 and 2 given those before.
    first = [net._plan_terms(((0, "1"),))]
    second = [net._plan_terms(((0, "P"), (1, "1")))]
    third = [net._plan_terms(((0, "P"), (1, "P"), (2, "1")))]
    need = lambda p, rows, kept=False: net._need(p, rows, cdtype, kept)
    x = lambda rows, grad=False, angle=0.3: _cuda(np.full((rows, 8), angle), option, grad=grad)
    even = np.pi / 2            # every qubit of ``ansatz`` reads 0 or 1 evenly at this angle
    draw = lambda rows, angle=even, shots=64: cuqml.sample_batch(ansatz, x(rows, angle=angle),
                                                               shots_count=shots)
    wide = _cuda(np.full((1, 60), 0.3), option)
    states = [[0, 0, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0]]
    cuqml.get_state_batch(ansatz, x(2)).amplitudes(states[:1])     # plans the amplitudes
    amplitudes = [net._plans[network._AMPLITUDES]]
    asked = lambda rows, k: cuqml.get_state_batch(ansatz, x(rows)).amplitudes(states[:k])
    share = f"{memory.HEADROOM:.0%}"
    # No recording answers in place of a refusal here: a refused call is never counted as a
    # sighting, and sampling is never recorded.
    #
    # Fixed in place, twice. The one-row refusals said "only reducing the circuit's depth
    # ... can help", which claimed more than the engine knows -- the other precision can
    # help, and so can memory another process holds -- so they say what cannot help and
    # what to reduce, and no refusal may say "only reducing" again. And sampling named
    # fewer shots, and amplitudes fewer basis states or rows, where taking that way alone
    # could not fit: each case now requires a way only where it can be followed.
    cases = (
        ("observable, one row fits", need(plans, 37) - 1,
         lambda: cuqml.observe_batch(ansatz, H, x(37)),
         ("at batch 37", f"needs about {need(plans, 37) / 1e9:.3g} GB for its largest term",
          "reduce the batch"), ("cannot help",)),
        ("observable, one row fits only without a gradient", need(plans, 1, True) - 1,
         lambda: cuqml.observe_batch(ansatz, H, x(41, grad=True)),
         ("a smaller batch cannot help", "fewer terms", "parameter shift"),
         ("reduce the batch",)),
        ("observable, not even its largest term", need(plans, 1) - 1,
         lambda: cuqml.observe_batch(ansatz, H, x(43)),
         ("reduce the circuit's depth around the terms", "a smaller batch cannot help",
          "its largest term needing about"), ("reduce the batch",)),
        ("observable, the figures", 7 * 10 ** 9,
         lambda: cuqml.observe_batch(brickwork, cudaq.spin.z(30), wide),
         (f"only 7 GB may be claimed, {share} of the 10 GB free or cached of ",), ()),
        ("observable, a budget below nothing", -1,
         lambda: cuqml.observe_batch(ansatz, H, x(67)),
         (f"only 0 GB may be claimed, {share} of the 0 GB free or cached of ",), ()),
        ("sampling, a prefix a row", need(first, 47) - 1, lambda: draw(47, 0.3, 10),
         ("drawing qubit 0", "47 distinct prefix(es)", "draw for fewer rows at a time",
          "fewer shots cannot help"), ("observable", ", or fewer", "reduce the circuit")),
        ("sampling, a prefix a row at a later qubit", need(second, 71) - 1,
         lambda: draw(71, 0.0, 10),
         ("drawing qubit 1", "71 distinct prefix(es)", "draw for fewer rows at a time",
          "fewer shots cannot help"), ("observable", ", or fewer")),
        ("sampling, either way fits", need(second, 59), lambda: draw(59),
         ("drawing qubit 1", "118 distinct prefix(es)",
          "draw for fewer rows, or fewer shots, at a time"), ("observable", "cannot help")),
        ("sampling, the rows' own prefixes do not fit", need(second, 59) - 1, lambda: draw(59),
         ("drawing qubit 1", "118 distinct prefix(es)", "draw for fewer rows at a time",
          "fewer shots cannot help"), ("observable", ", or fewer")),
        ("sampling, one row's prefixes do not fit", need(third, 4) - 1, lambda: draw(2),
         ("drawing qubit 2", "8 distinct prefix(es)", "draw fewer shots at a time",
          "fewer rows cannot help"), ("observable", "fewer rows, or")),
        ("sampling, neither way alone fits", need(second, 2) - 1, lambda: draw(2),
         ("drawing qubit 1", "4 distinct prefix(es)",
          "draw for fewer rows and fewer shots at a time", "neither alone can help"),
         ("observable", ", or fewer")),
        ("sampling, one row", need(second, 2) - 1, lambda: draw(1),
         ("drawing qubit 1", "2 distinct prefix(es)", "draw fewer shots at a time"),
         ("observable", "fewer rows")),
        ("sampling, not one prefix", need(first, 1) - 1, lambda: draw(53, 0.3, 10),
         ("reduce the circuit's depth around the measured qubits", "cannot help",
          "one prefix alone"), ("observable", "at a time", "fewer shots")),
        ("amplitudes, one row", need(amplitudes, 3) - 1, lambda: asked(1, 3),
         ("3 basis state(s)", "1 row(s)", "ask for fewer basis states at a time"),
         ("fewer rows",)),
        ("amplitudes, one basis state", need(amplitudes, 3) - 1, lambda: asked(3, 1),
         ("1 basis state(s)", "3 row(s)", "ask for fewer rows at a time"),
         ("fewer basis states",)),
        ("amplitudes, either way fits", need(amplitudes, 6) - 1, lambda: asked(2, 3),
         ("3 basis state(s)", "2 row(s)",
          "ask for fewer basis states, or fewer rows, at a time"), ("neither",)),
        ("amplitudes, fewer basis states alone fit", need(amplitudes, 3) - 1,
         lambda: asked(2, 3), ("ask for fewer basis states at a time",), ("fewer rows",)),
        ("amplitudes, fewer rows alone fit", need(amplitudes, 3) - 1, lambda: asked(3, 2),
         ("ask for fewer rows at a time",), ("fewer basis states",)),
        ("amplitudes, neither way alone fits", need(amplitudes, 2) - 1, lambda: asked(2, 2),
         ("ask for fewer basis states and fewer rows at a time", "neither alone can help"),
         (", or fewer",)))
    problems = []
    # What the sampling cases at a later qubit rest on: the draws before it fit its budget.
    if not (need(first, 71) <= need(second, 71) - 1 and need(first, 59) <= need(second, 59) - 1
            and need(first, 2) <= need(second, 2) - 1
            and max(need(first, 2), need(second, 4), need(third, 2)) <= need(third, 4) - 1):
        problems.append("an earlier qubit does not fit a later one's budget")
    budget = memory.budget
    try:
        for name, room, call, names, absent in cases:
            memory.budget = lambda room=room: room
            problem = _refused(call, torch.cuda.OutOfMemoryError, "does not slice",
                               "may be claimed", *names, absent=("only reducing", *absent))
            if problem:
                problems.append(f"{name}: {problem}")
    finally:
        memory.budget = budget
    for name, call, names, absent in (
            ("observable past any GPU",
             lambda: cuqml.observe_batch(brickwork, cudaq.spin.z(30), wide),
             ("reduce the circuit's depth around the terms", "a smaller batch cannot help"),
             ("reduce the batch",)),
            ("sampling past any GPU", lambda: cuqml.sample_batch(brickwork, wide),
             ("drawing qubit 0", "reduce the circuit's depth around the measured",
              "cannot help"), ("at a time", "fewer shots", "observable"))):
        problem = _refused(call, torch.cuda.OutOfMemoryError, "does not slice",
                           "may be claimed", *names, absent=("only reducing", *absent))
        if problem:
            problems.append(f"{name}: {problem}")
    return _report(f"{option}: refusals say what would help", not problems,
                   "; ".join(problems) if problems else
                   f"{len(cases)} stood-in budgets and 2 circuits past any GPU, each refused "
                   f"by name with the remedy that fits")


def _second_differences(value, row: np.ndarray, step: float,
                        frequency: float = 1.0) -> np.ndarray:
    """``value``'s Hessian at ``row``, ``(n, n)``, by second central differences: entry
    ``(i, j)`` from the four values ``step`` either side in ``i`` and in ``j``, which is
    entry ``(j, i)`` too.

    Divided by ``(2 sin(frequency * step) / frequency)**2``, which is ``(2 * step)**2`` as
    the step shrinks. A value of one frequency in an angle -- an expectation in a
    rotation's, at 1, or an amplitude, at 1/2 -- has a central difference of
    ``sin(frequency * step) / frequency`` times twice its derivative, so by that divisor
    the difference is the derivative itself at any step, and exact at a large one."""
    n = len(row)
    steps = np.eye(n) * step
    divisor = (2.0 * np.sin(frequency * step) / frequency) ** 2
    hessian = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            hessian[i, j] = hessian[j, i] = (
                value(row + steps[i] + steps[j]) - value(row + steps[i] - steps[j])
                - value(row - steps[i] + steps[j]) + value(row - steps[i] - steps[j])) / divisor
    return hessian


def _hessians(f, rows: np.ndarray, option: str) -> np.ndarray:
    """Each row's Hessian of ``f``, ``(rows, n, n)``, on the current target: the gradient
    kept in the graph and each of its columns differentiated again. Rows are independent,
    so a column summed over them differentiates each row's own entry."""
    x = _cuda(rows, option, grad=True)
    (g,) = torch.autograd.grad(f(x).sum(), x, create_graph=True)
    return torch.stack([torch.autograd.grad(g[:, i].sum(), x, retain_graph=True)[0]
                        for i in range(x.shape[1])], dim=1).cpu().numpy()


def check_second_derivatives(option: str) -> bool:
    """Reverse mode differentiated again -- what the gradients taken once point to when
    they refuse -- against second central differences of CUDA-Q's own values on qpp-cpu.

    Every row's Hessian of an expectation, over four calls -- run, recorded, replayed --
    and from ``torch.autograd.functional.hessian`` on one row, a batch of its own and so a
    first call; then of a loss weighting the real and imaginary parts of several
    amplitudes, against ``cudaq.get_state``'s -- read from ``get_state_batch``, and from a
    ``TorchLayer`` in its inputs, the two remedies a state's refusal names. On ``ansatz``
    every angle is one rotation's, so the differences are exact at a step of pi / 2 -- pi
    for an amplitude -- and the bar is the precision's. Under a control an angle carries
    two frequencies, so there the step is 1e-3, which truncates at ~1e-7, and the bar is no
    tighter than 1e-6. Each Hessian must have entries to compare: agreeing on zeros would
    show nothing."""
    from cuqml.core import network

    ok = True
    for kernel, rows, step, bar in (
            (ansatz, THETA[:2], np.pi / 2, BAR[option]),
            (g_controlled_rotations, GROUP_THETA[:2, :12], 1e-3, max(BAR[option], 1e-6))):
        _select(REFERENCE, None)
        ref = np.array([_second_differences(
            lambda t: cudaq.observe(kernel, H, list(t)).expectation(), row, step)
            for row in rows])
        cudaq.set_target("cuqml-tensornet", option=option)

        def f(theta, kernel=kernel):
            return cuqml.observe_batch(kernel, H, theta)

        network._RECORDINGS.clear()
        d = max(float(np.abs(_hessians(f, rows, option) - ref).max()) for _ in range(4))
        recorded = bool(network._RECORDINGS)
        one = torch.autograd.functional.hessian(f, _cuda(rows[0], option)).cpu().numpy()
        d = max(d, float(np.abs(one - ref[0]).max()))
        largest = float(np.abs(ref).max())
        ok &= _report(f"{option}: Hessian, {kernel.name}",
                      recorded and largest > 0.1 and d < bar * _scale(H),
                      f"{len(rows)} rows run, recorded, replayed, and torch's hessian on "
                      f"one: max |d| vs {REFERENCE} = {d:.1e}, largest entry {largest:.2f}"
                      + ("" if recorded else "; never recorded"))

    index = (0, 5, 10, 15, 3)
    states = [_every(4)[i] for i in index]
    weight = np.random.default_rng(19).normal(size=2 * len(states))
    rows = THETA[:2]
    _select(REFERENCE, None)

    def readout(theta) -> float:
        psi = np.array(cudaq.get_state(ansatz, list(theta)), dtype=complex)[list(index)]
        return float(np.stack([psi.real, psi.imag], axis=-1).reshape(-1) @ weight)

    ref = np.array([_second_differences(readout, row, np.pi, 0.5) for row in rows])
    cudaq.set_target("cuqml-tensornet", option=option)

    def loss(theta):
        amplitudes = cuqml.get_state_batch(ansatz, theta).amplitudes(states)
        return torch.view_as_real(amplitudes).flatten(-2) @ _cuda(weight, option)

    network._RECORDINGS.clear()
    d = max(float(np.abs(_hessians(loss, rows, option) - ref).max()) for _ in range(4))
    recorded = any(key[1] == network._AMPLITUDES for key in network._RECORDINGS)
    one = torch.autograd.functional.hessian(loss, _cuda(rows[0], option)).cpu().numpy()
    d = max(d, float(np.abs(one - ref[0]).max()))
    largest = float(np.abs(ref).max())
    ok &= _report(f"{option}: Hessian, amplitudes",
                  recorded and largest > 0.1 and d < BAR[option],
                  f"{len(states)} amplitudes' loss, {len(rows)} rows run, recorded, "
                  f"replayed, and torch's hessian on one: max |d| vs {REFERENCE} = "
                  f"{d:.1e}, largest entry {largest:.2f}"
                  + ("" if recorded else "; never recorded"))

    # The layer's weights are row 0's last four angles, set at this precision rather than
    # through ``init``, which is float32's; so its Hessian in its inputs, at row 0's first
    # four, is the first block of that row's above.
    layer = cuqml.TorchLayer(ansatz, (4,), amplitudes=states).to(device="cuda",
                                                                 dtype=DTYPE[option])
    with torch.no_grad():
        layer.weights.copy_(_cuda(rows[0, 4:], option))
    block = ref[:1, :4, :4]
    d = max(float(np.abs(_hessians(lambda x: layer(x) @ _cuda(weight, option),
                                   rows[:1, :4], option) - block).max()) for _ in range(4))
    largest = float(np.abs(block).max())
    return ok & _report(f"{option}: Hessian, TorchLayer amplitudes",
                        largest > 0.1 and d < BAR[option],
                        f"in its inputs, four calls: max |d| vs {REFERENCE} = {d:.1e}, "
                        f"largest entry {largest:.2f}")


def check_second_derivative_refusals(option: str) -> bool:
    """Parameter shift's gradient is taken once, here as on the state vector, so a second
    derivative of it is refused by name -- the call, what was asked, and reverse mode as
    what takes one -- where torch reported no gradient to differentiate and its Hessian
    helper returned zeros. ``observe_batch`` and ``TorchLayer``, three times each from no
    recording, so run, recorded and replayed: from the gradient differentiated directly,
    and from ``torch.autograd.functional.hessian``. A first derivative is left as it was,
    through the cotangent too: torch's jvp, which differentiates the gradient in its
    cotangent, is still reverse mode's gradient times the tangent -- so the refusal must
    not list the jvp among what asks too much."""
    from torch.autograd import functional

    from cuqml.core import network

    cudaq.set_target("cuqml-tensornet", option=option)

    def observed(method: str):
        return lambda theta: cuqml.observe_batch(ansatz, H, theta, diff_method=method)

    def layered(method: str):
        layer = cuqml.TorchLayer(ansatz, (4,), [H], diff_method=method,
                                 init=lambda w: w.copy_(torch.tensor(THETA[0, 4:])))
        layer = layer.to(device="cuda", dtype=DTYPE[option])
        return lambda theta: layer(theta[:4])[0]

    def direct(f):
        x = _cuda(THETA[0], option, grad=True)
        (g,) = torch.autograd.grad(f(x), x, create_graph=True)
        return torch.autograd.grad(g.sum(), x)

    ok = True
    tangent = _cuda(np.cos(np.arange(8) + 0.3), option)
    for what, made in (("cuqml.observe_batch", observed), ("cuqml.TorchLayer", layered)):
        f = made("parameter-shift")
        names = (what, "second derivative", "parameter shift", "diff_method='adjoint'")
        network._RECORDINGS.clear()
        problems = [f"{route}, call {call}: {problem}" for call in (1, 2, 3)
                    for route, asked in (
                        ("the gradient's gradient", lambda: direct(f)),
                        ("functional.hessian",
                         lambda: functional.hessian(f, _cuda(THETA[0], option))))
                    if (problem := _refused(asked, RuntimeError, *names,
                                            absent=("jvp",))) is not None]
        ok &= _report(f"{option}: {what}, parameter shift twice refused", not problems,
                      "; ".join(problems[:2]) if problems else
                      "by name, directly and from torch's hessian, three calls each")
        x = _cuda(THETA[0], option, grad=True)
        made("adjoint")(x).backward()
        want = float(x.grad @ tangent)
        d = abs(float(functional.jvp(f, _cuda(THETA[0], option), tangent)[1]) - want)
        ok &= _report(f"{option}: {what}, parameter shift's jvp",
                      abs(want) > 0.1 and d < BAR[option] * _scale(H),
                      f"through the cotangent, still taken: |d| vs reverse mode's gradient "
                      f"times the tangent, {want:.3f}, = {d:.1e}")
    return ok


def check_boundary_refusals(option: str) -> bool:
    """What the surface refuses before either engine sees it, refused here as on cuqml: a
    tensor on the CPU, which used to reach the contraction kernel and be refused in that
    kernel's name; an array where a tensor goes; a list of operators; and a kernel that
    branches on a measurement result, which capture's own cudaq.sample used to refuse in
    words about itself -- in cudaq.observe's words now where the call is an expectation
    value and cudaq.observe has words for the kernel, as a kernel that only measures is,
    and by the call's name everywhere else. It has none for a branch inside a kernel the
    kernel calls. The tensor moved to the GPU, as the refusal says to, is then checked
    against CUDA-Q."""
    _select(REFERENCE, None)
    ref = np.array([cudaq.observe(ansatz, H, list(r)).expectation() for r in THETA])
    z1 = cudaq.spin.z(1)
    said = {}
    for kernel in (branches, branches_called):
        try:
            cudaq.observe(kernel, z1, list(THETA[0, :2]))
            said[kernel.name] = None
        except RuntimeError as e:
            said[kernel.name] = " ".join(str(e).split())
    problems = []
    if said["branches"] is None:
        problems.append("cudaq.observe accepted 'branches', so there is nothing to match")
    cudaq.set_target("cuqml-tensornet", option=option)
    x = _cuda(THETA, option)
    cpu = x.cpu()
    layer = lambda k, **out: cuqml.TorchLayer(k, (1,), **out).to(device="cuda",
                                                                 dtype=DTYPE[option])
    on_cpu = ("the engine runs on the GPU", "got a cpu tensor", ".cuda()")
    sample = ("cudaq.sample", "cudaq::sample")
    cases = [
        ("a CPU tensor, observe_batch", ValueError,
         lambda: cuqml.observe_batch(ansatz, H, cpu),
         ("cuqml.observe_batch", *on_cpu), ("contract_pair",)),
        ("a CPU tensor, get_state_batch", ValueError,
         lambda: cuqml.get_state_batch(ansatz, cpu).amplitudes(["0000"]),
         ("cuqml.get_state_batch", *on_cpu), ("contract_pair",)),
        ("a CPU tensor, sample_batch", ValueError,
         lambda: cuqml.sample_batch(ansatz, cpu, shots_count=8),
         ("cuqml.sample_batch", *on_cpu), ("contract_pair",)),
        ("an array", TypeError, lambda: cuqml.observe_batch(ansatz, H, THETA),
         ("cuqml.observe_batch: argument 0 is list[float]", "got ndarray",
          "torch.as_tensor"), ()),
        ("a list of operators", TypeError,
         lambda: cuqml.observe_batch(ansatz, [H, cudaq.spin.z(0)], x),
         ("cuqml.observe_batch: hamiltonian is a list of 2 operator(s)",
          "one value per row", "once per operator"), ("openfermion",))]
    for k in (branches, branches_called):
        by_name = (f"'{k.name}' branches on a measurement", "captures one circuit",
                   "return what it measures", 'cudaq.run on the "cuqml" target',
                   "control the later gate")
        for name, given, words, call in (
                ("cuqml.observe_batch", "", said[k.name],
                 lambda k=k: cuqml.observe_batch(k, z1, x[:, :2])),
                ("cuqml.TorchLayer", " with observables", said[k.name],
                 lambda k=k: layer(k, observables=[z1])(x[:, :1])),
                ("cuqml.get_state_batch", "", None,
                 lambda k=k: cuqml.get_state_batch(k, x[:, :2])),
                ("cuqml.sample_batch", "", None,
                 lambda k=k: cuqml.sample_batch(k, x[:, :2], shots_count=8)),
                ("cuqml.TorchLayer", " with amplitudes", None,
                 lambda k=k: layer(k, amplitudes=["00"])(x[:, :1]))):
            # cudaq.observe's words where it has them for the kernel, the call's name where not.
            cases.append((f"{name}{given} on '{k.name}'",
                          *((RuntimeError, call, (words,)) if words else
                            (NotImplementedError, call, (name, *by_name))), sample))
    for name, kind, call, names, absent in cases:
        problem = _refused(call, kind, *names, absent=absent)
        if problem:
            problems.append(f"{name}: {problem}")
    d = float(np.abs(cuqml.observe_batch(ansatz, H, cpu.cuda()).cpu().numpy() - ref).max())
    if d > BAR[option] * _scale(H):
        problems.append(f"moved with .cuda(): {d:.1e} from {REFERENCE}")
    return _report(f"{option}: refused at the boundary", not problems,
                   "; ".join(problems) if problems else
                   f"a CPU tensor, an array, an operator list and a branch on a measurement, "
                   f"its own or a called kernel's, each by name; on the GPU, {REFERENCE} to "
                   f"{d:.1e}")


def check_forward_mode(option: str) -> bool:
    """Forward-mode AD, for which the target has no rule, is refused: never answered with
    no tangent, as a recorded call's replay answered it, which
    ``torch.autograd.functional.jacobian(strategy="forward-mode")`` read as zeros. Every
    call that carries a gradient through a replay -- ``observe_batch``,
    ``get_state_batch(...).amplitudes``, and ``TorchLayer`` with observables and with
    amplitudes, its weights frozen, since angles that require grad never come to that
    replay -- through every route that was silent.

    A dual in the angles: a ``torch.autograd.forward_ad`` dual tensor, with grad mode on
    and off, and that jacobian. A first call must be refused by torch, a contraction being
    an ``autograd.Function`` with no ``jvp``; a recorded one by name -- the call's,
    forward-mode AD, and reverse mode's ``.backward()`` and ``torch.autograd.grad`` in its
    place.

    A dual in the cotangent, the angles plain: the gradient of the outputs weighed by a
    dual tensor, which a backward pass's kernels and a recording's replay answered without
    its tangent. With the graph kept too, where torch refused only if a step happened to
    pair the cotangent with a tensor holding an angle; and the gradient of a gradient so
    weighed, a second pass, whose tangent came back wrong. Each must be refused by name on
    a first call and on a recorded one: the target's, forward-mode AD, the cotangent, and
    reverse mode's ``create_graph=True`` in its place.

    Every recorded call must have been recorded, so that none of this passes on the
    unrecorded path alone. Then reverse mode on that same recording, as ``check_replay``
    checks one -- every value against qpp-cpu, and the gradient of a loss weighting every
    output against the state vector's adjoint -- and once more inside an open dual level,
    where a cotangent that carries no tangent must still be taken.

    Last, the calls that carry no gradient, which refuse angles that require grad:
    ``observe_batch`` with shots, where a recorded call answered a dual without a tangent,
    and ``sample_batch``. Each must refuse a dual by its own name and reason, in the class
    every refusal above has, and take the primal its refusal names."""
    import torch.autograd.forward_ad as forward_ad

    import cuqml._torch as surface
    from cuqml.core import network

    picked = [0, 5, 10, 15, 3]
    states = [_every(4)[i] for i in picked]
    observables = [H, cudaq.spin.z(0) * cudaq.spin.x(3)]

    def layer(**out) -> cuqml.TorchLayer:
        made = cuqml.TorchLayer(forward_ansatz, (4,), **out,
                                init=lambda w: w.copy_(torch.tensor(THETA[0, 4:])))
        made.weights.requires_grad_(False)
        return made.to(device="cuda", dtype=DTYPE[option])

    with_observables, with_amplitudes = layer(observables=observables), layer(amplitudes=states)
    # The layer's own weights, not THETA's, as in check_layer_amplitudes: they start
    # float32, so at fp64 they hold THETA's angles rounded to float32.
    weights = with_observables.weights.tolist()

    def amplitudes(row) -> np.ndarray:
        psi = np.array(cudaq.get_state(forward_ansatz, list(row)), dtype=complex)[picked]
        return np.stack([psi.real, psi.imag], axis=-1).reshape(-1)

    # Each call: its name here and in its refusal, its rows, the call itself, one row of
    # it on qpp-cpu, and what its values' rounding scales with.
    cases = (
        ("observe_batch", "cuqml.observe_batch", THETA,
         lambda t: cuqml.observe_batch(forward_ansatz, H, t),
         lambda row: [cudaq.observe(forward_ansatz, H, list(row)).expectation()], _scale(H)),
        ("amplitudes", "cuqml.get_state_batch", THETA,
         lambda t: torch.view_as_real(
             cuqml.get_state_batch(forward_ansatz, t).amplitudes(states)),
         amplitudes, 1.0),
        ("TorchLayer, observables", "cuqml.TorchLayer", THETA[:, :4], with_observables,
         lambda row: [cudaq.observe(forward_ansatz, o, list(row) + weights).expectation()
                      for o in observables], sum(map(_scale, observables))),
        ("TorchLayer, amplitudes", "cuqml.get_state_batch", THETA[:, :4], with_amplitudes,
         lambda row: amplitudes(list(row) + weights), 1.0))

    def dual(f, x: torch.Tensor, grad: bool) -> torch.Tensor:
        with forward_ad.dual_level(), torch.set_grad_enabled(grad):
            return f(forward_ad.make_dual(x, torch.ones_like(x)))

    def weighed(of, x: torch.Tensor, graph: bool = False):
        """The gradient in ``x`` of ``of``'s outputs weighed by a dual tensor."""
        with forward_ad.dual_level():
            out = of(x)
            weight = forward_ad.make_dual(torch.ones_like(out), torch.ones_like(out))
            return torch.autograd.grad((out * weight).sum(), x, create_graph=graph)

    def gradient(f, x: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(f(x).sum(), x, create_graph=True)[0]

    # Each route, the call made through it, and whether its dual is in the angles.
    routes = (
        ("a dual tensor", lambda f, x: dual(f, x, True), True),
        ("a dual tensor under no_grad", lambda f, x: dual(f, x, False), True),
        ("the forward-mode jacobian", lambda f, x: torch.autograd.functional.jacobian(
            f, x, vectorize=True, strategy="forward-mode"), True),
        ("a dual cotangent", lambda f, x: weighed(f, x.clone().requires_grad_()), False),
        ("a dual cotangent, the graph kept",
         lambda f, x: weighed(f, x.clone().requires_grad_(), graph=True), False),
        ("a dual cotangent of a second pass",
         lambda f, x: weighed(lambda t: gradient(f, t), x.clone().requires_grad_()), False))
    cotangent = ("cuqml-tensornet", "forward-mode AD", "cotangent", "create_graph=True")

    ok = True
    for name, what, rows, f, exact, scale in cases:
        _select(REFERENCE, None)
        ref = np.array([exact(row) for row in rows])
        weight = _cuda(np.random.default_rng(19).normal(size=ref.shape), option)

        def reverse() -> tuple[np.ndarray, np.ndarray]:
            x = _cuda(rows, option, grad=True)
            out = f(x).reshape(ref.shape)
            (out * weight).sum().backward()
            return out.detach().cpu().numpy(), x.grad.cpu().numpy()

        cudaq.set_target("cuqml", option=option)
        adjoint = reverse()[1]
        cudaq.set_target("cuqml-tensornet", option=option)
        x = _cuda(rows, option)
        f(x)                    # builds the program whose network is read next
        net = surface._PROGRAMS[(forward_ansatz, (8,), "cuda:0", DTYPE[option], "tn")].compiled
        problems = []
        for route, run, angles in routes:
            # A first call again: nothing recorded, and no sighting of this one counted.
            network._RECORDINGS.clear()
            net._seen.clear()
            # A dual in the angles is torch's to refuse on a first call, in torch's words,
            # which a release may change: only the class is asked of it, the one the
            # refusal by name shares. (The words were pinned here, to torch 2.12's
            # "forward mode AD", and would have failed a correct engine on another's.)
            problem = _refused(lambda: run(f, x), NotImplementedError,
                               *(() if angles else cotangent))
            if problem:
                problems.append(f"{route}, first call: {problem}")
            for _ in range(2):
                f(x)
            if not network._RECORDINGS:
                problems.append(f"{route}: never recorded")
            problem = _refused(lambda: run(f, x), NotImplementedError,
                               *((what, "forward-mode AD", ".backward()",
                                  "torch.autograd.grad") if angles else cotangent))
            if problem:
                problems.append(f"{route}, recorded call: {problem}")
        values, grad = reverse()
        d = max(float(np.abs(values - ref).max()), float(np.abs(grad - adjoint).max()))
        with forward_ad.dual_level():
            values, grad = reverse()
        d = max(d, float(np.abs(values - ref).max()), float(np.abs(grad - adjoint).max()))
        refused = ("; ".join(problems) if problems else
                   f"{len(routes)} routes refused: a dual in the angles by torch on a first "
                   f"call and by name on a recorded one, a dual cotangent by name on both")
        ok &= _report(f"{option}: forward mode, {name}",
                      not problems and d < BAR[option] * scale,
                      f"{refused}; then reverse mode on that recording, and inside an open "
                      f"dual level, vs {REFERENCE} and the adjoint, max |d| = {d:.1e}")

    # The calls that carry no gradient. An estimate's exact values are a recorded call of
    # their own, so it is made dual on a first call and on a recorded one.
    x = _cuda(THETA, option)
    problems = []
    for name, f, names, recorded in (
            ("observe_batch with shots",
             lambda t: cuqml.observe_batch(forward_ansatz, H, t, shots_count=50),
             ("cuqml.observe_batch", "shots_count=50", "reverse mode"), True),
            ("sample_batch", lambda t: cuqml.sample_batch(sampled, t, shots_count=20),
             ("cuqml.sample_batch", "discrete"), False)):
        network._RECORDINGS.clear()
        net._seen.clear()
        for when in ("first call", "recorded call")[:1 + recorded]:
            problem = _refused(lambda: dual(f, x, True), NotImplementedError, *names,
                               "forward-mode AD", "unpack_dual(params).primal")
            if problem:
                problems.append(f"{name}, {when}: {problem}")
            with forward_ad.dual_level():
                made = forward_ad.make_dual(x, torch.ones_like(x))
                for _ in range(2):
                    f(forward_ad.unpack_dual(made).primal)
            if recorded and not network._RECORDINGS:
                problems.append(f"{name}: never recorded")
    return ok & _report(f"{option}: forward mode, calls with no gradient", not problems,
                        "; ".join(problems) if problems else
                        "observe_batch with shots, a first call and a recorded one, and "
                        "sample_batch: a dual refused by name, and its primal taken")


def _observed(kernel, rows) -> np.ndarray:
    """``cudaq.observe`` on the current target: all 255 Pauli expectations of each row."""
    everything = sum(PAULIS[1:], PAULIS[0])
    out = []
    for row in rows:
        result = cudaq.observe(kernel, everything, list(row))
        out.append([result.expectation(p) for p in PAULIS])
    return np.array(out)


def _sampled(kernel) -> dict:
    """``cudaq.sample`` on the current target where ``prep`` leaves |1111>: every control
    on, and one certain outcome."""
    return dict(cudaq.sample(kernel, [np.pi] + [0.0] * 7, shots_count=50).items())


#: How far apart qpp-cpu's answers for two kernels must be before it is taken to tell them
#: apart: far above any bar here, and far below what it showed between the kernels these
#: checks set side by side, 1.14 at the least.
TELLS_APART = 0.1


def check_reregistered(option: str) -> bool:
    """A custom operation registered again under its name, and a kernel written after.

    The session keeps a network for each gate list it has seen, and the two kernels' lists
    differ in nothing but the matrix CUDA-Q hands over for the operation: the same name on
    the same qubits. Each kernel holds one custom gate -- plain, under a control, on two
    qubits -- and has a line of its own, since a session that told one kind's matrices
    apart and not another's would be right on a kernel holding both. The first kernel runs
    on the target before the name is registered again, and the second after it. Each goes
    through cudaq.observe on all 255 Pauli strings; through cudaq.sample where the state is
    a basis state and each matrix leaves its own certain outcome; and through
    get_state_batch's amplitudes, which is where this target answers for a state --
    cudaq.get_state it refuses, as check_cudaq_refusals holds. Each is held to the same
    kernel on qpp-cpu, whose own two answers are first seen to differ: a reference that
    did not follow the registration could not tell right from wrong here.

    The first kernel is then run again. It has been compiled, so on qpp-cpu it keeps the
    matrix it was compiled with, and the target must do as qpp-cpu does.

    That holds for an operation in the kernel's own body. The last line's is in a kernel
    the kernel calls, and CUDA-Q finds a called kernel by its name at each call: once that
    one is written again, the same outer kernel runs the new matrix on qpp-cpu, and has to
    here. Its amplitudes are a batched call's, which keeps a program for a kernel and
    binds what the kernel captured afresh at every call, the kernels it calls among them:
    the call is made once before the name is registered again, so that it has a program
    to keep, and must follow all the same.
    """
    rows = GROUP_THETA[:, :8]
    first = _written_again(_FLIP)
    cudaq.set_target("cuqml-tensornet", option=option)
    got_first = {shape: (_observed(k, rows), _sampled(k)) for shape, k in first.items()}
    cuqml.get_state_batch(g_calls_holder, _cuda(rows, option))
    _select(REFERENCE, None)
    ref_first = {shape: (_observed(k, rows), _sampled(k)) for shape, k in first.items()}

    second = _written_again(_KEEP)
    ref_second = {shape: (_observed(k, rows), _sampled(k)) for shape, k in second.items()}
    ref_state = {shape: np.array([np.array(cudaq.get_state(k, list(row)), dtype=complex)
                                  for row in rows])
                 for shape, k in second.items()}
    ref_again = {shape: _observed(k, rows) for shape, k in first.items()}
    cudaq.set_target("cuqml-tensornet", option=option)
    got_second = {shape: (_observed(k, rows), _sampled(k)) for shape, k in second.items()}
    got_again = {shape: _observed(k, rows) for shape, k in first.items()}
    got_state = {shape: cuqml.get_state_batch(second[shape], _cuda(rows, option))
                 .amplitudes(_every(4)).cpu().numpy() for shape in ref_state}

    ok = True
    for shape in first:
        follows = float(np.abs(ref_second[shape][0] - ref_first[shape][0]).max())
        moved = float(np.abs(ref_again[shape] - ref_first[shape][0]).max())
        d = {"the first kernel": np.abs(got_first[shape][0] - ref_first[shape][0]).max(),
             "the second": np.abs(got_second[shape][0] - ref_second[shape][0]).max(),
             "the first again": np.abs(got_again[shape] - ref_again[shape]).max(),
             "amplitudes": np.abs(got_state[shape] - ref_state[shape]).max()}
        shots = (got_first[shape][1], got_second[shape][1])
        want = (ref_first[shape][1], ref_second[shape][1])
        ok &= _report(f"{option}: registered again, {shape}",
                      follows > TELLS_APART and max(d.values()) < BAR[option]
                      and want[0] != want[1] and shots == want,
                      "; ".join(f"{name} {worst:.1e}" for name, worst in d.items())
                      + f" off {REFERENCE}, whose two differ by {follows:.2f} and whose "
                        f"first, run again, by {moved:.1e}; shots {shots[0]}, then "
                        f"{shots[1]}" + ("" if shots == want else
                                         f", {REFERENCE} {want[0]}, then {want[1]}"))
    return ok


def _captured(kernel, row: list) -> list:
    """The op stream the bridge records for ``kernel``, as a batched call's capture does."""
    from cuqml import _bridge

    _bridge.capture_begin()
    try:
        cudaq.sample(kernel, row, shots_count=1)
    finally:
        captured = _bridge.capture_end()
    return captured["ops"]


def check_adjoint_custom(option: str) -> bool:
    """A custom operation beside its adjoint on the same qubits, no name registered again.

    CUDA-Q hands ``op.adj`` over under ``op``'s own name, with the adjoint matrix, so the
    two kernels' gate lists differ in that matrix alone: on one qubit, and on two. Both go
    through cudaq.observe on all 255 Pauli strings against qpp-cpu, turn about, so that
    each finds the other's network kept; and qpp-cpu's own two answers are first seen to
    differ.

    A batched call compares the gate lists of its two captures to tell a circuit that
    follows its arguments, behind the kernel's IR, which says so first. That comparison is
    held to the same: each pair's captures must be two structures, and one kernel's at
    other angles one.
    """
    import cuqml._torch as surface

    rows = GROUP_THETA[:, :8]
    ok, structures = True, []
    for kernels, width in zip(ADJOINT_PAIRS, ("one qubit", "two qubits")):
        _select(REFERENCE, None)
        refs = [_observed(kernel, rows) for kernel in kernels]
        apart = float(np.abs(refs[0] - refs[1]).max())
        cudaq.set_target("cuqml-tensornet", option=option)
        d = [float(np.abs(_observed(kernel, rows) - ref).max())
             for _ in range(2) for kernel, ref in zip(kernels, refs)]
        ok &= _report(f"{option}: an operation and its adjoint, {width}",
                      apart > TELLS_APART and max(d) < BAR[option],
                      f"turn about twice, max |d| = {max(d[0::2]):.1e} and "
                      f"{max(d[1::2]):.1e}; {REFERENCE}'s two differ by {apart:.2f}")
        captures = [surface._structure(_captured(kernel, list(row)))
                    for kernel, row in ((kernels[0], rows[0]), (kernels[1], rows[0]),
                                        (kernels[0], rows[1]))]
        structures.append(captures[0] != captures[1] and captures[0] == captures[2])
    return ok & _report(f"{option}: their captures, two structures", all(structures),
                        "the same names on the same qubits, told apart by their matrices, "
                        "on one qubit and on two; one kernel at other angles, one structure")


def check_networks_kept(option: str) -> bool:
    """How many networks the session builds, counted at ``build_network``.

    A network is kept for the gates it was built from and found again at other angles, so
    a kernel observed and sampled at several rows of angles is built once: a session that
    kept nothing would pass the two checks above, and fail here. Kernels that differ in a
    custom operation's matrix alone are a network each, each built once however their
    calls take turns; counted for an operation on one qubit and for one on two.
    """
    from cuqml import _bridge

    cudaq.set_target("cuqml-tensornet", option=option)
    cudaq.observe(ansatz, H, list(THETA[0]))    # this build's session, made the current one
    _bridge.session()._networks.clear()
    build, built = _bridge.build_network, []

    def counting(*args):
        built.append(1)
        return build(*args)

    counts = []
    _bridge.build_network = counting
    try:
        for kernels in ((ansatz,), (g_custom,), *ADJOINT_PAIRS):
            del built[:]
            for row in GROUP_THETA[:, :8]:
                for kernel in kernels:
                    cudaq.observe(kernel, H, list(row))
                    cudaq.sample(kernel, list(row), shots_count=10)
            counts.append(len(built))
    finally:
        _bridge.build_network = build
    return _report(f"{option}: networks built, by count", counts == [1, 1, 2, 2],
                   f"{counts[0]} for named gates and {counts[1]} for custom ones, each "
                   f"observed and sampled at {len(GROUP_THETA)} rows of angles; {counts[2]} "
                   f"and {counts[3]} for an operation and its adjoint, on one qubit and on "
                   f"two, taking turns")


def _held_to_reference(kernel, option: str) -> float:
    """How far a kernel sits from qpp-cpu at the worst, wherever its gates' names are read.

    On ``cuqml-tensornet`` through cudaq.observe on all 255 Pauli strings and through
    get_state_batch's amplitudes; on ``cuqml``, whose tables of names are its own, through
    cudaq.get_state and get_state_batch, amplitude for amplitude.
    """
    rows = GROUP_THETA[:, :8]
    _select(REFERENCE, None)
    ref = _observed(kernel, rows)
    ref_state = np.array([np.array(cudaq.get_state(kernel, list(row)), dtype=complex)
                          for row in rows])
    cudaq.set_target("cuqml-tensornet", option=option)
    d = [np.abs(_observed(kernel, rows) - ref).max(),
         np.abs(cuqml.get_state_batch(kernel, _cuda(rows, option)).amplitudes(_every(4))
                .cpu().numpy() - ref_state).max()]
    cudaq.set_target("cuqml", option=option)
    d += [np.abs(np.array([np.array(cudaq.get_state(kernel, list(row))) for row in rows])
                 - ref_state).max(),
          np.abs(cuqml.get_state_batch(kernel, _cuda(rows, option)).amplitudes(_every(4))
                 .cpu().numpy() - ref_state).max()]
    return float(max(d))


def own_names(option: str) -> int:
    """The process ``check_custom_names`` starts: custom operations registered under
    built-in gates' own names, which lasts the process and so is kept out of the one
    every other kernel here runs in. The answer is its last line, whatever CUDA-Q prints
    before it: how far qpp-cpu's own answers for a gate and for the operation of its name
    are apart, how far each is from qpp-cpu's on the target when the two take turns, and
    each kernel's distance from qpp-cpu wherever a name is read."""
    cudaq.register_operation("sdg", _FLIP)
    cudaq.register_operation("tdg", _FLIP)
    cudaq.register_operation("swap", np.kron(_FLIP, _KEEP))
    rows = GROUP_THETA[:, :8]
    apart, turns = [], []
    for kernels in OWN_PAIRS:
        _select(REFERENCE, None)
        refs = [_observed(kernel, rows) for kernel in kernels]
        apart.append(float(np.abs(refs[0] - refs[1]).max()))
        cudaq.set_target("cuqml-tensornet", option=option)
        turns += [float(np.abs(_observed(kernel, rows) - ref).max())
                  for _ in range(2) for kernel, ref in zip(kernels, refs)]
    kernels = [kernel for pair in OWN_PAIRS for kernel in pair] + [g_own_controlled,
                                                                    g_own_both]
    print(json.dumps({"apart": min(apart), "turns": max(turns),
                      "each": {k.name: _held_to_reference(k, option) for k in kernels}}))
    return 0


def check_custom_names(option: str) -> bool:
    """A custom operation registered under a built-in gate's name.

    In another case first. ``S``, ``X``, ``Y``, ``Rx``, ``R1`` and ``Swap`` are no gates to
    a kernel -- CUDA-Q's are ``s``, ``x``, ``y``, ``rx``, ``r1`` and ``swap`` -- so each is
    the matrix it was registered with, and none here is the gate its name folds to. One
    kernel for each table a target reads a gate's name from, against qpp-cpu on both
    targets, as ``_held_to_reference`` says.

    Then under the gate's own name, in a process of its own, as ``own_names`` says. There
    the gate and the operation go by one name: qpp-cpu's answers for the two are first
    seen to differ, and the two take turns through cudaq.observe on this target, where a
    network kept for one must not be found for the other.
    """
    ok = True
    for kernel, operation, lower in NAMED:
        try:
            d = _held_to_reference(kernel, option)
        except Exception as e:  # noqa: BLE001
            ok &= _report(f"{option}: {kernel.name}", False, f"{operation}: raised "
                          f"{type(e).__name__}: {' '.join(str(e).split())[-60:]}")
            continue
        ok &= _report(f"{option}: {kernel.name}", d < BAR[option],
                      f"{operation}, whose name in lower case is {lower}: Pauli strings "
                      f"and amplitudes on both targets vs {REFERENCE}, max |d| = {d:.1e}")

    done = subprocess.run([sys.executable, __file__, "--own-names", option],
                          capture_output=True, text=True)
    try:
        got = json.loads(done.stdout.strip().split("\n")[-1])
    except ValueError:
        said = " ".join((done.stderr or done.stdout).split())
        return ok & _report(f"{option}: under a gate's own name", False, said[-90:])
    worst = max(got["each"].values())
    ok &= _report(f"{option}: under a gate's own name", worst < BAR[option],
                  f"sdg.adj, sdg.ctrl, tdg.adj, tdg.ctrl and swap.adj, beside sdg, tdg and "
                  f"swap themselves, in a new process: {len(got['each'])} kernels on both "
                  f"targets vs {REFERENCE}, max |d| = {worst:.1e}")
    return ok & _report(f"{option}: a gate and the operation of its name",
                        got["apart"] > TELLS_APART and got["turns"] < BAR[option],
                        f"turn about twice, max |d| = {got['turns']:.1e}; {REFERENCE}'s "
                        f"two differ by {got['apart']:.2f}")


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    checks = [check_selection]
    for option in ("fp32", "fp64"):
        checks += [lambda o=option, c=c: c(o) for c in (
            check_cudaq_refusals, check_torch_refusals, check_after_refusal, check_gates,
            check_cudaq_observe, check_rows, check_gradients, check_wide, check_replay,
            check_many_terms, check_after_inference_mode, check_zero_rows, check_calls_in_turn,
            check_too_large, check_sampling, check_shift_gradients, check_shift_four_term,
            check_shift_chunked, check_contraction_kernels, check_tiled_end_to_end,
            check_grouped_launches, check_tiled_shapes, check_tiled_odd_batch,
            check_amplitudes, check_amplitude_gradients, check_amplitudes_wide,
            check_amplitude_refusals, check_amplitude_replay, check_layer_amplitudes,
            check_amplitude_waves, check_amplitude_basis_strict,
            check_amplitude_too_large, check_refusal_remedies, check_second_derivatives,
            check_second_derivative_refusals, check_boundary_refusals, check_explicit_measurements,
            check_forward_mode, check_reregistered, check_adjoint_custom, check_networks_kept,
            check_custom_names)]
    checks.append(check_state_vector_between)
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
    raise SystemExit(own_names(*sys.argv[2:]) if "--own-names" in sys.argv else main())
