"""Python side of cuqml's CUDA-Q simulation targets, ``cuqml`` and ``cuqml-tensornet``.

The C++ NVQIR backend (``csrc/nvqir_cuqml.cpp``) buffers gates and calls in here on
flush. Everything in this module is called *from C++*, so the contract is deliberately
narrow: plain Python types in, plain Python types out, one call per flush.

Two design points that are not incidental:

**The state lives here, not in C++.** It stays a ``BatchedStateVector`` on the GPU for
the whole circuit; the C++ side holds no amplitudes at all. Only measurement outcomes
and, when the user explicitly asks for it, the state itself cross the boundary. A design
that mirrored the state into C++ would copy the whole vector twice per flush. The tensor
network holds no state anywhere: its session keeps the circuit's gates, and contracts
them when an expectation is asked for.

**A flush hands over the *whole* queue.** ``cuqml``'s advantage is its fusing
compiler, so the buffered gates are compiled as one circuit and applied in one call.
A per-gate bridge would measure the bridge instead of the engine. Flush points are
chosen so that a typical circuit flushes once, at the terminal measurement, which means
the compiler sees the entire circuit.
"""

from __future__ import annotations

import marshal
import math

import torch

from cuqml.core.circuit import Circuit
from cuqml.core.gates import GATES, PARAMETRIC
from cuqml.core.network import Gate, Network
from cuqml.core.state import (
    BatchedStateVector,
    collapse_qubit as _collapse_qubit,
    reset_qubit as _reset_qubit,
)
from cuqml.cute.ops import ROTATION_CONTROLS


# CUDA-Q gate name -> (cuqml Circuit method, number of angle parameters), keyed by
# how many controls the task carries. CUDA-Q expresses CNOT as x-with-one-control, so
# the control count is what selects the kernel, not a distinct gate name.
_GATE_MAP: dict[tuple[str, int], tuple[str, int]] = {
    ("h", 0): ("h", 0),
    ("x", 0): ("x", 0),
    ("y", 0): ("y", 0),
    ("z", 0): ("z", 0),
    ("s", 0): ("s", 0),
    ("t", 0): ("t", 0),
    ("sdg", 0): ("sdg", 0),
    ("tdg", 0): ("tdg", 0),
    ("rx", 0): ("rx", 1),
    ("ry", 0): ("ry", 1),
    ("rz", 0): ("rz", 1),
    ("u3", 0): ("u3", 3),
    ("swap", 0): ("swap", 0),
    # one control
    ("x", 1): ("cnot", 0),
    ("z", 1): ("cz", 0),
    ("rx", 1): ("crx", 1),
    ("ry", 1): ("cry", 1),
    ("rz", 1): ("crz", 1),
    ("r1", 1): ("cphase", 1),
    # two controls
    ("x", 2): ("ccx", 0),
    ("z", 2): ("ccz", 0),
}

# Gates CUDA-Q emits that cuqml has no builder for, but that an existing builder
# reproduces. Each entry gives the builder and a transform on the angle list.
#
# r1(x) = diag(1, e^{ix}); rz(x) = diag(e^{-ix/2}, e^{ix/2}). They differ by the
# global factor e^{-ix/2}, which is unobservable in sampling and in expectation
# values.
#
# A *controlled* r1 never reaches this rewrite -- CUDA-Q sends it as r1-with-controls,
# which maps to CPHASE, or to a phase under more controls, and is exact -- so the
# dropped factor can never be promoted into a relative phase. `u3(0, 0, x)` is not the
# exact alternative it appears to be either: the engine executes U3 through its
# RZ-RY-RZ decomposition and drops a phase of its own. rz is simply the cheaper of two
# equivalent choices, being diagonal and single-parameter.
#
# The dropped phase is not merely tolerated: it is recorded through _GLOBAL_PHASE_FIX
# below and restored on state readout, so `cudaq.get_state()` and
# `cuqml.get_state_batch` both match another simulator amplitude-for-amplitude.
_GATE_REWRITE: dict[tuple[str, int], tuple[str, int, "object"]] = {
    ("r1", 0): ("rz", 1, lambda p: [float(p[0])]),
}

# Global phase each builder drops, as coefficients on the angles of the slots it
# allocates: the phase in radians is their dot product. It depends on the angles, so
# a batch has one phase per row, and being linear it is one matmul over the angle
# tensor -- gradient included. It is applied only when the state is read out, so it
# costs nothing per gate; sampling and expectation values are phase-invariant and need
# no correction at all.
#
# Both entries were measured against `qpp-cpu`, not derived from a convention
# document: each showed a single constant ratio across all amplitudes (spread
# ~1e-7), confirming the difference is purely global rather than a relative-phase
# error hiding behind an average.
#
#   r1(x)         -> rz(x)                 drops e^{+ix/2}
#   u3(t, p, l)   -> engine RZ-RY-RZ form  drops e^{+i(p+l)/2}
_GLOBAL_PHASE_FIX: dict[tuple[str, int], tuple[float, ...]] = {
    ("r1", 0): (0.5,),
    ("u3", 0): (0.0, 0.5, 0.5),
}


# Gates with no direct builder that expand into gates both backends already have.
# Each entry maps (controls, targets, params) to a list of ordinary gate tuples,
# spliced into the queue before compilation so the fusing compiler still sees them.
#
# Y = S X S-dagger, and S acts only on the target, so it commutes with the control
# projector and controlled-Y is exactly S(t) . CX(c,t) . S-dagger(t) -- read
# right-to-left as operators, hence sdg first in time order. The same argument gives
# CCY from CCX. Both are exact, with no global phase to track.
def _decompose_cswap(controls, targets, _params):
    """Fredkin: CSWAP(c, a, b) = CX(b, a) . CCX(c, a, b) . CX(b, a).

    Exact, and reachable now that CCX runs on both backends.
    """
    a, b = targets[0], targets[1]
    return [
        ("x", [b], [a], [], [], False),
        ("x", list(controls) + [a], [b], [], [], False),
        ("x", [b], [a], [], [], False),
    ]


# Gates that must still be expanded, because they are not a controlled 2x2 on a
# single target and so the generic multi-controlled kernel cannot express them.
_GATE_DECOMPOSE: dict[tuple[str, int], "object"] = {
    ("swap", 1): _decompose_cswap,  # CSWAP / Fredkin -- SWAP is a 4x4 on two targets
}

# CUDA-Q gate name -> cuqml GATES name, for the generic multi-controlled path.
#
# This is the *fallback* for controlled gates, not the default. Anything present in
# _GATE_MAP goes there first, because cnot/cz/ccx/ccz compile into layers the fuser
# can merge into a single pass -- routing them here instead would trade one fused
# launch for one launch per gate.
# What reaches this path is what the fusion cannot express: CY, CH, and X/Y/Z under
# three or more controls.
_MULTICTRL_GATES: dict[str, str] = {
    "x": "X", "y": "Y", "z": "Z", "h": "H",
    "s": "S", "t": "T", "sdg": "Sdg", "tdg": "Tdg",
}

# CUDA-Q parametric gate -> cuqml's name for it under controls: the same fallback for a
# gate that takes angles, each of them a slot, so that a batch gives every row its own.
# What reaches it is what _GATE_MAP has no builder for -- a rotation or a phase under two
# or more controls, and u3 under one or more -- where it comes without the matrix NVQIR
# attaches: with it, the gate is that matrix, as it is to a session's flush. Nothing is
# dropped on this path, so it has no entry in _GLOBAL_PHASE_FIX: under a control a phase
# is relative, and has to be exact in the state itself.
_MULTICTRL_ROTATIONS: dict[str, str] = {
    "rx": "RX", "ry": "RY", "rz": "RZ", "r1": "PHASE", "u3": "U3",
}


#: How far a custom matrix may sit from unitary before it is refused, per precision.
#:
#: `GateApplicationTask` carries the matrix at the plugin's own precision, so at fp32 it
#: arrives already rounded and a tighter bar would reject legitimate unitaries --
#: measured, a `numpy`-built unitary lands ~1e-7 out. At fp64 it arrives as built, ~1e-15
#: out, so the bar comes down with it.
_UNITARY_TOL = {"fp32": 1e-5, "fp64": 1e-10}


def _custom_gate(name: str, matrix: list, targets: list, precision: str) -> tuple:
    """A caller-supplied matrix as ``(matrix, ascending targets)``, or a named refusal.

    Two things happen here, both once per flush rather than per launch.

    **Unitarity.** CUDA-Q does not check it -- measured, `qpp-cpu` accepts `diag(1, 2)`
    and returns a state of norm^2 = 2.5 -- so this is a deliberate divergence from its
    error behaviour. A non-unitary "unitary" leaves the state unnormalised, which makes
    every probability and expectation downstream quietly wrong; refusing is the one thing
    worse than nothing only if you would rather have the wrong number.

    **Basis order.** CUDA-Q indexes the matrix with bit ``b`` naming ``targets[b]``, the
    order the kernel wrote them in. The dense primitive indexes by ascending qubit. When
    the two disagree the MATRIX is permuted, never the qubit list: reordering the qubits
    would change which amplitudes pair with which.
    """
    k = len(targets)
    d = 1 << k
    if len(matrix) != d * d:
        raise ValueError(
            f"cuqml target: custom operation {name!r} has a {len(matrix)}-entry matrix "
            f"for {k} target qubit(s); expected {d} x {d}.")
    m = torch.tensor(matrix, dtype=torch.complex128).reshape(d, d)

    deviation = float((m.conj().T @ m
                       - torch.eye(d, dtype=torch.complex128)).abs().max())
    tol = _UNITARY_TOL[precision]
    if deviation > tol:
        raise ValueError(
            f"cuqml target: custom operation {name!r} is not unitary -- U-dagger U "
            f"differs from the identity by {deviation:.3e}, past the {tol:.0e} "
            f"an {precision}-rounded matrix explains. Simulating it would leave the state "
            f"unnormalised and every probability and expectation taken from it wrong, "
            f"with nothing to signal it. (CUDA-Q does not check this; cuqml does.)")

    order = sorted(range(k), key=lambda b: targets[b])
    if order == list(range(k)):
        return m, list(targets)
    # old index i has bit b = the value of targets[b]; the new index puts that value at
    # the position targets[b] holds once the targets are sorted.
    pos = [order.index(b) for b in range(k)]
    fwd = [sum(((i >> b) & 1) << pos[b] for b in range(k)) for i in range(d)]
    inv = [0] * d
    for i, f in enumerate(fwd):
        inv[f] = i
    idx = torch.tensor(inv)
    return m[idx][:, idx], [targets[b] for b in order]


def _rotation_under_controls(name: str, n_controls: int) -> str | None:
    """cuqml's name for a parametric gate the multi-controlled rotation path builds, or
    None: one of ``_MULTICTRL_ROTATIONS``, under as many controls as its kernels carry."""
    if 0 < n_controls <= ROTATION_CONTROLS:
        return _MULTICTRL_ROTATIONS.get(name.lower())
    return None


def held_by_matrix(name: str, n_controls: int, matrix=()) -> bool:
    """Whether ``build_circuit`` builds this parametric gate from ``matrix``, not its
    angles.

    The matrix is the one NVQIR attaches to the gate, which holds the angles of one call.
    A gate with a builder of its own is never built from it. rx, ry, rz, r1 or u3 under
    other controls, up to as many as a rotation's kernels carry, is built from it where
    it comes with one, and from its angles where it comes without. Any other parametric
    gate -- one of those under more controls among them -- has nothing else to be built
    from: asked with no matrix, this says whether the gate is such a one. Read from the
    same tables ``build_circuit`` routes by, so the two cannot drift.
    """
    key = (name.lower(), n_controls)
    return (key not in _GATE_MAP and key not in _GATE_REWRITE
            and (bool(matrix) or _rotation_under_controls(name, n_controls) is None))


class UnsupportedGate(NotImplementedError):
    """Raised, naming the gate, when no CuTe kernel covers an operation.

    This is deliberately loud. cuqml ships no unaccelerated fallback, so an
    operation without a kernel must stop the run rather than quietly degrade it.
    """


def _require_backend_available() -> None:
    """Confirm the CuTe kernels are actually usable before a circuit runs.

    The state vector has one kernel backend, so there is nothing to *select* -- but the
    check stays:
    ``cute_available()`` is a probe, and a probe that says yes while the extension
    fails to build is exactly the failure this project keeps re-learning. Raising here
    names the problem instead of surfacing it as a missing kernel mid-circuit.
    """
    from cuqml.cute.ops import cute_available

    if not cute_available():
        raise RuntimeError(
            "cuqml target: the CuTe backend is not available. Its kernels compile at "
            "first use, which needs ninja on PATH and a CUDA installation with bin/nvcc: "
            "check the toolchain (g++, ninja, CUDA headers)."
        )


def build_circuit(gates: list, n_qubits: int,
                  precision: str) -> tuple[Circuit, list[float], list]:
    """Translate a CUDA-Q gate queue into a circuit, its angles, and its dropped phase.

    ``gates`` is a list of ``(name, controls, targets, params, matrix, custom)`` as handed
    over by the C++ side. ``matrix`` is the one NVQIR attaches to every gate, and ``custom``
    whether the gate is a custom operation, which is that matrix whatever its name is.

    Parameter slots are allocated in gate order and ``angles`` is in that same
    order, so slot ``k`` of the circuit is ``angles[k]`` -- which is what lets the torch
    path map kernel arguments onto circuit parameters by position. ``phase`` is
    ``(slot, coefficient)`` pairs: the global phase the circuit drops is
    ``sum(c * angles[k] for k, c in phase)``, and stays that function of whatever angles
    the slots are later given. Empty for a circuit that drops none.

    A rotation ``_GATE_MAP`` has no builder for is taken from the matrix NVQIR attaches
    to it, one launch whatever the gate, and has no slot: the matrix holds the angles the
    gate came with, which is all a session's flush runs it at. A batched call hands such
    a gate over without its matrix where its angles are to be given again, a row of them
    to each sample, and it is then built from them: a slot, and a launch, to an angle.
    """
    circuit = Circuit(n_qubits)
    angles: list[float] = []
    phase: list[tuple[int, float]] = []

    # Expand anything with no direct builder first, so the rest of this loop only ever
    # sees gates that map straight onto one.
    expanded: list = []
    for gate in gates:
        name, controls, targets, params, _matrix, custom = gate
        decompose = None if custom else _GATE_DECOMPOSE.get((name.lower(), len(controls)))
        if decompose is None:
            expanded.append(gate)
        else:
            expanded.extend(decompose(controls, targets, params))

    for name, controls, targets, params, matrix, custom in expanded:
        if custom:
            # cudaq.register_operation names a matrix, not a gate, so there is nothing to
            # look up -- the shape is the whole dispatch. Before any table is read: the
            # name is the caller's, and may be one a table holds.
            m, ascending = _custom_gate(name, matrix, list(targets), precision)
            circuit.custom(name, m, ascending, list(controls))
            continue
        key = (name.lower(), len(controls))

        # This gate's slots start at len(angles), whichever builder below takes it.
        fix = _GLOBAL_PHASE_FIX.get(key)
        if fix is not None:
            phase.extend(enumerate(fix, len(angles)))

        rewrite = _GATE_REWRITE.get(key)
        if rewrite is not None:
            method, n_in, transform = rewrite
            if len(params) != n_in:
                raise ValueError(
                    f"gate {name!r} expects {n_in} parameter(s), got {len(params)}"
                )
            params = transform(params)
            n_params = len(params)
        else:
            entry = _GATE_MAP.get(key)
            if entry is None:
                # Generic multi-controlled path: one kernel, any control count,
                # touching only the live amplitude pairs.
                gate = _MULTICTRL_GATES.get(name.lower())
                if gate is not None and controls and not params:
                    circuit.mcu(gate, list(controls), targets[0])
                    continue
                if matrix:
                    # A named gate with no builder of its own, from the matrix NVQIR
                    # attaches to every gate it hands over; see held_by_matrix.
                    m, ascending = _custom_gate(name, matrix, list(targets), precision)
                    circuit.custom(name, m, ascending, list(controls))
                    continue
                gate = _rotation_under_controls(name, len(controls)) if params else None
                if gate is not None:
                    # The same path for a gate that takes angles and came without its
                    # matrix: each angle a slot, as many as the builder allocates.
                    circuit.mcr(gate, list(controls), targets[0])
                    n_params = len(circuit.ops[-1].param_indices)
                    if len(params) != n_params:
                        raise ValueError(
                            f"gate {name!r} with {len(controls)} control(s) expects "
                            f"{n_params} parameter(s), got {len(params)}"
                        )
                    angles.extend(float(p) for p in params)
                    continue
                raise UnsupportedGate(
                    f"cuqml target: no CuTe kernel for gate {name!r} with "
                    f"{len(controls)} control(s). cuqml ships no unaccelerated "
                    f"fallback, so this stops the run rather than degrading it."
                )
            method, n_params = entry

        if len(params) != n_params:
            raise ValueError(
                f"gate {name!r} with {len(controls)} control(s) expects "
                f"{n_params} parameter(s), got {len(params)}"
            )

        getattr(circuit, method)(*(list(controls) + list(targets)))
        angles.extend(float(p) for p in params)

    return circuit, angles, phase


#: CUDA-Q's fixed gates -> the registry's matrix, and whether it is diagonal.
_FIXED_GATES: dict[str, tuple[str, bool]] = {
    "h": ("H", False), "x": ("X", False), "y": ("Y", False), "z": ("Z", True),
    "s": ("S", True), "t": ("T", True), "sdg": ("Sdg", True), "tdg": ("Tdg", True),
    "swap": ("SWAP", False),
}


def build_network(gates: list, n_qubits: int, precision: str) -> tuple[Network, list[float]]:
    """Translate a CUDA-Q gate queue into a tensor network, and its angles.

    The tensor network's ``build_circuit``, with the same slots: each gate's parameters in
    gate order, so one parameter map serves both. Nothing is rewritten or decomposed --
    every gate is a tensor, so each is taken as CUDA-Q defines it, under any number of
    controls.
    """
    out: list[Gate] = []
    angles: list[float] = []
    for name, controls, targets, params, matrix, custom in gates:
        key, controls, targets = name.lower(), tuple(controls), tuple(targets)
        # A named gate first, as build_circuit does: NVQIR hands every gate its matrix at
        # the angles of this one call, so only a name says what to rebuild per row. A
        # custom operation is no named gate, whatever it is called.
        if key in PARAMETRIC and not custom:
            n_params, diagonal = PARAMETRIC[key]
            if len(params) != n_params:
                raise ValueError(
                    f"gate {name!r} expects {n_params} parameter(s), got {len(params)}")
            out.append(Gate(controls, targets, diagonal, kind=key, slot=len(angles)))
        elif key in _FIXED_GATES and not params and not custom:
            registered, diagonal = _FIXED_GATES[key]
            real, imag = GATES[registered].matrix_fn()
            m = torch.complex(real, imag)
            out.append(Gate(controls, targets, diagonal,
                            base=torch.diagonal(m) if diagonal else m))
        elif matrix and not params:
            m, ascending = _custom_gate(name, matrix, list(targets), precision)
            out.append(Gate(controls, tuple(ascending), False, base=m))
        else:
            raise UnsupportedGate(
                f"cuqml-tensornet: no tensor for gate {name!r} with {len(controls)} "
                f"control(s) and {len(params)} parameter(s).")
        angles.extend(float(p) for p in params)
    return Network(n_qubits, out), angles


def structure(gates: list) -> tuple:
    """What a circuit built from a gate queue follows, its angles apart.

    Each gate's name and qubits, and what else makes it. A named gate is its name and its
    angles, which NVQIR computes the attached matrix from, so their count is held and the
    matrix is not read. A custom operation is its matrix: the name is the caller's, the
    same name carries another matrix once it is registered again, and its adjoint arrives
    under it too. Two queues that differ there are two circuits.
    """
    return tuple(
        (name, tuple(controls), tuple(targets), _bits(matrix)) if custom
        else (name, tuple(controls), tuple(targets), len(params))
        for name, controls, targets, params, matrix, custom in gates)


def _bits(matrix: list) -> bytes:
    """A matrix's entries bit for bit: marshal's version 2 writes each number's bytes.

    Not the entries as numbers. A NaN equals nothing, itself included, so a kernel holding
    one would be another circuit at every call.
    """
    return marshal.dumps(matrix, 2)


class Session:
    """One simulator instance. Owns the state vector for a whole circuit."""

    #: The simulation methods this session can run. One entry: the state vector. The
    #: tensor network shares nothing with it below this line -- not the storage, not the
    #: kernels -- so it is a session of its own, ``NetworkSession``, rather than a
    #: widening of this one.
    _METHODS = {"sv"}

    #: ``option=`` value -> state storage dtype. Anything else the target hands us is
    #: rejected by name below rather than quietly run at a precision the caller did not
    #: ask for.
    _DTYPES = {"fp32": torch.float32, "fp64": torch.float64}

    def __init__(self, method: str = "sv", precision: str = "fp32") -> None:
        # Both come from the plugin the target selected, so a mismatch here means the
        # yml offers a configuration this side has no implementation for. Naming it is
        # the whole point: the alternative is running one method under another's label.
        if method not in self._METHODS:
            raise ValueError(
                f"cuqml target: unknown simulation method {method!r}; "
                f"expected one of {sorted(self._METHODS)}"
            )
        if precision not in self._DTYPES:
            raise ValueError(
                f"cuqml target: unknown precision {precision!r}; "
                f"expected one of {sorted(self._DTYPES)}"
            )
        _require_backend_available()
        self.method = method
        self.precision = precision
        self.dtype = self._DTYPES[precision]
        self.n_qubits = 0
        self.sv: BatchedStateVector | None = None
        # Radians of global phase the builders dropped; see _GLOBAL_PHASE_FIX.
        self.global_phase = 0.0

    # -- state lifecycle ----------------------------------------------------

    def ensure_qubits(self, n_total: int) -> None:
        """Grow the state to ``n_total`` qubits, preserving existing amplitudes.

        Under NVQIR's LSB qubit ordering a newly allocated qubit is the new
        most-significant bit, so old index ``i`` keeps index ``i`` and the upper half
        of the new vector is zero. That makes growth a concatenation.
        """
        if n_total == self.n_qubits:
            return
        if n_total < self.n_qubits:
            raise ValueError(
                f"cannot shrink the state from {self.n_qubits} to {n_total} qubits"
            )

        if self.sv is None:
            self.sv = BatchedStateVector(
                n_total, 1, device="cuda", dtype=self.dtype
            )
            self.n_qubits = n_total
            return

        pad = (1 << n_total) - (1 << self.n_qubits)
        zeros = torch.zeros(1, pad, device=self.sv.real.device, dtype=self.sv.real.dtype)
        real = torch.cat([self.sv.real, zeros], dim=-1)
        imag = torch.cat([self.sv.imag, zeros.clone()], dim=-1)
        self.sv = BatchedStateVector.from_real_imag(real, imag, n_total)
        self.n_qubits = n_total

    def set_zero_state(self) -> None:
        if self.sv is None:
            return
        self.sv.real.zero_()
        self.sv.imag.zero_()
        self.sv.real[:, 0] = 1.0
        self.global_phase = 0.0

    def deallocate(self) -> None:
        self.sv = None
        self.n_qubits = 0
        self.global_phase = 0.0

    # -- gate application ---------------------------------------------------

    def flush(self, gates: list) -> None:
        """Apply a buffered gate queue as one compiled circuit."""
        if not gates:
            return
        if self.sv is None:
            raise RuntimeError("flush() called before any qubit was allocated")

        circuit, angles, phase = build_circuit(gates, self.n_qubits, self.precision)
        if phase:
            self.global_phase += sum(c * angles[k] for k, c in phase)

        compiled = circuit.compile()
        if compiled.num_params:
            angle_tensor = torch.tensor(
                [angles], device=self.sv.real.device, dtype=self.dtype
            )
        else:
            angle_tensor = None

        compiled.forward_inplace(self.sv, angle_tensor)

    # -- measurement --------------------------------------------------------

    def measure(self, qubit: int) -> int:
        """Measure one qubit in the Z basis and collapse the state.

        A session holds one row, so this is ``collapse_qubit`` at batch 1. The
        projection itself lives in ``core.state`` because ``sample_batch`` needs
        the same operation over many rows, and one definition of it is one
        chance to get the renormalisation right.
        """
        assert self.sv is not None
        return int(_collapse_qubit(self.sv, qubit, generator=_GENERATOR)[0])

    def reset_qubit(self, qubit: int) -> None:
        """Measure the qubit and return it to |0>."""
        assert self.sv is not None
        _reset_qubit(self.sv, qubit, generator=_GENERATOR)

    def expectation_z_string(self, qubits: list[int]) -> float:
        """Exact <Z...Z> over ``qubits``, with no sampling and no collapse.

        NVQIR drives ``observe`` by rotating each Pauli term into the Z basis itself
        (H for X, RX(+-pi/2) for Y), flushing, and then calling ``sample`` with
        ``shots == 0`` to mean *exact*. So all this has to supply is the Z-string
        expectation; there is no Pauli bookkeeping on this side.
        """
        assert self.sv is not None
        mask = 0
        for q in qubits:
            mask |= 1 << int(q)

        from cuqml.cute.ops import cute_expectation_pauli

        # A Z string is the general kernel's ``flip = 0`` case: nothing pairs, so it
        # degenerates to ``sum_j (-1)^popcount(j & mask) |psi_j|^2``.
        out = cute_expectation_pauli(self.sv.real, self.sv.imag, 0, [mask], [0],
                                     self.n_qubits)
        return float(out[0, 0])

    def sample(self, qubits: list[int], shots: int, want_sequential: bool = True):
        """Draw ``shots`` outcomes over ``qubits``, without collapsing the state.

        Returns ``(values, counts, per_shot)`` as contiguous int64 numpy arrays, which
        C++ reads through the buffer protocol. Nothing crosses the boundary as a Python
        object per shot: the previous version built one Python string per shot, so a
        million-shot run allocated a million strings and did the bit formatting in the
        interpreter.

        ``values``/``counts`` are the histogram over *distinct* outcomes -- normally
        far fewer than ``shots`` -- and ``per_shot`` is the raw sequence, sent only
        when CUDA-Q actually asked for sequential data (explicit-measurement mode and
        ``cudaq.run``). Each value packs the measured bits with ``qubits[0]`` most
        significant, matching the bitstring order CUDA-Q's own backends produce.
        """
        assert self.sv is not None

        # cuqml's own sampler, not torch.multinomial: multinomial caps at 2**24
        # categories, so it silently failed above 24 qubits, and it builds an internal
        # CDF that this one avoids. Passing the state (rather than probabilities) lets
        # it fuse the probability computation into the sampling kernel, which is what
        # keeps a ~4 GB intermediate from being materialised at large n.
        from cuqml.core.sampling import pack_bits, sample as sample_state

        draws = sample_state(self.sv, int(shots), generator=_GENERATOR)

        packed = pack_bits(draws, qubits)

        values, counts = torch.unique(packed, return_counts=True)
        per_shot = packed.to(torch.int64).cpu().numpy() if want_sequential else None
        return (values.to(torch.int64).cpu().numpy(),
                counts.to(torch.int64).cpu().numpy(),
                per_shot)

    # -- state access -------------------------------------------------------

    def amplitudes(self):
        """Return the full state vector as a contiguous complex numpy array.

        A numpy array, not a list: C++ reads it through the buffer protocol as one
        ``memcpy``. The previous version returned ``.cpu().tolist()``, which built one
        Python complex object per amplitude -- a million at 20 qubits, 268 million at
        28, where the PyObject overhead alone dwarfs the state itself and the C++ side
        then paid a second per-element cost unpacking them.

        The dropped global phase is restored here, on the GPU, before the transfer.
        This is the only place the correction is needed: it is what makes
        ``cudaq.get_state()`` match another simulator amplitude-for-amplitude rather
        than up to a phase. Sampling and expectation values are invariant under it and
        never pay for it.
        """
        assert self.sv is not None
        amps = self.sv.to_complex()[0]
        if self.global_phase:
            amps = amps * complex(math.cos(self.global_phase),
                                  math.sin(self.global_phase))
        # complex64 at fp32, complex128 at fp64: what the plugin reads this buffer as.
        return amps.contiguous().cpu().numpy()


class NetworkSession:
    """One tensor-network simulator instance. Holds the circuit as its gates, never a state.

    An expectation is a contraction over the gates recorded so far. The plugin reports
    ``canHandleObserve``, so NVQIR hands over the whole observable at once instead of
    rotating the circuit into each term's basis, and every term is contracted over the
    kernel's gates alone.
    """

    method = "tn"

    #: Recorded gate lists seen before, by structure: the same kernel and observable
    #: produce the same structures call after call, so their contraction plans are kept.
    #: Bounded, because a process may run many kernels.
    _NETWORKS_KEPT = 256

    def __init__(self, precision: str = "fp32") -> None:
        if precision not in Session._DTYPES:
            raise ValueError(
                f"cuqml-tensornet target: unknown precision {precision!r}; "
                f"expected one of {sorted(Session._DTYPES)}"
            )
        self.precision = precision
        self.dtype = Session._DTYPES[precision]
        self.n_qubits = 0
        self.gates: list = []
        self._networks: dict[tuple, Network] = {}

    def ensure_qubits(self, n_total: int) -> None:
        if n_total < self.n_qubits:
            raise ValueError(
                f"cannot shrink the circuit from {self.n_qubits} to {n_total} qubits")
        self.n_qubits = n_total

    def set_zero_state(self) -> None:
        self.gates = []

    def deallocate(self) -> None:
        self.gates = []
        self.n_qubits = 0

    def flush(self, gates: list) -> None:
        self.gates.extend(gates)

    def _network(self) -> tuple[Network, torch.Tensor]:
        """The recorded gates as a network, kept by structure, and their angles as a row."""
        key = (self.n_qubits, structure(self.gates))
        network = self._networks.pop(key, None)
        if network is None:
            network, _ = build_network(self.gates, self.n_qubits, self.precision)
        self._networks[key] = network
        if len(self._networks) > self._NETWORKS_KEPT:
            del self._networks[next(iter(self._networks))]
        theta = torch.tensor([[float(p) for gate in self.gates for p in gate[3]]],
                             dtype=self.dtype, device="cuda")
        return network, theta

    def observe(self, terms: list[tuple[str, list[int]]]) -> list[float]:
        """Each term's exact expectation, ``(paulis, qubits)`` -> ``<P>``, in order."""
        from cuqml.core.autograd import PauliString

        if not terms:
            return []
        network, theta = self._network()
        paulis = [PauliString(list(zip(word, qubits)), 1.0) for word, qubits in terms]
        return network.expectations(theta, paulis, "cudaq.observe")[0].tolist()

    def expectation_z_string(self, qubits: list[int]) -> float:
        """Exact ``<Z...Z>`` over ``qubits``: the bridge call NVQIR's term-by-term path makes."""
        return self.observe([("Z" * len(qubits), qubits)])[0]

    def measure(self, qubit: int) -> int:
        # NVQIR asks for this only where a measurement must collapse the state there and
        # then -- cudaq.run, a measurement the kernel goes on to use -- since cudaq.sample
        # gathers its measurements and draws them as shots, which this session does.
        raise NotImplementedError(
            f"cuqml-tensornet does not measure within a kernel yet: measuring qubit "
            f"{qubit} collapses a state, which it does not hold. cudaq.sample draws shots "
            f'without one; the state vector measures: cudaq.set_target("cuqml").')

    def reset_qubit(self, qubit: int) -> None:
        raise NotImplementedError(
            f"cuqml-tensornet does not reset a qubit yet: resetting qubit {qubit} "
            f"collapses a state, which it does not hold. The state vector does: "
            f'cudaq.set_target("cuqml").')

    def sample(self, qubits: list[int], shots: int, want_sequential: bool = True):
        """``shots`` outcomes over ``qubits``, in the form the state vector's session uses.

        Up to 63 qubits an outcome is packed into an int64, ``qubits[0]`` most significant,
        exactly as there. Past that it fits no int64, so the distinct outcomes come as rows
        of one byte per qubit, and the per-shot sequence as indices into those rows.
        """
        from cuqml.core.sampling import pack_rows

        network, theta = self._network()
        bits = network.sample(theta, qubits, int(shots), _GENERATOR, "cudaq.sample")[0]
        k = len(qubits)
        if k <= 63:
            packed = pack_rows(bits)
            values, counts = torch.unique(packed, return_counts=True)
            per_shot = packed.cpu().numpy() if want_sequential else None
            return values.cpu().numpy(), counts.cpu().numpy(), per_shot
        rows, inverse, counts = torch.unique(bits, dim=0, return_inverse=True,
                                             return_counts=True)
        return (rows.contiguous().cpu().numpy(), counts.cpu().numpy(),
                inverse.cpu().numpy() if want_sequential else None)

    def amplitudes(self):
        raise RuntimeError(
            "cuqml-tensornet holds no state vector -- its 2**n amplitudes are what a "
            "tensor network avoids -- so cudaq.get_state has none to return. For the "
            'state, use cudaq.set_target("cuqml").')


# -- module-level session the C++ side drives -------------------------------

_SESSION: Session | NetworkSession | None = None

# ------------------------------------------------------------------ seeding --
#
# Every draw cuqml makes -- a collapse, a reset, a shot, a sampled expectation -- comes
# from here. ``None`` means "use torch's default global generator", which is what makes
# ``torch.manual_seed()`` work exactly as it does today for a user who never asks CUDA-Q
# for a seed. Once ``cudaq.set_random_seed`` has been called the CUDA-Q seed is
# authoritative, which is what someone asking a CUDA-Q API for reproducibility means.
#
# A generator is device-bound: torch refuses a CPU generator on a CUDA tensor, and every
# draw here is on the GPU.
_GENERATOR: torch.Generator | None = None


def set_random_seed(seed: int) -> None:
    """Seed every draw the simulator makes. Called by the target's ``setRandomSeed``."""
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = torch.Generator(device="cuda")
    _GENERATOR.manual_seed(int(seed))


def generator() -> "torch.Generator | None":
    """The seeded generator, or ``None`` to fall through to torch's default."""
    return _GENERATOR

# ---------------------------------------------------------------- capture mode --
#
# While capturing, the bridge records instead of simulating: every entry point becomes a
# no-op returning a plausible dummy, and `flush()` appends the gate queue. Running a
# CUDA-Q kernel then costs the kernel front-end and the gate queue only -- no state
# allocation, no kernel launches, no GPU work at all.
#
# This is how the torch surface recovers a parameterised circuit from a kernel that only
# ever hands us concrete angles. See cuqml/_torch.py.
#
# `ops` is an ORDERED stream, not a flat gate list, because a collapse is not a gate: it
# is neither linear nor unitary, so it cannot be compiled into the circuit and has to be
# applied between the gates that precede and follow it. The C++ side flushes the pending
# gates before every collapse, so recording each call in arrival order is enough to
# recover that ordering.
_CAPTURE: dict | None = None

#: What an empty capture looks like, so `capture_end` and `capture_begin` cannot drift.
_EMPTY_CAPTURE = {"ops": [], "n_qubits": 0, "measured": None, "draws": 0}


def capture_begin() -> None:
    """Start recording the op stream instead of simulating."""
    global _CAPTURE
    _CAPTURE = dict(_EMPTY_CAPTURE, ops=[])


def capture_end() -> dict:
    """Stop recording and return ``{"ops": [...], "n_qubits": int, "measured": [...],
    "draws": int}``.

    ``ops`` entries are ``("gates", [...])``, ``("reset", qubit)`` or
    ``("measure", qubit)``: a measurement is handed over where it stands under
    ``cudaq.get_state``, and ``cudaq.sample`` defers it. Under ``cudaq.sample`` CUDA-Q
    draws the measured qubits, without collapsing them, before a gate that acts on one,
    and once more at the kernel's end -- over every qubit where no measurement is pending
    then. ``measured`` is the qubit list of the LAST ``sample`` call, which is CUDA-Q's
    ``__global__`` register, and ``draws`` is how many there were: under
    ``explicit_measurements`` CUDA-Q joins every one of them into a shot's key, so there
    the last alone is not the answer.
    """
    global _CAPTURE
    captured, _CAPTURE = _CAPTURE, None
    return captured if captured is not None else dict(_EMPTY_CAPTURE, ops=[])


def capturing() -> bool:
    return _CAPTURE is not None


def begin(method: str = "sv", precision: str = "fp32") -> None:
    """Make the session for this method and precision the current one.

    Every build of the plugin calls this before it uses the session, because they all
    share this module: a session another build left current is kept only if it is this
    build's own. Nothing is lost in replacing one, since no state outlives a kernel.
    """
    global _SESSION
    if _SESSION is None or (_SESSION.method, _SESSION.precision) != (method, precision):
        _SESSION = (NetworkSession(precision) if method == NetworkSession.method
                    else Session(method, precision))


def session() -> Session | NetworkSession:
    if _SESSION is None:
        raise RuntimeError(
            "cuqml target: no session; begin(method, precision) was never called"
        )
    return _SESSION


def ensure_qubits(n_total: int) -> None:
    if _CAPTURE is not None:
        _CAPTURE["n_qubits"] = max(_CAPTURE["n_qubits"], int(n_total))
        return
    session().ensure_qubits(n_total)


def flush(gates: list) -> None:
    if _CAPTURE is not None:
        _CAPTURE["ops"].append(("gates", list(gates)))
        return
    session().flush(gates)


def measure(qubit: int) -> int:
    if capturing():
        _CAPTURE["ops"].append(("measure", int(qubit)))
        return 0
    return session().measure(qubit)


def reset_qubit(qubit: int) -> None:
    if capturing():
        _CAPTURE["ops"].append(("reset", int(qubit)))
        return
    session().reset_qubit(qubit)


def sample(qubits: list, shots: int, want_sequential: bool = True):
    if capturing():
        # Overwritten rather than appended: CUDA-Q draws more than once where a gate
        # follows a measurement on its qubit, and reports the last draw as `__global__`.
        _CAPTURE["measured"] = [int(q) for q in qubits]
        _CAPTURE["draws"] += 1
        import numpy as np
        # One outcome in the encoding the plugin reads at this width: packed up to 63
        # qubits, a row of bytes past that.
        zeros = (np.zeros(1, dtype=np.int64) if len(qubits) <= 63
                 else np.zeros((1, len(qubits)), dtype=np.uint8))
        return zeros, np.full(1, int(shots), dtype=np.int64), None
    return session().sample([int(q) for q in qubits], int(shots),
                            bool(want_sequential))


def expectation_z_string(qubits: list) -> float:
    if capturing():
        return 1.0
    return session().expectation_z_string([int(q) for q in qubits])


def observe(terms: list) -> list:
    """Each Pauli term's exact expectation, for a session that answers a whole observable."""
    if capturing():
        return [1.0] * len(terms)
    return session().observe([(str(word), [int(q) for q in qubits])
                              for word, qubits in terms])


def set_zero_state() -> None:
    if capturing():
        return
    session().set_zero_state()


def deallocate() -> None:
    if capturing():
        return
    session().deallocate()


def amplitudes():
    if capturing():
        import numpy as np
        return np.ones(1, dtype=np.complex128 if session().precision == "fp64"
                       else np.complex64)
    return session().amplitudes()
