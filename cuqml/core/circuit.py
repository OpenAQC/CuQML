"""Circuit builder with fluent API and auto parameter indexing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FixedGateOp:
    gate_name: str
    qubit: int


@dataclass
class ParamGateOp:
    gate_name: str
    qubit: int
    param_indices: list[int]  # indices into the flat params tensor


@dataclass
class TwoQubitFixedGateOp:
    gate_name: str
    qubit0: int  # control
    qubit1: int  # target


@dataclass
class TwoQubitParamGateOp:
    gate_name: str
    qubit0: int
    qubit1: int
    param_indices: list[int]


@dataclass
class ThreeQubitFixedGateOp:
    gate_name: str
    qubit0: int  # control 0
    qubit1: int  # control 1
    qubit2: int  # target


@dataclass
class MultiControlledGateOp:
    """A fixed 1Q gate applied under an arbitrary set of controls.

    Generalises CNOT/CZ/CCX/CCZ and reaches what they cannot: any control count,
    per-control polarity (``control_states[i] == 0`` fires on |0>, i.e. CUDA-Q's
    ``!q``), and gates like CY/CH that have no dedicated kernel.

    This does **not** subsume genuine two-qubit gates. SWAP and friends act as a 4x4
    on two targets and are not a controlled 2x2 on one, so they keep their own path.
    """
    gate_name: str
    controls: list[int]
    control_states: list[int]
    target: int


@dataclass
class MultiControlledParamGateOp:
    """A parametric 1Q gate applied under a set of controls.

    ``MultiControlledGateOp`` for a gate that takes angles: RX, RY, RZ, PHASE --
    diag(1, e^{iθ}) -- or U3, under as many controls as a rotation's kernels carry and
    any per-control polarity, where CRX/CRY/CRZ/CPHASE take one control.
    ``param_indices`` are the gate's angles in its own order, a slot each.
    """
    gate_name: str
    controls: list[int]
    control_states: list[int]
    target: int
    param_indices: list[int]


@dataclass
class CustomGateOp:
    """A caller-supplied unitary on `k` target qubits, under an arbitrary control set.

    What ``cudaq.register_operation`` produces. The engine holds the matrix as given and
    dispatches on its *shape* alone -- nothing here knows what the gate is called or what
    it does, which is what keeps a custom operation a dispatch case rather than a new
    primitive.

    ``matrix`` is ``(2**k, 2**k)`` complex, row-major over the basis ``targets`` indexes
    with ``targets[0]`` least significant; ``targets`` is ascending, so the matrix has
    already been permuted into that order if the caller listed them otherwise.
    """
    name: str
    matrix: object                  # (2**k, 2**k) complex tensor, on the host
    controls: list[int]
    control_states: list[int]
    targets: list[int]


GateOp = (FixedGateOp | ParamGateOp | TwoQubitFixedGateOp | TwoQubitParamGateOp
          | ThreeQubitFixedGateOp | MultiControlledGateOp | MultiControlledParamGateOp
          | CustomGateOp)

#: The gates ``Circuit.mcr`` takes, and how many angles each has.
_MCR_ANGLES = {"RX": 1, "RY": 1, "RZ": 1, "PHASE": 1, "U3": 3}


class Circuit:
    """Quantum circuit builder with fluent API.

    Automatically tracks parameter indices for parametric gates.
    """

    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits
        self.ops: list[GateOp] = []
        self._param_counter = 0

    @property
    def num_params(self) -> int:
        return self._param_counter

    def _check_qubit(self, q: int):
        if not (0 <= q < self.n_qubits):
            raise ValueError(f"Qubit {q} out of range for {self.n_qubits}-qubit circuit")

    def _add_param(self, n: int = 1) -> list[int]:
        indices = list(range(self._param_counter, self._param_counter + n))
        self._param_counter += n
        return indices

    # -- Fixed single-qubit gates --

    def h(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("H", q))
        return self

    def x(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("X", q))
        return self

    def y(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("Y", q))
        return self

    def z(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("Z", q))
        return self

    def s(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("S", q))
        return self

    def t(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(FixedGateOp("T", q))
        return self

    def sdg(self, q: int) -> Circuit:
        """S-dagger gate: diag(1, -i)."""
        self._check_qubit(q)
        self.ops.append(FixedGateOp("Sdg", q))
        return self

    def tdg(self, q: int) -> Circuit:
        """T-dagger gate: diag(1, e^{-iπ/4})."""
        self._check_qubit(q)
        self.ops.append(FixedGateOp("Tdg", q))
        return self

    # -- Parametric single-qubit gates --

    def rx(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(ParamGateOp("RX", q, self._add_param()))
        return self

    def ry(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(ParamGateOp("RY", q, self._add_param()))
        return self

    def rz(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(ParamGateOp("RZ", q, self._add_param()))
        return self

    def u3(self, q: int) -> Circuit:
        self._check_qubit(q)
        self.ops.append(ParamGateOp("U3", q, self._add_param(3)))
        return self

    # -- Fixed two-qubit gates --

    def cnot(self, control: int, target: int) -> Circuit:
        self._check_qubit(control)
        self._check_qubit(target)
        self.ops.append(TwoQubitFixedGateOp("CNOT", control, target))
        return self

    def cz(self, q0: int, q1: int) -> Circuit:
        self._check_qubit(q0)
        self._check_qubit(q1)
        self.ops.append(TwoQubitFixedGateOp("CZ", q0, q1))
        return self

    def swap(self, q0: int, q1: int) -> Circuit:
        self._check_qubit(q0)
        self._check_qubit(q1)
        self.ops.append(TwoQubitFixedGateOp("SWAP", q0, q1))
        return self

    # -- Parametric two-qubit gates --

    def crx(self, control: int, target: int) -> Circuit:
        self._check_qubit(control)
        self._check_qubit(target)
        self.ops.append(TwoQubitParamGateOp("CRX", control, target, self._add_param()))
        return self

    def cry(self, control: int, target: int) -> Circuit:
        self._check_qubit(control)
        self._check_qubit(target)
        self.ops.append(TwoQubitParamGateOp("CRY", control, target, self._add_param()))
        return self

    def crz(self, control: int, target: int) -> Circuit:
        self._check_qubit(control)
        self._check_qubit(target)
        self.ops.append(TwoQubitParamGateOp("CRZ", control, target, self._add_param()))
        return self

    def cphase(self, q0: int, q1: int) -> Circuit:
        """Controlled-phase: diag(1, 1, 1, e^{iθ}) — symmetric in q0, q1."""
        self._check_qubit(q0)
        self._check_qubit(q1)
        self.ops.append(TwoQubitParamGateOp("CPHASE", q0, q1, self._add_param()))
        return self

    # -- Fixed three-qubit gates --

    def ccx(self, ctrl0: int, ctrl1: int, target: int) -> Circuit:
        """Toffoli (CCX) gate: flip target when both controls are |1⟩."""
        self._check_qubit(ctrl0)
        self._check_qubit(ctrl1)
        self._check_qubit(target)
        self.ops.append(ThreeQubitFixedGateOp("CCX", ctrl0, ctrl1, target))
        return self

    def ccz(self, q0: int, q1: int, q2: int) -> Circuit:
        """CCZ gate: negate phase of |111⟩ component."""
        self._check_qubit(q0)
        self._check_qubit(q1)
        self._check_qubit(q2)
        self.ops.append(ThreeQubitFixedGateOp("CCZ", q0, q1, q2))
        return self

    # -- Generic multi-controlled gate --

    def mcu(self, gate_name: str, controls: list[int], target: int,
            control_states: list[int] | None = None) -> Circuit:
        """Apply the fixed 1Q gate ``gate_name`` under an arbitrary control set.

        ``control_states`` gives each control's polarity (1 = fire on |1>, the
        default; 0 = fire on |0>). Prefer the dedicated builders where they exist --
        ``cnot``/``cz``/``ccx``/``ccz`` compile into layers the fuser can merge,
        which this deliberately does not.
        """
        from cuqml.core.gates import GATES

        if gate_name not in GATES:
            raise ValueError(f"unknown gate {gate_name!r}")
        if GATES[gate_name].n_qubits != 1 or GATES[gate_name].n_params != 0:
            raise ValueError(
                f"mcu() takes a fixed single-qubit gate; {gate_name!r} is not one"
            )
        self._check_qubit(target)
        for q in controls:
            self._check_qubit(q)
        if target in controls or len(set(controls)) != len(controls):
            raise ValueError(f"gate {gate_name!r}: controls {controls} and target {target} "
                             f"must be distinct qubits")

        states = [1] * len(controls) if control_states is None else list(control_states)
        if len(states) != len(controls):
            raise ValueError("control_states must have one entry per control")

        self.ops.append(
            MultiControlledGateOp(gate_name, list(controls), states, target)
        )
        return self

    def mcr(self, gate_name: str, controls: list[int], target: int,
            control_states: list[int] | None = None) -> Circuit:
        """Apply the parametric 1Q gate ``gate_name`` under a control set.

        ``mcu`` for a gate that takes angles, each a slot of its own, in the gate's own
        order, under as many controls as a rotation's kernels carry. Prefer ``cphase``
        where one control is all there is: a run of them compiles into one pass, which
        this does not.
        """
        from cuqml.cute.ops import ROTATION_CONTROLS

        if gate_name not in _MCR_ANGLES:
            raise ValueError(f"mcr() takes one of {sorted(_MCR_ANGLES)}; "
                             f"{gate_name!r} is not one")
        if len(controls) > ROTATION_CONTROLS:
            raise ValueError(f"mcr(): gate {gate_name!r} under {len(controls)} controls; "
                             f"a rotation's kernels carry at most {ROTATION_CONTROLS}")
        self._check_qubit(target)
        for q in controls:
            self._check_qubit(q)
        if target in controls or len(set(controls)) != len(controls):
            raise ValueError(f"gate {gate_name!r}: controls {controls} and target {target} "
                             f"must be distinct qubits")

        states = [1] * len(controls) if control_states is None else list(control_states)
        if len(states) != len(controls):
            raise ValueError("control_states must have one entry per control")

        self.ops.append(MultiControlledParamGateOp(
            gate_name, list(controls), states, target,
            self._add_param(_MCR_ANGLES[gate_name])))
        return self

    def custom(self, name: str, matrix, targets: list[int],
               controls: list[int] | None = None,
               control_states: list[int] | None = None) -> Circuit:
        """Apply a given unitary to ``targets``, optionally under ``controls``.

        ``targets`` must be ascending and disjoint from ``controls``; the matrix is
        row-major over the basis they index, least significant target first.
        """
        controls = list(controls or [])
        states = [1] * len(controls) if control_states is None else list(control_states)
        for q in list(targets) + controls:
            self._check_qubit(q)
        if len(set(list(targets) + controls)) != len(targets) + len(controls):
            raise ValueError(
                f"custom gate {name!r}: controls {controls} and targets {targets} must "
                f"be distinct qubits")
        if list(targets) != sorted(targets):
            raise ValueError(
                f"custom gate {name!r}: targets must be ascending, got {targets}; the "
                f"matrix is permuted into that order rather than the qubit list")
        if len(states) != len(controls):
            raise ValueError("control_states must have one entry per control")
        self.ops.append(
            CustomGateOp(name, matrix, controls, states, list(targets)))
        return self

    def compile(self) -> "CompiledCircuit":
        from cuqml.core.compiler import compile_circuit
        return compile_circuit(self)

    def __repr__(self) -> str:
        return f"Circuit(n_qubits={self.n_qubits}, ops={len(self.ops)}, params={self.num_params})"
