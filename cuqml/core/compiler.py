"""Circuit compiler: gate fusion, layer scheduling, kernel planning."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from cuqml.core.circuit import (
    Circuit,
    FixedGateOp,
    ParamGateOp,
    TwoQubitFixedGateOp,
    TwoQubitParamGateOp,
    ThreeQubitFixedGateOp,
    MultiControlledGateOp,
    MultiControlledParamGateOp,
    CustomGateOp,
)
from cuqml.core.gates import GATES
from cuqml.core.state import BatchedStateVector



# ── Backend availability: CuTe is the only backend ──
try:
    from cuqml.cute.ops import (
        cute_available,
        cute_apply_parametric_single_qubit_gate,
        cute_apply_two_qubit_gate,
        cute_apply_rzz,
        cute_apply_fused_layer,
        cute_fused_same_wire_forward,
        cute_fused_cnot_chain,
        cute_apply_fused_diagonal,
        cute_apply_fused_multi_parametric,
        cute_apply_fused_cphase,
        cute_apply_multi_controlled_gate,
        cute_apply_rotation,
        cute_apply_dense,
        cute_apply_ccx,
        cute_apply_ccz,
        cute_apply_param_two_qubit_batched,
    )
    _CUTE_AVAILABLE = cute_available()
except ImportError:
    _CUTE_AVAILABLE = False

# Parametric 2Q gates with a per-sample kernel. Anything else is refused by name in
# _apply_param_two_qubit_batched rather than given a path that does not exist.
_CUTE_PARAM_2Q = frozenset({"CRX", "CRY", "CRZ", "CPHASE"})

@dataclass
class FusedSingleQubitLayer:
    """A layer of non-conflicting single-qubit fixed gates that can be fused."""
    # qubit -> (real_2x2, imag_2x2) accumulated gate matrix
    gates: dict[int, tuple[torch.Tensor, torch.Tensor]]
    # Pre-computed buffers (populated by CompiledCircuit at compile time)
    gate_buf: torch.Tensor | None = None       # (n_qubits, 8) packed on CPU
    active_tensor: torch.Tensor | None = None   # (n_active,) int32 on CPU


@dataclass
class ParametricGateOp:
    """A parametric gate that must be applied individually."""
    gate_name: str
    qubit: int
    param_indices: list[int]


@dataclass
class TwoQubitOp:
    """A two-qubit gate.

    gate_type names the access pattern the 4x4 actually has:
      0 — Generic 4x4 matvec (64 FMAs)
      1 — Diagonal (CZ, CPhase): only |11⟩ phase (4 muls)
      2 — Permutation (SWAP): swap amplitudes (0 muls)
      3 — Controlled-U, ctrl=q1 (higher bit): 2x2 on (idx10, idx11) (8 FMAs)
      4 — Controlled-U, ctrl=q0 (lower bit): 2x2 on (idx01, idx11) (8 FMAs)
    """
    gate_name: str
    qubit0: int
    qubit1: int
    param_indices: list[int] = field(default_factory=list)
    gate_type: int = 0


@dataclass
class FusedSameWireOp:
    """N consecutive parametric gates on the same qubit, applied sequentially."""
    qubit: int
    gates: list[tuple[str, int]]  # [(gate_name, param_idx), ...]


@dataclass
class RZZOp:
    """Fused CNOT-RZ-CNOT → RZZ(gamma) diagonal two-qubit gate."""
    qubit0: int
    qubit1: int
    param_idx: int


@dataclass
class FusedDiagonalLayer:
    """Multiple RZZ gates fused into a single diagonal-phase pass.

    All diagonal gates commute, so any consecutive RZZ block can be fused
    regardless of qubit overlap.  The kernel accumulates a total phase per
    amplitude:  phase(k) = Σ_e  sign_e(k) · gamma_e / 2
    and applies exp(i·phase(k)) in one pass over the state vector.
    """
    entries: list[RZZOp]  # individual RZZ ops (for backward decomposition)
    # Pre-built tensors (populated at compile time)
    edge_qubits: torch.Tensor | None = None   # (n_edges, 2) int32
    param_indices: torch.Tensor | None = None  # (n_edges,) int64


@dataclass
class FusedCPHASELayer:
    """Multiple CPHASE gates fused into one diagonal-phase pass.

    CPHASE(α) = diag(1, 1, 1, e^{iα}) — adds phase α only when both
    qubits are |1⟩. The kernel accumulates per-amplitude phase
        phase(k) = Σ_e θ_e · (k>>q0_e & 1) · (k>>q1_e & 1)
    in one launch, regardless of how many CPHASE edges there are.
    """
    entries: list[TwoQubitParamGateOp]   # gate_name == "CPHASE"
    edge_qubits: torch.Tensor | None = None   # (n_edges, 2) int32
    param_indices: torch.Tensor | None = None  # (n_edges,) int64


@dataclass
class FusedParametricLayer:
    """Multiple 1Q parametric gates on distinct qubits in one kernel launch.

    Entries may be ParametricGateOp or FusedSameWireOp.
    The kernel iterates over active qubits (like FusedSingleQubitLayer) but
    computes gate matrices from runtime parameters.
    """
    entries: list[ParametricGateOp | FusedSameWireOp]


@dataclass
class ThreeQubitOp:
    """A three-qubit gate (CCX, CCZ)."""
    gate_name: str
    qubit0: int
    qubit1: int
    qubit2: int


@dataclass
class MultiControlledOp:
    """A fixed 1Q gate under an arbitrary control set (any count, any polarity).

    Deliberately NOT used for CNOT/CZ/CCX/CCZ, which have dedicated builders that
    compile into fusable layers -- routing those here would trade a fused pass for
    one launch per gate. This is the path for what the fusion cannot express.
    """
    gate_name: str
    controls: list[int]
    control_states: list[int]
    target: int


@dataclass
class MultiControlledRotationOp:
    """A rotation under a control set (any polarity, as many as its kernels carry), at
    one angle per sample.

    ``MultiControlledOp`` for RX, RY, RZ and PHASE. Not used for CRX/CRY/CRZ/CPHASE, which
    keep their own builders: a run of CPHASE compiles into one pass.
    """
    gate_name: str
    controls: list[int]
    control_states: list[int]
    target: int
    param_idx: int


@dataclass
class FusedCNOTLayer:
    """A layer of non-conflicting CNOT gates fused into one kernel launch."""
    gates: list[TwoQubitOp]
    ctrl_qubits: list[int] | torch.Tensor | None = None
    tgt_qubits: list[int] | torch.Tensor | None = None


KernelOp = (FusedSingleQubitLayer | ParametricGateOp | TwoQubitOp | ThreeQubitOp
            | RZZOp | FusedDiagonalLayer | FusedParametricLayer
            | FusedCNOTLayer | FusedCPHASELayer | TwoQubitParamGateOp | CustomGateOp
            | MultiControlledRotationOp)


_GT_MAP = {"RX": 0, "RY": 1, "RZ": 2}


def _gate_type(gate_name: str) -> int:
    """The fused layer's code for a single-angle rotation, or a named refusal.

    Every entry here consumes exactly one parameter slot and one kernel gate type. A gate
    that fits neither -- a multi-angle one, or one with no rotation code -- must say so:
    reading past the end of a dict gives a bare KeyError from a call site that has nothing
    to do with the gate, and indexing param_indices[0] would quietly drop the rest.
    """
    try:
        return _GT_MAP[gate_name]
    except KeyError:
        raise NotImplementedError(
            f"cuqml: {gate_name} has no single-rotation code, so it cannot go into a "
            f"fused parametric layer. Gates carrying more than one angle are lowered to "
            f"a same-wire run before they reach here."
        ) from None


def _decompose_entry(entry, qubits, types, pidxs):
    """Decompose a FusedParametricLayer entry into flat (qubit, type, pidx) lists."""
    if isinstance(entry, ParametricGateOp):
        qubits.append(entry.qubit)
        types.append(_gate_type(entry.gate_name))
        pidxs.append(entry.param_indices[0])
    elif isinstance(entry, FusedSameWireOp):
        for gate_name, param_idx in entry.gates:
            qubits.append(entry.qubit)
            types.append(_gate_type(gate_name))
            pidxs.append(param_idx)
    else:
        # Left out of the descriptor, it would be left out of the circuit.
        raise NotImplementedError(
            f"cuqml: a fused parametric layer has no kernel for {type(entry).__name__}; "
            f"its entries are ParametricGateOp and FusedSameWireOp."
        )


def _matmul_2x2(
    ar: torch.Tensor, ai: torch.Tensor,
    br: torch.Tensor, bi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex 2x2 matrix multiply: (ar+i*ai) @ (br+i*bi)."""
    cr = ar @ br - ai @ bi
    ci = ar @ bi + ai @ br
    return cr, ci


def _schedule_ops(circuit: Circuit) -> list[KernelOp]:
    """Convert circuit ops into optimized kernel operations.

    1. Fuse consecutive single-qubit fixed gates on the same qubit
    2. Group non-conflicting single-qubit fixed gates into layers
    3. Keep parametric and two-qubit gates as individual ops
    """
    ops = circuit.ops
    kernel_ops: list[KernelOp] = []

    # Accumulator for pending fixed single-qubit gates per qubit
    pending_fixed: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def flush_pending():
        """Flush accumulated fixed gates as a fused layer."""
        nonlocal pending_fixed
        if pending_fixed:
            kernel_ops.append(FusedSingleQubitLayer(dict(pending_fixed)))
            pending_fixed = {}

    for op in ops:
        if isinstance(op, FixedGateOp):
            gate_info = GATES[op.gate_name]
            gr, gi = gate_info.matrix_fn()
            if op.qubit in pending_fixed:
                # Fuse: new_gate = current_gate @ accumulated_gate
                ar, ai = pending_fixed[op.qubit]
                pending_fixed[op.qubit] = _matmul_2x2(gr, gi, ar, ai)
            else:
                pending_fixed[op.qubit] = (gr, gi)

        elif isinstance(op, ParamGateOp):
            # Parametric gates can't be fused at compile time (params are runtime)
            # But we can still batch fixed gates before this
            if op.qubit in pending_fixed:
                # Flush just this qubit's accumulated fixed gates first
                # Actually, flush entire pending since the parametric gate creates a dependency
                flush_pending()
            else:
                # Check if any pending gate conflicts — for simplicity, flush all
                flush_pending()
            if op.gate_name == "U3":
                # U3(theta, phi, lam) = RZ(phi) . RY(theta) . RZ(lam), applied lam first.
                # Lowered here rather than at run time so that nothing downstream has to
                # know about a parametric op carrying more than one slot: it then fuses
                # with its neighbours like any other rotation run, and the same
                # cute_fused_same_wire kernel collapses all three into one launch.
                theta, phi, lam = op.param_indices
                kernel_ops.append(FusedSameWireOp(
                    qubit=op.qubit,
                    gates=[("RZ", lam), ("RY", theta), ("RZ", phi)]))
            else:
                kernel_ops.append(
                    ParametricGateOp(op.gate_name, op.qubit, op.param_indices))

        elif isinstance(op, TwoQubitFixedGateOp):
            # Two-qubit gates break the single-qubit layer
            flush_pending()
            kernel_ops.append(TwoQubitOp(op.gate_name, op.qubit0, op.qubit1))

        elif isinstance(op, TwoQubitParamGateOp):
            flush_pending()
            kernel_ops.append(TwoQubitOp(op.gate_name, op.qubit0, op.qubit1, op.param_indices))

        elif isinstance(op, ThreeQubitFixedGateOp):
            flush_pending()
            kernel_ops.append(ThreeQubitOp(op.gate_name, op.qubit0, op.qubit1, op.qubit2))

        elif isinstance(op, MultiControlledGateOp):
            flush_pending()
            kernel_ops.append(MultiControlledOp(op.gate_name, op.controls,
                                                op.control_states, op.target))

        elif isinstance(op, CustomGateOp):
            # Carried through as itself: unlike the other ops it holds no compile-time
            # state a kernel op would add, so a second dataclass would only be a copy.
            flush_pending()
            kernel_ops.append(op)

        elif isinstance(op, MultiControlledParamGateOp):
            flush_pending()
            if op.gate_name == "U3":
                # U3(theta, phi, lam) = PHASE(phi) . RY(theta) . PHASE(lam), applied lam
                # first. Exactly, where the RZ-RY-RZ form above is U3 up to a phase:
                # under a control that phase is relative, so it has to be in the state.
                theta, phi, lam = op.param_indices
                run = [("PHASE", lam), ("RY", theta), ("PHASE", phi)]
            else:
                run = [(op.gate_name, op.param_indices[0])]
            kernel_ops.extend(
                MultiControlledRotationOp(gate_name, op.controls, op.control_states,
                                          op.target, param_idx)
                for gate_name, param_idx in run)

        else:
            # Passed over, it would be missing from the circuit that then runs.
            raise NotImplementedError(
                f"cuqml: the compiler has no kernel op for {type(op).__name__}; a "
                f"circuit is built from the ops cuqml.core.circuit defines."
            )

    flush_pending()
    return kernel_ops


def _peephole_fuse_same_wire(ops: list[KernelOp]) -> list[KernelOp]:
    """Fuse maximal runs of consecutive ParametricGateOp on the same qubit."""
    result: list[KernelOp] = []
    i = 0
    while i < len(ops):
        if isinstance(ops[i], ParametricGateOp) and len(ops[i].param_indices) == 1:
            qubit = ops[i].qubit
            run = [(ops[i].gate_name, ops[i].param_indices[0])]
            j = i + 1
            while (j < len(ops) and isinstance(ops[j], ParametricGateOp)
                   and ops[j].qubit == qubit and len(ops[j].param_indices) == 1):
                run.append((ops[j].gate_name, ops[j].param_indices[0]))
                j += 1
            if len(run) >= 2:
                result.append(FusedSameWireOp(qubit=qubit, gates=run))
            else:
                result.append(ops[i])
            i = j
        else:
            result.append(ops[i])
            i += 1
    return result


def _peephole_fuse_cnot_rz_cnot(ops: list[KernelOp]) -> list[KernelOp]:
    """Detect CNOT(i,j)-RZ(j)-CNOT(i,j) and fuse into RZZ(i,j).

    This pattern implements exp(-i*gamma/2 * Z_i Z_j) and is common
    wherever a circuit encodes a ZZ interaction. The fused RZZ is diagonal, so it
    costs one pass rather than three.
    """
    result: list[KernelOp] = []
    i = 0
    while i < len(ops):
        if (
            i + 2 < len(ops)
            and isinstance(ops[i], TwoQubitOp)
            and isinstance(ops[i + 1], ParametricGateOp)
            and isinstance(ops[i + 2], TwoQubitOp)
            and ops[i].gate_name == "CNOT"
            and ops[i + 1].gate_name == "RZ"
            and ops[i + 2].gate_name == "CNOT"
            and not ops[i].param_indices
            and not ops[i + 2].param_indices
            # Same CNOT pair: same control and target
            and ops[i].qubit0 == ops[i + 2].qubit0
            and ops[i].qubit1 == ops[i + 2].qubit1
            # RZ is on the target qubit
            and ops[i + 1].qubit == ops[i].qubit1
        ):
            result.append(RZZOp(
                qubit0=ops[i].qubit0,
                qubit1=ops[i].qubit1,
                param_idx=ops[i + 1].param_indices[0],
            ))
            i += 3
        else:
            result.append(ops[i])
            i += 1
    return result


def _fuse_diagonal_layer(ops: list[KernelOp]) -> list[KernelOp]:
    """Fuse consecutive RZZOp runs into a single FusedDiagonalLayer.

    All diagonal gates commute, so any maximal run of RZZOps can be merged
    into one pass over the state vector.  Runs of length 1 are kept as plain
    RZZOp (no overhead from the extra indirection).
    """
    result: list[KernelOp] = []
    i = 0
    while i < len(ops):
        if isinstance(ops[i], RZZOp):
            # Collect maximal run
            run: list[RZZOp] = []
            while i < len(ops) and isinstance(ops[i], RZZOp):
                run.append(ops[i])
                i += 1
            if len(run) == 1:
                result.append(run[0])
            else:
                result.append(FusedDiagonalLayer(entries=run))
        else:
            result.append(ops[i])
            i += 1
    return result


def _fuse_cphase_layer(ops: list[KernelOp]) -> list[KernelOp]:
    """Fuse consecutive CPHASE runs into a single FusedCPHASELayer.

    CPHASEs all commute (diagonal). A run of N CPHASEs becomes one launch
    that accumulates Σ θ_e · (k>>q0_e & 1)(k>>q1_e & 1) per amplitude.
    """
    def _is_cphase(o):
        return (isinstance(o, TwoQubitOp) and o.gate_name == "CPHASE"
                and o.param_indices)

    result: list[KernelOp] = []
    i = 0
    while i < len(ops):
        if _is_cphase(ops[i]):
            run: list[TwoQubitOp] = []
            while i < len(ops) and _is_cphase(ops[i]):
                run.append(ops[i])
                i += 1
            # Always wrap in FusedCPHASELayer — even singletons.  The diagonal
            # kernel accepts device tensors and is CUDA-graph-safe, whereas the
            # generic ``_apply_param_two_qubit_batched`` path hits ``.tolist()``
            # inside ``apply_two_qubit_gate`` during capture (apply_gate.py:584).
            eq = torch.tensor(
                [[op.qubit0, op.qubit1] for op in run],
                dtype=torch.int32, device="cuda",
            )
            pi = torch.tensor(
                [op.param_indices[0] for op in run],
                dtype=torch.int64, device="cuda",
            )
            result.append(FusedCPHASELayer(entries=run, edge_qubits=eq, param_indices=pi))
        else:
            result.append(ops[i])
            i += 1
    return result


def _fuse_parametric_layer(ops: list[KernelOp]) -> list[KernelOp]:
    """Fuse consecutive 1Q parametric ops on distinct qubits into one launch.

    Merges maximal runs of ParametricGateOp / FusedSameWireOp where each
    qubit appears at most once.  This is the parametric analogue of
    FusedSingleQubitLayer.  Runs of length 1 are left as-is.
    """
    result: list[KernelOp] = []
    i = 0
    while i < len(ops):
        op = ops[i]
        if isinstance(op, (ParametricGateOp, FusedSameWireOp)):
            run = []
            qubits_used: set[int] = set()
            while i < len(ops):
                o = ops[i]
                if (isinstance(o, (ParametricGateOp, FusedSameWireOp))
                        and o.qubit not in qubits_used):
                    run.append(o)
                    qubits_used.add(o.qubit)
                    i += 1
                else:
                    break
            if len(run) == 1:
                result.append(run[0])
            else:
                result.append(FusedParametricLayer(entries=run))
        else:
            result.append(ops[i])
            i += 1
    return result


#: How many gates the fused same-wire kernel carries: its template instantiation set.
_SAME_WIRE_GATES = 32


def _split_same_wire(ops: list[KernelOp]) -> list[KernelOp]:
    """Cut a same-wire run left standing alone into runs the fused kernel carries.

    Run after the layer pass. A run beside rotations on other wires has gone into a
    layer by then, whose kernel takes a run of any length, and stays as it is. A run
    with no such neighbour goes to the same-wire kernel, which carries
    ``_SAME_WIRE_GATES``: it is cut into that many at a time, a last gate left over
    being the plain rotation it is.
    """
    result: list[KernelOp] = []
    for op in ops:
        if isinstance(op, FusedSameWireOp) and len(op.gates) > _SAME_WIRE_GATES:
            for at in range(0, len(op.gates), _SAME_WIRE_GATES):
                run = op.gates[at:at + _SAME_WIRE_GATES]
                result.append(FusedSameWireOp(qubit=op.qubit, gates=run) if len(run) > 1
                              else ParametricGateOp(run[0][0], op.qubit, [run[0][1]]))
        else:
            result.append(op)
    return result


def _fuse_cnot_layer(ops):
    """Fuse consecutive CNOT TwoQubitOps into FusedCNOTLayer sub-layers.

    Even a single CNOT is wrapped into a 1-gate ``FusedCNOTLayer`` so that
    it dispatches to the swap-style controlled-X kernel
    (``apply_fused_cnot_layer``) rather than the generic 4x4 matvec kernel
    (``apply_two_qubit_gate`` with ``gate_type=0``).  The fused-CNOT kernel
    does 4 loads + 4 stores with 0 FMAs and a masked swap, vs the generic
    kernel's 8 loads + 8 stores + 64 FMAs — a ~50x speed-up at n=24 bs=32
    where the generic kernel is the dominant cost for a chain of CNOTs.
    """
    result = []
    i = 0
    while i < len(ops):
        if (isinstance(ops[i], TwoQubitOp)
                and ops[i].gate_name == "CNOT"
                and not ops[i].param_indices):
            run = []
            while (i < len(ops)
                   and isinstance(ops[i], TwoQubitOp)
                   and ops[i].gate_name == "CNOT"
                   and not ops[i].param_indices):
                run.append(ops[i])
                i += 1
            if len(run) == 1:
                result.append(FusedCNOTLayer(gates=run))
            else:
                sublayers = []
                # Track the earliest sublayer a gate can land in without
                # violating sequential order. A gate may only be moved
                # EARLIER than its original position if no intervening
                # gate depends on its qubits. Once a conflict is seen at
                # sublayer k, later gates on those qubits must go into
                # sublayer > k. Walk sublayers in reverse to find the
                # latest conflict, then place in the next sublayer after it.
                for gate in run:
                    qubits_used = {gate.qubit0, gate.qubit1}
                    last_conflict = -1
                    for idx in range(len(sublayers) - 1, -1, -1):
                        sl_qubits = set()
                        for g in sublayers[idx]:
                            sl_qubits.add(g.qubit0)
                            sl_qubits.add(g.qubit1)
                        if sl_qubits & qubits_used:
                            last_conflict = idx
                            break
                    target_idx = last_conflict + 1
                    if target_idx < len(sublayers):
                        sublayers[target_idx].append(gate)
                    else:
                        sublayers.append([gate])
                for sl in sublayers:
                    result.append(FusedCNOTLayer(gates=sl))
        else:
            result.append(ops[i])
            i += 1
    return result


class CompiledCircuit:
    """Compiled circuit ready for execution."""

    def __init__(self, n_qubits: int, num_params: int, kernel_ops: list[KernelOp]):
        self.n_qubits = n_qubits
        self.num_params = num_params
        self.kernel_ops = kernel_ops
        self._precompute_fused_bufs()
        self._precompute_two_qubit_bufs()

    def _precompute_two_qubit_bufs(self):
        """Pre-compute gate matrix scalars for fixed 2Q gates at compile time.

        Avoids calling matrix_fn() + .tolist() during CUDA graph capture.
        """
        for op in self.kernel_ops:
            if isinstance(op, TwoQubitOp) and not op.param_indices:
                if hasattr(op, '_cached_grf') and op._cached_grf is not None:
                    continue  # already cached
                gate_info = GATES[op.gate_name]
                gr, gi = gate_info.matrix_fn()
                if op.qubit0 < op.qubit1:
                    perm = [0, 2, 1, 3]
                    gr = gr[perm][:, perm]
                    gi = gi[perm][:, perm]
                op._cached_grf = gr.flatten().tolist()
                op._cached_gif = gi.flatten().tolist()

    def _precompute_fused_bufs(self):
        """Pre-compute gate buffers for fused layers at compile time."""
        for op in self.kernel_ops:
            if isinstance(op, FusedSingleQubitLayer):
                active_qubits = sorted(op.gates.keys())
                gate_buf = torch.zeros(self.n_qubits, 8, dtype=torch.float64)
                for q in range(self.n_qubits):
                    gate_buf[q, 0] = 1.0  # identity g00_r
                    gate_buf[q, 6] = 1.0  # identity g11_r
                for q in active_qubits:
                    gr, gi = op.gates[q]
                    gate_buf[q, 0] = gr[0, 0]
                    gate_buf[q, 1] = gi[0, 0]
                    gate_buf[q, 2] = gr[0, 1]
                    gate_buf[q, 3] = gi[0, 1]
                    gate_buf[q, 4] = gr[1, 0]
                    gate_buf[q, 5] = gi[1, 0]
                    gate_buf[q, 6] = gr[1, 1]
                    gate_buf[q, 7] = gi[1, 1]
                op.gate_buf = gate_buf
                op.active_tensor = torch.tensor(active_qubits, dtype=torch.int32)



            elif isinstance(op, FusedCNOTLayer):
                op.ctrl_qubits = [g.qubit0 for g in op.gates]
                op.tgt_qubits = [g.qubit1 for g in op.gates]


            elif isinstance(op, FusedDiagonalLayer):
                n_edges = len(op.entries)
                eq = torch.zeros(n_edges, 2, dtype=torch.int32)
                pi = torch.zeros(n_edges, dtype=torch.long)
                for idx, e in enumerate(op.entries):
                    eq[idx, 0] = e.qubit0
                    eq[idx, 1] = e.qubit1
                    pi[idx] = e.param_idx
                op.edge_qubits = eq
                op.param_indices = pi

    def _detect_initial_h_layer(self) -> bool:
        """Check if the first kernel op is H on all qubits.

        When the circuit starts with H on every qubit,
        we can initialise the statevector directly as the uniform superposition
        1/sqrt(2^n) and skip the first fused layer entirely.
        """
        if not self.kernel_ops:
            return False
        first = self.kernel_ops[0]
        if not isinstance(first, FusedSingleQubitLayer):
            return False
        if set(first.gates.keys()) != set(range(self.n_qubits)):
            return False
        # Each gate must be the Hadamard matrix (within tolerance)
        import math
        h_val = 1.0 / math.sqrt(2.0)
        for q in range(self.n_qubits):
            gr, gi = first.gates[q]
            # H = 1/sqrt(2) * [[1, 1], [1, -1]]
            if not (
                abs(gr[0, 0].item() - h_val) < 1e-6
                and abs(gr[0, 1].item() - h_val) < 1e-6
                and abs(gr[1, 0].item() - h_val) < 1e-6
                and abs(gr[1, 1].item() + h_val) < 1e-6
                and abs(gi[0, 0].item()) < 1e-6
                and abs(gi[0, 1].item()) < 1e-6
                and abs(gi[1, 0].item()) < 1e-6
                and abs(gi[1, 1].item()) < 1e-6
            ):
                return False
        return True

    def forward(
        self,
        params: torch.Tensor | None = None,
        batch_size: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> BatchedStateVector:
        """Execute the compiled circuit.

        Args:
            params: (batch, num_params) CUDA tensor, or None if no parametric gates
            batch_size: required if params is None, otherwise inferred
            dtype: State vector storage dtype: ``torch.float32`` (option fp32) or
                ``torch.float64`` (fp64). ``None`` resolves to float32.

        Returns:
            BatchedStateVector with the final state
        """
        if params is not None:
            batch_size = params.shape[0]
            assert params.shape[1] == self.num_params, (
                f"Expected {self.num_params} params, got {params.shape[1]}"
            )
        else:
            assert batch_size is not None, "batch_size required when no params"
            assert self.num_params == 0, "params required for parametric circuit"

        device = params.device if params is not None else "cuda"

        # Resolve dtype now so memory estimation matches allocation
        if dtype is None:
            from cuqml.core.state import DTYPE
            dtype = DTYPE

        # --- Memory-efficient batch chunking ---
        # When total statevector memory exceeds ~75% of free GPU memory,
        # split into chunks processed sequentially and concatenate.
        dim = 1 << self.n_qubits
        elem_bytes = dtype.itemsize
        sv_bytes = batch_size * dim * elem_bytes * 2  # real + imag
        try:
            free_mem, _ = torch.cuda.mem_get_info(device)
        except Exception as e:
            # The kernels are CUDA's: a device whose memory cannot be read is one the
            # circuit cannot run on, not one to run on unchunked.
            raise RuntimeError(
                f"cuqml: a compiled circuit runs on the GPU, and the free memory of "
                f"device {device} could not be read: {e}"
            ) from e
        # Use 75% of free memory as threshold (leave room for kernel scratch)
        mem_budget = int(free_mem * 0.75)

        if sv_bytes > mem_budget and batch_size > 1:
            # Determine chunk size that fits in memory
            bytes_per_sample = dim * elem_bytes * 2
            chunk_size = max(1, mem_budget // bytes_per_sample)
            reals, imags = [], []
            for start in range(0, batch_size, chunk_size):
                end = min(start + chunk_size, batch_size)
                p_chunk = params[start:end] if params is not None else None
                sv_chunk = self._forward_single(
                    p_chunk, end - start, device, dtype,
                )
                reals.append(sv_chunk.real)
                imags.append(sv_chunk.imag)
            return BatchedStateVector.from_real_imag(
                torch.cat(reals, dim=0), torch.cat(imags, dim=0), self.n_qubits,
            )

        return self._forward_single(params, batch_size, device, dtype)

    def _forward_single(
        self,
        params: torch.Tensor | None,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype | None,
    ) -> BatchedStateVector:
        """Execute the circuit on a single batch (no chunking)."""
        skip_first = self._detect_initial_h_layer()
        if skip_first:
            sv = BatchedStateVector.uniform_superposition(
                self.n_qubits, batch_size, device=device, dtype=dtype,
            )
        else:
            sv = BatchedStateVector(self.n_qubits, batch_size, device=device, dtype=dtype)

        ops = self.kernel_ops[1:] if skip_first else self.kernel_ops
        for op in ops:
            self._apply_single_op(sv, op, params)
        return sv

    def forward_inplace(self, sv: BatchedStateVector, params: torch.Tensor | None = None):
        """Execute circuit on an existing state vector (in-place)."""
        for op in self.kernel_ops:
            self._apply_single_op(sv, op, params)

    def _apply_single_op(self, sv: BatchedStateVector, op: KernelOp, params: torch.Tensor | None = None):
        """Apply a single kernel op."""
        if isinstance(op, FusedCNOTLayer):
            self._apply_fused_cnot_layer(sv, op)
        elif isinstance(op, FusedSingleQubitLayer):
            self._apply_fused_layer(sv, op)
        elif isinstance(op, FusedDiagonalLayer):
            self._apply_fused_diagonal(sv, op, params)
        elif isinstance(op, FusedCPHASELayer):
            self._apply_fused_cphase(sv, op, params)
        elif isinstance(op, FusedParametricLayer):
            self._apply_fused_parametric_layer(sv, op, params)
        elif isinstance(op, RZZOp):
            self._apply_rzz(sv, op, params)
        elif isinstance(op, FusedSameWireOp):
            self._apply_fused_same_wire(sv, op, params)
        elif isinstance(op, ParametricGateOp):
            self._apply_parametric(sv, op, params)
        elif isinstance(op, TwoQubitOp):
            self._apply_two_qubit(sv, op, params)
        elif isinstance(op, ThreeQubitOp):
            self._apply_three_qubit(sv, op)
        elif isinstance(op, MultiControlledOp):
            self._apply_multi_controlled(sv, op)
        elif isinstance(op, CustomGateOp):
            self._apply_custom(sv, op)
        elif isinstance(op, MultiControlledRotationOp):
            self._apply_multi_controlled_rotation(sv, op, params)
        else:
            # Passed over, the state would be that of a circuit without the op -- in the
            # forward, in every shifted evaluation, and in the states the reverse sweep
            # replays.
            raise NotImplementedError(
                f"cuqml: the forward has no kernel for {type(op).__name__}, so it "
                f"cannot run a circuit that holds one."
            )

    def _apply_fused_layer(self, sv: BatchedStateVector, layer: FusedSingleQubitLayer):
        if not layer.gates:
            return
        active_qubits = sorted(layer.gates.keys())
        if layer.gate_buf.device != sv.device:
            layer.gate_buf = layer.gate_buf.to(sv.device)
            layer.active_tensor = layer.active_tensor.to(sv.device)
        cute_apply_fused_layer(sv.real, sv.imag, layer.gate_buf, active_qubits,
                               self.n_qubits, active_tensor=layer.active_tensor)

    def _apply_fused_cnot_layer(self, sv, layer):
        # Hoist to persistent host int32 tensors: rebuilding the descriptors from
        # Python lists on every call dominates the launch below n=20, and the chain
        # reads them on the host, so keeping them there costs no copy at all.
        ctrls, tgts = layer.ctrl_qubits, layer.tgt_qubits
        if not isinstance(ctrls, torch.Tensor):
            if getattr(layer, '_ctrl_host', None) is None:
                layer._ctrl_host = torch.tensor(ctrls, dtype=torch.int32)
                layer._tgt_host = torch.tensor(tgts, dtype=torch.int32)
            ctrls, tgts = layer._ctrl_host, layer._tgt_host
        cute_fused_cnot_chain(sv.real, sv.imag, ctrls, tgts, self.n_qubits)

    def _apply_fused_diagonal(self, sv: BatchedStateVector, layer: FusedDiagonalLayer,
                              params: torch.Tensor | None):
        """Apply all RZZ gates in a single diagonal-phase pass."""
        assert params is not None
        if layer.edge_qubits.device != sv.device:
            layer.edge_qubits = layer.edge_qubits.to(sv.device)
            layer.param_indices = layer.param_indices.to(sv.device)
        cute_apply_fused_diagonal(sv.real, sv.imag, params,
                                  layer.edge_qubits, layer.param_indices,
                                  self.n_qubits)

    def _apply_fused_cphase(self, sv: BatchedStateVector, layer: FusedCPHASELayer,
                            params: torch.Tensor | None):
        """Apply all CPHASEs in one diagonal-phase pass."""
        assert params is not None
        if layer.edge_qubits.device != sv.device:
            layer.edge_qubits = layer.edge_qubits.to(sv.device)
            layer.param_indices = layer.param_indices.to(sv.device)
        cute_apply_fused_cphase(sv.real, sv.imag, params, layer.edge_qubits,
                                layer.param_indices, self.n_qubits)

    def _apply_fused_parametric_layer(self, sv: BatchedStateVector,
                                       layer: FusedParametricLayer,
                                       params: torch.Tensor | None):
        """Apply every 1Q parametric gate in the layer, from one descriptor.

        The angles are read per sample inside the kernel, so there is no host-side
        gate-matrix construction and nothing to upload per gate.
        """
        assert params is not None

        # Build gate descriptor arrays (cached on first call)
        if not hasattr(layer, '_fused_qubits'):
            qubits, types, pidxs = [], [], []
            for entry in layer.entries:
                _decompose_entry(entry, qubits, types, pidxs)
            # Store as Python lists (CUDA graph safe — no tensor creation during capture)
            layer._fused_qubits = qubits
            layer._fused_types = types
            layer._fused_pidxs = pidxs

        cute_apply_fused_multi_parametric(
            sv.real, sv.imag, params,
            layer._fused_qubits, layer._fused_types, layer._fused_pidxs,
            self.n_qubits,
        )

    def _apply_rzz(self, sv: BatchedStateVector, op: RZZOp, params: torch.Tensor | None):
        """Apply fused RZZ(gamma) = exp(-i*gamma/2 * Z_q0 Z_q1)."""
        assert params is not None
        p = params[:, op.param_idx].contiguous()
        cute_apply_rzz(sv.real, sv.imag, p, op.qubit0, op.qubit1, self.n_qubits)

    def _apply_fused_same_wire(self, sv: BatchedStateVector, op: FusedSameWireOp, params: torch.Tensor | None):
        """Apply N sequential parametric gates on the same qubit, in ONE launch.

        The kernel walks the gate list in registers on a single amplitude pair, so
        there is no cross-gate memory traffic and no intra-CTA race. The bound is the
        kernel's template instantiation set, and ``_split_same_wire`` cuts every run
        that comes here to it; a longer one was made past that pass.
        """
        assert params is not None
        if len(op.gates) > _SAME_WIRE_GATES:
            raise NotImplementedError(
                f"cuqml: the fused same-wire kernel carries at most {_SAME_WIRE_GATES} "
                f"gates on one wire, and this run has {len(op.gates)}."
            )
        cute_fused_same_wire_forward(
            sv.real, sv.imag,
            [params[:, pi].contiguous() for _, pi in op.gates],
            [_gate_type(g) for g, _ in op.gates],
            op.qubit, self.n_qubits,
        )

    def _apply_parametric(self, sv: BatchedStateVector, op: ParametricGateOp, params: torch.Tensor | None):
        assert params is not None
        # U3 is lowered to a same-wire run during scheduling, so every op left here
        # carries exactly one angle -- and anything else says so rather than reaching
        # the kernel and failing on a bare dict lookup.
        if op.gate_name not in _GT_MAP:
            raise NotImplementedError(
                f"cuqml: no single-qubit rotation kernel for {op.gate_name!r}; "
                f"the ones with one are {sorted(_GT_MAP)}."
            )
        p = params[:, op.param_indices[0]].contiguous()
        cute_apply_parametric_single_qubit_gate(
            sv.real, sv.imag, p, op.qubit, self.n_qubits, op.gate_name,
        )

    def _apply_three_qubit(self, sv: BatchedStateVector, op: ThreeQubitOp):
        """CCX and CCZ, each a controlled 2x2 with two controls."""
        if op.gate_name == "CCX":
            cute_apply_ccx(sv.real, sv.imag, op.qubit0, op.qubit1, op.qubit2, self.n_qubits)
        elif op.gate_name == "CCZ":
            cute_apply_ccz(sv.real, sv.imag, op.qubit0, op.qubit1, op.qubit2, self.n_qubits)
        else:
            raise NotImplementedError(
                f"cuqml: no three-qubit kernel for {op.gate_name!r}."
            )

    def _apply_multi_controlled(self, sv: BatchedStateVector, op: MultiControlledOp):
        """Apply a fixed 1Q gate under an arbitrary control set.

        One kernel covers every control count and polarity, and touches only the
        2^(n-1-k) amplitude pairs that are actually live. The alternative -- expanding
        into CNOTs -- costs a full pass over the state per expanded gate, and for k>=3
        controls an ancilla-free expansion is O(k^2) of them.
        """
        gate_info = GATES[op.gate_name]
        gr, gi = gate_info.matrix_fn()
        gr = gr.flatten().to(sv.real.device)
        gi = gi.flatten().to(sv.real.device)

        cute_apply_multi_controlled_gate(
            sv.real, sv.imag, gr, gi,
            op.controls, op.control_states, op.target, self.n_qubits)

    def _apply_multi_controlled_rotation(self, sv: BatchedStateVector,
                                         op: MultiControlledRotationOp,
                                         params: torch.Tensor | None):
        """A rotation under a control set, with one angle per sample.

        The kernel ``_apply_param_two_qubit_batched`` reaches with one control, handed
        the whole control set: only the amplitude pairs the controls admit are touched.
        """
        assert params is not None
        cute_apply_rotation(
            sv.real, sv.imag,
            params[:, op.param_idx].reshape(-1, 1).double().contiguous(), 0,
            op.gate_name, op.target, self.n_qubits,
            controls=op.controls, control_states=op.control_states)

    def _apply_custom(self, sv: BatchedStateVector, op: CustomGateOp):
        """A caller-supplied unitary on k targets, under any control set.

        The same primitive every other given matrix takes -- ``register_operation`` is a
        dispatch case, not a kernel of its own.
        """
        cute_apply_dense(sv.real, sv.imag, op.matrix.real, op.matrix.imag,
                         op.targets, self.n_qubits,
                         controls=op.controls, control_states=op.control_states)

    def _apply_two_qubit(self, sv: BatchedStateVector, op: TwoQubitOp, params: torch.Tensor | None):
        if op.param_indices:
            assert params is not None
            p = params[:, op.param_indices[0]]
            self._apply_param_two_qubit_batched(sv, op, p)
        else:
            # _cached_grf/_cached_gif are PERMUTED host float lists built at compile
            # time, so cute_apply_two_qubit_gate takes its list branch and its
            # .tolist() (a 53 us D2H sync when the matrix is on GPU) never runs.
            cute_apply_two_qubit_gate(sv.real, sv.imag, op._cached_grf, op._cached_gif,
                                      op.qubit0, op.qubit1, self.n_qubits,
                                      gate_type=op.gate_type)

    def _apply_param_two_qubit_batched(self, sv: BatchedStateVector, op: TwoQubitOp,
                                       params: torch.Tensor) -> None:
        """A controlled rotation with one angle per sample.

        The 2x2 controlled block is built from the per-sample angle inside the kernel,
        so there is no ``(batch, 4, 4)`` descriptor, no host round-trip, and no basis
        permutation: the kernel indexes by (control, target) directly.
        """
        if op.gate_name not in _CUTE_PARAM_2Q:
            raise NotImplementedError(
                f"cuqml: no per-sample kernel for the parametric two-qubit gate "
                f"{op.gate_name!r}; the ones with a kernel are "
                f"{sorted(_CUTE_PARAM_2Q)}."
            )
        cute_apply_param_two_qubit_batched(
            sv.real, sv.imag, params,
            op.qubit0, op.qubit1, self.n_qubits, op.gate_name,
        )


def compile_circuit(circuit: Circuit) -> CompiledCircuit:
    """Compile a circuit into an optimized execution plan."""
    kernel_ops = _schedule_ops(circuit)
    kernel_ops = _peephole_fuse_cnot_rz_cnot(kernel_ops)
    kernel_ops = _peephole_fuse_same_wire(kernel_ops)
    kernel_ops = _fuse_diagonal_layer(kernel_ops)
    kernel_ops = _fuse_cphase_layer(kernel_ops)
    # Parametric fusion: enabled when batch=1 gate_buf overhead is amortized.
    # The fused layer kernel does N passes in one launch (good L2 reuse).
    kernel_ops = _fuse_parametric_layer(kernel_ops)
    # After the layer pass, so that only a run no layer took is cut.
    kernel_ops = _split_same_wire(kernel_ops)
    # CNOT chain fusion: group consecutive non-conflicting CNOTs
    kernel_ops = _fuse_cnot_layer(kernel_ops)
    return CompiledCircuit(circuit.n_qubits, circuit.num_params, kernel_ops)
