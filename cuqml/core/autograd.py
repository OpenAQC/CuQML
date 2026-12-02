"""PyTorch autograd integration for cuqml circuits.

Uses adjoint differentiation with forward recomputation for memory efficiency.
For parametric gates (RX, RY, RZ), computes analytical gradients via
d_loss/d_theta = Re(adj^dag @ dG/dtheta @ state_before).
"""

from __future__ import annotations

import math
from collections import namedtuple
from functools import partial
import time
from dataclasses import dataclass

import torch

from cuqml.core.circuit import Circuit, CustomGateOp
from cuqml.core.compiler import (CompiledCircuit, ParametricGateOp,
                              FusedSingleQubitLayer,
                              TwoQubitOp, ThreeQubitOp, RZZOp,
                              FusedDiagonalLayer, FusedParametricLayer,
                              FusedCNOTLayer, FusedSameWireOp, FusedCPHASELayer,
                              MultiControlledOp, MultiControlledRotationOp,
                              compile_circuit)
from cuqml.core.kernels.apply_gate import (apply_parametric_single_qubit_gate,
                                          apply_rzz, apply_single_qubit_gate,
                                          apply_two_qubit_gate)
from cuqml.core.kernels.fused_parametric import fused_parametric_backward
from cuqml.core import memory
from cuqml.core.state import DTYPE, BatchedStateVector

# ── Backend availability: CuTe is the only backend ──
try:
    from cuqml.cute.ops import (
        cute_expectation_pauli,
        cute_pauli_adjoint_accum,
        cute_available,
        cute_apply_fused_diagonal,
        cute_apply_fused_cphase,
        cute_apply_multi_controlled_gate,
        cute_diagonal_gradient,
        cute_param_gate_backward,
        cute_adjoint_parametric,
        cute_adjoint_rzz,
        cute_expectation_z,
        cute_expectation_x,
        cute_expectation_y,
        cute_param_two_qubit_adjoint,
        cute_param_two_qubit_grad,
        cute_rotation_gradient,
        cute_mega_backward_sweep,
    )
    _CUTE_AVAILABLE = cute_available()
except ImportError:
    _CUTE_AVAILABLE = False




#: Parametric two-qubit gates with a backward kernel. Every one the compiler can emit
#: is here; anything else is refused by name rather than given a zero gradient.
_PARAM_2Q_BWD = frozenset({"CRX", "CRY", "CRZ", "CPHASE"})


# ── Python-level adjoint differentiation ────────────────────────────────────

_GATE_TYPE_MAP = {"RX": 0, "RY": 1, "RZ": 2}


def _cphase_layer_desc(op, device):
    """(edge_qubits, param_indices) for a FusedCPHASELayer, on *device*.

    The layer carries them as optional pre-built tensors; singleton runs and
    layers built before a device move may have neither, so rebuild from the
    entries when needed and memoise back onto the op.
    """
    eq, pi = op.edge_qubits, op.param_indices
    if eq is None or pi is None:
        eq = torch.tensor([[e.qubit0, e.qubit1] for e in op.entries],
                          dtype=torch.int32, device=device)
        pi = torch.tensor([e.param_indices[0] for e in op.entries],
                          dtype=torch.int64, device=device)
        op.edge_qubits, op.param_indices = eq, pi
    elif eq.device != device:
        eq = eq.to(device); pi = pi.to(device)
        op.edge_qubits, op.param_indices = eq, pi
    return eq, pi


def _cphase_layer_grad(op, state_after, adj, grad_params, n_qubits):
    """Accumulate d/dtheta_e for every CPHASE edge in one pass over the state.

    CPHASE_e is diagonal with dG/dtheta_e = i * m_e * G, where
    ``m_e(k) = bit(k,q0) & bit(k,q1)``.  So

        dE/dtheta_e = Re<adj| dG/dtheta_e |psi_before>
                    = Re<adj| i * m_e |psi_after>
                    = sum_k m_e(k) * (adj_i[k]*psi_r[k] - adj_r[k]*psi_i[k])

    Taking it against the layer OUTPUT is what lets all edges share a single
    state, exactly as FusedDiagonalLayer does for RZZ -- no per-edge replay.
    """
    psi_r, psi_i = state_after.real, state_after.imag
    t = adj.imag * psi_r - adj.real * psi_i                     # (batch, dim)
    idx = torch.arange(1 << n_qubits, device=psi_r.device, dtype=torch.int64)
    for entry in op.entries:
        m = (((idx >> entry.qubit0) & 1) * ((idx >> entry.qubit1) & 1)).to(t.dtype)
        grad_params[:, entry.param_indices[0]] += (t * m).sum(dim=1)


def _apply_gate_adjoint(
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    op,
    params: torch.Tensor | None,
    n_qubits: int,
):
    """Apply G^dag to adjoint state in-place."""
    from cuqml.core.gates import GATES

    if isinstance(op, FusedSingleQubitLayer):
        for q in sorted(op.gates.keys(), reverse=True):
            gr, gi = op.gates[q]
            gr_dag = gr.T.contiguous().to(adj_real.device)
            gi_dag = -gi.T.contiguous().to(adj_real.device)
            apply_single_qubit_gate(adj_real, adj_imag, gr_dag, gi_dag, q, n_qubits)

    elif isinstance(op, ParametricGateOp):
        if op.gate_name in ("RX", "RY", "RZ"):
            gate_type = _GATE_TYPE_MAP[op.gate_name]
            p = params[:, op.param_indices[0]].contiguous()
            _apply_parametric_adjoint(adj_real, adj_imag, p, op.qubit, n_qubits, gate_type)
        else:
            raise NotImplementedError(
                f"cuqml: no adjoint kernel for the parametric gate {op.gate_name!r}; "
                f"the ones with one are {sorted(_GATE_TYPE_MAP)}."
            )




    elif isinstance(op, FusedDiagonalLayer):
        # Adjoint = exp(-i·phase).  Reuse fused diagonal kernel with negated params.
        if op.edge_qubits.device != adj_real.device:
            op.edge_qubits = op.edge_qubits.to(adj_real.device)
            op.param_indices = op.param_indices.to(adj_real.device)
        neg_params = params.clone()
        for entry in op.entries:
            neg_params[:, entry.param_idx] = -neg_params[:, entry.param_idx]
        cute_apply_fused_diagonal(adj_real, adj_imag, neg_params, op.edge_qubits,
                                  op.param_indices, n_qubits)

    elif isinstance(op, FusedCPHASELayer):
        # CPHASE is diagonal, so the adjoint is the same pass with negated
        # angles.  This branch did not exist: the compiler wraps EVERY CPHASE
        # run in a FusedCPHASELayer ("even singletons"), and autograd never
        # mentioned the class, so the adjoint silently skipped the layer and
        # its parameters received exactly zero gradient.
        neg_params = params.clone()
        for entry in op.entries:
            neg_params[:, entry.param_indices[0]] = -neg_params[:, entry.param_indices[0]]
        eq, pi = _cphase_layer_desc(op, adj_real.device)
        cute_apply_fused_cphase(adj_real, adj_imag, neg_params, eq, pi, n_qubits)

    elif isinstance(op, FusedSameWireOp):
        # Adjoint of N sequential gates on same qubit: apply each G† in reverse
        for gate_name, param_idx in reversed(op.gates):
            sub_op = ParametricGateOp(gate_name, op.qubit, [param_idx])
            _apply_gate_adjoint(adj_real, adj_imag, sub_op, params, n_qubits)

    elif isinstance(op, FusedParametricLayer):
        for entry in reversed(op.entries):
            _apply_gate_adjoint(adj_real, adj_imag, entry, params, n_qubits)

    elif isinstance(op, RZZOp):
        p = params[:, op.param_idx].contiguous()
        cute_adjoint_rzz(adj_real, adj_imag, p, op.qubit0, op.qubit1, n_qubits)

    elif isinstance(op, FusedCNOTLayer):
        for gate in reversed(op.gates):
            _apply_gate_adjoint(adj_real, adj_imag, gate, params, n_qubits)


    elif isinstance(op, TwoQubitOp):
        if op.param_indices:
            _apply_param_two_qubit_adjoint(adj_real, adj_imag, op, params, n_qubits)
        else:
            # Only a FIXED two-qubit gate has a host matrix; a controlled rotation is
            # generated from its angle in the kernel above.
            gr, gi = GATES[op.gate_name].matrix_fn()
            gr_dag = gr.T.contiguous()
            gi_dag = -gi.T.contiguous()
            apply_two_qubit_gate(adj_real, adj_imag, gr_dag, gi_dag, op.qubit0, op.qubit1, n_qubits)

    elif isinstance(op, CustomGateOp):
        # A given matrix has a given adjoint: the conjugate transpose, through the same
        # primitive. Nothing about the gate needs to be known to reverse it.
        from cuqml.cute.ops import cute_apply_dense

        dag = op.matrix.conj().T.contiguous()
        cute_apply_dense(adj_real, adj_imag, dag.real, dag.imag,
                         op.targets, n_qubits,
                         controls=op.controls, control_states=op.control_states)

    elif isinstance(op, ThreeQubitOp):
        # CCX† = CCX (self-inverse), CCZ† = CCZ (self-inverse)
        from cuqml.core.kernels.apply_gate import apply_ccx, apply_ccz
        if op.gate_name == "CCX":
            apply_ccx(adj_real, adj_imag, op.qubit0, op.qubit1, op.qubit2, n_qubits)
        elif op.gate_name == "CCZ":
            apply_ccz(adj_real, adj_imag, op.qubit0, op.qubit1, op.qubit2, n_qubits)
        else:
            raise NotImplementedError(
                f"cuqml: no three-qubit adjoint kernel for {op.gate_name!r}."
            )

    elif isinstance(op, MultiControlledOp):
        # The 2x2's conjugate transpose under the same controls and polarities, through
        # the kernel the forward applies it with, which reads the matrix on the host.
        # This branch did not exist either: the sweep passed over the gate, and every
        # parameter in front of one -- a CY, a CH, an X under three controls -- came
        # back with the gradient of a circuit without it.
        gr, gi = GATES[op.gate_name].matrix_fn()
        cute_apply_multi_controlled_gate(
            adj_real, adj_imag, gr.T.flatten(), -gi.T.flatten(),
            op.controls, op.control_states, op.target, n_qubits)

    else:
        # An op passed over here leaves the adjoint where it was, so every gradient in
        # front of it is that of a circuit without the op: plausible, and wrong. That is
        # how FusedCPHASELayer and then MultiControlledOp went missing, so an op this
        # chain has no step for stops the sweep rather than being skipped.
        raise NotImplementedError(
            f"cuqml: the adjoint sweep has no step for {type(op).__name__}, so it cannot "
            f"carry the adjoint back through a circuit that holds one. For an expectation "
            f"value, cuqml.observe_batch(diff_method='parameter-shift') needs only the "
            f"forward, and takes the same gradient."
        )


def _apply_parametric_adjoint(adj_real, adj_imag, params, qubit, n_qubits, gate_type: int):
    """Apply G†(theta) to the adjoint for a parametric single-qubit gate."""
    cute_adjoint_parametric(adj_real, adj_imag, params, qubit, n_qubits, gate_type)



def _apply_param_two_qubit_adjoint(adj_real, adj_imag, op, params, n_qubits):
    """Carry the adjoint back through a controlled rotation: the same gate at -theta.

    One kernel, any batch size, no host round-trip -- the 2x2 controlled block is built
    from the per-sample angle in registers.
    """
    if op.gate_name not in _PARAM_2Q_BWD:
        raise NotImplementedError(
            f"cuqml: no backward kernel for the parametric two-qubit gate "
            f"{op.gate_name!r}; the ones with one are {sorted(_PARAM_2Q_BWD)}."
        )
    cute_param_two_qubit_adjoint(
        adj_real, adj_imag, params[:, op.param_indices[0]].contiguous(),
        op.qubit0, op.qubit1, n_qubits, op.gate_name,
    )


def _compute_two_qubit_param_grad(
    state_before: BatchedStateVector,
    adj: BatchedStateVector,
    op: TwoQubitOp,
    params: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """``dE/dtheta`` for a controlled rotation, as ``(batch,)``.

    ``Re<adj| dG/dtheta |state_before>``, in one pass: the derivative is zero wherever
    the control does not fire, so only the amplitude pairs the control admits are read.
    """
    if op.gate_name not in _PARAM_2Q_BWD:
        raise NotImplementedError(
            f"cuqml: no backward kernel for the parametric two-qubit gate "
            f"{op.gate_name!r}; the ones with one are {sorted(_PARAM_2Q_BWD)}."
        )
    grad = torch.zeros(state_before.batch_size, device=params.device,
                       dtype=state_before.real.dtype)
    cute_param_two_qubit_grad(
        state_before.real, state_before.imag,
        adj.real, adj.imag, grad,
        params[:, op.param_indices[0]].contiguous(),
        op.qubit0, op.qubit1, n_qubits, op.gate_name,
    )
    return grad


def _compute_param_grad(
    state_before: BatchedStateVector,
    adj: BatchedStateVector,
    op: ParametricGateOp,
    params: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """``dE/dtheta`` for one RX/RY/RZ, as ``(batch,)``."""
    batch_size = state_before.batch_size

    if op.gate_name not in _GATE_TYPE_MAP:
        raise NotImplementedError(
            f"cuqml: no gradient kernel for the parametric gate {op.gate_name!r}; "
            f"the ones with one are {sorted(_GATE_TYPE_MAP)}."
        )
    grad_p = torch.zeros(batch_size, device=params.device, dtype=state_before.real.dtype)
    cute_param_gate_backward(
        state_before.real, state_before.imag, adj.real, adj.imag,
        grad_p, params[:, op.param_indices[0]].contiguous(),
        op.qubit, n_qubits, _GATE_TYPE_MAP[op.gate_name],
    )
    return grad_p


def _compute_grad_and_adjoint(state_before, adj_sv, op, params, n_qubits):
    """The sweep's two halves for one rotation, over a single read of the amplitudes.

    Returns the ``(batch,)`` gradient and carries ``adj_sv`` back through ``G-dagger`` in
    place.
    """
    grad_p = torch.zeros(state_before.batch_size, device=params.device,
                         dtype=state_before.real.dtype)
    cute_param_gate_backward(
        state_before.real, state_before.imag, adj_sv.real, adj_sv.imag,
        grad_p, params[:, op.param_indices[0]].contiguous(),
        op.qubit, n_qubits, _GATE_TYPE_MAP[op.gate_name], propagate=True,
    )
    return grad_p


def _compute_rzz_grad(
    state_before: BatchedStateVector,
    adj: BatchedStateVector,
    op: RZZOp,
    params: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """``dE/dgamma`` for one RZZ.

    A single RZZ is a one-edge diagonal layer, and a diagonal gate's derivative is the
    gate itself times the edge weight — so the gradient is one read-only pass and needs no
    replay. It reads the state *before* the gate against an adjoint the caller has already
    carried back through ``G-dagger``; diagonal factors commute, so that ordering is what
    makes the extra pass unnecessary.
    """
    return cute_diagonal_gradient(
        state_before.real, state_before.imag, adj.real, adj.imag,
        [[op.qubit0, op.qubit1]], n_qubits, "rzz",
    )[:, 0].to(state_before.real.dtype)



def _expectations_no_grad(params, compiled, measurements, dtype, what):
    """``(batch, n_meas)`` expectation values, chunked, with no tape behind them."""
    batch, device = params.shape[0], params.device
    chunk = _compute_sv_chunk_size(compiled.n_qubits, batch, dtype, device, what=what)
    if chunk >= batch:
        return _measure_sv(compiled.forward(params, batch, dtype=dtype),
                           measurements, compiled.n_qubits)
    out = []
    for start in range(0, batch, chunk):
        end = min(start + chunk, batch)
        sv = compiled._forward_single(params[start:end], end - start, device, dtype)
        out.append(_measure_sv(sv, measurements, compiled.n_qubits))
        del sv
    return torch.cat(out, dim=0)


#: (shift, coefficient) for a generator with two distinct eigenvalues +-1/2 -- every
#: rotation the engine has except a controlled one.
_SHIFT_TWO = ((math.pi / 2, 0.5), (-math.pi / 2, -0.5))

#: The four-term rule, for {0, +-1/2}: two frequencies, so two points cannot fix the
#: slope. Coefficients are (sqrt2 +- 1) / (4 sqrt2); measured exact to 1e-10 on CRX, CRY
#: and CRZ, where the two-term rule is off by up to 4.9e-02.
_C1 = (math.sqrt(2.0) + 1.0) / (4.0 * math.sqrt(2.0))
_C2 = (math.sqrt(2.0) - 1.0) / (4.0 * math.sqrt(2.0))
_SHIFT_FOUR = ((math.pi / 2, _C1), (-math.pi / 2, -_C1),
               (3 * math.pi / 2, -_C2), (-3 * math.pi / 2, _C2))


#: (shift, coefficient) pairs, by how many shifted evaluations a slot takes.
_SHIFTS = {2: _SHIFT_TWO, 4: _SHIFT_FOUR}


class _Once(torch.autograd.Function):
    """A gradient that cannot be differentiated again, as the tensor that says so.

    The adjoint sweep and parameter shift compute a gradient in kernels and in shifted
    evaluations, none of which autograd sees, so the tensor they return has no history.
    Differentiated again it gave torch's "does not require grad" -- or, through
    ``torch.autograd.functional.hessian``, zeros, which read as an answer. This hands the
    same tensor back with a history that raises instead, naming ``what``, the call, and
    ``why``, one of the three below. ``sources`` are the tensors that gradient was
    computed from: a derivative in anything one of them depends on passes through here,
    and no other does.
    """

    @staticmethod
    def forward(ctx, grad: torch.Tensor, what: str, why: tuple, *sources) -> torch.Tensor:
        ctx.what, ctx.why = what, why
        return grad

    @staticmethod
    def backward(ctx, cotangent: torch.Tensor):
        how, helpers, remedy = ctx.why
        raise RuntimeError(
            f"{ctx.what}: a derivative of this call's gradient was asked for -- a second "
            f"derivative, or a product torch takes through one, as "
            f"torch.autograd.functional's {helpers} do -- and {how} computes that "
            f"gradient outside autograd's graph, so there is nothing of it to "
            f"differentiate. {remedy}")


def _once(grad: torch.Tensor, what: str, why: tuple, *sources: torch.Tensor) -> torch.Tensor:
    """``grad`` as a backward returns it: itself, or -- where the pass keeps a graph, under
    ``create_graph=True`` -- itself through :class:`_Once`, so that differentiating it
    again is refused by name. Its values are the same either way. Kept, it holds the graph
    behind it until it is dropped or detached, as any gradient taken that way does: the
    state the forward saved too, where the cotangent has a history."""
    return _Once.apply(grad, what, why, *sources) if torch.is_grad_enabled() else grad


#: Why a gradient is taken once, as its refusal says it: how it was computed, which of
#: torch.autograd.functional's helpers ask for its derivative -- jvp only where the
#: cotangent is one of its sources -- and the remedy that fits the call.
_REVERSE = ('Reverse mode on the tensor network differentiates twice: '
            'cudaq.set_target("cuqml-tensornet"), where it is the default, '
            "diff_method='adjoint'.")
_SWEPT = ("the state vector's adjoint sweep", "hessian, hvp and jvp",
          _REVERSE + " For a jvp alone, parameter shift on the state vector will do: "
          "diff_method='parameter-shift'.")
_SHIFTED = ("parameter shift", "hessian and hvp", _REVERSE)
_STATE = ("the state vector's adjoint sweep", "hessian, hvp and jvp",
          "On the tensor network the amplitudes a loss names differentiate twice: "
          'cudaq.set_target("cuqml-tensornet"), then get_state_batch(...).amplitudes([...]) '
          "or TorchLayer(amplitudes=[...]). The whole state does on neither target.")


class ShiftFunction(torch.autograd.Function):
    """Expectation values differentiated by the parameter-shift rule, on either engine.

    ``evaluate`` maps ``(rows, n_slots)`` angles to ``(rows, n_out)`` values with no tape,
    and ``fits(rows, per_row)`` says how many rows one call of it holds while this holds
    ``per_row`` bytes a row of its own, refusing by name when not even one does. Those are
    what a state vector and a tensor network answer differently; nothing else here depends
    on which it is. ``what`` is the public call this serves, for a refusal to name.

    The shift dimension folds into the batch: one evaluation table covers every data
    sample and every shifted evaluation, so a batch costs ONE execution of the circuit at
    batch ``B*E`` -- or as few as hold it -- rather than ``B*E`` executions. That is the
    whole reason this exists beside ``cudaq.gradients.ParameterShift`` rather than
    deferring to it.
    """

    @staticmethod
    def forward(ctx, params, evaluate, fits, rules, what):
        with torch.no_grad():
            out = evaluate(params)
        ctx.save_for_backward(params)
        ctx.evaluate, ctx.fits, ctx.rules, ctx.what = evaluate, fits, rules, what
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (params,) = ctx.saved_tensors
        device = params.device
        batch, n_params = params.shape
        n_meas = grad_output.shape[1]

        # One row per (parameter, shift). A parameter's coefficients sum to zero, so the
        # Hamiltonian's identity constant cancels and never has to be handled here.
        table = [(slot, delta, coeff) for slot, terms in enumerate(ctx.rules)
                 for delta, coeff in _SHIFTS[terms]]
        evals = len(table)
        slot_t = torch.tensor([t[0] for t in table], device=device, dtype=torch.long)
        delta_t = torch.tensor([t[1] for t in table], device=device, dtype=params.dtype)
        coeff_t = torch.tensor([t[2] for t in table], device=device, dtype=params.dtype)

        rows = batch * evals
        # What a slice holds here while it is evaluated: its shifted angles, built through
        # one copy, its shifts and values, and the int64 indices that place them.
        per_row = (2 * n_params + 1 + n_meas) * params.element_size() + 6 * 8

        # Accumulate d<O_t>/dtheta_p. Chunking the flattened (batch, evals) axis is
        # lossless even when a boundary splits one parameter's evaluations, because this
        # is an accumulation indexed by the global evaluation, not a per-parameter loop.
        # Each slice is sized from the budget as it then stands, so memory taken since the
        # last -- by its own workspace, or by another process -- shrinks the next slice
        # rather than leaving it to be refused.
        slopes = torch.zeros(batch, n_params, n_meas, device=device, dtype=params.dtype)
        with torch.no_grad():
            start = 0
            while start < rows:
                end = start + ctx.fits(rows - start, per_row)
                flat = torch.arange(start, end, device=device)
                row, ev = flat // evals, flat % evals
                theta = params[row].clone()
                theta[torch.arange(end - start, device=device), slot_t[ev]] += delta_t[ev]
                vals = ctx.evaluate(theta)
                slopes.index_put_((row, slot_t[ev]),
                                  coeff_t[ev].unsqueeze(1) * vals, accumulate=True)
                start = end

        # The slopes are what autograd did not see made, so a derivative in the angles is
        # refused through them. Their product with the cotangent it does see, and that
        # stays differentiable in the cotangent, as it was.
        slopes = _once(slopes, ctx.what, _SHIFTED, params)
        grad_params = (slopes * grad_output.unsqueeze(1)).sum(dim=-1)
        return grad_params, None, None, None, None


def _sv_shift_rows(what: str, n_qubits: int, itemsize: int, rows: int, per_row: int) -> int:
    """How many of ``rows`` shifted evaluations one state-vector pass holds beside
    ``per_row`` bytes a row: what :class:`ShiftFunction` asks as ``fits`` on this engine,
    for the call ``what`` names."""
    chunk = memory.largest_chunk(memory.FORWARD, n_qubits, rows, itemsize, per_row)
    if chunk < 1:
        memory.require(n_qubits, 1, itemsize, memory.FORWARD,
                       f"{what}(diff_method='parameter-shift')")
        chunk = 1
    return chunk


# ── Main autograd Function ──────────────────────────────────────────────────


@dataclass
class MeasurementSpec:
    """Specifies a measurement to perform on the circuit output."""
    basis: str  # "Z", "X", "Y"
    qubit: int


@dataclass
class PauliString:
    """Product of single-qubit Paulis on distinct qubits.

    Expectation: ``coeff * <psi| P_{q_1} ⊗ P_{q_2} ⊗ ... |psi>``.
    Each ``(basis, qubit)`` factor is a Pauli on that qubit; qubits must
    be distinct. Identity on all other qubits (implicit).

    Examples:
        ZZ on qubits 0,1:  PauliString([("Z", 0), ("Z", 1)])
        X_0 Y_2 with -0.5: PauliString([("X", 0), ("Y", 2)], coeff=-0.5)
    """
    ops: list  # list of (basis_str, qubit_int) tuples
    coeff: float = 1.0


#: A Pauli string as the three integers a kernel needs, plus its coefficient.
#:
#: ``P|j> = c(j) |j ^ flip>``  with  ``c(j) = i**ny * (-1)**popcount(j & phase)``:
#:
#:   flip   bits carrying X or Y -- which amplitude pairs with which
#:   phase  bits carrying Y or Z -- the (-1) part, an index parity
#:   ny     how many Y factors   -- the i**ny part, needed only mod 4
#:
#: That is the whole of a Pauli string as far as memory is concerned: terms sharing a
#: ``flip`` read the same two amplitudes and differ only in register arithmetic, so they
#: can share one pass over the state.
PauliDescriptor = namedtuple("PauliDescriptor", "flip phase ny coeff")


def pauli_descriptor(term: "PauliString") -> PauliDescriptor:
    """``PauliString`` -> the three integers above.

    Qubits must be distinct, and a repeat raises rather than folding: ``Z_q Z_q`` is the
    identity but ``Y_q Y_q`` is too, and the three integers cannot express both
    cancellations at once. A Pauli word from CUDA-Q carries one basis per degree, so this
    is a contract check rather than a case to handle.
    """
    seen = 0
    flip = phase = ny = 0
    for basis, qubit in term.ops:
        bit = 1 << int(qubit)
        if seen & bit:
            raise ValueError(
                f"cuqml: qubit {qubit} carries more than one Pauli factor in {term.ops!r}; "
                f"a Pauli string acts at most once on each qubit."
            )
        seen |= bit
        if basis == "X":
            flip |= bit
        elif basis == "Y":
            flip |= bit
            phase |= bit
            ny += 1
        elif basis == "Z":
            phase |= bit
        elif basis != "I":
            raise ValueError(f"cuqml: {basis!r} is not a Pauli basis")
    return PauliDescriptor(flip, phase, ny % 4, float(getattr(term, "coeff", 1.0)))


def group_by_flip(terms: list) -> dict:
    """Bucket descriptors by flip mask, preserving each term's column index.

    One bucket is one pass over the state: every term in it reads the same amplitude
    pairs. ``{flip: [(column, descriptor), ...]}``.
    """
    groups: dict[int, list] = {}
    for column, term in enumerate(terms):
        d = pauli_descriptor(term)
        groups.setdefault(d.flip, []).append((column, d))
    return groups


def _compute_sv_chunk_size(
    n_qubits: int,
    batch_size: int,
    dtype: torch.dtype | None,
    device: torch.device | str = "cuda",
    *,
    what: str,
    budget_frac: float = 0.40,
    backward_multiplier: float = 4.0,
) -> int:
    """Compute batch chunk size that fits in GPU memory.

    For the backward pass, we need roughly 4x the raw statevector memory
    (forward recompute + sqrt checkpoints + adjoint + segment cache), so we
    use a conservative budget_frac and backward_multiplier.

    Returns *batch_size* when everything fits; otherwise the largest chunk
    that respects the memory budget (minimum 1) -- unless the state of one
    row alone cannot be held, which is refused by name, as ``what``.
    """
    dim = 1 << n_qubits
    if dtype is None:
        from cuqml.core.state import DTYPE
        dtype = DTYPE
    elem_bytes = dtype.itemsize
    bytes_per_sample = dim * elem_bytes * 2  # real + imag
    total_bytes = batch_size * bytes_per_sample * backward_multiplier

    try:
        free_mem, _ = torch.cuda.mem_get_info(device if isinstance(device, int) else None)
    except Exception as e:
        # As CompiledCircuit.forward refuses it: a device whose memory cannot be read is
        # one the circuit cannot run on, not one to run on unchunked.
        raise RuntimeError(
            f"{what}: the circuit runs on the GPU, and the free memory of device "
            f"{device} could not be read: {e}"
        ) from e

    mem_budget = int(free_mem * budget_frac)
    if total_bytes <= mem_budget:
        return batch_size

    chunk = int(mem_budget / (bytes_per_sample * backward_multiplier))
    if chunk < 1:
        # One row at a time is the floor for a batch that does not fit, not for a row
        # that cannot. Asked only here, where the budget has stopped deciding, so a call
        # it gives a row or more to runs exactly as it did.
        memory.require_row(n_qubits, batch_size, elem_bytes, what)
        chunk = 1
    return chunk


def _fused_single(m, singles: bool) -> bool:
    """Whether this term goes to the fused single-Pauli kernel instead.

    One exception, in the forward only: a lone X or Y, where the fused
    ``expectation_x/y`` beats the general kernel by 1.25-2x. The backward has no such
    kernel -- its only other option is a state clone per factor, which the general one
    beats by 3.5-5.9x at n=18-22 -- so it passes ``singles`` and keeps nothing back.
    """
    return not singles and len(m.ops) == 1 and m.ops[0][0] in ("X", "Y")


def _general_pauli_groups(measurements: list, *, singles: bool) -> dict:
    """``{flip: [(column, descriptor), ...]}`` for every Pauli term but the fused ones.

    Bucketing by flip mask is what makes an ``XX`` and a ``YY`` on the same wires cost one
    pass rather than two -- they read the same amplitude pairs and differ only in register
    arithmetic. An all-Z string is the ``flip = 0`` bucket, where the kernel degenerates
    to ``sum_j (-1)^popcount(j & phase) |psi_j|^2`` and every such term shares one pass.
    """
    general = [(column, m) for column, m in enumerate(measurements)
               if isinstance(m, PauliString) and not _fused_single(m, singles)]
    return {flip: [(general[k][0], d) for k, d in bucket]
            for flip, bucket in group_by_flip([m for _, m in general]).items()}


def _measure_sv(
    sv: BatchedStateVector,
    measurements: list,
    n_qubits: int,
) -> torch.Tensor:
    """Compute expectation values for a statevector.  Returns (batch, n_meas).

    Dispatches on observable type: MeasurementSpec or PauliString.

    A PauliString takes one of two paths, and the split is by measured bandwidth rather
    than by the term's name:

      * a lone X or Y -> the fused ``expectation_x/y`` kernel, which the general one
        does not beat (1.25-2x, so collapsing it would cost).
      * everything else, all-Z strings included -> the general ``(flip, phase, ny)``
        kernel, one pass per flip mask and flat in the term's weight. Terms sharing a
        mask share the pass, so a Hamiltonian's Z strings cost one between them.

    Neither clones the state. Applying the term factor by factor to a copy would cost
    ~4 GB per clone at n=24, batch=32, and 25 to 64 read sweeps for something that is
    structurally a single pass.
    """
    results = []

    # One kernel for every Pauli term but a fused single, grouped by flip mask so terms
    # reading the same amplitude pairs share the pass: an XX and a YY on the same wires
    # cost one, and every all-Z string in the Hamiltonian costs one between them.
    gen_slot: dict[int, torch.Tensor] = {}
    for flip, bucket in _general_pauli_groups(measurements, singles=False).items():
        vals = cute_expectation_pauli(sv.real, sv.imag, flip,
                                      [d.phase for _, d in bucket],
                                      [d.ny for _, d in bucket], n_qubits)
        for slot, (col, _d) in enumerate(bucket):
            gen_slot[col] = vals[:, slot]

    for m_idx, m in enumerate(measurements):
        if isinstance(m, MeasurementSpec):
            if m.basis == "Z":
                results.append(cute_expectation_z(sv.real, sv.imag, m.qubit, n_qubits))
            elif m.basis == "X":
                results.append(cute_expectation_x(sv.real, sv.imag, m.qubit, n_qubits))
            elif m.basis == "Y":
                results.append(cute_expectation_y(sv.real, sv.imag, m.qubit, n_qubits))
            else:
                raise ValueError(f"cuqml: {m.basis!r} is not a Pauli basis")
        elif isinstance(m, PauliString):
            # The one fused exception: a lone X or Y, which the general kernel does not
            # beat. Everything else was handled by the pre-pass above.
            if len(m.ops) == 1:
                basis, qubit = m.ops[0]
                if basis == "X":
                    results.append(m.coeff * cute_expectation_x(
                        sv.real, sv.imag, qubit, n_qubits))
                    continue
                if basis == "Y":
                    results.append(m.coeff * cute_expectation_y(
                        sv.real, sv.imag, qubit, n_qubits))
                    continue
            results.append(m.coeff * gen_slot[m_idx])
        else:
            raise TypeError(f"Unsupported observable type: {type(m).__name__}")
    return torch.stack(results, dim=1)


def _init_adjoint_from_measurements(
    final_real: torch.Tensor,
    final_imag: torch.Tensor,
    grad_output: torch.Tensor,
    measurements: list,
    n_qubits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build adjoint real/imag from observable gradients and final state.

    Supports MeasurementSpec (single-qubit Pauli) and PauliString (product of
    Paulis on distinct qubits).

    Every PauliString goes to the general ``(flip, phase, ny)`` kernel, all-Z strings
    included -- see ``_fused_single`` for why a single X or Y takes that route here but
    not in the forward. Terms sharing a flip mask share the pass, with the coefficient
    folded into ``g``.
    """
    # The accumulator kernels write in place, so these must be contiguous --
    # zeros_like preserves the input's layout, and the kernel checks it by name.
    adj_real = torch.zeros_like(final_real)
    adj_imag = torch.zeros_like(final_imag)

    # ``singles=True``: unlike the forward there is no fused single-Pauli kernel to
    # keep a lone X or Y back for, so every PauliString goes through here.
    gen_handled: set[int] = set()
    for flip, bucket in _general_pauli_groups(measurements, singles=True).items():
        gg = torch.stack([2.0 * grad_output[:, col].to(final_real.dtype) * d.coeff
                          for col, d in bucket], dim=1)
        cute_pauli_adjoint_accum(adj_real, adj_imag, final_real, final_imag,
                                 flip, [d.phase for _, d in bucket],
                                 [d.ny for _, d in bucket], gg, n_qubits)
        gen_handled.update(col for col, _d in bucket)

    for m_idx, m in enumerate(measurements):
        if m_idx in gen_handled:
            continue
        g = grad_output[:, m_idx]
        scaled_g = (2.0 * g)[:, None]
        if isinstance(m, MeasurementSpec):
            _accum_pauli_single(adj_real, adj_imag, final_real, final_imag,
                                scaled_g, m.basis, m.qubit, n_qubits)
        else:
            raise TypeError(f"Unsupported observable type: {type(m).__name__}")

    return adj_real, adj_imag


def _accum_pauli_single(adj_real, adj_imag, fr, fi, scaled_g, basis, qubit, n_qubits):
    """In-place add 2·g·(O_qubit|psi>) into adj_real/imag for basis∈{Z,X,Y}."""
    if basis == "Z":
        dim = 1 << n_qubits
        indices = torch.arange(dim, device=fr.device)
        signs = 1.0 - 2.0 * ((indices >> qubit) & 1).float()
        adj_real += scaled_g * signs[None, :] * fr
        adj_imag += scaled_g * signs[None, :] * fi
    elif basis == "X":
        half_dim = 1 << (n_qubits - 1)
        p = torch.arange(half_dim, device=fr.device)
        high = (p >> qubit) << (qubit + 1)
        low = p & ((1 << qubit) - 1)
        i0 = high | low
        i1 = i0 | (1 << qubit)
        adj_real[:, i0] += scaled_g * fr[:, i1]
        adj_imag[:, i0] += scaled_g * fi[:, i1]
        adj_real[:, i1] += scaled_g * fr[:, i0]
        adj_imag[:, i1] += scaled_g * fi[:, i0]
    elif basis == "Y":
        half_dim = 1 << (n_qubits - 1)
        p = torch.arange(half_dim, device=fr.device)
        high = (p >> qubit) << (qubit + 1)
        low = p & ((1 << qubit) - 1)
        i0 = high | low
        i1 = i0 | (1 << qubit)
        adj_real[:, i0] += scaled_g * fi[:, i1]
        adj_imag[:, i0] -= scaled_g * fr[:, i1]
        adj_real[:, i1] -= scaled_g * fi[:, i0]
        adj_imag[:, i1] += scaled_g * fr[:, i0]
    else:
        # As _measure_sv refuses it in the forward: adding nothing here would seed the
        # sweep without the term, and its gradient would come back as zero.
        raise ValueError(f"cuqml: {basis!r} is not a Pauli basis")


def _require_no_tangent(cotangent: torch.Tensor, what: str, provided: str) -> None:
    """Refuse forward-mode AD through a gradient by name -- ``what``, the public call the
    backward pass serves -- where the adjoint sweep would answer it with the tangent gone:
    zeros, to whatever asked for it.

    The cotangent a backward pass is handed is a dual tensor, carrying a tangent, wherever
    a dual tensor weighs the call's output. The sweep is kernels, which read its values
    alone. A dual in the angles needs no test: torch refuses one itself at an
    ``autograd.Function`` with no ``jvp``, which both of the sweep's are. ``provided`` says
    what does give the derivative that was asked for.
    """
    if torch.autograd.forward_ad.unpack_dual(cotangent).tangent is not None:
        raise NotImplementedError(
            f"{what}: forward-mode AD was asked for through a gradient -- the cotangent the "
            f"adjoint sweep was handed is a dual tensor, carrying a tangent, as a dual "
            f"tensor downstream of the call makes it inside "
            f"torch.autograd.forward_ad.dual_level -- and the sweep has no forward-mode "
            f"rule, so the gradient would carry no tangent: zeros, to whatever reads it. "
            f"That tangent is a derivative of the gradient, which {provided}. For the "
            f"gradient alone, take it once the dual level has closed."
        )


class AdjointFunction(torch.autograd.Function):
    """Custom autograd function with adjoint differentiation.

    A batch too large for its states to fit at once runs in memory-safe chunks, forward
    and backward alike. ``what`` is the public call this serves, for a refusal to name.
    """

    @staticmethod
    def forward(
        ctx,
        params: torch.Tensor,
        compiled: CompiledCircuit,
        measurements: list[MeasurementSpec],
        what: str,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        batch_size = params.shape[0]
        device = params.device
        ctx.what = what

        chunk_size = _compute_sv_chunk_size(
            compiled.n_qubits, batch_size, dtype, device, what=what,
        )

        if chunk_size >= batch_size:
            # Eager dispatch, and the whole final state saved: the backward then
            # seeds its adjoint from it rather than replaying the forward.
            sv = compiled.forward(params, batch_size, dtype=dtype)
            output = _measure_sv(sv, measurements, compiled.n_qubits)

            ctx.save_for_backward(params, sv.real.detach(), sv.imag.detach())
            ctx.compiled = compiled
            ctx.measurements = measurements
            ctx.sv_dtype = sv.dtype
            ctx.chunk_size = batch_size
            return output

        # --- Chunked path: process batch in memory-safe chunks ---
        outputs = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            p_chunk = params[start:end]
            sv_chunk = compiled._forward_single(
                p_chunk, end - start, device, dtype,
            )
            out_chunk = _measure_sv(sv_chunk, measurements, compiled.n_qubits)
            outputs.append(out_chunk)
            del sv_chunk

        output = torch.cat(outputs, dim=0)

        sv_dtype_resolved = dtype
        if sv_dtype_resolved is None:
            from cuqml.core.state import DTYPE
            sv_dtype_resolved = DTYPE

        ctx.save_for_backward(params)
        ctx.compiled = compiled
        ctx.measurements = measurements
        ctx.sv_dtype = sv_dtype_resolved
        ctx.chunk_size = chunk_size

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _require_no_tangent(
            grad_output, ctx.what,
            "parameter shift provides, its gradient being arithmetic on the cotangent that "
            "torch differentiates: diff_method='parameter-shift'")
        compiled = ctx.compiled
        measurements = ctx.measurements
        n_qubits = compiled.n_qubits
        sv_dtype = ctx.sv_dtype
        chunk_size = getattr(ctx, 'chunk_size', None)

        saved = ctx.saved_tensors
        if len(saved) == 3:
            # --- Unchunked fast path (full statevector was saved) ---
            params, final_real, final_imag = saved
            grad_params = torch.zeros_like(params)

            adj_real, adj_imag = _init_adjoint_from_measurements(
                final_real, final_imag, grad_output, measurements, n_qubits,
            )
            adj_sv = BatchedStateVector.from_real_imag(adj_real, adj_imag, n_qubits)
            grad_params = _adjoint_backward_sweep(
                compiled, params, adj_sv, grad_params, sv_dtype=sv_dtype,
            )
            return (_once(grad_params, ctx.what, _SWEPT, params, grad_output),
                    None, None, None, None)

        # --- Chunked backward ---
        (params,) = saved
        batch_size = params.shape[0]
        grad_params = torch.zeros_like(params)

        if chunk_size is None or chunk_size >= batch_size:
            chunk_size = _compute_sv_chunk_size(
                n_qubits, batch_size, sv_dtype, params.device, what=ctx.what,
            )

        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            p_chunk = params[start:end]
            go_chunk = grad_output[start:end]

            sv_chunk = compiled._forward_single(
                p_chunk, end - start, p_chunk.device, sv_dtype,
            )

            adj_real, adj_imag = _init_adjoint_from_measurements(
                sv_chunk.real, sv_chunk.imag, go_chunk, measurements, n_qubits,
            )
            del sv_chunk

            adj_sv = BatchedStateVector.from_real_imag(adj_real, adj_imag, n_qubits)
            del adj_real, adj_imag

            grad_chunk = torch.zeros_like(p_chunk)
            grad_chunk = _adjoint_backward_sweep(
                compiled, p_chunk, adj_sv, grad_chunk, sv_dtype=sv_dtype,
            )
            grad_params[start:end] += grad_chunk
            del adj_sv, grad_chunk

        return (_once(grad_params, ctx.what, _SWEPT, params, grad_output),
                None, None, None, None)


class StateFunction(torch.autograd.Function):
    """The circuit's state vector itself, differentiable in its parameters.

    The same adjoint machinery as :class:`AdjointFunction` with a different seed:
    ``observe`` starts the reverse sweep from ``H|psi>``, here it starts from the
    cotangent torch hands back.

    The sweep accumulates ``Re<adj|dU/dtheta_k|0>``, so seeding it with
    ``dL/dRe(psi) + i dL/dIm(psi)`` -- which is exactly what autograd passes for a
    complex output under a real loss -- yields ``dL/dtheta_k`` directly. No factor of
    two: that one belongs to ``<psi|H|psi>`` being quadratic in the state, and lives in
    ``_init_adjoint_from_measurements``.
    """

    @staticmethod
    def forward(ctx, params: torch.Tensor, compiled: CompiledCircuit,
                dtype: torch.dtype | None = None) -> torch.Tensor:
        sv = compiled.forward(params, params.shape[0], dtype=dtype)
        ctx.save_for_backward(params)
        ctx.compiled = compiled
        ctx.sv_dtype = sv.dtype
        return sv.to_complex()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _require_no_tangent(
            grad_output, "cuqml.get_state_batch",
            "reverse mode provides on cuqml-tensornet, for the amplitudes a loss names -- "
            "get_state_batch(...).amplitudes([...]) or TorchLayer(amplitudes=[...]) there: "
            "take the gradient with create_graph=True, then .backward() or "
            "torch.autograd.grad on it")
        (params,) = ctx.saved_tensors
        compiled = ctx.compiled
        # resolve_conj() materialises any lazy conjugation, so .real/.imag below read
        # the values autograd meant rather than a view's unflipped storage.
        cotangent = grad_output.resolve_conj()
        adj_sv = BatchedStateVector.from_real_imag(
            cotangent.real.contiguous().to(ctx.sv_dtype),
            cotangent.imag.contiguous().to(ctx.sv_dtype),
            compiled.n_qubits,
        )
        grad_params = _adjoint_backward_sweep(
            compiled, params, adj_sv, torch.zeros_like(params),
            sv_dtype=ctx.sv_dtype,
        )
        return (_once(grad_params, "cuqml.get_state_batch", _STATE, params, grad_output),
                None, None)


def _use_cute_mega_sweep(all_sr, adj_real, n_qubits: int) -> bool:
    """Whether csrc/cute_bwdsweep.cu can drive the whole reverse sweep.

    A capability test, and only that: the kernels are ``float*``-typed, so the state must
    be fp32. There is no qubit bound — the sweep indexes in ``int64_t`` throughout — and no
    size floor, because whether this path is *faster* than the per-op one is measured per
    circuit in ``_tune_backward`` rather than assumed here.
    """
    return (_CUTE_AVAILABLE
            and all_sr.dtype == torch.float32
            and adj_real.dtype == torch.float32)


def _mega_types_host(compiled, gate_types):
    """CPU int32 mirror of the gate-type descriptor, cached on the circuit.

    cute_bwdsweep reads it on the HOST only (to pick which kernel to launch);
    caching keeps the sweep free of any per-call D2H, so it stays CUDA-graph
    legal.  The descriptor is circuit-constant, so one copy per circuit.
    """
    t = getattr(compiled, "_mega_types_host", None)
    if t is None:
        t = gate_types.detach().to("cpu", torch.int32).contiguous()
        compiled._mega_types_host = t
    return t


class _MegaInexpressible(NotImplementedError):
    """An op the fused sweep has no gate descriptor for."""


def _can_use_mega_backward(compiled, sv_dtype=None):
    """Whether the fused sweep *can* express this circuit — not whether it should.

    Two things it needs: a CuTe fp32 build, and a descriptor for every op. The second is
    asked of ``_get_mega_descriptors`` itself rather than of a list kept beside it, so the
    two cannot drift: what the builder cannot express is ineligible here, and refused by
    name if the sweep is reached anyway. What it costs is a separate question, answered by
    measurement in ``_tune_backward``, and what it *fits in* is answered in bytes by
    ``_feasible``. This used to carry ``12 <= n <= 14`` as well, which was neither: the
    kernel has no qubit bound, and the window was a memory budget written as a qubit
    count, blind to both the batch and the op count that actually set the size.
    """
    if not (_CUTE_AVAILABLE and sv_dtype in (None, torch.float32)):
        return False
    try:
        _get_mega_descriptors(compiled)
    except _MegaInexpressible:
        return False
    return True


def _get_mega_descriptors(compiled):
    """Get or build cached gate descriptors for mega-backward. Called once per circuit."""
    if hasattr(compiled, '_mega_desc'):
        return compiled._mega_desc

    from cuqml.core.kernels.mega_backward import (GATE_RX, GATE_RY, GATE_RZ,
                                                  GATE_CNOT_ADJ, GATE_CZ_ADJ,
                                                  GATE_FIXED_1Q, GATE_RZZ)
    _GT = {"RX": GATE_RX, "RY": GATE_RY, "RZ": GATE_RZ}

    # Build flat list of atomic gate descriptors (constant for fixed circuit)
    ops_list = []  # [(type, qubit, qubit1, param_idx, gdata[8])]

    def _refuse(what):
        # A skipped op is a sweep that runs and returns a gradient for a different
        # circuit, so anything without a descriptor stops here, by name.
        raise _MegaInexpressible(
            f"cuqml: the fused backward sweep has no descriptor for {what}; the other "
            f"backward strategies cover it, and _can_use_mega_backward routes there")

    def _add_parametric(gate_name, qubit, param_idx):
        if gate_name not in _GT:
            _refuse(f"a {gate_name} rotation")
        ops_list.append((_GT[gate_name], qubit, -1, param_idx, [0.0]*8))

    def _add_fixed_1q(q, gr, gi):
        gr_d, gi_d = gr.T, -gi.T
        gd = [gr_d[0,0].item(), gi_d[0,0].item(), gr_d[0,1].item(), gi_d[0,1].item(),
              gr_d[1,0].item(), gi_d[1,0].item(), gr_d[1,1].item(), gi_d[1,1].item()]
        ops_list.append((GATE_FIXED_1Q, q, -1, -1, gd))

    def _add_cnot(q0, q1):
        ops_list.append((GATE_CNOT_ADJ, q0, q1, -1, [0.0]*8))

    def _process_entry(entry):
        if isinstance(entry, ParametricGateOp):
            _add_parametric(entry.gate_name, entry.qubit, entry.param_indices[0])
        elif isinstance(entry, FusedSameWireOp):
            for gn, pi in entry.gates:
                _add_parametric(gn, entry.qubit, pi)
        else:
            _refuse(f"a {type(entry).__name__} in a parametric layer")

    def _process_op(op):
        if isinstance(op, ParametricGateOp):
            _add_parametric(op.gate_name, op.qubit, op.param_indices[0])
        elif isinstance(op, FusedSameWireOp):
            for gn, pi in op.gates:
                _add_parametric(gn, op.qubit, pi)
        elif isinstance(op, FusedSingleQubitLayer):
            for q in sorted(op.gates.keys()):
                _add_fixed_1q(q, *op.gates[q])
        elif isinstance(op, FusedCNOTLayer):
            ctrls = op.ctrl_qubits if isinstance(op.ctrl_qubits, list) else op.ctrl_qubits.tolist()
            tgts = op.tgt_qubits if isinstance(op.tgt_qubits, list) else op.tgt_qubits.tolist()
            for c, t in zip(ctrls, tgts):
                _add_cnot(c, t)
        elif isinstance(op, FusedParametricLayer):
            for entry in op.entries:
                _process_entry(entry)
        elif isinstance(op, TwoQubitOp):
            if op.param_indices or op.gate_name not in ("CNOT", "CZ"):
                _refuse(f"a {op.gate_name} two-qubit op")
            if op.gate_name == "CZ":
                ops_list.append((GATE_CZ_ADJ, op.qubit0, op.qubit1, -1, [0.0]*8))
            else:
                _add_cnot(op.qubit0, op.qubit1)
        elif isinstance(op, RZZOp):
            ops_list.append((GATE_RZZ, op.qubit0, op.qubit1, op.param_idx, [0.0]*8))
        else:
            _refuse(type(op).__name__)

    for op in compiled.kernel_ops:
        _process_op(op)

    compiled._mega_desc = ops_list
    return ops_list


def _mega_fixed_matrices(compiled, desc, device) -> list:
    """Each descriptor's forward matrix where it has a fixed one, built once per device.

    Indexed like ``desc``: ``(real, imag)`` for a CNOT, CZ or fixed single-qubit gate,
    None for the parametric ones, whose matrix depends on the angle. The single-qubit
    entries undo the adjoint the descriptor stores -- G = (G†)†, transpose and negate the
    imaginary part -- exactly as the replay used to on every call.
    """
    from cuqml.core.gates import GATES
    from cuqml.core.kernels.mega_backward import GATE_CNOT_ADJ, GATE_CZ_ADJ, GATE_FIXED_1Q

    cached = compiled.__dict__.get("_mega_fixed")
    if cached is not None and cached[0] == device:
        return cached[1]
    out = []
    for gt, q0, q1, pi, gd in desc:
        if gt == GATE_CNOT_ADJ:
            out.append(GATES["CNOT"].matrix_fn())
        elif gt == GATE_CZ_ADJ:
            out.append(GATES["CZ"].matrix_fn())
        elif gt == GATE_FIXED_1Q:
            gr_d = torch.tensor([[gd[0], gd[2]], [gd[4], gd[6]]], device=device)
            gi_d = torch.tensor([[gd[1], gd[3]], [gd[5], gd[7]]], device=device)
            out.append((gr_d.T, -gi_d.T))
        else:
            out.append(None)
    compiled.__dict__["_mega_fixed"] = (device, out)
    return out


def _pack_mega_backward(compiled, params, device, sv_dtype: torch.dtype | None = None):
    """Forward-execute circuit, store intermediate states, pack tensors for mega-backward.

    sv_dtype: storage dtype for the SV chain; None resolves to fp32, the only one.
    """
    from cuqml.core.kernels.mega_backward import (GATE_RX, GATE_RY, GATE_RZ,
                                                  GATE_CNOT_ADJ, GATE_CZ_ADJ,
                                                  GATE_FIXED_1Q, GATE_RZZ)

    desc = _get_mega_descriptors(compiled)
    _GT_NAMES = {GATE_RX: "RX", GATE_RY: "RY", GATE_RZ: "RZ"}
    n_qubits = compiled.n_qubits
    batch_size = params.shape[0]
    dim = 1 << n_qubits
    total = len(desc)

    buf_dtype = sv_dtype if sv_dtype is not None else torch.float32
    all_sr = torch.empty(total, batch_size, dim, device=device, dtype=buf_dtype)
    all_si = torch.empty(total, batch_size, dim, device=device, dtype=buf_dtype)
    sv = BatchedStateVector(n_qubits, batch_size, device=device, dtype=sv_dtype)

    # The replay below runs every gate once more, so anything it repeats per gate is paid
    # per gate per backward. A fixed gate's matrix is constant per circuit: built once and
    # kept on the device, rather than rebuilt from Python lists and copied over each time.
    # And the rotations read one transposed float64 copy of the angles, made once, so the
    # row each gets is already the contiguous float64 vector the rotation primitive
    # converts to -- where slicing a column per gate cost a copy and a conversion apiece.
    fixed = _mega_fixed_matrices(compiled, desc, device)
    rows = params.detach().t().to(torch.float64).contiguous()
    for ai, (gt, q0, q1, pi, gd) in enumerate(desc):
        all_sr[ai] = sv.real; all_si[ai] = sv.imag

        # Apply gate forward
        if gt in _GT_NAMES:
            apply_parametric_single_qubit_gate(sv.real, sv.imag, rows[pi], q0, n_qubits,
                                               _GT_NAMES[gt])
        elif gt == GATE_CNOT_ADJ or gt == GATE_CZ_ADJ:
            gr, gi = fixed[ai]
            apply_two_qubit_gate(sv.real, sv.imag, gr, gi, q0, q1, n_qubits)
        elif gt == GATE_FIXED_1Q:
            gr, gi = fixed[ai]
            apply_single_qubit_gate(sv.real, sv.imag, gr, gi, q0, n_qubits)
        elif gt == GATE_RZZ:
            p = params[:, pi].contiguous()
            apply_rzz(sv.real, sv.imag, p, q0, q1, n_qubits)
        else:
            # Passed over, the tape would hold the states of a circuit without the gate.
            raise NotImplementedError(
                f"cuqml: the fused backward sweep's replay has no kernel for gate "
                f"descriptor {gt}, so it cannot build the tape the sweep reads."
            )

    # Cache descriptor tensors (constant across training steps)
    if not hasattr(compiled, '_mega_tensors'):
        types, qubits, qubits1, pidxs, gdata = (list(c) for c in zip(*desc))
        compiled._mega_tensors = (
            torch.tensor(types, dtype=torch.int32, device=device),
            torch.tensor(qubits, dtype=torch.int32, device=device),
            torch.tensor(qubits1, dtype=torch.int32, device=device),
            torch.tensor(pidxs, dtype=torch.int32, device=device),
            torch.tensor(gdata, dtype=torch.float32, device=device),
        )
    gt, gq, gq1, gpi, gd = compiled._mega_tensors
    return (all_sr, all_si, gt, gq, gq1, gpi, gd)


def _backward_disjoint_parametric_layer(entries, state_before, adj_sv, params,
                                        grad_params, n_qubits):
    """Correct backward for a parametric layer whose entries target distinct qubits.

    Entries may be ParametricGateOp or FusedSameWireOp.
    Decomposes entries into "levels" (level k = the k-th sub-gate of each entry,
    all on distinct qubits), then processes levels in reverse with the corrected
    ``fused_parametric_backward`` (output-state gradient formula).  Accumulates
    gradients into ``grad_params`` and propagates ``adj_sv`` in place.

    The per-op sweep's step for a ``FusedParametricLayer``, which the ``full`` and
    ``checkpoint`` strategies run. ``mega`` defuses the layer into one entry per gate
    instead; where the tuning pass times both, ``_tune_backward`` refuses to go on if
    they disagree.
    """
    _GT = {"RX": 0, "RY": 1, "RZ": 2}

    max_depth = 1
    for entry in entries:
        if isinstance(entry, FusedSameWireOp):
            max_depth = max(max_depth, len(entry.gates))

    levels = [[] for _ in range(max_depth)]  # each: [(qubit, gate_type, param_idx)]
    for entry in entries:
        if isinstance(entry, ParametricGateOp):
            levels[0].append((entry.qubit, _GT[entry.gate_name], entry.param_indices[0]))
        elif isinstance(entry, FusedSameWireOp):
            for level_idx, (gn, pi) in enumerate(entry.gates):
                if level_idx < max_depth:
                    levels[level_idx].append((entry.qubit, _GT[gn], pi))
        else:
            # Left out of every level, it would be left out of the gradient too.
            raise NotImplementedError(
                f"cuqml: the adjoint sweep has no step for {type(entry).__name__} in a "
                f"parametric layer; its entries are ParametricGateOp and FusedSameWireOp."
            )

    # Forward: apply levels sequentially, save state before each.
    level_states = [None] * max_depth
    sv_cur = state_before.clone()
    for lv in range(max_depth):
        level_states[lv] = sv_cur.clone()
        for qubit, gate_type, pidx in levels[lv]:
            gn = ["RX", "RY", "RZ"][gate_type]
            p = params[:, pidx].contiguous()
            apply_parametric_single_qubit_gate(
                sv_cur.real, sv_cur.imag, p, qubit, n_qubits, gn)
    del sv_cur

    # Backward: process levels in reverse, fused kernel per level.
    for lv in range(max_depth - 1, -1, -1):
        level = levels[lv]
        if not level:
            continue
        sv_lv = level_states[lv]
        if len(level) >= 2:
            params_list = [params[:, pi].contiguous() for _, _, pi in level]
            qubits_list = [q for q, _, _ in level]
            types_list = [gt for _, gt, _ in level]
            grads = fused_parametric_backward(
                sv_lv.real, sv_lv.imag,
                adj_sv.real, adj_sv.imag,
                params_list, qubits_list, types_list,
                n_qubits,
            )
            for gi, (_, _, pidx) in enumerate(level):
                grad_params[:, pidx] += grads[gi]
        else:
            qubit, gate_type, pidx = level[0]
            gn = ["RX", "RY", "RZ"][gate_type]
            sub_op = ParametricGateOp(gn, qubit, [pidx])
            grad_p = _compute_grad_and_adjoint(sv_lv, adj_sv, sub_op, params, n_qubits)
            grad_params[:, pidx] += grad_p
        del level_states[lv]


# ── choosing a backward path ────────────────────────────────────────────────
#
# Three ways to run the same reverse sweep, differing only in how many copies of the state
# they keep alive and who drives the loop:
#
#   mega        the whole sweep driven from C++, one launch per gate, no Python re-entry.
#               Holds a tape of every intermediate, and *defuses* the circuit to build it —
#               a fused layer becomes one entry per gate — so it trades the compiler's
#               fusion for the dispatch it removes.
#   full        the per-op sweep with the state before every op stored. One forward pass.
#   checkpoint  the per-op sweep keeping sqrt(ops) checkpoints and recomputing each segment.
#               The floor: it fits whenever anything does.
#
# Which is fastest depends on the machine's launch overhead against its bandwidth, so it is
# measured once per circuit and cached rather than encoded as a size. What each *costs in
# memory* is exact and known ahead of time, so that part is arithmetic, not a guess.

_STRATEGIES = ("mega", "full", "checkpoint")


#: States live at any moment beyond the ones a strategy stores: the adjoint, the state the
#: forward is currently building, and one temporary that the diagonal-layer branches clone.
#: Counted so "fits" means fits with the sweep actually running, not just its tape.
_WORKING_STATES = 3


def _strategy_states(compiled: CompiledCircuit, strategy: str) -> int:
    """How many full states of the circuit's shape a strategy keeps alive."""
    num_ops = len(compiled.kernel_ops)
    if strategy == "mega":
        stored = len(_get_mega_descriptors(compiled))   # the tape, one entry per gate
    elif strategy == "full":
        stored = num_ops
    elif strategy == "checkpoint":
        k = max(1, int(max(1, num_ops) ** 0.5))         # sqrt checkpoints + one segment
        stored = 2 * k + 1
    else:
        raise KeyError(f"_strategy_states: unknown strategy {strategy!r}")
    return stored + _WORKING_STATES


def _chunk_for(compiled: CompiledCircuit, strategy: str, batch: int,
               sv_dtype: torch.dtype | None) -> int:
    """The largest batch slice this strategy can hold *right now*.

    Re-derived per call rather than cached beside the choice: free memory moves under a
    running process, and a slice size that fitted when the circuit was first tuned is not
    a slice size that fits later.
    """
    itemsize = (sv_dtype or DTYPE).itemsize
    chunk = memory.largest_chunk(_strategy_states(compiled, strategy),
                                 compiled.n_qubits, batch, itemsize)
    return max(1, chunk) if strategy == "checkpoint" else chunk


def _feasible(compiled: CompiledCircuit, batch: int,
              sv_dtype: torch.dtype | None) -> list[str]:
    """The strategies worth considering at this batch — those that fit it outright.

    Fitting *outright* is the bar, not fitting *somehow*. A strategy that only fits by
    being sliced is already at the edge of memory, and putting it in contention means
    allocating its footprint just to time it — which fills the caching allocator and
    leaves every later call fighting fragmentation, for a path that pays extra passes to
    get there. Measured on this hardware, admitting a sliced candidate cost two orders of
    magnitude in steady state for a single-digit-percent best case.

    When nothing fits outright, ``checkpoint`` runs sliced: it is the floor, and slicing
    is what lets an oversized batch run at all.
    """
    out: list[str] = []
    for name in _STRATEGIES:
        if name == "mega" and not _can_use_mega_backward(compiled, sv_dtype):
            continue
        if _chunk_for(compiled, name, batch, sv_dtype) >= batch:
            out.append(name)
    return out or ["checkpoint"]


def _run_mega(compiled, params, adj_sv, grad_params, sv_dtype) -> None:
    """The whole reverse sweep in C++, off a tape of every intermediate state."""
    (all_sr, all_si, gt, gq, gq1, gpi, gd) = _pack_mega_backward(
        compiled, params, params.device, sv_dtype=sv_dtype,
    )
    # _can_use_mega_backward established the kernel applies; re-check on the realised
    # tensors so a dtype surprise fails loudly rather than silently taking a path that
    # no longer exists.
    if not _use_cute_mega_sweep(all_sr, adj_sv.real, compiled.n_qubits):
        raise NotImplementedError(
            "mega backward sweep selected but the CuTe kernel declined "
            f"(dtype {all_sr.dtype}, n={compiled.n_qubits}); no unaccelerated mega "
            "sweep is shipped."
        )
    cute_mega_backward_sweep(
        all_sr, all_si, adj_sv.real, adj_sv.imag,
        params, grad_params, _mega_types_host(compiled, gt),
        gt, gq, gq1, gpi, gd, compiled.n_qubits,
    )


def _run_chunked(strategy: str, chunk: int, compiled, params, adj_sv, grad_params,
                 sv_dtype) -> None:
    """Run ``strategy`` over batch slices of at most ``chunk`` rows.

    Exact, not an approximation: no reduction crosses the batch — the sweep kernel indexes
    ``grad_params`` per row — and a row slice of a contiguous ``(batch, dim)`` state is
    itself contiguous, so the slices write straight into the caller's buffers.
    """
    batch = params.shape[0]
    chunk = max(1, chunk)          # a row at a time is the smallest slice there is
    runner = _run_mega if strategy == "mega" else _run_per_op
    extra = () if strategy == "mega" else (strategy == "full",)

    if chunk >= batch:
        runner(compiled, params, adj_sv, grad_params, sv_dtype, *extra)
        return
    for lo in range(0, batch, chunk):
        hi = min(lo + chunk, batch)
        rows = BatchedStateVector.from_real_imag(
            adj_sv.real[lo:hi], adj_sv.imag[lo:hi], compiled.n_qubits)
        runner(compiled, params[lo:hi], rows, grad_params[lo:hi], sv_dtype, *extra)


#: Timed runs per candidate. Run-to-run variance on a thermally-limited GPU reaches 2x for
#: the same work, so one sample would pick a winner by luck; the minimum of a few is the
#: cost without the noise, and the extra runs are paid once per circuit.
_TUNE_RUNS = 2

#: A strategy has to earn the memory it costs. Candidates are tried cheapest-first and a
#: hungrier one wins only by this margin, so a noise-level lead never buys a larger
#: footprint. Measured on this hardware the three sit within a few percent of each other on
#: fused circuits — well inside the run-to-run spread — which is exactly the case this
#: guards: without it the sweep would trade real memory for an imaginary win.
_TUNE_MARGIN = 0.10


def _tune_backward(compiled, params, adj_sv, grad_params, sv_dtype,
                   candidates: list[str]) -> str:
    """Time each candidate, apply the fastest one's result, and return the winner.

    The fused sweep buys a Python-free backward at the price of the compiler's fusion, and
    which side of that trade wins is a property of the machine, not of the circuit — so it
    is measured here instead of assumed. Every candidate computes the same gradient, so
    the tuning pass doubles as a cross-check and refuses to continue if two paths disagree
    by more than fp32 accumulation explains.
    """
    batch = params.shape[0]
    best: tuple[float, str, torch.Tensor, BatchedStateVector] | None = None
    reference: torch.Tensor | None = None
    results: list[tuple[str, torch.Tensor]] = []

    # Cheapest in memory first, so the margin below is always asking "is the hungrier one
    # worth it?" rather than the reverse.
    candidates = sorted(candidates, key=lambda s: _strategy_states(compiled, s))

    for name in candidates:
        chunk = _chunk_for(compiled, name, batch, sv_dtype)
        if chunk < 1:
            continue      # memory tightened since _feasible; this one no longer fits
        fastest = math.inf
        trial_adj = trial_grad = None
        for _ in range(_TUNE_RUNS):
            trial_adj = adj_sv.clone()
            trial_grad = torch.zeros_like(grad_params)
            torch.cuda.synchronize()
            started = time.perf_counter()
            _run_chunked(name, chunk, compiled, params, trial_adj, trial_grad, sv_dtype)
            torch.cuda.synchronize()
            fastest = min(fastest, time.perf_counter() - started)

        results.append((name, trial_grad))
        if reference is None:
            reference = trial_grad
        else:
            worst = float((trial_grad - reference).abs().max())
            scale = max(1.0, float(reference.abs().max()))
            if worst > 1e-3 * scale:
                # Name both sides and neither as the culprit. The first candidate is the
                # cheapest in memory, not the trustworthy one, and saying "X differs from
                # the first" points at X when the first is just as likely to be wrong --
                # which is exactly how it read when `full` returned zeros and `mega` was
                # blamed for disagreeing with them.
                summary = "; ".join(
                    f"{n}={g.abs().max().item():.6e}" for n, g in results)
                raise RuntimeError(
                    f"cuqml: backward strategies disagree by {worst:.3e} against a scale "
                    f"of {scale:.3e} — {name!r} against {results[0][0]!r}. They compute "
                    f"the same gradient, so at least one is wrong; largest |grad| per "
                    f"strategy: {summary}."
                )
        if best is None or fastest < best[0] * (1.0 - _TUNE_MARGIN):
            best = (fastest, name, trial_grad, trial_adj)

    if best is None:
        # Every candidate stopped fitting mid-tune. The floor always runs, so take it.
        _run_chunked("checkpoint", _chunk_for(compiled, "checkpoint", batch, sv_dtype),
                     compiled, params, adj_sv, grad_params, sv_dtype)
        return "checkpoint"

    _, name, winning_grad, winning_adj = best
    grad_params += winning_grad
    adj_sv.real.copy_(winning_adj.real)
    adj_sv.imag.copy_(winning_adj.imag)
    # Hand the losers' buffers back to the driver. Tuning allocates every candidate's
    # footprint, and leaving that in the caching allocator makes each later call — which
    # only ever needs the winner's — contend with a full, fragmented pool.
    torch.cuda.empty_cache()
    return name


def _adjoint_backward_sweep(
    compiled: CompiledCircuit,
    params: torch.Tensor,
    adj_sv: BatchedStateVector,
    grad_params: torch.Tensor,
    sv_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Propagate the adjoint through the circuit in reverse, accumulating gradients.

    Mutates ``adj_sv`` in place and accumulates into ``grad_params``. Which of the three
    strategies above runs is decided by what fits, then by what measures fastest, and the
    choice is cached on the compiled circuit per ``(batch, dtype)``.
    """
    batch = params.shape[0]
    key = (batch, sv_dtype)
    cache = compiled.__dict__.setdefault("_backward_choice", {})
    chosen = cache.get(key)

    if chosen is None:
        candidates = _feasible(compiled, batch, sv_dtype)
        if len(candidates) > 1:
            # The tuning pass applies the winner's result, so there is nothing left to run.
            cache[key] = _tune_backward(compiled, params, adj_sv, grad_params,
                                        sv_dtype, candidates)
            return grad_params
        chosen = cache[key] = candidates[0]

    chunk = _chunk_for(compiled, chosen, batch, sv_dtype)
    if chunk < 1:
        # Memory has tightened since this circuit was tuned and the choice no longer holds
        # even one row. Drop to the floor rather than fail: it is the same gradient.
        chosen, chunk = "checkpoint", _chunk_for(compiled, "checkpoint", batch, sv_dtype)
    _run_chunked(chosen, chunk, compiled, params, adj_sv, grad_params, sv_dtype)
    return grad_params


def _run_per_op(compiled, params, adj_sv, grad_params, sv_dtype,
                full_storage: bool) -> torch.Tensor:
    """The general reverse sweep, one Python step per compiled op.

    ``full_storage`` keeps the state before every op, so the backward is a single pass;
    otherwise sqrt-spaced checkpoints are kept and each segment is recomputed on the way
    back, trading roughly one extra forward pass for O(sqrt) memory.
    """
    n_qubits = compiled.n_qubits
    batch_size = params.shape[0]
    ops = compiled.kernel_ops
    num_ops = len(ops)

    if full_storage:
        all_states = []
        sv = BatchedStateVector(n_qubits, batch_size, device=params.device, dtype=sv_dtype)
        for op in ops:
            all_states.append(sv.clone())
            compiled._apply_single_op(sv, op, params)

        def _get_state_before(idx):
            return all_states[idx]
    else:
        k = max(1, int(max(1, num_ops) ** 0.5))
        checkpoints: dict[int, BatchedStateVector] = {}
        sv = BatchedStateVector(n_qubits, batch_size, device=params.device, dtype=sv_dtype)
        checkpoints[0] = sv.clone()
        for i, op in enumerate(ops):
            compiled._apply_single_op(sv, op, params)
            if (i + 1) % k == 0:
                checkpoints[i + 1] = sv.clone()

        seg_cache: dict[int, BatchedStateVector] = {}
        seg_start = -1

        def _ensure_segment(idx):
            nonlocal seg_cache, seg_start
            cp = (idx // k) * k
            if seg_start != cp:
                seg_cache = {}
                sv_seg = checkpoints[cp].clone()
                for j in range(cp, min(cp + k, num_ops)):
                    seg_cache[j] = sv_seg.clone()
                    compiled._apply_single_op(sv_seg, ops[j], params)
                seg_start = cp

        def _get_state_before(idx):
            _ensure_segment(idx)
            return seg_cache[idx]

    # Backward sweep
    for i in range(num_ops - 1, -1, -1):
        op = ops[i]

        if isinstance(op, FusedDiagonalLayer):
            # All diagonal gates commute, so every edge's gradient comes out of a
            # single pass over the layer output -- no Python loop over edges.
            state_before = _get_state_before(i)
            state_after = state_before.clone()
            compiled._apply_single_op(state_after, op, params)
            if op.edge_qubits.device != state_after.device:
                op.edge_qubits = op.edge_qubits.to(state_after.device)
            from cuqml.core.kernels.fused_diagonal import apply_fused_diagonal_backward
            grad_edges = apply_fused_diagonal_backward(
                state_after.real, state_after.imag,
                adj_sv.real, adj_sv.imag,
                op.edge_qubits, n_qubits,
            )  # (n_edges, batch)
            for ei, entry in enumerate(op.entries):
                grad_params[:, entry.param_idx] += grad_edges[ei]
            del state_after, grad_edges
            # Adjoint: apply D† via individual RZZ adjoints (they commute)
            _apply_gate_adjoint(adj_sv.real, adj_sv.imag, op, params, n_qubits)
            continue


        elif isinstance(op, FusedCNOTLayer):
            _apply_gate_adjoint(adj_sv.real, adj_sv.imag, op, params, n_qubits)
            continue

        elif isinstance(op, FusedParametricLayer):
            # Decompose the entries into levels of gates on distinct qubits and take
            # each level against the layer output, where a rotation's derivative is its
            # own generator.
            state_before = _get_state_before(i)
            _backward_disjoint_parametric_layer(
                op.entries, state_before, adj_sv, params, grad_params, n_qubits,
            )
            continue

        elif isinstance(op, FusedSameWireOp):
            # N rotations on one wire, and each one's gradient is taken against the state
            # in front of IT, not in front of the run -- so walk the run forward once to
            # build those, then take them in reverse, which is the order the adjoint
            # travels. Without this branch the run fell through to the propagation below
            # and every parameter in it came back with a zero gradient.
            state_before = _get_state_before(i)
            fronts = [state_before]
            for gate_name, param_idx in op.gates[:-1]:
                nxt = fronts[-1].clone()
                apply_parametric_single_qubit_gate(
                    nxt.real, nxt.imag, params[:, param_idx].contiguous(),
                    op.qubit, n_qubits, gate_name)
                fronts.append(nxt)
            for (gate_name, param_idx), front in zip(reversed(op.gates), reversed(fronts)):
                sub_op = ParametricGateOp(gate_name, op.qubit, [param_idx])
                grad_params[:, param_idx] += _compute_param_grad(
                    front, adj_sv, sub_op, params, n_qubits)
                _apply_gate_adjoint(adj_sv.real, adj_sv.imag, sub_op, params, n_qubits)
            continue

        elif isinstance(op, RZZOp):
            state_before = _get_state_before(i)
            # Propagate first, then take the gradient. Diagonal factors commute, so the
            # gradient against the already-propagated adjoint is the same number — and it
            # is one read-only pass over the state instead of replaying the gate.
            _apply_gate_adjoint(adj_sv.real, adj_sv.imag, op, params, n_qubits)
            grad_params[:, op.param_idx] += _compute_rzz_grad(
                state_before, adj_sv, op, params, n_qubits)
            continue

        if isinstance(op, ParametricGateOp):
            state_before = _get_state_before(i)

            # Whatever the gate's name: _compute_param_grad refuses by name one it has no
            # kernel for, where a test for the names here left it with no gradient at all.
            grad_p = _compute_param_grad(
                state_before, adj_sv, op, params, n_qubits,
            )
            grad_params[:, op.param_indices[0]] += grad_p
        elif isinstance(op, FusedCPHASELayer):
            # Same shape as FusedDiagonalLayer: diagonal, so every edge's
            # gradient can be read off the layer OUTPUT in one pass.
            state_before = _get_state_before(i)
            state_after = state_before.clone()
            compiled._apply_single_op(state_after, op, params)
            _cphase_layer_grad(op, state_after, adj_sv, grad_params, n_qubits)
            del state_after
            _apply_gate_adjoint(adj_sv.real, adj_sv.imag, op, params, n_qubits)
            continue

        elif isinstance(op, TwoQubitOp) and op.param_indices:
            # A controlled rotation: ∂E/∂θ = Re ⟨adj | dG/dθ | state_before⟩, in
            # one pass over the pairs the control admits.
            state_before = _get_state_before(i)
            grad_p = _compute_two_qubit_param_grad(
                state_before, adj_sv, op, params, n_qubits,
            )
            grad_params[:, op.param_indices[0]] += grad_p

        elif isinstance(op, MultiControlledRotationOp):
            # A rotation under any control set: the gradient, as for the controlled
            # rotation above, and the adjoint carried back through G† in the same pass.
            state_before = _get_state_before(i)
            grad_params[:, op.param_idx] += cute_rotation_gradient(
                state_before.real, state_before.imag, adj_sv.real, adj_sv.imag,
                params[:, op.param_idx].reshape(-1, 1).double().contiguous(), 0,
                op.gate_name, op.target, n_qubits, controls=op.controls,
                control_states=op.control_states, propagate=True).to(grad_params.dtype)
            continue

        # Propagate adjoint backward through this gate
        _apply_gate_adjoint(adj_sv.real, adj_sv.imag, op, params, n_qubits)

    return grad_params


def execute(
    params: torch.Tensor,
    circuit: Circuit | CompiledCircuit,
    measurements: list[MeasurementSpec] | list[tuple[str, int]] | None = None,
    dtype: torch.dtype | None = None,
    diff_method: str = "adjoint",
    shift_rules: list[int] | None = None,
    *,
    what: str,
) -> torch.Tensor:
    """Expectation values on the state vector, differentiable in ``params``.

    Internal: the state-vector path of ``cuqml.observe_batch`` and ``cuqml.TorchLayer``,
    which reach it through ``_term_values`` once a CUDA-Q kernel has been captured.
    ``cuqml.get_state_batch`` does not come through here -- it runs
    :class:`StateFunction` -- and neither does ``cuqml-tensornet``, whose network takes
    its own expectations.

    Args:
        params: (batch, num_params) CUDA tensor.
        circuit: Circuit or CompiledCircuit.
        measurements: list of MeasurementSpec or (basis, qubit) tuples.
            Defaults to Z measurement on all qubits.
        dtype: State vector storage dtype: ``torch.float32`` (option fp32) or
            ``torch.float64`` (fp64). ``None`` (default) resolves to float32.
        diff_method: ``"adjoint"`` (default) or ``"parameter-shift"``. Both are exact and
            return the same gradient; they differ in how they get it and in what that
            costs. ``"parameter-shift"`` needs ``shift_rules``, the per-slot term count
            from :func:`cuqml.core.gates.shift_terms`.
        what: The public call this serves, which a refusal names.

    Returns:
        (batch, num_measurements) expectation values
    """
    compiled = compile_circuit(circuit) if isinstance(circuit, Circuit) else circuit

    if measurements is None:
        measurements = [MeasurementSpec("Z", q) for q in range(compiled.n_qubits)]
    else:
        # Accept MeasurementSpec, a (basis, qubit) tuple or PauliString. A tuple
        # becomes a MeasurementSpec; anything else reaches _measure_sv, which
        # refuses an unknown type by name.
        measurements = [
            m if not isinstance(m, tuple) else MeasurementSpec(m[0], m[1])
            for m in measurements
        ]

    if dtype is None:
        from cuqml.core.state import DTYPE
        sv_dtype = DTYPE
    else:
        sv_dtype = dtype

    require_diff_method(diff_method)
    if diff_method == "adjoint":
        return AdjointFunction.apply(params, compiled, measurements, what, sv_dtype)
    if shift_rules is None:
        raise ValueError(
            "cuqml: diff_method='parameter-shift' needs shift_rules, the per-slot term "
            "count. It is a property of the gates, so it comes from "
            "cuqml.core.gates.shift_terms, gate by gate."
        )
    itemsize = torch.tensor([], dtype=sv_dtype).element_size()
    return ShiftFunction.apply(
        params,
        partial(_expectations_no_grad, compiled=compiled, measurements=measurements,
                dtype=sv_dtype, what=what),
        partial(_sv_shift_rows, what, compiled.n_qubits, itemsize),
        shift_rules,
        what,
    )


#: How a gradient can be taken, as ``diff_method`` names it.
DIFF_METHODS = ("adjoint", "parameter-shift")


def require_diff_method(diff_method: str) -> None:
    """Refuse, by name, a ``diff_method`` that neither engine has."""
    if diff_method not in DIFF_METHODS:
        raise ValueError(
            f"cuqml: unknown diff_method {diff_method!r}. Valid values are 'adjoint' "
            f"(exact, one sweep for the whole batch) and 'parameter-shift' (exact, the "
            f"algorithm a device runs)."
        )
