"""Backward for a layer of parametric gates on distinct qubits.

The hottest op in the adjoint sweep: any circuit with a layer of rotations on distinct
wires goes through it once per layer, and sqrt-checkpointing routes through it again at
larger n. One CuTe kernel covers all three of its steps.
"""
from __future__ import annotations


def fused_parametric_backward(
    state_before_real,
    state_before_imag,
    adj_real,
    adj_imag,
    params_list,
    qubits,
    gate_types,
    n_qubits,
):
    """Backward for a layer of parametric gates on DISTINCT qubits.

    Gates in a level commute, so the layer is ``U = prod_j G_j`` with output
    ``phi = U |state_before>``; for gate ``q`` the gradient is

        d/dtheta_q = Re< lambda | (dG_q/dtheta) G_q^dag | phi >.

    Returns an ``(n_gates, batch)`` gradient tensor and propagates ``adj_real`` /
    ``adj_imag`` in place to ``(prod_j G_j)^dag adj``.

    Deferred imports: ``cuqml.core.compiler`` imports this module, so a top-level
    import of it would be circular.
    """
    import torch

    n_gates = len(qubits)
    if n_gates == 0:
        return torch.zeros(0, state_before_real.shape[0],
                           device=state_before_real.device, dtype=state_before_real.dtype)

    from cuqml.cute.ops import cached_const, cute_fused_parametric_backward

    return cute_fused_parametric_backward(
        state_before_real, state_before_imag, adj_real, adj_imag,
        torch.stack(list(params_list), dim=1).contiguous(),
        # cached_const, not torch.tensor: rebuilding both int32 descriptors
        # measured ~13.7 us against a ~30 us kernel.
        cached_const(tuple(qubits), torch.int32, state_before_real.device),
        cached_const(tuple(gate_types), torch.int32, state_before_real.device),
        n_qubits,
    )
