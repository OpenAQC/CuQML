"""Gradient of a diagonal (RZZ / CPHASE) layer.

A diagonal gate's derivative is the gate itself times the edge weight, so every edge's
gradient comes from one pass over the layer output -- no per-edge replay of the layer.
"""
from __future__ import annotations


def apply_fused_diagonal_backward(state_real, state_imag, adj_real, adj_imag,
                                  edge_qubits, n_qubits, kind: str = "rzz"):
    """``dE/dtheta_e`` for every edge, as ``(n_edges, batch)``.

    ``state_real``/``state_imag`` are the layer's **output**: against it the derivative
    of a diagonal gate is the gate itself times the edge weight.
    """
    from cuqml.cute.ops import cute_diagonal_gradient

    return cute_diagonal_gradient(state_real, state_imag, adj_real, adj_imag,
                                  edge_qubits, n_qubits, kind).T.contiguous()
