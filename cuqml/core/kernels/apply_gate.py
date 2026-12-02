"""Gate application: the names the adjoint sweep calls, forwarded to their kernels.

Dispatch only, not an implementation. There is no second path to choose between — the
CuTe kernels are the kernels — so each name here is a thin adapter that puts its
arguments in the shape the primitive takes. A state of the wrong dtype or layout is
refused by name at the kernel boundary rather than converted.

``core.autograd`` binds these into its own namespace at import time and the reverse
sweep calls them directly; ``_pack_mega_backward`` in particular replays the whole
forward pass through them.

The gradient-specific ops live next door in ``fused_parametric.py``.
"""
from __future__ import annotations


def apply_parametric_single_qubit_gate(real, imag, params, target_qubit, n_qubits,
                                       gate_name):
    """RX/RY/RZ with a per-sample angle, applied in place."""
    from cuqml.cute.ops import cute_apply_parametric_single_qubit_gate

    cute_apply_parametric_single_qubit_gate(real, imag, params, target_qubit,
                                            n_qubits, gate_name)


def apply_single_qubit_gate(real, imag, gate_real, gate_imag, target_qubit, n_qubits):
    """A fixed 2x2 on one qubit, applied in place."""
    from cuqml.cute.ops import cute_apply_dense

    cute_apply_dense(real, imag, gate_real, gate_imag, [target_qubit], n_qubits)


def apply_rzz(real, imag, params, qubit0, qubit1, n_qubits):
    """``exp(-i gamma/2 Z Z)`` on a qubit pair, applied in place."""
    from cuqml.cute.ops import cute_apply_rzz

    cute_apply_rzz(real, imag, params, qubit0, qubit1, n_qubits)


def apply_two_qubit_gate(real, imag, gate_real, gate_imag, qubit0, qubit1, n_qubits,
                         gate_type=0):
    """A fixed 4x4 on two qubits, applied in place."""
    from cuqml.cute.ops import cute_apply_two_qubit_gate

    cute_apply_two_qubit_gate(real, imag, gate_real, gate_imag, qubit0, qubit1,
                              n_qubits, gate_type)


def apply_ccx(real, imag, q0, q1, q2, n_qubits):
    """Toffoli, applied in place."""
    from cuqml.cute.ops import cute_apply_ccx

    cute_apply_ccx(real, imag, q0, q1, q2, n_qubits)


def apply_ccz(real, imag, q0, q1, q2, n_qubits):
    """CCZ, applied in place."""
    from cuqml.cute.ops import cute_apply_ccz

    cute_apply_ccz(real, imag, q0, q1, q2, n_qubits)
