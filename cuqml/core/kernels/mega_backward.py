"""Gate tags for the fused adjoint sweep.

``core.autograd`` compares against these when deciding whether a circuit can be
expressed as a mega sweep, and packs them into the descriptor the sweep reads. The
sweep itself is ``cute_mega_backward_sweep``.
"""
from __future__ import annotations

GATE_RX = 0
GATE_RY = 1
GATE_RZ = 2
GATE_CNOT_ADJ = 3
GATE_CZ_ADJ = 4
GATE_FIXED_1Q = 5
GATE_RZZ = 6
