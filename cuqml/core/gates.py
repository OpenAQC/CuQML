"""Gate matrices the host materialises.

The state vector builds a rotation in registers from its angle inside the kernel, so
for it the host builds only the rest: a fixed single-qubit gate, because the compiler
multiplies runs of them together into one 2x2 and hands the product to a fused layer; a
fixed two-qubit gate, whose 4x4 is cached at compile time and whose adjoint the reverse
sweep transposes; and the single-qubit gates the multi-controlled path applies under an
arbitrary control set. Each of those is returned as a ``(real, imag)`` pair of 2-D
tensors.

The tensor network has no registers to build anything in: every gate is a tensor. It
takes the fixed gates from the registry below and the parametric ones from
``parametric``, one matrix per row of an angle block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class GateInfo:
    name: str
    n_qubits: int
    n_params: int
    matrix_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]


#: Gate matrices are circuit description, not state storage, so they are built exactly.
#: A constant like ``1/sqrt(2)`` then enters the circuit at full precision and each
#: primitive narrows it to the state's own dtype at the point of use — rather than the
#: circuit itself capping every precision at fp32.
_DTYPE = torch.float64

INV_SQRT2 = 1.0 / math.sqrt(2.0)


# -- Fixed single-qubit gates --


def _h_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([[INV_SQRT2, INV_SQRT2], [INV_SQRT2, -INV_SQRT2]], dtype=_DTYPE)
    i = torch.zeros(2, 2, dtype=_DTYPE)
    return r, i


def _x_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=_DTYPE)
    i = torch.zeros(2, 2, dtype=_DTYPE)
    return r, i


def _y_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.zeros(2, 2, dtype=_DTYPE)
    i = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=_DTYPE)
    return r, i


def _z_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=_DTYPE)
    i = torch.zeros(2, 2, dtype=_DTYPE)
    return r, i


def _s_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=_DTYPE)
    i = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=_DTYPE)
    return r, i


def _t_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([[1.0, 0.0], [0.0, INV_SQRT2]], dtype=_DTYPE)
    i = torch.tensor([[0.0, 0.0], [0.0, INV_SQRT2]], dtype=_DTYPE)
    return r, i


def _sdg_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    """S† = diag(1, -i)."""
    r = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=_DTYPE)
    i = torch.tensor([[0.0, 0.0], [0.0, -1.0]], dtype=_DTYPE)
    return r, i


def _tdg_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    """T† = diag(1, e^{-iπ/4})."""
    r = torch.tensor([[1.0, 0.0], [0.0, INV_SQRT2]], dtype=_DTYPE)
    i = torch.tensor([[0.0, 0.0], [0.0, -INV_SQRT2]], dtype=_DTYPE)
    return r, i


# -- Fixed two-qubit gates --
# Convention: 4x4 in computational basis {|00>, |01>, |10>, |11>}


def _cnot_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=_DTYPE)
    i = torch.zeros(4, 4, dtype=_DTYPE)
    return r, i


def _cz_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1],
    ], dtype=_DTYPE)
    i = torch.zeros(4, 4, dtype=_DTYPE)
    return r, i


def _swap_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.tensor([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=_DTYPE)
    i = torch.zeros(4, 4, dtype=_DTYPE)
    return r, i


# -- Gate registry --
#
# Parametric gates are absent by construction: the state vector builds RX/RY/RZ/U3 and
# the controlled rotations from their angle inside the kernel, and the tensor network
# takes them from `parametric` below. CCX/CCZ are applied as a controlled 2x2 under two
# controls rather than as an 8x8. None of them has a fixed matrix to register.

GATES: dict[str, GateInfo] = {
    "H": GateInfo("H", 1, 0, _h_matrix),
    "X": GateInfo("X", 1, 0, _x_matrix),
    "Y": GateInfo("Y", 1, 0, _y_matrix),
    "Z": GateInfo("Z", 1, 0, _z_matrix),
    "S": GateInfo("S", 1, 0, _s_matrix),
    "Sdg": GateInfo("Sdg", 1, 0, _sdg_matrix),
    "T": GateInfo("T", 1, 0, _t_matrix),
    "Tdg": GateInfo("Tdg", 1, 0, _tdg_matrix),
    "CNOT": GateInfo("CNOT", 2, 0, _cnot_matrix),
    "CZ": GateInfo("CZ", 2, 0, _cz_matrix),
    "SWAP": GateInfo("SWAP", 2, 0, _swap_matrix),
}


# -- Parametric gates, one matrix per row --
#
# CUDA-Q's definitions exactly, global phase included: under a control a phase is no
# longer global, so r1 is diag(1, e^{ix}) here and never rz(x), its equal up to one.
#
#   rx(t)       exp(-i t X / 2)
#   ry(t)       exp(-i t Y / 2)
#   rz(t)       diag(e^{-it/2}, e^{it/2})
#   r1(l)       diag(1, e^{il})
#   u3(t, p, l) [[cos(t/2), -e^{il} sin(t/2)], [e^{ip} sin(t/2), e^{i(p+l)} cos(t/2)]]

#: Parametric gate -> its angle count, and whether its matrix is diagonal.
PARAMETRIC: dict[str, tuple[int, bool]] = {
    "rx": (1, False), "ry": (1, False), "rz": (1, True), "r1": (1, True),
    "u3": (3, False),
}

#: Parametric gate -> which of its angles turns a rotation, generated by a Pauli over two
#: (eigenvalues +-1/2), rather than a phase, generated by |1><1| (eigenvalues 0 and 1).
#: u3(t, p, l) is r1(p) ry(t) r1(l), so only its first angle is a rotation. Measured on
#: the state vector: under one control the two rules agree to 1e-10 on a phase, and differ
#: by up to 4.9e-02 on a rotation.
_ROTATION_ANGLES: dict[str, tuple[bool, ...]] = {
    "rx": (True,), "ry": (True,), "rz": (True,), "r1": (False,),
    "u3": (True, False, False),
}


def shift_terms(kind: str, controls: int) -> tuple[int, ...]:
    """How many shifted evaluations each of ``kind``'s angles needs under ``controls``
    controls: 2 or 4, in angle order.

    A statement about the gates, so it lives with them rather than with whichever engine
    asks. An angle's rule follows its generator's eigenvalues. Uncontrolled, every angle
    here has two, so two terms are exact. A control projects the generator onto its
    |1...1> and adds the eigenvalue 0: a rotation's {0, +-1/2} then has two frequencies
    and needs four terms, where a phase's {0, 1} still has one and needs two.
    """
    rotations = _ROTATION_ANGLES.get(kind.lower())
    if rotations is None or len(rotations) != PARAMETRIC[kind.lower()][0]:
        raise KeyError(f"shift_terms: no shift rule for gate {kind!r}; expected one of "
                       f"{sorted(_ROTATION_ANGLES)}")
    return tuple(4 if controls and rotation else 2 for rotation in rotations)


def parametric(kind: str, angles: torch.Tensor) -> torch.Tensor:
    """``kind``'s matrix for each row of ``angles``, ``(batch, n_params)``.

    Complex, at the precision of ``angles``: ``(batch, 2, 2)``, or ``(batch, 2)`` -- the
    diagonal -- for a gate whose matrix is diagonal. Differentiable in ``angles``.
    """
    if kind == "r1":
        lam = angles[:, 0]
        return torch.stack([torch.ones_like(lam), torch.cos(lam)], -1) + 1j * torch.stack(
            [torch.zeros_like(lam), torch.sin(lam)], -1)
    half = angles[:, 0] / 2
    c, s = torch.cos(half), torch.sin(half)
    zero = torch.zeros_like(c)
    if kind == "rz":
        return torch.stack([c, c], -1) + 1j * torch.stack([-s, s], -1)
    if kind == "rx":
        re, im = [c, zero, zero, c], [zero, -s, -s, zero]
    elif kind == "ry":
        re, im = [c, -s, s, c], [zero, zero, zero, zero]
    elif kind == "u3":
        phi, lam = angles[:, 1], angles[:, 2]
        re = [c, -torch.cos(lam) * s, torch.cos(phi) * s, torch.cos(phi + lam) * c]
        im = [zero, -torch.sin(lam) * s, torch.sin(phi) * s, torch.sin(phi + lam) * c]
    else:
        raise ValueError(f"no parametric gate {kind!r}; expected one of {sorted(PARAMETRIC)}")
    return (torch.stack(re, -1) + 1j * torch.stack(im, -1)).reshape(-1, 2, 2)
