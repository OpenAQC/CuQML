"""Batched state vector representation for quantum circuit simulation."""

from __future__ import annotations

import math

import torch

#: The storage type when none is given: fp32, the target's default option. An fp64
#: target passes torch.float64 explicitly. Named rather than inlined so the default is
#: decided in one place.
DTYPE = torch.float32


class BatchedStateVector:
    """Batched quantum state vector stored as separate real/imag tensors.

    Split real/imag rather than complex64: it avoids the complex-tensor overhead and
    lets the kernels read each array with a full coalesced transaction.
    Shape: real, imag each (batch, 2^n_qubits).
    """

    __slots__ = ("real", "imag", "n_qubits", "batch_size", "dtype")

    def __init__(
        self,
        n_qubits: int,
        batch_size: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
    ):
        if dtype is None:
            dtype = DTYPE
        self.n_qubits = n_qubits
        self.batch_size = batch_size
        self.dtype = dtype
        dim = 1 << n_qubits

        self.real = torch.zeros(batch_size, dim, device=device, dtype=dtype)
        self.imag = torch.zeros(batch_size, dim, device=device, dtype=dtype)
        self.real[:, 0] = 1.0

    @classmethod
    def uniform_superposition(
        cls,
        n_qubits: int,
        batch_size: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
    ) -> BatchedStateVector:
        """Create the uniform superposition state H^{otimes n}|0...0>.

        All 2^n amplitudes are 1/sqrt(2^n), imag is zero.  This is the state
        after applying Hadamard to every qubit on |0...0>, so callers can skip
        the initial H-layer entirely -- saving one full pass over the statevector.
        """
        if dtype is None:
            dtype = DTYPE
        sv = cls.__new__(cls)
        sv.n_qubits = n_qubits
        sv.batch_size = batch_size
        sv.dtype = dtype
        dim = 1 << n_qubits
        amp = 1.0 / math.sqrt(dim)
        sv.real = torch.full((batch_size, dim), amp, device=device, dtype=dtype)
        sv.imag = torch.zeros(batch_size, dim, device=device, dtype=dtype)
        return sv

    @property
    def device(self) -> torch.device:
        return self.real.device

    def probabilities(self) -> torch.Tensor:
        """Compute measurement probabilities |psi_i|^2. Returns (batch, 2^n)."""
        return self.real * self.real + self.imag * self.imag

    def to_complex(self) -> torch.Tensor:
        """As a complex ``(batch, 2^n)`` tensor."""
        return torch.complex(self.real, self.imag)

    @classmethod
    def from_real_imag(cls, real: torch.Tensor, imag: torch.Tensor, n_qubits: int) -> BatchedStateVector:
        """Create from separate real/imag tensors."""
        sv = cls.__new__(cls)
        sv.n_qubits = n_qubits
        sv.batch_size = real.shape[0]
        sv.real = real.contiguous()
        sv.imag = imag.contiguous()
        sv.dtype = real.dtype
        return sv

    def clone(self) -> BatchedStateVector:
        sv = BatchedStateVector.__new__(BatchedStateVector)
        sv.n_qubits = self.n_qubits
        sv.batch_size = self.batch_size
        sv.dtype = self.dtype
        sv.real = self.real.clone()
        sv.imag = self.imag.clone()
        return sv


# ------------------------------------------------------------------ collapse --
#
# Projective measurement, one independent outcome per batch row. A collapse is
# not a gate -- it is not linear and not unitary -- so it cannot live in a
# compiled circuit; it is applied between circuit segments instead.
#
# Both functions write through views rather than gathering. Viewing the state as
# ``(batch, high, 2, low)`` turns one qubit into an axis, so the half where it
# reads 1 is the slice ``[:, :, 1, :]``. The obvious formulation -- build
# ``arange(2**n)``, derive a boolean mask, index with it -- allocates several
# full-state temporaries, which at 28 qubits is billions of bytes for a
# single-qubit measurement.


def _qubit_halves(sv: BatchedStateVector, qubit: int):
    """View ``sv`` as ``(batch, high, 2, low)`` so ``qubit`` becomes an axis."""
    if not (sv.real.is_contiguous() and sv.imag.is_contiguous()):
        raise ValueError(
            "cuqml: collapsing a qubit needs a contiguous state; these are views "
            "written in place, and a copy would take the projection with it."
        )
    # Every size named: an empty batch has no elements for a -1 to be worked out from.
    low = 1 << qubit
    high = sv.real.shape[1] >> (qubit + 1)
    return (sv.real.view(sv.batch_size, high, 2, low),
            sv.imag.view(sv.batch_size, high, 2, low))


def collapse_qubit(sv: BatchedStateVector, qubit: int, *,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Measure ``qubit`` in the Z basis on every row, and project in place.

    Each row draws its own outcome from its own marginal, so a batch of states
    collapses to a batch of independent trajectories rather than a shared one.

    Both outcomes are weighed, in one reduction: a row draws 1 with probability
    ``p1 / (p0 + p1)`` and is renormalised by the weight of the half it keeps. A
    state's norm drifts from 1 in rounding, at fp32 by some 1e-7, and the |1> half
    read alone, against 1, gave the other half of a certain outcome that much of a
    chance: drawn, it held nothing, and the row came back zero with nothing raised. A
    rare outcome was renormalised by what was left of 1 rather than by its own weight.

    Returns the ``(batch,)`` int64 outcomes.
    """
    real_v, imag_v = _qubit_halves(sv, qubit)

    # Each row's weight either side of the qubit, (batch, 2): summed in the state's own
    # precision, which holds its weights no finer, so that no copy of the state is made
    # wider than it is; then in fp64, to draw against and to renormalise by.
    square = real_v * real_v
    square.addcmul_(imag_v, imag_v)
    p0, p1 = square.sum(dim=(1, 3)).double().unbind(1)
    del square

    shape = (sv.batch_size,)
    dev = sv.real.device
    if generator is None:
        u = torch.rand(shape, device=dev, dtype=torch.float64)
    else:
        u = torch.rand(shape, device=dev, dtype=torch.float64, generator=generator)
    outcome = (u < p1 / (p0 + p1)).to(torch.int64)

    # A row of zeros weighs nothing either side, draws 0, and is refused here. What is
    # held per row is let go as soon as it is spent: on a wide batch of a few qubits it
    # weighs as much as the state.
    kept = torch.where(outcome.bool(), p1, p0)
    del u, p0, p1
    if bool((kept == 0).any()):
        row = int((kept == 0).nonzero()[0, 0])
        raise RuntimeError(
            f"cuqml: measured outcome {int(outcome[row])} on qubit {qubit} has "
            f"zero probability in batch row {row}."
        )

    # Zero the half the outcome ruled out, then renormalise. Scaling the whole
    # view is cheaper than a masked division and leaves the zeroed half at zero.
    keep = outcome.view(-1, 1, 1, 1)
    live = torch.arange(2, device=dev).view(1, 1, 2, 1) == keep
    scale = (live / kept.sqrt().view(-1, 1, 1, 1)).to(sv.real.dtype)
    real_v *= scale
    imag_v *= scale
    return outcome


def reset_qubit(sv: BatchedStateVector, qubit: int, *,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Measure ``qubit`` on every row and return each row's qubit to |0>.

    Returns the ``(batch,)`` int64 measured outcomes, as ``collapse_qubit`` does.

    After the collapse exactly one half of each row is non-zero, so folding the
    |1> half onto the |0> half and clearing it is correct for both outcomes at
    once: a row that measured 0 adds zero, and a row that measured 1 is moved.
    """
    outcome = collapse_qubit(sv, qubit, generator=generator)
    real_v, imag_v = _qubit_halves(sv, qubit)
    real_v[:, :, 0, :] += real_v[:, :, 1, :]
    imag_v[:, :, 0, :] += imag_v[:, :, 1, :]
    real_v[:, :, 1, :] = 0.0
    imag_v[:, :, 1, :] = 0.0
    return outcome
