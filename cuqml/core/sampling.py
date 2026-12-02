"""Statevector sampling with cumsum + searchsorted inverse-CDF.

``torch.multinomial`` has a hard internal cap of ``2**24`` categories
(see PyTorch ATen ``Multinomial.cu``) AND it rebuilds the cumulative
distribution on every call. For statevector simulation with large
``n_qubits`` and modest shot counts (4096) the cumsum dominates, so
even on the fast path ``torch.multinomial`` is far from optimal.

This module exposes :func:`sample` which builds the global CDF once
via :func:`torch.cumsum` and locates each shot with a single
:func:`torch.searchsorted` call. This is the textbook GPU sampler:

  - O(n_cat) work for the cumsum (one pass over ``probs``);
  - O(shots * log(n_cat)) for the searchsorted (binary search, fully
    vectorised);
  - no category cap, where ``torch.multinomial`` stops at ``2**24``.

:func:`sample` is polymorphic: it accepts either a 1-D probability
tensor OR a :class:`BatchedStateVector`, computing ``real*real + imag*imag``
itself in the latter case.
"""

from __future__ import annotations

import torch


# Largest category count sampled by materialising a full CDF. Above this the
# 2x peak of the direct path is what fails first, not the kernel, so we switch
# to the blockwise sampler. 2^30 fp32 = 4 GiB for the CDF.
_CDF_DIRECT_MAX = 1 << 30
# Block width for the hierarchical sampler; also the width of the gathered
# rows, so it trades peak memory (chunk x _CDF_BLOCK) against the number of
# blocks scanned.
_CDF_BLOCK = 1 << 16
# Cap on gathered elements per chunk, ~256 MB in fp32.
_CDF_GATHER_MAX = 1 << 26


def _blockwise_cdf_sample(
    probs: torch.Tensor,
    n_shots: int,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample without ever materialising a full-length CDF.

    Two levels: pick a block from the CDF over per-block sums, then pick a
    category from that block's local CDF. Both levels are exact -- the product
    of the two conditional probabilities is the original categorical -- so this
    is not an approximation, only a different memory profile.

    Peak extra memory is ``n_blocks + chunk * _CDF_BLOCK`` instead of ``n_cat``,
    which is what lets n=32 run at all: the direct path needs a second 16 GiB
    buffer beside the caller's.
    """
    n_cat = probs.numel()
    dev = probs.device
    block = _CDF_BLOCK
    n_blocks = (n_cat + block - 1) // block

    offs = torch.arange(block, device=dev)

    # Level 1: per-block mass. Computed in chunks of whole blocks so this pass
    # never allocates more than the gather cap either.
    rows_per_chunk = max(1, _CDF_GATHER_MAX // block)
    # The CDF at the probabilities' own precision: an fp64 state keeps its resolution.
    sums = torch.empty(n_blocks, device=dev, dtype=probs.dtype)
    for lo in range(0, n_blocks, rows_per_chunk):
        hi = min(lo + rows_per_chunk, n_blocks)
        flat = (torch.arange(lo, hi, device=dev).unsqueeze(1) * block + offs)
        valid = flat < n_cat
        vals = probs[flat.clamp_max_(n_cat - 1)] * valid
        sums[lo:hi] = vals.sum(dim=1)

    bcdf = torch.cumsum(sums, dim=0)
    total = bcdf[-1]

    out = torch.empty(n_shots, device=dev, dtype=torch.int64)
    chunk = max(1, min(n_shots, _CDF_GATHER_MAX // block))
    for lo in range(0, n_shots, chunk):
        hi = min(lo + chunk, n_shots)
        m = hi - lo
        if generator is None:
            u = torch.rand(m, device=dev, dtype=probs.dtype)
        else:
            u = torch.rand(m, device=dev, dtype=probs.dtype, generator=generator)
        bidx = torch.searchsorted(bcdf, u * total).clamp_max_(n_blocks - 1)

        # Level 2: local CDF over the chosen blocks only.
        flat = bidx.unsqueeze(1) * block + offs
        valid = flat < n_cat
        rows = probs[flat.clamp_max_(n_cat - 1)] * valid
        rcdf = torch.cumsum(rows, dim=1)
        if generator is None:
            u2 = torch.rand(m, device=dev, dtype=probs.dtype)
        else:
            u2 = torch.rand(m, device=dev, dtype=probs.dtype, generator=generator)
        u2 = (u2 * rcdf[:, -1]).unsqueeze(1)
        off = torch.searchsorted(rcdf.contiguous(), u2).squeeze(1).clamp_max_(block - 1)
        out[lo:hi] = (bidx * block + off).clamp_max_(n_cat - 1)

    del offs
    return out


def _cdf_sample(
    probs: torch.Tensor,
    n_shots: int,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Cumsum + searchsorted multinomial sampler with replacement.

    Equivalent to ``torch.multinomial(probs, n_shots, replacement=True)``
    but (a) works for ``probs.numel() > 2**24`` and (b) is much faster
    than ``torch.multinomial`` because we avoid the per-call internal
    CDF construction.

    Rows are drawn independently: ``cumsum`` and ``searchsorted`` are both
    row-wise over a 2-D input, so a batch of distributions costs one launch
    rather than one per row. A 1-D input is the ``(1, n_cat)`` case of the
    same code, which is what keeps the roundoff clamp and the unnormalised
    CDF in one place rather than two.

    Parameters
    ----------
    probs : ``(n_cat,)`` or ``(batch, n_cat)`` non-negative (need not sum to 1).
    n_shots : number of samples to draw per row.
    generator : optional :class:`torch.Generator` for reproducibility.

    Returns
    -------
    ``int64`` tensor of shape ``(n_shots,)`` or ``(batch, n_shots)``, matching
    the input's rank, on the same device as ``probs``.
    """
    flat = probs.dim() == 1
    rows = probs.unsqueeze(0) if flat else probs
    batch, n_cat = rows.shape

    # A full CDF is a second n_cat-sized buffer on top of the caller's, so the
    # direct path needs 2x the probability vector. At n=32 that is 16 GiB +
    # 16 GiB, which does not fit in 31.4 GiB -- sampling was capped at half of
    # GPU memory. Above the threshold, sample hierarchically instead. That path
    # is one row at a time by construction: a batch this wide cannot be held at
    # all, so there is no batched variant to write.
    if n_cat > _CDF_DIRECT_MAX:
        out = torch.stack([
            _blockwise_cdf_sample(rows[b], n_shots, generator=generator)
            for b in range(batch)
        ])
        return out[0] if flat else out

    # Cumulative distribution: one pass over probs. We keep it
    # unnormalised — multiplying the uniforms by the row total absorbs
    # any sum != 1 (and avoids a separate division over a 1 GB tensor
    # at n=28).
    cdf = torch.cumsum(rows, dim=-1)
    # Uniforms scaled to each row's own total mass.
    shape = (batch, n_shots)
    if generator is None:
        u = torch.rand(shape, device=rows.device, dtype=rows.dtype)
    else:
        u = torch.rand(shape, device=rows.device, dtype=rows.dtype,
                       generator=generator)
    u = u * cdf[:, -1:]
    idx = torch.searchsorted(cdf, u)
    # Float-roundoff defence: if u == the row total exactly, searchsorted may
    # return n_cat. Clamp into range.
    idx = idx.clamp_max_(n_cat - 1)
    return idx[0] if flat else idx


def _state_to_probs(
    state,
    batch_index: int,
) -> torch.Tensor:
    """Extract a 1-D fp32 probability vector from a state-like input.

    Accepts a :class:`BatchedStateVector` or a 2-tuple ``(real, imag)`` of split
    real/imag tensors.
    """
    if isinstance(state, tuple):
        real, imag = state
    else:
        real, imag = state.real, state.imag
    if real.dim() == 2:
        real_b = real[batch_index]
        imag_b = imag[batch_index]
    elif real.dim() == 1:
        real_b = real
        imag_b = imag
    else:
        raise ValueError(
            f"sample: expected (real, imag) with dim 1 or 2; "
            f"got dim {real.dim()}"
        )

    return real_b * real_b + imag_b * imag_b


def _is_state_input(x) -> bool:
    """Detect a state-like input (BatchedStateVector or (real, imag) tuple).

    A torch.Tensor itself is never a state-like input — only a tuple of
    two tensors or a non-tensor object that carries ``.real``/``.imag``
    tensors (e.g. :class:`BatchedStateVector`).
    """
    if isinstance(x, torch.Tensor):
        return False
    if isinstance(x, tuple) and len(x) == 2:
        a, b = x
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    real = getattr(x, "real", None)
    imag = getattr(x, "imag", None)
    return isinstance(real, torch.Tensor) and isinstance(imag, torch.Tensor)


def sample(
    input,
    n_shots: int,
    *,
    batch_index: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Multinomial sample of statevector outcomes (polymorphic).

    Accepts either a 1-D probability tensor (the textbook input) or a
    :class:`BatchedStateVector` straight from a forward pass. When given
    a state vector the probability computation is fused with the sampler
    in a single GPU kernel, avoiding a ~4 GB intermediate at n_q=30.

    Drop-in replacement for
    ``torch.multinomial(probs, n_shots, replacement=True)`` that lifts
    the ``2**24``-category limit AND avoids ``multinomial``'s internal
    redundant CDF construction via a single cumsum + searchsorted.

    Parameters
    ----------
    input : probability tensor shaped ``(n_cat,)`` or ``(batch, n_cat)``, a
        :class:`BatchedStateVector`, or a 2-tuple ``(real, imag)`` of split
        state tensors. When a state is passed the per-batch slice selected by
        ``batch_index`` is sampled.
    n_shots : number of samples to draw, per row for a batched input.
    batch_index : which batch element to sample from when ``input`` is a
        state vector (default 0). Ignored for plain probability inputs.
    generator : optional :class:`torch.Generator` for reproducibility.

    Returns
    -------
    ``int64`` tensor of shape ``(n_shots,)``, or ``(batch, n_shots)`` for a
    2-D probability input, on the same device as ``input``.
    """
    if _is_state_input(input):
        probs = _state_to_probs(input, batch_index)
        return _cdf_sample(probs, n_shots, generator=generator)
    # Plain probability tensor path.
    if not isinstance(input, torch.Tensor):
        raise TypeError(
            f"sample() expects a probability tensor or a BatchedStateVector; "
            f"got {type(input).__name__}"
        )
    if input.dim() not in (1, 2):
        raise ValueError(
            f"sample() expects (n_cat,) or (batch, n_cat) probabilities; "
            f"got shape {tuple(input.shape)}"
        )
    return _cdf_sample(input, n_shots, generator=generator)


def pack_bits(draws: torch.Tensor, qubits: list[int]) -> torch.Tensor:
    """Pack measured qubit values out of basis-state indices, CUDA-Q's way.

    ``draws`` holds basis-state indices under NVQIR's LSB ordering, where bit
    ``q`` of the index is qubit ``q``. CUDA-Q renders an outcome with
    ``qubits[0]`` leftmost, so that qubit becomes the most significant bit here
    and ``format(int(v), f"0{len(qubits)}b")`` reproduces its bitstring key
    exactly.

    Shape-agnostic in ``draws``: the shifts broadcast, so the same call packs a
    ``(n_shots,)`` draw and a ``(batch, n_shots)`` one. That is the point of
    having it here rather than inline at each call site -- the bitstring
    convention is one thing, and two copies of it are two chances to disagree.
    """
    n = len(qubits)
    _require_int64(n)
    packed = torch.zeros_like(draws)
    for j, q in enumerate(qubits):
        packed |= ((draws >> int(q)) & 1) << (n - 1 - j)
    return packed


def pack_rows(bits: torch.Tensor) -> torch.Tensor:
    """Pack outcomes held as bits -- ``(..., k)``, in the order the qubits were drawn --
    into one int64 each, in ``pack_bits``' order: the first of them the most significant.

    The tensor network draws its shots qubit by qubit, so its outcomes arrive as bits
    rather than as basis-state indices; the convention is ``pack_bits``', so it is here.
    """
    k = bits.shape[-1]
    _require_int64(k)
    weights = 2 ** torch.arange(k - 1, -1, -1, device=bits.device)
    return (bits.long() * weights).sum(-1)


def _require_int64(n: int) -> None:
    """Refuse ``n`` measured qubits where an int64 outcome cannot hold them: a 64th bit
    would overflow the shift and wrap silently, which is a wrong outcome wearing the
    right dtype."""
    if n > 63:
        raise ValueError(
            f"cuqml: cannot pack {n} measured qubits into an int64 outcome; "
            f"63 is the most a signed 64-bit integer holds."
        )


__all__ = ["sample", "pack_bits"]
