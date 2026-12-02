"""How much GPU memory a state vector needs, and whether it fits.

The estimate has to come before the allocation, not after it: a workload that lands just
under capacity thrashes the allocator for tens of minutes rather than raising
``OutOfMemoryError``, and a raw CUDA OOM from inside a kernel is not a useful answer for
a foreseeable condition.

cuqml does not spill to host memory, matching the built-in ``nvidia`` target, whose
``CUDAQ_MAX_CPU_MEMORY_GB`` defaults to 0.
"""

from __future__ import annotations

import weakref

import torch

#: Peak-to-bare ratios by workload. Measured, not derived.
FORWARD = 2      #: an in-place forward pass measures 1.00; the rest is margin
GET_STATE = 3    #: forward, plus the interleaved complex copy handed to the caller
SAMPLE = 3       #: forward, plus a probability vector and the CDF; measures 2.50
#
#: A backward pass has no entry here: what it holds depends on which of the three
#: strategies runs, so ``autograd._strategy_states`` counts it per circuit instead.

#: Bytes a shot of a sampled row holds at its most while it is drawn, beside the states
#: and its int64 in the result: as drawn, and three times over while it is packed.
#: Measures 32.00, at fp32 and fp64 alike.
SHOT = 32

#: Fraction of free memory an estimate may claim.
HEADROOM = 0.70

#: Bytes the memory pools of live CUDA graphs reserve: see ``hold``.
_held = 0


def state_bytes(n_qubits: int, batch: int, itemsize: int) -> int:
    """Bytes held by a ``(batch, 2**n)`` split real/imag state."""
    return batch * (1 << n_qubits) * 2 * itemsize


def budget() -> int:
    """Bytes an allocation may claim right now.

    Torch's cached-but-unused blocks count as available, because they are: the caching
    allocator hands them straight back without asking the driver. ``mem_get_info`` alone
    sees them as taken, which reads a warm allocator as a full GPU — and would make a
    decision taken after one large allocation differ from the same decision taken before
    it, purely from cache warmth. What live CUDA graphs' pools reserve is the exception:
    cached too, but only those graphs can use it.
    """
    free, _ = torch.cuda.mem_get_info()
    # The same two allocator counters memory_reserved() and memory_allocated() report, read
    # from one nested snapshot. Each of those flattens the allocator's whole statistics
    # dict to return one number -- 80 us for the pair, more than many a circuit spends on
    # the GPU -- and this check runs on every backward and every sample_batch.
    stats = torch.cuda.memory_stats_as_nested_dict()
    cached = (stats.get("reserved_bytes", {}).get("all", {}).get("current", 0)
              - stats.get("allocated_bytes", {}).get("all", {}).get("current", 0) - _held)
    return int(HEADROOM * (free + cached))


def reserved(device=None) -> int:
    """What ``torch.cuda.memory_reserved`` reports, read as ``budget`` reads it: from the
    nested statistics, at an eighth of the cost of flattening them first."""
    stats = torch.cuda.memory_stats_as_nested_dict(device)
    return stats.get("reserved_bytes", {}).get("all", {}).get("current", 0)


def hold(graph, nbytes: int) -> None:
    """Keep the ``nbytes`` a capture reserved for ``graph``'s memory pool out of
    ``budget`` until the graph is gone: the allocator counts the pool as cached, but no
    allocation outside the graph can use it. Once the graph is gone the allocator hands
    the pool back as soon as an allocation needs it."""
    global _held
    _held += nbytes
    weakref.finalize(graph, _release, nbytes)


def _release(nbytes: int) -> None:
    global _held
    _held -= nbytes


def largest_chunk(count: int, n_qubits: int, batch: int, itemsize: int,
                  extra: int = 0) -> int:
    """The largest batch slice for which ``count`` states of this shape still fit, beside
    the ``extra`` bytes a row the caller holds for the slice itself.

    Rows of a batch are independent, so a workload too large to hold at once is run in
    slices rather than given up on. ``batch`` when it fits outright, 0 when not even one
    row does.
    """
    per_row = count * state_bytes(n_qubits, 1, itemsize) + extra
    if per_row <= 0:
        return batch
    return min(batch, budget() // per_row)


def require_shots(n_qubits: int, batch: int, shots: int, itemsize: int, what: str) -> None:
    """Raise before torch does where a sampled batch that has to run in slices cannot
    hold even a row at a time: its result, whole, an int64 a shot, and beside it one
    row's states and ``SHOT`` bytes a shot. Asked once a row's states are known to fit,
    so fewer shots always help, and a smaller batch is named only where one row's shots
    fit too -- where they do not, a batch small enough to run whole is not judged here.
    """
    alone = state_bytes(n_qubits, 1, itemsize) * SAMPLE + shots * (8 + SHOT)
    need = alone + (batch - 1) * shots * 8
    room = max(budget(), 0)
    if need <= room:
        return
    remedy = ("reduce the batch or shots_count" if alone <= room else
              f"reduce shots_count: one row alone needs about {alone / 1e9:.2f} GB")
    _, total = torch.cuda.mem_get_info()
    raise torch.cuda.OutOfMemoryError(
        f"{what}: {n_qubits} qubits x batch {batch} x {shots} shots needs about "
        f"{need / 1e9:.2f} GB even a row at a time, {batch * shots * 8 / 1e9:.2f} GB of "
        f"it the result, and only {room / 1e9:.2f} GB may be claimed, {HEADROOM:.0%} of "
        f"the {room / HEADROOM / 1e9:.2f} GB free or cached of {total / 1e9:.2f} GB. "
        f"cuqml does not spill to host memory (neither does the nvidia target by "
        f"default), so {remedy}."
    )


def require(n_qubits: int, batch: int, itemsize: int, multiplier: int, what: str) -> None:
    """Raise before torch does, naming the shape, the shortfall and what would help: a
    smaller batch only where one row fits.

    The driver's free memory is asked first, alone: one reading, and all a call that
    fits in it costs. Where that would refuse, ``budget`` decides instead -- it counts
    what torch has cached, so a warm allocator is not read as a full GPU -- and a refusal
    is the budget's: what it concludes and the figures it prints come from that one
    figure, so they cannot disagree.
    """
    free, total = torch.cuda.mem_get_info()
    one = state_bytes(n_qubits, 1, itemsize) * multiplier
    if one * batch < HEADROOM * free:
        return
    room = max(budget(), 0)
    if one * batch <= room:
        return
    remedy = ("reduce the batch or the qubit count" if one <= room else
              f"reduce the qubit count: a smaller batch cannot help, one row alone "
              f"needing about {one / 1e9:.2f} GB")
    raise torch.cuda.OutOfMemoryError(
        f"{what}: {n_qubits} qubits x batch {batch} needs about "
        f"{one * batch / 1e9:.2f} GB, and only {room / 1e9:.2f} GB may be claimed, "
        f"{HEADROOM:.0%} of the {room / HEADROOM / 1e9:.2f} GB free or cached of "
        f"{total / 1e9:.2f} GB. cuqml does not spill to host memory (neither does the "
        f"nvidia target by default), so {remedy}."
    )


def require_row(n_qubits: int, batch: int, itemsize: int, what: str) -> None:
    """Raise before torch does where one row's state alone is more than is free or
    cached: what a slicer about to fall to its floor of one row at a time asks, that
    floor being the answer to a batch that does not fit and not to a row that cannot.

    Nothing is kept back here, neither ``HEADROOM`` nor a workload's margin. A forward
    pass holds 1.00 of its state and was measured running with 1.02 of it free, so any
    smaller room would refuse a row that runs: this refuses only what torch would.
    """
    one = state_bytes(n_qubits, 1, itemsize)
    room = max(budget(), 0) / HEADROOM
    if one <= room:
        return
    _, total = torch.cuda.mem_get_info()
    raise torch.cuda.OutOfMemoryError(
        f"{what}: {n_qubits} qubits x batch {batch} needs about {one / 1e9:.2f} GB for "
        f"the state of one row alone, and only {room / 1e9:.2f} GB is free or cached of "
        f"{total / 1e9:.2f} GB. cuqml does not spill to host memory (neither does the "
        f"nvidia target by default), so reduce the qubit count: a smaller batch cannot "
        f"help."
    )
