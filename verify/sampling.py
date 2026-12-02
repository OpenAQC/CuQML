#!/usr/bin/env python3
"""Does ``cuqml.sample_batch`` agree with ``cudaq.sample``?

    python verify/sampling.py

Sampling cannot be compared draw for draw, so this checks it in six ways, and every
reference is CUDA-Q's own rather than a value written here.

**Exactly, where the answer is deterministic.** A circuit whose state is one basis state
has one outcome, so the bitstring CUDA-Q reports and the one cuqml packs must be equal
with no tolerance at all. That is what pins the bit order, the qubit order and the
packing -- the conventions a shifting definition would break silently. The same trick
covers the two measurement shapes that have a deterministic answer: a deferred
mid-circuit ``mz``, and a ``reset`` on an unentangled qubit.

**Exactly, for the distribution being sampled.** ``|get_state_batch|**2`` against
``|cudaq.get_state|**2``, amplitude by amplitude. This is the sampler's *input*, so if
it matches, only the draw itself is left to check.

**Statistically, for the draw, with CUDA-Q setting the bar.** Total-variation distance
between histograms. The threshold is not chosen here: ``cudaq.sample`` is run against
*itself* over independent repeats, and cuqml has to land inside the spread CUDA-Q shows
against its own runs. Both maxima are printed, so the comparison is visible rather than
just its verdict.

**Reproducibly, because a seed must mean something.** ``cudaq.set_random_seed`` has to
reach every draw cuqml makes -- a shot, a collapse, a reset, and the ``torch.binomial``
behind a sampled expectation. Seeded twice gives byte-identical results; a different seed
gives different ones; and ``qpp-cpu`` is held to the same test in the same run.

**In slices, as whole.** A batch whose states the GPU cannot hold at once is drawn a slice
at a time, which is invisible when it is right and wrong at a seam when it is not. So the
memory readings are stood in for, and the rows either side of every seam are ones whose
outcome is certain -- compared exactly -- with one row whose histogram is held to
CUDA-Q's own spread.

**In the order CUDA-Q keys a shot, under either of its two.** By default that is ascending
qubit index, whatever order the kernel's ``mz`` calls ran in; under
``explicit_measurements`` it is the order they ran in. Kernels measured out of ascending
order are held to both against ``cudaq.sample`` on ``qpp-cpu``, flag for flag: exactly on
basis states whose two keys are different keys, statistically on a state whose two orders
are different distributions, and accessor by accessor against ``cudaq.SampleResult``'s own.
Where CUDA-Q draws a shot's key from more than one state of the circuit, or before any
gate of it has run, the flag is refused by name, and CUDA-Q is first seen to do so.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import gc
import math

import cudaq
import numpy as np
import torch

import cuqml

REFERENCE = "qpp-cpu"
TARGET = "cuqml"
TOL = 2e-4

#: Independent repeats used to measure a sampler against itself.
REPEATS = 6
SHOTS = 4000

#: How far past CUDA-Q's own run-to-run spread cuqml is allowed to sit. Its only job is
#: to absorb the variation of a max over a handful of repeats; the bar itself is
#: measured, not chosen.
MARGIN = 2.0

# Seeded so a failure reproduces, as verify/gradients.py does.
torch.manual_seed(0)

#: Base seed for the checks that compare two DISTRIBUTIONS. Each repeat gets its own
#: seed, so the repeats stay independent while the whole run reproduces -- a check that
#: fails at random teaches people to re-run until green, which is corrosive to a suite
#: whose claim is that a disagreement stops the work.
#:
#: Note the seed must be set AFTER cudaq.set_target: measured, a seed applied before the
#: switch does not take.
SEED = 20260821


# ------------------------------------------------------------------- kernels --
#
# Every kernel takes a list[float]: capture calls the kernel with probe vectors, so a
# kernel with no parameters is not reachable from this surface.

@cudaq.kernel
def basis(theta: list[float]):
    """An asymmetric basis state, so a reversed bit order cannot pass."""
    q = cudaq.qvector(4)
    for i in range(4):
        ry(theta[i], q[i])
    mz(q)


@cudaq.kernel
def spread(theta: list[float]):
    """Entangling, with a wide support to make a histogram worth comparing.

    Deliberately carries no ``mz``: CUDA-Q measures every qubit when a kernel asks for
    none, so ``cudaq.sample`` still returns full-width keys -- but ``cudaq.get_state``
    on a kernel that *does* measure returns the COLLAPSED state, which would make it
    useless as the exact reference in ``check_distribution``.
    """
    q = cudaq.qvector(3)
    for i in range(3):
        ry(theta[i], q[i])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])
    for i in range(3):
        rx(theta[i], q[i])


@cudaq.kernel
def basis3(theta: list[float]):
    """Three wires at unequal angles, so every accessor has something to distinguish."""
    q = cudaq.qvector(3)
    for i in range(3):
        ry(theta[i], q[i])
    mz(q)


@cudaq.kernel
def partial(theta: list[float]):
    """Measures one qubit of three, so CUDA-Q reports 1-bit keys."""
    q = cudaq.qvector(3)
    for i in range(3):
        ry(theta[i], q[i])
    x.ctrl(q[0], q[1])
    mz(q[0])


@cudaq.kernel
def midcircuit(theta: list[float]):
    """h, mz, h on one qubit. CUDA-Q defers the mz, so h.h is the identity."""
    q = cudaq.qvector(2)
    ry(theta[0], q[1])
    h(q[0])
    mz(q[0])
    h(q[0])
    mz(q)


@cudaq.kernel
def reset_pure(theta: list[float]):
    """Reset an unentangled qubit: the post-reset state is pure and deterministic."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    reset(q[0])
    x(q[1])
    mz(q)


@cudaq.kernel
def reset_mixed(theta: list[float]):
    """Reset half of a Bell pair: a genuine mixture, one trajectory per execution."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    reset(q[0])
    mz(q)


@cudaq.kernel
def reset_unmeasured(theta: list[float]):
    """A reset with no ``mz``.

    ``reset_mixed`` cannot probe the reset refusal: it measures, and a measured kernel is
    refused for THAT first -- correctly, since ``cudaq.observe`` refuses a measured kernel
    whether or not it also resets.
    """
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    reset(q[0])


@cudaq.kernel
def padded(theta: list[float]):
    """Four rotated wires of sixteen, the last wire entangled with the first.

    Wide enough that a row's states outweigh its shots, so a slice is sized by the states
    as it is on a batch too large to hold at once -- and with sixteen outcomes at most, so
    a histogram is still worth comparing. At angles of 0 and pi it is one basis state,
    asymmetric across the whole register.
    """
    q = cudaq.qvector(16)
    for i in range(4):
        ry(theta[i], q[i])
    x.ctrl(q[0], q[15])
    mz(q)


@cudaq.kernel
def reset_padded(theta: list[float]):
    """``reset_pure`` on sixteen wires, wide for the reason ``padded`` is."""
    q = cudaq.qvector(16)
    ry(theta[0], q[0])
    reset(q[0])
    x(q[15])
    mz(q)


# The kernels below measure out of ascending qubit order. CUDA-Q keys their shots by
# ascending qubit all the same, unless explicit_measurements asks for the order the mz
# calls ran in -- so each has two keys, and on the states used here they differ.

@cudaq.kernel
def out_of_order(theta: list[float]):
    """Three wires of four, measured as 2, then 0, then 3."""
    q = cudaq.qvector(4)
    for i in range(4):
        ry(theta[i], q[i])
    x.ctrl(q[0], q[3])
    mz(q[2])
    mz(q[0])
    mz(q[3])


@cudaq.kernel
def padded_out_of_order(theta: list[float]):
    """``padded``, five of its wires measured as 15, 2, 0, 3, then 1: wide for the reason
    ``padded`` is, and with two keys for the reason ``out_of_order`` has."""
    q = cudaq.qvector(16)
    for i in range(4):
        ry(theta[i], q[i])
    x.ctrl(q[0], q[15])
    mz(q[15])
    mz(q[2])
    mz(q[0])
    mz(q[3])
    mz(q[1])


@cudaq.kernel
def gate_after_mz(theta: list[float]):
    """A gate on a measured qubit, and no mz after it. Under the flag CUDA-Q draws the
    measurements where they stood, before that gate; by default, every qubit after it."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    mz(q[1])
    mz(q[0])
    x(q[0])


@cudaq.kernel
def measured_twice(theta: list[float]):
    """One qubit measured twice. Under the flag CUDA-Q draws it twice, a bit for each."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    mz(q[1])
    mz(q[0])
    mz(q[1])


@cudaq.kernel
def measured_on(theta: list[float]):
    """A gate on a measured qubit, then more mz. Under the flag CUDA-Q draws on each side
    of the gate."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    mz(q[1])
    x(q[1])
    mz(q[0])
    mz(q[1])


@cudaq.kernel
def reset_out_of_order(theta: list[float]):
    """A reset, then mz out of ascending order: a trajectory per shot under the flag."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    reset(q[0])
    mz(q[1])
    mz(q[0])


@cudaq.kernel
def reset_measured_twice(theta: list[float]):
    """A qubit measured, reset and measured again: a collapse, and a key drawn in parts."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    mz(q[0])
    reset(q[0])
    mz(q[0])


@cudaq.kernel
def computed_then_gate(theta: list[float]):
    """An angle computed from the arguments before the mz calls, and a parametric gate on a
    measured qubit after them. Under the flag CUDA-Q draws before that gate, so the gates
    drawn from stop short of the kernel's IR, which is where a computed angle is read."""
    q = cudaq.qvector(3)
    ry(2.0 * theta[0], q[0])
    ry(theta[1], q[1])
    ry(theta[2], q[2])
    mz(q[2])
    mz(q[0])
    rx(theta[1], q[0])


@cudaq.kernel
def measured_first(theta: list[float]):
    """Every mz before any gate. Under the flag CUDA-Q draws at the first gate on a
    measured qubit: here from the state no gate has touched, whatever the angles."""
    q = cudaq.qvector(2)
    mz(q[1])
    mz(q[0])
    ry(theta[0], q[0])
    ry(theta[1], q[1])


# ------------------------------------------------------------------- helpers --

def _report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL':<5} {name:<34} {detail}")
    return ok


def _keys(out: torch.Tensor, width: int) -> dict[str, int]:
    """A cuqml row rendered the way CUDA-Q renders its own counts."""
    values, counts = out.unique(return_counts=True)
    return {format(int(v), f"0{width}b"): int(c)
            for v, c in zip(values.tolist(), counts.tolist())}


def _tvd(a: dict[str, int], b: dict[str, int]) -> float:
    """Total-variation distance between two count dictionaries."""
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb)
                     for k in set(a) | set(b))


def _cudaq_counts(kernel, angles, shots=SHOTS, target=REFERENCE, seed=None):
    cudaq.set_target(target)
    if seed is not None:
        cudaq.set_random_seed(seed)
    return dict(cudaq.sample(kernel, list(angles), shots_count=shots).items())


def _width(counts: dict[str, int]) -> int:
    return len(next(iter(counts)))


def _cudaq_flagged(kernel, angles, flag: bool, shots: int, seed=None):
    """``cudaq.sample``'s own result on the reference, ``explicit_measurements`` as given."""
    cudaq.set_target(REFERENCE)
    if seed is not None:
        cudaq.set_random_seed(seed)
    return cudaq.sample(kernel, list(angles), shots_count=shots,
                        explicit_measurements=flag)


def ref_top(counts: dict[str, int]) -> str:
    """The most frequent key of a count dictionary."""
    return max(counts, key=counts.get)


# --------------------------------------------------------------------- checks --

def check_convention() -> bool:
    """Deterministic circuits, compared with no tolerance at all."""
    # theta_i = pi puts qubit i in |1>; 0 leaves it |0>. Pattern 1011.
    angles = [math.pi, 0.0, math.pi, math.pi]
    ref = _cudaq_counts(basis, angles, shots=64)
    if len(ref) != 1:
        return _report("bit order, exact", False, f"reference is not deterministic: {ref}")
    key = next(iter(ref))

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(basis, torch.tensor([angles], device="cuda"), shots_count=64)
    got = _keys(out[0], len(key))
    ok = got == ref
    return _report("bit order, exact", ok, f"cuqml {got} vs cudaq {ref}")


def check_distribution() -> bool:
    """The sampler's input: |psi|**2 against CUDA-Q's, amplitude by amplitude.

    Indexed, not keyed, so no bitstring convention enters here -- that is what
    ``check_convention`` is for, and it uses CUDA-Q's own keys to do it.
    """
    rows = [[0.7, 1.1, 0.3], [2.0, 0.4, 1.5]]
    cudaq.set_target(REFERENCE)
    ref = np.stack([np.abs(np.array(cudaq.get_state(spread, r), dtype=complex)) ** 2
                    for r in rows])

    cudaq.set_target(TARGET)
    psi = cuqml.get_state_batch(spread, torch.tensor(rows, device="cuda"))
    got = (psi.abs() ** 2).detach().cpu().numpy()
    worst = float(np.abs(got - ref).max())
    return _report("sampled distribution, exact", worst < TOL,
                   f"max |p - p_cudaq| = {worst:.2e}")


def check_draw() -> bool:
    """The draw itself, with CUDA-Q's own run-to-run spread as the bar."""
    angles = [0.7, 1.1, 0.3]
    refs = [_cudaq_counts(spread, angles) for _ in range(REPEATS)]

    cudaq.set_target(TARGET)
    params = torch.tensor([angles] * REPEATS, device="cuda")
    out = cuqml.sample_batch(spread, params, shots_count=SHOTS)
    width = _width(refs[0])
    mine = [_keys(out[i], width) for i in range(REPEATS)]

    self_tvd = [_tvd(refs[i], refs[j])
                for i in range(REPEATS) for j in range(i + 1, REPEATS)]
    cross_tvd = [_tvd(m, r) for m in mine for r in refs]
    bar = max(self_tvd) * MARGIN
    ok = max(cross_tvd) <= bar
    return _report("draw vs cudaq.sample", ok,
                   f"cuqml {max(cross_tvd):.4f} (median {np.median(cross_tvd):.4f}) vs "
                   f"cudaq-vs-itself {max(self_tvd):.4f}, bar {bar:.4f}")


def check_batch_independence() -> bool:
    """Each row must follow its own parameters, not its neighbour's."""
    rows = [[0.7, 1.1, 0.3], [2.4, 0.2, 1.9]]
    refs = [_cudaq_counts(spread, r) for r in rows]

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(spread, torch.tensor(rows, device="cuda"), shots_count=SHOTS)
    width = _width(refs[0])
    mine = [_keys(out[i], width) for i in range(len(rows))]

    own = [_tvd(mine[i], refs[i]) for i in range(len(rows))]
    other = [_tvd(mine[i], refs[1 - i]) for i in range(len(rows))]
    ok = all(o < x for o, x in zip(own, other))
    return _report("rows are independent", ok,
                   f"own {[round(v, 3) for v in own]} vs "
                   f"neighbour {[round(v, 3) for v in other]}")


def check_measured_set() -> bool:
    """A kernel measuring one qubit of three yields 1-bit outcomes, as CUDA-Q does."""
    angles = [0.7, 1.1, 0.3]
    ref = _cudaq_counts(partial, angles)

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(partial, torch.tensor([angles], device="cuda"),
                             shots_count=SHOTS)
    width = _width(ref)
    got = _keys(out[0], width)
    ok = width == 1 and set(got) <= set(ref) and _tvd(got, ref) < 0.05
    return _report("partial mz, key width", ok,
                   f"cudaq width {width}, keys {sorted(ref)}; cuqml keys {sorted(got)}")


def check_midcircuit() -> bool:
    """A mid-circuit mz is deferred by CUDA-Q, so we must not collapse either."""
    angles = [0.0]
    ref = _cudaq_counts(midcircuit, angles, shots=256)

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(midcircuit, torch.tensor([angles], device="cuda"),
                             shots_count=256)
    got = _keys(out[0], _width(ref))
    ok = got == ref
    return _report("mid-circuit mz, exact", ok, f"cuqml {got} vs cudaq {ref}")


def check_reset_pure() -> bool:
    """Resetting an unentangled qubit is deterministic, so this is exact."""
    angles = [1.0]
    ref = _cudaq_counts(reset_pure, angles, shots=256)
    if len(ref) != 1:
        return _report("reset, exact", False, f"reference is not deterministic: {ref}")

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(reset_pure, torch.tensor([angles], device="cuda"),
                             shots_count=256)
    got = _keys(out[0], _width(ref))
    ok = got == ref
    return _report("reset, exact", ok, f"cuqml {got} vs cudaq {ref}")


def check_reset_mixed() -> bool:
    """A reset on half a Bell pair: one trajectory per row, matching cudaq.sample."""
    angles = [math.pi / 2]
    refs = [_cudaq_counts(reset_mixed, angles, shots=200, seed=SEED + i)
            for i in range(REPEATS * 14)]
    if any(len(r) != 1 for r in refs):
        return _report("reset, one trajectory", False,
                       "cudaq.sample returned more than one outcome in a call")

    cudaq.set_target(TARGET)
    cudaq.set_random_seed(SEED)
    n = len(refs)
    out = cuqml.sample_batch(reset_mixed, torch.tensor([angles] * n, device="cuda"),
                             shots_count=200)
    width = _width(refs[0])
    mine = [_keys(out[i], width) for i in range(n)]
    if any(len(m) != 1 for m in mine):
        return _report("reset, one trajectory", False,
                       "a cuqml row returned more than one outcome")

    # Both sides give one outcome per execution, so the distribution to compare is the
    # one over executions. The bar is CUDA-Q against itself: split its runs into halves
    # several ways and take the widest disagreement it shows with itself. Nothing here
    # is a chosen number -- a threshold written by hand would only encode a belief
    # about how far apart two 40-execution samples should land.
    pool = lambda ds: {k: sum(d.get(k, 0) for d in ds) for k in set().union(*ds)}
    half = n // 2
    self_tvd = []
    for i in range(0, n, max(1, n // 8)):
        rotated = refs[i:] + refs[:i]
        self_tvd.append(_tvd(pool(rotated[:half]), pool(rotated[half:])))
    bar = max(self_tvd) * MARGIN
    got = _tvd(pool(mine), pool(refs))
    ok = got <= bar
    return _report("reset, one trajectory", ok,
                   f"{n} executions each; tvd {got:.4f} vs cudaq-vs-itself "
                   f"{max(self_tvd):.4f}, bar {bar:.4f}; "
                   f"cuqml {pool(mine)} vs cudaq {pool(refs)}")


def check_seeding() -> bool:
    """``cudaq.set_random_seed`` must reach every draw cuqml makes.

    The gap this pins was silent: the base class defines ``setRandomSeed`` as a
    do-nothing default, so the call was accepted and ignored and results were simply
    unreproducible. ``qpp-cpu`` is checked the same way in the same run, so the bar is
    what CUDA-Q itself delivers rather than a property asserted here.

    All four routes are covered, including ``observe_batch(shots_count > 0)`` -- its
    draw is a ``torch.binomial`` rather than a shot, and it is the one an audit of the
    collapse/sample sites alone would miss.
    """
    ok = True

    for target in (REFERENCE, TARGET):
        def draw(seed, t=target):
            return _cudaq_counts(spread, [0.7, 1.1, 0.3], shots=400, target=t, seed=seed)
        same, differs = draw(11) == draw(11), draw(11) != draw(12)
        ok = _report(f"cudaq.sample seeded on {target}", same and differs,
                     f"reseed identical: {same}; a different seed differs: {differs}") and ok

    cudaq.set_target(TARGET)
    params = torch.tensor([[0.7, 1.1, 0.3]], device="cuda")

    def sampled(seed):
        cudaq.set_random_seed(seed)
        return cuqml.sample_batch(spread, params, shots_count=400)
    same = torch.equal(sampled(11), sampled(11))
    differs = not torch.equal(sampled(11), sampled(12))
    ok = _report("sample_batch seeded", same and differs,
                 f"reseed identical: {same}; a different seed differs: {differs}") and ok

    def estimated(seed):
        cudaq.set_random_seed(seed)
        return cuqml.observe_batch(spread, cudaq.spin.z(0), params, shots_count=500)
    same = torch.equal(estimated(11), estimated(11))
    differs = not torch.equal(estimated(11), estimated(12))
    ok = _report("observe_batch(shots) seeded", same and differs,
                 f"reseed identical: {same}; a different seed differs: {differs}") and ok

    def collapsed(seed):
        cudaq.set_random_seed(seed)
        return cuqml.get_state_batch(partial, torch.tensor([[0.7, 1.1, 0.3]] * 8,
                                                           device="cuda"))
    same = torch.equal(collapsed(11), collapsed(11))
    differs = not torch.equal(collapsed(11), collapsed(12))
    ok = _report("get_state_batch collapse seeded", same and differs,
                 f"reseed identical: {same}; a different seed differs: {differs}") and ok

    # A kernel measured part-way, collapsed where it measures: a draw per row at each
    # measurement. cudaq.get_state on qpp-cpu is held to the same test, over 40 calls.
    def stated(seed):
        cudaq.set_target(REFERENCE)
        cudaq.set_random_seed(seed)
        return np.stack([np.array(cudaq.get_state(midcircuit, [0.7]), dtype=complex)
                         for _ in range(40)])
    same = np.array_equal(stated(11), stated(11))
    differs = not np.array_equal(stated(11), stated(12))
    ok = _report(f"cudaq.get_state seeded on {REFERENCE}", same and differs,
                 f"reseed identical: {same}; a different seed differs: {differs}") and ok

    cudaq.set_target(TARGET)

    def part_way(seed):
        cudaq.set_random_seed(seed)
        return cuqml.get_state_batch(midcircuit, torch.tensor([[0.7]] * 8, device="cuda"))
    same = torch.equal(part_way(11), part_way(11))
    differs = not torch.equal(part_way(11), part_way(12))
    ok = _report("get_state_batch, part-way, seeded", same and differs,
                 f"reseed identical: {same}; a different seed differs: {differs}") and ok
    return ok


def check_accessors() -> bool:
    """The four accessors against ``cudaq.SampleResult``'s own, on the same circuit.

    Two kinds of claim, checked separately. The bit manipulation is checked EXACTLY,
    against cuqml's own full counts marginalised by hand -- that is where a wrong shift
    would hide, and no sampling noise enters it. The semantics are then checked against
    CUDA-Q statistically, with CUDA-Q's own run-to-run spread as the bar.
    """
    angles = [0.9, 1.7, 2.4]
    ref = _cudaq_counts(basis3, angles, shots=SHOTS, seed=SEED)
    ref2 = _cudaq_counts(basis3, angles, shots=SHOTS, seed=SEED + 1)

    cudaq.set_target(TARGET)
    cudaq.set_random_seed(SEED)
    out = cuqml.sample_batch(basis3, torch.tensor([angles] * 2, device="cuda"),
                             shots_count=SHOTS)
    mine = _keys(out[0], _width(ref))
    ok = True

    top = max(mine, key=mine.get)
    ok = _report("most_probable vs cudaq", out.most_probable()[0] == ref_top(ref)
                 and out.most_probable()[0] == top,
                 f"cuqml {out.most_probable()[0]!r} vs cudaq {ref_top(ref)!r}") and ok

    exact = all(int(out.count(k)[0]) == mine.get(k, 0) for k in mine)
    frac = abs(int(out.count(top)[0]) - ref.get(top, 0)) / SHOTS
    ok = _report("count: exact, and near cudaq's", exact and frac < 0.05,
                 f"matches own histogram: {exact}; |cuqml - cudaq|/N = {frac:.4f}") and ok

    # Marginalising by hand from cuqml's own keys -- exact, so a wrong shift cannot pass.
    worst_self, worst_cross, bar = 0.0, 0.0, 0.0
    for idx in ([0], [1], [0, 2], [2, 0]):
        want = {}
        for key, c in mine.items():
            want["".join(key[j] for j in sorted(set(idx)))] = \
                want.get("".join(key[j] for j in sorted(set(idx))), 0) + c
        got = _keys(out.get_marginal_counts(idx)[0], len(set(idx)))
        worst_self = max(worst_self, _tvd(got, want) if want else 1.0)
        rm, rm2 = ref.copy(), ref2.copy()
        def marg(counts, ii):
            m = {}
            for key, c in counts.items():
                kk = "".join(key[j] for j in sorted(set(ii)))
                m[kk] = m.get(kk, 0) + c
            return m
        worst_cross = max(worst_cross, _tvd(got, marg(rm, idx)))
        bar = max(bar, _tvd(marg(rm, idx), marg(rm2, idx)))
    ok = _report("get_marginal_counts", worst_self == 0.0
                 and worst_cross <= max(bar, 1e-12) * MARGIN,
                 f"exact vs own keys: {worst_self:.1e}; vs cudaq {worst_cross:.4f}, "
                 f"cudaq-vs-itself {bar:.4f}, bar {bar * MARGIN:.4f}") and ok

    try:
        out.most_probable("other")
        ok = _report("a named register is refused", False, "it did not raise") and ok
    except ValueError as e:
        msg = " ".join(str(e).split())
        ok = _report("a named register is refused", "__global__" in msg,
                     msg[:66] + "...") and ok
    return ok



def check_refusals() -> bool:
    """The cases that must raise, and name themselves."""
    cudaq.set_target(TARGET)
    p = torch.tensor([[1.0]], device="cuda")
    ok = True

    for fn, name in ((cuqml.observe_batch, "observe_batch"),
                     (cuqml.get_state_batch, "get_state_batch")):
        try:
            if name == "observe_batch":
                fn(reset_unmeasured, cudaq.spin.z(0), p)
            else:
                fn(reset_unmeasured, p)
            ok = _report(f"{name} refuses reset", False, "it did not raise") and ok
        except NotImplementedError as e:
            msg = " ".join(str(e).split())
            named = "reset" in msg and "qubit 0" in msg
            ok = _report(f"{name} refuses reset", named, msg[:66] + "...") and ok

    try:
        from cuqml.core.sampling import pack_bits
        pack_bits(torch.zeros(1, dtype=torch.int64), list(range(64)))
        ok = _report("pack_bits refuses 64 qubits", False, "it did not raise") and ok
    except ValueError as e:
        ok = _report("pack_bits refuses 64 qubits", "63" in str(e), str(e)[:70]) and ok

    try:
        cuqml.sample_batch(spread, torch.tensor([[0.1, 0.2, 0.3]], device="cuda"),
                           shots_count=0)
        ok = _report("shots_count must be positive", False, "it did not raise") and ok
    except ValueError as e:
        ok = _report("shots_count must be positive", "positive" in str(e), str(e)[:70]) and ok

    # An outcome cannot be differentiated, and saying so beats handing back an int64
    # tensor whose dead edge only surfaces at some later .backward().
    grad_params = torch.tensor([[0.1, 0.2, 0.3]], device="cuda", requires_grad=True)
    try:
        cuqml.sample_batch(spread, grad_params, shots_count=8)
        ok = _report("sampling refuses requires_grad", False, "it did not raise") and ok
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        ok = _report("sampling refuses requires_grad",
                     "discrete" in msg and "gradient" in msg, msg[:66] + "...") and ok
    return ok


def check_slices() -> bool:
    """A batch whose states do not fit at once is drawn in slices, and refused only where
    not one row fits.

    The readings are stood in for as a GPU with that much to claim and nothing cached
    reports them, so the batch is one the engine used to refuse while its own loop could
    run it. Eight rows of ``padded``, by what may be claimed: exactly the eight rows'
    states, where the batch is whole and the budget asked once -- its shots do not decide
    that, or a call that always ran whole would be sliced; three rows' states and half a
    row's over for their shots, in slices of 3, 3 and 2; three rows' states and less over
    than their place in the result, where the shots make it two a slice; and a byte short
    of two rows' states, a row at a time. Seven rows have one certain outcome, so every
    row either side of a seam equals ``cudaq.sample``'s with no tolerance; the eighth's
    histogram is held to CUDA-Q's spread against itself. A ``reset`` -- a draw of its own
    in every slice -- runs a row at a time, exactly. Seeded and sliced alike, a call
    repeats byte for byte; sliced, it does not draw what it draws whole.

    A key's order is the program's and a slice is the batch's, and the two meet in one
    line. So eight basis rows of ``padded_out_of_order``, on each of which the reference
    is first seen to give two different keys, are drawn in slices of 3, 3 and 2 and a row
    at a time under each flag, every row ``cudaq.sample``'s key under the same flag.

    The slices are sized with the result already held. For that the budget stood in
    shrinks as torch allocates, which is what the real one does: three and a half rows'
    states and draws may be claimed, and once the result has taken its share two fit.

    And where not one row fits the batch is refused before anything is drawn, by the
    batch and the shots that were asked for, with the figures judged by and what would
    help: a byte short of one row's states, fewer qubits; where the result leaves no
    room for a row beside it, a smaller batch or fewer shots; and where one row's shots
    alone do not fit, fewer shots and not a smaller batch.
    """
    from cuqml.core import memory, sampling as engine

    certain = [[math.pi * ((r + 1) >> i & 1) for i in range(4)] for r in range(7)]
    spread_row = [0.7, 1.1, 0.3, 2.0]
    ref = [_cudaq_counts(padded, row) for row in certain]
    refs = [_cudaq_counts(padded, spread_row, seed=SEED + i) for i in range(REPEATS)]
    resets = [[0.3], [1.0], [1.7], [2.4], [2.9]]
    ref_reset = [_cudaq_counts(reset_padded, row, shots=256) for row in resets]
    if any(len(r) != 1 for r in ref + ref_reset):
        return _report("a batch run in slices", False, "a reference is not deterministic")
    unordered = [[math.pi * (v >> i & 1) for i in range(4)]
                 for v in (1, 2, 3, 4, 5, 6, 9, 10)]
    ref_order = {flag: [dict(_cudaq_flagged(padded_out_of_order, row, flag,
                                            EXPLICIT_EXACT_SHOTS).items())
                        for row in unordered] for flag in (False, True)}
    if any(len(a) != 1 or len(b) != 1 or a == b
           for a, b in zip(ref_order[False], ref_order[True])):
        return _report("a batch run in slices", False,
                       f"the reference does not tell the two key orders apart: {ref_order}")
    self_tvd = [_tvd(refs[i], refs[j])
                for i in range(REPEATS) for j in range(i + 1, REPEATS)]
    bar = max(self_tvd) * MARGIN

    cudaq.set_target(TARGET)
    params = torch.tensor(certain + [spread_row], device="cuda")
    width = _width(ref[0])
    states = memory.state_bytes(16, 1, 4) * memory.SAMPLE         # one fp32 row's
    info, budget, draw = torch.cuda.mem_get_info, memory.budget, engine.sample
    total = info()[1]
    sizes, asked = [], []

    def stand_in(room: int) -> None:
        memory.budget = lambda: asked.append(room) or room
        torch.cuda.mem_get_info = lambda *_: (int(room / memory.HEADROOM), total)

    def sampled(kernel, rows, shots, explicit=False):
        sizes.clear()
        asked.clear()
        cudaq.set_random_seed(SEED)
        return cuqml.sample_batch(kernel, rows, shots_count=shots,
                                  explicit_measurements=explicit)

    problems, worst, whole = [], 0.0, None
    try:
        engine.sample = lambda probs, *a, **k: (sizes.append(probs.shape[0])
                                                or draw(probs, *a, **k))
        for label, room, want in (
                ("whole", 8 * states, [8]),
                ("three slices", 7 * states // 2, [3, 3, 2]),
                ("two a slice", 3 * states + 3 * SHOTS * 8 - 1, [2, 2, 2, 2]),
                ("a row at a time", 2 * states - 1, [1] * 8)):
            stand_in(room)
            try:
                out = sampled(padded, params, SHOTS)
            except torch.cuda.OutOfMemoryError as e:
                problems.append(f"{label}: refused: {' '.join(str(e).split())[:100]}")
                continue
            if sizes != want:
                problems.append(f"{label}: slices of {sizes}, not {want}")
            if want == [8]:
                whole = out
                if len(asked) != 1:
                    problems.append(f"{label}: the budget was asked {len(asked)} times")
            elif whole is not None and torch.equal(out, whole):
                problems.append(f"{label}: drew what the whole call draws")
            wrong = [r for r in range(7) if _keys(out[r], width) != ref[r]]
            if wrong:
                problems.append(f"{label}: rows {wrong} differ from cudaq.sample")
            worst = max([worst] + [_tvd(_keys(out[7], width), r) for r in refs])
            if not torch.equal(out, sampled(padded, params, SHOTS)):
                problems.append(f"{label}: reseeded and sliced alike, the draws differ")

        # Fifteen times the shots, so that the result is worth a row: 3.84 MB of it,
        # beside 3.49 MB a row of states and draws. Collected first: a kernel's first call
        # leaves its state to the collector, and freed mid-call it would read as room.
        many = 15 * SHOTS
        room = 7 * (states + 32 * many) // 2
        stand_in(room)
        gc.collect()
        held = torch.cuda.memory_allocated()
        memory.budget = lambda: room - int(
            memory.HEADROOM * (torch.cuda.memory_allocated() - held))
        try:
            out = sampled(padded, params, many)
            wrong = [r for r in range(7)
                     if _keys(out[r], width) != dict.fromkeys(ref[r], many)]
            if wrong or sizes != [2, 2, 2, 2]:
                problems.append(f"the result held: rows {wrong} differ, in slices of "
                                f"{sizes}, not two a slice")
        except torch.cuda.OutOfMemoryError as e:
            problems.append(f"the result held: refused: {' '.join(str(e).split())[:100]}")

        stand_in(2 * states - 1)
        try:
            out = sampled(reset_padded, torch.tensor(resets, device="cuda"), 256)
            wrong = [r for r in range(len(resets)) if _keys(out[r], width) != ref_reset[r]]
            if wrong or sizes != [1] * len(resets):
                problems.append(f"reset: rows {wrong} differ, in slices of {sizes}")
        except torch.cuda.OutOfMemoryError as e:
            problems.append(f"reset: refused: {' '.join(str(e).split())[:100]}")

        unordered_rows = torch.tensor(unordered, device="cuda")
        for flag in (False, True):
            for room, want in ((7 * states // 2, [3, 3, 2]), (2 * states - 1, [1] * 8)):
                label = f"explicit={flag}, slices of {want[0]}"
                stand_in(room)
                try:
                    out = sampled(padded_out_of_order, unordered_rows, EXPLICIT_EXACT_SHOTS,
                                  flag)
                except torch.cuda.OutOfMemoryError as e:
                    problems.append(f"{label}: refused: {' '.join(str(e).split())[:100]}")
                    continue
                wrong = [r for r in range(len(unordered))
                         if _keys(out[r], 5) != ref_order[flag][r]]
                if wrong or sizes != want:
                    problems.append(f"{label}: rows {wrong} differ from cudaq.sample "
                                    f"under the flag, in slices of {sizes}")

        # (name, what may be claimed, the shots, what the refusal must say, and must not)
        for label, room, shots, names, never in (
                ("a byte short of one row's states", states - 1, SHOTS,
                 ("cuqml.sample_batch: 16 qubits x batch 8 needs", "reduce the qubit count",
                  "a smaller batch cannot help"), ("reduce the batch", "shots")),
                ("a result that leaves no room for a row", 4 * states, many,
                 (f"cuqml.sample_batch: 16 qubits x batch 8 x {many} shots needs",
                  "of it the result", "reduce the batch or shots_count"),
                 ("cannot help", "qubit count")),
                ("one row's shots alone", 2 * states - 1, 250 * SHOTS,
                 (f"cuqml.sample_batch: 16 qubits x batch 8 x {250 * SHOTS} shots needs",
                  "of it the result", "reduce shots_count: one row alone needs about"),
                 ("reduce the batch", "qubit count"))):
            stand_in(room)
            names += (f"only {room / 1e9:.2f} GB may be claimed, {memory.HEADROOM:.0%} of "
                      f"the {room / memory.HEADROOM / 1e9:.2f} GB free or cached of "
                      f"{total / 1e9:.2f} GB",)
            try:
                sampled(padded, params, shots)
                problems.append(f"{label}: it ran")
            except torch.cuda.OutOfMemoryError as e:
                text = " ".join(str(e).split())
                missing = [t for t in names if t not in text]
                if missing or any(t in text for t in never) or sizes:
                    problems.append(f"{label}: lacks {missing}: {text[:100]}")
    finally:
        torch.cuda.mem_get_info, memory.budget, engine.sample = info, budget, draw
    if worst > bar:
        problems.append(f"the spread row is {worst:.4f} from cudaq.sample, bar {bar:.4f}")
    return _report("a batch run in slices", not problems,
                   "; ".join(problems) if problems else
                   f"whole, 3+3+2, two a slice and a row at a time: 7 certain rows exact, "
                   f"the eighth {worst:.4f} vs cudaq-vs-itself {max(self_tvd):.4f}, bar "
                   f"{bar:.4f}; a reset exact; out of ascending order, each flag's key exact "
                   f"in slices; refused where no row fits, by its states or by its shots")


#: Basis states of ``out_of_order``'s four wires on which its two keys differ, and between
#: them every key position holds a 0 and a 1.
ORDER_ROWS = [[math.pi, 0.0, 0.0, 0.0], [0.0, 0.0, math.pi, 0.0],
              [math.pi, math.pi, 0.0, math.pi], [0.0, math.pi, math.pi, math.pi]]
#: A state of them whose three measured wires have unequal marginals, so the two orders
#: are two distributions.
ORDER_ANGLES = [0.9, 1.7, 2.4, 0.5]
#: Shots where the reference runs under explicit_measurements. There ``cudaq.sample``
#: executes the kernel once per shot -- 0.05 ms on an idle machine, but measured at 0.2 s
#: on one loaded past its cores -- so the flagged checks draw fewer than SHOTS. A basis
#: state needs few. A distribution's bar is CUDA-Q against itself at the same count, so at
#: half of SHOTS it is root two wider than SHOTS would make it: it holds the key's order
#: and the flagged draw to that bar, and ``check_draw`` holds the draw itself at SHOTS.
EXPLICIT_SHOTS = 2000
EXPLICIT_EXACT_SHOTS = 16


def check_explicit_order() -> bool:
    """Basis states measured out of ascending order, under each flag, with no tolerance.

    The reference is held to its own premise first -- one key per row, and another under
    the flag -- so a key in the wrong order cannot pass for the right one. Both
    precisions, since each is a build of its own. The last kernel computes an angle from
    its arguments and applies a parametric gate after its mz calls: under the flag the
    gates end where CUDA-Q drew, and the IR the computed angle is read from does not.
    """
    ok = True
    for kernel, rows in ((out_of_order, ORDER_ROWS),
                         (gate_after_mz, [[math.pi, 0.0], [0.0, math.pi]]),
                         (computed_then_gate, [[math.pi / 2, 0.0, 0.0],
                                               [0.0, math.pi, math.pi]])):
        refs = {flag: [dict(_cudaq_flagged(kernel, r, flag, EXPLICIT_EXACT_SHOTS).items())
                       for r in rows] for flag in (False, True)}
        if any(len(a) != 1 or len(b) != 1 or a == b
               for a, b in zip(refs[False], refs[True])):
            ok = _report(f"{kernel.name}: mz order, exact", False,
                         f"the reference does not tell the two orders apart: {refs}")
            continue
        for flag in (False, True):
            want = [next(iter(r)) for r in refs[flag]]
            got = {}
            for option, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
                cudaq.set_target(TARGET, option=option)
                params = torch.tensor(rows, dtype=dtype, device="cuda")
                out = cuqml.sample_batch(kernel, params, shots_count=EXPLICIT_EXACT_SHOTS,
                                         explicit_measurements=flag)
                got[option] = [_keys(out[i], len(want[0])) for i in range(len(rows))]
            shown = {option: ["/".join(keys) for keys in mine]
                     for option, mine in got.items()}
            ok = _report(f"{kernel.name}, explicit={flag}",
                         all(mine == refs[flag] for mine in got.values()),
                         f"cuqml {shown} vs cudaq {want}") and ok
    return ok


def check_explicit_draw() -> bool:
    """The flagged draw on a spread state, with CUDA-Q's own run-to-run spread as the bar.

    ``check_draw``'s test, of the key in the order the mz calls ran and of its marginals,
    which are positions in that key. The state's two orders are two distributions, and the
    unflagged shots are held OUTSIDE the bar the flagged ones are held inside -- which is
    what says the order was tested, rather than a state that cannot tell.
    """
    refs = [_cudaq_flagged(out_of_order, ORDER_ANGLES, True, EXPLICIT_SHOTS, SEED + 100 + i)
            for i in range(REPEATS)]
    marginals = ([0], [1], [0, 2], [2, 0])
    ref_keys = [dict(r.items()) for r in refs]
    ref_marginals = [[dict(r.get_marginal_counts(idx).items()) for idx in marginals]
                     for r in refs]

    cudaq.set_target(TARGET)
    cudaq.set_random_seed(SEED)
    params = torch.tensor([ORDER_ANGLES] * REPEATS, device="cuda")
    outs = {flag: cuqml.sample_batch(out_of_order, params, shots_count=EXPLICIT_SHOTS,
                                     explicit_measurements=flag) for flag in (True, False)}
    pairs = [(i, j) for i in range(REPEATS) for j in range(i + 1, REPEATS)]
    ok = True

    self_tvd = [_tvd(ref_keys[i], ref_keys[j]) for i, j in pairs]
    cross = {flag: [_tvd(_keys(out[i], 3), r) for i in range(REPEATS) for r in ref_keys]
             for flag, out in outs.items()}
    bar = max(self_tvd) * MARGIN
    ok = _report("explicit: draw vs cudaq.sample",
                 max(cross[True]) <= bar < min(cross[False]),
                 f"cuqml {max(cross[True]):.4f} vs cudaq-vs-itself {max(self_tvd):.4f}, "
                 f"bar {bar:.4f}; unflagged {min(cross[False]):.4f}") and ok

    self_tvd = [_tvd(ref_marginals[i][k], ref_marginals[j][k])
                for i, j in pairs for k in range(len(marginals))]
    cross = {flag: [_tvd(_keys(out.get_marginal_counts(idx)[i], len(set(idx))), r[k])
                    for k, idx in enumerate(marginals)
                    for i in range(REPEATS) for r in ref_marginals]
             for flag, out in outs.items()}
    bar = max(self_tvd) * MARGIN
    ok = _report("explicit: marginals vs cudaq's",
                 max(cross[True]) <= bar < min(cross[False]),
                 f"cuqml {max(cross[True]):.4f} vs cudaq-vs-itself {max(self_tvd):.4f}, "
                 f"bar {bar:.4f}; unflagged {min(cross[False]):.4f}") and ok
    return ok


def check_explicit_accessors() -> bool:
    """Under the flag, each accessor against ``cudaq.SampleResult``'s own under it.

    On basis states, where every accessor has one answer and no noise enters: the two rows'
    keys are each other's complement, so every position of the key is read as a 0 and as a
    1, and a key in the other order answers differently.
    """
    rows = ORDER_ROWS[:2]
    marginals = ([0], [1], [2], [0, 2], [2, 0], [1, 2])
    refs = [_cudaq_flagged(out_of_order, r, True, EXPLICIT_EXACT_SHOTS) for r in rows]
    names = [list(r.register_names) for r in refs]
    want = {
        "most_probable": [r.most_probable() for r in refs],
        "count": [[r.count(format(v, "03b")) for r in refs] for v in range(8)],
        "expectation": [r.expectation() for r in refs],
        "marginal counts": [[dict(r.get_marginal_counts(idx).items()) for r in refs]
                            for idx in marginals],
        "shot sequence": [list(r.get_sequential_data()) for r in refs],
    }

    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(out_of_order, torch.tensor(rows, device="cuda"),
                             shots_count=EXPLICIT_EXACT_SHOTS, explicit_measurements=True)
    got = {
        "most_probable": out.most_probable(),
        "count": [out.count(format(v, "03b")).tolist() for v in range(8)],
        "expectation": out.expectation().tolist(),
        "marginal counts": [[_keys(out.get_marginal_counts(idx)[i], len(set(idx)))
                             for i in range(len(rows))] for idx in marginals],
        "shot sequence": [[format(v, "03b") for v in row.tolist()] for row in out],
    }
    ok = True
    for name in want:
        ok = _report(f"explicit: {name}, exact", got[name] == want[name],
                     f"cuqml {str(got[name])[:40]} vs cudaq {str(want[name])[:40]}") and ok

    # One register on both sides, and any other name refused on both.
    try:
        out.most_probable("other")
        refused = False
    except ValueError:
        refused = True
    try:
        refs[0].most_probable("other")
        cudaq_refuses = False
    except RuntimeError:
        cudaq_refuses = True
    ok = _report("explicit: one register, as cudaq's",
                 names == [["__global__"]] * 2 and refused and cudaq_refuses,
                 f"cudaq's register_names {names[0]}; another name refused by cuqml: "
                 f"{refused}, by cudaq: {cudaq_refuses}") and ok
    return ok


def check_explicit_refusals() -> bool:
    """Under the flag, a key a batch cannot give is refused by name -- and CUDA-Q is first
    seen to draw it that way.

    A qubit measured again, or measured on after a gate on it, makes CUDA-Q draw a shot's
    key in parts, each from the state where it stood: its key then holds a bit per draw,
    more than the kernel has measured qubits. ``sample_batch`` draws a row's shots from
    one state, so it refuses, and the call it names instead -- ``cudaq.sample`` under the
    flag on the cuqml target -- must give CUDA-Q's key. Without the flag the same kernels
    still run. Measurements that all come before any gate CUDA-Q draws before any gate: its
    key is then the same on rows whose states differ, there is no circuit to batch, and
    the refusal is held to the same. A kernel with no ``mz`` is refused by
    ``cudaq.sample`` itself under the flag, and here in the same words; and a reset keeps
    the refusal it had, also where the kernel goes on to measure that qubit again.
    """
    row = [math.pi, 0.0]
    p = torch.tensor([row], device="cuda")
    shots = EXPLICIT_EXACT_SHOTS
    remedy = ("explicit_measurements=True", "cudaq.sample(")
    ok = True

    def flagged(kernel, *names: str) -> tuple[bool, str]:
        """Whether the flag is refused on ``kernel`` naming each of ``names``, and how."""
        try:
            cuqml.sample_batch(kernel, p, shots_count=shots, explicit_measurements=True)
        except NotImplementedError as e:
            msg = " ".join(str(e).split())
            return all(name in msg for name in names), msg
        except Exception as e:  # noqa: BLE001
            return False, f"it raised {type(e).__name__}: {' '.join(str(e).split())}"
        return False, "it did not raise"

    for kernel in (measured_twice, measured_on):
        ref = dict(_cudaq_flagged(kernel, row, True, shots).items())
        plain = dict(_cudaq_flagged(kernel, row, False, shots).items())
        cudaq.set_target(TARGET)
        own = dict(cudaq.sample(kernel, row, shots_count=shots,
                                explicit_measurements=True).items())
        named, msg = flagged(kernel, *remedy)
        unflagged = _keys(cuqml.sample_batch(kernel, p, shots_count=shots)[0], _width(plain))
        ok = _report(f"explicit: {kernel.name} refused",
                     named and _width(ref) > 2 and own == ref and unflagged == plain,
                     f"cudaq's key {sorted(ref)}, {_width(ref)} bits of 2 qubits; "
                     f"cudaq.sample on {TARGET} {sorted(own)}; unflagged {sorted(unflagged)} "
                     f"vs cudaq {sorted(plain)}; {msg[:60]}...") and ok

    # Drawn before any gate: one flagged key on two rows whose unflagged keys differ.
    refs = {flag: [dict(_cudaq_flagged(measured_first, r, flag, shots).items())
                   for r in (row, row[::-1])] for flag in (True, False)}
    ref, plain = refs[True][0], refs[False][0]
    cudaq.set_target(TARGET)
    own = dict(cudaq.sample(measured_first, row, shots_count=shots,
                            explicit_measurements=True).items())
    named, msg = flagged(measured_first, *remedy, "before any gate")
    unflagged = _keys(cuqml.sample_batch(measured_first, p, shots_count=shots)[0],
                      _width(plain))
    ok = _report("explicit: measured_first refused",
                 named and ref == refs[True][1] and plain != refs[False][1]
                 and own == ref and unflagged == plain,
                 f"cudaq's key {sorted(ref)} on both rows, where unflagged it is "
                 f"{sorted(plain)} and {sorted(refs[False][1])}; cudaq.sample on {TARGET} "
                 f"{sorted(own)}; unflagged {sorted(unflagged)}; {msg[:60]}...") and ok

    angles = [0.7, 1.1, 0.3]

    def refusal(call) -> str | None:
        try:
            call()
        except RuntimeError as e:
            return " ".join(str(e).split())
        return None

    want = refusal(lambda: _cudaq_flagged(spread, angles, True, 8))
    cudaq.set_target(TARGET)
    params = torch.tensor([angles], device="cuda")
    got = refusal(lambda: cuqml.sample_batch(spread, params, shots_count=8,
                                             explicit_measurements=True))
    after = cuqml.sample_batch(spread, params, shots_count=8)
    ok = _report("explicit: no mz refused, as cudaq", want is not None and got == want
                 and tuple(after.shape) == (1, 8), f"cuqml: {str(got)[:60]}...") and ok

    for kernel, what in ((reset_out_of_order, "a reset still refused"),
                         (reset_measured_twice, "a reset, then mz again")):
        accepted = dict(_cudaq_flagged(kernel, row, True, shots).items())
        cudaq.set_target(TARGET)
        named, msg = flagged(kernel, "reset", "qubit 0", "per shot")
        ok = _report(f"explicit: {what}", named and len(accepted) == 1,
                     msg[:66] + "...") and ok
    return ok


@cudaq.kernel
def flipped_under_controls(theta: list[float]):
    """One basis state whatever the angles are among 0 and pi, and which one says whether
    each gate under controls fired: an rx on each of three wires, a rotation of a fourth
    under two of them, a u3 of a fifth under the fourth, and a rotation of the first
    under three controls, the third wire among them and firing on |0>."""
    q = cudaq.qvector(5)
    rx(theta[0], q[0]); rx(theta[1], q[1]); rx(theta[2], q[4])
    ry.ctrl(theta[3], q[1], q[0], q[2])
    u3.ctrl(theta[4], 0.0, 0.0, q[2], q[3])
    rx.ctrl(theta[5], q[3], ~q[4], q[2], q[0])
    mz(q)


@cudaq.kernel
def spread_under_controls(theta: list[float]):
    """``spread`` with its entanglers turned into rotations under two controls and a u3
    under one, at angles of their own: a wide support again, and no ``mz``."""
    q = cudaq.qvector(3)
    for i in range(3):
        ry(theta[i], q[i])
    rx.ctrl(theta[3], q[2], q[0], q[1])
    u3.ctrl(theta[4], theta[5], theta[6], q[1], q[2])
    rz.ctrl(theta[7], q[1], q[2], q[0])
    for i in range(3):
        rx(theta[i], q[i])


@cudaq.kernel
def flipped_out_of_order(theta: list[float]):
    """The first two gates under controls of ``flipped_under_controls``, on four wires,
    three of them measured as 3, then 0, then 2: a key of its own under
    explicit_measurements wherever the fourth and the first wire differ."""
    q = cudaq.qvector(4)
    rx(theta[0], q[0]); rx(theta[1], q[1])
    ry.ctrl(theta[2], q[1], q[0], q[2])
    u3.ctrl(theta[3], 0.0, 0.0, q[2], q[3])
    mz(q[3])
    mz(q[0])
    mz(q[2])


def check_under_controls() -> bool:
    """Rotations under two and three controls, and u3 under one, at angles the kernel is
    given: exactly where the outcome is certain, statistically where it is not.

    ``sample_batch`` refused these on the state vector. Each row of the first batch is
    one basis state, a different one a row, in which a gate under controls either fired
    or did not: every shot must be the key ``cudaq.sample`` gives that row. Then the draw
    from a state those gates spread, held inside CUDA-Q's own run-to-run spread. And the
    key under explicit_measurements, on rows where it is not the ascending one.
    """
    pi = math.pi
    rows = [[pi, pi, 0.0, pi, pi, pi],     # every gate fires
            [pi, pi, pi, pi, pi, pi],      # the last one's negated control is set
            [pi, 0.0, 0.0, pi, pi, pi],    # one of the first one's two controls is clear
            [pi, pi, 0.0, 0.0, pi, pi],    # the first turns by nothing, so no other fires
            [pi, pi, 0.0, pi, 0.0, pi],    # u3 turns by nothing, so the last does not fire
            [pi, pi, 0.0, pi, pi, 0.0],    # the last turns by nothing
            [0.0, 0.0, 0.0, pi, pi, pi]]   # no control is set
    refs = [_cudaq_counts(flipped_under_controls, row, shots=16) for row in rows]
    # Evidence only if each row has one outcome and no two rows share it.
    keys = {next(iter(ref)) for ref in refs}
    if any(len(ref) != 1 for ref in refs) or len(keys) < len(rows):
        return _report("under controls, exact", False,
                       f"the reference is not one key a row, each its own: {refs}")
    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(flipped_under_controls, torch.tensor(rows, device="cuda"),
                             shots_count=16)
    mine = [_keys(out[i], 5) for i in range(len(rows))]
    ok = _report("under controls, exact", mine == refs,
                 f"cuqml {[next(iter(m)) for m in mine]} vs "
                 f"cudaq {[next(iter(r)) for r in refs]}")

    angles = [0.7, 1.1, 0.3, 1.9, 2.4, 0.5, 1.3, 0.9]
    refs = [_cudaq_counts(spread_under_controls, angles, seed=SEED + i)
            for i in range(REPEATS)]
    cudaq.set_target(TARGET)
    cudaq.set_random_seed(SEED)
    out = cuqml.sample_batch(spread_under_controls,
                             torch.tensor([angles] * REPEATS, device="cuda"),
                             shots_count=SHOTS)
    width = _width(refs[0])
    mine = [_keys(out[i], width) for i in range(REPEATS)]
    self_tvd = [_tvd(refs[i], refs[j]) for i in range(REPEATS) for j in range(i + 1, REPEATS)]
    cross_tvd = [_tvd(m, r) for m in mine for r in refs]
    bar = max(self_tvd) * MARGIN
    ok = _report("under controls, draw vs cudaq.sample", max(cross_tvd) <= bar,
                 f"cuqml {max(cross_tvd):.4f} (median {np.median(cross_tvd):.4f}) vs "
                 f"cudaq-vs-itself {max(self_tvd):.4f}, bar {bar:.4f}") and ok

    rows = [[pi, pi, pi, 0.0],     # the rotation fires, u3 turns by nothing
            [pi, 0.0, pi, pi]]     # one control of the rotation is clear: nothing fires
    refs = {flag: [dict(_cudaq_flagged(flipped_out_of_order, row, flag,
                                       EXPLICIT_EXACT_SHOTS).items()) for row in rows]
            for flag in (False, True)}
    if any(len(a) != 1 or len(b) != 1 or a == b for a, b in zip(refs[False], refs[True])):
        return _report("under controls, explicit=True", False,
                       f"the reference does not tell the two orders apart: {refs}")
    cudaq.set_target(TARGET)
    out = cuqml.sample_batch(flipped_out_of_order, torch.tensor(rows, device="cuda"),
                             shots_count=EXPLICIT_EXACT_SHOTS, explicit_measurements=True)
    mine = [_keys(out[i], 3) for i in range(len(rows))]
    return _report("under controls, explicit=True", mine == refs[True],
                   f"cuqml {[next(iter(m)) for m in mine]} vs "
                   f"cudaq {[next(iter(r)) for r in refs[True]]}") and ok


def check_empty_batch() -> bool:
    """sample_batch of an empty batch of a kernel that resets a qubit part-way, at fp32 and
    fp64: answered as a kernel that collapses nothing is, with no row.

    CUDA-Q has no batch to hold this to, so the same call of a kernel that collapses
    nothing is the reference. A reset collapses through the view the collapse takes of
    each row's state, which get_state_batch could not take of an empty batch. sample_batch
    draws no row of an empty batch, so this holds the shape, not the view.
    """
    ok = True
    try:
        for option, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            cudaq.set_target(TARGET, option=option)
            plain = cuqml.sample_batch(spread, torch.empty(0, 3, dtype=dtype, device="cuda"),
                                       shots_count=16)
            try:
                got = cuqml.sample_batch(reset_mixed,
                                         torch.empty(0, 1, dtype=dtype, device="cuda"),
                                         shots_count=16)
                same = got.shape == plain.shape and got.dtype == plain.dtype
                said = f"{tuple(got.shape)} {got.dtype}"
            except Exception as e:  # noqa: BLE001
                same, said = False, " ".join(str(e).split())[:80]
            ok = _report("an empty batch, a reset" + ", fp64" * (option == "fp64"), same,
                         f"{said}; collapsing nothing, {tuple(plain.shape)} {plain.dtype}") and ok
    finally:
        cudaq.set_target(TARGET)
    return ok


def main() -> int:
    print(f"reference simulator: {REFERENCE}\n")
    checks = [
        check_convention,
        check_distribution,
        check_draw,
        check_batch_independence,
        check_measured_set,
        check_midcircuit,
        check_reset_pure,
        check_reset_mixed,
        check_seeding,
        check_accessors,
        check_refusals,
        check_slices,
        check_explicit_order,
        check_explicit_draw,
        check_explicit_accessors,
        check_explicit_refusals,
        check_under_controls,
        check_empty_batch,
    ]
    results = [c() for c in checks]
    failures = results.count(False)
    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
