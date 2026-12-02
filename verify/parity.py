#!/usr/bin/env python3
"""Each CuTe primitive against an independent reference.

The reference is a plain torch contraction — it shares no code with the primitive under
test, so agreement is evidence rather than two copies of the same mistake. Every case is
timed beside its error, so a primitive that is correct but slow is visible rather than
silent.

    python verify/parity.py

Exits non-zero if any case disagrees.
"""

from __future__ import annotations

import math
import time

import torch

from cuqml.core.autograd import PauliString, group_by_flip
from cuqml.cute import ops

DTYPE = torch.float32
TOL = 2e-5


def reference(real, imag, mat, qubits, n_qubits):
    """Apply a dense gate by reshaping the state so the target qubits become axes.

    Qubit q is the axis of extent 2 at stride 2^q, so viewing the state with the target
    qubits split out and contracting them with the gate is the whole operation.
    """
    state = torch.complex(real.double(), imag.double())
    batch = state.shape[0]
    k = len(qubits)

    # (batch, above q_{k-1}, [q_{k-1}], ..., [q_0], below q_0)
    shape = [batch]
    prev = n_qubits
    for q in reversed(qubits):
        shape.append(1 << (prev - q - 1))
        shape.append(2)
        prev = q
    shape.append(1 << prev)
    view = state.reshape(shape)

    # Gate index i = sum_j bit_j << j, with bit_j the value of qubits[j]; reshaping to
    # 2k axes puts the most significant target qubit first, matching the view above.
    g = mat.reshape([2] * (2 * k)).to(torch.complex128).to(state.device)

    out_idx = "".join(chr(ord("P") + i) for i in range(k))     # gate row axes
    in_idx = "".join(chr(ord("u") + i) for i in range(k))      # gate column axes
    gaps = "".join(chr(ord("f") + i) for i in range(k + 1))    # untouched axes
    lhs = out_idx + in_idx
    rhs = "b" + "".join(gaps[i] + in_idx[i] for i in range(k)) + gaps[k]
    res = "b" + "".join(gaps[i] + out_idx[i] for i in range(k)) + gaps[k]
    got = torch.einsum(f"{lhs},{rhs}->{res}", g, view).reshape(batch, -1)
    return got.real, got.imag


def random_gate(k, generator):
    """A random unitary on k qubits, so errors cannot hide behind a near-identity."""
    d = 1 << k
    a = torch.randn(d, d, dtype=torch.complex128, generator=generator)
    q, r = torch.linalg.qr(a)
    return q * (r.diagonal().sgn().unsqueeze(0))


def timed(fn, *args):
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 20 * 1e3


CASES = [
    # (n_qubits, batch, qubits) — low, high and split target sets, since coalescing
    # depends on where the targets sit.
    (14, 1, [0]), (14, 1, [13]), (14, 8, [5]),
    (14, 1, [0, 1]), (14, 1, [0, 13]), (14, 8, [6, 7]),
    (14, 1, [0, 1, 2]), (14, 1, [2, 7, 12]),
    (14, 1, [0, 1, 2, 3]),
]


def masked_reference(real, imag, mat, controls, states, target, n_qubits):
    """Embed the controlled gate as a dense gate over controls + target, then reuse the
    dense reference — so the two primitives are checked against one another's meaning."""
    qubits = sorted(list(controls) + [target])
    k = len(qubits)
    d = 1 << k
    big = torch.eye(d, dtype=torch.complex128)
    tpos = qubits.index(target)
    fixed = sum(1 << qubits.index(c) for c, s in zip(controls, states) if s)
    mask = sum(1 << qubits.index(c) for c in controls)
    for j in range(d):
        if (j & mask) != fixed or (j >> tpos) & 1:
            continue
        j1 = j | (1 << tpos)
        big[j, j] = mat[0, 0]; big[j, j1] = mat[0, 1]
        big[j1, j] = mat[1, 0]; big[j1, j1] = mat[1, 1]
    return reference(real, imag, big, qubits, n_qubits)


MASKED_CASES = [
    # (n, batch, controls, polarities, target)
    (14, 1, [0], [1], 1),
    (14, 1, [5], [0], 2),
    (14, 8, [0, 1], [1, 1], 7),
    (14, 1, [3, 9], [1, 0], 0),
    (14, 1, [0, 1, 2], [1, 1, 1], 13),
    (14, 1, [1, 4, 8, 11], [1, 0, 1, 1], 6),
]


def check_masked(gen) -> int:
    failures = 0
    print(f"\n{'masked case':40} {'max err':>10} {'ms':>9}")
    for n, batch, controls, states, target in MASKED_CASES:
        mat = random_gate(1, gen)
        r0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        i0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        want_r, want_i = masked_reference(r0, i0, mat, controls, states, target, n)

        r, i = r0.clone(), i0.clone()
        mr, mi = mat.real.contiguous(), mat.imag.contiguous()
        ops.cute_apply_masked(r, i, mr, mi, controls, states, target, n)
        err = max(float((r.double() - want_r).abs().max()),
                  float((i.double() - want_i).abs().max()))
        ok = err < TOL
        failures += not ok
        t = timed(lambda: ops.cute_apply_masked(
            r0.clone(), i0.clone(), mr, mi, controls, states, target, n))
        label = f"n={n} b={batch} c={controls}->{target}"
        print(f"{label:40} {err:10.2e} {t:9.3f}"
              f"{'' if ok else '  <-- MISMATCH'}")
    return failures


#: (n, batch, controls, polarities, targets) — a dense block under controls, which is
#: the shape neither of the two primitives this replaced could express. k=1 rows are the
#: old masked case, so they pin that the merge did not change it.
CTRL_DENSE_CASES = [
    (12, 1, [0], [1], [1, 2]),
    (12, 1, [5], [0], [1, 3]),
    (12, 8, [0, 1], [1, 1], [4, 9]),
    (12, 1, [2, 6, 9], [1, 0, 1], [0, 11]),
    (12, 1, [3], [1], [7]),
    (12, 1, [0, 1, 2, 3], [1, 1, 0, 1], [8, 10]),
]


def controlled_dense_reference(real, imag, mat, controls, states, targets, n_qubits):
    """Embed the controlled gate as a dense one over controls + targets.

    The same trick ``masked_reference`` uses at k=1, generalised: the two primitives are
    then checked against one another's meaning rather than against a second copy of the
    same indexing.
    """
    qubits = sorted(list(controls) + list(targets))
    k, d = len(targets), 1 << (len(controls) + len(targets))
    big = torch.eye(d, dtype=torch.complex128)
    tpos = [qubits.index(t) for t in targets]
    fixed = sum(1 << qubits.index(c) for c, s in zip(controls, states) if s)
    mask = sum(1 << qubits.index(c) for c in controls)
    for j in range(d):
        if (j & mask) != fixed:
            continue
        col = sum(((j >> tpos[b]) & 1) << b for b in range(k))
        for row in range(1 << k):
            j2 = j
            for b in range(k):
                j2 = (j2 & ~(1 << tpos[b])) | (((row >> b) & 1) << tpos[b])
            big[j2, j] = mat[row, col]
    return reference(real, imag, big, qubits, n_qubits)


def check_controlled_dense(gen) -> int:
    failures = 0
    print(f"\n{'controlled-dense case':40} {'max err':>10} {'ms':>9}")
    for n, batch, controls, states, targets in CTRL_DENSE_CASES:
        mat = random_gate(len(targets), gen)
        r0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        i0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        want_r, want_i = controlled_dense_reference(r0, i0, mat, controls, states,
                                                    targets, n)
        mr, mi = mat.real.contiguous(), mat.imag.contiguous()
        r, i = r0.clone(), i0.clone()
        ops.cute_apply_dense(r, i, mr, mi, targets, n,
                             controls=controls, control_states=states)
        err = max(float((r.double() - want_r).abs().max()),
                  float((i.double() - want_i).abs().max()))
        ok = err < TOL
        failures += not ok
        t = timed(lambda: ops.cute_apply_dense(r0.clone(), i0.clone(), mr, mi, targets, n,
                                               controls=controls, control_states=states))
        label = f"n={n} b={batch} c={controls}->{targets}"
        print(f"{label[:40]:40} {err:10.2e} {t:9.3f}"
              f"{'' if ok else '  <-- MISMATCH'}")

    # A shape with no instantiated kernel must say so rather than find nothing to launch.
    try:
        m = random_gate(3, gen)
        ops.cute_apply_dense(torch.zeros(1, 1 << 12, device="cuda"),
                             torch.zeros(1, 1 << 12, device="cuda"),
                             m.real.contiguous(), m.imag.contiguous(), [1, 2, 3], 12,
                             controls=[0], control_states=[1])
        print(f"{'3 targets under a control (must refuse)':40} {'':>10}  <-- NOT CAUGHT")
        failures += 1
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        named = "no kernel" in msg and "3-qubit" in msg
        failures += not named
        print(f"{'3 targets under a control refused':40} {msg[:40]:>10}"
              f"{'' if named else '  <-- UNNAMED'}")
    return failures


DIAG_CASES = [
    # (n, batch, edges as (q0, q1), kind)
    (14, 1, [(0, 1)], "rzz"),
    (14, 8, [(0, 1), (1, 2), (2, 3)], "rzz"),
    (14, 1, [(0, 13), (3, 7)], "rzz"),
    (14, 1, [(0, 1)], "cphase"),
    (14, 4, [(2, 5), (5, 9), (0, 11)], "cphase"),
    (12, 1, [(i, i + 1) for i in range(11)], "rzz"),   # more edges than one pass
]


def diagonal_reference(real, imag, params, edges, kind, n_qubits):
    """The phase each amplitude picks up, summed over edges."""
    state = torch.complex(real.double(), imag.double())
    idx = torch.arange(1 << n_qubits, device=state.device)
    phase = torch.zeros(state.shape[0], 1 << n_qubits, dtype=torch.float64,
                        device=state.device)
    for slot, (q0, q1) in enumerate(edges):
        b0 = ((idx >> q0) & 1).double()
        b1 = ((idx >> q1) & 1).double()
        theta = params[:, slot].double().unsqueeze(1)
        if kind == "rzz":
            phase += theta * 0.5 * torch.where(b0 != b1, 1.0, -1.0).unsqueeze(0)
        else:
            phase += theta * (b0 * b1).unsqueeze(0)
    out = state * torch.polar(torch.ones_like(phase), phase)
    return out.real, out.imag


def check_diagonal(gen) -> int:
    failures = 0
    print(f"\n{'diagonal case':40} {'max err':>10} {'ms':>9}")
    for n, batch, edges, kind in DIAG_CASES:
        params = torch.randn(batch, len(edges), generator=gen).double().cuda()
        r0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        i0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        want_r, want_i = diagonal_reference(r0, i0, params, edges, kind, n)

        eq = torch.tensor(edges, dtype=torch.int32)
        slots = list(range(len(edges)))
        r, i = r0.clone(), i0.clone()
        ops.cute_apply_diagonal(r, i, params, eq, slots, n, kind)
        err = max(float((r.double() - want_r).abs().max()),
                  float((i.double() - want_i).abs().max()))
        ok = err < TOL
        failures += not ok
        t = timed(lambda: ops.cute_apply_diagonal(
            r0.clone(), i0.clone(), params, eq, slots, n, kind))
        label = f"n={n} b={batch} {kind} x{len(edges)}"
        print(f"{label:40} {err:10.2e} {t:9.3f}"
              f"{'' if ok else '  <-- MISMATCH'}")
    return failures


def rotation_derivative(kind: str, theta: float) -> torch.Tensor:
    """d/dtheta of the rotation, as a 2x2."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    if kind == "RX":
        return torch.tensor([[-0.5 * s, -0.5j * c], [-0.5j * c, -0.5 * s]],
                            dtype=torch.complex128)
    if kind == "RY":
        return torch.tensor([[-0.5 * s, -0.5 * c], [0.5 * c, -0.5 * s]],
                            dtype=torch.complex128)
    if kind == "RZ":
        return torch.tensor([[-0.5 * s - 0.5j * c, 0], [0, -0.5 * s + 0.5j * c]],
                            dtype=torch.complex128)
    return torch.tensor([[0, 0], [0, -math.sin(theta) + 1j * math.cos(theta)]],
                        dtype=torch.complex128)


def gradient_reference(sr, si, ar, ai, mat, qubits, target, n_qubits):
    """Re<adj| D |state>, with D the derivative embedded over controls + target."""
    k = len(qubits)
    d = 1 << k
    big = torch.zeros(d, d, dtype=torch.complex128)
    tpos = qubits.index(target)
    fixed = sum(1 << qubits.index(q) for q in qubits if q != target)
    for j in range(d):
        if (j & fixed) != fixed or (j >> tpos) & 1:
            continue
        j1 = j | (1 << tpos)
        big[j, j] = mat[0, 0]; big[j, j1] = mat[0, 1]
        big[j1, j] = mat[1, 0]; big[j1, j1] = mat[1, 1]
    dr, di = reference(sr, si, big, qubits, n_qubits)
    return (ar.double() * dr + ai.double() * di).sum(dim=1)


def grad_cases(gen):
    """Every register size, with the acted-on qubits drawn rather than fixed.

    ``n`` sweeps the whole range because the partial buffer and the launch grid are both
    sized from it, and the qubits are drawn so no case can pass by accident of a
    convenient stride.
    """
    for n in range(4, 21):
        for n_controls in range(3):
            q = torch.randperm(n, generator=gen)[:n_controls + 1].tolist()
            yield n, q[0], sorted(q[1:])


def check_gradients(gen) -> int:
    failures, batch = 0, 3
    print(f"\n{'gradient case':40} {'worst gate':>10} {'max err':>10}")
    for n, target, controls in grad_cases(gen):
        sr = torch.randn(batch, 1 << n, generator=gen).cuda()
        si = torch.randn(batch, 1 << n, generator=gen).cuda()
        ar = torch.randn(batch, 1 << n, generator=gen).cuda()
        ai = torch.randn(batch, 1 << n, generator=gen).cuda()
        th = torch.randn(batch, generator=gen).cuda()
        qubits = sorted(controls + [target])

        worst = ("", 0.0)
        for kind in ("RX", "RY", "RZ"):
            want = torch.stack([
                gradient_reference(sr[b:b + 1], si[b:b + 1], ar[b:b + 1], ai[b:b + 1],
                                   rotation_derivative(kind, float(th[b])),
                                   qubits, target, n)[0]
                for b in range(batch)])
            got = ops._get_ext().rotation_gradient(
                sr, si, ar, ai, th.double().reshape(-1, 1).contiguous(), 0,
                ops._ROT_KIND[kind], controls, [1] * len(controls), target, n)
            err = float((got - want).abs().max() / want.abs().max())
            worst = max(worst, (kind, err), key=lambda p: p[1])

        ok = worst[1] < 1e-5
        failures += not ok
        label = f"n={n} b={batch} c={controls}->{target}"
        print(f"{label:40} {worst[0]:>10} {worst[1]:10.2e}"
              f"{'' if ok else '  <-- MISMATCH'}")
    return failures


PAULI_MATRICES = {
    "X": [[0, 1], [1, 0]],
    "Y": [[0, -1j], [1j, 0]],
    "Z": [[1, 0], [0, -1]],
}

PAULI_CASES = [
    # (n, batch, [term, ...]) — a term is its list of (basis, qubit) factors. Rows that
    # repeat a support exercise the grouped pass, since those terms share a flip mask
    # and so cost one launch between them.
    (12, 1, [[("Z", 0)], [("Z", 0), ("Z", 11)]]),
    # All-Z is the flip = 0 case, which is the whole of a Z-string kernel's job -- it has
    # no kernel of its own any more, so it is checked here at the weight a Hamiltonian
    # actually carries rather than only as a pair.
    (12, 2, [[("Z", q) for q in (0, 2, 4, 6, 8, 11)],
             [("Z", 1), ("Z", 5), ("Z", 9)], [("Z", 11)]]),
    (12, 1, [[("X", 0)], [("Y", 0)]]),
    (12, 4, [[("X", 11)], [("Y", 11)]]),
    (12, 1, [[("X", 0), ("X", 1)], [("Y", 0), ("Y", 1)],
             [("X", 0), ("Y", 1)], [("Y", 0), ("X", 1)]]),
    (12, 1, [[("X", 3), ("Z", 8)], [("Y", 3), ("Z", 8)]]),
    (12, 2, [[("Y", 0), ("Y", 5), ("Y", 9)]]),
    (12, 1, [[("X", 0), ("Y", 2), ("Z", 4), ("X", 7)]]),
    (12, 1, [[("Y", 1), ("Y", 3), ("Y", 6), ("Y", 8), ("X", 10), ("Z", 11)]]),
    (12, 1, [[("X", 0), ("Y", 1), ("Y", 2), ("Y", 3), ("Y", 4), ("Y", 5)]]),
]


def pauli_reference(real, imag, factors, n_qubits):
    """``P|psi>``, one single-qubit Pauli at a time through the dense reference."""
    for basis, q in factors:
        mat = torch.tensor(PAULI_MATRICES[basis], dtype=torch.complex128)
        real, imag = reference(real, imag, mat, [q], n_qubits)
    return real, imag


def pauli_case(n, batch, cases, gen, bend=0):
    """Both halves of the general Pauli primitive against the dense reference.

    ``bend`` perturbs ``ny``, which is how the negative test shows this comparison can
    see a phase error at all.
    """
    terms = [PauliString(list(f)) for f in cases]
    psi = torch.randn(batch, 2 << n, generator=gen).to(DTYPE).cuda()
    psi /= psi.norm(dim=1, keepdim=True)
    r0, i0 = psi[:, :1 << n].contiguous(), psi[:, 1 << n:].contiguous()
    g = torch.randn(batch, len(terms), generator=gen).to(DTYPE).cuda()

    want_e = torch.zeros(batch, len(terms), dtype=torch.float64, device="cuda")
    want_r = torch.zeros(batch, 1 << n, dtype=torch.float64, device="cuda")
    want_i = torch.zeros_like(want_r)
    for col, factors in enumerate(cases):
        pr, pi = pauli_reference(r0.double(), i0.double(), factors, n)
        want_e[:, col] = (r0.double() * pr + i0.double() * pi).sum(dim=1)
        want_r += g[:, col, None].double() * pr
        want_i += g[:, col, None].double() * pi

    got_e = torch.zeros_like(want_e)
    ar = torch.zeros_like(r0)
    ai = torch.zeros_like(i0)
    nys = set()

    def run():
        for flip, bucket in group_by_flip(terms).items():
            cols = [c for c, _ in bucket]
            ph = [d.phase for _, d in bucket]
            ny = [(d.ny + bend) % 4 for _, d in bucket]
            nys.update(ny)
            got_e[:, cols] = ops.cute_expectation_pauli(r0, i0, flip, ph, ny, n).double()
            ops.cute_pauli_adjoint_accum(ar, ai, r0, i0, flip, ph, ny,
                                         g[:, cols].contiguous(), n)

    run()
    err_e = float((got_e - want_e).abs().max() / want_e.abs().max())
    err_a = float(max((ar.double() - want_r).abs().max(),
                      (ai.double() - want_i).abs().max()) / want_r.abs().max())
    return err_e, err_a, nys, run


def check_pauli(gen) -> int:
    """The general Pauli kernel, both halves — a phase error in the scatter is
    invisible in the reduction, so neither stands in for the other."""
    failures = 0
    seen = set()
    print(f"\n{'pauli case':40} {'ny':>8} {'<P> err':>10} {'adj err':>10} {'ms':>9}")
    for n, batch, cases in PAULI_CASES:
        err_e, err_a, nys, run = pauli_case(n, batch, cases, gen)
        seen |= nys
        ok = max(err_e, err_a) < TOL
        failures += not ok
        label = f"n={n} b={batch} " + " + ".join(
            "".join(b + str(q) for b, q in f) for f in cases)
        print(f"{label[:40]:40} {str(sorted(nys)):>8} {err_e:10.2e} {err_a:10.2e} "
              f"{timed(run):9.3f}{'' if ok else '  <-- MISMATCH'}")

    # i**ny has four cases and a sign error in one hides in the others, so the cases
    # above are only sufficient if all four actually occur.
    if seen != {0, 1, 2, 3}:
        failures += 1
        print(f"{'ny mod 4 coverage':40} {str(sorted(seen)):>8}  <-- INCOMPLETE")

    # And the comparison is only evidence if it can fail: bend ny by one and it must.
    n, batch, cases = PAULI_CASES[6]
    err_e, err_a, _, _ = pauli_case(n, batch, cases, gen, bend=1)
    caught = max(err_e, err_a) > TOL
    failures += not caught
    print(f"{'ny perturbed by 1 (must disagree)':40} {'':>8} {err_e:10.2e} {err_a:10.2e} "
          f"{'':>9}{'' if caught else '  <-- NOT CAUGHT'}")
    return failures


#: (n, batch, controls, polarities, targets) -- controls listed out of ascending order.
#: The polarities are mixed, and chosen so that sorting the controls moves them: a
#: polarity left behind by its control then fires the gate on a different subspace.
ORDER_CASES = [
    (12, 1, [9, 3], [1, 0], [0]),
    (12, 8, [7, 1], [0, 1], [4]),
    (12, 1, [8, 2, 5], [0, 1, 1], [11]),
    (12, 1, [11, 1, 8, 4], [1, 0, 1, 1], [6]),
    (12, 1, [9, 2, 6], [1, 0, 1], [0, 11]),
    (12, 8, [10, 3, 7, 0], [0, 1, 1, 1], [4, 9]),
]


def check_control_order() -> int:
    """Controls listed in any order give the gate their ascending listing gives.

    A controlled gate does not depend on the order its controls are listed in, so each
    case is held to the independent reference and, bit for bit, to the same (control,
    polarity) pairs listed ascending: the kernel is handed the same launch either way. A
    control listed twice is not an order to put right, and must still be refused.
    """
    gen = torch.Generator().manual_seed(11)     # its own: the cases above keep their draws
    failures = 0
    print(f"\n{'control-order case':40} {'max err':>10} {'vs sorted':>10}")
    for n, batch, controls, states, targets in ORDER_CASES:
        mat = random_gate(len(targets), gen)
        r0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        i0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        want_r, want_i = controlled_dense_reference(r0, i0, mat, controls, states,
                                                    targets, n)
        mr, mi = mat.real.contiguous(), mat.imag.contiguous()
        pairs = sorted(zip(controls, states))
        sr, si = r0.clone(), i0.clone()
        ops.cute_apply_dense(sr, si, mr, mi, targets, n, controls=[c for c, _ in pairs],
                             control_states=[s for _, s in pairs])
        label = f"n={n} b={batch} c={controls}->{targets}"[:40]
        r, i = r0.clone(), i0.clone()
        try:
            ops.cute_apply_dense(r, i, mr, mi, targets, n,
                                 controls=controls, control_states=states)
        except RuntimeError as e:
            failures += 1
            print(f"{label:40} {' '.join(str(e).split())[:40]}  <-- REFUSED")
            continue
        err = max(float((r.double() - want_r).abs().max()),
                  float((i.double() - want_i).abs().max()))
        same = bool((r == sr).all() and (i == si).all())
        # Only evidence if it can fail: the polarities, as listed, must not already be
        # the ones the sorted controls take.
        moves = [s for _, s in pairs] != list(states)
        ok = err < TOL and same and moves
        failures += not ok
        print(f"{label:40} {err:10.2e} {'identical' if same else 'differs':>10}"
              f"{'' if ok else '  <-- MISMATCH' if moves else '  <-- CANNOT FAIL'}")

    zeros = torch.zeros(1, 1 << 12, device="cuda")
    try:
        ops.cute_apply_masked(zeros, zeros.clone(), [0.0, 1.0, 1.0, 0.0], [0.0] * 4,
                              [3, 9, 3], [1, 1, 1], 6, 12)
        print(f"{'a control listed twice (must refuse)':40} {'':>10}  <-- NOT CAUGHT")
        failures += 1
    except RuntimeError as e:
        msg = " ".join(str(e).split())
        named = "more than once" in msg and "[3, 3, 9]" in msg and "[6]" in msg
        failures += not named
        print(f"{'a control listed twice refused':40} {msg[:60]}"
              f"{'' if named else '  <-- UNNAMED'}")
    return failures


#: (n, batch, controls as listed, polarities, target) for the rotation primitive: every
#: control count its kernels carry, with the controls out of ascending order and one held
#: at |0> wherever there is more than one, so a control taken for another, or a polarity
#: left behind when the controls are sorted, moves the answer.
ROTATION_CASES = [
    (12, 3, [], [], 5),
    (12, 3, [7], [1], 2),
    (12, 3, [9, 1], [1, 0], 4),
    (12, 3, [10, 0, 6], [1, 1, 0], 3),
    (12, 3, [8, 2, 11, 5], [0, 1, 1, 1], 7),
    (14, 5, [13, 3, 9, 0], [1, 1, 1, 1], 6),
]


def rotation_matrix(kind: str, theta: float) -> torch.Tensor:
    """The rotation itself, as a 2x2: CUDA-Q's rx, ry, rz and r1, r1 being PHASE."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    if kind == "RX":
        return torch.tensor([[c, -1j * s], [-1j * s, c]], dtype=torch.complex128)
    if kind == "RY":
        return torch.tensor([[c, -s], [s, c]], dtype=torch.complex128)
    if kind == "RZ":
        return torch.tensor([[c - 1j * s, 0], [0, c + 1j * s]], dtype=torch.complex128)
    return torch.tensor([[1, 0], [0, math.cos(theta) + 1j * math.sin(theta)]],
                        dtype=torch.complex128)


def check_rotation(gen) -> int:
    """The rotation primitive under every control count it carries, both of its halves.

    ``check_gradients`` holds the gradient under up to two controls, all firing on |1>,
    for RX, RY and RZ. A batched rotation under controls now reaches the rest: three and
    four controls, a control held at |0>, controls listed out of order, PHASE, the forward
    itself and the gradient that carries the adjoint back in the same pass. Each against
    the dense reference, a row at a time since every row has its own angle: the gate
    embedded over controls and target for the forward and for the adjoint's step, and its
    derivative embedded with zeros wherever the controls do not fire for the gradient.
    """
    failures = 0
    print(f"\n{'rotation case':40} {'worst gate':>10} {'apply':>10} {'gradient':>10} "
          f"{'adjoint':>10}")
    for n, batch, controls, states, target in ROTATION_CASES:
        sr, si, ar, ai = (torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
                          for _ in range(4))
        th = torch.randn(batch, generator=gen)
        angles = th.double().reshape(-1, 1).cuda().contiguous()
        qubits = sorted(controls + [target])
        fires = sum(1 << qubits.index(c) for c, s in zip(controls, states) if s)
        mask = sum(1 << qubits.index(c) for c in controls)
        tpos = qubits.index(target)

        def embedded(mat):
            """``mat`` on the target where the controls fire, zero everywhere else."""
            big = torch.zeros(1 << len(qubits), 1 << len(qubits), dtype=torch.complex128)
            for j in range(1 << len(qubits)):
                if (j & mask) != fires or (j >> tpos) & 1:
                    continue
                j1 = j | (1 << tpos)
                big[j, j] = mat[0, 0]; big[j, j1] = mat[0, 1]
                big[j1, j] = mat[1, 0]; big[j1, j1] = mat[1, 1]
            return big

        def rows(real, imag, apply):
            """One reference call a row, each at that row's angle."""
            out = [apply(real[b:b + 1], imag[b:b + 1], float(th[b]))
                   for b in range(batch)]
            return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

        # Each error over its own bar, so the three can be ranked: the worst gate is the
        # one nearest to failing, and the case passes while that stays under one.
        worst = (0.0, "", 0.0, 0.0, 0.0)
        for kind in ("RX", "RY", "RZ", "PHASE"):
            want_r, want_i = rows(sr, si, lambda r, i, t: masked_reference(
                r, i, rotation_matrix(kind, t), controls, states, target, n))
            r, i = sr.clone(), si.clone()
            ops.cute_apply_rotation(r, i, angles, 0, kind, target, n,
                                    controls=controls, control_states=states)
            apply_err = max(float((r.double() - want_r).abs().max()),
                            float((i.double() - want_i).abs().max()))

            dr, di = rows(sr, si, lambda r, i, t: reference(
                r, i, embedded(rotation_derivative(kind, t)), qubits, n))
            want = (ar.double() * dr + ai.double() * di).sum(dim=1)
            back_r, back_i = rows(ar, ai, lambda r, i, t: masked_reference(
                r, i, rotation_matrix(kind, -t), controls, states, target, n))
            grad_err = adj_err = 0.0
            for propagate in (False, True):
                a_r, a_i = ar.clone(), ai.clone()
                got = ops.cute_rotation_gradient(
                    sr, si, a_r, a_i, angles, 0, kind, target, n, controls=controls,
                    control_states=states, propagate=propagate)
                grad_err = max(grad_err,
                               float((got - want).abs().max() / want.abs().max()))
                # Carried back through G-dagger where asked, and left alone where not.
                keep_r, keep_i = ((back_r, back_i) if propagate
                                  else (ar.double(), ai.double()))
                adj_err = max(adj_err, float((a_r.double() - keep_r).abs().max()),
                              float((a_i.double() - keep_i).abs().max()))
            score = max(apply_err / TOL, grad_err / 1e-5, adj_err / TOL)
            worst = max(worst, (score, kind, apply_err, grad_err, adj_err))

        ok = worst[0] < 1.0
        failures += not ok
        label = f"n={n} b={batch} c={controls}/{states}->{target}"[:40]
        print(f"{label:40} {worst[1]:>10} {worst[2]:10.2e} {worst[3]:10.2e} "
              f"{worst[4]:10.2e}{'' if ok else '  <-- MISMATCH'}")
    return failures


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    gen = torch.Generator().manual_seed(7)
    failures = 0

    print(f"{'dense case':40} {'max err':>10} {'ms':>9}")
    for n, batch, qubits in CASES:
        mat = random_gate(len(qubits), gen)
        r0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()
        i0 = torch.randn(batch, 1 << n, generator=gen).to(DTYPE).cuda()

        want_r, want_i = reference(r0, i0, mat, qubits, n)

        r, i = r0.clone(), i0.clone()
        mr = mat.real.contiguous()
        mi = mat.imag.contiguous()
        ops.cute_apply_dense(r, i, mr, mi, qubits, n)
        err = max(float((r.double() - want_r).abs().max()),
                  float((i.double() - want_i).abs().max()))
        ok = err < TOL
        failures += not ok

        t = timed(lambda: ops.cute_apply_dense(
            r0.clone(), i0.clone(), mr, mi, qubits, n))
        label = f"n={n} b={batch} q={qubits}"
        print(f"{label:40} {err:10.2e} {t:9.3f}"
              f"{'' if ok else '  <-- MISMATCH'}")

    failures += check_masked(gen)
    failures += check_controlled_dense(gen)
    failures += check_diagonal(gen)
    failures += check_gradients(gen)
    failures += check_pauli(gen)
    failures += check_control_order()
    # Last, and with a generator of its own, so that the cases above keep their draws.
    failures += check_rotation(torch.Generator().manual_seed(13))

    print("\nALL PASS" if not failures else f"\n{failures} CASE(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
