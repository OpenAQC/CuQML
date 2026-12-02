#!/usr/bin/env python3
"""A QKAN solver backed by the cuqml target, and its check against CUDA-Q.

    python verify/qkan/cuqml_solver.py

QKAN's layer evaluates one independent single-qubit circuit per (batch, out_dim, in_dim)
element and takes <Z> of each. QKAN's own ``cudaq`` solver walks that list calling
``cudaq.observe`` once per circuit, so a layer costs batch*out_dim*in_dim executions. That
is the shape ``cuqml.observe_batch`` exists for: the circuits differ only in their angles,
so the whole list is one batched call and one launch per gate.

Nothing here belongs under ``cuqml/``. Section 4 makes the name of an algorithm appearing
in the engine a defect on sight, and there is nothing to add there anyway -- QKAN reaches
the backend through the generic batch entry point, unchanged. So this lives beside the
Dockerfile that builds the environment it runs in, and the engine stays ignorant of it.

The reference is CUDA-Q's own simulator reached through QKAN's own ``cudaq`` solver -- the
corresponding call, exact against exact, both taking a statevector expectation with no
shots (section 5). QKAN's pure-torch ``exact`` solver is checked too, which is what says
whether a disagreement is cuqml drifting or the reference itself moving.

Agreement on one call is not the same claim as a model that trains, so the run ends by
fitting a function end to end: a gradient that is subtly wrong still matches here and
still fails there, because training needs it right several hundred times consecutively.

One trap is worth stating, because it looks like a failure and is not. QKAN's ``exact``
solver defaults to ``fast_measure=True``, which returns |a| - |b| rather than |a|^2 -
|b|^2: a quantum-inspired surrogate, not an expectation, and cheap only because a
statevector held in torch can read amplitudes directly. No quantum backend can produce
it -- measurement gives probabilities -- which is why qkan's own cudaq solver ignores the
flag entirely, and why this solver ignores it too rather than diverging from the CUDA-Q
path it is meant to be interchangeable with. The check pins ``fast_measure=False`` on the
torch reference so all three are the same object; left at its default it disagrees by
~1.7e-01 no matter how correct everything is.
"""

from __future__ import annotations

import contextlib
import io

import cuqml  # before cudaq: cuqml loads torch's compiler stack while that is still safe

import cudaq  # noqa: E402
import torch  # noqa: E402
from qkan.solver import QKANSolver, get_solver, register  # noqa: E402

#: Ansatz names this solver builds a kernel for, mapped to their theta count given reps.
#: An ansatz absent from here is refused by name rather than approximated by a neighbour.
THETA_COUNT = {
    "pz_encoding": lambda reps: 2 * reps + 2,
    "pz": lambda reps: 2 * reps + 2,
    "rpz_encoding": lambda reps: reps + 1,
    "rpz": lambda reps: reps + 1,
    "real": lambda reps: reps,
}

#: Ansatze whose per-repetition angle comes from the encoded input rather than a scalar.
#: Mirrors ``_needs_encoded_x`` in qkan's own cudaq solver.
ENCODED = {"rpz_encoding", "rpz"}

_KERNEL_CACHE: dict = {}


def _build_kernel(ansatz: str, reps: int, x_len: int):
    """The QKAN circuit as one cuqml kernel taking a single flat parameter vector.

    QKAN's kernels take ``(x, thetas)``; cuqml's batch path takes exactly one
    ``list[float]``, so the two are concatenated as ``p = [*x_part, *thetas]``. Every angle
    is a bare element of ``p`` -- cuqml refuses an angle computed inside the kernel, and
    the arithmetic here is all on indices, which are resolved when the kernel is built.

    ``x_len`` is 1 when the encoding angle is one scalar reused every repetition, and
    ``reps`` when each repetition has its own encoded angle.
    """
    key = (ansatz, reps, x_len)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    off = x_len  # where thetas start inside p

    if ansatz in ("pz_encoding", "pz"):
        if x_len == 1:

            @cudaq.kernel
            def kernel(p: list[float]):
                q = cudaq.qubit()
                h(q)
                for l in range(reps):
                    rz(p[1 + 2 * l], q)
                    ry(p[1 + 2 * l + 1], q)
                    rz(p[0], q)
                rz(p[1 + 2 * reps], q)
                ry(p[1 + 2 * reps + 1], q)

        else:

            @cudaq.kernel
            def kernel(p: list[float]):
                q = cudaq.qubit()
                h(q)
                for l in range(reps):
                    rz(p[off + 2 * l], q)
                    ry(p[off + 2 * l + 1], q)
                    rz(p[l], q)
                rz(p[off + 2 * reps], q)
                ry(p[off + 2 * reps + 1], q)

    elif ansatz in ("rpz_encoding", "rpz"):

        @cudaq.kernel
        def kernel(p: list[float]):
            q = cudaq.qubit()
            h(q)
            for l in range(reps):
                ry(p[off + l], q)
                rz(p[l], q)
            ry(p[off + reps], q)

    elif ansatz == "real":
        if x_len == 1:

            @cudaq.kernel
            def kernel(p: list[float]):
                q = cudaq.qubit()
                h(q)
                for l in range(reps):
                    x(q)
                    ry(p[1 + l], q)
                    z(q)
                    ry(p[0], q)

        else:

            @cudaq.kernel
            def kernel(p: list[float]):
                q = cudaq.qubit()
                h(q)
                for l in range(reps):
                    x(q)
                    ry(p[off + l], q)
                    z(q)
                    ry(p[l], q)

    else:
        raise NotImplementedError(
            f"cuqml QKAN solver: no kernel for ansatz {ansatz!r}; "
            f"have {sorted(THETA_COUNT)}"
        )

    _KERNEL_CACHE[key] = kernel
    return kernel


def _encoded_x(x, preacts_weight, preacts_bias, out_dim, in_dim):
    """Per-repetition encoded angles, derived exactly as qkan's cudaq solver derives them.

    Same einsum, same broadcasting repair for a preacts tensor that does not already carry
    an (out_dim, in_dim) pair, so the two solvers are fed the identical angles rather than
    two independently plausible ones.
    """
    if preacts_weight.dim() != 3:
        preacts_weight = preacts_weight.unsqueeze(0)
        preacts_bias = preacts_bias.unsqueeze(0)
    if preacts_weight.shape[1] != in_dim:
        repeat_in = in_dim // preacts_weight.shape[1] + 1
        preacts_weight = preacts_weight.repeat(out_dim, repeat_in, 1)[:, :in_dim, :]
        preacts_bias = preacts_bias.repeat(out_dim, repeat_in, 1)[:, :in_dim, :]
    return torch.einsum("oir,bi->boir", preacts_weight, x).add(preacts_bias)


class CuqmlQkanSolver(QKANSolver):
    """QKAN solver that evaluates a whole layer as one ``cuqml.observe_batch`` call."""

    name = "cuqml"

    def __call__(self, x, theta, preacts_weight, preacts_bias, reps, **kwargs):
        ansatz = kwargs.get("ansatz", "pz_encoding")
        if not isinstance(ansatz, str) or ansatz not in THETA_COUNT:
            raise NotImplementedError(
                f"cuqml QKAN solver: ansatz {ansatz!r} is not implemented; "
                f"have {sorted(THETA_COUNT)}"
            )
        if kwargs.get("shots_count") is not None:
            raise NotImplementedError(
                "cuqml QKAN solver: shots_count is not implemented; this path takes the "
                "exact expectation, which is what the CUDA-Q reference is compared against"
            )

        batch, in_dim = x.shape
        out_dim = kwargs.get("out_dim") or theta.shape[0]
        needs_encoded = kwargs.get("preacts_trainable", False) or ansatz in ENCODED

        # Normalised the way qkan's own cudaq solver normalises it. theta arrives with its
        # natural rank 4 -- (out_dim, in_dim, k, p) -- and the trailing pair is what
        # flattens into one circuit's angles, so the two solvers index identically rather
        # than each being separately plausible.
        if theta.dim() != 4:
            theta = theta.unsqueeze(0)
        if theta.shape[1] != in_dim:
            repeat_in = in_dim // theta.shape[1] + 1
            theta = theta.repeat(out_dim, repeat_in, 1, 1)[:, :in_dim, :, :]

        # thetas are per (out_dim, in_dim) and shared across the batch; the encoding angle
        # varies with the sample. Broadcasting both to (batch, out_dim, in_dim, ·) puts the
        # whole layer in one tensor, which is the thing observe_batch wants.
        th = theta.reshape(theta.shape[0], theta.shape[1], -1)
        th = th.unsqueeze(0).expand(batch, -1, -1, -1)

        if needs_encoded:
            xp = _encoded_x(x, preacts_weight, preacts_bias, out_dim, in_dim)
        else:
            xp = x.reshape(batch, 1, in_dim, 1).expand(batch, out_dim, in_dim, 1)

        params = torch.cat([xp, th], dim=-1).reshape(batch * out_dim * in_dim, -1)
        params = params.to(torch.float32)
        if params.device.type != "cuda":
            params = params.cuda()

        kernel = _build_kernel(ansatz, reps, xp.shape[-1])
        ev = cuqml.observe_batch(kernel, cudaq.spin.z(0), params)
        ev = ev.reshape(batch, out_dim, in_dim)
        return ev.to(device=x.device, dtype=x.dtype)


register(CuqmlQkanSolver())


# --------------------------------------------------------------------------- check --

#: fp32 against a fp64 reference: the engine reports agreement with qpp-cpu at ~1e-07 for
#: a single gate, and this accumulates one rounding per gate down a reps-deep circuit. A
#: real disagreement is a convention or an index being wrong and lands orders of magnitude
#: above this, so the gate is loose while the number printed beside it stays exact.
TOL = 1e-4

CASES = [
    # (ansatz, reps, batch, out_dim, in_dim)
    ("pz_encoding", 1, 4, 2, 3),
    ("pz_encoding", 3, 8, 3, 4),
    ("real", 2, 4, 2, 3),
    ("real", 4, 6, 2, 2),
    ("rpz_encoding", 2, 4, 3, 3),
    ("rpz_encoding", 3, 8, 2, 4),
]


#: theta's natural rank-4 shape per ansatz, as QKANLayer builds it: (out, in, k, p).
#: Taken from qkan's own _theta_natural_shape rather than reconstructed from the flat
#: count, because the flat count alone does not say how the trailing pair is laid out.
THETA_SHAPE = {
    "pz_encoding": lambda reps: (reps + 1, 2),
    "pz": lambda reps: (reps + 1, 2),
    "rpz_encoding": lambda reps: (reps + 1, 1),
    "rpz": lambda reps: (reps + 1, 1),
    "real": lambda reps: (reps, 1),
}


def _make_inputs(ansatz, reps, batch, out_dim, in_dim, seed):
    g = torch.Generator().manual_seed(seed)
    k, pdim = THETA_SHAPE[ansatz](reps)
    x = torch.randn(batch, in_dim, generator=g, dtype=torch.float32)
    theta = torch.randn(out_dim, in_dim, k, pdim, generator=g, dtype=torch.float32)
    pw = torch.randn(out_dim, in_dim, reps, generator=g, dtype=torch.float32)
    pb = torch.randn(out_dim, in_dim, reps, generator=g, dtype=torch.float32)
    return x, theta, pw, pb


def _run(solver_name, target, x, theta, pw, pb, reps, ansatz):
    cudaq.set_target(target)
    got = get_solver(solver_name)(
        x, theta, pw, pb, reps,
        ansatz=ansatz, preacts_trainable=False, out_dim=theta.shape[0],
        # Only the torch solver reads this; see the module docstring. False is what makes
        # it compute an expectation, which is the object the other two compute.
        fast_measure=False,
    )
    return got.detach().cpu().to(torch.float64)


def main() -> int:
    print(f"{'ansatz':<14} {'reps':>4} {'shape':>12} "
          f"{'cuqml vs cudaq':>16} {'cudaq vs exact':>16}  result")
    print("-" * 78)

    failures = 0
    for seed, (ansatz, reps, batch, out_dim, in_dim) in enumerate(CASES):
        x, theta, pw, pb = _make_inputs(ansatz, reps, batch, out_dim, in_dim, seed)

        ref = _run("cudaq", "qpp-cpu", x, theta, pw, pb, reps, ansatz)
        exact = _run("exact", "qpp-cpu", x, theta, pw, pb, reps, ansatz)
        got = _run("cuqml", "cuqml", x, theta, pw, pb, reps, ansatz)

        if got.shape != ref.shape:
            print(f"{ansatz:<14} {reps:>4} {'':>12} "
                  f"shape {tuple(got.shape)} != {tuple(ref.shape)}   FAIL")
            failures += 1
            continue

        d_ref = (got - ref).abs().max().item()
        d_exact = (ref - exact).abs().max().item()
        ok = d_ref < TOL
        failures += not ok
        print(f"{ansatz:<14} {reps:>4} {str((batch, out_dim, in_dim)):>12} "
              f"{d_ref:>16.3e} {d_exact:>16.3e}  {'ok' if ok else 'FAIL'}")

    failures += _layer_case()
    failures += _fit_case()

    print()
    if failures:
        print(f"{failures} CASE(S) FAILED  (tolerance {TOL:g})")
    else:
        print(f"all {len(CASES)} solver cases, the layer and the fit agree "
              f"within tolerance")
    return 1 if failures else 0


def _layer_case() -> int:
    """The whole QKANLayer, not just the solver it dispatches to.

    Two layers carrying identical weights, differing only in which solver they reach --
    which is the question item 02 actually asks: whether QKAN runs on this backend, not
    merely whether one expectation matches. Everything around the circuit (base
    activation, postacts) is shared, so a difference here is the backend's.
    """
    from qkan import QKANLayer

    torch.manual_seed(0)
    in_dim, out_dim, reps, batch = 3, 2, 2, 5
    x = torch.randn(batch, in_dim)

    ref_layer = QKANLayer(in_dim, out_dim, reps, solver="cudaq")
    got_layer = QKANLayer(in_dim, out_dim, reps, solver="cuqml")
    got_layer.load_state_dict(ref_layer.state_dict())

    with torch.no_grad():
        cudaq.set_target("qpp-cpu")
        ref = ref_layer(x).detach().to(torch.float64)
        cudaq.set_target("cuqml")
        got = got_layer(x).detach().to(torch.float64)

    if got.shape != ref.shape:
        print(f"{'QKANLayer':<14} {reps:>4} {'':>12} "
              f"shape {tuple(got.shape)} != {tuple(ref.shape)}   FAIL")
        return 1
    d = (got - ref).abs().max().item()
    ok = d < TOL
    print(f"{'QKANLayer':<14} {reps:>4} {str(tuple(ref.shape)):>12} "
          f"{d:>16.3e} {'':>16}  {'ok' if ok else 'FAIL'}")
    return 0 if ok else 1




#: Two independently trained models drift apart in fp32 over a few hundred steps even
#: from identical weights, so this is a looser gate than the single-shot cases above --
#: it is asking whether the same optimisation happened, not whether one call matches.
FIT_TOL = 1e-3

#: Steps for the fit. Enough that the loss moves by more than its own noise, few enough
#: that the check stays a check.
FIT_STEPS = 200


def _fit_case() -> int:
    """Train a whole QKAN through this backend and see whether it learns the function.

    The six cases above establish agreement with CUDA-Q for one call. This asks the
    other question -- whether a model *trains* through the backend -- which needs the
    gradient to be right several hundred times in a row, not once.

    The comparison is QKAN's pure-torch solver rather than its cudaq one. Both compute
    the same expectation with fast_measure off, and the CUDA-Q reference is already
    discharged above; running a training loop through one cudaq.observe per circuit
    would be ~10^5 executions to re-establish something this file has already shown.
    """
    from qkan import QKAN, create_dataset

    def target(x):
        return torch.sin(torch.pi * x[:, [0]]) * torch.exp(-x[:, [1]] ** 2)

    ds = create_dataset(target, n_var=2, train_num=128, test_num=128,
                        device="cuda", seed=0)

    out = {}
    for name, tgt in (("cuqml", "cuqml"), ("exact", "qpp-cpu")):
        cudaq.set_target(tgt)
        torch.manual_seed(0)
        model = QKAN(width=[2, 2, 1], reps=2, solver=name, ansatz="pz",
                     fast_measure=False, seed=0, device="cuda")
        with torch.no_grad():
            before = torch.mean((model(ds["test_input"]) - ds["test_label"]) ** 2).item()
        # qkan builds its progress bar unconditionally and writes it to stderr;
        # verbose=False does not reach it.
        with contextlib.redirect_stderr(io.StringIO()):
            model.train_(ds, steps=FIT_STEPS, verbose=False)
        with torch.no_grad():
            after = torch.mean((model(ds["test_input"]) - ds["test_label"]) ** 2).item()
        out[name] = (before, after)

    (b0, a0), (b1, a1) = out["cuqml"], out["exact"]
    d = abs(a0 - a1)
    learned = a0 < b0
    ok = d < FIT_TOL and learned
    print(f"{'fit(200 steps)':<14} {2:>4} {'[2,2,1]':>12} "
          f"{d:>16.3e} {'':>16}  {'ok' if ok else 'FAIL'}")
    print(f"{'':<14} {'':>4} {'':>12} "
          f"mse {b0:.4f} -> {a0:.4f} (cuqml), {b1:.4f} -> {a1:.4f} (exact)")
    if not learned:
        print("    the fit did not reduce the error; a matching pair of "
              "untrained models is not evidence")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
