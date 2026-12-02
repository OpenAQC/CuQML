"""Tensor network: `cuqml-tensornet` against cuTensorNet itself, on the same networks.

`tensornet_sweep.py` measures the target against CUDA-Q's `tensornet`, which is cuTensorNet
as CUDA-Q drives it: one network per row, the gradient by parameter shift. This sweep hands
cuTensorNet the networks cuqml-tensornet contracts -- every Pauli term's light cone, the
batch one mode shared by every tensor that holds a row -- through its own C API, and gives
it everything it offers for a call made again and again:

    planning   its own optimizer, once per network, the time it takes a column of its
               own; or, with `--path ours`, cuqml-tensornet's path, so that the path is
               held equal
    reuse      every tensor that never changes marked constant, and what is made of them
               alone kept in a cache workspace between calls
    gradient   its own backward pass, each copy of a gate's gradient written to a slot of
               its own and each kind's slots summed once, as cuqml-tensornet sums them,
               then back through the same gate builder to the angles
    replay     the whole call -- the gates built from the angles, every term, the
               coefficients, and for the gradient the backward -- captured once as a CUDA
               graph and replayed, as cuqml-tensornet replays a repeated call

Both sides build their gates with the same code from the same angles, so what differs is the
contraction -- planning it, running it and differentiating it -- and how its work reaches
the GPU: every term's contraction and backward go to cuTensorNet on one stream, in turn,
where cuqml-tensornet's recordings spread their steps over 32 streams. So cuqml-tensornet is
timed twice, as it runs and with its recordings on one stream -- the `1 stream` columns --
and what the 32 contribute is measured, not left inside the speedup. Every cell is compared
as well as timed -- every row's value and gradient between the two, and row 0's value
against CUDA-Q's `tensornet` -- with MISMATCH printed in place of a speedup when any
disagrees. Each side has the GPU to itself in its turn, and cuTensorNet's optimizer is
seeded; CUDA-Q's `tensornet`, whose simulator keeps a scratch pool of about half the GPU's
memory from its first call until the process ends, gives its row-0 values only after every
timed call. Where one cuTensorNet call takes longer than two seconds -- its own plans, at a
large batch -- it is timed once more after that call rather than through five trials, and
the table says which.

    python3 benchmarks/cutensornet_sweep.py --scenarios hea --ns 20,40,60,80,100 --batch 32
    python3 benchmarks/cutensornet_sweep.py --scenarios hea --n 60 --batches 1,4,16,64,256
    python3 benchmarks/cutensornet_sweep.py --scenarios qaoa --ns 12,20,28,36 --batch 32
    python3 benchmarks/cutensornet_sweep.py --scenarios hea --ns 20,40,60 --reps 4 \
        --batch 32 --path ours
"""
from __future__ import annotations

import re

import cuqml
import cudaq
import numpy as np
import torch

import _bench
import _circuits
import _cutensornet
from cuqml import _torch
from cuqml.core import network as tn
from tensornet_sweep import SCENARIOS, TOL

COLUMNS = ["scenario", "n", "batch", "params", "terms", "path", "plan cuTN",
           "first call cuqml", "fwd cuqml", "fwd cuTN", "fwd speedup", "grad cuqml",
           "grad cuTN", "grad speedup", "fwd cuqml 1 stream", "fwd speedup 1 stream",
           "grad cuqml 1 stream", "grad speedup 1 stream", "cuTN timed", "max |dE|",
           "max |dg|", "spread", "note"]


def _legs(plan) -> tuple[list[tuple], tuple]:
    """Each source's mode labels, and the result's, as the plan's steps hold them."""
    legs = {}
    for out, a, b, (legs_a, legs_b, legs_out) in plan.fixed + plan.steps:
        legs[a], legs[b], legs[out] = legs_a, legs_b, legs_out
    return [legs[i] for i in range(len(plan.sources))], legs[plan.result]


def _our_path(plan) -> list[tuple[int, int]]:
    """The plan's steps, in the order it made them, as numpy.einsum_path's pairs."""
    alive, pairs = list(range(len(plan.sources))), []
    for out, a, b, _ in sorted(plan.fixed + plan.steps):
        i, j = sorted((alive.index(a), alive.index(b)))
        pairs.append((i, j))
        alive.pop(j)
        alive.pop(i)
        alive.append(out)
    return pairs


def _reason(e: Exception) -> str:
    """Why cuTensorNet gave nothing, short enough for a table cell."""
    text = " ".join(str(e).split())
    needed = re.search(r"Tried to allocate ([\d.]+ \w+)", text)
    return f"{needed.group(1)} more than is free" if needed else text.split(": ", 1)[-1][:60]


def _one_stream(observe, xs: torch.Tensor, iters: int):
    """cuqml-tensornet's calls timed again with their recordings on one stream rather
    than 32, as cuTensorNet is handed its terms: what the streams contribute, measured.
    The forward's trials, the gradient's, and the values and gradient they gave."""
    streams = tn._STREAMS
    tn._RECORDINGS.clear()
    tn._STREAMS = 1
    try:
        fwd = _bench.timed(lambda: observe(xs), iters)
        values = observe(xs).cpu().numpy()
        grad_trials, grad = _bench.timed_gradient(observe, xs, iters)
    finally:
        tn._STREAMS = streams
        tn._RECORDINGS.clear()      # none recorded on one stream outlives this
    return fwd, grad_trials, values, grad.cpu().numpy()


def _captured(work):
    """``work`` recorded as a CUDA graph, after running once outside it, and what the
    recording returned."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        out = work()
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out


class _CuTensorNet:
    """cuTensorNet given the networks cuqml-tensornet makes of one kernel, observable and
    batch: one network per term to contract, and one to differentiate, along the same
    plan; the gates built into fixed buffers each call, as its tensors are read from them.
    """

    def __init__(self, kernel, h, xs: torch.Tensor, path: str) -> None:
        self.cdtype = torch.complex128 if xs.dtype == torch.float64 else torch.complex64
        self.program = _torch._program(kernel, xs, (xs.shape[1],), xs.dtype, "tn")
        self.net = net = self.program.compiled
        self.terms, _ = _torch._pauli_terms(h)
        keys = tuple(tn._term_key(term) for term in self.terms)
        plans = [net._plan_terms(key) for key in keys]
        self.kinds = net._kinds(keys, plans, xs.device)
        self.x, self.batch = xs.clone(), xs.shape[0]
        with torch.no_grad():
            self.groups = [g.detach().clone() for g in net._gates(
                self.kinds, _torch._angles(self.program, self.x), self.cdtype)]
        made = tn._views(self.kinds, self.groups)

        # A gate's copies write their gradients to its first slots; a bra copy's is the
        # conjugate of its gate's, so its slot is conjugated before the sum.
        self.slots, slot_of, self.bra = [], {}, []
        for kind, group in zip(self.kinds, self.groups):
            buffer = torch.zeros(len(kind.gates) * kind.depth, self.batch, *group.shape[2:],
                                 dtype=self.cdtype, device=xs.device)
            views, bra = buffer.unbind(0), torch.zeros(len(buffer), dtype=torch.bool)
            for (t, i), slot in kind.slots.items():
                slot_of[t, i] = views[slot]
                bra[slot] = plans[t].sources[i][2]
            self.slots.append(buffer)
            self.bra.append(bra.to(xs.device).view(len(kind.gates), kind.depth,
                                                   *[1] * (buffer.dim() - 1)))

        self.forward_nets, self.gradient_nets, self.outs = [], [], []
        # Why there is no backward to time, where cuTensorNet gives none; and the terms
        # differentiated along the other path, where the chosen one gives none.
        self.plan_ms, self.no_backward, self.other_path = 0.0, None, []
        try:
            for t, (term, plan) in enumerate(zip(self.terms, plans)):
                self._add(t, term, plan, made, slot_of, path)
        except BaseException:
            self.close()
            raise

    def _add(self, t: int, term, plan, made: dict, slot_of: dict, path: str) -> None:
        """Term ``t``'s two networks: one to contract, one to differentiate."""
        net, device = self.net, self.x.device
        legs, output = _legs(plan)
        tensors, conj, gradients = [], [], {}
        for i, source in enumerate(plan.sources):
            tensor = net._tensor(source, device, self.cdtype, made)
            conj.append(int(tensor.is_conj()))
            tensors.append(tensor.conj() if tensor.is_conj() else tensor)
            if (t, i) in slot_of:
                gradients[i] = slot_of[t, i]
        constant = [int(i not in gradients) for i in range(len(tensors))]
        shape = (self.batch,) if output else ()
        out = torch.zeros(shape, dtype=self.cdtype, device=device)
        forward = _cutensornet.Network(
            tensors, legs, list(zip(conj, constant, [0] * len(tensors))), output, out,
            None if path == "own" else _our_path(plan))
        self.forward_nets.append(forward)
        self.plan_ms += forward.plan_ms
        grad_out = torch.zeros(shape, dtype=self.cdtype, device=device)
        adjoint = torch.full(shape, term.coeff, dtype=self.cdtype, device=device)
        # cuTensorNet, 2.12 and 2.13 alike, cannot prepare a backward along some paths of some
        # networks (INTERNAL_ERROR; 2.12's own Python wrapper too): such a term takes the
        # other.
        gradient, refused = None, None
        for along in (forward.path, _our_path(plan) if path == "own" else None):
            candidate = None
            try:
                candidate = _cutensornet.Network(
                    tensors, legs, [(c, k, 1 - k) for c, k in zip(conj, constant)],
                    output, grad_out, along)
                if candidate.slices > 1:
                    raise RuntimeError(f": sliced {candidate.slices} ways")
                candidate.differentiable(gradients, adjoint)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                refused = _reason(e)
                if candidate is not None:
                    candidate.close()
                continue
            gradient = candidate
            if along is not forward.path:
                self.other_path.append(f"term {t}'s backward on the other path ({refused})")
            break
        if gradient is None:
            self.no_backward = self.no_backward or f"term {t}: {refused}"
        else:
            self.gradient_nets.append(gradient)
        self.outs.append((out, grad_out))

    def _values(self, outs) -> torch.Tensor:
        return torch.stack([term.coeff * (o.real if o.dim() else o.real.expand(self.batch))
                            for term, o in zip(self.terms, outs)], 1).sum(1)

    def _rebuild(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The gates for the angles in ``x``, copied into the buffers the networks read."""
        groups = self.net._gates(self.kinds, _torch._angles(self.program, x), self.cdtype)
        with torch.no_grad():
            for buffer, group in zip(self.groups, groups):
                buffer.copy_(group)
        return groups

    def forward(self) -> torch.Tensor:
        with torch.no_grad():
            self._rebuild(self.x)
            stream = torch.cuda.current_stream().cuda_stream
            for network in self.forward_nets:
                network.contract(stream)
            return self._values([out for out, _ in self.outs])

    def gradient(self) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            x = self.x.detach().requires_grad_()
            groups = self._rebuild(x)
            stream = torch.cuda.current_stream().cuda_stream
            for network in self.gradient_nets:
                network.contract(stream)
                network.backward(stream)
            cotangents = []
            for kind, buffer, bra in zip(self.kinds, self.slots, self.bra):
                slots = buffer.view(len(kind.gates), kind.depth, *buffer.shape[1:])
                cotangents.append(torch.where(bra, slots.conj(), slots).sum(1).transpose(0, 1))
            grad = torch.autograd.grad(groups, x, cotangents)[0]
        return self._values([out for _, out in self.outs]), grad

    def close(self) -> None:
        for network in self.forward_nets + self.gradient_nets:
            network.close()


def _cell(name: str, n: int, batch: int, args, gen) -> tuple[dict, tuple | None, dict | None]:
    """One cell: the table row, the figure's point, and what the row's agreement with CUDA-Q's
    row-0 reference waits for -- that value is taken after every cell's timed calls."""
    circuit, observable, _title = SCENARIOS[name]
    kernel, n_params = circuit(n, args.reps)
    h = observable(n)
    row = dict.fromkeys(COLUMNS, "-")
    row.update(scenario=name, n=n, batch=batch, params=n_params, path=args.path,
               terms=len(list(cudaq.SpinOperator(h))))
    x = torch.rand(batch, n_params, generator=gen, dtype=torch.float64) * 2 - 1

    cudaq.set_target("cuqml-tensornet", option=args.precision)
    xs = x.to("cuda", args.dtype)
    observe = lambda p: cuqml.observe_batch(kernel, h, p)
    e_ours, first = _bench.first_call(lambda: observe(xs).cpu().numpy())
    if first is None:
        row["first call cuqml"] = "refused: >VRAM"
        return row, None, None
    row["first call cuqml"] = f"{first:.0f}"
    fwd_ours = _bench.timed(lambda: observe(xs), args.iters)
    grad_ours, grad = _bench.timed_gradient(observe, xs, args.iters)
    g_ours = grad.cpu().numpy()
    fwd_one, grad_one, e_one, g_one = _one_stream(observe, xs, args.iters)
    # Each side has the GPU to itself: cuqml-tensornet's recordings are let go, and what
    # the allocator caches handed back, before cuTensorNet plans and sizes its workspaces.
    tn._RECORDINGS.clear()
    torch.cuda.empty_cache()

    try:
        theirs = _CuTensorNet(kernel, h, xs, args.path)
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        row["fwd cuTN"] = f"refused: {_reason(e)}"
        return row, None, None
    try:
        row["plan cuTN"] = f"{theirs.plan_ms:.0f}" if args.path == "own" else "given"
        row["note"] = "; ".join(theirs.other_path) or "-"
        fwd_graph, fwd_out = _captured(theirs.forward)
        replay = lambda graph, out: (theirs.x.copy_(xs), graph.replay(), out.clone())
        other, once = _bench.timed_or_once(lambda: replay(fwd_graph, fwd_out), args.iters)
        e_theirs = fwd_out.cpu().numpy()
        grad_theirs, timed_once = None, ["fwd"] if once else []
        if theirs.no_backward is None:
            grad_graph, (_v, grad_out) = _captured(theirs.gradient)
            grad_theirs, once = _bench.timed_or_once(lambda: replay(grad_graph, grad_out),
                                                     args.iters)
            timed_once += ["grad"] if once else []
            g_theirs = grad_out.cpu().numpy()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        row["fwd cuTN"] = f"refused: {_reason(e)}"
        return row, None, None
    finally:
        theirs.close()
        # And the next cell's cuqml-tensornet side has the GPU to itself in turn: what
        # cuTensorNet's workspaces leave in the allocator's cache is handed back too.
        torch.cuda.empty_cache()

    bar = TOL[args.precision] * _circuits.scale(h)
    # One stream computes what 32 do; it is checked to, before it is compared.
    same = max(float(np.abs(e_one - e_ours).max()), float(np.abs(g_one - g_ours).max())) < bar
    mine = _bench.median(fwd_ours)
    one = _bench.median(fwd_one)
    pending = dict(kernel=kernel, h=h, row0=x[0].tolist(), e_ours0=float(e_ours[0]),
                   err_theirs=float(np.abs(e_theirs - e_ours).max()), bar=bar, other=other,
                   mine=mine, one=one, same=same)
    row.update({"fwd cuqml 1 stream": f"{one:.3f}",
                "grad cuqml 1 stream": f"{_bench.median(grad_one):.3f}"})
    row["cuTN timed"] = f"{' and '.join(timed_once)} once" if timed_once else "median"
    row.update({"fwd cuqml": f"{mine:.3f}", "fwd cuTN": f"{other:.3f}",
                "grad cuqml": f"{_bench.median(grad_ours):.3f}",
                "spread": _bench.spread(grad_ours)})
    noted = row["note"] != "-"
    if grad_theirs is None:
        row.update({"grad cuTN": f"none: {theirs.no_backward}", "grad speedup": "-"})
        return row, (mine, other, _bench.median(grad_ours), None, noted), pending
    err_g = float(np.abs(g_theirs - g_ours).max())
    g_mine, g_other = _bench.median(grad_ours), grad_theirs
    row.update({"grad cuTN": f"{g_other:.3f}",
                "grad speedup": _bench.ratio(g_other, g_mine, err_g < bar, 2),
                "grad speedup 1 stream": _bench.ratio(g_other, _bench.median(grad_one),
                                                      err_g < bar and same, 2),
                "max |dg|": f"{err_g:.1e}"})
    return row, (mine, other, g_mine, g_other, noted), pending


def _finish(row: dict, cell: dict, e0: float) -> None:
    """A row's fields that wait for CUDA-Q's reference value of row 0: the forward's
    agreement, and the forward speedups that print MISMATCH without it."""
    err_e = max(cell["err_theirs"], abs(cell["e_ours0"] - e0))
    agree = err_e < cell["bar"]
    row.update({"fwd speedup": _bench.ratio(cell["other"], cell["mine"], agree, 2),
                "fwd speedup 1 stream": _bench.ratio(cell["other"], cell["one"],
                                                     agree and cell["same"], 2),
                "max |dE|": f"{err_e:.1e}"})


def main() -> int:
    args = _bench.parse(__doc__, ns=[20, 40, 60], n=60, batches=None, batch=32, reps=1,
                        precision="fp32", scenarios=["hea", "qaoa"], path="own")
    sweep_batches = args.batches is not None
    cells = _bench.cells(args)
    _bench.header("Expectation values and their gradients over a batch, by tensor-network "
                  "contraction of the same networks", against="cuTensorNet "
                  + ("(its own plans)" if args.path == "own" else "(cuqml-tensornet's paths)"),
                  precision=args.precision, ours="cudaq::cuqml-tensornet")
    gen = torch.Generator().manual_seed(0)

    measured = []
    for name in args.scenarios:
        for n, batch in cells:
            _bench.progress(f"  {name} n={n} batch={batch} ...")
            measured.append((name, n, batch, *_cell(name, n, batch, args, gen)))
    # CUDA-Q's tensornet keeps a scratch pool of about half the GPU's memory from its first
    # call to the end of the process, so it gives each cell's row-0 reference only now,
    # after every timed call.
    cudaq.set_target("tensornet", option=args.precision)
    rows, points = [], {}
    for name, n, batch, row, point, pending in measured:
        if pending is not None:
            _finish(row, pending, cudaq.observe(pending["kernel"], pending["h"],
                                                pending["row0"]).expectation())
        rows.append(row)
        if point is not None:
            points.setdefault(name, []).append((batch if sweep_batches else n, *point))

    _bench.report(rows, args.csv)
    if not args.png:
        return 0
    axis, where = _bench.axis(args)
    for name, pts in points.items():
        series = [("cudaq::cuqml-tensornet — <H> and its gradient", [p[3] for p in pts]),
                  ("cuTensorNet — <H> and its gradient", [p[4] for p in pts]),
                  ("cudaq::cuqml-tensornet — <H>", [p[1] for p in pts]),
                  ("cuTensorNet — <H>", [p[2] for p in pts])]
        # A curve with no point -- cuTensorNet gave no backward -- goes with its style, so
        # every other curve keeps the colour that names its backend.
        kept = [(s, style) for s, style in zip(series, _bench.STYLES) if None not in s[1]]
        noted = [str(p[0]) for p in pts if p[5]]
        note = (f"At {'batch' if sweep_batches else 'n'} = {', '.join(noted)}, cuTensorNet "
                f"refused some term's backward along its own path; it took cuqml-tensornet's "
                f"(the table's note)." if noted and args.path == "own" else None)
        _bench.figure(
            _bench.figure_path(args.png, name), [p[0] for p in pts], [s for s, _ in kept],
            styles=[style for _, style in kept],
            title=f"Tensor network against cuTensorNet: {SCENARIOS[name][2]}",
            subtitle=(f"wall time per call, whole batch, both replayed, {args.precision}, "
                      f"depth {args.reps}{where} — solid the gradient, dashed the forward"),
            note=note, **axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
