"""Pauli expectations by tensor-network contraction: the engine behind ``cuqml-tensornet``.

No state is held. Each Pauli term ``P`` becomes one network, ``<0| U_P^dagger P U_P |0>``,
where ``U_P`` is the gates in ``P``'s backward light cone alone: every other gate meets
its own adjoint and cancels. On a shallow circuit a term's network then has the size its
depth and support give it, however wide the circuit -- which is why this method reaches
widths a state vector cannot hold.

The batch is an index. A parametric gate's tensor carries one matrix per row and a fixed
gate's carries none, so the index runs through every contraction to a ``(batch,)`` value
per term. Gradients are reverse mode through the contractions: one backward pass for
every parameter, the counterpart of the state vector's adjoint sweep, each step's backward
the same one-kernel contraction and each gate's gradient summed once over every copy of it.
Forward mode has no rule here, in the angles or in a gradient's cotangent, and is refused
rather than answered with no tangent.
Parameter shift asks this engine for nothing but values and how many rows fit
(``largest_batch``), so it is autograd's ``ShiftFunction``, the state vector's own.

A gate diagonal on a qubit -- a control, or a diagonal target -- keeps that qubit's index
rather than starting a new one, so an index can join more than two tensors. It is summed
only once no tensor outside a contraction still holds it.

Sampling is a sequence of such networks, one per measured qubit: the probability of the
next qubit's outcome, given the ones a shot has drawn, is ``<0| U^dagger Pi U |0>`` with a
projector ``Pi`` on each -- so shots, too, are drawn without a state.

An amplitude is the one network here with no bra: ``<x| U |0>``, every gate once and each
qubit's last index closed by ``<x_q|``. Nothing meets its adjoint, so there is no light
cone, and the value is the complex result itself rather than its real part.

The contraction order is planned once per term and kept. The planner is greedy: each step
contracts the pair whose result shrinks the network most. Each step is one kernel,
``csrc/contract.cu``: a GEMM library spends one to three on a pair this small, with
every leg of extent 2, and at these sizes it is the kernels a step costs, not its
arithmetic. A deep circuit at a large batch has steps that are large matrix products all
the same, and those the kernel tiles, so that an element it fetches feeds many outputs.

What a call repeats is cut further. A step neither of whose tensors holds a row -- fixed
gates, zero states, Pauli factors, and whatever is made of them alone -- gives the same
tensor every call, so it is contracted once per device and precision and kept. The
parametric gates are built a kind at a time, not one by one. And a call made again with
the same terms, batch and precision is replayed: its second sighting records it as CUDA
graphs -- angles to values and, once a gradient is asked for, angles and cotangent to the
angles' gradient -- with every step on one of several streams, so that the graph holds
only the contraction tree's own dependencies, and independent subtrees and terms run at
once. An unrecorded call -- its first, every sampling step, and any other ``_record``
declines -- runs a wave at a time instead: every term's steps that wait on nothing but
earlier waves go to the GPU together, one call from the host and a few launches.
"""

from __future__ import annotations

import contextlib
import functools
import heapq
import itertools
import math
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from cuqml.core import memory
from cuqml.core.gates import PARAMETRIC, parametric
from cuqml.cute.ops import cute_contract_pair, cute_contract_wave

#: The index every batch-carrying tensor shares. Planning sizes it at ``_PLAN_BATCH``
#: whatever the batch at call time, so one plan serves every batch: large enough that
#: rows are multiplied in after the fixed tensors around them are contracted.
_BATCH = 0
_PLAN_BATCH = 64

#: A Pauli factor as the tensor between the bra's index and the ket's, ``<b|P|k>``. Z is
#: diagonal, so it sits on the one index both sides share, and so does the projector
#: |1><1| a sampling step measures with.
_PAULI = {"X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]], "Z": [1, -1], "1": [0, 1]}

#: The amplitude network's key among a network's plans, where a term's key is its
#: ``(qubit, basis)`` pairs: one plan serves every basis state, each handed in per row.
_AMPLITUDES = ("amplitudes",)

#: The share of the memory budget recordings may keep between calls, together, across
#: every network. Each keeps its forward's intermediates and its backward's cotangents and
#: gradients -- measured at 1.9 to 3.1 times the intermediates alone -- so each is charged
#: three times them, or what its graphs' pool turns out to reserve where that is more: the
#: allocator's 2 MB minimum, for a small call. The least recently used are dropped to make
#: room; a call charged more than the whole share is not recorded.
_RECORDED_SHARE = 4
_RECORDINGS: OrderedDict[tuple, _Recording] = OrderedDict()

#: Streams a recording spreads its steps over: torch's pool holds 32 per device, and 32
#: measured fastest in total of 8, 16 and 32, over networks of 2 to 72 terms and one to
#: four layers of gates.
_STREAMS = 32


@dataclass(frozen=True, eq=False)
class Gate:
    """One gate as a tensor: the qubits it acts on, and how its matrix is made.

    ``base`` acts on the targets alone, bit ``b`` of its index naming ``targets[b]``, and
    the controls are applied around it. It is fixed -- complex128, ``(2**k, 2**k)``, or
    ``(2,)`` for a gate diagonal on its one target -- or ``None`` for a parametric gate,
    which is built per row from ``kind`` and the angles from ``slot`` on.
    """

    controls: tuple[int, ...]
    targets: tuple[int, ...]
    diagonal: bool
    base: torch.Tensor | None = None
    kind: str | None = None
    slot: int = 0

    @property
    def qubits(self) -> tuple[int, ...]:
        return self.controls + self.targets


@dataclass
class _Plan:
    """One term's network, and the order it contracts in.

    ``sources`` says where each tensor comes from: ``("zero",)``, ``("pauli", basis)``,
    ``("gate", index, conjugated)`` or ``("projector", qubit)``; ``rows`` are the ones
    holding a row, handed in every call. Tensors are numbered sources first, then each
    step's result, and a step is ``(out, a, b, legs)``, ``legs`` being ``a``'s, ``b``'s and
    the result's. ``fixed`` are the steps holding no row, contracted once per device and
    precision and kept in ``folded``; ``steps`` are the rest, run every call, and
    ``result`` is the last tensor. ``elements`` is what the steps' results hold together:
    so many elements, and so many more per row. ``real`` says whether the value is the
    result's real part -- an expectation's or a probability's, whose imaginary part is
    rounding -- or the result itself, an amplitude.
    """

    sources: list[tuple]
    rows: tuple[int, ...]
    fixed: list[tuple]
    steps: list[tuple]
    result: int
    elements: tuple[int, int]
    folded: dict = field(default_factory=dict)
    real: bool = True


@dataclass
class _Kind:
    """One kind of parametric gate in a call: its gates, the angles each reads, and the
    slot each copy of one in the call's plans -- ``(plan position, source index)`` -- has
    its gradient written to: ``depth`` slots a gate, the gate's copies in its first ones."""

    gates: list[int]
    angles: torch.Tensor
    slots: dict[tuple[int, int], int]
    depth: int


class _Schedule:
    """A call's steps in waves, each one ``cute_contract_wave``: a wave's steps wait only on
    earlier waves', across every term, so an unrecorded call costs the host one call a
    wave rather than one a step. ``forward`` holds each wave's ``(term, out, a, b)``, a
    step's wave one past the later of its tensors'; ``backward`` each level's
    ``(term, out, i, j, bra)``, every contraction the sweep makes from the cotangents its
    level holds -- made only once a sweep asks, since sampling and calls without a gradient
    never do."""

    def __init__(self, plans: list[_Plan]) -> None:
        self.plans = plans
        forward = defaultdict(list)
        for t, plan in enumerate(plans):
            depth: dict[int, int] = {}
            for out, a, b, legs in plan.steps:
                depth[out] = 1 + max(depth.get(a, 0), depth.get(b, 0))
                forward[depth[out]].append(((t, out, a, b), legs))
        self.forward = _waves(forward)
        self._backward = None

    @property
    def backward(self) -> list[tuple[list, object]]:
        if self._backward is None:
            backward = defaultdict(list)
            for t, plan in enumerate(self.plans):
                level = {plan.result: 0}
                for out, a, b, (legs_a, legs_b, legs_out) in reversed(plan.steps):
                    for i, j, legs_i, legs_j in ((a, b, legs_a, legs_b), (b, a, legs_b, legs_a)):
                        source = plan.sources[i] if i < len(plan.sources) else None
                        if _BATCH not in legs_i or (source is not None and source[0] != "gate"):
                            continue
                        backward[level[out]].append(
                            ((t, out, i, j, source is not None and source[2]),
                             (legs_out, legs_j, legs_i)))
                        if source is None:
                            level[i] = level[out] + 1
            self._backward = _waves(backward)
        return self._backward


def _waves(by_depth: dict) -> list[tuple[list, object]]:
    """Each depth's steps, and the one launcher their modes make."""
    return [([step for step, _ in by_depth[d]],
             cute_contract_wave([_modes(*legs) for _, legs in by_depth[d]]))
            for d in sorted(by_depth)]


class Network:
    """A circuit as its gates, answering Pauli expectations by contraction."""

    def __init__(self, n_qubits: int, gates: list[Gate]) -> None:
        self.n_qubits = n_qubits
        self.gates = gates
        self._plans: dict[tuple, _Plan] = {}
        self._fixed: dict[tuple, torch.Tensor] = {}
        self._layouts: dict[tuple, list[_Kind]] = {}
        self._schedules: dict[tuple, _Schedule] = {}
        # Each unrecorded call, by hash: how often it has been made since it was last
        # recorded, and how often it must be to be recorded -- twice, and twice as often
        # again each time its recording is dropped, so that calls taking turns at too
        # little room do not record each other away on every turn. A collision only
        # records a call early.
        self._seen: dict[int, list[int]] = {}

    def expectations(self, theta: torch.Tensor, terms: list, what: str) -> torch.Tensor:
        """``(batch, n_terms)``: each term's coefficient times its expectation.

        One row per row of ``theta``, the ``(batch, n_slots)`` angles, at its precision and
        differentiable in it. ``terms`` are ``PauliString``s. A call made a second time
        with the same terms, batch and precision is recorded, and replayed from then on.
        """
        batch = theta.shape[0]
        cdtype = torch.complex128 if theta.dtype == torch.float64 else torch.complex64
        keys = tuple(_term_key(term) for term in terms)
        coeffs = tuple(term.coeff for term in terms)
        call = (self, keys, coeffs, batch, theta.dtype, theta.device)
        recording = _RECORDINGS.get(call)
        if recording is not None:
            _RECORDINGS.move_to_end(call)
        else:
            plans = [self._plan_terms(key) for key in keys]
            self._require_fits(plans, batch, cdtype,
                               theta.requires_grad and torch.is_grad_enabled(), what)

            def values(angles: torch.Tensor, lanes: _Lanes | None = None) -> torch.Tensor:
                kinds = self._kinds(keys, plans, angles.device)
                raw = _Contraction.apply(self, plans, kinds, cdtype, lanes, angles.shape[0],
                                         angles.device, {}, *self._gates(kinds, angles, cdtype))
                return torch.stack([coeff * value for coeff, value in zip(coeffs, raw)],
                                   dim=1)

            recording = self._record(call, values, theta, plans, cdtype)
            if recording is None:
                return values(theta)
        if theta.requires_grad and torch.is_grad_enabled():
            return _Replay.apply(theta, recording)
        _require_no_tangent(theta, what)
        return recording.forward(theta)

    def sample(self, theta: torch.Tensor, measured: list[int], shots: int,
               generator: torch.Generator | None, what: str) -> torch.Tensor:
        """``(batch, shots, k)`` bits: each row's shots over ``measured``, in that order.

        Drawn qubit by qubit from conditional marginals, without a state: the chance the
        next qubit reads 1, given what a shot has drawn so far, is one contraction -- each
        drawn qubit held by a projector onto its outcome, the next by ``|1><1|`` -- and
        every distinct (row, prefix) is one batch row of it, so shots that agree so far
        are computed once. Each projector is divided by the probability its outcome was
        drawn with, so the contraction is the conditional itself, and a long prefix's
        vanishing probability never underflows.
        """
        batch, device = theta.shape[0], theta.device
        cdtype = torch.complex128 if theta.dtype == torch.float64 else torch.complex64
        n = batch * shots
        rows = torch.arange(batch, device=device).repeat_interleave(shots)
        bits = torch.zeros(n, len(measured), dtype=torch.long, device=device)
        drawn = torch.ones(n, len(measured), dtype=theta.dtype, device=device)
        for j, qubit in enumerate(measured):
            key = torch.cat([rows[:, None], bits[:, :j]], dim=1)
            prefixes, inverse = torch.unique(key, dim=0, return_inverse=True)
            # One shot standing for each prefix: they hold the same bits and probabilities.
            first = torch.empty(len(prefixes), dtype=torch.long, device=device)
            first.scatter_(0, inverse, torch.arange(n, device=device))
            term = tuple(sorted([(q, "P") for q in measured[:j]] + [(qubit, "1")]))
            plan = self._plan_terms(term)

            def remedy(fits) -> str:
                # A way is named only where taking it alone would fit: fewer shots leave
                # each row a prefix of its own, fewer rows leave a row the prefixes it has.
                shots = fits(batch)
                rows = batch > 1 and fits(int(torch.bincount(prefixes[:, 0]).max()))
                if shots and rows:
                    return "draw for fewer rows, or fewer shots, at a time"
                if shots:
                    return ("draw fewer shots at a time" if batch == 1 else
                            "draw fewer shots at a time: fewer rows cannot help, one row's "
                            "prefixes alone not fitting")
                if rows:
                    return ("draw for fewer rows at a time: fewer shots cannot help, each row "
                            "needing a prefix of its own")
                return "draw for fewer rows and fewer shots at a time: neither alone can help"

            self._require_fits(
                [plan], len(prefixes), cdtype, False, what,
                asked=f"drawing qubit {qubit} for {len(prefixes)} distinct prefix(es) -- a row "
                      f"and the outcomes drawn before it -- from {batch} row(s) of {shots} "
                      f"shot(s) each",
                remedy=remedy,
                alone="reduce the circuit's depth around the measured qubits: fewer rows or "
                      "shots cannot help, one prefix alone needing about {} GB")
            kinds = self._kinds((term,), [plan], device)
            made = _views(kinds, self._gates(kinds, theta[prefixes[:, 0]], cdtype))
            made.update((("projector", q), (torch.nn.functional.one_hot(bits[first, i], 2)
                                            / drawn[first, i, None]).to(cdtype))
                        for i, q in enumerate(measured[:j]))
            one = self._contract_waves([plan], made, len(prefixes), device, cdtype)[0]
            stray = float((one - one.clamp(0.0, 1.0)).abs().max())
            if stray > 1e-3:
                raise RuntimeError(
                    f"{what}: a conditional probability came out {stray:.3e} beyond "
                    f"[0, 1], too far to be rounding: the circuit is not normalised, so "
                    f"there is no distribution to draw from.")
            p = one.clamp(0.0, 1.0)[inverse]
            hit = torch.rand(n, generator=generator, device=device, dtype=theta.dtype) < p
            bits[:, j] = hit.long()
            drawn[:, j] = torch.where(hit, p, 1.0 - p)
        return bits.to(torch.uint8).reshape(batch, shots, len(measured))

    def amplitudes(self, theta: torch.Tensor, basis: torch.Tensor, what: str) -> torch.Tensor:
        """``(batch, k)`` complex: each row's amplitude of each of ``basis``'s ``k`` basis
        states, ``(k, n_qubits)`` bits on the host with qubit ``q`` in column ``q``,
        differentiable in ``theta``.

        The basis states go on the batch axis, as ``sample``'s prefixes do: row ``(b, j)``
        holds row ``b``'s angles and closes each qubit on basis state ``j``'s bit, so one
        plan serves every basis state and one contraction answers them all. A call made a
        second time with the same basis states, batch and precision is recorded, and
        replayed from then on, as ``expectations`` is.
        """
        batch, k = theta.shape[0], basis.shape[0]
        cdtype = torch.complex128 if theta.dtype == torch.float64 else torch.complex64
        plan = self._plans.get(_AMPLITUDES)
        if plan is None:
            plan = self._plans[_AMPLITUDES] = _amplitude_plan(self.gates, self.n_qubits)
        call = (self, _AMPLITUDES, tuple(map(tuple, basis.tolist())), batch, theta.dtype,
                theta.device)
        recording = _RECORDINGS.get(call)
        if recording is not None:
            _RECORDINGS.move_to_end(call)
        else:
            keeps_graph = theta.requires_grad and torch.is_grad_enabled()

            def remedy(fits) -> str:
                # As for sampling: a way is named only where taking it alone would fit.
                states, rows = k > 1 and fits(batch), batch > 1 and fits(k)
                if states and rows:
                    return "ask for fewer basis states, or fewer rows, at a time"
                if states:
                    return "ask for fewer basis states at a time"
                if rows:
                    return "ask for fewer rows at a time"
                return ("ask for fewer basis states and fewer rows at a time: neither alone "
                        "can help")

            self._require_fits([plan], batch * k, cdtype, keeps_graph, what,
                               asked=f"contracting {k} basis state(s)' amplitudes for each "
                                     f"of {batch} row(s)",
                               remedy=remedy,
                               alone="no smaller call helps: one basis state for one row "
                                     "needs about {} GB")
            # Row (b, j) closes on basis state j: k one-hot rows per row of theta. Made
            # here, outside what a recording captures, so that a replay reads them where
            # they are.
            caps = (torch.nn.functional.one_hot(basis, 2).to(theta.device, cdtype)
                    .repeat(batch, 1, 1))
            given = {("projector", q): caps[:, q] for q in range(self.n_qubits)}

            def values(angles: torch.Tensor, lanes: _Lanes | None = None) -> torch.Tensor:
                kinds = self._kinds((_AMPLITUDES,), [plan], angles.device)
                rows = angles.repeat_interleave(k, dim=0)
                (raw,) = _Contraction.apply(self, [plan], kinds, cdtype, lanes, rows.shape[0],
                                            angles.device, given,
                                            *self._gates(kinds, rows, cdtype))
                return raw.view(angles.shape[0], k)

            recording = self._record(call, values, theta, [plan], cdtype, batch * k)
            if recording is None:
                return values(theta)
        if theta.requires_grad and torch.is_grad_enabled():
            return _Replay.apply(theta, recording)
        _require_no_tangent(theta, what)
        return recording.forward(theta)

    def _contract(self, plan: _Plan, made: dict, rows: int, device: torch.device,
                  cdtype: torch.dtype, lanes: _Lanes | None = None,
                  keep: list | None = None) -> torch.Tensor:
        """One plan's value for each of ``rows`` rows, ``(rows,)``: real, or the complex
        result itself where the plan says so.

        ``made`` holds the plan's row tensors, parametric gates and projectors. With
        ``lanes`` each step runs on one of their streams. With ``keep`` every tensor is
        kept there, for a backward sweep; otherwise each is let go once read.
        """
        tensors = dict(self._folded(plan, device, cdtype))
        for index in plan.rows:
            tensors[index] = self._tensor(plan.sources[index], device, cdtype, made)
        makers: dict = {}
        for out, a, b, legs in plan.steps:
            x, y = ((tensors[a], tensors[b]) if keep is not None
                    else (tensors.pop(a), tensors.pop(b)))
            tensors[out] = (_pair(x, y, legs, rows) if lanes is None
                            else lanes.run(makers, out, (a, b), x, y, legs, rows))
        if keep is not None:
            keep.append(tensors)
        value = tensors[plan.result].real if plan.real else tensors[plan.result]
        return value if value.dim() else value.expand(rows)

    def _contract_waves(self, plans: list[_Plan], made: dict, rows: int,
                        device: torch.device, cdtype: torch.dtype,
                        keep: list | None = None) -> list[torch.Tensor]:
        """Each plan's value, ``(rows,)``, as ``_contract`` gives it -- the steps a wave at a
        time across every plan, so that the host makes one call a wave. With ``keep`` every
        plan's tensors are kept there, in plan order, for a backward sweep."""
        tensors = []
        for plan in plans:
            held = dict(self._folded(plan, device, cdtype))
            for index in plan.rows:
                held[index] = self._tensor(plan.sources[index], device, cdtype, made)
            tensors.append(held)
        take = (lambda t, i: tensors[t][i]) if keep is not None else (
            lambda t, i: tensors[t].pop(i))
        for steps, wave in self._schedule(plans).forward:
            xs = [take(t, a) for t, _, a, _ in steps]
            ys = [take(t, b) for t, _, _, b in steps]
            for (t, out, _, _), result in zip(steps, wave.run(xs, ys, rows, [None] * len(steps))):
                tensors[t][out] = result
        if keep is not None:
            keep.extend(tensors)
        values = []
        for plan, held in zip(plans, tensors):
            value = held[plan.result].real if plan.real else held[plan.result]
            values.append(value if value.dim() else value.expand(rows))
        return values

    def _chunks(self, plans: list[_Plan], rows: int, cdtype: torch.dtype) -> list[list[_Plan]]:
        """``plans`` in runs that fit the memory budget run together: a wave holds every
        plan's tensors of its run at once, where one plan at a time held only its own."""
        budget = memory.budget()
        runs, run, need = [], [], 0
        for plan in plans:
            one = self._need([plan], rows, cdtype, False)
            if run and need + one > budget:
                runs.append(run)
                run, need = [], 0
            run.append(plan)
            need += one
        return runs + [run] if run else runs

    def _schedule(self, plans: list[_Plan]) -> _Schedule:
        """``plans``' steps in waves, made once per set of plans. A plan is never dropped from
        ``_plans``, so ids name them for as long as this lives."""
        key = tuple(map(id, plans))
        schedule = self._schedules.get(key)
        if schedule is None:
            schedule = self._schedules[key] = _Schedule(plans)
        return schedule

    def _folded(self, plan: _Plan, device: torch.device,
                cdtype: torch.dtype) -> dict[int, torch.Tensor]:
        """The plan's tensors holding no row that a step run per call reads: its fixed
        steps contracted, once per device and precision."""
        key = (device, cdtype)
        folded = plan.folded.get(key)
        if folded is None:
            rows = set(plan.rows)
            with _kept():
                tensors = {index: self._tensor(source, device, cdtype, {})
                           for index, source in enumerate(plan.sources) if index not in rows}
                for out, a, b, legs in plan.fixed:
                    tensors[out] = _pair(tensors.pop(a), tensors.pop(b), legs, 1)
            folded = plan.folded[key] = tensors
        return folded

    def _kinds(self, keys: tuple, plans: list[_Plan], device: torch.device) -> list[_Kind]:
        """The parametric gates ``plans`` hold, a kind at a time: laid out once per call
        and device."""
        kinds = self._layouts.get((keys, device))
        if kinds is None:
            # Every copy of a parametric gate, as the gate it copies.
            copies = {(t, i): plan.sources[i][1] for t, plan in enumerate(plans)
                      for i in plan.rows if plan.sources[i][0] == "gate"}
            found = defaultdict(list)
            for index in sorted(set(copies.values())):
                gate = self.gates[index]
                found[gate.kind, len(gate.controls)].append(index)
            kinds = []
            for (kind, _), gates in found.items():
                position = {index: g for g, index in enumerate(gates)}
                of = {copy: position[index] for copy, index in copies.items()
                      if index in position}
                depth = max(Counter(of.values()).values(), default=0)
                seen = [0] * len(gates)
                slots = {}
                for copy, g in of.items():
                    slots[copy] = g * depth + seen[g]
                    seen[g] += 1
                with _kept():
                    angles = torch.tensor([[self.gates[i].slot + p
                                            for p in range(PARAMETRIC[kind][0])]
                                           for i in gates], device=device)
                kinds.append(_Kind(gates, angles, slots, depth))
            self._layouts[keys, device] = kinds
        return kinds

    def _gates(self, kinds: list[_Kind], theta: torch.Tensor,
               cdtype: torch.dtype) -> list[torch.Tensor]:
        """Each kind's gates for every row of ``theta``, ``(batch, n_gates, ...)``: one
        gather of the angles and one matrix build per kind, not per gate."""
        groups = []
        for kind in kinds:
            first = self.gates[kind.gates[0]]
            base = parametric(first.kind,
                              theta[:, kind.angles].reshape(-1, kind.angles.shape[1]))
            groups.append(_controlled(first, base.reshape(theta.shape[0], len(kind.gates),
                                                          *base.shape[1:]).to(cdtype)))
        return groups

    def _record(self, call: tuple, values, theta: torch.Tensor, plans: list[_Plan],
                cdtype: torch.dtype, rows: int | None = None) -> _Recording | None:
        """The recording this call replays from, made at its second sighting -- or
        ``None``, to run it as it is. ``rows`` are the contractions' rows, where they are
        not ``theta``'s.

        Not at the first, so a call made once costs what it always did; not at the second
        if a recording of it has been dropped before, but later each time; not inside a
        caller's own capture, which a recording cannot nest in; not for no rows, which leave
        nothing to replay; and not where what it would keep exceeds the recordings' share
        of the memory budget on its own.
        """
        if torch.cuda.is_current_stream_capturing() or not theta.shape[0]:
            return None
        seen = self._seen.setdefault(hash(call), [0, 2])
        seen[0] += 1
        if seen[0] < seen[1]:
            return None
        keeps = 3 * self._need(plans, theta.shape[0] if rows is None else rows, cdtype, True)
        room = memory.budget() // _RECORDED_SHARE
        if keeps > room:
            return None
        # Room made for the estimate first, so the capture has it, and then for what the
        # capture measured.
        _make_room(room - keeps)
        seen[0] = 0
        recording = _Recording(values, theta, keeps)
        _make_room(room - recording.keeps)
        _RECORDINGS[call] = recording
        return recording

    # -- planning ----------------------------------------------------------------

    def _plan_terms(self, key: tuple[tuple[int, str], ...]) -> _Plan:
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _plan(self.gates, key)
        return plan

    @staticmethod
    def _need(plans: list[_Plan], batch: int, cdtype: torch.dtype, keeps_graph: bool) -> int:
        """Bytes the plans' contractions hold at once.

        A backward pass keeps every term's intermediates until it runs, so then they all
        count; without one, a call needs no more than its largest term at once, since
        ``_chunks`` runs terms together only as far as the budget holds them.
        """
        per_term = [(plan.elements[0] + batch * plan.elements[1]) * cdtype.itemsize
                     for plan in plans]
        return sum(per_term) if keeps_graph else max(per_term, default=0)

    def _require_fits(self, plans: list[_Plan], batch: int, cdtype: torch.dtype,
                      keeps_graph: bool, what: str, extra: int = 0, asked: str | None = None,
                      remedy: str | Callable[[Callable[[int], bool]], str] =
                      "reduce the batch, or the circuit's depth around the terms",
                      alone: str = "reduce the circuit's depth around the terms: a smaller "
                                   "batch cannot help, its largest term needing about {} GB "
                                   "for one row") -> None:
        """Refuse, before contracting, what the GPU cannot hold -- beside ``extra`` bytes a
        row that the caller holds for the call itself -- saying what was ``asked``, an
        observable's terms at the batch unless the caller says otherwise, and what would
        help, by what one row needs: ``remedy`` where one row fits -- a string, or where
        what helps depends on which smaller call would fit, a function of ``fits``, which
        says whether a count does; fewer terms at a time, or parameter shift, where one row
        fits only without the intermediates a backward pass keeps; and ``alone``, what one
        row needs in its ``{}``, where not even its largest term fits. The figures are
        the ones judged by: the budget, and what it is ``memory.HEADROOM`` of."""
        budget = memory.budget()
        need = self._need(plans, batch, cdtype, keeps_graph) + batch * extra
        if need <= budget:
            return
        one = self._need(plans, 1, cdtype, False) + extra
        kept = self._need(plans, 1, cdtype, keeps_graph) + extra
        if one > budget:
            remedy = alone.format(f"{one / 1e9:.3g}")
        elif kept > budget:
            remedy = (f"take the gradient over fewer terms at a time, or by parameter shift, "
                      f"which keeps none: a smaller batch cannot help, one row needing about "
                      f"{kept / 1e9:.3g} GB kept for the backward pass though each term alone "
                      f"fits")
        elif callable(remedy):
            remedy = remedy(lambda count: self._need(plans, count, cdtype, keeps_graph)
                            + count * extra <= budget)
        _, total = torch.cuda.mem_get_info()
        held = ("kept for the backward pass" if keeps_graph
                else "for its largest term" if asked is None else "at once")
        asked = asked or f"contracting this observable's {len(plans)} term(s) at batch {batch}"
        gb = lambda nbytes: f"{nbytes / 1e9:.3g} GB"
        room = max(budget, 0)
        raise torch.cuda.OutOfMemoryError(
            f"{what}: {asked} needs about {gb(need)} {held}, and only {gb(room)} may be "
            f"claimed, {memory.HEADROOM:.0%} of the {gb(room / memory.HEADROOM)} free or "
            f"cached of {gb(total)}. cuqml-tensornet does not slice a contraction to fit, "
            f"so {remedy}.")

    def largest_batch(self, terms: list, dtype: torch.dtype, what: str, rows: int,
                      per_row: int) -> int:
        """How many of ``rows`` one call over ``terms`` holds with no backward pass to keep,
        while the caller holds ``per_row`` bytes a row for it: all of them where they fit,
        else the most that do, by the count ``_require_fits`` refuses by -- which refuses
        here too when not one row fits."""
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        plans = [self._plan_terms(_term_key(term)) for term in terms]

        def need(batch: int) -> int:
            return self._need(plans, batch, cdtype, False) + batch * per_row

        budget = memory.budget()
        if need(rows) <= budget:
            return rows
        self._require_fits(plans, 1, cdtype, False, what, per_row,
                           asked=f"contracting one row of this observable's {len(plans)} "
                                 f"term(s)")
        fits, over = 1, rows        # the need grows with the rows: fits holds, over not
        while over - fits > 1:
            mid = (fits + over) // 2
            if need(mid) <= budget:
                fits = mid
            else:
                over = mid
        return fits

    # -- tensors -----------------------------------------------------------------

    def _tensor(self, source: tuple, device: torch.device, cdtype: torch.dtype,
                made: dict) -> torch.Tensor:
        if source[0] == "gate":
            _, index, conjugated = source
            tensor = (made[index] if self.gates[index].kind is not None
                      else self._gate(index, device, cdtype))
            return tensor.conj() if conjugated else tensor
        if source[0] == "projector":
            return made[source]
        key = (source, device, cdtype)
        tensor = self._fixed.get(key)
        if tensor is None:
            value = [1, 0] if source[0] == "zero" else _PAULI[source[1]]
            tensor = self._fixed[key] = torch.tensor(value, dtype=cdtype, device=device)
        return tensor

    def _gate(self, index: int, device: torch.device, cdtype: torch.dtype) -> torch.Tensor:
        """A fixed gate's tensor, made once per device and precision."""
        key = (index, device, cdtype)
        tensor = self._fixed.get(key)
        if tensor is None:
            gate = self.gates[index]
            tensor = self._fixed[key] = _controlled(gate, gate.base.to(device, cdtype))
        return tensor


class _Recording:
    """One call as CUDA graphs: the angles to the values, and -- recorded the first time a
    gradient is asked for -- the angles and a cotangent to the angles' gradient.

    A replay copies its inputs in and its results out, so nothing one replay leaves behind
    is read by another, and two calls' values or gradients never share memory. For the
    same reason the backward graph computes the forward again rather than reading what the
    forward graph left: a second call may have replayed it since.
    """

    def __init__(self, values, theta: torch.Tensor, estimate: int) -> None:
        self.values, self.estimate = values, estimate
        self.stream = torch.cuda.Stream(theta.device)
        self.lanes = _Lanes(theta.device)
        with _kept():
            self.theta = theta.detach().clone()
            self.forward_graph, self.out, self.reserved = _capture(
                lambda: values(self.theta, self.lanes), self.stream)
        self.backward_graph = None

    @property
    def keeps(self) -> int:
        """What it is charged against the recordings' share: what was estimated before it
        was made, or what its graphs' pool reserves, whichever is more."""
        return max(self.estimate, self.reserved)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        self.theta.copy_(theta)
        self.forward_graph.replay()
        return self.out.clone()

    def backward(self, theta: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
        if self.backward_graph is None:
            def gradient() -> torch.Tensor:
                with torch.enable_grad():
                    angles = self.theta.detach().requires_grad_()
                    return torch.autograd.grad(self.values(angles, self.lanes), angles,
                                               self.cotangent)[0]

            with _kept():
                self.cotangent = torch.zeros_like(self.out)
                self.backward_graph, self.grad, reserved = _capture(
                    gradient, self.stream, self.forward_graph.pool())
            self.reserved += reserved
        self.theta.copy_(theta)
        self.cotangent.copy_(cotangent)
        self.backward_graph.replay()
        return self.grad.clone()


def _make_room(room: int) -> None:
    """Drop the least recently used recordings until the rest are charged ``room`` at most.
    A call whose recording is dropped must be made twice as often again to be recorded
    anew."""
    charged = sum(recording.keeps for recording in _RECORDINGS.values())
    while _RECORDINGS and charged > room:
        call, recording = _RECORDINGS.popitem(last=False)
        charged -= recording.keeps
        call[0]._seen[hash(call)][1] *= 2


class _Replay(torch.autograd.Function):
    """A recording's values, differentiable in the angles through its backward graph."""

    @staticmethod
    def forward(ctx, theta: torch.Tensor, recording: _Recording) -> torch.Tensor:
        ctx.recording = recording
        ctx.save_for_backward(theta)
        return recording.forward(theta)

    @staticmethod
    def backward(ctx, cotangent: torch.Tensor):
        (theta,) = ctx.saved_tensors
        _require_no_tangent(cotangent)
        if torch.is_grad_enabled():
            # A derivative of the gradient: the recording holds none, so the contraction
            # is differentiated itself, exactly as an unrecorded call's would be.
            values = ctx.recording.values(theta)
            return torch.autograd.grad(values, theta, cotangent, create_graph=True)[0], None
        return ctx.recording.backward(theta, cotangent), None


def _require_no_tangent(tensor: torch.Tensor, what: str | None = None) -> None:
    """Refuse forward-mode AD by name, where it would be answered with its tangent gone:
    zeros, to whatever asked for it. ``tensor`` is one of the two a dual tensor, which
    carries a tangent, comes in by.

    The angles of ``what``, the call. They need not require grad, so they come to the
    replay that takes no gradient, which copies them into the recording's own angles and
    leaves the tangent behind. Tested only there: an unrecorded call's contraction, and
    ``_Replay``, are ``autograd.Function``s with no ``jvp``, at which torch refuses a dual
    itself, with the same ``NotImplementedError`` -- unless no term reads an angle, when
    the contraction is handed no tensor, and the value, constant, rightly has no tangent.

    Or, with no ``what``, the cotangent a backward pass is handed: a dual wherever a dual
    tensor weighs the call's output, or its gradient. The pass is kernels, or a
    recording's copy and replay, and would hand back a gradient without the tangent. So
    would one that keeps a graph, and ``_Pair``'s own, or with a part of it: torch
    refuses a dual only where a ``_Pair`` is applied, and a step goes through one only
    where a gradient is wanted of it.
    """
    if torch.autograd.forward_ad.unpack_dual(tensor).tangent is None:
        return
    if what is None:
        raise NotImplementedError(
            "cuqml-tensornet: forward-mode AD was asked for through a gradient -- the "
            "cotangent its backward pass was handed is a dual tensor, carrying a tangent, "
            "as a dual tensor downstream of the call makes it inside "
            "torch.autograd.forward_ad.dual_level -- and the pass has no forward-mode "
            "rule, so the gradient would lose its tangent: zeros, or a part of it, to "
            "whatever reads it. That tangent is a derivative of the gradient, which "
            "reverse mode provides: take the gradient with create_graph=True, then "
            ".backward() or torch.autograd.grad on it. For the gradient alone, take it "
            "once the dual level has closed.")
    raise NotImplementedError(
        f"{what}: forward-mode AD was asked for -- the angles are dual tensors, carrying a "
        f"tangent, as torch.autograd.forward_ad makes them, and torch.func.jvp and jacfwd, "
        f"and torch.autograd.functional.jacobian under strategy='forward-mode' -- and "
        f"cuqml-tensornet's contractions have no forward-mode rule, so the result would "
        f"carry no tangent: zeros, to whatever reads it. Reverse mode provides the "
        f"derivative: .backward(), or torch.autograd.grad, on angles that require grad.")


class _Lanes:
    """The streams a recording runs a call's steps on, so that its graph holds only the
    contraction tree's own dependencies.

    A step continues the stream of an operand whose maker was that stream's last step,
    and otherwise starts on the next stream in turn; it waits only for an operand another
    stream made. Every stream starts after the current one's work so far -- the row
    tensors -- and the current stream waits for all of them at the end. Every tensor a
    step makes is allocated on that one, ``home``, and every tensor a step reads or writes
    is held until then, so that no memory is handed out again while a stream may still be
    reading it. (``record_stream`` would tell the allocator as much, but inside a capture,
    on torch 2.13, it gave wrong gradients and corrupted the allocator's own heap.)
    """

    def __init__(self, device: torch.device) -> None:
        self.streams = [torch.cuda.Stream(device) for _ in range(_STREAMS)]
        self.next = 0
        self.held: list = []

    def fork(self) -> None:
        self.home = torch.cuda.current_stream()
        start = self.home.record_event()
        for stream in self.streams:
            stream.wait_event(start)
        self.last = [None] * _STREAMS

    def run(self, makers: dict, key: int, deps: tuple, x: torch.Tensor, y: torch.Tensor,
            legs: tuple, rows: int, into: torch.Tensor | None = None) -> torch.Tensor:
        """``_kernel(x, y, ...)`` on a stream, after what made ``deps``; ``makers[key]``
        becomes this step."""
        made = [makers[i] for i in deps if i in makers]
        lane = next((lane for lane, event in made if self.last[lane] is event), None)
        if lane is None:
            lane, self.next = self.next, (self.next + 1) % _STREAMS
        stream = self.streams[lane]
        for other, event in made:
            if other != lane:
                stream.wait_event(event)
        with torch.cuda.stream(stream):
            result = _kernel(x, y, legs, rows, into, self.home)
        self.held += (x, y, result)
        self.last[lane] = stream.record_event()
        makers[key] = (lane, self.last[lane])
        return result

    def join(self) -> None:
        for stream in self.streams:
            torch.cuda.current_stream().wait_stream(stream)
        self.held = []


def _capture(work, stream: torch.cuda.Stream,
             pool=None) -> tuple[torch.cuda.CUDAGraph, object, int]:
    """``work`` recorded as a CUDA graph on ``stream``, what the recording returned, and
    the bytes the capture reserved for the graph's memory pool.

    It runs once there first, so whatever initialises lazily does so outside the graph.
    What the pool reserves is held out of the memory budget while the graph lives.
    """
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work()
        graph = torch.cuda.CUDAGraph()
        before = memory.reserved(stream.device)
        graph.capture_begin(pool=pool)
        try:
            out = work()
        except BaseException:
            try:
                graph.capture_end()
            except RuntimeError:
                pass  # the capture is already broken; the error above is the one to see
            raise
        graph.capture_end()
        reserved = memory.reserved(stream.device) - before
        memory.hold(graph, reserved)
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out, reserved


class _Contraction(torch.autograd.Function):
    """A call's terms contracted from each kind's gates, ``(batch, n_gates, ...)``, and
    differentiated by a reverse sweep of its own.

    ``given`` are the plans' tensors that are handed in at run time and hold no angle --
    an amplitude's per-row basis states -- so nothing is differentiated in them.

    The sweep runs every step backward through the same one-kernel contraction, and
    writes each copy of a gate's gradient to a slot of its own -- a bra copy's conjugated
    by the kernel as it writes -- so that each kind's copies are summed into its gates by
    one sum over the slots, where autograd would add them one at a time, on the one stream
    the gates were built on. The sum runs in a fixed order, so a gradient is the same bit
    for bit every time. A second derivative is taken step by step instead, through
    ``_Pair``, which autograd can differentiate again.
    """

    @staticmethod
    def forward(ctx, network: Network, plans: list[_Plan], kinds: list[_Kind],
                cdtype: torch.dtype, lanes: _Lanes | None, rows: int, device: torch.device,
                given: dict, *groups: torch.Tensor) -> tuple[torch.Tensor, ...]:
        made = _views(kinds, groups)
        made.update(given)
        if lanes is not None:
            # Whatever the lanes read is made before they fork: they start from that point.
            for plan in plans:
                network._folded(plan, device, cdtype)
            lanes.fork()
        # Every tensor is kept for the sweep only if a gradient is wanted; otherwise each
        # term's are freed as it goes, as the sizing assumes.
        kept = [] if any(ctx.needs_input_grad[8:]) else None
        if lanes is None:
            # Unrecorded, so a wave at a time: one call to the host each. A recording keeps
            # its streams, which never wait on a wave's slowest member.
            runs = [plans] if kept is not None else network._chunks(plans, rows, cdtype)
            values = tuple(value for run in runs for value in
                           network._contract_waves(run, made, rows, device, cdtype, kept))
        else:
            values = tuple(network._contract(plan, made, rows, device, cdtype, lanes, kept)
                           for plan in plans)
        if lanes is not None:
            lanes.join()
        ctx.save_for_backward(*groups)
        ctx.network, ctx.plans, ctx.kinds, ctx.cdtype = network, plans, kinds, cdtype
        ctx.lanes, ctx.rows, ctx.device, ctx.kept = lanes, rows, device, kept
        ctx.given = given
        return values

    @staticmethod
    def backward(ctx, *cotangents: torch.Tensor):
        groups = ctx.saved_tensors
        unused = (None,) * 8
        for cotangent in cotangents:
            _require_no_tangent(cotangent)
        if torch.is_grad_enabled():
            # A derivative of the gradient: the contraction differentiated step by step.
            made = _views(ctx.kinds, groups)
            made.update(ctx.given)
            values = [ctx.network._contract(plan, made, ctx.rows, ctx.device, ctx.cdtype)
                      for plan in ctx.plans]
            pairs = [(v, c) for v, c in zip(values, cotangents) if v.requires_grad]
            grads = torch.autograd.grad([v for v, _ in pairs], groups, [c for _, c in pairs],
                                        create_graph=True, allow_unused=True)
            return unused + tuple(grads)
        return unused + (_sweep_waves(ctx, cotangents) if ctx.lanes is None
                         else _sweep(ctx, cotangents))


def _sweep(ctx, cotangents: tuple) -> tuple[torch.Tensor, ...]:
    """Each kind's gradient, ``(batch, n_gates, ...)``, for a call being recorded: every
    plan's steps run backward, each on one of the lanes' streams, each gate copy's
    gradient written to its slot, and each gate's slots summed. An unrecorded call's
    sweep is ``_sweep_waves``."""
    lanes, rows = ctx.lanes, ctx.rows
    # A gate's copies fill the first of its slots, and the rest stay zero.
    buffers = [group.new_zeros(len(kind.gates) * kind.depth, rows, *group.shape[2:])
               for kind, group in zip(ctx.kinds, ctx.saved_tensors)]
    where = {}
    for kind, buffer in zip(ctx.kinds, buffers):
        slots = buffer.unbind(0)
        where.update((copy, slots[slot]) for copy, slot in kind.slots.items())
    # A real value is the result's real part, so the result's cotangent is the value's,
    # made complex here, before the lanes fork, since they start from this point. An
    # amplitude is the result itself, and its cotangent is complex already: autograd's,
    # which is what each step's backward -- the other operand conjugated -- expects.
    starts = [cotangent.to(ctx.cdtype) for cotangent in cotangents]
    lanes.fork()
    for t, (plan, tensors, start) in enumerate(zip(ctx.plans, ctx.kept, starts)):
        cot = {plan.result: start}
        makers: dict = {}
        for out, a, b, (legs_a, legs_b, legs_out) in reversed(plan.steps):
            g = cot.pop(out)
            for i, j, legs_i, legs_j in ((a, b, legs_a, legs_b), (b, a, legs_b, legs_a)):
                source = plan.sources[i] if i < len(plan.sources) else None
                if _BATCH not in legs_i or (source is not None and source[0] != "gate"):
                    continue  # it holds no angle: no row at all, or a projector's
                # d(i) is g times the other conjugated; a bra copy's gate takes conj(d(i)).
                x, y = ((g.conj(), tensors[j]) if source is not None and source[2]
                        else (g, tensors[j].conj()))
                legs, into = (legs_out, legs_j, legs_i), where.get((t, i))
                made = lanes.run(makers, i, (out,), x, y, legs, rows, into)
                if into is None:
                    cot[i] = made
    lanes.join()
    return tuple(buffer.view(len(kind.gates), kind.depth, *group.shape[:1], *group.shape[2:])
                 .sum(1).transpose(0, 1)
                 for kind, group, buffer in zip(ctx.kinds, ctx.saved_tensors, buffers))


def _sweep_waves(ctx, cotangents: tuple) -> tuple[torch.Tensor, ...]:
    """``_sweep`` for an unrecorded call: each level of the plans' backward steps --
    every contraction that reads a cotangent the level holds -- one wave."""
    rows = ctx.rows
    buffers = [group.new_zeros(len(kind.gates) * kind.depth, rows, *group.shape[2:])
               for kind, group in zip(ctx.kinds, ctx.saved_tensors)]
    where = {}
    for kind, buffer in zip(ctx.kinds, buffers):
        slots = buffer.unbind(0)
        where.update((copy, slots[slot]) for copy, slot in kind.slots.items())
    # As in ``_sweep``: a real value's cotangent made complex, an amplitude's complex already.
    cots = [{plan.result: cotangent.to(ctx.cdtype)}
            for plan, cotangent in zip(ctx.plans, cotangents)]
    for jobs, wave in ctx.network._schedule(ctx.plans).backward:
        xs, ys, intos = [], [], []
        for t, out, i, j, bra in jobs:
            # d(i) is g times the other conjugated; a bra copy's gate takes conj(d(i)).
            g, other = cots[t][out], ctx.kept[t][j]
            xs.append(g.conj() if bra else g)
            ys.append(other if bra else other.conj())
            intos.append(where.get((t, i)))
        for (t, _, i, _, _), made, into in zip(jobs, wave.run(xs, ys, rows, intos), intos):
            if into is None:
                cots[t][i] = made
        for t, out, *_ in jobs:
            cots[t].pop(out, None)
    return tuple(buffer.view(len(kind.gates), kind.depth, *group.shape[:1], *group.shape[2:])
                 .sum(1).transpose(0, 1)
                 for kind, group, buffer in zip(ctx.kinds, ctx.saved_tensors, buffers))


class _Pair(torch.autograd.Function):
    """One pairwise contraction, differentiable in both tensors -- the step-by-step path
    a second derivative takes: each tensor's gradient is the same kernel, the result's
    cotangent contracted with the other tensor conjugated."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, legs: tuple, rows: int) -> torch.Tensor:
        ctx.save_for_backward(x, y)
        ctx.legs, ctx.rows = legs, rows
        return _kernel(x, y, legs, rows)

    @staticmethod
    def backward(ctx, cotangent: torch.Tensor):
        x, y = ctx.saved_tensors
        _require_no_tangent(cotangent)
        legs_x, legs_y, legs_out = ctx.legs
        dx = dy = None
        if ctx.needs_input_grad[0]:
            dx = _pair(cotangent, y.conj(), (legs_out, legs_y, legs_x), ctx.rows)
        if ctx.needs_input_grad[1]:
            dy = _pair(cotangent, x.conj(), (legs_out, legs_x, legs_y), ctx.rows)
        return dx, dy, None, None


def _pair(x: torch.Tensor, y: torch.Tensor, legs: tuple, rows: int) -> torch.Tensor:
    """``x`` and ``y``, whose legs are ``legs[0]`` and ``legs[1]``, contracted into
    ``legs[2]``: one kernel, through autograd only where a gradient is wanted."""
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
        return _Pair.apply(x, y, legs, rows)
    return _kernel(x, y, legs, rows)


def _kernel(x: torch.Tensor, y: torch.Tensor, legs: tuple, rows: int,
            into: torch.Tensor | None = None,
            home: torch.cuda.Stream | None = None) -> torch.Tensor:
    """One contraction, into ``into`` where it is given, else into memory held on
    ``home`` where that is given."""
    out_x, out_y, sum_x, sum_y, row_x, row_y, bits, batched = _modes(*legs)
    rows = rows if batched else 1
    if into is None and home is not None:
        # Held on the stream the lanes forked from, whichever lane computes it: the
        # allocator keeps a segment per stream, and one stream needs only its own.
        with torch.cuda.stream(home):
            into = torch.empty(rows << bits, dtype=x.dtype, device=x.device)
    out = cute_contract_pair(x, y, rows, out_x, out_y, sum_x, sum_y, row_x, row_y, into)
    return out.view(rows, *(2,) * bits) if batched else out.view((2,) * bits)


@contextlib.contextmanager
def _kept():
    """The mode whatever a network keeps across calls is made in: ordinary tensors with
    no history, whatever mode the call that makes them runs in. A later call may save one
    for autograd, which cannot save an inference tensor, or write one outside
    ``torch.inference_mode``, where an inference tensor cannot be written; and
    ``inference_mode(False)`` alone would turn grad mode back on."""
    with torch.inference_mode(False), torch.no_grad():
        yield


def _views(kinds: list[_Kind], groups) -> dict[int, torch.Tensor]:
    """``{gate index: its tensor}``, each a view of its kind's group."""
    made: dict = {}
    for kind, group in zip(kinds, groups):
        made.update(zip(kind.gates, group.unbind(1)))
    return made


@functools.cache
def _modes(legs_x: tuple, legs_y: tuple, legs_out: tuple) -> tuple:
    """The kernel's view of one contraction: each of the result's legs, its last first,
    as its dimension in ``x`` and in ``y``; each summed leg's; the batch's -- -1 wherever
    a tensor lacks the leg -- and the result's qubit legs, and whether it holds the batch.
    """
    if _BATCH not in legs_out and (_BATCH in legs_x or _BATCH in legs_y):
        raise RuntimeError(
            f"cuqml-tensornet: a contraction of legs {legs_x} and {legs_y} into "
            f"{legs_out} would sum over the batch, which no step of a plan does.")
    out = [leg for leg in reversed(legs_out) if leg != _BATCH]
    summed = [leg for leg in dict.fromkeys(legs_x + legs_y) if leg not in legs_out]

    def dims(legs: tuple, which: list) -> list[int]:
        return [legs.index(leg) if leg in legs else -1 for leg in which]

    return (dims(legs_x, out), dims(legs_y, out), dims(legs_x, summed), dims(legs_y, summed),
            legs_x.index(_BATCH) if _BATCH in legs_x else -1,
            legs_y.index(_BATCH) if _BATCH in legs_y else -1, len(out), _BATCH in legs_out)


def _term_key(term) -> tuple[tuple[int, str], ...]:
    """A Pauli string as the sorted ``(qubit, basis)`` pairs its network is planned from."""
    return tuple(sorted((qubit, basis) for basis, qubit in term.ops))


def _controlled(gate: Gate, base: torch.Tensor) -> torch.Tensor:
    """``base`` under ``gate``'s controls, with one size-2 leg per index the gate touches.

    Legs in order: whatever leads ``base`` -- the batch, and a kind's gates, for gates
    built per row; each control; then the targets once if the gate is diagonal on them,
    else their outputs and then their inputs, the last target first, as ``base``'s own
    index bits run.
    """
    lead = base.shape[:-1] if gate.diagonal else base.shape[:-2]
    k = len(gate.targets)
    if gate.controls:
        identity = (torch.ones(2, dtype=base.dtype, device=base.device) if gate.diagonal
                    else torch.eye(1 << k, dtype=base.dtype, device=base.device))
        others = identity.expand(*lead, (1 << len(gate.controls)) - 1, *identity.shape)
        base = torch.cat([others, base.unsqueeze(len(lead))], dim=len(lead))
    legs = len(gate.controls) + (k if gate.diagonal else 2 * k)
    return base.reshape(*lead, *(2,) * legs)


def _plan(gates: list[Gate], term: tuple[tuple[int, str], ...]) -> _Plan:
    """The network of one term and its contraction order.

    ``term`` is ``((qubit, factor), ...)``: a Pauli ``X``, ``Y`` or ``Z``; ``1``, the
    projector ``|1><1|``; or ``P``, a per-row projector handed in at run time.
    """
    live = {qubit for qubit, _ in term}
    cone = []
    for index in range(len(gates) - 1, -1, -1):
        if live.intersection(gates[index].qubits):
            cone.append(index)
            live.update(gates[index].qubits)
    cone.reverse()

    label = itertools.count(_BATCH + 1)
    sources, legs, wire = _ket(gates, cone, sorted(live), label)
    ket = len(sources)

    # The bra side is the ket side conjugated, with every index renamed but the batch and
    # the qubits' last ones -- which the bra shares with the ket wherever the term is the
    # identity or Z, and meets through X or Y where it is one of those.
    bra = {_BATCH: _BATCH}
    bra.update((wire[qubit], wire[qubit]) for qubit in live)
    for qubit, basis in term:
        if basis == "P":
            # A per-row projector, handed in at run time: diagonal, and carrying the batch.
            sources.append(("projector", qubit))
            legs.append((_BATCH, wire[qubit]))
        elif basis in ("Z", "1"):
            sources.append(("pauli", basis))
            legs.append((wire[qubit],))
        else:
            bra[wire[qubit]] = next(label)
            sources.append(("pauli", basis))
            legs.append((bra[wire[qubit]], wire[qubit]))
    for source, held in zip(sources[:ket], legs[:ket]):
        for leg in held:
            if leg not in bra:
                bra[leg] = next(label)
        sources.append(source if source[0] == "zero" else ("gate", source[1], True))
        legs.append(tuple(bra[leg] for leg in held))
    return _ordered(sources, legs)


def _amplitude_plan(gates: list[Gate], n_qubits: int) -> _Plan:
    """The network of ``<x| U |0>`` and its contraction order: every gate once -- nothing
    meets its adjoint, so there is no light cone and no bra -- and on each qubit's last
    index a per-row projector, ``<x_q|`` for the basis state the row asks for, handed in
    at run time. Its value is the complex result itself."""
    label = itertools.count(_BATCH + 1)
    sources, legs, wire = _ket(gates, range(len(gates)), range(n_qubits), label)
    for qubit in range(n_qubits):
        sources.append(("projector", qubit))
        legs.append((_BATCH, wire[qubit]))
    return _ordered(sources, legs, real=False)


def _ket(gates: list[Gate], cone, qubits, label) -> tuple[list[tuple],
                                                          list[tuple[int, ...]], dict]:
    """``U |0>`` on ``qubits``: a zero state on each, then the gates of ``cone`` in order,
    as sources and their legs -- and the index each qubit ends on."""
    sources: list[tuple] = []
    legs: list[tuple[int, ...]] = []
    wire = {}
    for qubit in qubits:
        wire[qubit] = next(label)
        sources.append(("zero",))
        legs.append((wire[qubit],))
    for index in cone:
        gate = gates[index]
        held = [_BATCH] if gate.kind is not None else []
        held += [wire[c] for c in gate.controls]
        if gate.diagonal:
            held += [wire[t] for t in gate.targets]
        else:
            inputs = [wire[t] for t in reversed(gate.targets)]
            for t in gate.targets:
                wire[t] = next(label)
            held += [wire[t] for t in reversed(gate.targets)] + inputs
        sources.append(("gate", index, False))
        legs.append(tuple(held))
    return sources, legs, wire


def _ordered(sources: list[tuple], legs: list[tuple[int, ...]], real: bool = True) -> _Plan:
    """The network ``sources`` and ``legs`` make, and the order it contracts in."""
    # The batch reaches the result through every step that holds a row, and through no
    # other: those are the steps a call has to run.
    output = frozenset({_BATCH}) if any(_BATCH in held for held in legs) else frozenset()
    rows = tuple(index for index, held in enumerate(legs) if _BATCH in held)
    fixed, steps, elements = [], [], [0, 0]
    for a, b, result in _order(legs, output):
        out = tuple(sorted(result))
        (steps if _BATCH in out else fixed).append((len(legs), a, b, (legs[a], legs[b], out)))
        elements[_BATCH in out] += 1 << sum(leg != _BATCH for leg in out)
        legs.append(out)
    return _Plan(sources, rows, fixed, steps, len(legs) - 1, tuple(elements), real=real)


def _order(legs: list[tuple[int, ...]],
           output: frozenset) -> list[tuple[int, int, frozenset]]:
    """A pairwise contraction order, greedy on size: ``(a, b, result legs)`` per step.

    Each step contracts the pair sharing an index whose result shrinks the network most,
    ``size(result) - size(a) - size(b)``, the smaller result breaking ties. A pair's cost
    cannot change while both are alive -- whether an index survives depends only on
    whether a third tensor holds it -- so stale entries need only be skipped. Tensors
    sharing nothing but the batch, independent factors of each row's value, are joined
    last, smallest first.
    """
    def size(held) -> int:
        return math.prod(_PLAN_BATCH if leg == _BATCH else 2 for leg in held)

    alive = {i: frozenset(held) for i, held in enumerate(legs)}
    holders: dict[int, set[int]] = defaultdict(set)
    for i, held in alive.items():
        for leg in held:
            holders[leg].add(i)

    def result(a: int, b: int) -> frozenset:
        return frozenset(leg for leg in alive[a] | alive[b]
                         if leg in output or holders[leg] - {a, b})

    heap: list[tuple[int, int, int, int]] = []

    def push(a: int, b: int) -> None:
        r = result(a, b)
        heapq.heappush(heap, (size(r) - size(alive[a]) - size(alive[b]), size(r), a, b))

    pairs = {(a, b) for leg, held in holders.items() if leg not in output
             for a, b in itertools.combinations(sorted(held), 2)}
    for a, b in pairs:
        push(a, b)

    steps = []
    made = len(legs)
    while len(alive) > 1:
        while heap and not (heap[0][2] in alive and heap[0][3] in alive):
            heapq.heappop(heap)
        if heap:
            _, _, a, b = heapq.heappop(heap)
        else:
            a, b = sorted(alive, key=lambda i: (size(alive[i]), i))[:2]
        r = result(a, b)
        for i in (a, b):
            for leg in alive.pop(i):
                holders[leg].discard(i)
        alive[made] = r
        for leg in r:
            holders[leg].add(made)
        for neighbour in {h for leg in r if leg not in output for h in holders[leg]} - {made}:
            push(neighbour, made)
        steps.append((a, b, r))
        made += 1
    return steps
