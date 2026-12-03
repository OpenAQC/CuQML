"""torch interop: expectations, state vectors, measurement outcomes and an ``nn.Module``.

CUDA-Q's kernel API has no batch axis and its ``observe`` returns a plain scalar with no
autograd edge, so this module supplies the two things a QML model needs and CUDA-Q does
not: a batch dimension over data samples, and gradients that flow into a torch tensor.
``TorchLayer`` is those two composed into the shape ``torch.nn.Sequential`` takes.
``sample_batch`` takes the batch axis alone -- an outcome is discrete, so there is no
gradient for it to carry.

Everything about the circuit still comes from CUDA-Q. A kernel hands the bridge concrete
angles, never symbols, so the parameterised circuit is recovered by **capture**: the
bridge records the op stream instead of simulating it, which costs the kernel front-end
and nothing else — no state allocation, no kernel launches, no GPU work. Capturing with
two probe vectors both establishes which kernel argument feeds each gate and verifies it:
where the kernel computes no angle, one tracking ``probe[i]`` under two independent probes
*is* ``probe[i]``. The result is kept per kernel, so repeated calls skip capture entirely.

What a kernel reads from the Python around it -- a number, a list, a kernel it calls --
is no argument of the call, but CUDA-Q makes one of it and binds it afresh at every call.
A kept program is therefore the kernel at the values bound when it was captured, and is
found again by them (``_bound``): a call that binds others captures the kernel anew.

A kernel's arguments are passed the way ``cudaq.observe`` takes them, ``*args`` in the
kernel's own order: any number of ``list[float]`` and ``float`` arguments, and of fixed
ones. The first are laid side by side into one ``(batch, n)`` block at the boundary, and
capture splits its probe the same way, so nothing past the boundary knows there was more
than one. An argument with no batch axis is shared by every row and broadcast in torch,
which is how weights sit beside per-sample data without the caller copying them. A fixed
argument -- an ``int``, a ``bool``, a ``list[int]``, a ``cudaq.pauli_word``, the types
``_FIXED`` names -- is one plain value for every row, as CUDA-Q's own conversion makes
it: it takes no column and no gradient, capture is handed it where the kernel takes it,
and a program is kept and found by it as by what the kernel captured.

Capture tells a bare angle (``ry(theta[i], q)``) or a constant from anything else, but
cannot see *how* anything else was computed. ``rz(2 * gamma, q)`` or ``ry(sin(w) * x, q)``
is therefore read out of the kernel's own IR instead (``_ir``) and run in torch over the
whole batch -- and only for kernels that have such angles, so a kernel of bare ones never
leaves the gather it always used. The lifted angles are checked against the ones capture
saw before they are trusted; arithmetic that cannot be lifted or does not reproduce the
kernel raises naming the gate, rather than silently differentiating the wrong thing.
CUDA-Q does not always hand a simulator the gates a kernel writes -- rotations that meet
arrive as one, an exp_pauli as the rotations it is made of -- so where the two differ the
written angles are first lined up with the delivered ones (``_paired``). Where every angle
reads as an argument or a constant nothing is lined up, and a kernel is refused where on
the line of an argument's rotation CUDA-Q handed over fewer rotations than are written
there, beside what it can sum into it to nothing, or as many, not each the one written
there (``_require_no_hidden_sum``): read as the argument, such a sum is right at the
probes only.
The IR of a kernel that calls another does not hold the called kernel's gates, so there
one angle more is told by capture: an argument that ``cudaq.adjoint`` negated, where the
IR says no angle anywhere is arithmetic on an argument (``_negated``), held the same way.
Two probes leave some of this a coincidence wide, so a kernel is captured at a third
where it computes no angle and one held still, or one is read as an argument negated;
and, under ``explicit_measurements``, again without the flag where its IR is read -- at
both probes where an angle is lifted, at the first where rotations are only counted --
which runs to the kernel's end as capture then does not.

Capture runs a kernel as ``cudaq.sample`` does, which defers a measurement and hands the
simulator none. ``get_state_batch`` of a kernel that measures builds it a second time, at
probes of its own, and captures it at each of them as ``cudaq.get_state`` runs it as well:
each measurement then arrives where it stands, and the program kept for that call is cut
there, to be collapsed row by row. CUDA-Q's check of whether a kernel measures reads the
kernel it is handed alone, so the kernels that one calls are read from their own IR, and
where one holds a measurement the kernel is captured so at its two probes, by the first
call that reads whether it measures (``_ask``): it measures where a measurement is
recorded, and one that never runs is none. ``sample_batch``, which defers every
measurement as ``cudaq.sample`` does, never asks.

Two probes are two points, though, and a batch is not. A kernel that branches on an
argument, bounds a loop by one, picks a qubit with one or rounds one into an angle hands
both probes the same circuit whenever they fall on the same side of it. So what follows
the arguments' *values* is read from the IR too, before capture (``_ir.dependence``): a
circuit that would differ from row to row is refused naming what in it does, and an angle
the IR computes is lifted from the IR whether or not the probes saw it move.
"""

from __future__ import annotations

import bisect
import itertools
import marshal
import math
import operator
import random
import reprlib
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from numbers import Number

import torch

from cuqml import _bridge, _ir
from cuqml.core import memory
from cuqml.core.autograd import (PauliString, ShiftFunction, StateFunction, execute,
                                  require_diff_method)
from cuqml.core.compiler import CompiledCircuit
from cuqml.core.gates import shift_terms
from cuqml.core.network import Network
from cuqml.core import sampling, state

#: Probe values are drawn once, at import, from a fixed seed: arbitrary enough that no
#: ansatz produces one by arithmetic, stable enough that a failure reproduces.
_RNG = random.Random(0x51A5)


# ---------------------------------------------------------------------- target --

#: The targets this surface runs on, and the simulation method each one selects.
_METHODS = {"cuqml": "sv", "cuqml-tensornet": "tn"}


def _noise_held() -> bool:
    """Whether CUDA-Q holds a noise model: its C++ ``get_platform().get_noise()``, asked
    by one function of the kernels' extension and compared there with null.

    Asked of the library, not through ``cudaq_runtime.get_noise``, which hands the
    pointer back inside an object that owns it. While CUDA-Q points at the caller's own
    model that object is the model. But CUDA-Q keeps the pointer and not the model, and
    a ``cudaq.observe`` or ``cudaq.run`` that raises under ``noise_model=``, as each does
    on these targets, leaves it pointing at a model that may be gone already. Wrapped,
    that address frees the model a second time when the object is released, which ends
    the process; and an object never released stays in the binding's table of instances
    until a new model is made at the same address, which ends it then. An address that
    is only compared owns nothing.

    It is asked first in every batched call, where a call path runs cold and two foreign
    calls through ctypes cost several times what the compiled function does. So that
    nothing stands between a call and that function, not even a cached lookup of it, the
    first call binds it over this name.
    """
    global _noise_held
    from cuqml.cute import ops

    _bridge._require_backend_available()
    _noise_held = ops._get_ext().noise_held
    return _noise_held()


def _target(what: str) -> tuple[str, torch.dtype]:
    """The active target's method and state dtype, once it is confirmed to be cuqml's
    and to have no noise model set.

    Both are the target's own, read back from CUDA-Q rather than assumed: the method is
    which target -- ``"cuqml"`` for the state vector, ``"cuqml-tensornet"`` for the
    tensor network -- and the precision its option, fp32 by default or ``option="fp64"``.
    Running this surface against another simulator would capture a gate queue nothing on
    this side can execute, so that is refused here, naming what is active.

    So is a noise model, for the call ``what``. Neither target has noise-channel kernels,
    and the plugin says so wherever a kernel runs through CUDA-Q -- which a batched call
    does only to capture it. A program already captured never runs through CUDA-Q again,
    so under a model it would hand back the noiseless result with nothing said; CUDA-Q
    is asked on every call instead whether it holds one.

    What counts is the model CUDA-Q holds, however it came to. ``cudaq.set_noise`` sets
    one; so does a ``cudaq.observe`` or ``cudaq.run`` handed ``noise_model=`` that raises,
    as each does on these targets, since CUDA-Q 0.16 unsets it only on the way out of a
    call that returned.
    """
    import cudaq

    target = cudaq.get_target()
    method = _METHODS.get(target.name)
    if method is None:
        raise RuntimeError(
            f"cuqml's torch surface runs on the cuqml and cuqml-tensornet targets, but "
            f"the active target is {target.name!r} ({target.simulator!r}). Call "
            f'cudaq.set_target("cuqml").'
        )
    if _noise_held():
        raise RuntimeError(
            f"{what}: a noise model is active -- set with cudaq.set_noise, or left set by "
            f"a cudaq.observe or cudaq.run that was handed noise_model= and raised -- and "
            f"cuqml ships no noise-channel kernels for either of its targets, so this "
            f"would return the noiseless result under it. Call cudaq.unset_noise() for "
            f"that result, or use a CUDA-Q target built for noise, such as "
            f"'density-matrix-cpu', or the 'nvidia' target's trajectory noise."
        )
    dtype = (torch.float64 if target.get_precision() == cudaq.SimulationPrecision.fp64
             else torch.float32)
    return method, dtype


def _option(dtype: torch.dtype) -> str:
    """The cuqml target option whose state is ``dtype``."""
    return "fp64" if dtype is torch.float64 else "fp32"


def _active() -> str:
    """The active target's name, for a refusal that tells the caller what to select: the
    precision is chosen on whichever of cuqml's targets is active."""
    import cudaq

    return cudaq.get_target().name


def _require_target_dtype(params: torch.Tensor, dtype: torch.dtype, what: str) -> None:
    """Refuse arguments at another precision than the target runs at, naming both.

    Running them anyway would mean computing at one precision under another's name: a
    float64 tensor narrowed to an fp32 state, or float32 widened into an fp64 one that
    then reports digits it was never given.
    """
    if params.dtype is not dtype:
        raise TypeError(
            f"{what}: the active target runs at {_option(dtype)}, so it takes {dtype} "
            f"arguments; got {params.dtype}. Cast at the boundary, or select the precision "
            f'you want with cudaq.set_target("{_active()}", option="fp32" or "fp64").'
        )


def _require_cuda(params: torch.Tensor, dtype: torch.dtype, what: str) -> None:
    """Refuse arguments that are not on the GPU, naming the device they are on.

    Both engines run there, and a CPU tensor reached them as an internal failure with no
    cause in it. It is not moved across on the caller's behalf, for the reason a dtype is
    not cast: that is a copy on every call, and a result on a device nobody named.
    """
    if not params.is_cuda:
        raise ValueError(
            f"{what}: the engine runs on the GPU, so it takes CUDA tensors, {dtype} at "
            f"this target's precision; got a {params.device.type} tensor. Move it with "
            f'.cuda(), or create it with device="cuda".'
        )


# --------------------------------------------------------------------- capture --

@dataclass
class _Program:
    """A CUDA-Q kernel resolved into circuits for one method's engine, and its parameter map.

    ``segments`` is normally one circuit: compiled for the state vector, a ``Network`` for
    the tensor network. It is more than one where the kernel collapses a qubit part-way
    through -- a ``reset``, or in the program ``get_state_batch`` keeps for a kernel that
    measures, a measurement -- because a collapse is neither linear nor unitary and so
    cannot be compiled into the circuit around it. Each entry in ``collapses`` sits
    between consecutive segments, and ``slot_spans`` says which span of the global
    parameter slots feeds each segment.
    """

    segments: list  # CompiledCircuit on the state vector, Network on the tensor network
    collapses: list[tuple[str, int]]   # ("reset" | "measure", qubit), between segments
    slot_spans: list[tuple[int, int]]  # [lo, hi) of the global slots each segment reads
    # The qubits cudaq.sample reports, in CUDA-Q's order: those its last draw held, which
    # are every qubit where no measurement is pending at the kernel's end.
    measured: list[int]
    measurement: str | None            # CUDA-Q's refusal when the kernel measures
    shift_rules: list[int]             # (n_slots,) shifted evaluations each slot needs
    n_qubits: int
    gather: torch.Tensor              # (n_slots,) which user parameter feeds each slot
    const_mask: torch.Tensor | None   # (n_slots,) True where the angle is a constant
    const_vals: torch.Tensor | None   # (n_slots,) those constants
    # (n_slots,) the global phase the builders dropped, as coefficients on the slot
    # angles; see `_bridge._GLOBAL_PHASE_FIX`. None when no builder drops one.
    phase_coeffs: torch.Tensor | None
    # Slots whose angle is arithmetic on the arguments rather than one of them: a torch
    # function of the argument block whose values `gather` reads as columns past the
    # arguments' own, and the argument columns that arithmetic reads. None when every
    # angle is bare.
    lifted: object = None
    lifted_columns: frozenset = frozenset()
    method: str = "sv"
    # What CUDA-Q bound to the kernel's fixed arguments and to the variables it captured
    # from Python at the call this was captured in, as `_bound` gives it: () where the
    # kernel has neither, and None where one of them has no value to be found by.
    bound: tuple | None = ()
    # Whether cudaq.get_state may collapse the kernel: CUDA-Q's check says it measures, as
    # it is written -- a branch that a captured value or a fixed argument switches off is
    # read with the rest; a kernel it calls measures, where capture, run as cudaq.get_state
    # runs it, records the measurement; or capture drew before its end, which only a
    # measurement makes CUDA-Q do. `get_state_batch` runs such a kernel through the program
    # kept for it beside this one, cut where it measures at the values of its fixed
    # arguments and of what it captured: one a branch switches off is cut nowhere.
    measures: bool = False
    # Where CUDA-Q's check, asked of this kernel alone, says it does not measure and capture
    # records a measurement all the same: the kernels by which it reaches each one whose
    # own IR measures, that one last. () otherwise.
    called_measures: tuple = ()
    # Where a kernel it calls holds a measurement and capture has not yet said whether one
    # runs: the probes it is to run the kernel at, as cudaq.get_state does, for the first
    # call that reads the two fields above (`_ask`). Until then `called_measures` holds
    # every such kernel, and `measures` what CUDA-Q's check and the draws say alone. None
    # once asked, and where there is nothing to ask.
    unasked: list | None = None

    @property
    def compiled(self) -> CompiledCircuit | Network:
        """The single circuit, for the paths that cannot express a collapse."""
        if len(self.segments) != 1:
            raise AssertionError("a segmented program has no single circuit")
        return self.segments[0]


_PROGRAMS: dict[tuple, _Program] = {}

#: Programs displaced from `_PROGRAMS` when their kernel's fixed arguments, or what it
#: captured from Python, were bound anew, by kernel and by the values bound: a call that
#: binds those again finds its program here instead of capturing the kernel anew.
#: Bounded, because a sweep over such a value displaces one at every step, and each holds
#: its circuit -- measured, over 64 depths of a 12-qubit circuit, at a mean of 1 MB of
#: host memory on the state vector and of 5 MB, with 2 MB on the GPU, on the tensor
#: network. `_PROGRAMS` keeps the one a kernel last ran, and so grows by kernel alone.
_DISPLACED_KEPT = 32
_DISPLACED: dict[tuple, _Program] = {}


def _capture(kernel, probe: list[float], kinds: tuple[str, ...],
             widths: tuple[int, ...], explicit: bool = False, fixed=None, *,
             state: bool = False) -> dict:
    """Run ``kernel`` for its gate queue alone, with no simulation behind it.

    ``probe`` is one flat vector, cut back into the kernel's own arguments in order -- a
    slice for each ``list[float]``, a number for each ``float`` -- so a probe value's
    position in it is the column that argument occupies in the block ``_flatten`` builds.
    A fixed argument takes its value from ``fixed``, by position, and no probe value.

    ``explicit`` is ``cudaq.sample``'s ``explicit_measurements``, under which CUDA-Q hands
    the measured qubits over in the order the kernel's ``mz`` calls ran rather than sorted.

    ``state`` runs the kernel as ``cudaq.get_state`` does instead, which hands the
    simulator each measurement where it stands: it is recorded as ``("measure", qubit)``,
    the kernel is handed 0 for it, and the state CUDA-Q returns, of nothing, is dropped.
    """
    import cudaq

    args, at = [], 0
    for i, (kind, width) in enumerate(zip(kinds, widths)):
        args.append(fixed[i] if kind == "fixed" else
                    probe[at:at + width] if kind == "list" else probe[at])
        at += width
    _bridge.capture_begin()
    try:
        if state:
            cudaq.get_state(kernel, *args)
        else:
            cudaq.sample(kernel, *args, shots_count=1, explicit_measurements=explicit)
    finally:
        captured = _bridge.capture_end()
    return captured


def _structure(ops: list) -> list:
    """The part of an op stream that must not depend on the parameter values.

    Collapses are included, not just gates: a kernel that resets a qubit only for some
    parameter values has no single program either, and the check that already refuses a
    parameter-dependent gate queue should refuse that too.
    """
    out: list = []
    for kind, payload in ops:
        if kind == "gates":
            out.append(("gates", _bridge.structure(payload)))
        else:
            out.append((kind, payload))
    return out


def _segments(ops: list) -> tuple[list[list], list[tuple[str, int]]]:
    """Split an op stream into gate runs and the collapses between them.

    Always returns one more gate run than collapses, so ``segments[k]`` runs, then
    ``collapses[k]`` is applied, then ``segments[k + 1]`` runs. Runs may be empty --
    two collapses in a row, or one before any gate or after the last.
    """
    runs: list[list] = [[]]
    collapses: list[tuple[str, int]] = []
    for kind, payload in ops:
        if kind == "gates":
            runs[-1].extend(payload)
        else:
            collapses.append((kind, payload))
            runs.append([])
    return runs, collapses


def _handed(capture: dict) -> list[float]:
    """Every angle CUDA-Q handed the simulator in one capture, in the order it did."""
    return [angle for kind, payload in capture["ops"] if kind == "gates"
            for gate in payload for angle in gate[3]]


def _probes(n_params: int, dtype: torch.dtype, first=None) -> list[list[float]]:
    """Two probe vectors, as the bridge will hand their values back: both drawn here, or
    ``first``, one drawn already, and a second beside it.

    Angles arrive at the simulator's own precision, so the probes are quantised to it
    up front and the map is then an exact lookup rather than a tolerance. Redrawn until
    every ``(probe0[i], probe1[i])`` pair is distinct, which is what makes the match
    unambiguous, and moves between the probes: an argument that held still there would
    pass, negated, for a constant.
    """
    def drawn() -> list[float]:
        return [float(v) for v in torch.tensor(
            [_RNG.uniform(0.1, 3.0) for _ in range(n_params)], dtype=dtype)]

    for _ in range(8):
        probes = [first or drawn(), drawn()]
        if len({pair for pair in zip(*probes) if pair[0] != pair[1]}) == n_params:
            return probes
    raise RuntimeError(
        f"cuqml: could not draw {n_params} probe values distinct at "
        f"{dtype}; the parameter vector is too wide for this precision."
    )


def _parameter_map(angles: list[list[float]], probes: list[list[float]]):
    """Match each angle slot to a kernel argument, to a constant, or to neither.

    ``angles[p][k]`` is the angle at slot ``k`` when the kernel ran on ``probes[p]``.
    A slot tracking argument ``i`` under *both* probes is that argument; a slot that did
    not move is a constant in the kernel; anything else is arithmetic on the arguments,
    which capture cannot see into, so those slots are returned for the IR to explain.

    Where the kernel's IR computes no angle that reading holds short of a coincidence at
    the probes: an angle CUDA-Q made of several -- rotations that meet, handed over as
    one -- that holds still between them, which a third capture is there for, or that
    is another argument's value at both. Where the IR computes one, arithmetic can do
    either wherever the probes fall, and every slot the IR computes is lifted, however
    it was filed here.
    """
    lookup = {pair: i for i, pair in enumerate(zip(*probes))}

    gather: list[int] = []
    consts: list[float | None] = []
    computed: list[int] = []
    for slot, pair in enumerate(zip(*angles)):
        index = lookup.get(pair)
        if index is not None:
            gather.append(index)
            consts.append(None)
        elif pair[0] == pair[1]:
            gather.append(0)
            consts.append(pair[0])
        else:
            # A placeholder column, which `_build` points at the lifted angle.
            gather.append(0)
            consts.append(None)
            computed.append(slot)
    return gather, consts, computed


#: How far a lifted angle may sit from the one the kernel emitted at a probe. Capture
#: sees angles rounded to the state's precision while the lift computes in float64, so
#: an honest translation lands within an fp32 rounding; a wrong one, an index or an
#: operation off, lands an argument-sized distance away.
_LIFT_TOL = 1e-6


def _measuring_calls(captured: list, path: tuple = ()) -> list[tuple[str, ...]]:
    """Each chain of kernels by which a call reaches one whose own IR measures, as it is
    written, that one last: among what a kernel captured from Python, and what those
    captured in turn."""
    chains = []
    for value in captured:
        if hasattr(value, "decorator"):
            here = (*path, value.decorator.name)
            chains += ([here] if _ir.measures(value.decorator)
                       else _measuring_calls(value.resolved, here))
    return chains


def _calling(chains: tuple) -> str:
    """How a kernel reaches the ones that measure, in words: "calls 'a', which calls 'b',
    which measures". Of several, capture says only that a measurement runs, not whose:
    "calls 'a', and 'b', which hold measurements, at least one of which runs"."""
    paths = [", which calls ".join(f"'{name}'" for name in chain) for chain in chains]
    if len(paths) == 1:
        return f"calls {paths[0]}, which measures"
    return (f"calls {', and '.join(paths)}, which hold measurements, at least one of which "
            f"runs")


def _ask(program: _Program, kernel, widths: tuple[int, ...],
         runs: list | None = None) -> None:
    """Say what ``program.unasked`` leaves open, and keep it on the program: whether a
    measurement in a kernel it calls runs. Capture runs the kernel at the program's two
    probes as ``cudaq.get_state`` runs it, at the values of its fixed arguments, which
    ``widths`` carries (``_Widths``), and hands the simulator each measurement that runs,
    and the kernel measures where one is recorded; ``runs`` are those two captures, where
    they are taken already.

    That is two runs of the kernel, so only a call that reads the answer asks, and only the
    first: an expectation, which refuses such a kernel, and ``get_state_batch``, which
    collapses it on the state vector and refuses it on the tensor network. ``sample_batch``
    defers every measurement, as ``cudaq.sample`` does, and never asks."""
    if program.unasked is None:
        return
    if runs is None:
        kinds = _kinds(kernel)
        runs = [_capture(kernel, probe, kinds, widths, False,
                         getattr(widths, "fixed", None), state=True)
                for probe in program.unasked]
    ran = [any(kind == "measure" for kind, _ in run["ops"]) for run in runs]
    if ran[0] != ran[1]:
        raise ValueError(
            f"cuqml: kernel '{kernel.name}' {_calling(program.called_measures)} at one of "
            f"capture's probes and not at the other: whether the kernel measures depends on "
            f"its parameter values, so there is no single circuit to run for every row.")
    program.measures = program.measures or ran[0]
    program.called_measures = program.called_measures if ran[0] else ()
    program.unasked = None


def _negated(kernel, kinds, widths, dtype, probes, angles, computed, fixed) -> list:
    """The slots two probes could not explain, each as an argument negated: for a kernel
    that calls another, whose gates its own IR does not hold for ``_ir.lift`` to read.
    An expression for each of ``computed``, in a list as long as the slots are many.

    Taken only where ``_ir.dependence`` found no angle that is arithmetic on an argument,
    in the kernel or in any it calls. What CUDA-Q hands over is then each argument and
    each constant as it was written, save where a rotation is undone -- by
    ``cudaq.adjoint`` of the kernel that holds it, or written ``.adj`` -- and its angle
    arrives negated; u3's three do, where they stand under ``cudaq.adjoint`` and the
    last two exchanged written ``.adj``, and which argument each is minus is read from
    its values either way. A negation is exact, so such a slot is minus one argument at
    both probes, as a bare one is that argument, and no other argument is the same
    there. A slot that is neither is no negation: two rotations CUDA-Q handed over as
    one, at the sum of their angles, or the rotation it makes of an exp_pauli. It is
    refused, never guessed at -- and such a sum can be a third argument, or minus one,
    at two probes, so the kernel is captured at one more, where every slot has to be
    what the two made of it: that argument, minus it, or the constant.
    """
    negated = {(-a, -b): column for column, (a, b) in enumerate(zip(*probes))}
    exprs: list = [None] * len(angles[0])
    third = _probes(len(probes[0]), dtype, probes[0])[1]
    beside = _handed(_capture(kernel, third, kinds, widths, False, fixed))
    bare = dict(zip(zip(*probes), third))  # an argument's two values -> its third
    computed = frozenset(computed)
    for slot, seen in enumerate(zip(*angles)):
        column = negated.get(seen)
        # What the slot is at the third probe, as two read it: minus an argument for
        # one they could not explain, else an argument, or the constant it held at.
        still = ((None if column is None else -third[column]) if slot in computed
                 else bare.get(seen, seen[0]))
        if len(beside) != len(angles[0]) or beside[slot] != still:
            raise ValueError(
                f"cuqml: kernel '{kernel.name}' calls another kernel, whose gates its "
                f"own IR does not hold, so none of its angles is read from there, and "
                f"at parametric gate {slot} CUDA-Q handed the simulator {seen[0]:.9g} "
                f"and {seen[1]:.9g} at capture's two probes: not an argument, nor one "
                f"negated, as cudaq.adjoint leaves it, at those and at a third, nor a "
                f"constant. It is the angle of two rotations about one axis that CUDA-Q "
                f"hands over as one, or of the rotation it makes of an exp_pauli, and "
                f"neither is followed through a call. Write the gates of the kernels it "
                f"calls into '{kernel.name}' itself, whose own IR is then read for them.")
        if slot in computed:
            exprs[slot] = ("arith.negf", ("col", column))
    return exprs


#: A whole turn of each rotation about one axis, by which it is the identity: CUDA-Q hands
#: over nothing for a constant rotation written at a whole number of them, as below.
_TURN = {"rx": 4.0 * math.pi, "ry": 4.0 * math.pi, "rz": 4.0 * math.pi, "r1": 2.0 * math.pi}

#: How near a whole number of turns a constant rotation CUDA-Q drops may be, measured: it
#: hands over nothing for a literal rx, ry or rz within 1e-12 of a multiple of 4 pi, or r1
#: of 2 pi, and the rotation as it is written past that.
_DROPPED = 1e-12

#: What CUDA-Q hands over for an operation the IR writes on qubits, by its name there,
#: where that is not the operation as written, measured: a gate written .adj under another
#: name; a measurement's basis brought to Z before it draws, which no gate marks; nothing.
_ADJOINT = {"s": "sdg", "t": "tdg"}
_MEASURED = {"mz": (), "mx": ("h",), "my": ("sdg", "h")}
_SILENT = frozenset(("dealloc", "log_output"))
#: The other gates, which arrive as they are written: one on each qubit where one is
#: written on several, save a swap and an operation registered by its matrix, whose
#: qubits are one gate's.
_GATES = frozenset(("h", "x", "y", "z", "s", "t", "u2", "u3", "phased_rx", "swap"))
_CUSTOM = frozenset(("custom_op", "custom_unitary_constant"))

#: What a term of a sum may be computed through at fp64, and what a rounding to single
#: precision may round: IEEE's arithmetic, correctly rounded on the GPU as in the C library
#: CUDA-Q's kernel calls -- in single precision as well, the double's result rounded once
#: more -- and a sign, a magnitude, the larger or the smaller and that rounding, exact
#: either way. Any other function torch computes otherwise than that library: in double
#: precision in the last bit at some rows, in single -- sinf and the like -- at as many as
#: one row in sixteen, measured.
_EXACT = frozenset(("col", "const", "arith.addf", "arith.subf", "arith.mulf",
                    "arith.divf", "math.sqrt", "arith.negf", "math.absf",
                    "arith.maximumf", "arith.minimumf", _ir._SINGLE))


def _dropped(line: list, joined: list, turn: float, starts: list | None = None) -> tuple | None:
    """The first row of constant rotations in ``line`` -- one, or any number that stand
    together (``joined``) -- that CUDA-Q may hand over nothing for: whose sum as it makes
    one, in float64 from the last to the first, is within ``_DROPPED`` of a whole number of
    ``turn``, none included. ``line`` is each rotation's angle, a constant ``("const", v)``;
    the row is returned as ``(first, stop, turns)``, the one that ends first and of those
    the shortest, or None -- of the rows whose first place ``starts`` allows, where given.

    Every row is summed, so a run of constants that stand together is summed for every end
    at once: one step a term, from the last to the first, each a float64 sum of a vector,
    and only the rows that would end before the one found so far are told."""
    import numpy as np

    start = 0
    while start < len(line):
        stop, best = start + 1, None
        if line[start][0] == "const":
            while stop < len(line) and joined[stop] and line[stop][0] == "const":
                stop += 1
            terms = np.array([node[1] for node in line[start:stop]], dtype=np.float64)
            totals = np.zeros(len(terms))  # by the row's last term, its sum from there
            with np.errstate(invalid="ignore", over="ignore"):
                for k in range(len(terms) - 1, -1, -1):
                    totals[k:] = terms[k] + totals[k:]
                    if starts is not None and not starts[start + k]:
                        continue
                    told = totals[k:len(terms) if best is None else best[1] - start - 1]
                    off = np.abs(np.fmod(told, turn))
                    for end in np.nonzero((off <= 2.0 * _DROPPED)
                                          | (turn - off <= 2.0 * _DROPPED))[0]:
                        total = float(told[end])
                        if abs(math.remainder(total, turn)) <= _DROPPED:
                            best = (start + k, start + k + int(end) + 1, round(total / turn))
                            break
        if best is not None:
            return best
        start = stop
    return None


def _inexact(node) -> str | None:
    """The first operation in ``node`` that is not in ``_EXACT``, walked off a list: a sum
    can be as deep as a loop is long."""
    pending = [node]
    while pending:
        node = pending.pop()
        if node[0] not in _EXACT:
            return node[0]
        if node[0] not in ("col", "const"):
            pending.extend(node[1:])
    return None


def _rounds_inexact(exprs: list) -> tuple | None:
    """The first of ``exprs`` that rounds to single precision a value computed through an
    operation not in ``_EXACT``, as its place and that operation; None where none does.
    Walked off a list, each node once, under a rounding or not: the expressions share
    their nodes, and a sum can be as deep as a loop is long."""
    seen: set = set()
    for place, expr in enumerate(exprs):
        pending = [(expr, False)]
        while pending:
            node, rounded = pending.pop()
            if (id(node), rounded) in seen:
                continue
            seen.add((id(node), rounded))
            if rounded and node[0] not in _EXACT:
                return place, node[0]
            if node[0] not in ("col", "const"):
                pending.extend((child, rounded or node[0] == _ir._SINGLE)
                               for child in node[1:])
    return None


def _require_exact_rounding(kernel, exprs: list, applies) -> None:
    """At fp64, refuse ``kernel`` where one of ``exprs`` rounds to single precision a value
    computed through an operation not in ``_EXACT`` (``_rounds_inexact``): asked only where
    the function compiled from them applies a rounding at all, as ``applies`` says."""
    rounds = _rounds_inexact(exprs) if _ir._SINGLE in applies else None
    if rounds is not None:
        raise ValueError(
            f"cuqml: at parametric gate {rounds[0]}, kernel '{kernel.name}' rounds to single "
            f"precision a value computed through {rounds[1]!r}: np.float32 of it, or the "
            f"function run in single precision. The program computes it in torch, which "
            f"computes {rounds[1]!r} otherwise than the C library CUDA-Q's kernel calls -- "
            f"in double precision in the last bit at some rows, in single, as sinf and the "
            f"like, at as many as one row in sixteen, measured -- and the rounding carries "
            f"that into a whole step of single precision, 2**-24 of the angle, past fp64's "
            f"bar. At fp32 the step is inside the bar, and the kernel is answered there. "
            f"Compute the angle in torch and pass it in.")


#: The gates on a qubit that commute with a rotation of one gate there: those about its
#: axis -- for rz and r1 every gate diagonal on it. A control commutes with what is diagonal.
_AXIS = {"rx": frozenset(("x", "rx")), "ry": frozenset(("y", "ry")),
         "rz": frozenset(("z", "s", "t", "sdg", "tdg", "rz", "r1")),
         "r1": frozenset(("z", "s", "t", "sdg", "tdg", "rz", "r1"))}


def _commutes(element, line) -> bool:
    """Whether ``element``, written on a qubit of ``line`` -- a rotation of one gate on one
    qubit under its controls -- commutes with the line's rotations."""
    kind, name, controls, targets, _ = element
    gate, under, (qubit,) = line
    if kind not in ("rot", "op") or name is None:
        return False
    return (all(name in _AXIS[gate] for q in targets if q == qubit)
            and all(name in _AXIS["rz"] for q in targets if q in under)
            and (qubit not in controls or gate in ("rz", "r1")))


def _stretches(elements: list) -> list:
    """Each element's mark: for a rotation, its stretch -- with the rotations of its line
    before it that nothing stands between on the line's qubits, save a measurement -- and
    any other element itself; None for a measurement, which marks no place."""
    last, stretch, marks = {}, {}, []
    for i, (kind, name, controls, targets, _) in enumerate(elements):
        if kind == "measure":
            marks.append(None)
            continue
        mark = ("op", i)
        if kind == "rot":
            line = (name, controls, targets)
            mark = stretch.get(line)
            if mark is None or any(last.get(q) != mark for q in (*controls, *targets)):
                mark = stretch[line] = ("rot", i)
        marks.append(mark)
        for q in (*controls, *targets):
            last[q] = mark
    return marks


def _on_qubits(elements: list, marks: list) -> dict:
    """Each qubit's marks in order: what stands on it, a stretch once."""
    on: dict = {}
    for (_, _, controls, targets, _), mark in zip(elements, marks):
        for q in (() if mark is None else (*controls, *targets)):
            marked = on.setdefault(q, [])
            if not marked or marked[-1] != mark:
                marked.append(mark)
    return on


def _paired(kernel, exprs, ops, probes, streams, built=None, cut=None, double=True) -> list:
    """An expression for each angle CUDA-Q handed over, where those are not the kernel's
    written angles one for one: what is written on each qubit lined up with what is
    handed over there, operation by operation, and a rotation's angle by its values at
    capture's probes.

    ``exprs`` are the written angles and ``ops`` what is written on qubits, as
    ``_ir.lift`` reads them; ``streams`` is what CUDA-Q handed over at each probe, the
    kernel run to its end, and ``double`` whether capture ran at fp64, where it hands
    angles over as CUDA-Q computed them: at fp32 they are rounded to single precision.
    What CUDA-Q does between the two, measured:

    - Rotations of one gate -- rx, ry, rz or r1, under the same controls in the same
      order, on one qubit -- that meet arrive as one, in the later one's place, summed in
      float64 from the last written to the first, unless the later angle is an element
      of a list read at its gate. They meet where nothing is written between them on
      their qubits, and across what commutes with them -- the same gate under other
      controls; a control on the qubit of an rz; for rx a controlled X, or an rx under
      controls, with the qubit as its target -- and across gates that undo each other, two
      h or two x, which it leaves out.
    - A constant rotation that is a whole number of turns of its gate -- 4 pi about X, Y
      or Z, 2 pi of r1, to within 1e-12 -- is dropped where no rotation meets it after
      it, and summed in where one does; so are constants that cancel, and a rotation and
      its adjoint at one angle.
    - An exp_pauli arrives as the gates NVQIR's applyExpPauli makes of it when the kernel
      runs: on each qubit of its word in order, h for an X and a quarter turn about X for
      a Y; a controlled X from each qubit the word acts on to the next; rz at minus twice
      its angle on the last, under its controls; then the controlled X and the basis back,
      in reverse -- nothing for a word of identities. Made at run time, they meet nothing.
    - mx hands over h and my sdg and h, where they draw; s and t written .adj arrive as
      sdg and tdg, a gate written on a register as one on each of its qubits, any other
      gate as it is written.

    A line is one gate's rotations on one qubit under its controls, and a kernel is
    refused by name where one holds what the probes cannot follow, asked of every line
    first: a constant rotation, or a row of any number that stand together, whose sum as
    CUDA-Q makes it is whole turns, none included (``_dropped``); a rotation and its
    adjoint at one angle -- the same expression, the one written ``.adj`` or negated --
    with nothing but rotations of the line between them. Then, on every qubit a rotation
    acts on, or a gate that takes an angle and is no rotation, what is handed over has to
    be what is written there, in order, each operation with its name and its qubits, save
    that a stretch of a line -- rotations with nothing between them on its qubits but
    measurements, which mark no place in what is handed over -- arrives as one or more of
    the line's rotations at that same place. Anything else -- a gate left out, a rotation
    handed over across another gate, a stretch left out -- is refused. A qubit that holds
    neither is not read: its gates are built as CUDA-Q hands them over, and take no angle.

    In a stretch, each delivered angle is a run of the written ones that nothing stands
    between, every one summed in, as CUDA-Q sums them, or one made of an exp_pauli as it
    is. At fp64 a run is the angle where that sum is the angle handed over at both probes,
    float for float, its terms computed as the kernel computes them (``_ir.computed``); at
    fp32 where it is the angle to the bar the angles are lined up by, one part in a
    million. The written rotations have to be cut into such runs one way, in order: two
    ways -- runs that differ by angles that are nothing at both probes, or too small
    beside the angle to show -- the probes cannot tell apart, and none is not followed.
    Stretches of a line with nothing but what commutes with its rotations between them --
    which CUDA-Q may hand a rotation over across -- are cut together: where the probes
    leave a term on either side of what stands between, that is two ways, and where the
    one way crosses it, the kernel is refused as merged across a gate. At fp64 a run of
    two rotations or more is refused where a term is computed through a function other
    than ``_EXACT``'s: torch, where the program computes it, and the C library CUDA-Q's
    kernel calls differ there in the last bit, which the sum's rounding carries on. Before
    any of it, at fp64, a written angle that rounds such a value to single precision is
    refused (``_require_exact_rounding``).

    Under explicit_measurements the circuit ends where CUDA-Q draws: the first ``built``
    delivered angles and the first ``cut`` operations handed over are in it, and the rest
    in none. A line that has none of the first decides nothing of the circuit, and is not
    asked what refuses a kernel whatever is handed over; nor is a qubit read on where all
    that is left to read on it is past the draw -- unless a rotation written there is of
    a line with one before it, which CUDA-Q may have summed it into: then what differs
    refuses the kernel, though it is in no circuit. The angles past the draw are left
    None.
    """
    # One expression is told from another by its column in the block `compile_slots`
    # builds, where each distinct node has one, numbered off a list -- never by a
    # comparison of the two, which walks both on Python's stack. Beside each written angle
    # that is a negation, the column of what it negates.
    negations = [s for s, node in enumerate(exprs) if node[0] == "arith.negf"]
    _, every, _, applies = _ir.compile_slots(exprs + [exprs[s][1] for s in negations],
                                             list(range(len(exprs) + len(negations))))
    if double:
        _require_exact_rounding(kernel, exprs, applies)
    negated = dict(zip(negations, every[len(exprs):]))
    values = list(zip(*(_ir.computed(exprs, probe) for probe in probes)))
    quarter = 0.5 * math.pi

    # What CUDA-Q handed over, each gate and reset as (kind, name, controls, targets, what
    # it carries): a rotation the place of its angle among the delivered ones, another
    # gate those of its angles. A custom operation goes by no name, as written.
    handed, angles = [], []
    for (kind, first), (_, second) in zip(*streams):
        if kind == "reset":
            handed.append(("op", "reset", (), (first,), ()))
        for gate, other in zip(first, second) if kind == "gates" else ():
            name, controls, targets, params, _, custom = gate
            at = tuple(range(len(angles), len(angles) + len(params)))
            angles += zip(params, other[3])
            handed.append(("rot" if name in _ir._ROTATIONS and not custom else "op",
                           None if custom else name, tuple(controls), tuple(targets), at))

    def refuse(what: str, instead: str):
        raise ValueError(
            f"cuqml: in kernel '{kernel.name}', {what} The kernel writes {len(exprs)} "
            f"angles and CUDA-Q handed the simulator {len(angles)}, so the two are lined "
            f"up qubit by qubit, operation by operation, and by their values at capture's "
            f"two probes. {instead}")

    # What the kernel writes, as what CUDA-Q is to hand over for it: a rotation carries
    # its angle, its values at the probes, whether it arrives as it is -- one made of an
    # exp_pauli -- and the written angle it is; another gate its written angles.
    written = []
    for name, adjoint, controls, targets, word, slots in ops:
        if name in _SILENT:
            continue
        if controls is None or targets is None:
            refuse(f"{name!r} is written on a qubit its IR gives no number for -- one "
                   f"picked from a register by something other than a number written "
                   f"there, such as an element of a list argument, or one of a register "
                   f"sized by something other than one, such as the length of a list the "
                   f"kernel captured, or allocated after it -- so what CUDA-Q hands over "
                   f"for it is not told from what it hands over for another qubit.",
                   "Pick the qubit by a number written in the kernel, from a register of a "
                   "size written there.")
        if name in _ir._ROTATIONS:
            written += [("rot", name, controls, (q,), (exprs[s], values[s], False, s))
                        for s in slots for q in targets]
        elif name == "exp_pauli":
            if word is None:
                raise ValueError(
                    f"cuqml: kernel '{kernel.name}' applies exp_pauli by a Pauli word "
                    f"that is neither written in it nor one cudaq.pauli_word it captured "
                    f"from Python or is handed as an argument, beside an angle that has to "
                    f"be read from its IR, and the gates CUDA-Q makes of an exp_pauli are "
                    f"told by its word. Write the word in the kernel, capture it as one "
                    f"cudaq.pauli_word, or pass it as a cudaq.pauli_word argument.")
            (s,) = slots
            basis = [(q, letter) for q, letter in zip(targets, word) if letter in "XY"]
            acts = [q for q, letter in zip(targets, word) if letter != "I"]
            ladder = [("op", "x", (a,), (b,), ()) for a, b in zip(acts, acts[1:])]

            def change(q, letter, sign):
                return (("rot", "rx", (), (q,), (("const", sign * quarter),
                                                 (sign * quarter,) * len(probes), True, s))
                        if letter == "Y" else ("op", "h", (), (q,), ()))
            twice = (("const", -2.0 * exprs[s][1]) if exprs[s][0] == "const"
                     else ("arith.mulf", ("const", -2.0), exprs[s]))
            if acts:
                written += ([change(q, letter, 1.0) for q, letter in basis] + ladder
                            + [("rot", "rz", controls, (acts[-1],),
                                (twice, tuple(-2.0 * v for v in values[s]), True, s))]
                            + ladder[::-1]
                            + [change(q, letter, -1.0) for q, letter in basis[::-1]])
        elif name in _MEASURED:
            for q in targets:
                written += [("op", gate, (), (q,), ()) for gate in _MEASURED[name]]
                written.append(("measure", name, (), (q,), ()))
        elif name == "reset":
            written += [("op", "reset", (), (q,), ()) for q in targets]
        elif name in _CUSTOM:
            written.append(("op", None, controls, targets, slots))
        elif name in _GATES:
            gate = _ADJOINT.get(name, name) if adjoint else name
            written += ([("op", gate, controls, targets, slots)] if name == "swap" else
                        [("op", gate, controls, (q,), slots) for q in targets])
        else:
            refuse(f"the kernel writes {name!r} on qubits {[*controls, *targets]}, and "
                   f"what CUDA-Q hands over for it is not followed.",
                   "Write it with the gates CUDA-Q hands over as they are written.")

    def on(line) -> str:
        gate, controls, (qubit,) = line
        return f"{gate!r} on qubit {qubit}" + f" under controls {list(controls)}" * bool(
            controls)

    # Each line, as what is written for it -- an angle, its values at the probes, whether
    # it arrives as it is, the written angle it is -- in order, and whether each stands
    # together with the one before it: in its stretch, neither arriving as it is, and no
    # measurement between them.
    w_marks, h_marks = _stretches(written), _stretches(handed)
    lines: dict = {}
    joined: dict = {}  # a written rotation's place among `written` -> whether it is
    measured: dict = {}  # a qubit -> the place of the last measurement on it
    previous: dict = {}
    for i, ((kind, name, controls, targets, carried), mark) in enumerate(zip(written,
                                                                           w_marks)):
        if kind == "measure":
            measured[targets[0]] = i
        if kind != "rot":
            continue
        line = (name, controls, targets)
        last = previous.get(line)
        joined[i] = (last is not None and w_marks[last] == mark and not carried[2]
                     and not written[last][4][2]
                     and all(measured.get(q, -1) < last for q in (*controls, *targets)))
        lines.setdefault(line, []).append(i)
        previous[line] = i
    delivered: dict = {}
    for (kind, name, controls, targets, at) in handed:
        if kind == "rot":
            delivered.setdefault((name, controls, targets), []).extend(at)

    # What refuses a kernel whatever CUDA-Q handed over is asked of every line first, so
    # that a refusal names the line that holds it, not a qubit CUDA-Q's dropping of it
    # disturbed.
    for line, places in lines.items():
        mine = delivered.get(line, [])
        if built is not None and not (mine and mine[0] < built):
            continue
        gate = line[0]
        row = _dropped([("made",) if written[i][4][2] else written[i][4][0] for i in places],
                       [joined[i] for i in places], _TURN[gate])
        if row is not None:
            first, stop, turns = row
            what = (f"the constant rotation written for {on(line)} at "
                    f"{written[places[first]][4][0][1]:.9g} comes" if stop - first == 1 else
                    f"{stop - first} constant rotations written in a row for {on(line)}, "
                    f"from {written[places[first]][4][0][1]:.9g}, come")
            amount = f"{turns} turn" + "s" * (abs(turns) != 1) if turns else "nothing"
            # Where every rotation of the line is a constant, so is what CUDA-Q makes of
            # them, at every row: the two ways it can go are not told apart there, and
            # differ at no row.
            moves = any(written[i][4][0][0] != "const" for i in places)
            refuse(f"{what} to {amount} of {gate}, {_TURN[gate] / math.pi:.0f} pi a "
                   f"turn, as CUDA-Q sums them, to within "
                   f"{_DROPPED:g}. CUDA-Q hands over nothing for such a rotation where "
                   f"no rotation of the gate written after it meets it, and sums it in "
                   f"where one does, by rules of its own, which the lining-up of angles "
                   f"does not follow" + (f": the probes need not tell which it did, and at "
                                         f"other rows the two can differ by float64's "
                                         f"rounding past fp64's bar." if moves else "."),
                   "Leave out constant rotations that cancel or come to whole turns.")
        # A rotation and its adjoint at one angle, with nothing but rotations of the line
        # between them: a written angle that is another's negated -- written .adj or with
        # a minus -- told from it by their columns, or where both are constants by their
        # numbers.
        block: list = []
        for i in [*places, None]:
            if i is not None and joined[i]:
                block.append(i)
                continue
            taken = [written[k][4] for k in block if not written[k][4][2]]
            columns = {every[s]: s for _, _, _, s in taken}
            numbers = {node[1]: s for node, _, _, s in taken
                       if node[0] == "const" and node[1]}
            for node, _, _, s in taken:
                other = (columns.get(negated[s]) if s in negated else
                         numbers.get(-node[1]) if node[0] == "const" and node[1] else None)
                if other is not None:
                    refuse(f"written angles {min(s, other)} and {max(s, other)}, of "
                           f"{on(line)}, are a rotation and its adjoint at one angle -- "
                           f"the one's angle is the other's, written .adj or negated -- "
                           f"with nothing written between them but rotations of that gate "
                           f"on that qubit. CUDA-Q may hand the simulator neither of the "
                           f"two, sum either into the rotations that meet it, or hand one "
                           f"over as written, in an order of its own, and at large angles "
                           f"float64's rounding of such a sum is past fp64's bar from the "
                           f"sum as written; the probes need not tell which it did.",
                           "Leave the rotation and its adjoint out of the kernel: with "
                           "nothing but rotations about their axis between them, the two "
                           "together do nothing.")
            block = [i]

    # On every qubit, what is handed over against what is written, mark by mark: one
    # operation for one, a stretch of a line for a stretch, each the same on every qubit
    # it stands on.
    def kind_of(elements, mark) -> tuple:
        kind, name, controls, targets, carried = elements[mark[1]]
        return kind, name, controls, targets, len(carried) if kind == "op" else 0

    def described(elements, mark) -> str:
        if mark is None:
            return "nothing more"
        kind, name, controls, targets, _ = elements[mark[1]]
        what = ("a reset" if name == "reset" else
                f"rotations {name!r}" if kind == "rot" else
                "an operation registered by its matrix" if name is None else repr(name))
        return (f"{what} on qubit{'s' * (len(targets) > 1)} "
                f"{', '.join(map(str, targets))}"
                + f" under controls {list(controls)}" * bool(controls))

    members: dict = {}  # a mark -> the elements it stands for, written or handed
    for elements, marks in ((written, w_marks), (handed, h_marks)):
        for i, mark in enumerate(marks):
            if mark is not None:
                members.setdefault((elements is handed, mark), []).append(i)

    def drawn_before(w) -> bool:
        """Whether a rotation of the line ``w`` stands for was handed over before the
        draw, where it could have been summed into."""
        return w[0] == "rot" and any(
            j < built for j in delivered.get(written[w[1]][1:4], ()))

    # On a qubit no rotation acts on, and no gate that takes an angle, nothing is lined up:
    # what CUDA-Q hands over there is built as it is.
    angled = {q for elements in (written, handed)
              for kind, _, controls, targets, carried in elements
              if kind == "rot" or kind == "op" and carried for q in (*controls, *targets)}
    w_on, h_on = _on_qubits(written, w_marks), _on_qubits(handed, h_marks)
    pairs: dict = {}
    back: dict = {}
    for q in sorted(angled & {*w_on, *h_on}):
        mine, theirs = w_on.get(q, []), h_on.get(q, [])
        for k in range(max(len(mine), len(theirs))):
            w = mine[k] if k < len(mine) else None
            h = theirs[k] if k < len(theirs) else None
            if (w is not None and h is not None
                    and kind_of(written, w) == kind_of(handed, h)
                    and pairs.setdefault(w, h) == h and back.setdefault(h, w) == w):
                continue
            # Past the draw nothing is built: a qubit whose operations differ only there
            # is read no further -- unless a rotation there is of a line that was handed
            # over before the draw, which CUDA-Q may have summed it into.
            if cut is not None and not any(map(drawn_before, mine[k:])) and all(
                    i >= cut for h in theirs[k:] for i in members[True, h]):
                break
            refuse(f"on qubit {q}, past {k} operation(s) that agree, the kernel writes "
                   f"{described(written, w)} and CUDA-Q handed over "
                   f"{described(handed, h)}: what it hands over on a qubit is not what is "
                   f"written there, in order. CUDA-Q leaves out gates that undo each "
                   f"other, such as two h in a row, and hands over rotations of one gate "
                   f"that meet across a gate they commute with as one, in the later one's "
                   f"place, summed in an order of its own; neither is followed.",
                   "Leave out gates that cancel each other, and write rotations of one "
                   "gate that meet across another as one, at the sum of their angles, on "
                   "one side of it.")

    out: list = [None] * len(angles)
    for w, h in pairs.items():
        if w[0] == "op":
            (i,), (j,) = members[False, w], members[True, h]
            for s, a in zip(written[i][4], handed[j][4]):
                out[a] = exprs[s]
    # The stretches of each line, in order, read together where nothing but what commutes
    # with its rotations stands between one and the next on its qubits: CUDA-Q may hand a
    # rotation over across that, and a term may then be read on either side of it.
    touching: dict = {}  # a qubit -> the written elements on it, in order
    for i, (_, _, controls, targets, _) in enumerate(written):
        for q in {*controls, *targets}:
            touching.setdefault(q, []).append(i)
    chains: list = []
    for line, places in lines.items():
        near = sorted({i for q in (*line[1], *line[2]) for i in touching[q]})
        chain: list = []
        for mark in dict.fromkeys(w_marks[i] for i in places):
            if mark not in pairs:
                chains.append(chain)
                chain = []
                continue
            if chain:
                last, first = members[False, chain[-1]][-1], members[False, mark][0]
                between = [written[i] for i in near[bisect.bisect_right(near, last):
                                                     bisect.bisect_left(near, first)]]
                if not all(_commutes(element, line) for element in between):
                    chains.append(chain)
                    chain = []
            chain.append(mark)
        chains.append(chain)
    for chain in filter(None, chains):
        places = [i for w in chain for i in members[False, w]]
        line = [written[i][4] for i in places]
        # Within a stretch, as it stands; from one to the next, where neither is made of an
        # exp_pauli. Each stretch's rotations, and the angles handed over for it, end where.
        stand = [joined[i] if k == 0 or w_marks[i] == w_marks[places[k - 1]] else
                 not line[k][2] and not line[k - 1][2] for k, i in enumerate(places)]
        mine = [handed[j][4][0] for w in chain for j in members[True, pairs[w]]]
        ends = list(itertools.accumulate(len(members[False, w]) for w in chain))
        theirs = list(itertools.accumulate(len(members[True, pairs[w]]) for w in chain))
        name, controls, targets = written[places[0]][1:4]
        where = on((name, controls, targets))
        n, m = len(line), len(mine)

        def said(j: int) -> str:
            angle = angles[j]
            return (f"the angle CUDA-Q handed over for {where}, {angle[0]:.9g} and "
                    f"{angle[1]:.9g} at capture's two probes,")

        # A run's angles at the probes, summed as CUDA-Q sums them: from the last to the
        # first, in float64.
        def summed(at: int, stop: int) -> list:
            total = list(line[stop - 1][1])
            for k in range(stop - 2, at - 1, -1):
                total = [v + t for v, t in zip(line[k][1], total)]
            return total

        def match(value, angle) -> bool:
            return all(v == a if double else abs(v - a) <= _LIFT_TOL * max(1.0, abs(a))
                       for v, a in zip(value, angle))

        def runs(at: int, left: int, angle) -> list:
            """Where the runs from ``at`` that are ``angle`` end, with ``left`` delivered
            angles still to come after it: among the rotations that stand together with
            the one at ``at``, each found by a sum made from ``at`` and told by the sum
            CUDA-Q makes."""
            found, rough, size, end = [], [0.0] * len(probes), 0.0, at
            while end < n - left and (end == at or stand[end]):
                rough = [r + v for r, v in zip(rough, line[end][1])]
                size += max(map(abs, line[end][1]))
                end += 1
                slack = 4.0 * (end - at) * 2.0 ** -53 * size
                if all(abs(r - a) <= slack + (0.0 if double else
                                              _LIFT_TOL * max(1.0, abs(a)))
                       for r, a in zip(rough, angle)) and match(summed(at, end), angle):
                    found.append(end)
            return found

        # Forward, every place the reading may stand before each delivered angle, and the
        # runs it may go on by; then backward, how many readings each leads to.
        stands: list = [{0: None}]
        for left, j in zip(range(m - 1, -1, -1), mine):
            stands[-1] = {at: runs(at, left, angles[j]) for at in stands[-1]}
            stands.append(dict.fromkeys(e for found in stands[-1].values() for e in found))
        readings = [{at: int(at == n) for at in stands[-1]}]
        for found in reversed(stands[:-1]):
            readings.append({at: min(2, sum(readings[-1][e] for e in ends))
                             for at, ends in found.items()})
        readings.reverse()
        if not readings[0][0]:
            short = next((j for j, stand in zip(mine, stands[1:]) if not stand), None)
            if short is None:
                refuse(f"an angle written for {where} is left with no angle CUDA-Q handed "
                       f"over there.", "Write the rotations that meet as one, at the sum "
                       "of their angles.")
            if not all(map(math.isfinite, angles[short])):
                refuse(f"{said(short)} is no number there, and what is none is lined up "
                       f"with nothing: the probes are drawn between 0.1 and 3.0, where the "
                       f"arithmetic of this angle has no value.",
                       "Compute the angle in torch and pass it in.")
            refuse(f"{said(short)} is no run of the rotations written for that gate on "
                   f"that qubit that stand together there, each summed in, nor one that "
                   f"arrives as it is: CUDA-Q delivered the kernel's gates in a way that "
                   f"is not followed.", "Write the rotations that meet as one, at the sum "
                   "of their angles.")
        at = 0
        for count, (j, found, after) in enumerate(zip(mine, stands, readings[1:])):
            good = [e for e in found[at] if after[e]]
            if len(good) > 1:
                refuse(f"{said(j)} is, at both, more than one run of the rotations written "
                       f"for that gate on that qubit, and what follows can be read after "
                       f"either: two probes cannot say which it is. The runs differ by "
                       f"angles that are nothing at both, or too small beside the angle to "
                       f"show -- below float64's rounding at fp64, one part in a million at "
                       f"fp32 -- at every row, or only where the probes fell, and then "
                       f"another build of this kernel may be answered"
                       + (", or by where a term stands beside a gate between them that they "
                          "commute with, which CUDA-Q hands rotations over as one across."
                          if len(chain) > 1 else "."),
                       "Write the rotations that meet as one, at the sum of their angles.")
            e = good[0]
            # The stretch this angle was handed over for, and the rotations written there.
            k = next(k for k, stop in enumerate(theirs) if count < stop)
            if not (k == 0 or ends[k - 1] <= at) or e > ends[k]:
                refuse(f"{said(j)} is a run of rotations written on both sides of a gate "
                       f"between them that they commute with: CUDA-Q handed a rotation over "
                       f"as one across it, in the later one's place, summed in an order of "
                       f"its own, which is not followed.",
                       "Write rotations of one gate that meet across another as one, at the "
                       "sum of their angles, on one side of it.")
            terms = [line[k][0] for k in range(at, e)]
            function = (next(filter(None, map(_inexact, terms)), None)
                        if double and e - at > 1 else None)
            if function is not None:
                refuse(f"{said(j)} is the sum of {e - at} rotations written there, and a "
                       f"term of it is computed through {function!r}. The program "
                       f"computes it in torch, which differs from the C library CUDA-Q's "
                       f"kernel calls in the last bit at some rows, and the sum carries "
                       f"that bit into its rounding: at fp64 the angle is then not CUDA-Q's.",
                       "Compute that angle in torch and pass it in.")
            total = line[e - 1][0]
            for k in range(e - 2, at - 1, -1):
                node = line[k][0]
                total = (("const", node[1] + total[1]) if node[0] == total[0] == "const"
                         else ("arith.addf", node, total))
            out[j] = total
            at = e
    if None in out[:built]:
        raise AssertionError(
            f"cuqml: in kernel '{kernel.name}', delivered angle {out.index(None)} was lined "
            f"up with nothing written, though every qubit it acts on was read.")
    return out


def _lift(kernel, kinds, widths, dtype, probes, streams, built, cut, method,
          arithmetic, held=None, fixed=None) -> list:
    """An expression for each angle the program is built from, read from the kernel's
    IR and checked against capture.

    ``streams[p]`` is all CUDA-Q handed over at probe ``p``, the kernel run to its end.
    Its parametric gates, held in a matrix or not, are what the IR writes an angle for.
    Which of the angles are computed is not the probes' alone to say: one that holds
    still between two probes, or is an argument's own value at both, is arithmetic all
    the same and would be filed as a constant or as that argument. So each gets its
    expression here, and ``_build`` takes for a constant only what is one in it.

    The IR is CUDA-Q's description of the kernel and capture is what CUDA-Q handed over.
    Where the gates of the two have the same names in the same order they are the same
    gates, angle for angle; where they have not, ``_paired`` lines the written angles up
    with the delivered ones. Either way every angle -- bare and constant ones too -- is
    evaluated from its expression at both probes and must land on the angle capture
    recorded. A translation that does not is refused, never used.

    A gate the state vector holds in the matrix CUDA-Q attaches has no slot to lift an
    angle into, so its angle has to be a constant in the IR: arithmetic that held still
    between the probes is refused, naming the gate. One that moved between them is
    ``_require_rebindable``'s to refuse, in its own words.

    The evaluation and the held gate are asked of the angles the program is built
    from. Under ``explicit_measurements`` those are the first ``built``, and the ones
    past where CUDA-Q drew, in no circuit, are given no expression -- though ``_paired``
    reads what is written past it on a qubit that one of the first ``cut`` operations
    handed over acts on, and may refuse the kernel for it; ``built`` and ``cut`` are None
    where the kernel is run to its end, and the program built from every angle.

    A kernel that calls another has no IR to read this way. Where none of its angles is
    ``arithmetic`` on an argument, the angles the probes could not explain are arguments
    negated, and ``_negated`` says which, of every angle to the kernel's end -- and where
    ``held``, what ``_ir.dependence`` read of a kernel that writes beside an argument's
    rotation one that can meet it to nothing, ``_require_no_hidden_sum`` asks after it.

    At fp64 an angle the kernel rounds to single precision is refused where what it rounds
    is computed through an operation not in ``_EXACT`` (``_require_exact_rounding``).
    """
    handed = [[gate for kind, payload in stream if kind == "gates" for gate in payload
               if gate[3]] for stream in streams]
    angles = [[p for gate in gates for p in gate[3]] for gates in handed]
    try:
        exprs, names, sites = _ir.lift(kernel, kinds, widths, fixed)
    except _ir.Untranslatable as e:
        if isinstance(e, _ir.Called) and not arithmetic:
            gather, consts, unexplained = _parameter_map(angles, probes)
            negated = _negated(kernel, kinds, widths, dtype, probes, angles, unexplained,
                               fixed)
            if held:
                _require_no_hidden_sum(kernel, kinds, widths, probes, streams,
                                       dtype is torch.float64, held, fixed)
            return [negated[k] or (("col", gather[k]) if consts[k] is None
                                   else ("const", consts[k]))
                    for k in range(len(gather))][:built]
        # Where its IR computes none, the angle is one CUDA-Q made of what is written:
        # an argument a gate written .adj negates, rotations it hands over as one.
        made = ("computes the angle of at least one gate from its arguments, and that "
                "arithmetic" if arithmetic else
                "hands the simulator at least one angle that is neither an argument of "
                "its own nor a constant, and what makes it")
        raise ValueError(
            f"cuqml: kernel '{kernel.name}' {made} "
            f"could not be lifted into torch: {e}. Compute it in torch instead and pass "
            f"the result in, where it stays differentiable."
        ) from None
    on = [(name, tuple(controls), tuple(targets))
          for name, controls, targets, params, _, _ in handed[0] for _ in params]
    if names != [name for name, _, _ in on]:
        exprs = _paired(kernel, exprs, sites(), probes, streams, built, cut,
                        dtype is torch.float64)
    exprs = exprs[:built]
    check, every, _, applies = _ir.compile_slots(exprs, list(range(len(exprs))))
    if dtype is torch.float64:
        _require_exact_rounding(kernel, exprs, applies)
    for probe, seen in zip(probes, angles):
        got = check(torch.tensor([probe], dtype=torch.float64))[0, every]
        want = torch.tensor(seen[:built], dtype=torch.float64)
        off = ((got - want).abs() > _LIFT_TOL * want.abs().clamp(min=1.0)).nonzero()
        if len(off):
            k = int(off[0])
            raise ValueError(
                f"cuqml: at parametric gate {k}, kernel '{kernel.name}' emitted the angle "
                f"{want[k]:.9g} but its IR, lifted into torch, gives {got[k]:.9g}. Refusing "
                f"rather than differentiating arithmetic that does not reproduce the kernel."
            )
    for (name, controls, _), node, first, second in zip(on, exprs, *angles):
        # One that moves between the probes is `_require_rebindable`'s to refuse.
        if (node[0] != "const" and first == second and method != "tn"
                and _bridge.held_by_matrix(name, len(controls))):
            per_row = ", ".join(sorted(_bridge._MULTICTRL_ROTATIONS))
            raise _bridge.UnsupportedGate(
                f"cuqml: gate {name!r} under {len(controls)} control(s) in kernel "
                f"'{kernel.name}' takes an angle the kernel computes from its arguments, "
                f"one that holds still between capture's two probes, and the state "
                f"vector builds only {per_row} from an angle per row, under at most "
                f"{_bridge.ROTATION_CONTROLS} controls. Anything else it builds from the "
                f"matrix CUDA-Q attaches, which holds one call's angles: batched, every "
                f"row would get capture's probe angle, and no gradient. cuqml-tensornet "
                f"builds each of those gates per row under any number of controls.")
    return exprs


def _require_rebindable(run0: list, run1: list) -> None:
    """Refuse an angle that follows the arguments on a gate built from a fixed matrix.

    The two probes give such an angle two values. The state vector builds the gate from
    the matrix CUDA-Q attaches, which holds one call's angles, so every row of a batch
    would get the probe's angle and no gradient -- a wrong answer with no error. An angle
    that is the same at both probes runs where it is a constant, one matrix for every row.
    Where it is arithmetic that holds still between them, the kernel's IR says so and
    ``_lift`` refuses it: the gate has no slot, so its angle has to be a constant there.

    Which gates those are is ``_bridge.held_by_matrix``'s to say: rx, ry, rz, r1 and u3
    take an angle per row under as many controls as a rotation's kernels carry, so what
    is refused here is one of them under more, or a parametric gate that is none of them.
    """
    for (name, controls, _, params, _, _), (*_, other, _, _) in zip(run0, run1):
        if params != other and _bridge.held_by_matrix(name, len(controls)):
            per_row = ", ".join(sorted(_bridge._MULTICTRL_ROTATIONS))
            raise _bridge.UnsupportedGate(
                f"cuqml: gate {name!r} under {len(controls)} control(s) takes its angle "
                f"from the kernel's arguments, and the state vector builds only "
                f"{per_row} from an angle per row, under at most "
                f"{_bridge.ROTATION_CONTROLS} controls. Anything else it builds from the "
                f"matrix CUDA-Q attaches, which holds one call's angles: batched, every "
                f"row would get capture's probe angle, and no gradient. cuqml-tensornet "
                f"builds each of those gates per row under any number of controls.")


def _require_one_circuit(kernel, widths: tuple[int, ...], fixed: dict) -> tuple:
    """Refuse a kernel whose circuit follows the value of an argument, naming what in it
    does, and say whether any of its angles is arithmetic on its arguments -- with what
    else ``_ir.dependence`` reads on the way: where a rotation is written that can meet one
    at an argument's angle to nothing, what it read, for ``_require_no_hidden_sum``.

    A batch runs the one circuit capture recorded for every row. A kernel that branches
    on a ``list[float]`` or ``float`` argument, bounds a loop by one or picks a qubit with
    one has a circuit per value, and the two probes capture runs at record the same one
    whenever both fall on the same side -- which says nothing of where the rows will fall.
    So this is read from the kernel's IR, before capture, and the probes' comparison in
    ``_build`` stays as the second line behind it. A fixed argument is one value for every
    row, and is read at it.
    """
    try:
        return _ir.dependence(kernel, widths, fixed)
    except _ir.ValueDependent as e:
        raise ValueError(
            f"cuqml: in kernel '{kernel.name}', {e} depends on the value of an argument "
            f"that varies from row to row, a list[float] or a float, and a batched call "
            f"runs one captured circuit for every row, so the rows on the other side of "
            f"it would be answered wrong. Write a kernel per case and split the batch "
            f"between them -- or, where the whole batch takes one case, decide it with a "
            f"fixed argument, an int or a bool; or keep one circuit, with the gate at an "
            f"angle, computed in torch and passed in, that turns it off where it does "
            f"not apply."
        ) from None
    except _ir.Untranslatable as e:
        raise ValueError(
            f"cuqml: kernel '{kernel.name}' could not be read for what in it follows the "
            f"values of its arguments, so it cannot be shown to be one circuit for every "
            f"row: {e}."
        ) from None


#: How far a constant the reading computes through a function the C library rounds as it will
#: -- a sine, a power: ``_ir.written``'s ``("near", v)`` -- may sit from the one CUDA-Q handed
#: over before the two are told apart, relative: at fp64 a few of float64's last bits, at fp32
#: single precision's own rounding.
_SAME = 1e-12


def _require_no_hidden_sum(kernel, kinds, widths, probes, streams, double,
                           reading=None, fixed=None) -> None:
    """Refuse by name a kernel whose every angle reads as an argument, one negated or a
    constant at capture's probes, where on a line -- one gate's rotations on one qubit under
    its controls -- that holds one at an argument's angle, CUDA-Q handed over fewer rotations
    than are written there, and what is written there holds constants that come to whole
    turns or to nothing, in a row of any length in order on the line, summed as CUDA-Q sums
    them -- or one whose value is not read -- or a rotation and its adjoint at one angle.
    CUDA-Q then summed some of them into one, or dropped some, by rules of its own and across
    other gates too, and an angle it makes so can be the argument's value to the last bit at
    both probes and another number at other rows: read as the argument, past fp64's bar.

    Nothing is taken of what CUDA-Q merges across. A line it handed over one for one had
    nothing summed into it; one where it summed only numbers that come to no turns, and
    nothing that is a rotation's undoing, had nothing summed into an argument's angle that
    would leave it that argument at the probes. Both rest on the line read being CUDA-Q's --
    its qubits numbered as CUDA-Q numbers them, a called kernel's rotations under the call's
    controls, an exp_pauli's as NVQIR makes them -- so where the two are as many, each
    rotation CUDA-Q handed over there has to be the one written there, in order, at both
    probes: a constant to the bit, or within ``_SAME`` where the C library computes it; an
    argument's rotation at its column; one negated at minus it. A line read otherwise than
    CUDA-Q runs it is refused for that wherever the two differ there, and so is one whose
    rotations cannot be counted, or where CUDA-Q handed over more than are read: whether
    something was summed is not told. Where the reading leaves out just the constants CUDA-Q
    summed to nothing into the argument's rotation, the two do not differ, and the sum is not
    seen: where it decides a called kernel's branch, count or qubit by a parameter otherwise than
    CUDA-Q folds it at the call (``_ir.written``; docs/known-limits.md).

    A line is held where a rotation is written there at an argument's angle, bare or
    negated, or at one not read beside one CUDA-Q handed over there that reads as an
    argument at the probes. A qubit the reading gives no number -- one a called kernel, a
    loop or a branch allocates, which CUDA-Q numbers when it reaches it -- has its rotations
    counted in its gate's pool, against those CUDA-Q handed over on qubits the reading
    numbers none of, and held the same way: where fewer were handed over there, on which
    qubit is not told, and the kernel is refused. Where a rotation is on a qubit picked by
    what is not read, which can be any, all of its gate are counted together so.

    Asked where ``_ir.dependence`` found a rotation that can meet one at an argument's angle
    to nothing -- ``reading`` is what it read -- of what the kernel writes at the values of
    its fixed arguments, ``fixed``, read through the kernels it calls (``_ir.written``),
    against ``streams``, all CUDA-Q handed over at each probe, the kernel run to its end --
    under explicit_measurements, at the second only as far as CUDA-Q drew. ``_build`` holds
    that what is handed over is the same circuit at every probe."""
    def read(unrolled: bool) -> list:
        try:
            return _ir.written(kernel, kinds, widths, reading, unrolled, fixed=fixed)
        except _ir.Untranslatable as e:
            raise ValueError(
                f"cuqml: in kernel '{kernel.name}', a rotation about one axis is written at an "
                f"argument's angle, and one of its gate at a number or undone that can meet it "
                f"to nothing; what the kernel writes could not be read to tell whether CUDA-Q "
                f"summed such rotations into it, which it hands over at the argument's value "
                f"to the last bit at capture's probes and another number at other rows: {e}. "
                f"Write the rotations of that gate as gates of the kernel and of the kernels "
                f"it captured, or leave out constants that cancel or come to whole turns, and "
                f"rotations undone at one angle.") from None

    def on(line) -> str:
        gate, controls, targets = line
        return f"{gate!r} on qubit {targets[0]}" + f" under controls {list(controls)}" * bool(
            controls)

    def refuse(what: str, instead: str):
        raise ValueError(
            f"cuqml: in kernel '{kernel.name}', {what} Every angle of the kernel reads as an "
            f"argument, one negated, or a constant at capture's probes, where it would be run "
            f"as read; but CUDA-Q sums constants that cancel or come to whole turns, or a "
            f"rotation and its adjoint, into a rotation they meet -- across other gates too -- "
            f"or drops them, by rules of its own, and an angle it makes so can be the "
            f"argument's value to the last bit at both probes and another number at other "
            f"rows, where it is past fp64's bar from the argument. {instead}")

    uncounted = ("Write its loops as a `for` over a `range` bounded by an integer, call only "
                 "kernels it captured, and pick each qubit, and each exp_pauli's word, by what "
                 "is written in it or captured; or leave out constants that cancel or come to "
                 "whole turns, and rotations undone at one angle.")
    misread = ("Pass the constants of that gate in as arguments, computed in torch, or leave "
               "them out where they cancel or come to whole turns.")
    elements = read(False)
    unread = next((times for gate, _, _, _, times, _ in elements if gate is None), None)
    # The qubits the reading numbers. A rotation on another goes to its gate's pool, save that
    # where one of the gate's is on a qubit picked by what is not read, it may be any qubit,
    # and every rotation of that gate is counted together.
    known = {q for _, controls, targets, _, _, _ in elements
             for q in (*(controls or ()), *(targets or ())) if isinstance(q, int)}
    loose = {gate for gate, controls, targets, _, _, _ in elements
             if gate is not None and (controls is None or targets is None)}

    places: dict = {}

    def counted(gate, controls, targets) -> tuple:
        """Where a rotation is counted: its line, its gate's pool, or its gate whole."""
        line = gate, controls, targets
        if line not in places:
            places[line] = ((gate, "every") if gate in loose else line if all(
                q in known for q in (*controls, *targets)) else (gate, "pool"))
        return places[line]

    def rotations(elements) -> dict:
        """The reading's rotations, one for each target, by where each is counted, in order:
        its controls, its target, its angle, how many times it runs and the loops read once for
        all their passes it stands in."""
        found: dict = {}
        for gate, controls, targets, angle, times, loops in elements:
            for qubit in (() if gate is None else (None,) if targets is None else targets):
                where = counted(gate, controls or (), (qubit,))
                found.setdefault(where, []).append((controls, qubit, angle, times, loops))
        return found

    def expanded(entries) -> list:
        """The rotations counted at one place in the order CUDA-Q runs them, as ``(controls,
        qubit, angle)``: each loop read once for all its passes run pass by pass, and a column
        its count picks taken at each pass's count. A pass with no loop in it and no column its
        count picks is the same at every count, and is made once for all of them."""
        counts: dict = {}
        out: list = []

        def runs(part, depth) -> None:
            k = 0
            while k < len(part):
                loops = part[k][4]
                if len(loops) == depth:
                    controls, qubit, angle = part[k][:3]
                    if angle[0] in ("col", "neg") and type(angle[1]) is tuple:
                        _, loop, scale, offset = angle[1]
                        angle = angle[0], scale * counts[loop] + offset
                    out.append((controls, qubit, angle))
                    k += 1
                    continue
                loop, passes = loops[depth]
                stop = k + 1
                while (stop < len(part) and len(part[stop][4]) > depth
                       and part[stop][4][depth][0] == loop):
                    stop += 1
                inner = part[k:stop]
                if all(len(entry[4]) == depth + 1 and not (
                        entry[2][0] in ("col", "neg") and type(entry[2][1]) is tuple)
                       for entry in inner):
                    out.extend([entry[:3] for entry in inner] * len(passes))
                else:
                    for n in passes:
                        counts[loop] = n
                        runs(inner, depth + 1)
                k = stop

        runs(entries, 0)
        return out

    # What CUDA-Q handed over at each probe, by where it is counted: each rotation as its
    # line and its angle, in order. A line is made, and placed, once at each probe.
    handed: list = []
    for stream in streams:
        handed.append({})
        lines: dict = {}  # a rotation's name and qubits -> its line, and what is counted there
        for kind, payload in stream:
            for name, controls, targets, params, _, custom in (payload if kind == "gates"
                                                               else ()):
                if name in _ir._ROTATIONS and not custom:
                    key = name, len(controls), *controls, *targets
                    found = lines.get(key)
                    if found is None:
                        line = (name, tuple(controls), tuple(targets))
                        found = lines[key] = line, handed[-1].setdefault(counted(*line), [])
                    found[1].append((found[0], params[0]))
    pairs, singles = set(zip(*probes)), set(probes[0])

    def argues(where) -> bool:
        """Whether a rotation CUDA-Q handed over there reads as an argument, or one negated,
        at capture's probes -- at the second as far as what was drawn from goes."""
        first = [angle for _, angle in handed[0].get(where, [])]
        second = [angle for _, angle in handed[-1].get(where, [])] if len(handed) > 1 else []
        return any((a, b) in pairs or (-a, -b) in pairs for a, b in zip(first, second)) or any(
            a in singles or -a in singles for a in first[len(second):])

    def held(where, entries) -> str | None:
        """Why the rotations counted there are held, in words; None where they are not."""
        if any(angle[0] in ("col", "neg") for _, _, angle, _, _ in entries):
            return "among them one at an argument's angle"
        if any(angle[0] in ("other", "near") for _, _, angle, _, _ in entries) and argues(where):
            return ("among them one at an angle not read, where CUDA-Q handed over one that "
                    "reads as an argument at capture's probes")
        return None

    def described(where) -> str:
        """Where rotations are counted, in words."""
        if where[1] == "every":
            picked = any(gate == where[0] and (controls is None or targets is None)
                         and isinstance(times, int)
                         for gate, controls, targets, _, times, _ in elements)
            return (f"{where[0]!r} on every qubit -- "
                    + ("one is picked from a register by what is not read" if picked else
                       "which qubits some act on is not read")
                    + ", so which line each is on is not told --")
        if where[1] == "pool":
            why = next((q for gate, controls, targets, _, _, _ in elements if gate == where[0]
                        for q in (*(controls or ()), *(targets or ())) if isinstance(q, str)),
                       "a qubit with no number here")
            return (f"{where[0]!r} on qubits it gives no number here -- {why}, which CUDA-Q "
                    f"numbers otherwise than here --")
        return on(where)

    written = rotations(elements)
    gates = sorted({where[0] for where, entries in written.items() if held(where, entries)})
    if gates and unread is not None:
        refuse(f"{unread}, so what it writes could not be read to tell whether they meet a "
               f"rotation written at an argument's angle of {gates[0]!r}.", uncounted)
    summed = []  # (line, why held, written, handed over) where fewer were handed over
    same = []    # (where, why held) where as many were
    for gate in gates:
        for where in sorted({*(w for w in written if w[0] == gate),
                             *(w for w in handed[0] if w[0] == gate)}, key=repr):
            entries = written.get(where, [])
            why = held(where, entries)
            uncountable = next((n for _, _, _, n, _ in entries if isinstance(n, str)), None)
            if uncountable is not None:
                if why:
                    refuse(f"rotations are written for {described(where)}, {why}, and how many "
                           f"are written there could not be read to tell whether they meet: "
                           f"{uncountable}.", uncounted)
                continue
            count, given = sum(n for _, _, _, n, _ in entries), len(handed[0].get(where, []))
            if given > count:
                refuse(f"CUDA-Q handed the simulator {given} rotations {described(where)} where "
                       f"the kernel, read through the kernels it calls and its loops, writes "
                       f"{count}: what is written there is not read as CUDA-Q runs it, so "
                       f"whether it summed rotations that meet to nothing into one at an "
                       f"argument's angle is not told.", misread)
            if why and given < count and where[1] in ("pool", "every"):
                refuse(f"{count} rotations are written for {described(where)} {why}, and CUDA-Q "
                       f"handed the simulator {given} there: it summed some of them into one, or "
                       f"dropped some, and on which qubit is not told.",
                       "Allocate every qubit at the kernel's top level, in registers of sizes "
                       "written there, and hand each to the kernels that use it; or leave out "
                       "constants that cancel or come to whole turns, and rotations undone at "
                       "one angle." if where[1] == "pool" else uncounted)
            if why:
                (summed if given < count else same).append(
                    (where, why, count, given) if given < count else (where, why))
    if any(loops and (angle[0] == "other" or angle[0] in ("col", "neg") and angle[1] is None)
           for where, *_ in [*same, *summed] for _, _, angle, _, loops in written[where]):
        # A loop read once for all its passes holds a rotation there at an angle its count
        # moves otherwise than as a column it picks: each pass of every loop, read.
        written = rotations(read(True))
    # Where as many were handed over as written, each is the one written there, in order, at
    # both probes. A line read as another than CUDA-Q's is told so, and refused.
    tolerance = _SAME if double else 2.0 ** -23
    narrowed: dict = {}  # a constant -> the float32 that fp32 runs it at

    def wanted(angle, row) -> float | None:
        """The angle written there, at one probe's row; None where it is not read."""
        if angle[0] not in ("col", "neg", "const", "near") or angle[1] is None:
            return None
        if angle[0] in ("col", "neg"):
            return row[angle[1]] if angle[0] == "col" else -row[angle[1]]
        if double:
            return angle[1]
        if angle[1] not in narrowed:
            narrowed[angle[1]] = float(torch.tensor(angle[1], dtype=torch.float32))
        return narrowed[angle[1]]

    for where, why in same:
        mine = expanded(written.get(where, []))
        lined = where[1] not in ("pool", "every") and all(
            angle[0] != "near" for _, _, angle in mine)
        for p, at in enumerate(handed):
            theirs = at.get(where, [])
            wants = [wanted(angle, probes[p]) for _, _, angle in mine]
            if (lined and len(theirs) == len(mine) and None not in wants
                    and wants == [seen for _, seen in theirs]):
                continue  # each the one written there, to the bit
            for k in range(len(theirs) if p else max(len(mine), len(theirs))):
                if k >= len(mine) or k >= len(theirs):
                    refuse(f"CUDA-Q handed the simulator {len(theirs)} rotations "
                           f"{described(where)}, where the kernel, read through the kernels it "
                           f"calls and each pass of its loops, writes {len(mine)}: what is "
                           f"written there is not read as CUDA-Q runs it.", misread)
                controls, qubit, angle = mine[k]
                line, seen = theirs[k]
                placed = where[1] not in ("pool", "every") or (
                    (controls is None or len(controls) == len(line[1]) and all(
                        not isinstance(q, int) or q == r for q, r in zip(controls, line[1])))
                    and (not isinstance(qubit, int) or qubit == line[2][0]))
                want = wants[k]
                if placed and (want is None or (
                        abs(seen - want) <= tolerance * max(1.0, abs(want))
                        if angle[0] == "near" else seen == want)):
                    continue
                writes = ("one on other qubits" if not placed else
                          f"argument column {angle[1]}" + " negated" * (angle[0] == "neg")
                          + f", {want!r} there" if angle[0] in ("col", "neg") else
                          f"the constant {want!r}" + (
                              f", which the C library computes, compared to within "
                              f"{tolerance:g}" if angle[0] == "near" else ""))
                refuse(f"CUDA-Q handed the simulator {len(handed[0][where])} rotations "
                       f"{described(where)}, as many as the kernel, read through the kernels it "
                       f"calls and its loops, writes there, {why}; but the one it handed over "
                       f"at place {k + 1} there is not the one written there: at capture's "
                       f"probe {p + 1} it is {on(line)} at {seen!r}, where the kernel writes "
                       f"{writes}. What CUDA-Q handed over there is not what the kernel writes "
                       f"there, so the count does not tell whether it summed rotations that "
                       f"meet to nothing into one at an argument's angle.", misread)
    for line, why, count, given in summed:
        gate = line[0]
        angles = [angle for _, _, angle in expanded(written[line])]
        held_so = (f"{count} rotations are written for {on(line)}, {why}, and CUDA-Q handed "
                   f"the simulator {given} there: it summed some of them into one, or dropped "
                   f"some; and ")
        numbers = [k for k, angle in enumerate(angles) if angle[0] == "const"]
        row = _dropped([angles[k] for k in numbers], [True] * len(numbers), _TURN[gate])
        if row is not None:
            first, stop, turns = row
            lo, hi = numbers[first], numbers[stop - 1]
            apart = any(angle[0] != "const" for angle in angles[lo:hi])
            what = (f"the constant rotation written for {on(line)} at {angles[lo][1]:.9g} comes"
                    if stop - first == 1 else
                    f"{stop - first} constant rotations written "
                    + ("either side of a rotation at an argument's angle" if apart else
                       "in a row")
                    + f" for {on(line)}, from {angles[lo][1]:.9g}, come")
            amount = f"{turns} turn" + "s" * (abs(turns) != 1) if turns else "nothing"
            beside = ("before" if any(angle[0] != "const" for angle in angles[hi + 1:]) else
                      "beside")
            refuse(f"{held_so}{what} to {amount} of {gate}, {_TURN[gate] / math.pi:.0f} pi a "
                   f"turn, as CUDA-Q sums them, to within {_DROPPED:g}, {beside} a rotation of "
                   f"that gate at an argument's angle on that qubit.",
                   "Leave out constant rotations that cancel or come to whole turns.")
        undone = {angle for angle in angles if angle[0] in ("col", "neg") and angle[1] is not None
                  or angle[0] == "const" and angle[1]}
        if any(_ir._negated(angle) in undone for angle in undone):
            refuse(f"{held_so}a rotation and its adjoint at one angle are written for {on(line)} "
                   f"-- the one's angle is the other's, written .adj or negated. CUDA-Q may "
                   f"hand the simulator neither of the two, sum either into the rotations that "
                   f"meet it, or hand one over as written, in an order of its own.",
                   "Leave out a rotation and its adjoint at one angle where nothing between "
                   "them keeps them apart, as the two together do nothing there; or pass the "
                   "second angle in as an argument of its own.")
        if any(angle[0] in ("other", "near") or angle[1] is None for angle in angles):
            refuse(f"{held_so}a rotation is written there at an angle that is no argument and no "
                   f"number written in the kernel or captured from Python -- one a kernel it "
                   f"calls returns, a function of numbers the C library computes, rounding it "
                   f"as it will, or one read in a way this does not follow -- which may come "
                   f"to whole turns or to nothing with the rotations beside it; that is not "
                   f"read here.", "Write that number in the kernel, capture it as a float, or "
                   "pass it in as an argument.")


def _measurement(kernel) -> str | None:
    """``cudaq.observe``'s refusal of a kernel that measures, or None where it has none.

    Whether the kernel measures is CUDA-Q's own question to answer: ``cudaq.observe``
    refuses such a kernel and ``cudaq.get_state`` collapses it, so asking the predicate
    they use is what keeps this surface behaving the way the target beside it does. Once
    capture has run the kernel through ``cudaq.sample`` a False can only mean a
    measurement; asked because capture refused it, it may be a value the kernel returns
    too, and is ``cudaq.observe``'s own refusal either way. It is asked of the kernel
    alone; ``_build`` reads the kernels it calls from their own IR, and has capture say
    whether a measurement there runs.
    """
    from cudaq.runtime.observe import isValidObserveKernel

    observe_ok, why = isValidObserveKernel(kernel)
    return None if observe_ok else (
        f"observe specification violated for '{kernel.name}': {why}")


def _refuse_feedback(kernel, error: RuntimeError, what: str, observed: bool) -> None:
    """Refuse by name a kernel capture refused for branching on a measurement result,
    and return where capture refused it for anything else.

    Capture is a ``cudaq.sample``, which refuses such a kernel in words about itself: a
    call the caller never made. Two signs tell that refusal from any other. Its words
    are the only sign of a branch inside a kernel this one calls, which CUDA-Q's
    predicate, reading the entry kernel alone, does not see; the predicate is the only
    sign of one in a kernel that returns a value, which ``cudaq.sample`` refuses for
    that first.

    Where the call is an expectation value the answer is ``cudaq.observe``'s, word for
    word, as it is for any kernel that measures. ``cudaq.observe`` has none for a branch
    in a called kernel, which it runs; there, and for every other call, the answer is
    the call's own.
    """
    from cudaq.runtime.utils import _kernel_has_conditionals_on_measure

    if ("branch on measurement results" not in str(error)
            and not _kernel_has_conditionals_on_measure(kernel)):
        return
    refusal = _measurement(kernel) if observed else None
    if refusal is not None:
        raise RuntimeError(refusal) from None
    raise NotImplementedError(
        f"{what}: kernel '{kernel.name}' branches on a measurement result, and a batched "
        f"call captures one circuit, so it cannot follow a branch taken per shot. For "
        f"shots, have the kernel return what it measures and use cudaq.run on the "
        f'"cuqml" target, which executes it shot by shot, each taking its own branch; '
        f"for values and gradients, defer the measurement: control the later gate on the "
        f"qubit instead of measuring it."
    ) from None


def _build(kernel, widths: tuple[int, ...], device: torch.device, dtype: torch.dtype,
           method: str, what: str, observed: bool, explicit: bool, fixed: dict,
           collapsing: bool = False) -> _Program:
    """``fixed`` holds the values of the kernel's fixed arguments, by position, at which
    every capture and every reading of its IR is made. ``collapsing`` builds the program
    ``get_state_batch`` runs for a kernel that measures: cut where ``cudaq.get_state``
    hands the simulator each measurement, and otherwise the program built without it."""
    kinds = _kinds(kernel)
    if len(fixed) != kinds.count("fixed"):
        raise AssertionError(
            f"cuqml: kernel '{kernel.name}' has {kinds.count('fixed')} fixed argument(s), "
            f"and its build was handed {len(fixed)} value(s) for them.")
    arithmetic, held = _require_one_circuit(kernel, widths, fixed)
    probes = _probes(sum(widths), dtype)
    try:
        captures = [_capture(kernel, probe, kinds, widths, explicit, fixed)
                    for probe in probes]
        if (not arithmetic and sum(widths) > 1
                and any(a == b for a, b in zip(*map(_handed, captures)))):
            # An angle that held still between two probes is a constant, or CUDA-Q made
            # it of two arguments -- rotations that meet, handed over as one -- and
            # their sum is one number at both, as it is once in ten million draws. So
            # the kernel is captured at one probe more, drawn beside the first.
            again = _probes(sum(widths), dtype, probes[0])
            captures.append(_capture(kernel, again[1], kinds, widths, explicit, fixed))
    except RuntimeError as e:
        _refuse_feedback(kernel, e, what, observed)
        raise
    # What capture ran at: a custom matrix arrives rounded to it, and is checked so.
    precision = _option(dtype)

    structures = [_structure(c["ops"]) for c in captures]
    if any(structure != structures[0] for structure in structures[1:]):
        raise ValueError(
            "cuqml: this kernel's circuit structure depends on its parameter values, "
            "so there is no single circuit to differentiate. Branching on a parameter "
            "is not supported."
        )
    if not any(kind == "gates" and payload for kind, payload in captures[0]["ops"]):
        if explicit and captures[0]["draws"]:
            # Capture ran the kernel as far as a draw, so its source was recovered: the
            # gates are missing because CUDA-Q drew before the first of them.
            raise NotImplementedError(
                "cuqml.sample_batch: explicit_measurements=True on a kernel whose "
                "measurements CUDA-Q draws before any gate has run: it draws them no "
                "later than the first gate on a measured qubit, and nothing ran before "
                "that here, so the key is that of the state no gate has touched and "
                "there is no circuit to batch. Use cudaq.sample(..., "
                "explicit_measurements=True) on the cuqml target, which executes the "
                "kernel per shot."
            )
        if fixed:
            # Its source was recovered, since its fixed arguments were read from it: they,
            # or what it captured beside them, leave it no gate -- a loop of none -- which
            # CUDA-Q runs and the engine does not.
            at = ", ".join(f"argument {i} = {reprlib.repr(value)}"
                           for i, value in fixed.items())
            captured = kernel.resolve_captured_arguments()
            if captured:
                # A kernel it calls is captured too, and named as one.
                from cudaq.kernel.kernel_decorator import DecoratorCapture
                at += (", and of what it captured from Python, " + ", ".join(
                    f"kernel '{value.decorator.name}'" if isinstance(value, DecoratorCapture)
                    else reprlib.repr(value) for value in captured))
            raise ValueError(
                f"cuqml: kernel '{kernel.name}' applies no gate at the values of its fixed "
                f"arguments, {at}; the engine runs a circuit of one gate or more. Every row "
                f"would be the state no gate has touched, which cudaq.observe, "
                f"cudaq.get_state and cudaq.sample answer at those values."
            )
        raise ValueError(
            "cuqml: the kernel produced no gates. Kernels need source that inspect "
            "can recover, so they must live in a real .py file, and the cuqml target "
            "must be active."
        )

    if len(captures) > 2:
        # What held still and is another number at the third probe is no constant. That
        # probe takes the second's place, and the angle is one the probes cannot explain.
        third = captures.pop()
        if any(a == b != c for a, b, c in zip(*map(_handed, (*captures, third)))):
            probes, captures = again, [captures[0], third]
    segmented = captures
    if collapsing:
        # cudaq.sample defers a measurement, and cudaq.get_state hands it over where it
        # stands: captured that way, at the same probes, the runs are cut there. Only
        # where they are cut may differ: a measured value that reached a gate would make
        # it another circuit, and cudaq.sample, above, refuses such a kernel first.
        segmented = [_capture(kernel, probe, kinds, widths, False, fixed, state=True)
                     for probe in probes]
        gates = lambda capture: [gate for kind, payload in capture["ops"]
                                 if kind == "gates" for gate in payload]
        for stated, sampled in zip(segmented, captures):
            if (_bridge.structure(gates(stated)) != _bridge.structure(gates(sampled))
                    or _handed(stated) != _handed(sampled)):
                raise AssertionError(
                    f"cuqml: kernel '{kernel.name}' hands the simulator other gates under "
                    f"cudaq.get_state than under cudaq.sample at the same arguments.")
        if _structure(segmented[0]["ops"]) != _structure(segmented[1]["ops"]):
            raise ValueError(
                "cuqml: this kernel's circuit structure depends on its parameter values, "
                "so there is no single circuit to differentiate. Branching on a parameter "
                "is not supported."
            )
    n_qubits = captures[0]["n_qubits"]
    runs0, collapses = _segments(segmented[0]["ops"])
    runs1, _ = _segments(segmented[1]["ops"])
    if explicit and not collapses and any(capture["draws"] > 1 for capture in captures):
        # A shot's key is then every draw's outcome joined, each drawn from the state where
        # it stood, and capture keeps the last draw's qubits alone. A kernel that also
        # collapses is left to the refusal `sample_batch` has always given a collapse.
        raise NotImplementedError(
            "cuqml.sample_batch: explicit_measurements=True on a kernel that measures a "
            "qubit again, or measures on after a gate on a qubit it has measured: CUDA-Q "
            "then draws a shot's key in parts, each from the state where it stood, and "
            "this draws every shot of a row from one state. Use cudaq.sample(..., "
            "explicit_measurements=True) on the cuqml target, which executes the kernel "
            "per shot."
        )

    # Every parametric gate CUDA-Q handed over at the first probe, held in a matrix or not,
    # and its angles at each probe, in that order. Where the IR computes an angle, or one of
    # these is neither an argument nor a constant, the lift gives each its expression. Where
    # every one reads as an argument or a constant, each is run as read -- unless CUDA-Q could
    # have summed into one, at the argument's value at both probes and another number at a
    # row, what the kernel writes beside it that comes to nothing.
    handed = [gate for run in runs0 for gate in run if gate[3]]
    seen = list(map(_handed, captures))
    computed = arithmetic or bool(_parameter_map(seen, probes)[2])
    if held and not computed:
        # Against all CUDA-Q hands over, the kernel run to its end. What the kernel writes is
        # read to its end, and under explicit_measurements capture stops where CUDA-Q draws: the
        # kernel is captured to its end once more there, at the first probe, and at the second
        # what was drawn from is compared as far as it goes.
        _require_no_hidden_sum(kernel, kinds, widths, probes, [
            _capture(kernel, probes[0], kinds, widths, False, fixed)["ops"] if explicit
            else captures[0]["ops"], captures[1]["ops"]], dtype is torch.float64, held, fixed)
    exprs = None
    if computed:
        streams, cut = [capture["ops"] for capture in captures], None
        if explicit:
            # The IR runs to the kernel's end, and under explicit_measurements capture may
            # not: it ends where CUDA-Q drew, before a gate on a measured qubit and all
            # after it. Cut to capture's count the IR's angles would agree with it in
            # number whatever CUDA-Q merged on the way, so they are lined up with the
            # kernel run to its end, and what was drawn from has to be its beginning.
            cut = sum(len(payload) if kind == "gates" else kind == "reset"
                      for kind, payload in streams[0])
            streams = [_capture(kernel, probe, kinds, widths, False, fixed)["ops"]
                       for probe in probes]
            whole = [[gate for kind, payload in stream if kind == "gates"
                      for gate in payload if gate[3]] for stream in streams]
            drawn_from = [[gate for run in runs for gate in run if gate[3]]
                          for runs in (runs0, runs1)]
            if any([gate[:4] for gate in run[:len(drawn)]] != [gate[:4] for gate in drawn]
                   for run, drawn in zip(whole, drawn_from)):
                raise NotImplementedError(
                    f"cuqml.sample_batch: explicit_measurements=True on kernel "
                    f"'{kernel.name}', whose gates up to where CUDA-Q draws are not the "
                    f"first gates it runs without the flag, so the angles its IR writes "
                    f"cannot be lined up with them. Use cudaq.sample(..., "
                    f"explicit_measurements=True) on the cuqml target, which executes "
                    f"the kernel per shot.")
        exprs = _lift(kernel, kinds, widths, dtype, probes, streams,
                      len(seen[0]) if explicit else None, cut, method, arithmetic, held, fixed)
    # Which of those gates take their angles as slots: on the tensor network all of
    # them. On the state vector, all but the ones it holds in the matrix CUDA-Q attaches,
    # and a rotation under controls keeps that matrix -- one launch, no slot -- where its
    # angles are constants: the same at both probes and, where the IR was read, numbers
    # there. Whether the state vector holds a gate so, with its matrix and without, is asked
    # once for each name and number of controls, and a gate's angles are looked at only where
    # the two answers differ. `stripped` is whether each is handed on without its matrix, and
    # `taken`, which the lift alone reads, which angles the slots are.
    kept: dict = {}
    stripped, taken, at = [], [], 0
    for name, controls, _, params, _, _ in handed:
        first, at = at, at + len(params)
        slot = method == "tn"
        if not slot:
            key = (name, len(controls))
            if key not in kept:
                kept[key] = (_bridge.held_by_matrix(*key, True), _bridge.held_by_matrix(*key))
            with_matrix, without = kept[key]
            constant = with_matrix == without or all(
                seen[0][k] == seen[1][k] and (exprs is None or exprs[k][0] == "const")
                for k in range(first, at))
            slot = not (with_matrix if constant else without)
            stripped.append(slot and with_matrix)
        if slot and exprs is not None:
            taken.extend(range(first, at))
    stripped = iter(stripped) if any(stripped) else None

    # One circuit per gate run. Slots are allocated in gate order within a run, so
    # concatenating the runs' angle lists in order gives the global slot order that
    # `_parameter_map` expects -- and the cumulative run lengths are the spans that
    # split the caller's angles back out per segment.
    segments, spans, angles0, angles1 = [], [], [], []
    rules: list[int] = []
    phase: list[tuple[int, float]] = []
    for run0, run1 in zip(runs0, runs1):
        if method == "tn":
            # Every gate a tensor, with the state vector's slots: one parameter map.
            network, a0 = _bridge.build_network(run0, n_qubits, precision)
            _, a1 = _bridge.build_network(run1, n_qubits, precision)
            segments.append(network)
            p0 = []
        else:
            _require_rebindable(run0, run1)
            # The matrix CUDA-Q attaches to a gate holds one probe's angles. A gate whose
            # angles are to be slots, and that would be built from its matrix, is handed on
            # without it, so that a batch sets them row by row; a rotation under controls at
            # constants keeps the matrix, and is built as a session's flush builds it.
            if stripped is not None:
                bare = [bool(gate[3]) and next(stripped) for gate in run0]
                run0, run1 = ([(*gate[:4], [], gate[5]) if strip else gate
                               for gate, strip in zip(run, bare)] for run in (run0, run1))
            circuit, a0, p0 = _bridge.build_circuit(run0, n_qubits, precision)
            _, a1, _ = _bridge.build_circuit(run1, n_qubits, precision)
            segments.append(circuit.compile())
        # A gate's angles are slots, and take shift rules, unless the state vector holds the
        # gate in its matrix; the tensor network makes every parametric gate a tensor of its
        # angles. Slot order within a segment is gate order on either engine, and segments
        # concatenate in the same order their angles do, so this lines up with `gather`
        # without a second pass.
        rules.extend(t for name, controls, _, params, matrix, _ in run0
                     if params and (method == "tn" or not _bridge.held_by_matrix(
                         name, len(controls), matrix))
                     for t in shift_terms(name, len(controls)))
        phase.extend((len(angles0) + k, c) for k, c in p0)
        spans.append((len(angles0), len(angles0) + len(a0)))
        angles0.extend(a0)
        angles1.extend(a1)
    if len(rules) != len(angles0):
        raise AssertionError(
            f"cuqml: {len(angles0)} parameter slots but {len(rules)} shift rules: a "
            f"builder allocates slots its gates do not name.")
    phase_coeffs = [0.0] * len(angles0)
    for slot, c in phase:
        phase_coeffs[slot] = c

    measurement = _measurement(kernel)
    # CUDA-Q's check is asked of the kernel a call is handed, not of a kernel it calls.
    # Those are read from their own IR, as they are written; where one holds a measurement,
    # whether it runs is capture's to say, run as cudaq.get_state runs the kernel, and the
    # first call that reads it asks (`_ask`). One that a captured value, or an argument the
    # calling kernel passes the same for every row, a fixed argument among them, switches off
    # is no measurement, as to CUDA-Q; one that follows a row was refused above, as any
    # branch on an argument is.
    called = () if measurement is not None else tuple(
        _measuring_calls(kernel.resolve_captured_arguments()))

    measured = captures[0]["measured"]
    if measured != captures[1]["measured"]:
        raise ValueError(
            "cuqml: this kernel measures a different set of qubits depending on its "
            "parameter values, so there is no single measurement to report."
        )

    gather, consts, computed = _parameter_map([angles0, angles1], probes)
    lifted, lifted_columns = None, set()
    if exprs is not None:
        if any(slots != [angles[k] for k in taken]
               for slots, angles in zip((angles0, angles1), seen)):
            raise AssertionError(
                f"cuqml: the {len(angles0)} parameter slots are not the angles of the "
                f"gates built from theirs, in gate order: a builder allocates its slots "
                f"another way than its gates' angles are handed over.")
        # Every slot the IR computes, and beside those a slot the probes could not
        # explain, whatever the IR makes of it: left out, it would keep the map's
        # placeholder. At fp32 every angle reaches the engine rounded to single precision,
        # so a rounding the kernel makes last is made there all the same: an argument
        # rounded so is the argument, read by the gather.
        slots = [exprs[k] for k in taken]
        if dtype is torch.float32:
            slots = [node[1] if node[0] == _ir._SINGLE else node for node in slots]
        computed = sorted({*computed, *(k for k, node in enumerate(slots)
                                        if node[0] not in ("col", "const"))})
        if computed:
            # No function at all, should every angle be an argument or a constant.
            lifted, slot_map, lifted_columns, _ = _ir.compile_slots(slots, computed)
            for slot, k in zip(computed, slot_map):
                gather[slot], consts[slot] = sum(widths) + k, None
    has_const = any(c is not None for c in consts)
    program = _Program(
        segments=segments,
        collapses=collapses,
        slot_spans=spans,
        measured=list(measured or range(n_qubits)),
        measurement=measurement,
        shift_rules=rules,
        n_qubits=n_qubits,
        gather=torch.tensor(gather, dtype=torch.long, device=device),
        const_mask=(torch.tensor([c is not None for c in consts], device=device)
                    if has_const else None),
        const_vals=(torch.tensor([c or 0.0 for c in consts], device=device, dtype=dtype)
                    if has_const else None),
        phase_coeffs=(torch.tensor(phase_coeffs, device=device, dtype=dtype)
                      if phase else None),
        lifted=lifted,
        lifted_columns=frozenset(lifted_columns),
        method=method,
        measures=(measurement is not None
                  or any(capture["draws"] > 1 for capture in captures)),
        called_measures=called,
        unasked=probes if called else None,
    )
    if collapsing:
        # Captured as cudaq.get_state runs it above already, at the same probes.
        _ask(program, kernel, widths, segmented)
    return program


def _program(kernel, params: torch.Tensor, widths: tuple[int, ...], dtype: torch.dtype,
             method: str = "sv", what: str = "cuqml", observed: bool = False,
             explicit: bool = False, collapsing: bool = False) -> _Program:
    """The kernel's program, captured on first sight and kept -- on first sight, too, of
    the values of its fixed arguments, which ``widths`` carries where it has any, as
    ``_flatten`` gives them, and of what CUDA-Q binds to the variables it captured from
    Python. ``what`` is the call a kernel that cannot be captured is refused for,
    ``observed`` whether that call is an expectation value, which ``cudaq.observe`` has
    words of its own for, ``explicit`` whether it asked for ``explicit_measurements``, and
    ``collapsing`` whether it is ``get_state_batch``'s of a kernel that measures."""
    key = (kernel, widths, str(params.device), dtype, method)
    if explicit:
        # Under explicit_measurements CUDA-Q hands over the measured qubits in the order
        # they were measured, and draws them before any later gate on one of them: another
        # program, kept beside the one every other call reads.
        key += ("explicit_measurements",)
    if collapsing:
        # Cut where cudaq.get_state collapses the kernel: another program, kept beside it.
        key += ("get_state",)
    program = _PROGRAMS.get(key)
    if program is None or program.bound != ():
        # CUDA-Q binds a kernel's captured variables afresh at every call, as it does its
        # fixed arguments, so the program kept is this call's only where it was captured
        # at the values bound now. One that was not is displaced, and kept by its own
        # values for the call that binds them again -- or let go, where it has none to be
        # found by. A kernel with a fixed argument has a value here at every call, so it
        # never takes the path above, where a kernel with neither is found by its key; one
        # that captured a value and has no fixed argument is bound as it was before them.
        fixed = widths.fixed if isinstance(widths, _Widths) else None
        bound = _bound(kernel) if fixed is None else _bound(kernel, *fixed.values())
        if program is None or bound is None or program.bound != bound:
            # Kept by the plain tuple of the widths: a _Widths in the key would hold this
            # call's fixed values for as long as the program is kept.
            key = (kernel, tuple(widths), *key[2:])
            found = _DISPLACED.pop((key, bound), None)
            if found is None:
                # Kept across calls, so built as ordinary tensors whatever mode this call
                # runs in: an index made under torch.inference_mode would fail every later
                # call that differentiates, since autograd cannot save it.
                with torch.inference_mode(False):
                    found = _build(kernel, widths, params.device, dtype, method, what,
                                   observed, explicit, fixed or {}, collapsing)
                found.bound = bound
            if program is not None and program.bound:
                _DISPLACED[key, program.bound] = program
                if len(_DISPLACED) > _DISPLACED_KEPT:
                    del _DISPLACED[next(iter(_DISPLACED))]
            program = _PROGRAMS[key] = found
    return program


def _bound(kernel, *fixed) -> tuple | None:
    """What CUDA-Q binds at this call to ``kernel``'s fixed arguments, given as ``fixed``,
    and to the variables it captured from Python, as a value two calls are compared by: ()
    where it has neither, and None where one of them has no such value.

    It is CUDA-Q's own resolver that is asked, so what a call binds here is what
    ``cudaq.observe`` would bind beside it, and a variable it cannot bind is refused in
    its words. A kernel this one calls is such a variable, and arrives with what it
    captured in turn: the whole tree of calls is in the value. A fixed argument arrives
    as CUDA-Q's own conversion made it (``_fixed``), and is compared as a captured value
    of its kind is.

    By value, since a list changed in place is another list to CUDA-Q: a number as it
    prints, which keeps -0.0 from 0.0 and finds a NaN again; a list or a tuple of Python's
    own numbers as ``marshal`` writes it, which does the same; a Pauli word as its text;
    any other list or tuple, and a dataclass, as what it holds; and a kernel as itself
    beside what it captured. A state is itself and no more: a kernel that starts a
    register from one is refused, so no program kept holds what is in it. Anything else
    CUDA-Q can bind -- a kernel linked from C++ -- has nothing here to be compared by, so
    its program is found by no later call, and each captures the kernel anew.

    It is asked in every batched call of a kernel that captured anything, on the cold path
    ``_noise_held`` is on, where importing CUDA-Q's classes at each call measured 2 us of
    a 140 us call. They are imported once: the first call binds over this name the
    function that holds them.
    """
    global _bound
    from cudaq import State, pauli_word
    from cudaq.kernel.kernel_decorator import DecoratorCapture

    plain = frozenset((bool, int, float, complex))

    class NoValue(Exception):
        """A capture of a kind that has nothing for two calls to be compared by."""

    def held(value):
        if isinstance(value, (list, tuple)):
            # Written whole, in C, where every element is a number Python writes out bit
            # for bit: a captured list is compared at every call, and looking at each of
            # 1000 floats here measured 275 us where this measures 14. Format 2 is the
            # last to write the value alone: a later one marks what else refers to it.
            if plain.issuperset(map(type, value)):
                return marshal.dumps(value, 2)
            return tuple(map(held, value))
        if isinstance(value, Number):
            return repr(value)
        if isinstance(value, DecoratorCapture):
            return value.decorator, held(value.resolved)
        if isinstance(value, pauli_word):
            return str(value)
        if isinstance(value, State):
            return value
        if is_dataclass(value):
            return held([getattr(value, field.name) for field in fields(value)])
        raise NoValue

    def _bound(kernel, *fixed) -> tuple | None:
        try:
            captured = kernel.resolve_captured_arguments()
            return tuple(map(held, (*fixed, *captured) if fixed else captured))
        except NoValue:
            return None

    return _bound(kernel, *fixed)


def _angles(program: _Program, params: torch.Tensor) -> torch.Tensor:
    """The circuit's per-slot angles: one differentiable gather, plus any constants."""
    if program.lifted is not None:
        # Arithmetic on the arguments, run for the whole batch in torch: each distinct
        # value once, in columns after the arguments' own, for the gather to fan out.
        params = torch.cat([params, program.lifted(params)], dim=1)
    theta = params[:, program.gather]
    if program.const_mask is not None:
        # `where` keeps the gradient flowing through the gathered slots only, which is
        # exactly right: a constant angle in the kernel has no derivative to propagate.
        theta = torch.where(program.const_mask, program.const_vals.to(theta.dtype), theta)
    return theta


def _as_batch(a, i: int, what: str) -> tuple[torch.Tensor, bool]:
    """Give a ``list[float]`` argument the batch axis the engine works in, and say
    whether it came without one. Anything but a tensor is refused, not converted: a
    conversion would have to choose the device and the precision the caller did not."""
    if not isinstance(a, torch.Tensor):
        raise TypeError(
            f"{what}: argument {i} is list[float], so it takes a CUDA torch.Tensor at the "
            f"target's precision; got {type(a).__name__}, and nothing is converted on the "
            f'way in. Pass torch.as_tensor(..., dtype=torch.float32, device="cuda"), or '
            f"torch.float64 on an fp64 target."
        )
    if a.dim() == 1:
        return a.unsqueeze(0), True
    if a.dim() == 2:
        return a, False
    raise ValueError(f"{what}: argument {i} is list[float], so it must be (n,) or "
                     f"(batch, n); got {tuple(a.shape)}.")


_KINDS: dict = {}

#: The types a batched call takes as fixed arguments, as CUDA-Q 0.16 declares them, each
#: beside the name it is written by: those CUDA-Q was seen to bind from a plain value, in
#: ``sample``, ``observe`` and ``get_state`` alike. Any other type is refused by name.
_FIXED = {"i64": "int", "i1": "bool", "!cc.sequence<i64>": "list[int]",
          "!cc.sequence<i1>": "list[bool]", "!cc.charspan": "cudaq.pauli_word",
          "!cc.sequence<!cc.charspan>": "list[cudaq.pauli_word]", "complex<f64>": "complex",
          "!cc.sequence<complex<f64>>": "list[complex]"}


def _kinds(kernel) -> tuple[str, ...]:
    """What each of the kernel's arguments is, as CUDA-Q itself declares it.

    ``list[float]`` and ``float`` are what a batch varies from row to row and an angle
    can be read from. A type ``_FIXED`` names is a fixed argument: one value for every
    row, which may shape the circuit -- size a register, bound a loop, pick a qubit, name
    a word -- since the circuit is captured at that value. Any other type is refused by
    name, as is ``list[float]`` as CUDA-Q spelled it before 0.16.
    """
    kinds = _KINDS.get(kernel)
    if kinds is None:
        kernel.compile()
        out = []
        for i, t in enumerate(kernel.signature.arg_types):
            if str(t) == "!cc.sequence<f64>":
                out.append("list")
            elif str(t) == "f64":
                out.append("scalar")
            elif str(t) in _FIXED:
                out.append("fixed")
            elif str(t) == "!cc.stdvec<f64>":
                raise RuntimeError(
                    f"cuqml: argument {i} of kernel '{kernel.name}' is {t}, list[float] as "
                    f"CUDA-Q spelled it before 0.16, and cuqml reads 0.16's IR. Install "
                    f"CUDA-Q 0.16 or newer: the next `import cuqml` rebuilds the targets "
                    f"for it."
                )
            else:
                raise TypeError(
                    f"cuqml: argument {i} of kernel '{kernel.name}' is {t}, a type a "
                    f"batched call does not yet take. It takes list[float] and float "
                    f"arguments, which vary from row to row, and as fixed arguments, one "
                    f"value for every row, {', '.join(_FIXED.values())}. Declare the "
                    f"argument as one of those, or have the kernel capture the value -- "
                    f"or the kernel it calls -- from Python, which a batched call reads "
                    f"again at every call."
                )
        kinds = _KINDS[kernel] = tuple(out)
    return kinds


def _fixed(kernel, args: tuple, kinds: tuple[str, ...], what: str) -> dict:
    """The values of the kernel's fixed arguments among ``args``, by position, as CUDA-Q
    binds them: what its own conversion, ``process_argument``, makes of each -- an
    ``np.int64`` an ``int``, a ``str`` a ``cudaq.pauli_word``, an array a list -- and
    what capture, the IR and the program store are all handed.

    Each is checked before anything is captured. A tensor is refused by name: one value
    for every row is what the argument is, and ``cudaq.sample`` would run one given for
    the kernel's first argument once per element, inside one capture. Anything CUDA-Q's
    conversion refuses is refused in its words, beside the argument's name. An ``int``
    past what CUDA-Q's int holds, a signed 64-bit integer, its conversion lets through,
    and ``cudaq.observe`` then fails on it; it is refused by name, with the range, before
    the IR it would be written into is read.
    """
    types, out = kernel.arg_types(), {}
    for i, (a, kind) in enumerate(zip(args, kinds)):
        if kind != "fixed":
            continue
        if isinstance(a, torch.Tensor):
            raise TypeError(
                f"{what}: argument {i} of kernel '{kernel.name}' is "
                f"{_FIXED[str(types[i])]}, a fixed argument: one value for every row, the "
                f"circuit captured at it, and no gradient. It takes one plain value, as "
                f"cudaq.observe takes it; got a torch.Tensor, which is not converted. Pass "
                f"its value, t.item() or t.tolist(); for a value per row, call once per "
                f"value with the rows that share it.")
        try:
            out[i] = kernel.process_argument(a, types[i])
        except Exception as e:  # noqa: BLE001 -- whatever CUDA-Q's conversion raises
            raise RuntimeError(
                f"{what}: argument {i} of kernel '{kernel.name}' is "
                f"{_FIXED[str(types[i])]}, a fixed argument, and CUDA-Q refuses the value "
                f"given for it: {e}") from None
        if str(types[i]) == "i64" and not -2 ** 63 <= out[i] < 2 ** 63:
            raise RuntimeError(
                f"{what}: argument {i} of kernel '{kernel.name}' is int, a fixed argument, "
                f"and {out[i]} is past what CUDA-Q's int holds, a signed 64-bit integer, "
                f"from {-2 ** 63} to {2 ** 63 - 1}: cudaq.observe fails on it, "
                f"std::bad_cast. Pass an int in that range.")
    return out


class _Widths(tuple):
    """Each argument's width in the block, as the plain tuple of them is, with ``fixed``
    beside it: the values the call binds the kernel's fixed arguments to, by position, as
    ``_fixed`` makes them. ``_flatten`` makes one only for a kernel with fixed arguments,
    so a call of a kernel without them carries the plain tuple and nothing else, and runs
    the path it ran before fixed arguments were taken, but for the tests that tell it has
    none. A program is kept by the plain tuple, so that no key holds a call's values; the
    values are read where a program is found by them, or captured at them."""

    fixed: dict

    def __new__(cls, widths, fixed: dict):
        out = super().__new__(cls, widths)
        out.fixed = fixed
        return out


def _flatten(kernel, args: tuple, what: str) -> tuple[torch.Tensor, tuple[int, ...], bool]:
    """The kernel's arguments as the one ``(batch, n)`` block the engine reads.

    A ``list[float]`` argument is ``(n,)`` or ``(batch, n)``; a ``float`` is ``()`` or
    ``(batch,)``, or a Python number. An argument without a batch axis is shared by
    every row -- weights beside per-sample data -- and broadcast here in torch, so the
    caller never copies it per sample. A fixed argument is no part of the block, and 0
    wide in it. Returns the block, each argument's width in it -- with the fixed
    arguments' values, a ``_Widths``, where the kernel has any -- and whether no argument
    had a batch axis, in which case the result drops its own.
    """
    kinds = _kinds(kernel)
    if len(args) != len(kinds):
        # shots_count was positional before these functions took *args, as it is not in
        # cudaq.observe; a trailing integer is almost certainly that, so say so.
        hint = (" A trailing integer is no longer read as shots_count: pass "
                "shots_count=... by keyword, as cudaq.observe takes it."
                if len(args) > len(kinds) and isinstance(args[-1], int)
                and not isinstance(args[-1], bool) else "")
        raise TypeError(
            f"{what}: kernel '{kernel.name}' takes {len(kinds)} argument(s), got "
            f"{len(args)}.{hint}"
        )
    if kinds == ("list",):
        # Every call this surface accepted before it took *args: nothing to lay out.
        params, single = _as_batch(args[0], 0, what)
        return params, (params.shape[1],), single
    fixed = None
    if "fixed" in kinds:
        # Asked once, here; the loop below asks it again only of an argument that is
        # neither a list[float] nor a tensor.
        if kinds.count("fixed") == len(kinds):
            raise TypeError(
                f"{what}: kernel '{kernel.name}' has no list[float] or float argument, so "
                f"nothing in it varies from row to row: its arguments are all fixed, one "
                f"value for every row. Call cudaq.observe, cudaq.get_state or cudaq.sample "
                f"on it, or give it a list[float] or float argument for the rows.")
        fixed = _fixed(kernel, args, kinds, what)

    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    if not tensors:
        raise TypeError(
            f"{what}: none of the list[float] and float arguments of kernel "
            f"'{kernel.name}' is a torch.Tensor, and at least one must be: a tensor is what "
            f"fixes the device and dtype the batch runs at."
        )
    ref = tensors[0]
    for a in tensors[1:]:
        if a.device != ref.device:
            raise ValueError(f"{what}: arguments are on {ref.device} and {a.device}; "
                             f"a batch runs on one device.")
        if a.dtype != ref.dtype:
            # torch.cat would promote quietly, and the batch would run at a precision
            # one of the arguments never asked for.
            raise TypeError(f"{what}: arguments are {ref.dtype} and {a.dtype}; pass them "
                            f"at one dtype rather than have one widened to match.")

    blocks, widths, batch = [], [], None
    for i, (a, kind) in enumerate(zip(args, kinds)):
        if kind == "list":
            block, single = _as_batch(a, i, what)
            batched = not single
        elif isinstance(a, torch.Tensor):
            # A float's: a tensor given for a fixed argument was refused above.
            if a.dim() not in (0, 1):
                raise ValueError(f"{what}: argument {i} is float, so it must be () or "
                                 f"(batch,); got {tuple(a.shape)}.")
            block, batched = (a.unsqueeze(1), True) if a.dim() == 1 else (a.reshape(1, 1), False)
        elif kind == "fixed":
            widths.append(0)  # no part of the block
            continue
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            block, batched = torch.full((1, 1), float(a), dtype=ref.dtype,
                                        device=ref.device), False
        else:
            raise TypeError(f"{what}: argument {i} is float, so it must be a number or "
                            f"a torch.Tensor, got {type(a).__name__}.")
        if batched:
            if batch is None:
                batch = block.shape[0]
            elif block.shape[0] != batch:
                raise ValueError(f"{what}: argument {i} has batch {block.shape[0]} where "
                                 f"an earlier one has {batch}.")
        blocks.append((block, batched))
        widths.append(block.shape[1])
    rows = 1 if batch is None else batch
    # One block -- a list[float] beside fixed arguments -- is the block, copied by no cat.
    flat = blocks[0][0] if fixed is not None and len(blocks) == 1 else torch.cat(
        [b if batched else b.expand(rows, -1) for b, batched in blocks], dim=1)
    return flat, tuple(widths) if fixed is None else _Widths(widths, fixed), batch is None


# ----------------------------------------------------------------- observables --

def _pauli_terms(hamiltonian) -> tuple[list[PauliString], float]:
    """A CUDA-Q spin operator as Pauli strings plus its identity constant."""
    import cudaq

    terms: list[PauliString] = []
    constant = 0.0
    # A single-term operator iterates over its Pauli *factors* rather than its terms;
    # the coercion makes both shapes iterate the same way.
    for term in cudaq.SpinOperator(hamiltonian):
        coeff = complex(term.evaluate_coefficient())
        if abs(coeff.imag) > 1e-12:
            raise ValueError(
                f"cuqml.observe_batch: expected a Hermitian observable, but a term carries "
                f"the complex coefficient {coeff}."
            )
        if term.is_identity():
            constant += coeff.real
            continue
        factors = [(basis, qubit)
                   for basis, qubit in zip(term.get_pauli_word(), term.degrees)
                   if basis != "I"]
        terms.append(PauliString(factors, coeff.real))
    return terms, constant


def _require_differentiable(params: torch.Tensor, what: str, why: str,
                            alternative: str = "") -> None:
    """Refuse grad-carrying parameters where the result cannot carry a gradient.

    Handing back a detached tensor instead is the failure this exists to prevent: torch
    reports it much later as "element 0 of tensors does not require grad", from a call
    site that has nothing to do with the cause. A float or complex result is the case that
    misleads -- it looks differentiable -- but an integer one is refused on the same rule,
    so that a caller does not have to know which dtype a surface happens to return to find
    out whether it can be trained through.

    A dual tensor asks for the same derivative by forward mode, and is refused on the same
    rule: the result would carry no tangent, which nothing reports at all. ``alternative``,
    the way to a derivative, is then reverse mode's to take, and says so; and the refusal
    is a ``NotImplementedError``, the ``RuntimeError`` torch refuses a dual with itself.
    """
    if params.requires_grad:
        kind, asked, how, plain = RuntimeError, "requires grad", "", "params.detach()"
    elif torch.autograd.forward_ad.unpack_dual(params).tangent is not None:
        kind, asked = NotImplementedError, "is a dual tensor, asking for one by forward-mode AD"
        how = ", by reverse mode: .backward() or torch.autograd.grad"
        plain = "its primal, torch.autograd.forward_ad.unpack_dual(params).primal,"
    else:
        return
    fix = f"{alternative}{how}. " if alternative else ""
    raise kind(
        f"{what}: {why}, so the result carries no gradient, but params {asked}. "
        f"{fix}Pass {plain} if the value is all you need."
    )


def _require_observable(program: _Program, kernel, widths: tuple[int, ...],
                        what: str) -> None:
    """Refuse a measured kernel, as ``cudaq.observe`` does, with its own message; and,
    by name, one whose measurement is in a kernel it calls.

    An expectation value is defined on the state the circuit produces, so CUDA-Q rules a
    kernel that measures out rather than picking a reading for it. Accepting it here
    would answer a question ``cudaq.observe`` declines to answer. Its check is asked of
    the kernel it is handed alone, and passes a measurement in a kernel that one calls,
    which ``cudaq.observe`` then collapses call by call: an expectation here would be
    that of the circuit with nothing collapsed. Such a measurement is refused where it
    runs, as capture records it, whatever its outcome changes; one that never runs, CUDA-Q
    answers as if it were not there, and so is the kernel answered here.
    """
    if program.measurement is not None:
        raise RuntimeError(program.measurement)
    _ask(program, kernel, widths)
    if program.called_measures:
        raise NotImplementedError(
            f"{what}: kernel '{kernel.name}' {_calling(program.called_measures)}: capture, "
            f"run as cudaq.get_state runs the kernel, records a measurement there. "
            f"cudaq.observe's check is asked of '{kernel.name}' alone and does not see it, "
            f"and an expectation is of a state no measurement collapsed: this one would be "
            f"that of the circuit with nothing collapsed. Pass a kernel without the "
            f"measurement.")


def _measures(program: _Program, kernel) -> str:
    """Why ``get_state_batch`` reads the kernel as one that measures, in words true of it:
    of one whose measurement a captured value or a fixed argument switches off, too, which
    CUDA-Q's check reads as it is written, and which ``cudaq.get_state`` then runs without
    collapsing a thing. A kernel with fixed arguments is told of those, and of a captured
    value beside them where it captured one."""
    if program.measurement is not None:
        fixed = _kinds(kernel).count("fixed")
        who = ("a captured value" if not fixed else
               "a fixed argument or a captured value"
               if program.bound is None or len(program.bound) > fixed else "a fixed argument")
        return (f"this kernel measures -- as CUDA-Q's check reads it, as it is written: a "
                f"branch that {who} switches off is read with the rest --")
    if program.called_measures:
        return f"this kernel {_calling(program.called_measures)},"
    return "this kernel measures, as capture ran it,"


def _require_no_collapse(program: _Program, what: str, alternative: str,
                         why: str = "There is no single circuit to run or "
                                    "differentiate") -> None:
    """Refuse a kernel that resets a qubit part-way through, saying ``why``.

    A reset is neither linear nor unitary, so it has no place in a circuit that is run
    once and differentiated, which is ``why`` an expectation refuses it. Sampling carries
    one -- it draws an outcome per row and projects -- and ``get_state_batch``, which
    carries a measurement so, carries no reset. Returning the uncollapsed answer instead
    would be a wrong result with no error attached to it.
    """
    if not program.collapses:
        return
    kind, qubit = program.collapses[0]
    raise NotImplementedError(
        f"{what}: this kernel applies {kind} to qubit {qubit} part-way through, which "
        f"collapses the state. {why}, so {alternative} on the cuqml target is what "
        f"handles it -- that path executes the kernel rather than capturing it."
    )


def _evolve(program: _Program, theta: torch.Tensor,
            dtype: torch.dtype) -> state.BatchedStateVector:
    """Every row of ``theta`` run through ``program`` on the state vector: each segment's
    circuit, and between two the collapse that stands there, a draw per row from the
    seeded generator -- a reset, or a measurement. A collapse has no gradient, so the
    callers run this under ``torch.no_grad()``."""
    sv = None
    for k, segment in enumerate(program.segments):
        a, b = program.slot_spans[k]
        angles = theta[:, a:b] if b > a else None
        if sv is None:
            sv = segment.forward(angles, theta.shape[0], dtype=dtype)
        else:
            segment.forward_inplace(sv, angles)
        if k < len(program.collapses):
            kind, qubit = program.collapses[k]
            if kind == "reset":
                state.reset_qubit(sv, qubit, generator=_bridge.generator())
            else:
                state.collapse_qubit(sv, qubit, generator=_bridge.generator())
    return sv


def _term_values(program: _Program, theta: torch.Tensor, terms: list, dtype: torch.dtype,
                 diff_method: str, what: str) -> torch.Tensor:
    """``(batch, n_terms)``: each term's coefficient times its expectation, differentiable
    in ``theta``, from the engine ``program`` was built for."""
    if program.method != "tn":
        return execute(theta, program.compiled, terms, dtype=dtype, diff_method=diff_method,
                       shift_rules=program.shift_rules, what=what)
    require_diff_method(diff_method)
    network = program.compiled
    if diff_method == "adjoint":
        # Reverse mode through the contractions: one backward pass for every parameter,
        # and the one gradient here that can be differentiated again.
        return network.expectations(theta, terms, what)
    return ShiftFunction.apply(theta, partial(network.expectations, terms=terms, what=what),
                               partial(network.largest_batch, terms, theta.dtype, what),
                               program.shift_rules, what)


def _sampled_expectation(theta: torch.Tensor, program: _Program, terms: list,
                         constant: float, shots_count: int,
                         dtype: torch.dtype) -> torch.Tensor:
    """``<H>`` estimated from ``shots_count`` measurements of each term.

    A Pauli string has eigenvalues +-1, so the parity of N measurements of one is exactly
    ``Binomial(N, (1 + <P>) / 2)``. Drawing from that around the exact ``<P>`` the engine
    already computes is therefore the SAME distribution as rotating the term into the Z
    basis and sampling it -- an identity, not an approximation -- for the cost of one
    draw rather than a rotated state and a sample per term.

    Two properties of ``cudaq.observe`` this reproduces, both measured rather than
    assumed. Every term is given the FULL shot budget independently: CUDA-Q does not
    group commuting terms, so ``Z0``, ``Z1`` and ``Z0Z1`` each get their own N. And the
    identity term carries no noise, so ``constant`` is added outside the draw.
    """
    # Unit coefficients so `execute` returns <P> itself. Dividing the coefficient back
    # out afterwards would be a zero-division on any term the caller weighted at zero.
    unit = [PauliString(t.ops, 1.0) for t in terms]
    coeffs = torch.tensor([t.coeff for t in terms],
                          device=theta.device, dtype=dtype)

    with torch.no_grad():
        p = _term_values(program, theta, unit, dtype, "adjoint", "cuqml.observe_batch")
        # A Pauli expectation cannot leave [-1, 1]. fp32 rounding puts it a few 1e-7
        # outside; anything further is a broken state, and clamping it would hide that.
        stray = float((p.abs() - 1.0).max())
        if stray > 1e-3:
            raise RuntimeError(
                f"cuqml.observe_batch: a Pauli term's expectation came out {stray:.3e} "
                f"beyond [-1, 1], which is too far to be rounding. The state is not "
                f"normalised, so there is no shot distribution to draw from."
            )
        p = p.clamp(-1.0, 1.0)
        counts = torch.full_like(p, float(shots_count))
        ones = torch.binomial(counts, (1.0 + p) / 2.0,
                              generator=_bridge.generator())
        return (coeffs * (2.0 * ones / shots_count - 1.0)).sum(dim=1) + constant


# ------------------------------------------------------------------- results --
#
# What the two batched readouts hand back: a torch.Tensor carrying the accessors its
# CUDA-Q counterpart has. `__torch_function__` is disabled on both, which is what makes
# them free -- an op on one returns a plain Tensor at plain-Tensor speed (measured: 0.78
# us to index against 0.73 for a bare tensor, where the default subclass dispatch costs
# 2.74), and autograd is untouched, so `get_state_batch(...).sum().backward()` still
# reaches the parameters. The accessors therefore live on what the function returned
# rather than on every slice of it, which is the right place for them anyway.


def _require_global_register(name: str, what: str) -> None:
    """cuqml has one measurement register, so any other name is a request it cannot honour."""
    if name != "__global__":
        raise ValueError(
            f"cuqml.{what}: cuqml has no named measurement registers -- a kernel's "
            f"measured qubits are one flat list -- so '__global__' is the only value "
            f"there is; got {name!r}. Ignoring it would answer a different question."
        )


def _basis_bits(arg, n_qubits: int, what: str = "cuqml.get_state_batch") -> list[int]:
    """A computational basis state as its bits, qubit ``i``'s at ``[i]``.

    Least-significant-first: ``arg[i]`` is qubit ``i``, so ``[0, 1, 0, 1]`` is index 10,
    and the string ``'10'`` sets qubit 0. See ``BatchState.amplitude`` for how that sits
    beside the keys ``cudaq.sample`` prints and the integers ``sample_batch`` packs.

    Shared by every amplitude accessor, the state vector's and the tensor network's,
    rather than written twice: two copies of a bit convention are two chances for them to
    disagree.

    A bit is the character ``'0'`` or ``'1'`` in a string, and the integer 0 or 1 in a
    sequence -- an int, a NumPy integer, an integer tensor of one element, or a bool of any
    of those kinds. Anything else is refused rather than read: ``int`` would take ``'01'``,
    ``' 1'`` or ``0.7`` for a bit, and hand back a plausible amplitude of the wrong basis
    state.
    """
    if isinstance(arg, str):
        bits = [{"0": 0, "1": 1}.get(c) for c in arg]
    else:
        try:
            items = list(arg)
        except TypeError:
            raise TypeError(
                f"{what}: a basis state is a string of bits or a sequence of them; got "
                f"{arg!r}.") from None
        bits = []
        for b in items:
            try:
                bits.append(operator.index(b))
            except TypeError:   # a NumPy or torch bool has no __index__, and is a bit all the same
                bits.append(int(b) if str(getattr(b, "dtype", "")) in ("bool", "torch.bool")
                            else None)
    if len(bits) != n_qubits:
        raise ValueError(
            f"{what}: the state has {n_qubits} qubit(s), so a basis state has that many "
            f"bits; got {len(bits)}."
        )
    if any(b not in (0, 1) for b in bits):
        raise ValueError(f"{what}: a basis state is bits, each '0' or '1' in a string or "
                         f"the integer 0 or 1; got {arg!r}.")
    return bits


def _basis_index(arg, n_qubits: int) -> int:
    """A computational basis state as an index into the amplitudes: its bits, qubit
    ``i``'s worth ``2**i``."""
    return sum(b << i for i, b in enumerate(_basis_bits(arg, n_qubits)))


def _basis_list(basis_states, n_qubits: int) -> list[list[int]]:
    """``amplitudes``' basis states as their bits -- refused by name where they are not a
    sequence of basis states: one string is one basis state, not several, and none asks
    for nothing. Shared by both targets' accessors."""
    if isinstance(basis_states, str):
        raise TypeError(
            f"cuqml.get_state_batch: amplitudes() takes a sequence of basis states, as "
            f"cudaq.State.amplitudes does; got the one string {basis_states!r}. Pass "
            f"[{basis_states!r}] for that basis state alone, or use amplitude().")
    states = list(basis_states)
    if not states:
        raise ValueError(
            "cuqml.get_state_batch: amplitudes() needs at least one basis state; "
            "got an empty sequence. Pass one, or use amplitude() for a single one.")
    return [_basis_bits(s, n_qubits) for s in states]


class BatchSampleResult(torch.Tensor):
    """``sample_batch``'s outcomes, with ``cudaq.SampleResult``'s accessors on them.

    Batched throughout: where ``cudaq.SampleResult`` answers for one experiment, this
    answers for each row, since a row IS an experiment. A 1-D result -- what a single
    parameter vector gives -- answers once, matching the CUDA-Q call exactly.
    """

    __torch_function__ = torch._C._disabled_torch_function_impl

    #: The qubits the kernel measured, in CUDA-Q's order: ``_measured[0]`` is the most
    #: significant bit of each packed outcome, which is the order ``cudaq.sample`` prints.
    _measured: tuple = ()

    def _rows(self) -> torch.Tensor:
        return self if self.dim() == 2 else self.unsqueeze(0)

    def most_probable(self, register_name: str = "__global__"):
        """The bitstring measured most frequently, per row.

        ``(batch,)`` rows give a list of ``batch`` bitstrings; a 1-D result gives one
        ``str``, as ``cudaq.SampleResult.most_probable`` does.
        """
        _require_global_register(register_name, "sample_batch")
        width = len(self._measured)
        out = []
        for row in self._rows():
            values, counts = torch.unique(row, return_counts=True)
            out.append(format(int(values[int(counts.argmax())]), f"0{width}b"))
        return out if self.dim() == 2 else out[0]

    def count(self, bitstring: str, register_name: str = "__global__"):
        """How many times ``bitstring`` was observed, per row.

        ``(batch,)`` int64 for a batched result, a plain ``int`` for a 1-D one.
        """
        _require_global_register(register_name, "sample_batch")
        width = len(self._measured)
        if len(bitstring) != width or set(bitstring) - {"0", "1"}:
            raise ValueError(
                f"cuqml.sample_batch: the kernel measured {width} qubit(s), so a "
                f"bitstring is {width} characters of 0 and 1; got {bitstring!r}."
            )
        counts = (self._rows() == int(bitstring, 2)).sum(dim=1)
        return counts if self.dim() == 2 else int(counts[0])

    def expectation(self, register_name: str = "__global__"):
        """The parity expectation of the measured bitstrings, per row.

        ``cudaq.SampleResult.expectation``'s quantity: ``+1`` for an outcome with an even
        number of 1s and ``-1`` for an odd one, averaged over the shots. ``(batch,)``
        float for a batched result, a plain ``float`` for a 1-D one, as that call gives.

        ``expectation_z`` is deliberately absent: CUDA-Q deprecates that spelling in
        favour of this one, so adding it would carry a deprecation across on purpose.
        """
        _require_global_register(register_name, "sample_batch")
        rows = self._rows()
        # XOR-fold the measured bits into a parity. Width is at most 63 (pack_bits
        # refuses more), so this is a short host loop over whole-tensor ops rather than
        # anything per shot.
        parity = torch.zeros_like(rows)
        for bit in range(len(self._measured)):
            parity ^= (rows >> bit) & 1
        values = (1.0 - 2.0 * parity.to(torch.float32)).mean(dim=1)
        return values if self.dim() == 2 else float(values[0])

    def get_marginal_counts(self, marginal_indices, *,
                            register_name: str = "__global__") -> "BatchSampleResult":
        """The same outcomes, restricted to a subset of the measured qubits.

        ``marginal_indices`` are positions in the bitstring, and they are SORTED before
        use -- measured, ``cudaq.SampleResult.get_marginal_counts([2, 0])`` returns
        exactly what ``[0, 2]`` returns, so a reordering is not a request to permute.

        Returns the same type, so ``.count()`` and ``.most_probable()`` compose on it.
        """
        _require_global_register(register_name, "sample_batch")
        width = len(self._measured)
        idx = sorted({int(i) for i in marginal_indices})
        if not idx or idx[0] < 0 or idx[-1] >= width:
            raise ValueError(
                f"cuqml.sample_batch: marginal_indices are positions among the "
                f"{width} measured qubit(s); got {list(marginal_indices)!r}."
            )
        # Bit j of a packed outcome sits at 2**(width - 1 - j), because _measured[0] is
        # the most significant -- the same convention core.sampling.pack_bits writes in.
        packed = torch.zeros_like(torch.as_tensor(self))
        for position, j in enumerate(idx):
            packed |= ((torch.as_tensor(self) >> (width - 1 - j)) & 1) \
                << (len(idx) - 1 - position)
        out = packed.as_subclass(BatchSampleResult)
        out._measured = tuple(self._measured[j] for j in idx)
        return out


class BatchState(torch.Tensor):
    """``get_state_batch``'s amplitudes, with ``cudaq.State``'s accessor on them."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    _n_qubits: int = 0

    def amplitude(self, arg, /):
        """The amplitude of one computational basis state, per row.

        ``arg`` is least-significant-first, as ``cudaq.State.amplitude`` is: ``arg[i]``
        is qubit ``i``, so ``[0, 1, 0, 1]`` is index 10. A string reads the same way --
        ``'10'`` sets qubit 0 -- and so does a key ``cudaq.sample`` prints by default, so
        the key of a kernel that measures every qubit names its own basis state here. Under
        ``explicit_measurements=True`` a key reads the qubits in the order the ``mz`` calls
        ran, there and from ``sample_batch`` alike, so it names its basis state only where
        they ran in ascending order. The integers run the OPPOSITE way: ``sample_batch``
        packs the qubit its key reads first -- qubit 0, by default -- into an outcome's most
        significant bit and the state's index holds qubit 0 in its least, so an outcome is
        not an index into the state. Matching each CUDA-Q call where it sits is the whole
        point of both.

        Returns ``(batch,)`` complex, **differentiable**, where ``cudaq.State.amplitude``
        returns a plain Python complex with nothing behind it. A 1-D result gives a
        0-dim tensor rather than that complex -- the one place these accessors do not
        collapse to their CUDA-Q type, because a Python scalar would drop the gradient
        that is the whole reason this returns a tensor.
        """
        return torch.as_tensor(self)[..., _basis_index(arg, self._n_qubits)]

    def amplitudes(self, basis_states, /):
        """The amplitudes of several basis states at once, per row.

        ``basis_states`` is a sequence of whatever ``amplitude`` takes, and both of the
        spellings ``cudaq.State.amplitudes`` accepts work here too: ``['01', '10']`` and
        ``[[1, 0], [0, 1]]`` name the same pair.

        Returns ``(batch, len(basis_states))`` complex, **differentiable**; a 1-D result
        gives ``(len(basis_states),)``. Like ``amplitude`` and unlike
        ``cudaq.State.amplitudes``, this stays a tensor rather than becoming a Python
        list of complex -- a list has nowhere to keep the gradient.
        """
        out = torch.as_tensor(self)
        index = torch.tensor([sum(b << i for i, b in enumerate(bits))
                              for bits in _basis_list(basis_states, self._n_qubits)],
                             dtype=torch.long, device=out.device)
        return out[..., index]

    def to_numpy(self):
        """The amplitudes as a NumPy array, as ``cudaq.State.to_numpy`` gives.

        ``(batch, 2**n)`` complex64, or ``(2**n,)`` for a 1-D result. Detached and copied
        to the host, since NumPy can do neither -- so alone among these accessors this
        one ENDS the autograd edge instead of carrying it. It is for leaving torch;
        inside a model the tensor itself is already what a layer consumes.
        """
        return torch.as_tensor(self).detach().cpu().numpy()


class BatchNetworkState:
    """``get_state_batch``'s answer on cuqml-tensornet: a state none of whose amplitudes is
    held, as ``cudaq.State`` is on CUDA-Q's ``tensornet``.

    ``amplitude`` and ``amplitudes`` are ``BatchState``'s and answer as they do -- per
    row, least-significant-first, differentiable in the kernel's arguments -- but each
    call is a contraction: the basis states asked for are closed onto the circuit, every
    one of them and every row in one. The angles are the call's, taken when
    ``get_state_batch`` was, as ``cudaq.get_state``'s are -- and so is the absence of a
    noise model: one set afterwards does not reach a state already taken, as it does not
    reach ``tensornet``'s. What needs all ``2**n`` amplitudes at once -- ``to_numpy``, or
    the state as a tensor or an array -- is what a tensor network exists not to hold, so
    it is refused by name, as ``tensornet``'s ``to_numpy`` is.
    """

    def __init__(self, network: Network, theta: torch.Tensor, n_qubits: int,
                 single: bool) -> None:
        self._network, self._theta = network, theta
        self._n_qubits, self._single = n_qubits, single

    def amplitude(self, arg, /):
        """The amplitude of one computational basis state, per row, as
        ``BatchState.amplitude`` gives it: ``(batch,)`` complex, or 0-dim for a 1-D
        result."""
        return self.amplitudes([arg])[..., 0]

    def amplitudes(self, basis_states, /):
        """The amplitudes of several basis states at once, per row, as
        ``BatchState.amplitudes`` gives them: ``(batch, len(basis_states))`` complex, or
        ``(len(basis_states),)`` for a 1-D result -- all of them one contraction."""
        # Kept on the host, where the call's key is read from them: on the GPU, reading
        # them back would wait for every launch queued before it.
        bits = torch.tensor(_basis_list(basis_states, self._n_qubits), dtype=torch.long)
        out = self._network.amplitudes(self._theta, bits, "cuqml.get_state_batch")
        return out[0] if self._single else out

    def to_numpy(self):
        """Refused, as CUDA-Q's ``tensornet`` refuses it: it needs every amplitude."""
        raise self._refusal("to_numpy()")

    def __array__(self, *args, **kwargs):
        raise self._refusal("a NumPy array of it")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        raise cls._refusal(f"torch.{getattr(func, '__name__', func)} on it")

    @staticmethod
    def _refusal(asked: str) -> RuntimeError:
        return RuntimeError(
            f"cuqml.get_state_batch: {asked} needs every one of the state's 2**n "
            f"amplitudes, and on cuqml-tensornet the state holds none -- they are what a "
            f"tensor network avoids. amplitude(...) and amplitudes([...]) contract the "
            f"basis states asked for; for the whole state, select the state vector with "
            f'cudaq.set_target("cuqml").')


# --------------------------------------------------------------- public surface --

def observe_batch(kernel, hamiltonian, *args, shots_count: int = 0,
                  diff_method: str = "adjoint") -> torch.Tensor:
    """Expectation values of ``hamiltonian``, differentiable in the kernel's arguments.

        params = torch.randn(batch, n, device="cuda", requires_grad=True)
        cuqml.observe_batch(ansatz, hamiltonian, params).sum().backward()

    ``args`` are the kernel's own, in its own order, as ``cudaq.observe`` takes them:
    ``observe_batch(kernel, h, x, w)`` for ``kernel(x: list[float], w: list[float])``.
    A ``list[float]`` is ``(n,)`` or ``(batch, n)`` and a ``float`` is ``()``,
    ``(batch,)`` or a number; an argument without a batch axis is shared by every row.
    If none has one the result is a scalar, otherwise ``(batch,)``. The whole batch
    differentiates in one adjoint sweep, rather than the ``2 * n_params * batch``
    circuit evaluations parameter shift would need.

    An ``int``, ``bool``, ``list[int]``, ``list[bool]``, ``cudaq.pauli_word``,
    ``list[cudaq.pauli_word]``, ``complex`` or ``list[complex]`` argument is a fixed
    argument: one plain value, as ``cudaq.observe`` takes it, for every row. The circuit
    is captured at that value, and kept for it; it takes no gradient, and a tensor for it
    is refused. An argument of any other type is refused by name.

    ``shots_count`` carries ``cudaq.observe``'s meaning, including its default: any
    non-positive value is the exact expectation, and a positive value is an estimate from
    that many measurements of each term. Note this is the opposite sense to
    ``sample_batch``'s ``shots_count``,
    which is a real shot count with no exact mode -- both match the CUDA-Q call they sit
    beside. Every row draws independently, so R identical rows give R independent
    estimates from ONE execution of the circuit, where ``cudaq.observe`` needs R calls.

    An estimate has no gradient, so asking for one on parameters that require grad is
    refused rather than silently answered with a tensor that cannot be differentiated.

    Shots do not make this cheaper. The exact value is computed and the sampling noise
    added to it, so ``shots_count > 0`` costs marginally more than the default: on a
    simulator shots buy fidelity to a device's readout, not speed.

    ``diff_method`` selects how the gradient is taken. Both are exact and return the same
    number; they differ in cost and in what they correspond to:

    - ``"adjoint"`` (default) -- one reverse sweep for the whole batch.
    - ``"parameter-shift"`` -- the algorithm a device runs, at ``2`` evaluations per
      parameter (``4`` for a controlled rotation, whose generator has three distinct
      eigenvalues). The shift dimension folds into the batch, so this is ONE execution at
      batch ``B*E`` rather than ``B*E`` executions, which is what ``cudaq.gradients``
      costs on this target.

    Note it differs from ``cudaq.gradients.ParameterShift`` on a rotation under controls
    -- ``crx``/``cry``/``crz``, ``rx``/``ry``/``rz`` under more, and the first angle of a
    controlled ``u3``: that class applies the two-term rule to every gate, which is wrong
    for those, by up to 4.9e-02 under one control. This uses the four-term rule there,
    agreeing with the adjoint sweep and with ``cudaq.gradients.CentralDifference``.

    Either arrives through reverse mode -- ``.backward()``, ``torch.autograd.grad`` -- and
    forward-mode AD is refused wherever it would come back without its tangent.

    A second derivative -- ``torch.autograd.functional.hessian``, or a gradient taken with
    ``create_graph=True`` and differentiated again -- is taken by reverse mode on
    ``cuqml-tensornet``, ``"adjoint"`` there. The state vector's adjoint sweep and
    parameter shift compute a gradient once, outside autograd's graph, and refuse by name
    to have it differentiated again rather than answer with zeros.
    """
    if not isinstance(shots_count, int) or isinstance(shots_count, bool):
        raise ValueError(
            f"cuqml.observe_batch: shots_count must be an integer, where any "
            f"non-positive value means the exact expectation; got {shots_count!r}."
        )
    # CUDA-Q reads ANY non-positive shots_count as exact -- measured on 0.15.0 and 0.16.0,
    # where 0, -1 and -5 all return the exact value -- and this target's own plugin agrees:
    # nvqir_cuqml.cpp's sample() takes the exact path on `if (shots <= 0)`. Normalising
    # here is what stops this function contradicting the plugin it sits on top of.
    shots_count = max(shots_count, 0)
    if isinstance(hamiltonian, (list, tuple)):
        # cudaq.observe answers a list of operators with a list. Taking one here would be
        # a second form of this call, and the layer already returns several from one sweep.
        raise TypeError(
            f"cuqml.observe_batch: hamiltonian is a {type(hamiltonian).__name__} of "
            f"{len(hamiltonian)} operator(s), and one operator gives one value per row. "
            f"cuqml.TorchLayer(kernel, ..., observables=[...]) returns a column per "
            f"operator from one sweep, or call observe_batch once per operator."
        )
    params, widths, single = _flatten(kernel, args, "cuqml.observe_batch")
    if shots_count:
        _require_differentiable(
            params, "cuqml.observe_batch",
            f"shots_count={shots_count} gives a sampled estimate",
            "Use shots_count=0, the default, to differentiate")
    method, dtype = _target("cuqml.observe_batch")
    _require_target_dtype(params, dtype, "cuqml.observe_batch")
    _require_cuda(params, dtype, "cuqml.observe_batch")
    program = _program(kernel, params, widths, dtype, method, "cuqml.observe_batch",
                       observed=True)
    _require_observable(program, kernel, widths, "cuqml.observe_batch")
    _require_no_collapse(program, "cuqml.observe_batch", "cudaq.observe")
    terms, constant = _pauli_terms(hamiltonian)
    theta = _angles(program, params)

    if terms and shots_count:
        out = _sampled_expectation(theta, program, terms, constant,
                                   shots_count, dtype)
    elif terms:
        values = _term_values(program, theta, terms, dtype, diff_method,
                              "cuqml.observe_batch")
        out = values.sum(dim=1) + constant
    else:
        # A constant observable still gets an autograd edge, with the zero gradient it
        # genuinely has, so a caller's backward() behaves as it does for any other.
        out = theta.sum(dim=1) * 0.0 + constant
    return out[0] if single else out


def get_state_batch(kernel, *args) -> torch.Tensor | BatchNetworkState:
    """The circuit's state vector, differentiable in the kernel's arguments.

        psi  = cuqml.get_state_batch(ansatz, params)      # (batch, 2**n) complex, on GPU
        loss = classical_net(torch.view_as_real(psi).flatten(1)).sum()
        loss.backward()                                # gradients reach params

    ``args`` are the kernel's own, as ``cudaq.get_state`` takes them; see
    ``observe_batch`` for their shapes, and for fixed arguments. With no batch axis on
    any of them the result is ``(2**n,)``, otherwise ``(batch, 2**n)``.
    The state stays a GPU tensor with its autograd edge intact, so a classical layer can
    consume it without a host round-trip.

    Amplitudes match ``cudaq.get_state`` exactly, not merely up to a global phase.

    The result carries ``cudaq.State``'s ``amplitude(basis_state)`` accessor, answering
    per row and staying differentiable, where ``cudaq.State.amplitude`` returns a plain
    Python complex. It is an ordinary tensor otherwise.

    A kernel that measures is run as ``cudaq.get_state`` runs it: each measured qubit
    collapses where the kernel measures it, a Born-rule draw per row, and the gates after
    it run on what is left. Every row is then a state ``cudaq.get_state`` returns for it,
    at the frequency it returns it, and R identical rows are R independent calls. A
    measurement that the values of the kernel's fixed arguments, or of what it captured,
    switch off is not run, as ``cudaq.get_state`` does not run it. A projection has no
    gradient, so parameters that require grad are refused rather than answered with a
    state that cannot be differentiated.

    On ``cuqml-tensornet`` no amplitude is held -- ``2**n`` of them are what a tensor
    network avoids -- so the result is a ``BatchNetworkState``, as ``cudaq.get_state`` on
    CUDA-Q's ``tensornet`` is a state whose amplitudes are contracted when asked for:
    ``amplitude`` and ``amplitudes`` answer as above, batched and differentiable, each
    call one contraction of the basis states it names, and what needs the whole state is
    refused by name. So is a kernel that measures, in it or in a kernel it calls, there
    being no state there to collapse.
    Those amplitudes can be differentiated twice. The state vector's are differentiated
    once, by its adjoint sweep, and a second derivative of them is refused by name.
    """
    params, widths, single = _flatten(kernel, args, "cuqml.get_state_batch")
    method, dtype = _target("cuqml.get_state_batch")
    _require_target_dtype(params, dtype, "cuqml.get_state_batch")
    _require_cuda(params, dtype, "cuqml.get_state_batch")
    program = _program(kernel, params, widths, dtype, method, "cuqml.get_state_batch")
    _require_no_collapse(program, "cuqml.get_state_batch", "cudaq.get_state",
                         "This call carries no reset")
    _ask(program, kernel, widths)
    if method == "tn":
        if program.measures:
            raise NotImplementedError(
                f"cuqml.get_state_batch: {_measures(program, kernel)} and cudaq.get_state "
                f"may hand back the state a measurement collapses it to, and "
                f"cuqml-tensornet holds no state to collapse. The state vector does, one "
                f"draw per row: "
                f'cudaq.set_target("cuqml").')
        return BatchNetworkState(program.compiled, _angles(program, params),
                                 program.n_qubits, single)
    if program.measures:
        _require_differentiable(params, "cuqml.get_state_batch",
                                f"{_measures(program, kernel)} and the state it returns "
                                f"may be a random projection")
        program = _program(kernel, params, widths, dtype, method, "cuqml.get_state_batch",
                           collapsing=True)
    theta = _angles(program, params)

    memory.require(program.n_qubits, theta.shape[0], dtype.itemsize,
                   memory.GET_STATE, "cuqml.get_state_batch")

    if program.measures:
        # `cudaq.get_state` EXECUTES the kernel, so one that measures hands back a
        # POST-measurement state: a fresh Born-rule draw at each measurement on every
        # call, and here one per row, where the kernel measures.
        #
        # No autograd edge: a collapse is a random projection, and a gradient carried
        # through it would be a number with nothing behind it.
        with torch.no_grad():
            psi = _evolve(program, theta, dtype).to_complex()
    else:
        psi = StateFunction.apply(theta, program.compiled, dtype)
    if program.phase_coeffs is not None:
        # The phase the builders dropped depends on each row's angles, so it is restored
        # per row -- and differentiated with them, being part of the state.
        psi = psi * torch.exp(1j * (theta @ program.phase_coeffs)).unsqueeze(1)
    # A tensor still, with cudaq.State's accessor on it; see BatchState for why that
    # costs nothing and keeps the autograd edge.
    out = (psi[0] if single else psi).as_subclass(BatchState)
    out._n_qubits = program.n_qubits
    return out


def sample_batch(kernel, *args, shots_count: int = 1000,
                 explicit_measurements: bool = False) -> torch.Tensor:
    """Measurement outcomes for a batch of parameter vectors.

        out = cuqml.sample_batch(ansatz, params)          # (batch, shots_count) int64
        values, counts = out[0].unique(return_counts=True)   # row 0's histogram

    ``args`` are the kernel's own, as ``cudaq.sample`` takes them; see ``observe_batch``
    for their shapes, and for fixed arguments. With no batch axis on any of them the
    result is ``(shots_count,)``, otherwise ``(batch, shots_count)``. One state is built
    per row and every shot is drawn from it, so a batch costs one execution of the
    circuit -- or as few as hold it -- rather than ``batch`` of them.

    A batch whose states the GPU cannot hold at once runs in slices of as many rows as it
    can, and is refused, by name, only where not even one row fits: its states, or its
    shots beside them and the whole result. Slicing shows in one place, a seeded draw
    (``cudaq.set_random_seed``): a call that fits at once repeats byte for byte, and one
    run in slices repeats only where the memory free slices it the same way -- which what
    the first call leaves allocated, its own result while that is still held, can be
    enough to change -- and does not draw what it would whole.

    Each outcome is the measured bitstring packed into an integer with the kernel's
    LOWEST-INDEXED measured qubit in the most significant bit, which is the order CUDA-Q
    prints its keys in whatever order the ``mz`` calls ran in: ``format(int(v), f"0{k}b")``
    reproduces the key ``cudaq.sample`` would give, for the ``k`` qubits the kernel
    actually measured. A kernel measuring ``mz(q[0])`` yields 1-bit outcomes, one
    measuring ``mz(q)`` yields ``n``-bit ones.

    The result also carries ``cudaq.SampleResult``'s accessors -- ``most_probable``,
    ``count`` and ``get_marginal_counts`` -- answering per row, since a row is one
    experiment. It is an ordinary tensor otherwise: indexing, ``unique`` and the rest
    behave and cost exactly what they did.

    A kernel that resets a qubit part-way through gets **one trajectory per row**, all
    ``shots_count`` outcomes drawn from the state that collapse produced. That is what
    ``cudaq.sample`` does -- it draws every shot of one call from a single trajectory --
    so R identical rows give R independent trajectories, and one row gives one.

    ``explicit_measurements`` carries ``cudaq.sample``'s argument and its meaning: an
    outcome is then packed in the order the kernel's ``mz`` calls RAN, the first of them
    most significant, which is the key ``cudaq.sample(..., explicit_measurements=True)``
    gives -- after ``mz(q[4]); mz(q[1])`` qubit 4 leads, where by default qubit 1 does --
    and the accessors read that key. It is drawn where CUDA-Q draws it, before any later
    gate on a measured qubit. It changes nothing for a kernel that ends by measuring in
    ascending order, ``mz(q)``, and the ``(batch, shots_count)`` result is the ordered
    per-shot sequence either way. What a batch cannot give is refused by name instead. A
    kernel that collapses part-way through needs one trajectory PER SHOT, and this draws
    every shot of a row from that row's single trajectory -- which is exactly what lets
    one execution of the circuit serve a batch. A kernel that measures a qubit again, or
    measures on after a gate on one it has measured, has its key drawn by CUDA-Q in parts,
    each from the state where it stood. A kernel whose measurements are drawn before any
    gate has run leaves no circuit to batch. And a kernel with no ``mz`` is refused by
    ``cudaq.sample`` itself under the flag, in its own words.

    The result is discrete and carries no autograd edge.
    """
    if not isinstance(shots_count, int) or shots_count <= 0:
        raise ValueError(
            f"cuqml.sample_batch: shots_count must be a positive integer, got "
            f"{shots_count!r}."
        )
    params, widths, single = _flatten(kernel, args, "cuqml.sample_batch")
    _require_differentiable(params, "cuqml.sample_batch",
                            "a measurement outcome is discrete")
    method, dtype = _target("cuqml.sample_batch")
    _require_target_dtype(params, dtype, "cuqml.sample_batch")
    _require_cuda(params, dtype, "cuqml.sample_batch")
    program = _program(kernel, params, widths, dtype, method, "cuqml.sample_batch",
                       explicit=bool(explicit_measurements))
    if method == "tn":
        if program.collapses:
            kind, qubit = program.collapses[0]
            raise NotImplementedError(
                f"cuqml.sample_batch: this kernel applies {kind} to qubit {qubit} part-way "
                f"through, which collapses a state, and cuqml-tensornet holds none to "
                f"collapse. The state vector does, one trajectory per row: "
                f'cudaq.set_target("cuqml").')
        out = _network_samples(program, _angles(program, params), shots_count)
        result = (out[0] if single else out).as_subclass(BatchSampleResult)
        result._measured = tuple(program.measured)
        return result
    if explicit_measurements and program.collapses:
        kind, qubit = program.collapses[0]
        raise NotImplementedError(
            f"cuqml.sample_batch: explicit_measurements=True on a kernel that applies "
            f"{kind} to qubit {qubit} part-way through would need one trajectory per "
            f"shot, so that each shot carries its own mid-circuit outcome. This draws "
            f"every shot of a row from the one trajectory that row's collapse produced, "
            f"which is what lets one execution serve a batch. Use cudaq.sample(..., "
            f"explicit_measurements=True) on the cuqml target, which executes the kernel "
            f"per shot."
        )
    theta = _angles(program, params)
    batch = theta.shape[0]

    # Whole where the batch's states fit, which is all it was ever run as. In slices where
    # they do not, and refused, by the batch and the shots that were asked for, only where
    # not one row fits: its states, or its shots beside them and the whole result.
    chunk = memory.largest_chunk(memory.SAMPLE, program.n_qubits, batch, dtype.itemsize)
    sliced = chunk < batch
    if sliced:
        if chunk < 1:
            memory.require(program.n_qubits, batch, dtype.itemsize,
                           memory.SAMPLE, "cuqml.sample_batch")
        memory.require_shots(program.n_qubits, batch, shots_count, dtype.itemsize,
                             "cuqml.sample_batch")

    out = torch.empty(batch, shots_count, dtype=torch.int64, device=theta.device)
    if sliced:      # sized with the result held, beside what a row's shots hold as drawn
        chunk = memory.largest_chunk(memory.SAMPLE, program.n_qubits, batch,
                                     dtype.itemsize, shots_count * memory.SHOT)
    chunk = max(1, chunk)          # a row at a time is the smallest slice there is
    # No autograd: an outcome is discrete, so a graph over it would be built for
    # nothing. The dropped global phase is not restored either -- probabilities are
    # invariant under it, so the correction get_state_batch pays for has no effect here.
    with torch.no_grad():
        for lo in range(0, batch, chunk):
            hi = min(lo + chunk, batch)
            sv = _evolve(program, theta[lo:hi], dtype)
            draws = sampling.sample(sv.probabilities(), shots_count,
                                    generator=_bridge.generator())
            out[lo:hi] = sampling.pack_bits(draws, program.measured)
    result = (out[0] if single else out).as_subclass(BatchSampleResult)
    result._measured = tuple(program.measured)
    return result


def _network_samples(program: _Program, theta: torch.Tensor, shots: int) -> torch.Tensor:
    """``(batch, shots)`` tensor-network outcomes, packed as the state vector packs them.

    The packing is the surface's own -- one int64 per outcome, ``program.measured[0]``
    most significant -- so it holds 63 measured qubits, and a wider register is refused
    by name rather than wrapped into a sign bit.
    """
    k = len(program.measured)
    if k > 63:
        raise ValueError(
            f"cuqml.sample_batch: an outcome is packed into one int64, a bit to each "
            f"measured qubit, so at most 63 measured qubits fit; this kernel "
            f"measures {k}. cudaq.sample on cuqml-tensornet returns wider bitstrings.")
    with torch.no_grad():
        bits = program.compiled.sample(theta, program.measured, shots, _bridge.generator(),
                                       "cuqml.sample_batch")
    return sampling.pack_rows(bits)


# -------------------------------------------------------------------- nn.Module --

def _expectations(program: _Program, observables: list, theta: torch.Tensor,
                  dtype: torch.dtype, diff_method: str = "adjoint") -> torch.Tensor:
    """``(batch, n_obs)`` expectation values, from one forward and one adjoint sweep.

    Every observable's Pauli terms go into a single measurement list, because the engine
    already takes one: the circuit is visited once however many observables there are, and
    one adjoint is seeded from all of their cotangents together. Each observable is then
    the sum over its own contiguous span of that result.
    """
    terms: list[PauliString] = []
    spans: list[tuple[int, int, float]] = []
    for observable in observables:
        obs_terms, constant = _pauli_terms(observable)
        spans.append((len(terms), len(terms) + len(obs_terms), constant))
        terms.extend(obs_terms)

    if not terms:
        # Constant observables still get an autograd edge, with the zero gradient they
        # genuinely have, so a caller's backward() behaves as it does for any other.
        zero = theta.sum(dim=1) * 0.0
        return torch.stack([zero + constant for _lo, _hi, constant in spans], dim=1)

    values = _term_values(program, theta, terms, dtype, diff_method, "cuqml.TorchLayer")
    return torch.stack([values[:, lo:hi].sum(dim=1) + constant
                        for lo, hi, constant in spans], dim=1)


def _require_every_slot_used(program: _Program, n_inputs: int, n_weights: int) -> None:
    """Refuse a parameter vector the circuit does not read all of.

    The layer's contract is that ``theta`` is ``[inputs..., weights...]``, so a slot no
    gate reads means the two halves do not add up — an input width that does not match the
    kernel, most often. Left alone those columns take a zero gradient and train quietly
    and wrongly, which is the failure this makes loud.
    """
    keep = torch.ones_like(program.gather, dtype=torch.bool)
    if program.const_mask is not None:
        keep &= ~program.const_mask
    # A lifted slot gathers a computed value, past every argument column, so it marks
    # none as read; the columns its arithmetic reads are named in `lifted_columns`.
    used = set(program.gather[keep].tolist()) | set(program.lifted_columns)
    missing = sorted(set(range(n_inputs + n_weights)) - used)
    if not missing:
        return
    named = ", ".join(f"theta[{i}]" for i in missing[:6])
    if len(missing) > 6:
        named += f", ... ({len(missing)} in all)"
    raise ValueError(
        f"cuqml.TorchLayer: the kernel never reads {named}, but it was handed "
        f"{n_inputs + n_weights} parameters — {n_inputs} input(s) as "
        f"theta[0:{n_inputs}], then {n_weights} weight(s) as "
        f"theta[{n_inputs}:{n_inputs + n_weights}]. Those columns would take a zero "
        f"gradient and train quietly; check the input width and weight_shape against "
        f"the kernel."
    )


def _uniform_angles(weights: torch.Tensor) -> None:
    """The default initialisation: angles uniform on [0, 2*pi)."""
    torch.nn.init.uniform_(weights, 0.0, 2.0 * math.pi)


class TorchLayer(torch.nn.Module):
    """A CUDA-Q kernel as a torch layer, for ``torch.nn.Sequential``.

        @cudaq.kernel
        def block(theta: list[float]):
            q = cudaq.qvector(4)
            for i in range(4):
                ry(theta[i], q[i])                  # 4 inputs
            for i in range(3):
                x.ctrl(q[i], q[i + 1])
            for i in range(4):
                ry(theta[4 + i], q[i])              # 4 weights

        model = torch.nn.Sequential(
            torch.nn.Linear(8, 4),
            cuqml.TorchLayer(block, 4, [cudaq.spin.z(i) for i in range(4)]),
            torch.nn.Linear(4, 2),
        ).cuda()

        model(x).sum().backward()      # reaches both Linears and the layer's weights

    The kernel takes exactly one ``list[float]``, its parameter vector, which is
    ``[inputs..., weights...]``: the layer concatenates what it is handed with its own
    weights, so one sweep differentiates the batch and both halves at once and a classical
    layer can sit on either side. A kernel with separate data and weight arguments is for
    ``observe_batch(kernel, h, x, w)`` instead. Which slot is an input and which a weight is
    all the layer decides; everything about the circuit is still the kernel's.

    Beside its ``list[float]`` the kernel may take fixed arguments, as ``observe_batch``
    does: ``args``, in the kernel's own order, each one plain value for every row --
    ``args=(2,)`` for ``block(theta: list[float], layers: int)``. They are kept as
    ``layer.args``, which may be given others between forwards, the circuit captured at
    each. No gradient reaches them, and they are not in ``state_dict``, as the kernel is
    not.

    ``observables`` returns ``(*, n_obs)``, one column per operator and all of them from a
    single forward and a single adjoint sweep. ``None``, with no ``amplitudes``, returns the
    state instead, as ``(*, 2**(n+1))`` real — the amplitudes a classical layer consumes,
    which is ``get_state_batch`` viewed as real rather than a second way of computing it.
    The leading axes are whatever the input carried, as ``nn.Linear`` does.

    ``amplitudes`` -- basis states as ``get_state_batch(...).amplitudes`` takes them --
    returns those amplitudes alone, as ``(*, 2k)`` real, interleaved as the state is. It is
    ``get_state_batch(...).amplitudes`` viewed as real, on either target: on the state
    vector read off the state, on the tensor network the one network that closes the
    circuit on each of them -- the way to amplitudes at widths no state vector holds.

    Without observables -- the state, or amplitudes -- the gradient is the adjoint's, or
    reverse mode's on the tensor network: parameter shift differentiates expectation values,
    and neither is one, so ``diff_method="parameter-shift"`` is refused there by name.

    A second derivative of the layer is taken where ``observe_batch`` takes one: by reverse
    mode on ``cuqml-tensornet``, and refused by name elsewhere.

    Weights are initialised uniformly on ``[0, 2*pi)``; pass ``init`` for anything else.
    """

    def __init__(self, kernel, weight_shape: int | tuple[int, ...],
                 observables=None, *, amplitudes=None, init=None,
                 diff_method: str = "adjoint", args: tuple = ()) -> None:
        super().__init__()
        shape = (weight_shape,) if isinstance(weight_shape, int) else tuple(weight_shape)
        if not shape or any(d < 1 for d in shape):
            raise ValueError(
                f"cuqml.TorchLayer: weight_shape must be a positive int or a tuple of "
                f"them; got {weight_shape!r}"
            )
        if observables is not None:
            observables = (list(observables) if isinstance(observables, (list, tuple))
                           else [observables])
            if not observables:
                raise ValueError(
                    "cuqml.TorchLayer: observables is empty. Pass at least one spin "
                    "operator, or None to return the state vector instead."
                )
        if amplitudes is not None:
            if observables is not None:
                raise ValueError(
                    "cuqml.TorchLayer: observables and amplitudes are two outputs, and a "
                    "layer returns one. Pass observables for expectation values, or "
                    "amplitudes for the amplitudes of those basis states.")
            if isinstance(amplitudes, str):
                raise TypeError(
                    f"cuqml.TorchLayer: amplitudes is a list of basis states, as "
                    f"get_state_batch(...).amplitudes takes; got the one string "
                    f"{amplitudes!r}. Pass [{amplitudes!r}] for that basis state alone.")
            amplitudes = list(amplitudes)
            if not amplitudes:
                raise ValueError(
                    "cuqml.TorchLayer: amplitudes is empty. Pass at least one basis state, "
                    "or None for the whole state vector.")
        if observables is None:
            # Neither the state nor an amplitude is an expectation value, the one thing a
            # shift rule differentiates, so a diff_method the layer cannot take is refused
            # rather than left unread.
            require_diff_method(diff_method)
            if diff_method != "adjoint":
                what = "an amplitude" if amplitudes is not None else "the state"
                raise ValueError(
                    f"cuqml.TorchLayer: diff_method={diff_method!r} differentiates an "
                    f"expectation value, and {what} is not one -- there is no shift rule "
                    f"for it in general. Without observables the layer takes "
                    f"diff_method='adjoint', the default: the adjoint sweep, or reverse "
                    f"mode on cuqml-tensornet.")

        self.kernel = kernel
        self.args = args
        self.observables = observables
        self.amplitudes = amplitudes
        #: Taken once here rather than per call: which gradient a model uses is a property
        #: of the model, so it has no business appearing in a training loop.
        self.diff_method = diff_method
        # float32, as an nn.Linear's are; .double() moves the layer to an fp64 target.
        weights = torch.empty(shape, dtype=torch.float32)
        (init or _uniform_angles)(weights)
        self.weights = torch.nn.Parameter(weights)
        #: Known only once a circuit has been captured, on the first forward, and the
        #: program the layer's parameter vector was last checked against: another input
        #: width, other ``args``, or other values bound to what the kernel captured, is
        #: another program.
        self.n_qubits: int | None = None
        self._program: _Program | None = None

    @property
    def args(self) -> tuple:
        """The kernel's fixed arguments, in its order: one value each, for every row."""
        return self._args

    @args.setter
    def args(self, value: tuple) -> None:
        if not isinstance(value, tuple):
            raise TypeError(
                f"cuqml.TorchLayer: args is the tuple of the kernel's fixed arguments, in "
                f"its order -- args=(2,) for one -- and got the {type(value).__name__} "
                f"{value!r}.")
        self._args = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(*, n_inputs)`` in, ``(*, n_out)`` out, the shape ``nn.Linear`` takes.

        Every leading dimension is carried through, so ``(n_inputs,)``,
        ``(batch, n_inputs)`` and ``(batch, seq, n_inputs)`` all work and all but the
        last axis come back unchanged -- which is what lets the layer sit between two
        ``nn.Linear``s that carry a sequence axis.

        The circuit sees one flat ``(rows, n_inputs)`` block, because rows are
        independent and the engine's batch axis is exactly that. So flattening
        MULTIPLIES the batch: a ``(32, 128, 4)`` activation is 4096 rows, and
        a refusal for memory names ``batch`` -- an oversized cell will report
        4096, not 32. That is the true number; the leading axes are not free.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"cuqml.TorchLayer: expected a torch.Tensor, got {type(x).__name__}")
        if x.dim() == 0:
            raise ValueError(
                "cuqml.TorchLayer: the input needs at least a feature axis; got a "
                "0-dimensional tensor.")
        # lead == () gives (1, n_in), which subsumes the 1-D case rather than special
        # casing it. reshape is a view whenever x is contiguous, so this costs nothing
        # on the shapes that worked before.
        *lead, n_in = x.shape
        x = x.reshape(-1, n_in)
        method, dtype = _target("cuqml.TorchLayer")
        if method == "tn" and self.observables is None and self.amplitudes is None:
            raise RuntimeError(
                "cuqml.TorchLayer: without observables or amplitudes the layer returns the "
                "state, and cuqml-tensornet holds none -- its 2**n amplitudes are what a "
                "tensor network avoids. Pass observables, or amplitudes for the basis "
                'states you need, or select the state vector with cudaq.set_target("cuqml").')
        _require_target_dtype(x, dtype, "cuqml.TorchLayer")
        if x.device.type != "cuda":
            raise ValueError(
                f"cuqml.TorchLayer: the state vector lives on the GPU, so its inputs "
                f"must too; got a {x.device.type} tensor. Move the model with .cuda()."
            )
        if self.weights.dtype is not dtype:
            # The twin of the check above, on the half a caller does not pass in.
            # ``model.double()`` casts this Parameter and nothing downstream refuses:
            # torch.cat would promote the angles, the forward would run, and the layer
            # would hand back results at one precision from a model believed to be at
            # another. The backward guard catches it only when there IS a backward, so
            # an eval()/no_grad() loop would never hear about it.
            raise TypeError(
                f"cuqml.TorchLayer: the active target runs at {_option(dtype)}, so the "
                f"layer's weights must be {dtype}; this layer's are {self.weights.dtype}, "
                f"which a .double(), .float() or .half(), or a checkpoint at another "
                f"precision, will have done. Cast the layer to the target's precision, "
                f"or select the one you want with "
                f'cudaq.set_target("{_active()}", option=...), '
                f"rather than have it compute at one precision under another's name."
            )

        args = self._args
        if args or _kinds(self.kernel) != ("list",):
            kinds = _kinds(self.kernel)
            if kinds.count("list") != 1 or "scalar" in kinds:
                raise TypeError(
                    f"cuqml.TorchLayer: the layer hands its kernel one vector -- the inputs, "
                    f"then the weights -- so the kernel must take exactly one list[float], "
                    f"and no float, beside any fixed arguments, given as args=(...) in its "
                    f"order; '{self.kernel.name}' takes {kinds.count('list')} list[float] "
                    f"and {kinds.count('scalar')} float argument(s). For a kernel with "
                    f"separate data and weight arguments, call "
                    f"cuqml.observe_batch(kernel, h, x, w) directly."
                )
            if len(args) != len(kinds) - 1:
                types = ", ".join(_FIXED[str(t)] for t, kind in
                                  zip(self.kernel.arg_types(), kinds) if kind == "fixed")
                raise TypeError(
                    f"cuqml.TorchLayer: kernel '{self.kernel.name}' takes {len(kinds) - 1} "
                    f"fixed argument(s) beside its list[float]"
                    f"{f' ({types})' if types else ''}; args= gives {len(args)}. Pass them "
                    f"in the kernel's order, as args=(...).")
        theta = torch.cat(
            [x, self.weights.reshape(1, -1).expand(x.shape[0], -1)], dim=1)
        if args:
            # The kernel's list[float] where it takes it, its fixed arguments around it.
            at = kinds.index("list")
            call = (*args[:at], theta, *args[at:])
            widths = _Widths((theta.shape[1] if kind == "list" else 0 for kind in kinds),
                             _fixed(self.kernel, call, kinds, "cuqml.TorchLayer"))
        else:
            call, widths = (theta,), (theta.shape[1],)
        program = _program(self.kernel, theta, widths, dtype, method, "cuqml.TorchLayer",
                           observed=self.observables is not None)
        # n_in, not x.shape[1]: after the flatten those are the same, but naming the
        # feature axis is what keeps this right if the reshape ever moves.
        if self._program is not program:
            _require_every_slot_used(program, n_in, self.weights.numel())
            for basis_state in self.amplitudes or ():
                _basis_bits(basis_state, program.n_qubits, "cuqml.TorchLayer")
            self._program, self.n_qubits = program, program.n_qubits

        if self.observables is None:
            # Through the public function rather than around it: the memory guard, the
            # global-phase correction and the tensor network's contraction belong to
            # reading a state out, wherever it is read.
            psi = get_state_batch(self.kernel, *call)
            if self.amplitudes is not None:
                psi = psi.amplitudes(self.amplitudes)
            out = torch.view_as_real(psi).flatten(1)
        else:
            # The same two refusals `observe_batch` makes: this branch is an expectation
            # value, and it reaches the engine directly rather than through that function.
            _require_observable(program, self.kernel, widths, "cuqml.TorchLayer")
            _require_no_collapse(program, "cuqml.TorchLayer", "cudaq.observe")
            out = _expectations(program, self.observables,
                                _angles(program, theta), dtype, self.diff_method)
        return out.reshape(*lead, out.shape[-1])

    def extra_repr(self) -> str:
        out = (f"{len(self.observables)} observable(s)" if self.observables is not None
               else f"{len(self.amplitudes)} amplitude(s)" if self.amplitudes is not None
               else "state")
        return (f"weights={tuple(self.weights.shape)}, out={out}"
                + (f", args={self.args!r}" if self.args else ""))
