"""A kernel's angle arithmetic, lifted out of CUDA-Q's IR and into torch.

CUDA-Q hands a backend concrete angles, so capture sees *what* a kernel computed but not
*how*: enough to tell that an angle is argument ``i`` or a constant, and nothing more.
``rz(2 * gamma, q)`` or ``ry(sin(x[i]), q)`` is neither, and needs the how. This reads it
from the kernel's own Quake. Each argument's length is known at capture, so it is
written into the IR in place of ``len(...)``, and so is each number the kernel captured
from Python, in place of the argument CUDA-Q made of it, and each ``bool`` and ``int`` it
is handed as a fixed argument; CUDA-Q's own passes then fold and unroll the kernel to
straight-line code; and every parametric operand is followed back through the arithmetic
that produced it, to the argument elements it reads.

The result is one torch function of the ``(batch, n)`` argument block that capture
already builds, so the arithmetic runs on the whole batch at once, differentiable, on
the device the data lives on -- never per sample, never on the host. It runs in float64
because a CUDA-Q kernel's arithmetic does, which makes these the angles CUDA-Q would have
computed for the same arguments rather than a single-precision approximation of them --
and it rounds to single precision where the kernel does: at an ``np.float32`` of a value,
and at every operation CUDA-Q then runs in single precision.

Nothing here is trusted on its own word. ``_torch`` evaluates the lifted angles at the
two probes capture already ran and refuses the kernel unless they reproduce, angle by
angle, what CUDA-Q handed the simulator -- which is not always the gates as they are
written here, so each angle comes with the gate it is written on, for the two to be
lined up by.

The same IR answers what two probes cannot: whether the circuit is one circuit at all. A
branch both probes take the same way, or an angle that holds still between them, looks to
capture like a kernel that has neither. ``dependence`` follows the arguments' values
through the IR instead, and says what they reach.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
import re

import torch

#: CUDA-Q's own passes: fold what is constant -- including the argument lengths, and the
#: captured values and fixed arguments written in below -- unroll the loops whose bounds that
#: made known, then fold and merge again across what unrolling exposed. ``%s`` is
#: cc-loop-unroll's options. With none it leaves a loop whole from its default bound on, 50
#: iterations in CUDA-Q 0.16, and ``dependence`` runs it so, on every kernel: a loop left
#: whole it reads as the dataflow it is, where unrolled it would have every iteration to read.
_PIPELINE = "builtin.module(canonicalize,func.func(cc-loop-unroll%s),canonicalize,cse)"
#: Every loop CUDA-Q can count, however long, which is what ``lift`` needs: the gates in
#: one order. The option is the count a loop must stay under, and holds no more than this.
_EVERY_LOOP = "{maximum-iterations=4294967295}"

#: A value made single precision -- CUDA-Q's ``cc.cast`` of an f64 to an f32, which is what
#: ``np.float32`` compiles to -- by the name MLIR gives that rounding.
_SINGLE = "arith.truncf"
#: The elementwise f64 operations an angle may be built from, as the torch function each
#: one is. An operation missing here is refused by name, never approximated.
_UNARY = {
    # To the nearest single, ties to even, as C's conversion rounds, kept float64; its
    # derivative the identity, in that dtype, where the cast's own backward would round the
    # gradient to single precision. So the rounding is taken out of the graph, and a zero
    # carrying a's derivative is subtracted from it: a.detach() - a, +0.0 for every finite
    # a, which leaves the cast's value to the bit -- a zero's sign and an overflow to
    # infinity included -- and NaN for an infinite a or a NaN, counted as +0.0 too, with no
    # derivative there. Not a + (rounding - a).detach(), which makes -0.0 +0.0 and an
    # infinity NaN. Tensors, not an autograd.Function: forward-mode AD then reaches the
    # engine's own refusal of it, where torch would refuse a Function with no jvp here first.
    _SINGLE: lambda a: (a.detach().to(torch.float32).to(a.dtype)
                        - (a.detach() - a).nan_to_num()),
    "arith.negf": torch.neg,
    "math.absf": torch.abs,
    "math.sqrt": torch.sqrt,
    "math.exp": torch.exp,
    "math.log": torch.log,
    "math.sin": torch.sin,
    "math.cos": torch.cos,
    "math.tan": torch.tan,
    "math.asin": torch.asin,
    "math.acos": torch.acos,
    "math.atan": torch.atan,
    "math.sinh": torch.sinh,
    "math.cosh": torch.cosh,
    "math.tanh": torch.tanh,
}
_BINARY = {
    "arith.addf": torch.add,
    "arith.subf": torch.sub,
    "arith.mulf": torch.mul,
    "arith.divf": torch.div,
    "math.powf": torch.pow,
    "math.atan2": torch.atan2,
    "arith.maximumf": torch.maximum,
    "arith.minimumf": torch.minimum,
}
#: The same operations on one float64 as a compiled kernel computes them: Python's own
#: arithmetic, and ``math``'s functions, which call the C library the kernel's code calls.
#: Torch's are its own, and differ from it in the last bit -- np.arctan at one probe in
#: twelve, measured. Those not here, a sign, a magnitude, the larger or the smaller and a
#: rounding to single precision, are exact either way.
_LIBM = {"arith.addf": operator.add, "arith.subf": operator.sub,
         "arith.mulf": operator.mul, "arith.divf": operator.truediv,
         "math.powf": math.pow, "math.atan2": math.atan2,
         **{f"math.{name}": getattr(math, name) for name in (
             "sqrt", "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
             "cosh", "tanh")}}
#: The operations that address a register's qubits, acting on none of them.
_ADDRESSING = frozenset(("quake.alloca", "quake.extract_ref", "quake.concat",
                         "quake.subveq", "quake.relax_size", "quake.veq_size"))
#: The rotations about one axis, which CUDA-Q hands a simulator as one where they meet:
#: one of these, under the same controls, on one qubit.
_ROTATIONS = frozenset(("rx", "ry", "rz", "r1"))
#: Integer arithmetic, which only ever sizes and indexes, folded where it stands.
_INT = {
    "arith.addi": lambda a, b: a + b,
    "arith.subi": lambda a, b: a - b,
    "arith.muli": lambda a, b: a * b,
}
#: cc.compute_ptr marks an index that is an operand rather than a constant this way.
_DYNAMIC_INDEX = -2147483648
#: How many values deep ``lift`` follows an angle's arithmetic on Python's stack, each a
#: few frames of it, before it walks what is left off a list.
_NESTED = 64
#: How a value follows the kernel's arguments, where it does: as one of them -- an element,
#: or the storage one is read from -- or as something computed from them.
_ARGUMENT, _COMPUTED = 1, 2
#: What cannot follow an argument's value and leave one circuit, by the operation that
#: would take the value. Any other quantum operation is refused as taking it for the
#: qubit it acts on, save the one that makes a state of data.
_SHAPE = {"cc.if": "a branch", "cf.cond_br": "a branch", "cc.condition": "a loop bound",
          "quake.alloca": "the number of qubits"}
#: A state to start a register from. Neither its amplitudes nor their count is judged
#: here: the target refuses any state made of data, by name, when capture reaches it.
_STATE = "quake.create_state"


class Untranslatable(ValueError):
    """An angle reached something this module cannot follow into torch."""


class Called(Untranslatable):
    """The kernel calls another, whose gates are not in its own IR to read an angle from."""


class ValueDependent(ValueError):
    """Which gates a kernel runs, or on which qubits, follows the value of an argument."""


def _integer(attr) -> int:
    """An integer constant's value. A bool is an i1 among them, whose true MLIR reads as -1."""
    from cudaq.mlir.ir import IntegerAttr

    value = int(IntegerAttr(attr).value)
    return int(value != 0) if str(attr.type) == "i1" else value


def _fold(op: str, *values: float) -> float:
    """A constant operation, evaluated by the same torch function a tensor would use."""
    fn = _UNARY.get(op) or _BINARY[op]
    return float(fn(*(torch.tensor(v, dtype=torch.float64) for v in values)))


def _single(node):
    """``node`` rounded to single precision; a number, folded through the rounding."""
    return ("const", _fold(_SINGLE, node[1])) if node[0] == "const" else (_SINGLE, node)


def _parameters(op) -> int:
    """How many of a quantum operation's leading operands are its angles."""
    if "operandSegmentSizes" not in op.attributes:
        return 0
    return int(str(op.attributes["operandSegmentSizes"]).split(":")[1].split(",")[0])


def _address(value) -> bool:
    """Whether a value is storage -- a pointer, a list -- rather than a number."""
    return str(value.type).startswith("!cc.")


def _root(value):
    """The storage an address leads into: back through the casts and offsets that made
    it, to an allocation or to an argument. A number is its own."""
    while (_address(value) and hasattr(value.owner, "name") and len(value.owner.operands)
           and _address(value.owner.operands[0])):
        value = value.owner.operands[0]
    return value


def _parts(value) -> list | None:
    """What a value captured from Python holds, in the order the IR reads it: a list's, a
    tuple's or a NumPy array's elements, a dataclass's fields; None for anything else."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [getattr(value, field.name) for field in dataclasses.fields(value)]
    if hasattr(value, "tolist") and getattr(value, "ndim", 0) == 1:
        return value.tolist()
    return list(value) if isinstance(value, (list, tuple)) else None


def _reduced(kernel, widths: tuple[int, ...] = (), loops: str = "", fixed=None,
             numbers: tuple[str, ...] = ("fixed", "captured")):
    """``kernel``'s own function in a copy of its IR, reduced by ``_PIPELINE`` -- its loops
    unrolled under the options ``loops`` -- once the lengths of its leading arguments,
    ``widths``, and the numbers it captured from Python or is handed as fixed arguments,
    ``fixed`` by position, are written in: those of the kinds ``numbers`` names. With it,
    the module that holds it, and what is known of the function's arguments at this call,
    by block argument: each fixed one, and each CUDA-Q lifted in after the kernel's own,
    at the value it binds.
    """
    from cudaq.kernel.utils import nvqppPrefix
    from cudaq.mlir.ir import FloatAttr, InsertionPoint, IntegerAttr, Location, Module
    from cudaq.mlir.passmanager import PassManager
    from cudaq.mlir.dialects import arith

    source = kernel.qkeModule
    module = Module.parse(str(source), context=source.context)
    name = f'"{nvqppPrefix}{kernel.uniqName}"'
    func = next((op for op in module.body.operations if "sym_name" in op.attributes
                 and str(op.attributes["sym_name"]) == name), None)
    if func is None:
        raise Untranslatable(f"kernel '{kernel.name}' has no function of its own in its IR")
    block = func.regions[0].blocks[0]
    args = list(block.arguments)
    captured = kernel.resolve_captured_arguments()
    fixed = fixed or {}
    lifted = list(zip(args[len(args) - len(captured):], captured))
    known = {args[i]: value for i, value in fixed.items()}
    known.update(lifted)

    # len(xs) is a runtime size in the IR, which leaves `for i in range(len(xs))` a loop
    # nothing can unroll. Capture knows every length, so it is written in as a constant:
    # a fixed list's own, where its width in the block is none.
    def known_lengths(blk) -> None:
        for op in list(blk.operations):
            for region in op.operation.regions:
                for inner in region.blocks:
                    known_lengths(inner)
            if (op.operation.name == "cc.sequence_size"
                    and op.operation.operands[0] in args[:len(widths)]):
                k = args.index(op.operation.operands[0])
                length = len(fixed[k]) if k in fixed else widths[k]
                result = op.operation.results[0]
                with InsertionPoint(op):
                    size = arith.ConstantOp(result.type, IntegerAttr.get(result.type, length))
                result.replace_all_uses_with(size.result)
                op.operation.erase()

    with module.context, Location.unknown():
        known_lengths(block)
        # A variable the kernel captured from Python is an argument as well, lifted in by
        # CUDA-Q and bound at each call. Capture is one call, and a program is kept for
        # the values bound at it alone, so a number among them is written in as the
        # constant it is there: what it bounds unrolls, what it switches off folds away,
        # and an angle computed from it is arithmetic on a constant. A fixed argument is
        # one value for every row, kept the same way, and written in the same way.
        written = [(args[i], value) for i, value in fixed.items()] if "fixed" in numbers else []
        written += lifted if "captured" in numbers else []
        for arg, value in written:
            if isinstance(value, (bool, int, float)):
                number = (FloatAttr.get(arg.type, float(value))
                          if str(arg.type).startswith("f")
                          else IntegerAttr.get(arg.type, int(value)))
                with InsertionPoint.at_block_begin(block):
                    arg.replace_all_uses_with(arith.ConstantOp(arg.type, number).result)
    try:
        PassManager.parse(_PIPELINE % loops, context=module.context).run(module.operation)
    except Exception as e:  # noqa: BLE001
        raise Untranslatable(f"CUDA-Q's passes did not reduce kernel '{kernel.name}' to "
                             f"straight-line code: {' '.join(str(e).split())[:160]}") from e
    return module, func, known


def _holds(blocks, names: tuple[str, ...]) -> bool:
    """Whether an operation named in ``names`` stands in ``blocks``, or in the blocks of
    an operation there, however deep."""
    return any(op.operation.name in names
               or _holds((inner for region in op.operation.regions
                          for inner in region.blocks), names)
               for block in blocks for op in block.operations)


def measures(kernel) -> bool:
    """Whether ``kernel``'s own function measures a qubit, wherever in it.

    CUDA-Q's check of a kernel ``cudaq.observe`` is handed says so of a kernel that
    returns nothing. Of one that returns a value it says that first, measurement or none,
    so a kernel another one calls for a number is asked here.
    """
    from cudaq.kernel.utils import nvqppPrefix

    name = f'"{nvqppPrefix}{kernel.uniqName}"'
    return any(_holds(region.blocks, ("quake.mx", "quake.my", "quake.mz"))
               for op in kernel.qkeModule.body.operations
               if "sym_name" in op.attributes and str(op.attributes["sym_name"]) == name
               for region in op.operation.regions)


def _rotations(kernel, seen: set | None = None) -> set:
    """The rotations about one axis ``kernel`` writes, by name, and those of the kernels it
    captured -- every kernel a call of it can reach -- read off the IR CUDA-Q keeps for each,
    as it stands: what a kernel called with no argument's value writes, each at a number at
    that call. Nothing is reduced, so a branch a captured value switches off counts too."""
    from cudaq.kernel.utils import nvqppPrefix

    seen = set() if seen is None else seen
    seen.add(id(kernel))
    name = f'"{nvqppPrefix}{kernel.uniqName}"'
    found: set = set()

    def walk(blocks) -> None:
        for block in blocks:
            for op in block.operations:
                if op.operation.name.startswith("quake.") and (
                        op.operation.name[6:] in _ROTATIONS):
                    found.add(op.operation.name[6:])
                for region in op.operation.regions:
                    walk(region.blocks)

    for op in kernel.qkeModule.body.operations:
        if "sym_name" in op.attributes and str(op.attributes["sym_name"]) == name:
            walk(block for region in op.operation.regions for block in region.blocks)
    for value in kernel.resolve_captured_arguments():
        callee = getattr(value, "decorator", None)
        if callee is not None and id(callee) not in seen:
            found |= _rotations(callee, seen)
    return found


def dependence(kernel, widths: tuple[int, ...], fixed=None) -> tuple:
    """Whether any angle of ``kernel`` is arithmetic on its arguments, once nothing but
    its angles is found to follow their values; and, where of one rotation about one axis
    (``_ROTATIONS``) it writes one at an argument's angle and one that can meet it to
    nothing, what was read of the kernel for ``written`` to read on from -- None where it
    writes no such two. One that can meet it to nothing is one at a number: at an angle that
    follows no argument; in a kernel called with no argument's value; at one that follows an
    argument at one call and is a number at another -- an argument of a called kernel that
    some call hands a number, storage the kernel puts a number in beside an argument's value.
    Or, beside one written plain at an argument's angle, one written ``.adj``, or undone by
    ``cudaq.adjoint``, which writes each rotation of the kernel it calls ``.adj``. Only then
    can CUDA-Q sum constants that cancel, or a rotation and its adjoint, into an argument's
    rotation; a kernel that calls others with nothing but arguments' values has none to sum.

    Read from the IR as dataflow, forward from the arguments: through arithmetic, through
    memory and tuples, through the values a loop carries round, and into the kernels this
    one calls, which CUDA-Q keeps in their own modules and binds at the call. A condition,
    a qubit index or a register size the values reach raises ``ValueDependent``, naming
    it. An angle they reach through anything but a read of the argument, or a move of it,
    is arithmetic, and is for ``lift`` to translate or refuse.

    An argument's length is not its value: capture fixes it. Nor is a variable the kernel
    captured from Python, which every row shares, or a fixed argument, ``fixed`` by
    position, which every row shares too: neither is followed. The lengths, and the
    numbers among those values, are written in before the IR is read, so what such a
    value switches off is no longer there. A called kernel is read as any call might bind
    it, though: what only the arguments this caller hands it switch off is read with the
    rest.

    The first reading holds each element the kernel's own function reads of a list whose
    length this call gives -- a ``list[float]`` argument, a fixed list, a list it captured
    from Python, of a list of lists the outer one -- to that length, where the read runs
    whenever the kernel does: at a number, or, in a loop the reduction leaves whole whose
    start, bound and step are numbers, at every value of its count where the index is that
    count times a number plus a number. One outside the list raises ``IndexError``
    (``_within``): CUDA-Q does not check the index. Not judged: a read in a kernel this one
    calls; in a branch no number takes; in a loop that is no count CUDA-Q makes, or one whose
    start or bound moves with another loop's count; at any other index, such as one on the
    counts of two loops; of an inner list.

    A register started from data is not judged here, by its amplitudes or by their
    count: it goes on to the target, which takes no state from data and says so, in
    capture.
    """
    follows: dict = {}    # value -> _ARGUMENT or _COMPUTED; absent where it follows nothing
    functions: dict = {}
    arithmetic = again = False
    # What follows an argument somewhere and is a number elsewhere: a formal some call hands
    # a number, storage a number is put in, and whatever is read or moved out of either.
    loose: set = set()
    # The rotations written at a number, plain at an argument's angle, and .adj or undone at
    # one, by name; and the kernels called with no argument's value, not read for dataflow.
    constant: set = set()
    plain: set = set()
    undone: set = set()
    silent: list = []

    def number(value) -> bool:
        """Whether a value is a float or storage -- what can hold an angle, as no index can."""
        return str(value.type).startswith(("f", "!cc."))

    def loosen(value) -> bool:
        grows = value not in loose
        loose.add(value)
        return grows

    def function(k):
        """A kernel's own function: its blocks, the formal arguments that vary from row
        to row, and what is known of the others -- the fixed arguments and what CUDA-Q
        lifted into arguments after them, the kernels it calls among them -- beside the
        module, which owns them."""
        if k not in functions:
            module, func, known = _reduced(k, widths if k is kernel else (),
                                           fixed=fixed if k is kernel else None)
            blocks = list(func.regions[0].blocks)
            varying = [arg for arg in blocks[0].arguments if arg not in known]
            functions[k] = blocks, varying, known, module
        return functions[k]

    def join(value, level: int) -> bool:
        grows = level > follows.get(value, 0)
        if grows:
            follows[value] = level
        return grows

    def carry(values, *targets) -> None:
        """Values handed on by position, into a block's arguments or out as results:
        a way back to operations already read, which are then read again."""
        nonlocal again
        for target in targets:
            for value, into in zip(values, target):
                again |= join(into, follows.get(value, 0))
                if value in loose or not follows.get(value, 0) and number(value):
                    again |= loosen(into)

    def entries(op) -> list:
        return [region.blocks[0].arguments for region in op.regions if len(region.blocks)]

    def refuse(op, k, shape: str):
        where = "" if k is kernel else f" in '{k.name}', which it calls"
        raise ValueDependent(f"{_SHAPE.get(op.name, shape)} ('{op.name}'{where})")

    def read(k, flipped: bool = False, counts=None) -> None:
        """``counts``, on the kernel's own first reading, holds the loops around the block
        read, by the value each body takes as its count, with the values it takes, where the
        block runs whenever the kernel does (``_runs``): the pointer a list of ``lengths`` is
        read through is kept in ``lists`` where it is made there, and each read of a list
        there is held to the list's length (``_within``). None in a block that may not run,
        and on any other reading."""
        blocks, _, lifted, _ = function(k)

        def visit(block, parent, counts) -> None:
            nonlocal arithmetic, again
            ops = [op.operation for op in block.operations]
            for op in ops:
                name, operands = op.name, list(op.operands)
                if counts is not None:
                    if name == "cc.load":
                        _within(kernel, operands[0], lists, counts)
                    elif name in ("cc.sequence_data", "cc.stdvec_data") and (
                            operands[0] in lengths):
                        lists[op.results[0]] = lengths[operands[0]]
                levels = [follows.get(value, 0) for value in operands]
                if "call" in name or name == "quake.apply":
                    callee = getattr(lifted.get(operands[0]), "decorator", None) if (
                        operands) else None
                    back = flipped != (name == "quake.apply" and "is_adj" in op.attributes)
                    if any(levels):
                        if callee is None:
                            refuse(op, k, "what a callable with no kernel to read does")
                        formals = function(callee)[1]
                        actuals = operands[len(operands) - len(formals):]
                        carry(actuals, formals)
                        read(callee, back)
                        # What it stored through a list it was handed, the caller reads.
                        carry(formals, [_root(value) for value in actuals])
                        for result in op.results:
                            join(result, _COMPUTED)
                    elif callee is not None:
                        silent.append(callee)
                elif name.startswith("quake."):
                    n = _parameters(op)
                    arithmetic |= _COMPUTED in levels[:n]
                    if any(levels[n:]) and name != _STATE:
                        refuse(op, k, "the qubit a gate acts on")
                    if name[6:] in _ROTATIONS and n:
                        (constant if not levels[0] else
                         undone if flipped != ("is_adj" in op.attributes) else
                         plain).add(name[6:])
                        if levels[0] and operands[0] in loose:
                            # A number at some call, or out of some storage, as well.
                            constant.add(name[6:])
                elif name == "cc.store":
                    # What is stored is found again by whatever reads the same storage.
                    again |= join(_root(operands[1]), max(levels))
                    if operands[0] in loose or not levels[0] and number(operands[0]):
                        again |= loosen(_root(operands[1]))
                elif len(op.regions):
                    # A loop's operands are the values it carries; an `if`'s, its condition.
                    inside = entries(op)
                    lead = max(len(operands) - (len(inside[0]) if inside else 0), 0)
                    if any(levels[:lead]):
                        refuse(op, k, f"what '{name}' runs")
                    carry(operands[lead:], op.results, *inside)
                    for which, region in enumerate(op.regions):
                        runs = None if counts is None else _runs(op, which, counts)
                        for inner in region.blocks:
                            visit(inner, op, runs)
                            runs = None  # a region's later blocks may not run
                elif op is ops[-1]:
                    # A terminator. Past any condition it tests, its operands go on to the
                    # blocks it branches to, or leave the region for the operation holding
                    # it; one that returns hands them to the call, which reads them there.
                    branches = [target.arguments for target in op.successors]
                    if not branches and parent is None:
                        continue
                    carried = sum(map(len, branches)) if branches else len(parent.results)
                    lead = max(len(operands) - carried, 0)
                    if any(levels[:lead]):
                        refuse(op, k, f"where '{name}' leads")
                    for arguments in branches:
                        carry(operands[lead:lead + len(arguments)], arguments)
                        lead += len(arguments)
                    if not branches:
                        carry(operands[lead:], parent.results, *entries(parent))
                elif any(levels):
                    if not len(op.results):
                        refuse(op, k, f"what '{name}' does")
                    # Storage made of arguments and of nothing computed still holds them:
                    # addressed, read, or moved into a tuple and out. A float read out of
                    # it is one of them. An integer is not -- its length, or an index kept
                    # beside them -- since an argument's value is a float.
                    moved = _COMPUTED not in levels and (_address(op.results[0])
                                                         or _address(operands[0]))
                    for result in op.results:
                        if not moved:
                            join(result, _COMPUTED)
                        elif _address(result) or str(result.type).startswith("f"):
                            join(result, _ARGUMENT)
                    if any(operand in loose for operand in operands):
                        for result in op.results:
                            again |= loosen(result)

        for block in blocks:
            visit(block, None, counts)
            counts = None  # the function's later blocks may not run

    # The lists a call gives the length of, by the block argument each is read through: the
    # kernel's own, a fixed one's at its value, and each it captured from Python. ``lists``
    # holds them by the pointer each is read through, as the first reading meets them.
    blocks, varying, known, _ = function(kernel)
    lengths, lists = {}, {}
    for i, arg in enumerate(blocks[0].arguments):
        given = known.get(arg)
        if str(arg.type).startswith(("!cc.sequence", "!cc.stdvec")) and (
                i < len(widths) or given is not None):
            lengths[arg] = ((f"argument {i}", widths[i] if given is None else len(given), True)
                            if i < len(widths) else
                            ("a list it captured from Python", len(given), False))
    follows.update(dict.fromkeys(varying, _ARGUMENT))
    again, counts = True, {}
    while again:
        # What follows an argument can grow from one reading to the next, so the rotations
        # are told afresh at each: the last reading is the one nothing changed.
        again = False
        for found in (constant, plain, undone, silent):
            found.clear()
        read(kernel, counts=counts)
        counts = None

    def held() -> bool:
        return bool(constant & (plain | undone) or plain & undone)

    # A kernel called with no argument's value writes numbers alone, and nothing of it
    # follows an argument: what it writes is looked up only where it could meet one.
    done: set = set()
    while silent and (plain or undone) and not held():
        callee = silent.pop()
        if id(callee) not in done:
            done.add(id(callee))
            constant |= _rotations(callee)
    return arithmetic, (functions if held() else None)


def lift(kernel, kinds: tuple[str, ...], widths: tuple[int, ...], fixed=None) -> tuple:
    """Every parametric operand of ``kernel``, in program order, as an expression; beside
    each the name of the gate it is written on, as CUDA-Q names the gate it hands a
    simulator; and ``sites``, which reads what each of those gates is written on. The
    kernel is read at the values of its fixed arguments, ``fixed`` by position.

    An expression is a hashable node: ``("col", c)`` reads column ``c`` of the argument
    block, ``("const", v)`` is a number, and ``(op, a, ...)`` applies an entry of
    ``_UNARY``/``_BINARY`` in float64 -- rounded to single precision, ``(_SINGLE, ...)``,
    where the kernel makes a value single precision or computes in it. Identical
    subexpressions are equal nodes, so ``compile_slots`` computes ``2 * gamma`` once
    however many gates read it -- CUDA-Q's own CSE will not merge loads across gates, so
    this does instead.

    ``sites()`` gives every operation of the kernel that acts on qubits -- a gate,
    parametric or not, a measurement, a reset -- in program order, as six things: its
    name past ``quake.``; whether it is written ``.adj``; the qubits it is controlled by
    and the ones it acts on, each a tuple of the numbers a simulator knows them by -- a
    kernel's qubits are numbered as it allocates them -- or None where one of them is
    not a qubit of a register by a number written in the IR, or the register's size is
    not one; the Pauli word an ``exp_pauli`` is by, where that is written in the kernel
    or is a ``cudaq.pauli_word`` it captured from Python or is handed as a fixed argument,
    as CUDA-Q binds it at this call -- None for any other operation, and for a word that
    comes any other way; and the parametric operands that are its angles, by number. It
    is asked only where CUDA-Q handed over other gates than these, and costs nothing
    where it is not.
    """
    from cudaq.mlir.ir import FloatAttr, IntegerAttr, StringAttr

    if len(fixed or ()) != kinds.count("fixed"):
        raise AssertionError(f"cuqml: kernel '{kernel.name}' has {kinds.count('fixed')} "
                             f"fixed argument(s), and its IR was handed "
                             f"{len(fixed or ())} value(s) to be read at.")
    # The module owns what is read below.
    module, func, known = _reduced(kernel, widths, loops=_EVERY_LOOP, fixed=fixed)
    block = func.regions[0].blocks[0]
    args = list(block.arguments)
    offsets = [sum(widths[:k]) for k in range(len(widths))]

    memo: dict = {}
    nested = 0  # how many values deep `resolve` stands on Python's stack
    # The values the kernel holds in single precision, as they are read: an operation on
    # one of them computes in single precision. Empty where the kernel makes none, and then
    # no arithmetic operation's type is asked.
    singles: set = set()

    def resolve(value, slot: int):
        nonlocal nested
        node = memo.get(value, memo)  # the dict itself where it holds no node for it
        if node is memo and nested < _NESTED:
            # Arithmetic as it is usually written, a few values deep: each read under
            # the one that takes it, as before a loop could be as long as it liked.
            nested += 1
            try:
                node = memo[value] = _resolve_value(value, slot)
            finally:
                nested -= 1
        elif node is memo:
            # Past that, what a value is computed from is resolved before it, off this
            # list and not on Python's stack: an angle carried round a loop is as deep
            # as the loop is long. What one of those raises is kept as its value's, for
            # what reads it to raise.
            pending = [value]
            while value not in memo:
                last = pending[-1]
                owner = last.owner
                below = [] if last in memo or not hasattr(owner, "name") else [
                    operand for operand in owner.operands if operand not in memo]
                if below:
                    pending.extend(below)
                elif pending.pop() not in memo:
                    try:
                        memo[last] = _resolve_value(last, slot)
                    except Exception as e:  # noqa: BLE001
                        memo[last] = e
            node = memo[value]
        if isinstance(node, Exception):
            raise node
        return node

    def _resolve_value(value, slot: int):
        owner = value.owner
        if not hasattr(owner, "name"):  # a block argument: one of the kernel's own
            k = next(i for i, a in enumerate(args) if a == value)
            if k >= len(kinds):
                # A captured number is a constant by now, written in by `_reduced`. What
                # is an argument still is a capture of another kind, which is not. A
                # tuple, a dataclass or a complex is read through an operation of its
                # own, and is refused by that operation's name before it gets here.
                raise Untranslatable(f"parametric gate {slot} reads a variable the kernel "
                                     f"captured from Python that is not a bool, an int or "
                                     f"a float -- a list or a NumPy array, or a NumPy "
                                     f"scalar narrower than Python's own, such as "
                                     f"np.float32 or np.int32 -- and only those are "
                                     f"written into the IR an angle is lifted from")
            if kinds[k] == "fixed":
                # A bool or an int is a constant by now, so this is a fixed argument of
                # another kind, which has no column to be read from.
                raise Untranslatable(f"parametric gate {slot} reads fixed argument {k}, "
                                     f"which is not a bool or an int -- a list, a "
                                     f"cudaq.pauli_word or a complex -- and only those "
                                     f"are written into the IR an angle is lifted from")
            return ("vec", k) if kinds[k] == "list" else ("col", offsets[k])
        return _resolve_op(owner, slot)

    def as_int(value, slot: int) -> int:
        node = resolve(value, slot)
        if not isinstance(node, int):
            raise Untranslatable(f"an index feeding parametric gate {slot} is not a "
                                 f"constant once the kernel is unrolled")
        return node

    def _resolve_op(op, slot: int):
        name, operands = op.name, list(op.operands)
        if name == "arith.constant":
            # Read through the typed attribute: MLIR prints some floats in hex, so the
            # text alone would mis-parse an infinity as an integer.
            attr = op.attributes["value"]
            if FloatAttr.isinstance(attr):
                return ("const", float(FloatAttr(attr).value))
            if IntegerAttr.isinstance(attr):
                return _integer(attr)
            raise Untranslatable(f"parametric gate {slot} reads a constant of kind {attr}")
        if name == "cc.sequence_data":
            vec = resolve(operands[0], slot)
            return ("ptr", vec[1], 0)
        if name == "cc.cast":
            src = resolve(operands[0], slot)
            out = str(op.results[0].type)
            if out.startswith("!cc.ptr"):
                return src
            if out in ("f64", "f32"):
                # An integer made a float, or a float made another width: np.float32 of a
                # value compiles to this cast from f64 to f32, and the gate takes it back
                # as f64, which it is exactly.
                return computed_as(op, ("const", float(src)) if isinstance(src, int)
                                   else src, slot)
            if isinstance(src, int):
                return src
            raise Untranslatable(f"parametric gate {slot} converts an angle to {out}, "
                                 f"which has no derivative")
        if name == "cc.compute_ptr":
            base = resolve(operands[0], slot)
            raw = [int(s) for s in str(op.attributes["rawConstantIndices"])
                   .split(":", 1)[1].rstrip(">").split(",")]
            dynamic = iter(operands[1:])
            index = [as_int(next(dynamic), slot) if r == _DYNAMIC_INDEX else r for r in raw]
            if base[0] != "ptr" or len(index) != 1:
                raise Untranslatable(f"parametric gate {slot} reads its angle through a "
                                     f"pointer this cannot follow")
            return ("ptr", base[1], base[2] + index[0])
        if name == "cc.load":
            ptr = resolve(operands[0], slot)
            if ptr[0] != "ptr" or not 0 <= ptr[2] < widths[ptr[1]]:
                raise Untranslatable(f"parametric gate {slot} reads element {ptr[2]} of "
                                     f"an argument {widths[ptr[1]]} wide")
            return ("col", offsets[ptr[1]] + ptr[2])
        if name in _INT:
            return _INT[name](as_int(operands[0], slot), as_int(operands[1], slot))
        if name in ("arith.index_cast", "arith.extsi", "arith.extui", "arith.trunci"):
            return as_int(operands[0], slot)
        if name in ("arith.sitofp", "arith.uitofp"):
            return computed_as(op, ("const", float(as_int(operands[0], slot))), slot)
        if name in ("arith.extf", "arith.truncf"):
            return computed_as(op, _float(resolve(operands[0], slot), slot), slot)
        if name in _UNARY:
            node = (name, _float(resolve(operands[0], slot), slot))
        elif name in _BINARY:
            node = (name, _float(resolve(operands[0], slot), slot),
                    _float(resolve(operands[1], slot), slot))
        else:
            raise Untranslatable(f"the angle of parametric gate {slot} is computed through "
                                 f"'{name}', which has no translation into torch here")
        # In single precision -- an operand is a value made single precision, or every one
        # is a number and its type says so -- it is left for the program to compute and
        # rounded, numbers and all, so that `_torch` sees which function its rounding
        # rounds. In float64, numbers alone are folded.
        if singles and (operands[0] in singles or operands[-1] in singles):
            return computed_as(op, node, slot)
        if node[1][0] != "const" or node[-1][0] != "const":
            return node
        if str(op.results[0].type) == "f64":
            return ("const", _fold(name, *(a[1] for a in node[1:])))
        return computed_as(op, node, slot)

    def computed_as(op, node, slot: int):
        """``node`` as ``op`` leaves it: itself in float64; in single precision rounded to
        it, and what ``op`` makes kept among the values in single precision."""
        kind = str(op.results[0].type)
        if kind == "f32":
            singles.add(op.results[0])
            return _single(node)
        if kind != "f64":
            raise Untranslatable(f"parametric gate {slot} computes its angle in {kind}, "
                                 f"which has no translation into torch here")
        return node

    def _float(node, slot: int):
        if isinstance(node, (int, float)):
            return ("const", float(node))
        if node[0] in ("vec", "ptr"):
            raise Untranslatable(f"parametric gate {slot} uses a whole argument where a "
                                 f"number was expected")
        return node

    def kept(op) -> str:
        """Why the branch ``op`` stands in the IR an angle is read from, in words true of it.
        A value written in -- a fixed argument's, or a number the kernel captured from
        Python -- takes a branch where it reaches a branch's condition, and where fewer
        branches stand at a constant without it, each kind read without it in a reduction of
        its own: CUDA-Q's passes leave a branch taken, and fold away one not taken only where
        it has no ``else``. A branch on a value not written in is told by what that value is
        read from. Any other stands on what is one value for every row in any case."""
        rest = ("is kept as a branch beside an angle the kernel computes, so its gates have "
                "no single order")
        who = {"fixed": "a fixed argument", "captured": "a value captured from Python"}
        if getattr(op.operands[0].owner, "name", "") != "arith.constant":
            found, pending, seen = set(), [op.operands[0]], set()
            while pending:
                value = pending.pop()
                if value not in seen:
                    seen.add(value)
                    if hasattr(value.owner, "name"):
                        pending.extend(value.owner.operands)
                    elif value in args:
                        k = args.index(value)
                        found.add("captured" if k >= len(kinds) else kinds[k])
            names = [words for kind, words in who.items() if kind in found]
            if not names:
                return (f"'cc.if' survives unrolling in kernel '{kernel.name}', so its gates "
                        f"have no single order")
            return (f"a branch of kernel '{kernel.name}' on what {' or '.join(names)} holds, "
                    f"which is not written into the IR an angle is read from -- a list's "
                    f"element, a complex -- {rest}. Write a kernel per case")

        def walk(blocks, reach: set) -> tuple[int, bool]:
            """How many branches in ``blocks`` stand at a constant, and whether ``reach`` --
            with what is computed from it, stored from it or carried round with it -- reaches
            the condition of one."""
            count, reached = 0, False
            for block in blocks:
                for inner in block.operations:
                    inner = inner.operation
                    if inner.name == "cc.if":
                        count += getattr(inner.operands[0].owner, "name", "") == "arith.constant"
                        reached |= inner.operands[0] in reach
                    if any(value in reach for value in inner.operands):
                        reach.update(inner.results)
                        reach.update(a for r in inner.regions for b in r.blocks
                                     for a in b.arguments)
                        if inner.name == "cc.store" and inner.operands[0] in reach:
                            reach.add(_root(inner.operands[1]))
                    below = walk([b for r in inner.regions for b in r.blocks], reach)
                    count, reached = count + below[0], reached or below[1]
            return count, reached

        # The arguments numbers are written in for, by position: the fixed ones', then
        # those CUDA-Q lifted in after the kernel's own.
        number = (bool, int, float)
        numbered = {"fixed": [k for k, v in (fixed or {}).items() if isinstance(v, number)],
                    "captured": [len(kinds) + k for k, v in enumerate(
                        kernel.resolve_captured_arguments()) if isinstance(v, number)]}

        def without(kind) -> tuple[int, bool]:
            module, reduced, _ = _reduced(  # the module owns what is read
                kernel, widths, _EVERY_LOOP, fixed, tuple(k for k in who if k != kind))
            entry = list(reduced.regions[0].blocks[0].arguments)
            return walk(reduced.regions[0].blocks, {entry[k] for k in numbered[kind]})

        full = walk(func.regions[0].blocks, set())[0]
        names = []
        for kind, words in who.items():
            if numbered[kind]:
                standing, reached = without(kind)
                if reached and standing < full:
                    names.append(words)
        if names:
            return (f"a branch of kernel '{kernel.name}' that {' or '.join(names)} takes "
                    f"{rest}. Write a kernel per case")
        return (f"a branch of kernel '{kernel.name}' on what is one value for every row -- a "
                f"loop's counter, an argument's length or a number written in the kernel -- "
                f"{rest}")

    # A called kernel's body is not in this module -- CUDA-Q resolves it at run time from
    # its own IR -- so the gates it adds have no expression here. A call at the kernel's
    # top level is said first, whatever else there has none: what is to be done about a
    # call is `_torch`'s to say, and not for the order the kernel is written in. One
    # inside a loop CUDA-Q left whole is not read: the loop is refused, for itself.
    ops = [(op.operation, op.operation.name) for op in block.operations]
    for _, name in ops:
        if "call" in name or name == "quake.apply":
            raise Called(f"kernel '{kernel.name}' calls another kernel ('{name}'), and a "
                         f"called kernel's angles are not followed into its own IR")
    slots: list = []
    names: list = []
    written: dict = {}  # a parametric gate's place -> the parametric operands it takes
    for place, (op, name) in enumerate(ops):
        if op.regions and name != "func.return" and len(op.regions[0].blocks):
            if name == "cc.loop":
                # No loop is left for its length, and one whose bound follows an argument's
                # value `dependence` refused before capture: this one CUDA-Q cannot count.
                raise Untranslatable(
                    f"a loop of kernel '{kernel.name}' stays a loop, so its gates have no "
                    f"single order. CUDA-Q unrolls a loop it can count: a `for` over a "
                    f"range or over an argument, or a `while` that compares an integer "
                    f"counter it steps by a constant with a bound, each bound an integer "
                    f"-- written in the kernel, captured from Python, a Python int "
                    f"argument, or the length of an argument, not of a list it captured, "
                    f"and a float only as `int(...)` of it -- and no `break` out of the "
                    f"loop; written so, this one unrolls")
            if name == "cc.if":
                # Its condition follows no argument that varies from row to row, which
                # `dependence` refused before capture: it is one value for every row.
                raise Untranslatable(kept(op))
            raise Untranslatable(f"'{name}' survives unrolling in kernel "
                                 f"'{kernel.name}', so its gates have no single order")
        if name == "cc.store" and _root(op.operands[1]) in args:
            # A read is followed back to the argument it reads, not to what was put there.
            raise Untranslatable(f"kernel '{kernel.name}' overwrites one of its own "
                                 f"arguments, and an angle read back from it is not that "
                                 f"argument any more")
        n_params = _parameters(op) if name.startswith("quake.") else 0
        if not n_params:
            continue
        adjoint = "is_adj" in op.attributes
        if adjoint and n_params > 1:
            raise Untranslatable(f"the adjoint of {name}, a {n_params}-parameter gate, "
                                 f"is not its angles negated each where it stands")
        written[place] = range(len(slots), len(slots) + n_params)
        for operand in list(op.operands)[:n_params]:
            node = _float(resolve(operand, len(slots)), len(slots))
            if adjoint:
                node = ("const", -node[1]) if node[0] == "const" else ("arith.negf", node)
            slots.append(node)
            names.append(name[6:])  # past "quake."

    def sites(module=module) -> list:  # which it keeps: the module owns what it reads
        from cudaq import pauli_word

        # A register is as many qubits as its type says, numbered on from the ones
        # allocated before it; one of its qubits, or several listed, are those.
        wires: dict = {}
        allocated = 0

        def qubits(operands) -> tuple | None:
            parts = [wires.get(operand) for operand in operands]
            return None if None in parts else sum(parts, ())

        out = []
        for place, (op, name) in enumerate(ops):
            if name == "quake.alloca":
                kind = str(op.results[0].type)
                size = 1 if kind == "!quake.ref" else kind[11:-1]  # past "!quake.veq<"
                if allocated is None or not str(size).isdigit():
                    allocated = None  # sized at run time: no number from here on
                    continue
                wires[op.results[0]] = tuple(range(allocated, allocated + int(size)))
                allocated += int(size)
            elif name == "quake.extract_ref":
                if len(op.operands) == 1:  # a number written in the IR, not an operand
                    index = int(IntegerAttr(op.attributes["rawIndex"]).value)
                    register = wires.get(op.operands[0], ())
                    if 0 <= index < len(register):
                        wires[op.results[0]] = register[index:index + 1]
            elif name == "quake.concat":
                parts = [wires.get(operand) for operand in op.operands]
                if None not in parts:
                    wires[op.results[0]] = sum(parts, ())
            elif name.startswith("quake.") and name not in _ADDRESSING:
                operands = list(op.operands)
                held = [operand for operand in operands
                        if str(operand.type).startswith(("!quake.ref", "!quake.veq"))]
                if not held:
                    continue
                angles = written.get(place, range(0))
                controls, targets = (), qubits(held)
                if "operandSegmentSizes" in op.attributes:  # angles, controls, targets
                    sizes = [int(n) for n in str(op.attributes["operandSegmentSizes"])
                             .split(":")[1].rstrip(">").split(",")]
                    controls = qubits(operands[sizes[0]:sizes[0] + sizes[1]])
                    targets = qubits(operands[sizes[0] + sizes[1]:sum(sizes[:3])])
                word = known.get(operands[-1])
                word = (StringAttr(op.attributes["pauliLiteral"]).value
                        if "pauliLiteral" in op.attributes
                        else str(word) if isinstance(word, pauli_word) else None)
                out.append((name[6:], "is_adj" in op.attributes, controls, targets, word,
                            tuple(angles)))
        return out

    return slots, names, sites


#: What ``written`` makes of a value it does not read: an angle, an index, a list. One it does not
#: read for a reason it can name is ``("other", words)``, the words for what it does not evaluate.
_OTHER = ("other",)
#: ``arith.cmpi``'s predicates by the number MLIR gives each -- the unsigned ones, from 6, on
#: numbers taken modulo 2**64 -- and ``arith.cmpf``'s, IEEE's comparisons, each exact in Python:
#: the ordered ones, 1 to 7, which no NaN meets; the unordered ones, 8 to 14, which every NaN
#: meets -- 13 is a float's truth; and the two that ask nothing, 0 and 15.
_CMPI = {0: operator.eq, 1: operator.ne, 2: operator.lt, 3: operator.le, 4: operator.gt,
         5: operator.ge, 6: operator.lt, 7: operator.le, 8: operator.gt, 9: operator.ge}
_CMPF = {0: lambda a, b: False, 1: operator.eq, 2: operator.gt, 3: operator.ge, 4: operator.lt,
         5: operator.le, 6: lambda a, b: a == a and b == b and a != b,
         7: lambda a, b: a == a and b == b, 8: lambda a, b: not (a < b or a > b),
         9: lambda a, b: not a <= b, 10: lambda a, b: not a < b, 11: lambda a, b: not a >= b,
         12: lambda a, b: not a > b, 13: operator.ne, 14: lambda a, b: a != a or b != b,
         15: lambda a, b: True}
#: The comparisons ``written`` reads after a number it computes otherwise than CUDA-Q does, as
#: it reads the integers such a number decides; the rest of ``_CMPF`` it reads only before one.
_ORDERED = frozenset((1, 2, 3, 4, 5, 6))
#: Integer arithmetic beyond ``_INT`` that a count or an index is made with: C's division
#: and remainder, which truncate; the floor and ceiling divisions Python's ``//`` is made of;
#: and the bitwise operations a bool is combined with. A divisor of nothing is none of these.
_INTEGER = {**_INT,
            "arith.divsi": lambda a, b: abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1),
            "arith.remsi": lambda a, b: a - b * (abs(a) // abs(b) * (1 if (a < 0) == (b < 0)
                                                                     else -1)),
            "arith.floordivsi": operator.floordiv, "arith.ceildivsi": lambda a, b: -(-a // b),
            "arith.andi": operator.and_, "arith.ori": operator.or_, "arith.xori": operator.xor}
#: The unsigned ones, on the bits of the width they are typed at: Python's ``%`` is
#: ``arith.remui`` to CUDA-Q, on an integer of either sign -- measured: -5 % 3 is 2 there.
_UNSIGNED = {"arith.remui": operator.mod, "arith.divui": operator.floordiv}
#: The float operations IEEE rounds once and correctly, by the functions that do the same in
#: Python, so that a constant one makes of constants is CUDA-Q's to the bit. Any other entry of
#: ``_UNARY``/``_BINARY`` is the C library's own, which rounds in the last bit as it will:
#: ``written`` reads a constant one makes as near that number, ``("near", v)``.
_ROUNDED_ONCE = {"arith.addf": operator.add, "arith.subf": operator.sub,
                 "arith.mulf": operator.mul, "arith.divf": operator.truediv,
                 "arith.remf": math.fmod, "math.sqrt": math.sqrt, "math.absf": abs}
#: How many passes of a loop ``written`` reads, and ``_runs`` counts for ``_within``, at most: a
#: count past it is none they follow.
_PASSES = 1 << 24


def _span(kind: str) -> range | None:
    """The integers a value of MLIR type ``kind`` holds, as ``written`` reads them -- a bool,
    ``i1``, as 0 and 1 -- or None for a type that is no integer."""
    if kind == "index":
        return range(-2 ** 63, 2 ** 63)
    if kind[:1] != "i" or not kind[1:].isdigit():
        return None
    bits = int(kind[1:])
    return range(2) if bits == 1 else range(-2 ** (bits - 1), 2 ** (bits - 1))


def _affine(name: str, a, b):
    """``_INT``'s operation ``name`` on ``a`` and ``b``, each an integer or a count a loop read
    once for all its passes takes -- ``("count", loop, scale, offset)``, ``scale * n + offset``
    at the loop's count ``n``: a count again, or the integer it comes to; None where it is
    neither, or a part of it is past 64 bits."""
    (first, x, c), (second, y, d) = ((v[1:] if type(v) is tuple else (None, 0, v)) for v in (a, b))
    if first is not None and second is not None and first != second or x and y and name not in (
            "arith.addi", "arith.subi"):
        return None
    scale, offset = {"arith.addi": (x + y, c + d), "arith.subi": (x - y, c - d)}.get(
        name, (x * d + y * c, c * d))
    if not -2 ** 63 <= min(scale, offset) <= max(scale, offset) < 2 ** 63:
        return None
    return ("count", first if first is not None else second, scale, offset) if scale else offset


def _negated(angle):
    """An angle ``written`` reads, negated."""
    if angle[0] in ("const", "near"):
        return angle[0], -angle[1]
    return {"col": "neg", "neg": "col"}.get(angle[0], "other"), *angle[1:]


def _sized(kernel) -> list | None:
    """The sizes of the registers ``kernel``'s own function allocates at its top level, in
    order, as CUDA-Q's own IR writes them -- not as a reduction writes them, with the lengths
    of arguments and the numbers captured from Python written in -- or None where it sizes one
    at run time."""
    from cudaq.kernel.utils import nvqppPrefix

    name = f'"{nvqppPrefix}{kernel.uniqName}"'
    for op in kernel.qkeModule.body.operations:
        if "sym_name" in op.attributes and str(op.attributes["sym_name"]) == name:
            sizes = []
            for inner in op.regions[0].blocks[0].operations:
                if inner.operation.name == "quake.alloca":
                    kind = str(inner.operation.results[0].type)
                    size = "1" if kind == "!quake.ref" else kind[11:-1]  # past "!quake.veq<"
                    if not size.isdigit():
                        return None
                    sizes.append(int(size))
            return sizes
    return None


def _number(value):
    """A value CUDA-Q binds from Python, as ``written`` reads it: an integer -- a bool among
    them -- or a float, as a constant; a Pauli word, ``("word", letters)``; ``_OTHER`` for
    anything else."""
    import numbers

    from cudaq import pauli_word

    if getattr(getattr(value, "dtype", None), "kind", "") == "b" or isinstance(value, bool):
        return int(bool(value))
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return "const", float(value)
    return ("word", str(value)) if isinstance(value, (str, pauli_word)) else _OTHER


def _passes(test, start, bound, increment) -> range | None:
    """The values a loop's count takes: from ``start`` by ``increment`` while ``test`` --
    ``arith.cmpi``'s predicate, by number -- holds of it and ``bound``; None where that is no
    count CUDA-Q makes, or more than ``_PASSES``."""
    if not increment or test in (6, 7, 8, 9) and min(start, bound) < 0:
        return None
    test = {6: 2, 7: 3, 8: 4, 9: 5}.get(test, test)
    if test == 3 or test == 5:  # <= and >= are < and > a step on
        test, bound = test - 1, bound + (1 if test == 3 else -1)
    if test == 1:  # != : a count that lands on its bound
        passes = (bound - start) // increment
        found = range(start, bound, increment) if (
            passes >= 0 and start + passes * increment == bound) else None
    elif test in (2, 4):
        forward = (test == 2) == (increment > 0)
        found = range(start, bound, increment) if forward else (
            range(0) if (start >= bound if test == 2 else start <= bound) else None)
    else:
        found = None
    return found if found is not None and len(found) <= _PASSES else None


def _counting(op) -> tuple | None:
    """How ``op``, a ``cc.loop``, counts, where it is a count CUDA-Q makes: a value it carries,
    compared with a bound in the loop's test and stepped by a number in the loop's step or at
    the end of its body, every other value carried going round the test and the step as it is,
    and the bound none of them. As the count's place among the values carried, the comparison,
    the bound, the operation that steps it and the number it steps by, whether the body steps
    it, and what the body carries on; None where the loop is no such count."""
    regions = list(op.regions)
    if (len(regions) < 3 or any(len(r.blocks) != 1 for r in regions[:3])
            or any(len(r.blocks) for r in regions[3:])):
        return None
    test, body, step = (region.blocks[0] for region in regions[:3])
    tested = [o.operation for o in test.operations]
    stepped = [o.operation for o in step.operations]
    ends = list(list(body.operations)[-1].operation.operands)
    if (len(tested) != 2 or tested[0].name != "arith.cmpi"
            or list(tested[1].operands)[1:] != list(test.arguments)):
        return None
    compared, against = list(tested[0].operands)
    if compared not in list(test.arguments) or against in list(test.arguments):
        return None
    at = list(test.arguments).index(compared)
    if len(stepped) == 2 and stepped[0].name in ("arith.addi", "arith.subi"):
        stepper, own, inside_body = stepped[0], step.arguments[at], False
        ahead = list(step.arguments)
        ahead[at] = stepper.results[0]
        if list(stepped[1].operands) != ahead or ends[at] != body.arguments[at]:
            return None
    elif len(stepped) == 1 and list(stepped[0].operands) == list(step.arguments):
        # A `while`: the count stepped at the end of the body.
        stepper, own, inside_body = ends[at].owner, body.arguments[at], True
        if getattr(stepper, "name", "") not in ("arith.addi", "arith.subi"):
            return None
    else:
        return None
    moved, by = list(stepper.operands)
    if stepper.name == "arith.addi" and by == own:
        moved, by = by, moved
    if moved != own:
        return None
    return at, tested[0], against, stepper, by, inside_body, ends


def _index(value, counts: dict):
    """An index into a list, as ``_within`` judges it: an integer, or ``("count", loop, scale,
    offset)`` (``_affine``) where it moves with the count of one loop of ``counts``, which
    holds each by the value its body takes as its count; None for any other index."""
    owner = value.owner
    name = getattr(owner, "name", "")
    if not name:  # a block argument
        return ("count", value, 1, 0) if value in counts else None
    if name == "arith.constant" and _span(str(value.type)) is not None:
        return _integer(owner.attributes["value"])
    if name in _INT:
        a, b = (_index(operand, counts) for operand in owner.operands)
        return None if a is None or b is None else _affine(name, a, b)
    return None


def _runs(op, region: int, counts: dict) -> dict | None:
    """The loops around the first block of ``op``'s region ``region``, as ``counts`` holds those
    around ``op`` -- by the value each body takes as its count, with the values it takes --
    where that block runs whenever ``op`` does: a scope's; the side of a branch a number takes;
    the body of a loop that is a count CUDA-Q makes (``_counting``) from, to and by numbers and
    runs at least once, its own count added. None where the block may not run."""
    if op.name == "cc.scope":
        return counts
    if op.name == "cc.if":
        test = op.operands[0].owner
        if getattr(test, "name", "") != "arith.constant":
            return None
        return counts if region == (0 if _integer(test.attributes["value"]) else 1) else None
    counting = _counting(op) if op.name == "cc.loop" and region == 1 else None
    if counting is None:
        return None
    at, compare, against, stepper, by, _, _ = counting
    start, bound, step = (_index(value, counts) for value in (op.operands[at], against, by))
    if not all(type(n) is int for n in (start, bound, step)):
        return None
    passes = _passes(_integer(compare.attributes["predicate"]), start, bound,
                     step if stepper.name == "arith.addi" else -step)
    if not passes:
        return None
    return {**counts, op.regions[1].blocks[0].arguments[at]: passes}


def _element(kind) -> str:
    """The type of what a pointer type, ``kind``, points at, an array's elements for an array."""
    inner = str(kind)[len("!cc.ptr<"):-1]
    return (inner[len("!cc.array<"):].rsplit(" x ", 1)[0] if inner.startswith("!cc.array<")
            else inner)


def _within(kernel, address, lists: dict, counts: dict) -> None:
    """Hold a read of ``kernel``'s own function that runs whenever the kernel does, a
    ``cc.load`` at ``address``, to the length of the list it reads, where ``lists`` has that
    list: by the pointer a list's elements are read through, what a refusal calls the list,
    its length at this call, and whether the call hands it. At a number, or at every value of
    the count of a loop around it, ``counts`` (``_runs``), where the index is that count times
    a number plus a number: at the count's first and last values, and so at all. The address
    is followed back through offsets, and through casts that keep the type of the elements.
    A read outside the list raises ``IndexError``; any other read is not judged."""
    at = 0
    while address not in lists:
        step = address.owner
        name = getattr(step, "name", "")
        if name == "cc.compute_ptr":
            raw = step.attributes["rawConstantIndices"]
            if len(raw) != 1:
                return
            by = _index(step.operands[1], counts) if raw[0] == _DYNAMIC_INDEX else raw[0]
            if by is None:
                return
            at = at + by if type(at) is type(by) is int else _affine("arith.addi", at, by)
            if at is None:
                return
        elif name != "cc.cast" or (_element(step.operands[0].type)
                                   != _element(step.results[0].type)):
            return
        address = step.operands[0]
    what, length, handed = lists[address]
    if type(at) is tuple:
        _, loop, scale, offset = at
        ends = [scale * n + offset for n in (counts[loop][0], counts[loop][-1])]
    else:
        ends = [at]
    if max(ends) >= length:
        element, side = max(ends), "past the list's end"
    elif min(ends) < 0:
        element, side = min(ends), "before the list's start"
    else:
        return
    count = "no values" if not length else "1 value" if length == 1 else f"{length} values"
    span = ("" if not length else ", element 0" if length == 1
            else f", elements 0 to {length - 1}")
    holds = (f"a list this call hands {count}{span}" if handed
             else f"which holds {count} at this call{span}")
    remedy = ("Read at an index of 0 or more: CUDA-Q counts from the end at a literal -1 alone, "
              "and takes a bool of True as -1." if element < 0 else
              "Hand it a list as long as it reads, or read only what it is handed." if handed
              else "Capture a list as long as it reads, or read only what it holds.")
    raise IndexError(
        f"cuqml: kernel '{kernel.name}' reads element {element} of {what}, {holds}. CUDA-Q "
        f"does not check the index: it reads {side} and hands the simulator whatever lies "
        f"there, which can change from one call to the next, so the kernel has no answer "
        f"here. {remedy}")


def written(kernel, kinds: tuple[str, ...], widths: tuple[int, ...], reading=None,
            unrolled: bool = False, plainly: bool = False, fixed=None) -> list:
    """The rotations about one axis (``_ROTATIONS``) ``kernel`` writes, as CUDA-Q runs it: a
    kernel it calls read in place of the call, on the qubits it is handed -- undone, in
    reverse with every angle negated, where the call is ``cudaq.adjoint``'s, and under the
    controls of ``cudaq.control``'s; an ``exp_pauli`` as the rotations NVQIR makes of it by
    its word, where only the rz takes a call's controls; a scope where it stands; a branch
    where a number decides it, and the values it yields; and a loop CUDA-Q can count -- a
    count compared with a bound and stepped by a number, in the loop's step or at the end of
    its body -- as many times as it runs, its body read once for all its passes where nothing
    in it moves with the count but the column of an argument it picks, unless ``unrolled``.
    What the kernel captured from Python, and each of its fixed arguments, ``fixed`` by
    position, is read as CUDA-Q binds it at this call -- a number, a Pauli word, a list's
    length and elements, a tuple's or a dataclass's numbers -- and arithmetic as CUDA-Q emits
    it: Python's ``%`` is unsigned, a float's truth an unordered ``!=``, ``int()`` of a float
    and ``**`` of integers read where they land inside their type. A number the kernel stores
    is read back where it is loaded, save one stored in a branch no number decides or a loop
    CUDA-Q cannot count, which may not run. ``reading`` is what ``dependence`` read, which this
    reads on from rather than reduce the kernel again.

    Some numbers this computes otherwise than CUDA-Q (docs/known-limits.md): two booleans put
    in order, which CUDA-Q takes as signed one-bit integers, true below false; an integer past
    its type, which CUDA-Q wraps; a bool CUDA-Q widens by its sign, a negative integer it takes
    as unsigned. It reads on from them as Python computes them. A loop that changes a value it
    carries beside its count, or steps the count in its body; a float's truth, or another
    comparison of floats than the six ordered ones; ``int()`` of a float; an integer power; a
    Pauli word read from a list or a call -- these it reads only in a kernel where it computes
    no such number. Where it computes one, it reads the kernel again ``plainly``: without them.

    Qubits are numbered as CUDA-Q numbers them, measured: where every register the kernel
    allocates at its top level has a size written in CUDA-Q's own IR, those first, in order,
    and any other -- one a kernel it calls allocates, its own top level's at its entry, or one
    allocated in a loop or a branch -- when it is reached, after them; where one is sized at
    run time, each in the order it is reached. So only the kernel's own at its top level are
    numbered here -- and where one is sized at run time, those before any other is reached.

    Each rotation in program order, as ``(gate, controls, targets, angle, times, loops)``: its
    controls and its targets as qubit numbers, each None where one is picked by what is not
    read, and in place of a qubit with no number the words for why it has none; the angle,
    ``.adj`` taken into it: ``("col", c)`` for column ``c`` of the argument block,
    ``("neg", c)`` for that negated -- ``c`` None for a column a count picks, or, in a loop
    read once for all its passes, ``("count", loop, scale, offset)`` for the column ``scale *
    n + offset`` at its count ``n`` -- ``("const", v)`` for a number as CUDA-Q computes it,
    ``("near", v)`` for one the C library computes from numbers (``_ROUNDED_ONCE``), ``_OTHER``
    for any other, such as a number a called kernel returns; how many times it runs, or, where
    that is not known, the words for what keeps it from being known; and the loops read once
    for all their passes that it stands in, outermost first, each as its number and the values
    its count takes, in the order it runs them. A gate of None stands for every rotation,
    where the kernel calls what is no kernel, or branches between blocks. Anything this does
    not follow is ``Untranslatable``, and nothing else is raised.
    """
    from cudaq.mlir.ir import FloatAttr, IntegerAttr, StringAttr

    functions = dict(reading or {})
    cells = [0]         # the storage the kernel makes, numbered as it is made
    memory: dict = {}   # (storage, index) -> what was stored there last
    stores = [0, False]  # how many stores ran, and whether one went where it is not read
    otherwise = [0]     # how many numbers this has computed otherwise than CUDA-Q
    newly = [0]         # how many times it read what it reads only where it computes none
    taken: dict = {}    # a loop read once for all its passes, by number -> its count's values
    around: list = []   # (number, values) of each such loop around what is read now
    numbers = itertools.count()
    # CUDA-Q's numbering, as far as it is read here: how many of the kernel's own qubits at its
    # top level are numbered so far, and once no more are, the words for why.
    declared = _sized(kernel)
    numbering: list = [0, None]

    def function(k):
        """As ``dependence`` reads it: the formal arguments that vary from row to row, and
        what is known of the others, the fixed arguments and what CUDA-Q lifted in."""
        if k not in functions:
            module, func, known = _reduced(k, widths if k is kernel else (),
                                           fixed=fixed if k is kernel else None)
            blocks = list(func.regions[0].blocks)
            varying = [arg for arg in blocks[0].arguments if arg not in known]
            functions[k] = blocks, varying, known, module
        return functions[k]

    def quantum(value) -> bool:
        return str(value.type).startswith(("!quake.ref", "!quake.veq"))

    def segments(op) -> list:
        """An operation's operands by kind -- angles, controls, targets -- as counts."""
        return [int(n) for n in str(op.attributes["operandSegmentSizes"])
                .split(":")[1].rstrip(">").split(",")]

    def joined(over, controls):
        """A call's controls before a gate's own; None where either is not read."""
        return None if over is None or controls is None else over + controls

    def size_of(kind: str):
        """A register type's size, or None where it is sized at run time."""
        return 1 if kind == "!quake.ref" else int(kind[11:-1]) if kind[11:-1].isdigit() else None

    def unread(reason) -> str | None:
        """The words for why a value is not read, where it says: ``("other", words)``."""
        return reason[1] if type(reason) is tuple and len(reason) == 2 and (
            reason[0] == "other") else None

    def after(what: str) -> tuple:
        """``what``, not read where this computes a number otherwise than CUDA-Q."""
        return ("other", f"{what}, which this reads only in a kernel where it computes no number "
                         f"otherwise than CUDA-Q, as it does two booleans put in order or an "
                         f"integer past its type")

    if declared is not None and [
            size_of(str(op.operation.results[0].type)) for op in function(kernel)[0][0].operations
            if op.operation.name == "quake.alloca"] != declared:
        # The reduction read writes in what CUDA-Q binds at run time, and may fold away what
        # that switches off: where its top level allocates other registers than CUDA-Q's own IR
        # does there, which is which is not told, and none is numbered.
        numbering[1] = (f"a qubit '{kernel.name}' allocates at its top level, where the IR read "
                        f"allocates other registers than CUDA-Q's own")

    def flattened(k, bound: list, times, over: tuple | None, top: bool) -> list:
        blocks, formals, lifted, _ = function(k)
        if len(blocks) != 1:
            return [(None, None, None, _OTHER, f"kernel '{k.name}' branches between blocks", ())]
        values: dict = {}  # a value -> what it reads: an angle, an integer, a list, storage
        wires: dict = {}   # a value -> the qubits it is
        for arg, what in zip(formals, bound):
            (wires if quantum(arg) else values)[arg] = what
        for arg, what in lifted.items():
            parts = _parts(what)
            values[arg] = ("held", parts) if parts is not None else _number(what)
        out: list = []

        def folded() -> str:
            """Why a loop that changes a value carried beside its count, or steps the count in
            its body, is not counted: a number computed otherwise than CUDA-Q may decide it."""
            return (f"a loop holds it that changes a value carried beside its count, or steps "
                    f"the count in its body, which this counts only in a kernel where it "
                    f"computes no number otherwise than CUDA-Q, as it does two booleans put in "
                    f"order or an integer past its type, in kernel '{k.name}'")

        def value(v):
            if v not in values:
                owner = v.owner
                values[v] = _OTHER if not hasattr(owner, "name") else evaluate(owner)
            return values[v]

        def evaluate(op):
            name, operands = op.name, list(op.operands)
            if name == "arith.constant":
                attr = op.attributes["value"]
                return (("const", float(FloatAttr(attr).value)) if FloatAttr.isinstance(attr)
                        else _integer(attr) if IntegerAttr.isinstance(attr) else _OTHER)
            if name == "quake.veq_size":
                register = wires.get(operands[0])
                return _OTHER if register is None else len(register)
            if name == "cc.alloca":
                cells[0] += 1
                return ("cell", cells[0], 0)
            read = [value(operand) for operand in operands]
            found = evaluated(op, name, operands, read)
            # What is made of a number not read for a reason is not read, for that reason.
            return found if found is not _OTHER else next(
                (r for r in read if unread(r) is not None), _OTHER)

        def evaluated(op, name, operands, read):
            kind = [r[0] if isinstance(r, tuple) else type(r).__name__ for r in read]
            into = str(op.results[0].type) if len(op.results) else ""
            if name == "arith.negf":
                return (_negated(read[0]) if kind[0] in ("col", "neg", "const", "near")
                        else _OTHER)
            if name != _SINGLE and (name in _UNARY or name in _BINARY or name in _ROUNDED_ONCE):
                # A function of numbers: CUDA-Q's to the bit where IEEE rounds it once, and the
                # C library's elsewhere, near it. Of anything else, no number. A rounding to
                # single precision is a cast, read below.
                if into != "f64" or not kind or any(c not in ("const", "near") for c in kind):
                    return _OTHER
                once = name in _ROUNDED_ONCE
                try:
                    number = float((_ROUNDED_ONCE.get(name) or _LIBM[name])(
                        *(r[1] for r in read)))
                except (KeyError, ArithmeticError, ValueError):
                    return _OTHER
                return ("const" if once and "near" not in kind else "near"), number
            if name in ("cc.cast", "arith.extf", "arith.truncf"):
                signed = name == "cc.cast" and "sint" in op.attributes
                if into.startswith("!cc."):
                    return read[0]
                if kind[0] == "int":
                    return converted(read[0], str(operands[0].type), into, signed)
                if kind[0] in ("const", "near") and _span(into) is not None:
                    return truncated(read[0], into, signed)
                if kind[0] == "const" and into == "f32":
                    # The number float32 rounds it to; an argument's made narrower is none.
                    return _single(read[0])
                return read[0] if kind[0] in ("const", "near") and into == "f64" or (
                    kind[0] == "const" and into.startswith("f")) or (
                    kind[0] in ("col", "neg") and into == str(operands[0].type) == "f64") else (
                    _OTHER)
            if name in ("arith.sitofp", "arith.uitofp"):
                return (converted(read[0], str(operands[0].type), into, name == "arith.sitofp")
                        if kind[0] == "int" else _OTHER)
            if name in ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui",
                        "arith.trunci"):
                if kind[0] == "count" and name in ("arith.index_cast", "arith.extsi"):
                    return read[0]
                return (converted(read[0], str(operands[0].type), into,
                                  name in ("arith.extsi", "arith.index_cast"))
                        if kind[0] == "int" else _OTHER)
            if name in _INT and "count" in kind and set(kind) <= {"int", "count"}:
                found = _affine(name, *read)
                return _OTHER if found is None else found
            if name in _INTEGER or name in _UNSIGNED:
                if kind != ["int", "int"] or name not in _INT and name not in (
                        "arith.andi", "arith.ori", "arith.xori") and not read[1]:
                    return _OTHER
                if name in _INTEGER:
                    found = _INTEGER[name](*read)
                    if found not in (_span(into) or _span("i64")):
                        otherwise[0] += 1  # CUDA-Q wraps it
                    return found
                bits = int(into[1:]) if into[1:].isdigit() else 64
                a, b = (r % 2 ** bits for r in read)
                if not b:
                    return _OTHER
                found = _UNSIGNED[name](a, b)
                return found - 2 ** bits if found >= 2 ** (bits - 1) else found
            if name == "arith.cmpi":
                if kind != ["int", "int"]:
                    return _OTHER
                test = _integer(op.attributes["predicate"])
                a, b = (r % 2 ** 64 for r in read) if test >= 6 else read
                found = int(_CMPI[test](a, b))
                if 2 <= test <= 5 and str(operands[0].type) == "i1" and (
                        found != _CMPI[test](-a, -b)):
                    otherwise[0] += 1  # CUDA-Q puts true below false
                return found
            if name == "arith.cmpf":
                if not kind or any(c not in ("const", "near") for c in kind):
                    return _OTHER
                test = _integer(op.attributes["predicate"])
                if "near" in kind:
                    return ("other", "a comparison of a number the C library computes, which "
                                     "this reads only near the number CUDA-Q computes")
                if test not in _ORDERED:
                    if plainly:
                        return after("a float's truth, or another comparison of floats than "
                                     "the six ordered ones")
                    newly[0] += 1
                return int(_CMPF[test](read[0][1], read[1][1]))
            if name == "math.ipowi":
                if kind != ["int", "int"]:
                    return _OTHER
                if plainly:
                    return after("an integer power")
                base, power = read
                if power < 0:
                    return "other", f"an integer power to the negative exponent {power}"
                if abs(base) > 1 and power >= 64 or base ** power not in (
                        _span(into) or _span("i64")):
                    return "other", f"an integer power past {into}, which CUDA-Q wraps"
                newly[0] += 1
                return base ** power
            if name == "arith.select":
                return (read[1] if read[0] else read[2]) if kind[0] == "int" else _OTHER
            if name in ("cc.sequence_data", "cc.stdvec_data"):
                return {"vec": lambda: ("ptr", read[0][1], 0, read[0][2]),
                        "held": lambda: ("hptr", read[0][1], 0),
                        "mvec": lambda: ("cell", read[0][1], read[0][2])}.get(
                            kind[0], lambda: _OTHER)()
            if name == "cc.compute_ptr":
                raw = [int(s) for s in str(op.attributes["rawConstantIndices"])
                       .split(":", 1)[1].rstrip(">").split(",")]
                dynamic = iter(read[1:])
                index = [next(dynamic) if r == _DYNAMIC_INDEX else r for r in raw]
                if kind[0] not in ("ptr", "hptr", "cell") or len(index) != 1:
                    return _OTHER
                base = read[0]
                at, step = base[2], index[0]
                if isinstance(at, int) and isinstance(step, int):
                    at += step
                elif kind[0] == "ptr" and at is not None and all(
                        isinstance(v, int) or type(v) is tuple and v[0] == "count"
                        for v in (at, step)):
                    # An argument's element a count picks, in a loop read once for all its
                    # passes: a column that is a function of the count.
                    at = _affine("arith.addi", at, step)
                else:
                    at = None
                return (base[0], base[1], at, *base[3:])
            if name == "cc.load":
                if stores[1] or kind[0] not in ("ptr", "hptr", "cell"):
                    return _OTHER
                _, where, at, *size = read[0]
                if at is None:
                    return ("col", None) if kind[0] == "ptr" else _OTHER
                if type(at) is tuple:
                    # Inside the argument at the count's first and last values, and so at all.
                    _, loop, scale, offset = at
                    return (("col", ("count", loop, scale, offset + where)) if all(
                        0 <= scale * n + offset < size[0] for n in (taken[loop][0],
                                                                     taken[loop][-1]))
                            else ("col", None))
                if kind[0] == "ptr":
                    return ("col", where + at) if 0 <= at < size[0] else _OTHER
                if kind[0] == "hptr":
                    return _number(where[at]) if 0 <= at < len(where) else _OTHER
                return memory.get((where, at), _OTHER)
            if name in ("cc.sequence_init", "cc.stdvec_init") and len(read) == 2:
                if kind[1] != "int" or kind[0] not in ("ptr", "hptr", "cell") or (
                        not isinstance(read[0][2], int)):
                    return _OTHER
                (_, where, at, *size), length = read
                return {"ptr": lambda: ("vec", where + at, min(length, size[0] - at)),
                        "hptr": lambda: ("held", where[at:at + length]),
                        "cell": lambda: ("mvec", where, at, length)}[kind[0]]()
            if name in ("cc.sequence_size", "cc.stdvec_size"):
                return {"vec": lambda: read[0][2], "held": lambda: len(read[0][1]),
                        "mvec": lambda: read[0][3]}.get(kind[0], lambda: _OTHER)()
            if name == "cc.extract_value" and kind[0] == "held":
                at = re.search(r"\[(\d+)\]", str(op))
                parts = read[0][1]
                return (_number(parts[int(at.group(1))]) if at and int(at.group(1)) < len(parts)
                        else _OTHER)
            return _OTHER

        def converted(n: int, source: str, into: str, signed: bool):
            """Integer ``n`` of type ``source`` as type ``into`` -- an integer or a float -- the
            bits extended by their sign where ``signed``. Where CUDA-Q gets another number --
            from a bool widened by its sign, a negative integer taken as unsigned, one past its
            new type -- this counts it, and goes on with ``n``'s own."""
            span, wide = _span(into), _span(source)
            if (signed and source == "i1" and n or span is not None and n not in span
                    or not signed and n < 0 and (span is None or wide is not None
                                                  and span.stop > wide.stop)):
                otherwise[0] += 1
            return ("const", float(n)) if span is None and into.startswith("f") else n

        def truncated(number: tuple, into: str, signed: bool):
            """``int()`` of a number as type ``into``: truncated toward nothing where it lands
            inside the type, and not where it does not -- CUDA-Q leaves that undefined -- nor where
            it is the C library's, nor ``plainly``."""
            if number[0] == "near":
                return "other", ("int() of a number the C library computes, which this reads "
                                 "only near the number CUDA-Q computes")
            if plainly:
                return after("int() of a float")
            n = math.trunc(number[1]) if math.isfinite(number[1]) else None
            if n is None or n not in _span(into) or n < 0 and not signed:
                return "other", f"int() of {number[1]!r}, which does not land inside {into}"
            newly[0] += 1
            return n

        def qubits(operands) -> tuple | None:
            parts = [wires.get(operand) for operand in operands]
            return None if None in parts else sum(parts, ())

        def inside(blocks) -> list:
            """What every operation in ``blocks`` defines, however deep: read anew each pass."""
            found = []
            for block in blocks:
                found += block.arguments
                for op in block.operations:
                    found += op.operation.results
                    found += inside(b for r in op.operation.regions for b in r.blocks)
            return found

        def loop(op, times) -> None:
            regions = list(op.regions)
            body = (regions[1].blocks[0] if len(regions) > 1 and len(regions[1].blocks) == 1
                    else None)
            counted = body is not None and isinstance(times, int) and count(op, body)
            if not isinstance(counted, tuple):
                why = times if isinstance(times, str) else counted or (
                    f"a loop CUDA-Q cannot count holds it, in kernel '{k.name}'")
                for block in (b for r in regions for b in r.blocks):
                    values.update(dict.fromkeys(block.arguments, _OTHER))
                    visit(block, why, False)
                values.update(dict.fromkeys(op.results, _OTHER))
                return
            at, passes, carried, changed, ends = counted
            mark, ran = len(out), stores[0]
            once = False
            if not unrolled and len(passes) > 1:
                # The body once for all its passes, where nothing in it moves with the count
                # but the column of an argument it picks, a function of it: every rotation on
                # qubits that are read, and nothing stored; a value carried round that a pass
                # changes is read as no number.
                number = next(numbers)
                taken[number] = passes
                values.update(zip(body.arguments, carried))
                values.update((body.arguments[n], _OTHER) for n in changed)
                values[body.arguments[at]] = ("count", number, 1, 0)
                around.append((number, passes))
                visit(body, times * len(passes), False)
                around.pop()
                once = stores[0] == ran and all(
                    controls is not None and targets is not None and isinstance(n, int)
                    for _, controls, targets, _, n, _ in out[mark:])
                if not once:
                    del out[mark:]
            if not once:
                defined = inside([body])
                for n in passes:
                    for v in defined:
                        values.pop(v, None)
                        wires.pop(v, None)
                    values.update(zip(body.arguments, carried))
                    values[body.arguments[at]] = n
                    visit(body, times, False)
                    for c in changed:
                        carried[c] = value(ends[c])
            values.update(dict.fromkeys(op.results, _OTHER))

        def count(op, body):
            """Which value a loop carries is its count (``_counting``), the values that takes,
            the values carried beside it, those of them a pass changes, and, where its body
            steps the count or changes one, what the body carries on; False where the loop is no
            count CUDA-Q makes, or the words for why it is not counted here.

            Where the body steps the count, or changes another value carried, the loop is
            counted only where every number the count takes is inside its type, and not
            ``plainly``."""
            counting = _counting(op)
            if counting is None:
                return False
            at, compare, against, stepper, by, inside_body, ends = counting
            changed = [n for n, (end, arg) in enumerate(zip(ends, body.arguments))
                       if n != at and end != arg]
            carried = [value(v) for v in op.operands]
            start, bound, increment = carried[at], value(against), value(by)
            if not all(isinstance(n, int) for n in (start, bound, increment)):
                return next((f"a loop counted by what this does not evaluate holds it -- "
                             f"{unread(n)} --, in kernel '{k.name}'"
                             for n in (start, bound, increment) if unread(n) is not None), False)
            sign = 1 if stepper.name == "arith.addi" else -1
            passes = _passes(_integer(compare.attributes["predicate"]), start, bound,
                             sign * increment)
            if passes is None:
                return False
            if changed or inside_body:
                compared = compare.operands[0]
                span = _span(str(compared.type))
                if plainly:
                    return folded()
                if span is None or any(n not in span for n in (
                        start, bound, increment, start + len(passes) * sign * increment)):
                    return (f"a loop whose count leaves {compared.type} holds it, in kernel "
                            f"'{k.name}'")
                newly[0] += 1
                return at, passes, carried, changed, ends
            return at, passes, carried, changed, None

        def call(op, name, operands, times) -> None:
            callee = getattr(lifted.get(operands[0]), "decorator", None) if operands else None
            values.update(dict.fromkeys(op.results, _OTHER))
            if callee is None:
                out.append((None, None, None, _OTHER, f"kernel '{k.name}' calls what is no "
                                                      f"kernel it captured ('{name}')",
                            tuple(around)))
                return
            n = len(function(callee)[1])
            actuals = operands[len(operands) - n:]
            # cudaq.control's controls go on to what the called kernel writes, before its own.
            ctrl = qubits(operands[1:len(operands) - n]) if name == "quake.apply" else ()
            depth = len(around)
            inner = flattened(callee, [wires.get(a) if quantum(a) else value(a)
                                       for a in actuals], times, joined(over, ctrl), False)
            if name == "quake.apply" and "is_adj" in op.attributes:
                # Undone: in reverse, the passes of the called kernel's own loops too.
                inner = [(gate, controls, targets, _negated(angle), n, loops[:depth] + tuple(
                    (number, passes[::-1]) for number, passes in loops[depth:]))
                         for gate, controls, targets, angle, n, loops in reversed(inner)]
            out.extend(inner)

        def exp_pauli(op, operands, times) -> None:
            """The rotations NVQIR makes of an exp_pauli, as ``_torch._paired`` reads them: a
            quarter turn about X either side of each Y of its word, and rz at minus twice its
            angle, under its controls and those of the calls it stands in, on the last qubit
            the word acts on. NVQIR puts no control on the quarter turns."""
            parts = segments(op)
            controls = joined(over, qubits(operands[parts[0]:parts[0] + parts[1]]))
            targets = qubits(operands[parts[0] + parts[1]:sum(parts[:3])])
            found = None  # a word read as a value: one a list holds, or a call hands on
            if "pauliLiteral" in op.attributes:
                word = StringAttr(op.attributes["pauliLiteral"]).value
            elif operands[-1] in lifted:
                word = str(lifted[operands[-1]])
            else:
                found = value(operands[-1])
                found = found[1] if type(found) is tuple and found[0] == "word" else None
                word = None if plainly else found
                if word is not None:
                    newly[0] += 1
            angle = value(operands[0]) if parts[0] else _OTHER
            twice = ((angle[0], -2.0 * angle[1]) if isinstance(angle, tuple)
                     and angle[0] in ("const", "near") else _OTHER)
            loops = tuple(around)
            why = ("an exp_pauli whose qubits are not read" if controls is None or targets is None
                   else after("an exp_pauli's Pauli word, from a list or a call")[1]
                   if word is None and found is not None else
                   "an exp_pauli whose Pauli word is not read as a letter of I, X, Y or Z for "
                   "each of its qubits" if word is None or len(word) != len(targets)
                   or set(word) - set("IXYZ") else None)
            if why is not None:
                out.extend((gate, None, None, _OTHER, f"{why}, in kernel '{k.name}'", loops)
                           for gate in ("rz", "rx"))
                return
            acts = [q for q, letter in zip(targets, word) if letter != "I"]
            turned = [q for q, letter in zip(targets, word) if letter == "Y"]
            if acts:
                out.extend(("rx", (), (q,), ("const", 0.5 * math.pi), times, loops)
                           for q in turned)
                out.append(("rz", controls, (acts[-1],), twice, times, loops))
                out.extend(("rx", (), (q,), ("const", -0.5 * math.pi), times, loops)
                           for q in reversed(turned))

        def allocate(op, operands, top: bool) -> None:
            """A register's qubits: numbered on from the last where CUDA-Q numbers them as
            here, and otherwise the words for why they have no number."""
            size = size_of(str(op.results[0].type))
            size = value(operands[0]) if size is None and operands else size
            if top and numbering[1] is None and isinstance(size, int):
                wires[op.results[0]] = tuple(range(numbering[0], numbering[0] + size))
                numbering[0] += size
                return
            source = (f"kernel '{k.name}', which '{kernel.name}' calls, allocates"
                      if k is not kernel else f"'{kernel.name}' allocates in a loop or a branch")
            why = numbering[1] if top else f"a qubit {source}"
            if not top and declared is None and numbering[1] is None:
                # Beside a register sized at run time, CUDA-Q numbers every qubit in the order
                # it reaches it, its own and these alike.
                numbering[1] = (f"a qubit '{kernel.name}' allocates at its top level after one "
                                f"{source}, beside a register sized at run time")
            if top and not isinstance(size, int):
                numbering[1] = numbering[1] or (f"a qubit '{kernel.name}' allocates at its top "
                                                f"level after a register sized by what is not "
                                                f"read")
            if isinstance(size, int):
                wires[op.results[0]] = (why,) * size

        def visit(block, times, top: bool) -> None:
            for op in block.operations:
                op = op.operation
                name = op.name
                # The operands of what is read below; none listed of what is only passed over.
                operands = list(op.operands) if name.startswith("quake.") or "call" in name or (
                    name in ("cc.store", "cc.if")) else ()
                if name == "quake.alloca":
                    allocate(op, operands, top)
                elif name == "quake.extract_ref":
                    index = (int(IntegerAttr(op.attributes["rawIndex"]).value)
                             if len(operands) == 1 else value(operands[1]))
                    register = wires.get(operands[0])
                    if register is not None and isinstance(index, int) and (
                            0 <= index < len(register)):
                        wires[op.results[0]] = register[index:index + 1]
                elif name == "quake.relax_size":
                    wires[op.results[0]] = wires.get(operands[0])
                elif name == "quake.concat":
                    wires[op.results[0]] = qubits(operands)
                elif name == "quake.subveq":
                    register = wires.get(operands[0])
                    bounds = [value(operand) for operand in operands[1:]] or [
                        int(IntegerAttr(op.attributes[key]).value)
                        for key in ("rawLower", "rawUpper") if key in op.attributes]
                    if register is not None and len(bounds) == 2 and all(
                            isinstance(b, int) for b in bounds):
                        wires[op.results[0]] = register[bounds[0]:bounds[1] + 1]
                elif "call" in name or name == "quake.apply":
                    call(op, name, operands, times)
                elif name == "quake.exp_pauli":
                    exp_pauli(op, operands, times)
                elif name.startswith("quake.") and name[6:] in _ROTATIONS:
                    parts = segments(op)
                    angle = value(operands[0]) if parts[0] else _OTHER
                    angle = (angle if isinstance(angle, tuple) and angle[0] in (
                        "col", "neg", "const", "near") else _OTHER)
                    out.append((name[6:],
                                joined(over, qubits(operands[parts[0]:parts[0] + parts[1]])),
                                qubits(operands[parts[0] + parts[1]:sum(parts[:3])]),
                                _negated(angle) if "is_adj" in op.attributes else angle,
                                times, tuple(around)))
                elif name == "cc.store":
                    stores[0] += 1
                    where = value(operands[1])
                    if isinstance(where, tuple) and where[0] == "cell" and where[2] is not None:
                        # In a branch no number decides, or a loop CUDA-Q cannot count, the
                        # store may not run: what is there after it is not known.
                        memory[where[1], where[2]] = (value(operands[0])
                                                      if isinstance(times, int) else _OTHER)
                    else:
                        stores[1] = True
                elif name == "cc.scope":
                    for inner in (b for r in op.regions for b in r.blocks):
                        visit(inner, times, False)
                elif name == "cc.if":
                    test = value(operands[0])
                    regions = list(op.regions)
                    chosen = ((regions[:1] if test else regions[1:2])
                              if isinstance(test, int) else regions)
                    why = times if isinstance(test, int) else (
                        f"a branch on what this does not evaluate holds it -- {unread(test)} --, "
                        f"in kernel '{k.name}'" if unread(test) is not None else
                        f"a branch on what is not known before the kernel runs holds it, in "
                        f"kernel '{k.name}'")
                    for region in chosen:
                        for inner in region.blocks:
                            visit(inner, why, False)
                    # What the branch taken yields, where a number decides it: an `and`, an
                    # `or`, a variable each side assigns.
                    ends = [list(b.operations)[-1].operation for r in chosen for b in r.blocks]
                    yielded = ([value(v) for v in ends[0].operands]
                               if isinstance(test, int) and len(ends) == 1 else [])
                    values.update(zip(op.results, yielded) if len(yielded) == len(op.results)
                                  else dict.fromkeys(op.results, _OTHER))
                elif name == "cc.loop":
                    loop(op, times)
                elif len(op.regions) and any(len(region.blocks) for region in op.regions):
                    for inner in (b for r in op.regions for b in r.blocks):
                        visit(inner, f"'{name}', which this does not follow, holds it, in "
                                     f"kernel '{k.name}'", False)
                    values.update(dict.fromkeys(op.results, _OTHER))

        visit(blocks[0], times, top)
        return out

    offsets = [sum(widths[:k]) for k in range(len(widths))]
    entry = [("vec", offset, width) if kind == "list" else ("col", offset)
             for kind, offset, width in zip(kinds, offsets, widths) if kind != "fixed"]
    try:
        found = flattened(kernel, entry, 1, (), True)
        if otherwise[0] and newly[0] and not plainly:
            # A number computed otherwise than CUDA-Q may decide what was read only where none
            # is: the kernel is read again without it.
            return written(kernel, kinds, widths, functions, unrolled, plainly=True,
                           fixed=fixed)
        return found
    except Untranslatable:
        raise
    except Exception as e:  # noqa: BLE001 -- a reading that fails is said so, by name
        raise Untranslatable(f"reading kernel '{kernel.name}' failed: {type(e).__name__}: "
                             f"{' '.join(str(e).split())[:200]}") from e


def computed(exprs: list, row: list[float]) -> list[float]:
    """Each of ``exprs`` at one row of the argument block, as CUDA-Q's compiled kernel
    computes it: in float64, by ``_LIBM`` -- and, where ``math`` raises, by torch, whose
    infinity or no number is IEEE's. ``compile_slots`` computes the same in torch, for a
    batch; this is what an angle CUDA-Q handed over is compared with, float for float.
    Read off a list, not on Python's stack: a sum can be as deep as a loop is long."""
    done: dict = {}  # id(node) -> its value; the nodes are alive while ``exprs`` is
    for expr in exprs:
        pending = [expr]
        while pending:
            node = pending[-1]
            if id(node) in done:
                pending.pop()
                continue
            leaf = node[0] in ("col", "const")
            below = [] if leaf else [child for child in node[1:] if id(child) not in done]
            if below:
                pending.extend(below)
                continue
            if leaf:
                value = row[node[1]] if node[0] == "col" else node[1]
            else:
                operands = [done[id(child)] for child in node[1:]]
                try:
                    value = float(_LIBM[node[0]](*operands))
                except (KeyError, ArithmeticError, ValueError):
                    exact = _UNARY.get(node[0]) or _BINARY[node[0]]
                    value = float(exact(*(torch.tensor(v, dtype=torch.float64)
                                          for v in operands)))
            done[id(node)] = value
            pending.pop()
    return [done[id(expr)] for expr in exprs]


def compile_slots(exprs: list, slots: list[int]):
    """One torch function of the ``(batch, n)`` argument block, giving the chosen slots.

    The arithmetic runs a level at a time, not a node at a time: every operation of one
    kind at one depth is one batched torch op over the values it reads, so a different
    ``xs[i] * ws[k]`` at each of forty gates is one multiply, forward and backward, rather
    than forty. A value many gates share, ``2 * gamma`` at every gate of a layer, is
    computed once.

    The function returns a block of values in the argument block's dtype, computed in
    float64, and the slot map says which column of it each slot is, for the caller to
    gather. Also returned: the argument columns read, which is how an unused one is
    still noticed; and the operations the function applies.
    """
    # Each distinct node gets a number, after the nodes it reads. An operation is told
    # from another by its name and its operands' numbers, never by its own hash, which
    # walks all that is under it, and is reached off a list, not on Python's stack: an
    # angle carried round a loop is as deep as the loop is long.
    number: dict = {}  # a leaf, or an operation on numbered nodes -> its number
    known: dict = {}   # id(operation) -> the number of one already read
    depth: list = []   # by number

    def numbered(node):
        """A leaf's number, given at first sight, or an operation's once it is read."""
        if node[0] not in ("col", "const"):
            return known.get(id(node))
        n = number.get(node)
        if n is None:
            n = number[node] = len(depth)
            depth.append(0)
        return n

    pending = [exprs[s] for s in reversed(slots)]
    while pending:
        node = pending[-1]
        if numbered(node) is not None:
            pending.pop()
            continue
        key = [node[0]]
        for child in node[1:]:
            key.append(numbered(child))
            if key[-1] is None:
                pending.append(child)
                break
        else:
            key = tuple(key)
            n = number.get(key)
            if n is None:
                n = number[key] = len(depth)
                depth.append(1 + max(depth[m] for m in key[1:]))
            known[id(pending.pop())] = n
    # The block starts as the columns read, then the constants, and each level appends
    # its results to it -- so `where`, the block column of a node by number, grows with it.
    columns = sorted(key[1] for key in number if key[0] == "col")
    consts = [key[1] for key in number if key[0] == "const"]
    where = {number["col", c]: i for i, c in enumerate(columns)}
    where.update({number["const", v]: len(columns) + i for i, v in enumerate(consts)})
    groups: dict = {}  # depth -> operation -> the nodes of that depth applying it
    for key, n in number.items():
        if depth[n]:
            groups.setdefault(depth[n], {}).setdefault(key[0], []).append((key, n))
    levels = []
    applies = set()
    for d in range(1, max(depth, default=0) + 1):
        level = []
        for op, nodes in groups[d].items():
            applies.add(op)
            operands = [[where[key[k]] for key, _ in nodes]
                        for k in range(1, len(nodes[0][0]))]
            for _, n in nodes:
                where[n] = len(where)
            level.append((_UNARY.get(op) or _BINARY[op], operands))
        levels.append(level)
    on_device: dict = {}

    def lifted(flat: torch.Tensor) -> torch.Tensor:
        plan = on_device.get(flat.device)
        if plan is None:
            def index(i):
                return torch.tensor(i, dtype=torch.long, device=flat.device)
            plan = on_device[flat.device] = (
                index(columns),
                torch.tensor(consts, dtype=torch.float64, device=flat.device),
                [[(fn, [index(i) for i in operands]) for fn, operands in level]
                 for level in levels])
        read, row, steps = plan
        block = flat.index_select(1, read).to(torch.float64)
        if consts:
            block = torch.cat([block, row.expand(len(block), -1)], dim=1)
        for level in steps:
            block = torch.cat([block, *(fn(*(block[:, i] for i in operands))
                                        for fn, operands in level)], dim=1)
        return block.to(flat.dtype)

    return (lifted, [where[numbered(exprs[s])] for s in slots], set(columns),
            frozenset(applies))
