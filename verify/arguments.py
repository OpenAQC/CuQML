#!/usr/bin/env python3
"""A kernel's arguments reach the batch the way cudaq.observe passes them.

    python verify/arguments.py

``observe_batch``, ``get_state_batch`` and ``sample_batch`` take the kernel's own
arguments as ``*args``, in its own order -- several ``list[float]``, any ``float`` --
exactly as the CUDA-Q call beside each does. Inside, they are laid side by side into one
block and the capture probe is cut the same way, so a slip in either puts an angle on the
wrong argument. That is what is checked here, against CUDA-Q on qpp-cpu for the same
arguments row by row (section 5).

An argument with no batch axis is shared by every row and broadcast in torch. Its
gradient is then the SUM over rows of each row's derivative -- the one place broadcasting
can be wrong while every value is right -- so it is compared against
cudaq.gradients.CentralDifference summed over the rows, not taken on trust.

A variable a kernel captured from Python is an argument as well, to CUDA-Q: it makes one
of each and binds it afresh at every call. The batched calls keep the program a kernel
was captured into, so the checks from ``check_captured_numbers`` on change what a kernel
captured between calls of the same kernel object -- each kind CUDA-Q 0.16 binds -- and
hold every step to CUDA-Q on qpp-cpu at that step.

An argument of another type than ``list[float]`` and ``float`` -- an ``int``, a ``bool``,
a ``list[int]``, a ``cudaq.pauli_word`` -- is a fixed argument: one value for every row,
the circuit captured at it. The checks from ``check_fixed_numbers`` on change such values
between calls of one kernel object, in the same way, and hold each step to CUDA-Q.
"""
from __future__ import annotations

import re
from dataclasses import make_dataclass
from typing import Callable

import cuqml  # noqa: F401  -- before cudaq

import cudaq  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

#: fp32 state against a fp64 reference, the same floor as equivalence.py.
TOL = 1e-4
ROWS = 5


@cudaq.kernel
def data_weights(xs: list[float], w: list[float]):
    q = cudaq.qvector(3)
    ry(xs[0], q[0])
    ry(xs[1], q[1])
    ry(xs[2], q[2])
    x.ctrl(q[0], q[1])
    x.ctrl(q[1], q[2])
    rz(w[0], q[0])
    rx(w[1], q[1])
    ry(w[2], q[2])


@cudaq.kernel
def floats(gamma: float, xs: list[float], beta: float):
    q = cudaq.qvector(2)
    h(q[0])
    ry(xs[0], q[1])
    rz(gamma, q[0])
    x.ctrl(q[0], q[1])
    rx(beta, q[1])


@cudaq.kernel
def sized(n: int, xs: list[float]):
    q = cudaq.qvector(2)
    ry(xs[0], q[0])


@cudaq.kernel
def flips(xs: list[float], w: list[float]):
    q = cudaq.qvector(2)
    rx(xs[0], q[0])
    rx(w[0], q[1])
    mz(q)


@cudaq.kernel
def one_list(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    x.ctrl(q[0], q[1])
    rx(theta[1], q[1])


H = (cudaq.spin.z(0) * cudaq.spin.z(1) + 0.4 * cudaq.spin.x(0)
     - 0.3 * cudaq.spin.y(1) * cudaq.spin.z(2))
H2 = cudaq.spin.z(0) * cudaq.spin.z(1) + 0.4 * cudaq.spin.x(0)


def _report(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<42} {detail}")
    return ok


def _reference(kernel, h, rows):
    cudaq.set_target("qpp-cpu")
    try:
        return torch.tensor([cudaq.observe(kernel, h, *r).expectation() for r in rows],
                            dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")


def check_values_and_shared_gradient() -> bool:
    """(x, w) with w shared: values per row, and both gradients, against CUDA-Q."""
    g = torch.Generator().manual_seed(1)
    xs = torch.randn(ROWS, 3, generator=g, dtype=torch.float32)
    w = torch.randn(3, generator=g, dtype=torch.float32)

    tx, tw = xs.cuda().requires_grad_(), w.cuda().requires_grad_()
    got = cuqml.observe_batch(data_weights, H, tx, tw)
    got.sum().backward()
    rows = [[xs[r].double().tolist(), w.double().tolist()] for r in range(ROWS)]
    dv = (got.detach().double().cpu() - _reference(data_weights, H, rows)).abs().max().item()
    ok = _report("(x, w): value, w shared", dv < TOL,
                 f"max |cuqml - cudaq.observe| = {dv:.2e}")

    cudaq.set_target("qpp-cpu")
    try:
        cd_x, cd_w = [], torch.zeros(3, dtype=torch.float64)
        for r in range(ROWS):
            flat = rows[r][0] + rows[r][1]

            def objective(t):
                return cudaq.observe(data_weights, H, t[:3], t[3:]).expectation()

            grad = list(cudaq.gradients.CentralDifference().compute(flat, objective,
                                                                   objective(flat)))
            cd_x.append(grad[:3])
            cd_w += torch.tensor(grad[3:], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    dx = (tx.grad.double().cpu() - torch.tensor(cd_x, dtype=torch.float64)).abs().max().item()
    dw = (tw.grad.double().cpu() - cd_w).abs().max().item()
    ok &= _report("(x, w): gradient of x, per row", dx < TOL,
                  f"max |cuqml - CentralDifference| = {dx:.2e}")
    ok &= _report("(x, w): gradient of shared w, summed", dw < TOL,
                  f"max |cuqml - sum of CentralDifference| = {dw:.2e}")
    return ok


def check_float_arguments() -> bool:
    """float arguments, one batched and one a plain Python number, around a list."""
    g = torch.Generator().manual_seed(2)
    gamma = torch.randn(ROWS, generator=g, dtype=torch.float32)
    xs = torch.randn(ROWS, 1, generator=g, dtype=torch.float32)
    got = cuqml.observe_batch(floats, H2, gamma.cuda(), xs.cuda(), 0.37).double().cpu()
    ref = _reference(floats, H2, [[float(gamma[r]), xs[r].double().tolist(), 0.37]
                                  for r in range(ROWS)])
    d = (got - ref).abs().max().item()
    return _report("(float, list, number): value", d < TOL,
                   f"max |cuqml - cudaq.observe| = {d:.2e}")


def check_state() -> bool:
    """get_state_batch with two arguments, amplitude for amplitude."""
    g = torch.Generator().manual_seed(3)
    xs = torch.randn(ROWS, 3, generator=g, dtype=torch.float32)
    w = torch.randn(3, generator=g, dtype=torch.float32)
    got = cuqml.get_state_batch(data_weights, xs.cuda(), w.cuda()).cpu()
    cudaq.set_target("qpp-cpu")
    try:
        # Through numpy, as equivalence.py reads it: cudaq.State has no direct path into
        # torch.tensor, but exposes the buffer protocol numpy understands.
        ref = torch.from_numpy(np.stack([np.array(cudaq.get_state(
            data_weights, xs[r].double().tolist(), w.double().tolist()), dtype=complex)
            for r in range(ROWS)]))
    finally:
        cudaq.set_target("cuqml")
    d = (got.to(torch.complex128) - ref).abs().max().item()
    return _report("get_state_batch(x, w): amplitudes", d < TOL,
                   f"max |cuqml - cudaq.get_state| = {d:.2e}")


def check_sample() -> bool:
    """sample_batch with two arguments, on outcomes with nothing random in them."""
    pi = torch.pi
    xs = torch.tensor([[0.0], [pi], [0.0], [pi]], dtype=torch.float32)
    w = torch.tensor([[0.0], [0.0], [pi], [pi]], dtype=torch.float32)
    got = cuqml.sample_batch(flips, xs.cuda(), w.cuda(), shots_count=16).cpu()
    cudaq.set_target("qpp-cpu")
    try:
        want = [int(cudaq.sample(flips, xs[r].double().tolist(), w[r].double().tolist(),
                                 shots_count=16).most_probable(), 2) for r in range(4)]
    finally:
        cudaq.set_target("cuqml")
    ok = all(bool((got[r] == want[r]).all()) for r in range(4))
    # On a failure the detail says what cuqml returned, not the success sentence.
    seen = [sorted(set(got[r].tolist())) for r in range(4)]
    return _report("sample_batch(x, w): outcomes", ok,
                   f"every shot of every row matches cudaq.sample ({want})" if ok
                   else f"cudaq.sample gives {want}, cuqml's shots per row {seen}")


def check_refusals() -> bool:
    """Each argument a batch cannot honour is refused, naming what it needed."""
    x = torch.randn(ROWS, 3, device="cuda")
    w = torch.randn(3, device="cuda")
    cases = [
        # Fixed in place: this row held an int argument refused for its type, `observe_batch
        # (sized, H2, 2, ...)` naming "i64". An int is a fixed argument since the batched
        # calls took them -- one value for every row, as cudaq.observe takes it -- so 2 is
        # answered, and the nearest refusal is a tensor given for it, which is no plain
        # value. check_fixed_numbers holds ints that do shape a circuit, as `sized`'s does not.
        ("a tensor for an int argument", "argument 0 of kernel 'sized' is int, a fixed",
         lambda: cuqml.observe_batch(sized, H2, torch.tensor(2),
                                     torch.randn(ROWS, 1, device="cuda"))),
        ("too few arguments", "takes 2 argument(s), got 1",
         lambda: cuqml.observe_batch(data_weights, H, x)),
        ("shots_count passed positionally", "shots_count=... by keyword",
         lambda: cuqml.observe_batch(data_weights, H, x, w, 100)),
        ("arguments at two dtypes", "one dtype",
         lambda: cuqml.observe_batch(data_weights, H, x, w.double())),
        ("arguments with two batch sizes", "has batch",
         lambda: cuqml.observe_batch(data_weights, H, x, torch.randn(ROWS + 1, 3,
                                                                       device="cuda"))),
        ("TorchLayer given a two-argument kernel", "exactly one list[float]",
         lambda: cuqml.TorchLayer(data_weights, (3,), [H]).cuda()(
             torch.randn(ROWS, 3, device="cuda"))),
    ]
    ok = True
    for label, needle, fn in cases:
        try:
            fn()
            ok &= _report(f"refused: {label}", False, "was accepted")
        except Exception as e:  # noqa: BLE001
            msg = " ".join(str(e).split())
            ok &= _report(f"refused: {label}", needle in msg, msg[:80])
    return ok


def check_boundary_refusals() -> bool:
    """What is not a CUDA tensor, or not one operator, is refused at the boundary by the
    call's name -- and what each refusal says to do instead returns what CUDA-Q returns.

    A CPU tensor used to reach the engine and die there, as an OverflowError out of the
    compiler's memory arithmetic; an array or a list for a kernel's one list[float] was
    refused as "params", naming no call and no way on; and a list of operators, which
    cudaq.observe answers with a list, met CUDA-Q's complaint about an openfermion
    operator. Nothing is converted on the caller's behalf, as no dtype is.
    """
    g = torch.Generator().manual_seed(4)
    xs = torch.randn(ROWS, 2, generator=g, dtype=torch.float32)     # on the CPU
    w = torch.randn(3, generator=g, dtype=torch.float32)
    array, ops = xs.numpy(), [cudaq.spin.z(0), cudaq.spin.x(1)]
    on_gpu = cuqml.observe_batch(one_list, H2, xs.cuda())
    program = next(p for key, p in cuqml._torch._PROGRAMS.items() if key[0] is one_list)
    cpu = ("the engine runs on the GPU", "got a cpu tensor", ".cuda()")
    cases = [
        ("a CPU tensor, observe_batch", ("cuqml.observe_batch", *cpu),
         lambda: cuqml.observe_batch(one_list, H2, xs)),
        ("a CPU tensor, get_state_batch", ("cuqml.get_state_batch", *cpu),
         lambda: cuqml.get_state_batch(one_list, xs)),
        ("a CPU tensor, sample_batch", ("cuqml.sample_batch", *cpu),
         lambda: cuqml.sample_batch(one_list, xs, shots_count=8)),
        ("CPU tensors for two arguments", ("cuqml.observe_batch", *cpu),
         lambda: cuqml.observe_batch(data_weights, H, torch.randn(ROWS, 3), w)),
        # Past the boundary, where the engine once chose to run unchunked instead.
        ("a CPU tensor, the compiled circuit", ("runs on the GPU", "device cpu"),
         lambda: program.compiled.forward(xs, ROWS, dtype=torch.float32)),
        ("an array, observe_batch",
         ("cuqml.observe_batch: argument 0 is list[float]", "got ndarray", "torch.as_tensor"),
         lambda: cuqml.observe_batch(one_list, H2, array)),
        ("a list, observe_batch",
         ("cuqml.observe_batch: argument 0 is list[float]", "got list", "torch.as_tensor"),
         lambda: cuqml.observe_batch(one_list, H2, array[0].tolist())),
        ("an array, get_state_batch",
         ("cuqml.get_state_batch: argument 0", "got ndarray", "torch.as_tensor"),
         lambda: cuqml.get_state_batch(one_list, array)),
        ("an array, sample_batch",
         ("cuqml.sample_batch: argument 0", "got ndarray", "torch.as_tensor"),
         lambda: cuqml.sample_batch(one_list, array, shots_count=8)),
        ("an array for the second of two arguments",
         ("cuqml.observe_batch: argument 1 is list[float]", "got ndarray", "torch.as_tensor"),
         lambda: cuqml.observe_batch(data_weights, H, torch.randn(ROWS, 3, device="cuda"),
                                     w.numpy())),
        ("a list of operators",
         ("cuqml.observe_batch: hamiltonian is a list of 2 operator(s)", "one value per row",
          "cuqml.TorchLayer(kernel, ..., observables=[...])", "once per operator"),
         lambda: cuqml.observe_batch(one_list, ops, xs.cuda())),
    ]
    ok = True
    for label, needles, fn in cases:
        try:
            fn()
            ok &= _report(f"refused: {label}", False, "was accepted")
        except Exception as e:  # noqa: BLE001
            msg = " ".join(str(e).split())
            ok &= _report(f"refused: {label}", all(n in msg for n in needles), msg[:80])

    # The remedies the refusals name, against CUDA-Q for the same rows.
    rows = [[xs[r].double().tolist()] for r in range(ROWS)]
    moved = torch.as_tensor(array, dtype=torch.float32, device="cuda")
    d = max((v.double().cpu() - _reference(one_list, H2, rows)).abs().max().item()
            for v in (on_gpu, cuqml.observe_batch(one_list, H2, moved)))
    ok &= _report("instead: .cuda(), torch.as_tensor(...)", d < TOL,
                  f"max |cuqml - cudaq.observe| = {d:.2e}")
    cudaq.set_target("qpp-cpu")
    try:
        # cudaq.observe's own answer to the list: a list, one result per operator.
        listed = torch.tensor([[r.expectation() for r in cudaq.observe(one_list, ops, *row)]
                               for row in rows], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    each = torch.stack([cuqml.observe_batch(one_list, o, xs.cuda()) for o in ops], dim=1)
    layer = cuqml.TorchLayer(one_list, 1, ops, init=lambda t: t.copy_(xs[0, 1:])).cuda()
    # The layer's rows are each row's first angle beside the one weight it owns.
    layered = layer(xs[:, :1].cuda())[0]
    d = max((each.double().cpu() - listed).abs().max().item(),
            (layered.detach().double().cpu() - listed[0]).abs().max().item())
    return ok & _report("instead: a call per operator, TorchLayer", d < TOL,
                        f"max |cuqml - cudaq.observe's list| = {d:.2e}")


# ------------------------------------------------- what a kernel captured from Python --
#
# CUDA-Q makes an argument of every variable a kernel reads from the Python around it and
# binds it afresh at every call. A batched call keeps the program it captured, so each
# check below changes what a kernel captured between calls of the SAME kernel object, and
# then changes it back, and holds every step to CUDA-Q on qpp-cpu at that step.

#: How far CUDA-Q's own state has to move at a step for the step to show anything: an
#: answer that stayed where it was could not then pass for the one that followed.
MOVED = 0.05
#: Captured by the kernels below, and rebound or changed in place by the checks.
FLAG, DEPTH, COUNT, SCALE, ZERO, GONE, PICK = True, 1, 2, 0.5, 0.0, 0.5, 1
ANGLES, LOOPED, WIRES, FLAGS = [0.4, 1.1], [0.4, 1.1], [0, 1], [True, False]
ARRAY, NESTED, ZEROS = np.array([0.4, 1.1]), [[0.4, 1.1], [0.2, 0.3]], [0.0, 1.0]
SINGLE, SHORT, PHASE, PAIR = np.float32(0.5), np.int32(1), 0.5 + 2.0j, (0.5, 1)
PART_SCALE, LEAF_SCALE, READS, BRANCHING, STARTS, STATE = 0.5, 0.5, 3, False, False, None
#: Made by call, its field types given as types: a class statement's are text under this
#: module's postponed annotations, and CUDA-Q reads a dataclass's field types as types.
Settings = make_dataclass("Settings", [("scale", float), ("depth", int)])
CONFIG = Settings(0.5, 1)


@cudaq.kernel
def switched(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if FLAG:
        x(q[1])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def bounded(theta: list[float]):
    q = cudaq.qvector(2)
    for d in range(DEPTH):
        ry(theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def counted(theta: list[float]):
    q = cudaq.qvector(COUNT)
    for i in range(COUNT):
        ry(theta[0], q[i])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def scaled(theta: list[float]):
    q = cudaq.qvector(2)
    rx(SCALE, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def single(theta: list[float]):
    q = cudaq.qvector(2)
    rx(SINGLE, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def short(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[SHORT])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def phased(theta: list[float]):
    q = cudaq.qvector(2)
    rx(PHASE.real, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def paired(theta: list[float]):
    q = cudaq.qvector(2)
    rx(PAIR[0], q[0])
    ry(theta[0], q[PAIR[1]])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def configured(theta: list[float]):
    q = cudaq.qvector(2)
    rx(CONFIG.scale, q[0])
    for d in range(CONFIG.depth):
        ry(theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def listed(theta: list[float]):
    q = cudaq.qvector(2)
    rx(ANGLES[0], q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    rz(ANGLES[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def looped(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    for angle in LOOPED:
        rx(angle, q[0])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def wired(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[WIRES[0]])
    rx(theta[1], q[WIRES[1]])
    h(q[WIRES[0]])


@cudaq.kernel
def flagged(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    if FLAGS[0]:
        x(q[0])
    if FLAGS[1]:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def arrayed(theta: list[float]):
    q = cudaq.qvector(2)
    rx(ARRAY[0], q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    rz(ARRAY[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def nested(theta: list[float]):
    q = cudaq.qvector(2)
    rx(NESTED[0][0], q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    rz(NESTED[1][1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def part_a(q: cudaq.qview, a: float):
    ry(a, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def part_b(q: cudaq.qview, a: float):
    rx(a, q[1])
    h(q[0])
    x.ctrl(q[1], q[0])


part = part_a


@cudaq.kernel
def calls_a_part(theta: list[float]):
    q = cudaq.qvector(2)
    rx(theta[1], q[1])
    part(q, theta[0])


def _define(body: int):
    """One name defined again with another body: a new kernel object each time."""
    if body == 1:
        @cudaq.kernel
        def defined(q: cudaq.qview, a: float):
            ry(a, q[0])
            x.ctrl(q[0], q[1])
    else:
        @cudaq.kernel
        def defined(q: cudaq.qview, a: float):
            ry(a, q[0])
            z(q[0])
            x.ctrl(q[0], q[1])
            h(q[1])
    return defined


defined = _define(1)


@cudaq.kernel
def calls_the_defined(theta: list[float]):
    q = cudaq.qvector(2)
    rx(theta[1], q[1])
    defined(q, theta[0])


@cudaq.kernel
def part_scaled(q: cudaq.qview, a: float):
    rx(PART_SCALE, q[0])
    ry(a, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def calls_one_that_captures(theta: list[float]):
    q = cudaq.qvector(2)
    rx(theta[1], q[1])
    part_scaled(q, theta[0])


@cudaq.kernel
def leaf(q: cudaq.qview, a: float):
    rx(LEAF_SCALE, q[1])
    ry(a, q[0])


@cudaq.kernel
def middle(q: cudaq.qview, a: float):
    leaf(q, a)
    x.ctrl(q[0], q[1])


@cudaq.kernel
def calls_two_deep(theta: list[float]):
    q = cudaq.qvector(2)
    rx(theta[1], q[1])
    middle(q, theta[0])


def _made(scale: float):
    """A kernel that captured a local of the function that made it, and what rebinds it."""
    @cudaq.kernel
    def made(theta: list[float]):
        q = cudaq.qvector(2)
        rx(scale, q[0])
        ry(theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])

    def rebind(value: float) -> None:
        nonlocal scale
        scale = value

    return made, rebind


@cudaq.kernel
def stretched(theta: list[float]):
    """Angles computed from a captured number and an argument."""
    q = cudaq.qvector(2)
    ry(SCALE * theta[0], q[0])
    rx(theta[1] + SCALE, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def beside_arithmetic(theta: list[float]):
    """A captured number as an angle, and a captured bound, around arithmetic on an
    argument: the lift reads every angle of such a kernel, the captured one too."""
    q = cudaq.qvector(2)
    rx(SCALE, q[0])
    for d in range(DEPTH):
        ry(2.0 * theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def zeroed(theta: list[float]):
    """An angle only the sign of a captured zero decides: a quarter turn one way at 0.0,
    the other at -0.0."""
    q = cudaq.qvector(2)
    ry(np.arctan(1.0 / ZERO), q[0])
    ry(theta[0], q[1])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def zero_listed(theta: list[float]):
    """The same quarter turn, decided by the sign of a zero in a captured list."""
    q = cudaq.qvector(2)
    ry(np.arctan(1.0 / ZEROS[0]), q[0])
    ry(theta[0], q[1])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def multiplied(theta: list[float]):
    """A captured int in the arithmetic of two angles, and a captured int that picks
    which parameter one of them reads."""
    q = cudaq.qvector(2)
    ry(DEPTH * theta[0], q[0])
    rx(theta[PICK] / DEPTH, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def list_in_arithmetic(theta: list[float]):
    q = cudaq.qvector(2)
    ry(ANGLES[0] * theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def single_in_arithmetic(theta: list[float]):
    q = cudaq.qvector(2)
    ry(SINGLE * theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def flips_by(theta: list[float]):
    q = cudaq.qvector(COUNT)
    rx(theta[0], q[0])
    rx(theta[1], q[1])
    if FLAG:
        x(q[0])
    mz(q)


@cudaq.kernel
def reads(theta: list[float]):
    """As many of its parameters as a captured number says, on as many qubits as another."""
    q = cudaq.qvector(COUNT)
    for i in range(READS):
        ry(theta[i], q[i])
    for i in range(2):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def gone(theta: list[float]):
    q = cudaq.qvector(2)
    rx(GONE, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def branching(theta: list[float]):
    """A captured switch over a branch on an argument: one circuit while it is off."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    if BRANCHING:
        if theta[1] > 4.0:
            x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def holds_a_state(theta: list[float]):
    """A captured state under a switch that keeps it out of the circuit, beside a captured
    number that is in it."""
    q = cudaq.qvector(2)
    rx(SCALE, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if STARTS:
        more = cudaq.qvector(STATE)
        x.ctrl(more[0], q[0])


def _bind(**names) -> None:
    """Rebind this module's globals: what the kernels above captured."""
    globals().update(names)


def _observable(n: int):
    """An operator every one of ``n`` qubits moves, in both quadratures."""
    out = cudaq.spin.z(0) + 0.3 * cudaq.spin.x(0)
    for i in range(1, n):
        out += (0.5 / i) * cudaq.spin.z(i) + 0.2 * cudaq.spin.y(i) * cudaq.spin.z(i - 1)
    return out


def _thetas() -> torch.Tensor:
    return torch.rand(ROWS, 2, generator=torch.Generator().manual_seed(5)) * 2.0 + 0.3


def _cudaq_now(kernel, rows):
    """CUDA-Q's answer on qpp-cpu for the kernel as it stands: the state per row, an
    observable for as many qubits as it has, and under it each row's value and gradient."""
    cudaq.set_target("qpp-cpu")
    try:
        states = torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, row),
                                                     dtype=complex) for row in rows]))
        op = _observable(states.shape[1].bit_length() - 1)

        def objective(angles):
            return cudaq.observe(kernel, op, angles).expectation()

        values = torch.tensor([objective(row) for row in rows], dtype=torch.float64)
        grads = torch.tensor([cudaq.gradients.CentralDifference().compute(
            row, objective, objective(row)) for row in rows], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    return op, values, grads, states


def _batched_now(kernel, op, theta, n: int, target: str, diff_method: str = "adjoint"):
    """The batched calls' answer on ``target`` for the same: values, gradients -- taken
    by ``diff_method`` -- and states."""
    cudaq.set_target(target)
    try:
        leaf = theta.cuda().requires_grad_()
        values = cuqml.observe_batch(kernel, op, leaf, diff_method=diff_method)
        values.sum().backward()
        psi = cuqml.get_state_batch(kernel, theta.cuda())
        if target == "cuqml-tensornet":
            # No amplitude is held there: every basis state is asked for, qubit 0 first.
            psi = psi.amplitudes([format(i, f"0{n}b")[::-1] for i in range(2 ** n)])
    finally:
        cudaq.set_target("cuqml")
    return (values.detach().double().cpu(), leaf.grad.double().cpu(),
            psi.detach().to(torch.complex128).cpu())


def _follows(kind: str, kernel, steps, diff_method: str = "adjoint") -> bool:
    """One kernel object at each of ``steps`` -- what is rebound or changed in place, and
    the call that does it -- against CUDA-Q at that step: ``observe_batch``'s values and
    gradients, by ``diff_method``, and ``get_state_batch``'s amplitudes, on both targets.

    A step shows something only if CUDA-Q's own state moved at it, by ``MOVED`` or to
    another width: that is looked at first, and a step where it did not fails.

    No local here or in a check is named as a gate is: a kernel defined inside a call
    reads the names it does not define from the frames it was defined under.
    """
    theta = _thetas()
    rows = theta.double().tolist()
    ok, before = True, None
    for label, change in steps:
        change()
        op, values, grads, states = _cudaq_now(kernel, rows)
        if before is not None and before.shape == states.shape \
                and (states - before).abs().max().item() < MOVED:
            ok &= _report(f"{kind}: {label}", False, "CUDA-Q's own state did not move here")
            continue
        before = states
        cells, good = [], True
        for target in ("cuqml", "cuqml-tensornet"):
            try:
                got, grad, psi = _batched_now(kernel, op, theta,
                                              states.shape[1].bit_length() - 1, target,
                                              diff_method)
            except Exception as e:  # noqa: BLE001
                cells.append(f"{target} raised {' '.join(str(e).split())[:50]}")
                good = False
                continue
            if psi.shape != states.shape:
                cells.append(f"{target} state {tuple(psi.shape)}, "
                             f"CUDA-Q's {tuple(states.shape)}")
                good = False
                continue
            apart = [(got - values).abs().max().item(), (psi - states).abs().max().item(),
                     (grad - grads).abs().max().item()]
            cells.append(f"{target} {apart[0]:.0e} {apart[1]:.0e} {apart[2]:.0e}")
            good &= max(apart) < TOL
        ok &= _report(f"{kind}: {label}", good,
                      "max |cuqml - cudaq| value, state, gradient: " + "; ".join(cells))
    return ok


def check_captured_numbers() -> bool:
    """A captured bool, int or float, and the other numbers CUDA-Q binds: a switch, a loop
    bound, a qubit count, an angle, an int where a float was captured, NumPy's scalars, a
    complex, a tuple and a dataclass -- the last changed in place as well as rebound."""
    def set_config(scale, depth):
        CONFIG.scale, CONFIG.depth = scale, depth

    kinds = [
        ("a switch", switched, [(f"FLAG = {v}", lambda v=v: _bind(FLAG=v))
                                for v in (True, False, True)]),
        ("a loop bound", bounded, [(f"DEPTH = {v}", lambda v=v: _bind(DEPTH=v))
                                   for v in (1, 3, 4, 1)]),
        ("a qubit count", counted, [(f"COUNT = {v}", lambda v=v: _bind(COUNT=v))
                                    for v in (2, 3, 2)]),
        ("an angle", scaled, [(f"SCALE = {v!r}", lambda v=v: _bind(SCALE=v))
                              for v in (0.5, 2.5, 2, 0.5)]),
        ("a NumPy float32", single, [(f"SINGLE = {v}", lambda v=v: _bind(SINGLE=v))
                                     for v in map(np.float32, (0.5, 2.5, 0.5))]),
        ("a NumPy int32", short, [(f"SHORT = {v}", lambda v=v: _bind(SHORT=v))
                                  for v in map(np.int32, (1, 0, 1))]),
        ("a complex", phased, [(f"PHASE = {v}", lambda v=v: _bind(PHASE=v))
                               for v in (0.5 + 2.0j, 2.5 + 2.0j, 0.5 + 2.0j)]),
        ("a tuple", paired, [(f"PAIR = {v}", lambda v=v: _bind(PAIR=v))
                             for v in ((0.5, 1), (2.5, 0), (0.5, 1))]),
        ("a dataclass", configured, [
            ("CONFIG = Settings(0.5, 1)", lambda: _bind(CONFIG=Settings(0.5, 1))),
            ("in place, .scale = 2.5", lambda: set_config(2.5, 1)),
            ("in place, .depth = 3", lambda: set_config(2.5, 3)),
            ("rebound, Settings(0.5, 1)", lambda: _bind(CONFIG=Settings(0.5, 1)))]),
    ]
    ok = True
    for kind, kernel, steps in kinds:
        ok &= _follows(kind, kernel, steps)
    return ok


def check_captured_lists() -> bool:
    """A captured list or NumPy array, rebound and changed in place: its elements as
    angles, as qubit indices and as switches, its length as a loop bound, a list of
    lists, and a zero in a list, whose sign alone is changed: -0.0 equals 0.0, and is
    another list to CUDA-Q."""
    kinds = [
        ("list[float]", listed, [
            ("ANGLES = [0.4, 1.1]", lambda: _bind(ANGLES=[0.4, 1.1])),
            ("rebound, [2.0, 0.3]", lambda: _bind(ANGLES=[2.0, 0.3])),
            ("in place, [0] = 0.7", lambda: ANGLES.__setitem__(0, 0.7)),
            ("rebound, [0.4, 1.1]", lambda: _bind(ANGLES=[0.4, 1.1]))]),
        ("a list's length", looped, [
            ("LOOPED = [0.4, 1.1]", lambda: _bind(LOOPED=[0.4, 1.1])),
            ("in place, .append(0.6)", lambda: LOOPED.append(0.6)),
            ("rebound, [0.4]", lambda: _bind(LOOPED=[0.4])),
            ("rebound, [0.4, 1.1]", lambda: _bind(LOOPED=[0.4, 1.1]))]),
        ("list[int]", wired, [
            ("WIRES = [0, 1]", lambda: _bind(WIRES=[0, 1])),
            ("in place, reversed", lambda: WIRES.reverse()),
            ("rebound, [0, 1]", lambda: _bind(WIRES=[0, 1]))]),
        ("list[bool]", flagged, [
            ("FLAGS = [True, False]", lambda: _bind(FLAGS=[True, False])),
            ("in place, [1] = True", lambda: FLAGS.__setitem__(1, True)),
            ("rebound, [True, False]", lambda: _bind(FLAGS=[True, False]))]),
        ("a NumPy array", arrayed, [
            ("ARRAY = [0.4, 1.1]", lambda: _bind(ARRAY=np.array([0.4, 1.1]))),
            ("in place, [0] = 2.0", lambda: ARRAY.__setitem__(0, 2.0)),
            ("rebound, [0.7, 0.3]", lambda: _bind(ARRAY=np.array([0.7, 0.3]))),
            ("rebound, [0.4, 1.1]", lambda: _bind(ARRAY=np.array([0.4, 1.1])))]),
        ("a list of lists", nested, [
            ("NESTED[0][0] = 0.4", lambda: NESTED[0].__setitem__(0, 0.4)),
            ("in place, [0][0] = 2.0", lambda: NESTED[0].__setitem__(0, 2.0)),
            ("in place, [0][0] = 0.4", lambda: NESTED[0].__setitem__(0, 0.4))]),
        ("the sign of a zero in a list", zero_listed, [
            ("ZEROS = [0.0, 1.0]", lambda: _bind(ZEROS=[0.0, 1.0])),
            ("in place, [0] = -0.0", lambda: ZEROS.__setitem__(0, -0.0)),
            ("in place, [0] = 0.0", lambda: ZEROS.__setitem__(0, 0.0))]),
    ]
    ok = True
    for kind, kernel, steps in kinds:
        ok &= _follows(kind, kernel, steps)
    return ok


def check_captured_kernels() -> bool:
    """A kernel this one calls, which CUDA-Q binds as it binds a number: the name rebound
    to another kernel, and defined again with another body; and a variable captured by the
    kernel called, one call down and two."""
    kinds = [
        ("a called kernel", calls_a_part, [
            ("part = part_a", lambda: _bind(part=part_a)),
            ("rebound, part_b", lambda: _bind(part=part_b)),
            ("rebound, part_a", lambda: _bind(part=part_a))]),
        ("a called kernel, redefined", calls_the_defined, [
            ("the first body", lambda: _bind(defined=_define(1))),
            ("defined again, another", lambda: _bind(defined=_define(2))),
            ("defined again, the first", lambda: _bind(defined=_define(1)))]),
        ("captured one call down", calls_one_that_captures, [
            (f"PART_SCALE = {v}", lambda v=v: _bind(PART_SCALE=v)) for v in (0.5, 2.5, 0.5)]),
        ("captured two calls down", calls_two_deep, [
            (f"LEAF_SCALE = {v}", lambda v=v: _bind(LEAF_SCALE=v)) for v in (0.5, 2.5, 0.5)]),
    ]
    ok = True
    for kind, kernel, steps in kinds:
        ok &= _follows(kind, kernel, steps)
    return ok


def check_captured_scopes() -> bool:
    """Where the variable lives: every check above captured a module global. Here it is a
    local of the function that made the kernel, rebound through a closure, and a local of
    the function still running. Two kernels made by one function keep a value each, as
    they did before captures were followed."""
    made, rebind = _made(0.5)
    ok = _follows("a factory's local", made, [
        (f"scale = {v}", lambda v=v: rebind(v)) for v in (0.5, 2.5, 0.5)])

    depth = 1

    @cudaq.kernel
    def local(theta: list[float]):
        q = cudaq.qvector(2)
        for d in range(depth):
            ry(theta[0], q[0])
            rx(theta[1], q[1])
            x.ctrl(q[0], q[1])

    def step(value):
        nonlocal depth
        depth = value

    ok &= _follows("a running function's local", local, [
        (f"depth = {v}", lambda v=v: step(v)) for v in (1, 3, 1)])

    theta = _thetas()
    for label, kernel in (("0.5", made), ("2.5", _made(2.5)[0]), ("0.5 again", made)):
        op, values, _, _ = _cudaq_now(kernel, theta.double().tolist())
        apart = (cuqml.observe_batch(kernel, op, theta.cuda()).double().cpu()
                 - values).abs().max().item()
        ok &= _report(f"a kernel per value: made at {label}", apart < TOL,
                      f"max |cuqml - cudaq.observe| = {apart:.2e}")
    return ok


def check_captured_in_arithmetic() -> bool:
    """An angle computed from a captured number is lifted with the number written in, so
    it has to follow the number as a bare one does: values, amplitudes and gradients at a
    scale that changes between calls; a captured angle and a captured bound around
    arithmetic on an argument; a captured int in the arithmetic, and one that picks the
    parameter read; and a captured zero whose sign alone decides an angle.

    A captured list in arithmetic is not written in, nor is a NumPy scalar narrower than
    Python's own. Each is refused, on both targets and whatever it holds, in words that
    say which captures are written in and which are not.
    """
    ok = _follows("arithmetic on a captured scale", stretched, [
        (f"SCALE = {v}", lambda v=v: _bind(SCALE=v)) for v in (0.5, 2.5, 0.5)])
    ok &= _follows("a captured angle beside arithmetic", beside_arithmetic, [
        (f"SCALE = {v}", lambda v=v: _bind(SCALE=v)) for v in (0.5, 2.5, 0.5)])
    ok &= _follows("a captured bound around it", beside_arithmetic, [
        (f"DEPTH = {v}", lambda v=v: _bind(DEPTH=v)) for v in (1, 3, 1)])
    # From 2 and back to 2, where every other bound here starts at 1: an angle times 1
    # is the angle, and CUDA-Q's passes leave no arithmetic of it for the lift to read.
    ok &= _follows("arithmetic on a captured int", multiplied, [
        (f"DEPTH = {v}", lambda v=v: _bind(DEPTH=v)) for v in (2, 3, 2)])
    ok &= _follows("a captured index beside arithmetic", multiplied, [
        (f"PICK = {v}", lambda v=v: _bind(PICK=v)) for v in (1, 0, 1)])
    _bind(DEPTH=1)
    ok &= _follows("the sign of a captured zero", zeroed, [
        (f"ZERO = {v!r}", lambda v=v: _bind(ZERO=v)) for v in (0.0, -0.0, 0.0)])

    refused = [(f"a captured list in arithmetic, [0] = {v}", list_in_arithmetic,
                lambda v=v: ANGLES.__setitem__(0, v)) for v in (0.4, 2.0, 0.4)]
    refused += [(f"a captured NumPy float32 in arithmetic, {v}", single_in_arithmetic,
                 lambda v=v: _bind(SINGLE=np.float32(v))) for v in (0.5, 2.5, 0.5)]
    theta = _thetas().cuda()
    try:
        for label, kernel, change in refused:
            change()
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                try:
                    cuqml.observe_batch(kernel, H2, theta)
                    said = "was accepted"
                except Exception as e:  # noqa: BLE001
                    said = " ".join(str(e).split())
                ok &= _report(f"{label}, {target}", all(needle in said for needle in (
                    f"'{kernel.name}'", "captured from Python",
                    "not a bool, an int or a float", "a list or a NumPy array",
                    "np.float32", "in torch")), said.partition("gate 0 ")[2][:80] or said)
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_captured_sampled_and_layered() -> bool:
    """``sample_batch`` and ``TorchLayer`` read the same kept program, and the layer keeps
    first-seen state of its own: the width it reports, and the two checks it makes once.

    Shots are compared where the outcome is certain, so exactly: every shot of every row
    is the key ``cudaq.sample`` gives, at its width, as a captured qubit count and a
    captured switch change -- under ``explicit_measurements`` too, a program of its own.
    The layer's values are ``cudaq.observe``'s, and its amplitudes ``cudaq.get_state``'s,
    as a captured count and a captured number of parameters read change; its ``n_qubits``
    follows; and what it refuses on a first forward -- a parameter the kernel never reads,
    a basis state of another width than the state -- it refuses on the forward where a
    capture made it so. CUDA-Q runs such a kernel: those two rules are the layer's own.
    """
    pi = torch.pi
    angles = torch.tensor([[0.0, 0.0], [pi, 0.0], [0.0, pi], [pi, pi]], dtype=torch.float32)
    ok = True
    try:
        for count, flag in ((2, True), (3, False), (2, True)):
            _bind(COUNT=count, FLAG=flag)
            cudaq.set_target("qpp-cpu")
            want = [cudaq.sample(flips_by, row, shots_count=16).most_probable()
                    for row in angles.double().tolist()]
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                for explicit in (False, True):
                    got = cuqml.sample_batch(flips_by, angles.cuda(), shots_count=16,
                                             explicit_measurements=explicit)
                    same = got.most_probable() == want and all(
                        bool((got[r] == int(want[r], 2)).all()) for r in range(len(want)))
                    ok &= _report(f"sample_batch, COUNT = {count}, FLAG = {flag}, {target}"
                                  f"{', explicit' if explicit else ''}", same,
                                  f"every shot is cudaq.sample's key ({want})" if same else
                                  f"cudaq.sample gives {want}, cuqml {got.most_probable()}")

        inputs = torch.rand(ROWS, 2, generator=torch.Generator().manual_seed(6)) + 0.3
        rows = [row + [0.7] for row in inputs.double().tolist()]
        ops = [cudaq.spin.z(0), cudaq.spin.z(1) * cudaq.spin.z(2) + 0.4 * cudaq.spin.x(0)]
        basis = ["000", "111", "101"]

        def weight(weights):
            weights.fill_(0.7)

        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            _bind(COUNT=3, READS=3)
            layers = [("", cuqml.TorchLayer(reads, 1, ops, init=weight).cuda()),
                      (", amplitudes", cuqml.TorchLayer(reads, 1, amplitudes=basis,
                                                        init=weight).cuda())]
            for count, read in ((3, 3), (4, 3), (3, 2), (3, 3)):
                _bind(COUNT=count, READS=read)
                cudaq.set_target("qpp-cpu")
                want = [torch.tensor([[cudaq.observe(reads, op, row).expectation()
                                       for op in ops] for row in rows], dtype=torch.float64),
                        # Three bits name a basis state of three qubits and of no other.
                        torch.tensor([cudaq.get_state(reads, row).amplitudes(basis)
                                      for row in rows]) if count == 3 else None]
                cudaq.set_target(target)
                for (what, layer), reference in zip(layers, want):
                    # What the layer has to say where it cannot answer, and nothing where
                    # it can: a parameter left unread, then three bits for four qubits.
                    refusal = ("never reads theta[2]" if read == 2 else
                               "the state has 4 qubit(s)" if what and count == 4 else None)
                    try:
                        out = layer(inputs.cuda()).detach()
                        if what:
                            out = torch.view_as_complex(out.reshape(ROWS, len(basis), 2))
                        apart = (float("nan") if reference is None else (
                            out.cpu().to(reference.dtype) - reference).abs().max().item())
                        said = (f"max |cuqml - cudaq| = {apart:.2e}, "
                                f"n_qubits {layer.n_qubits}")
                        passed = refusal is None and apart < TOL and layer.n_qubits == count
                    except (ValueError, RuntimeError) as e:
                        said = " ".join(str(e).split())
                        passed = (refusal is not None and refusal in said
                                  and "cuqml.TorchLayer" in said)
                    ok &= _report(f"TorchLayer{what}, COUNT = {count}, READS = {read}, "
                                  f"{target}", passed, said[:72])
    finally:
        _bind(COUNT=2, FLAG=True, READS=3)
        cudaq.set_target("cuqml")
    return ok


def _says(call) -> str:
    """What a call raises, on one line, without CUDA-Q's colours or where it says the
    call was made from."""
    try:
        call()
    except Exception as e:  # noqa: BLE001
        return re.sub(r"\x1b\[[0-9;]*m", "", " ".join(str(e).split())).split(" Offending")[0]
    return "was accepted"


def check_captured_refusals() -> bool:
    """What CUDA-Q refuses to bind, a batched call refuses at that call in CUDA-Q's words,
    program kept or not: a float where an int was captured, a variable that is gone. A
    captured switch turned on over a branch on an argument leaves no one circuit, and is
    refused by name while it is on. Each runs again, against CUDA-Q, once it can.

    A captured state is compared as itself. Out of the circuit, under a captured switch,
    its kernel still follows the captured number beside it, one program serves the calls
    that bind the same state, and another state is another program; in the circuit it is
    refused as ``cudaq.observe`` on that target refuses it.

    What has no value to be compared by is kept for no later call. CUDA-Q 0.16 binds one
    such kind, a kernel linked from C++, which nothing here can make, so that path is
    walked from its two ends: what a resolver's unforeseen answer comes to, and what a
    kernel whose captures come to that does -- each call a program of its own, none set
    aside, and every value CUDA-Q's still.
    """
    theta = _thetas()
    row = theta[0].double().tolist()
    op = _observable(2)
    ok = True

    def batched(kernel, target):
        cudaq.set_target(target)
        try:
            return _says(lambda: cuqml.observe_batch(kernel, op, theta.cuda()))
        finally:
            cudaq.set_target("cuqml")

    def cudaq_says(kernel, target="qpp-cpu"):
        cudaq.set_target(target)
        try:
            return _says(lambda: cudaq.observe(kernel, op, row))
        finally:
            cudaq.set_target("cuqml")

    def gone_now():
        del globals()["GONE"]

    try:
        for kind, kernel, unbind, rebind in (
                ("a float for a captured int", bounded, lambda: _bind(DEPTH=2.0),
                 lambda: _bind(DEPTH=1)),
                ("a captured variable gone", gone, gone_now, lambda: _bind(GONE=0.5))):
            rebind()
            ok &= _follows(kind, kernel, [("while it binds", rebind)])
            unbind()
            said = cudaq_says(kernel)
            ok &= _report(f"{kind}: cudaq.observe", said != "was accepted", said[:70])
            for target in ("cuqml", "cuqml-tensornet"):
                got = batched(kernel, target)
                ok &= _report(f"{kind}: observe_batch, {target}",
                              said != "was accepted" and said in got,
                              "in cudaq.observe's words" if said in got else got[:70])
            rebind()
            ok &= _follows(kind, kernel, [("bound again", rebind)])

        # Rows either side of the branch, so that CUDA-Q's answer moves when it is on.
        sides = torch.tensor([[0.7, 1.0], [0.7, 5.0], [2.9, 4.5], [1.5, 2.0], [0.4, 6.0]])
        for on in (False, True, False):
            _bind(BRANCHING=on)
            cudaq.set_target("qpp-cpu")
            want = torch.tensor([cudaq.observe(branching, op, r).expectation()
                                 for r in sides.double().tolist()], dtype=torch.float64)
            off = want if not on else off
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                try:
                    apart = (cuqml.observe_batch(branching, op, sides.cuda()).double().cpu()
                             - want).abs().max().item()
                    said = f"max |cuqml - cudaq.observe| = {apart:.2e}"
                    passed = not on and apart < TOL
                except ValueError as e:
                    said = " ".join(str(e).split())
                    passed = on and all(needle in said for needle in (
                        "'branching'", "a branch", "depends on the value of an argument"))
                if on:
                    passed &= (want - off).abs().max().item() > MOVED
                ok &= _report(f"a captured switch over a branch, {'on' if on else 'off'}, "
                              f"{target}", passed, said[:70])
        cudaq.set_target("cuqml")

        cudaq.set_target("qpp-cpu")
        states = [cudaq.get_state(one_list, [0.3, 0.9]) for _ in range(2)]
        _bind(STATE=states[0], STARTS=False)
        cudaq.set_target("cuqml")
        ok &= _follows("a captured state, out of the circuit", holds_a_state, [
            (f"SCALE = {v}", lambda v=v: _bind(SCALE=v)) for v in (0.5, 2.5, 0.5)])
        surface = cuqml._torch
        for target, method in (("cuqml", "sv"), ("cuqml-tensornet", "tn")):
            cudaq.set_target(target)
            args = (holds_a_state, theta.cuda(), (2,), torch.float32, method)
            first = surface._program(*args)
            again = surface._program(*args) is first
            _bind(STATE=states[1])
            other = surface._program(*args) is not first
            _bind(STATE=states[0])
            back = surface._program(*args) is first
            ok &= _report(f"a captured state is itself, {target}", again and other and back,
                          f"the same state, {'one program' if again else 'a program each'}"
                          f"; another, {'another' if other else 'the same program'}; the "
                          f"first again, {'the program it was' if back else 'a new one'}")

        class Unforeseen:
            """A kernel, to ``_bound``: what its resolver hands back, and no more."""
            def resolve_captured_arguments(self):
                return [0.5, [object()]]

        none = surface._bound(Unforeseen())
        ok &= _report("an unforeseen kind of capture has no value", none is None,
                      f"_bound gives {none!r}")
        bound = surface._bound
        surface._bound = lambda kernel: None
        try:
            ok &= _follows("captures of no value", scaled, [
                (f"SCALE = {v}", lambda v=v: _bind(SCALE=v)) for v in (0.5, 2.5, 0.5)])
            for target, method in (("cuqml", "sv"), ("cuqml-tensornet", "tn")):
                cudaq.set_target(target)
                args = (scaled, theta.cuda(), (2,), torch.float32, method)
                aside = len(surface._DISPLACED)
                again = surface._program(*args) is surface._program(*args)
                ok &= _report(f"captures of no value: no program kept, {target}",
                              not again and len(surface._DISPLACED) == aside,
                              f"two calls, {'one program' if again else 'a program each'}; "
                              f"{len(surface._DISPLACED) - aside} more set aside")
        finally:
            surface._bound = bound
        cudaq.set_target("cuqml")
        _bind(STARTS=True)
        for target in ("cuqml", "cuqml-tensornet"):
            said, got = cudaq_says(holds_a_state, target), batched(holds_a_state, target)
            ok &= _report(f"a captured state, in the circuit, {target}",
                          said != "was accepted" and said in got,
                          "in cudaq.observe's words" if said in got else got[:70])
    finally:
        _bind(DEPTH=1, GONE=0.5, BRANCHING=False, STARTS=False, SCALE=0.5)
        cudaq.set_target("cuqml")
    return ok


def check_captured_at_fp64_and_one_row() -> bool:
    """The edges: the other precision, whose programs are kept apart from fp32's, and one
    parameter vector with no batch axis. A captured angle and a captured qubit count,
    changed and changed back, on both targets at fp64: one row's value and amplitudes
    against CUDA-Q, in the shapes a single vector gets."""
    theta = _thetas()[0].double()
    ok = True
    try:
        for kind, kernel, name, values in (("an angle", scaled, "SCALE", (0.5, 2.5, 0.5)),
                                           ("a qubit count", counted, "COUNT", (2, 3, 2))):
            for value in values:
                _bind(**{name: value})
                op, want, _, states = _cudaq_now(kernel, [theta.tolist()])
                n = states.shape[1].bit_length() - 1
                for target in ("cuqml", "cuqml-tensornet"):
                    cudaq.set_target(target, option="fp64")
                    try:
                        got = cuqml.observe_batch(kernel, op, theta.cuda())
                        psi = cuqml.get_state_batch(kernel, theta.cuda())
                        if target == "cuqml-tensornet":
                            psi = psi.amplitudes([format(i, f"0{n}b")[::-1]
                                                  for i in range(2 ** n)])
                        shapes = (tuple(got.shape), tuple(psi.shape))
                        apart = max((got.cpu() - want[0]).abs().item(),
                                    (psi.cpu() - states[0]).abs().max().item()
                                    if shapes[1] == (2 ** n,) else float("inf"))
                        said = (f"max |cuqml - cudaq| = {apart:.2e}, value {shapes[0]}, "
                                f"state {shapes[1]}")
                        passed = apart < TOL and shapes == ((), (2 ** n,))
                    except Exception as e:  # noqa: BLE001
                        said, passed = " ".join(str(e).split())[:70], False
                    ok &= _report(f"fp64, one row, {kind}: {name} = {value}, {target}",
                                  passed, said)
    finally:
        _bind(SCALE=0.5, COUNT=2)
        cudaq.set_target("cuqml")
    return ok


def check_captured_shifted_and_held() -> bool:
    """Two more ways a kept program is run. The parameter-shift gradient runs it at
    shifted angles: it is taken at a captured angle, a captured loop bound and an angle
    computed from a captured scale, each changed and changed back, against CUDA-Q's
    central difference. And a result holds the program it came from: two results either
    side of a change are differentiated together, the first through a program by then
    set aside, against CUDA-Q's two values and the sum of its two gradients."""
    ok = True
    for kind, kernel, name, values in (
            ("a captured angle", scaled, "SCALE", (0.5, 2.5, 0.5)),
            ("a captured loop bound", bounded, "DEPTH", (1, 3, 1)),
            ("arithmetic on a captured scale", stretched, "SCALE", (0.5, 2.5, 0.5))):
        ok &= _follows(f"parameter shift, {kind}", kernel, [
            (f"{name} = {v}", lambda v=v, name=name: _bind(**{name: v})) for v in values],
            "parameter-shift")

    theta = _thetas()
    rows = theta.double().tolist()
    try:
        _bind(SCALE=0.5)
        op, first, first_grads, _ = _cudaq_now(scaled, rows)
        _bind(SCALE=2.5)
        _, second, second_grads, _ = _cudaq_now(scaled, rows)
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            leaf = theta.cuda().requires_grad_()
            _bind(SCALE=0.5)
            one = cuqml.observe_batch(scaled, op, leaf)
            _bind(SCALE=2.5)
            two = cuqml.observe_batch(scaled, op, leaf)
            (one + two).sum().backward()
            grads = leaf.grad.double().cpu()
            apart = [(one.detach().double().cpu() - first).abs().max().item(),
                     (two.detach().double().cpu() - second).abs().max().item(),
                     (grads - first_grads - second_grads).abs().max().item()]
            ok &= _report(f"two results either side of a change, one backward, {target}",
                          max(apart) < TOL,
                          f"max |cuqml - cudaq| at SCALE = 0.5, at 2.5, gradient of the "
                          f"sum: {apart[0]:.0e} {apart[1]:.0e} {apart[2]:.0e}")
    finally:
        _bind(SCALE=0.5)
        cudaq.set_target("cuqml")
    return ok


def check_captured_store() -> bool:
    """A sweep over a captured value does not grow what is kept without limit, and a value
    still held is not captured again.

    ``SCALE`` is swept over more values than the store sets aside, each step against
    CUDA-Q. By count: the store that grows by kernel holds as many programs after the
    sweep as before it, and the programs set aside number the bound, this kernel's all of
    them. By identity: the oldest value still held comes back as the program it was, a
    value dropped as a new one, and the kernel's values there are CUDA-Q's again; and two
    calls that bind the same values share one program, whatever kind of value it is.
    """
    surface = cuqml._torch
    kept = surface._DISPLACED_KEPT
    scales = [0.01 * (i + 1) for i in range(kept + 8)]
    theta = _thetas()
    rows = theta.double().tolist()
    op = _observable(2)
    key = (scaled, (2,), "cuda:0", torch.float32, "sv")

    def at(scale):
        _bind(SCALE=scale)
        return cuqml.observe_batch(scaled, op, theta.cuda()).double().cpu()

    try:
        cudaq.set_target("qpp-cpu")
        want = []
        for scale in scales:
            _bind(SCALE=scale)
            want.append(torch.tensor([cudaq.observe(scaled, op, row).expectation()
                                      for row in rows], dtype=torch.float64))
        cudaq.set_target("cuqml")
        at(0.5)
        before = len(surface._PROGRAMS)
        programs, worst = [], 0.0
        for scale, values in zip(scales, want):
            worst = max(worst, (at(scale) - values).abs().max().item())
            programs.append(surface._PROGRAMS[key])
        ok = _report(f"a sweep of {len(scales)} values of SCALE", worst < TOL,
                     f"max |cuqml - cudaq.observe| = {worst:.2e}")
        aside = sum(k[0][0] is scaled for k in surface._DISPLACED)
        ok &= _report("the store: by kernel, as it was", len(surface._PROGRAMS) == before,
                      f"{before} programs before the sweep, {len(surface._PROGRAMS)} after")
        ok &= _report("the store: set aside, bounded",
                      aside == len(surface._DISPLACED) == kept,
                      f"{aside} of this kernel, {len(surface._DISPLACED)} in all, "
                      f"bound {kept}")
        # Set aside in turn, so the first seven steps' programs were among those dropped.
        apart = (at(scales[7]) - want[7]).abs().max().item()
        ok &= _report("the store: the oldest value still held",
                      surface._PROGRAMS[key] is programs[7] and apart < TOL,
                      f"the program it was; max |cuqml - cudaq.observe| = {apart:.2e}")
        apart = (at(scales[0]) - want[0]).abs().max().item()
        ok &= _report("the store: a value dropped",
                      surface._PROGRAMS[key] is not programs[0] and apart < TOL,
                      f"captured again; max |cuqml - cudaq.observe| = {apart:.2e}")
        ok &= _report("the store: still bounded", len(surface._DISPLACED) == kept,
                      f"{len(surface._DISPLACED)} set aside, bound {kept}")
        again = [kind for kind, kernel in (
            ("a list", listed), ("a list of lists", nested), ("a NumPy array", arrayed),
            ("a tuple", paired), ("a dataclass", configured), ("a NumPy scalar", single),
            ("a kernel two calls down", calls_two_deep))
            if surface._program(kernel, theta.cuda(), (2,), torch.float32, "sv")
            is not surface._program(kernel, theta.cuda(), (2,), torch.float32, "sv")]
        ok &= _report("the store: the same values, of every kind", not again,
                      f"captured again at the second call: {', '.join(again) or 'none'}")
    finally:
        _bind(SCALE=0.5)
        cudaq.set_target("cuqml")
    return ok


# ----------------------------------------------------- fixed arguments of a kernel --
#
# An argument of a type a batch does not vary -- an int, a bool, a list[int], a
# cudaq.pauli_word, a complex -- is a fixed argument: one plain value for every row, as
# cudaq.observe takes it, the circuit captured at it. Each check below holds one kernel
# object while its fixed values change between calls, and change back, and holds every
# step to CUDA-Q on qpp-cpu at that step, as the checks of what a kernel captured do.

#: Captured beside the fixed arguments of kernels below, and rebound by their checks.
TAKES, MEASURES = True, True


@cudaq.kernel
def deep_by(layers: int, theta: list[float]):
    q = cudaq.qvector(2)
    for d in range(layers):
        ry(theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def sized_by(count: int, theta: list[float]):
    q = cudaq.qvector(count)
    for i in range(count):
        ry(theta[0], q[i])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def picked_by(pick: int, theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[pick])
    rx(theta[1], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def scaled_by(theta: list[float], scale: int):
    """An int in the arithmetic of two angles, after the list it scales."""
    q = cudaq.qvector(2)
    ry(scale * theta[0], q[0])
    rx(theta[1] / scale, q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def switched_by(flag: bool, theta: list[float]):
    """A bool as a switch: an if, an else, and the bool negated."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if flag:
        x(q[1])
    else:
        h(q[1])
    if not flag:
        z(q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def wired_by(wires: list[int], theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[wires[0]])
    rx(theta[1], q[wires[1]])
    h(q[wires[0]])


@cudaq.kernel
def counted_by(wires: list[int], theta: list[float]):
    """A list[int] whose elements pick qubits and whose length bounds the loop over them,
    beside an angle the kernel computes: its IR is read with the list's length in it."""
    q = cudaq.qvector(3)
    for w in wires:
        ry(theta[1], q[w])
    rx(2.0 * theta[0], q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def flagged_by(flags: list[bool], theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    if flags[0]:
        x(q[0])
    if flags[1]:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def evolved_by(word: cudaq.pauli_word, theta: list[float]):
    """A word that names an exp_pauli, whose rotations are lined up with what is written."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    exp_pauli(theta[0], q, word)


@cudaq.kernel
def phased_by(phase: complex, theta: list[float]):
    q = cudaq.qvector(2)
    rx(phase.real, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def two_roles(depth: int, theta: list[float], pick: int):
    """Two ints in two roles, a loop bound and a qubit picked: either written into the
    other's place would show."""
    q = cudaq.qvector(4)
    for d in range(depth):
        ry(theta[0], q[pick])
        x.ctrl(q[pick], q[(pick + 1) % 4])
    rx(theta[1], q[0])


@cudaq.kernel
def positioned(count: int, xs: list[float], flag: bool, w: list[float], s: float):
    """Fixed arguments among the ones a batch varies, before, between and after them."""
    q = cudaq.qvector(3)
    for i in range(count):
        ry(xs[i], q[i])
    if flag:
        x.ctrl(q[0], q[1])
    rz(w[0], q[0])
    rx(w[1], q[1])
    ry(s, q[2])
    x.ctrl(q[1], q[2])


@cudaq.kernel
def deep_and_scaled(depth: int, theta: list[float]):
    """A fixed int beside a captured float."""
    q = cudaq.qvector(2)
    rx(SCALE, q[0])
    for d in range(depth):
        ry(theta[0], q[0])
        rx(theta[1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def flips_at(count: int, flag: bool, theta: list[float]):
    q = cudaq.qvector(count)
    rx(theta[0], q[0])
    rx(theta[1], q[1])
    if flag:
        x(q[0])
    mz(q)


@cudaq.kernel
def reads_by(count: int, theta: list[float], reads: int):
    """As many of its parameters as one fixed int says, on as many qubits as another."""
    q = cudaq.qvector(count)
    for i in range(reads):
        ry(theta[i], q[i])
    for i in range(2):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def encode_n(q: cudaq.qview, a: float, n: int):
    for i in range(n):
        ry(a, q[i])
    x.ctrl(q[0], q[2])


@cudaq.kernel
def undone_by(n: int, theta: list[float]):
    """A fixed int handed on to a called kernel, which cudaq.adjoint undoes: its angles
    are read as arguments negated, with a third capture, all at the fixed value."""
    q = cudaq.qvector(3)
    encode_n(q, theta[0], n)
    rx(theta[1], q[0])
    h(q[1])
    cudaq.adjoint(encode_n, q, theta[1], n)


@cudaq.kernel
def swept_by(n: int, theta: list[float]):
    q = cudaq.qvector(2)
    rx(0.05 * n, q[0])
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measures_if(flag: bool, theta: list[float]):
    """The kernel's only measurement, under a fixed switch."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if flag:
        mz(q)


@cudaq.kernel
def measures_if_captured(theta: list[float]):
    """The same, under a captured switch."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if MEASURES:
        mz(q)


@cudaq.kernel
def taken_beside(flag: bool, theta: list[float]):
    """A branch a fixed bool takes, beside an angle the kernel computes."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if flag:
        x(q[1])
    rx(2.0 * theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def taken_beside_captured(theta: list[float]):
    """The same branch, taken by a captured bool."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if TAKES:
        x(q[1])
    rx(2.0 * theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def branches_beside(depth: int, theta: list[float], pick: int):
    """A branch on an angle a batch varies, beside two fixed ints."""
    q = cudaq.qvector(2)
    for d in range(depth):
        ry(theta[0], q[pick])
    if theta[1] > 4.0:
        x(q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def words_by(words: list[cudaq.pauli_word], theta: list[float]):
    q = cudaq.qvector(2)
    for i in range(len(words)):
        exp_pauli(theta[0], q, words[i])
    rx(theta[1], q[1])


@cudaq.kernel
def indexed_by(wires: list[int], theta: list[float]):
    """An angle read at an index computed from a list's element: the index's constant,
    1, is read before the element, which has no number in the IR."""
    q = cudaq.qvector(2)
    ry(2.0 * theta[1 - wires[0]], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def element_scaled_by(wires: list[int], theta: list[float]):
    q = cudaq.qvector(2)
    ry(wires[0] * theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def real_scaled_by(phase: complex, theta: list[float]):
    q = cudaq.qvector(2)
    ry(phase.real * theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def all_fixed(count: int, flag: bool):
    q = cudaq.qvector(count)
    if flag:
        x(q[0])


@cudaq.kernel
def started_by(amplitudes: list[complex], theta: list[float]):
    q = cudaq.qvector(amplitudes)
    ry(theta[0], q[0])
    rx(theta[1], q[1])


@cudaq.kernel
def flips_past(n: int, theta: list[float]):
    """A fixed int that decides a gate by its sign, for the ends of what CUDA-Q's int holds."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    if n > 0:
        x(q[1])


#: A loop bound a kernel captures, at which its loop runs no turn.
NO_TURNS = 0


@cudaq.kernel
def none_by_captured(theta: list[float], pick: int):
    """Gates only in a loop a captured value bounds, beside a fixed int that picks their qubit:
    at NO_TURNS = 0 it applies none, whatever the int."""
    q = cudaq.qvector(2)
    for i in range(NO_TURNS):
        ry(theta[0], q[pick])


@cudaq.kernel
def turned_by(q: cudaq.qview, angle: float):
    """A gate, in a kernel another calls."""
    ry(angle, q[0])


@cudaq.kernel
def calls_turned_by(n: int, theta: list[float]):
    """A call of a kernel, which it captures, in a loop a fixed int bounds: at n = 0 it
    applies no gate at all."""
    q = cudaq.qvector(2)
    for i in range(n):
        turned_by(q, theta[0])


@cudaq.kernel
def bool_angle(flag: bool, theta: list[float]):
    """A fixed bool in an angle's arithmetic."""
    q = cudaq.qvector(2)
    rx(flag * theta[0], q[0])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def held_by_flag(flag: bool, theta: list[float]):
    """A rotation at a number beside one at an argument's angle on qubit 0, which CUDA-Q could
    sum into it -- the kernel is read through what it writes -- and a branch a fixed bool
    takes, in which another stands."""
    q = cudaq.qvector(2)
    rx(theta[0], q[0])
    h(q[0])
    rx(0.3, q[0])
    if flag:
        rx(0.7, q[1])
    ry(theta[1], q[1])


@cudaq.kernel
def held_on_wires(wires: list[int], theta: list[float]):
    """``held_by_flag``'s line on a qubit a fixed list's element picks."""
    q = cudaq.qvector(2)
    rx(theta[0], q[wires[0]])
    h(q[wires[0]])
    rx(0.3, q[wires[0]])
    ry(theta[1], q[wires[1]])


@cudaq.kernel
def held_by_word(word: cudaq.pauli_word, theta: list[float]):
    """An rz at an argument's angle and one at a number on qubit 1, and between them the rz
    NVQIR makes there of an exp_pauli by a fixed word."""
    q = cudaq.qvector(2)
    rz(theta[0], q[1])
    exp_pauli(0.4, q, word)
    rz(0.3, q[1])
    ry(theta[1], q[0])


@cudaq.kernel
def held_beside_floats(flag: bool, a: float, b: float):
    """``held_by_flag``'s lines, at two float arguments behind a fixed bool: each read at its
    own column of the argument block, which the fixed bool takes none of."""
    q = cudaq.qvector(2)
    rx(a, q[0])
    h(q[0])
    rx(0.3, q[0])
    rx(b, q[1])
    if flag:
        x(q[1])


@cudaq.kernel
def held_and_measured(flag: bool, theta: list[float]):
    """``held_by_flag``'s line, and a qubit the kernel measures, which a fixed bool flips."""
    q = cudaq.qvector(2)
    rx(theta[0], q[0])
    h(q[0])
    rx(0.3, q[0])
    rx(theta[1], q[1])
    if flag:
        x(q[1])
    mz(q[1])


@cudaq.kernel
def flips_scaled(count: int, theta: list[float]):
    """An angle the kernel computes, on as many qubits as a fixed int says, all measured."""
    q = cudaq.qvector(count)
    rx(2.0 * theta[0], q[0])
    rx(theta[1], q[1])
    mz(q)


@cudaq.kernel
def loop_if(theta: list[float]):
    """A branch on a loop's counter beside an angle the kernel computes: no fixed argument
    and no captured value."""
    q = cudaq.qvector(3)
    for i in range(3):
        if i == 0:
            h(q[0])
        rx(2.0 * theta[i], q[i])


@cudaq.kernel
def len_if(theta: list[float]):
    """A branch on an argument's length, beside an angle the kernel computes."""
    q = cudaq.qvector(2)
    if len(theta) > 1:
        h(q[1])
    rx(2.0 * theta[0], q[0])
    ry(theta[1], q[1])


@cudaq.kernel
def counted_loop_if(count: int, theta: list[float]):
    """``loop_if``, its loop bounded by a fixed int: the branch is on the loop's counter."""
    q = cudaq.qvector(3)
    for i in range(count):
        if i == 0:
            h(q[0])
        rx(2.0 * theta[i], q[i])


@cudaq.kernel
def skipped_beside_loop_if(flag: bool, theta: list[float]):
    """A branch a fixed bool does not take, beside ``loop_if``'s on a loop's counter."""
    q = cudaq.qvector(3)
    if flag:
        x(q[2])
    for i in range(3):
        if i == 0:
            h(q[0])
        rx(2.0 * theta[i], q[i])


@cudaq.kernel
def taken_beside_scaled(flag: bool, theta: list[float]):
    """A branch a fixed bool takes; a captured float in an angle, deciding no branch."""
    q = cudaq.qvector(2)
    ry(SCALE * theta[0], q[0])
    if flag:
        x(q[1])
    rx(2.0 * theta[1], q[1])


@cudaq.kernel
def taken_captured_beside_scaled(scale: int, theta: list[float]):
    """A branch a captured bool takes; a fixed int in an angle, deciding no branch."""
    q = cudaq.qvector(2)
    ry(scale * theta[0], q[0])
    if TAKES:
        x(q[1])
    rx(2.0 * theta[1], q[1])


@cudaq.kernel
def flag_beside(flags: list[bool], theta: list[float]):
    """A branch on a list[bool]'s element, which is not written into the IR, beside an angle
    the kernel computes."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    if flags[0]:
        x(q[1])
    rx(2.0 * theta[1], q[1])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measures_if_listed(flags: list[bool], theta: list[float]):
    """``measures_if``, switched by a list[bool]'s element."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if flags[0]:
        mz(q)


@cudaq.kernel
def measures_if_indexed(idx: list[int], theta: list[float]):
    """``measures_if``, switched by a list[int]'s element compared."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if idx[0] > 0:
        mz(q)


@cudaq.kernel
def measures_if_real(c: complex, theta: list[float]):
    """``measures_if``, switched by a complex's real part."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if c.real > 0.0:
        mz(q)


@cudaq.kernel
def measures_by_count(count: int, theta: list[float]):
    """Measurements in a loop a fixed int bounds."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    for i in range(count):
        mz(q[i])


@cudaq.kernel
def measures_by_element(idx: list[int], theta: list[float]):
    """Measurements in a loop a list[int]'s element bounds."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    for i in range(idx[0]):
        mz(q[i])


@cudaq.kernel
def measures_at_turn(turn: int, theta: list[float]):
    """A measurement at the turn a fixed int picks, of a loop CUDA-Q's default bound leaves
    whole."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    for i in range(60):
        if i == turn:
            mz(q)


@cudaq.kernel
def measures_if_captured_beside(count: int, theta: list[float]):
    """``measures_if_captured``, beside a fixed int."""
    q = cudaq.qvector(2)
    for i in range(count):
        ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if MEASURES:
        mz(q)


@cudaq.kernel
def measured_all(q: cudaq.qview):
    mz(q)


@cudaq.kernel
def calls_measured_if(flag: bool, theta: list[float]):
    """A call of a kernel that measures, switched by a fixed bool."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if flag:
        measured_all(q)


@cudaq.kernel
def measures_if_handed(q: cudaq.qview, do: bool):
    if do:
        mz(q)


@cudaq.kernel
def hands_measure_switch(flag: bool, theta: list[float]):
    """A fixed bool handed to a called kernel, which it switches the measurement of."""
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    rx(theta[1], q[1])
    x.ctrl(q[0], q[1])
    measures_if_handed(q, flag)


def _cudaq_at(kernel, arguments, rows):
    """``_cudaq_now`` for a kernel with fixed arguments: ``arguments(row)`` is the kernel's
    own arguments around a row's angles."""
    cudaq.set_target("qpp-cpu")
    try:
        states = torch.from_numpy(np.stack([np.array(cudaq.get_state(
            kernel, *arguments(row)), dtype=complex) for row in rows]))
        op = _observable(states.shape[1].bit_length() - 1)

        def objective(angles):
            return cudaq.observe(kernel, op, *arguments(angles)).expectation()

        values = torch.tensor([objective(row) for row in rows], dtype=torch.float64)
        grads = torch.tensor([cudaq.gradients.CentralDifference().compute(
            row, objective, objective(row)) for row in rows], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    return op, values, grads, states


def _at_values(kind: str, kernel, steps, width: int = 2,
               diff_method: str = "adjoint") -> bool:
    """``_follows`` for a kernel's fixed arguments: one kernel object at each of ``steps``
    -- a label, the kernel's arguments around its angles as ``arguments(theta)`` gives
    them, and what to rebind first, if anything -- against CUDA-Q at that step:
    ``observe_batch``'s values and gradients, by ``diff_method``, and
    ``get_state_batch``'s amplitudes, on both targets. A step shows something only if
    CUDA-Q's own state moved at it, by ``MOVED`` or to another width."""
    theta = torch.rand(ROWS, width, generator=torch.Generator().manual_seed(5)) * 2.0 + 0.3
    rows = theta.double().tolist()
    ok, before = True, None
    for label, arguments, *change in steps:
        for rebind in change:
            rebind()
        op, values, grads, states = _cudaq_at(kernel, arguments, rows)
        if before is not None and before.shape == states.shape \
                and (states - before).abs().max().item() < MOVED:
            ok &= _report(f"{kind}: {label}", False, "CUDA-Q's own state did not move here")
            continue
        before = states
        n = states.shape[1].bit_length() - 1
        cells, good = [], True
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            try:
                leaf = theta.cuda().requires_grad_()
                got = cuqml.observe_batch(kernel, op, *arguments(leaf),
                                          diff_method=diff_method)
                got.sum().backward()
                psi = cuqml.get_state_batch(kernel, *arguments(theta.cuda()))
                if target == "cuqml-tensornet":
                    psi = psi.amplitudes([format(i, f"0{n}b")[::-1] for i in range(2 ** n)])
                # A gate-free circuit reads no angle, and torch leaves such a leaf's
                # gradient unset: it is zero.
                grad = torch.zeros_like(leaf) if leaf.grad is None else leaf.grad
                got, grad, psi = (got.detach().double().cpu(), grad.double().cpu(),
                                  psi.detach().to(torch.complex128).cpu())
            except Exception as e:  # noqa: BLE001
                cells.append(f"{target} raised {' '.join(str(e).split())[:60]}")
                good = False
                continue
            finally:
                cudaq.set_target("cuqml")
            if psi.shape != states.shape:
                cells.append(f"{target} state {tuple(psi.shape)}, "
                             f"CUDA-Q's {tuple(states.shape)}")
                good = False
                continue
            apart = [(got - values).abs().max().item(), (psi - states).abs().max().item(),
                     (grad - grads).abs().max().item()]
            cells.append(f"{target} {apart[0]:.0e} {apart[1]:.0e} {apart[2]:.0e}")
            good &= max(apart) < TOL
        ok &= _report(f"{kind}: {label}", good,
                      "max |cuqml - cudaq| value, state, gradient: " + "; ".join(cells))
    return ok


def check_fixed_numbers() -> bool:
    """An int that bounds a loop, sizes a register, picks a qubit, and is arithmetic in
    two angles from behind the list; an np.int64 given for one; a bool as a switch, in an
    if / else and negated, and in an angle's arithmetic, ``rx(flag * theta[0])`` -- which
    CUDA-Q's passes fold, written in, before the lift reads the IR. And the edges: one row
    with no batch axis, at fp64, on both targets, in the shapes a single vector gets."""
    ok = _at_values("an int, a loop bound", deep_by, [
        (f"layers = {v!r}", lambda t, v=v: (v, t)) for v in (1, 3, np.int64(4), 1)])
    ok &= _at_values("an int, a qubit count", sized_by, [
        (f"count = {v}", lambda t, v=v: (v, t)) for v in (2, 3, 2)])
    ok &= _at_values("an int, a qubit picked", picked_by, [
        (f"pick = {v}", lambda t, v=v: (v, t)) for v in (1, 0, 1)])
    ok &= _at_values("an int in arithmetic, after the list", scaled_by, [
        (f"scale = {v}", lambda t, v=v: (t, v)) for v in (2, 3, 2)])
    ok &= _at_values("a bool, a switch", switched_by, [
        (f"flag = {v}", lambda t, v=v: (v, t)) for v in (True, False, True)])
    ok &= _at_values("a bool in an angle", bool_angle, [
        (f"flag = {v}", lambda t, v=v: (v, t)) for v in (True, False, True)])

    theta = _thetas()[0].double()
    try:
        for value in (3, 1, 3):
            op, want, _, states = _cudaq_at(deep_by, lambda t: (value, t), [theta.tolist()])
            n = states.shape[1].bit_length() - 1
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target, option="fp64")
                try:
                    got = cuqml.observe_batch(deep_by, op, value, theta.cuda())
                    psi = cuqml.get_state_batch(deep_by, value, theta.cuda())
                    if target == "cuqml-tensornet":
                        psi = psi.amplitudes([format(i, f"0{n}b")[::-1]
                                              for i in range(2 ** n)])
                    shapes = (tuple(got.shape), tuple(psi.shape))
                    apart = max((got.cpu() - want[0]).abs().item(),
                                (psi.cpu() - states[0]).abs().max().item()
                                if shapes[1] == (2 ** n,) else float("inf"))
                    said = (f"max |cuqml - cudaq| = {apart:.2e}, value {shapes[0]}, "
                            f"state {shapes[1]}")
                    passed = apart < TOL and shapes == ((), (2 ** n,))
                except Exception as e:  # noqa: BLE001
                    said, passed = " ".join(str(e).split())[:70], False
                ok &= _report(f"fp64, one row: layers = {value}, {target}", passed, said)
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_fixed_lists() -> bool:
    """A list[int] that picks qubits, given as a list, a NumPy array and a tuple; one whose
    elements pick qubits and whose length bounds the loop over them, beside an angle the
    kernel computes, its length changed; and a list[bool] of switches."""
    ok = _at_values("list[int], qubits picked", wired_by, [
        (f"wires = {v!r}", lambda t, v=v: (v, t))
        for v in ([0, 1], [1, 0], np.array([0, 1]), (1, 0), [0, 1])])
    ok &= _at_values("list[int], its length a loop bound", counted_by, [
        (f"wires = {v}", lambda t, v=v: (v, t)) for v in ([2, 1], [0, 2, 1], [2, 1])])
    ok &= _at_values("list[bool], switches", flagged_by, [
        (f"flags = {v}", lambda t, v=v: (v, t))
        for v in ([True, False], [True, True], [True, False])])
    return ok


def check_fixed_words() -> bool:
    """A cudaq.pauli_word that names an exp_pauli, given as one and as the str CUDA-Q
    takes for one, changed and changed back: the rotations CUDA-Q makes of it are lined up
    with the angle written by the word, which is read from the value."""
    return _at_values("cudaq.pauli_word, an exp_pauli", evolved_by, [
        (f"word = {v!r}", lambda t, v=v: (v, t))
        for v in (cudaq.pauli_word("XY"), "ZX", "XY")])


def check_fixed_other_kinds() -> bool:
    """A complex whose real part is an angle: given as one, as a float CUDA-Q makes one
    of, and as a NumPy complex."""
    return _at_values("complex, an angle", phased_by, [
        (f"phase = {v!r}", lambda t, v=v: (v, t))
        for v in (0.5 + 2.0j, 2.5, np.complex128(0.5 + 2.0j))])


def check_fixed_positions() -> bool:
    """Two ints in two roles, swapped and swapped back: a value written into the other's
    formal shows. And fixed arguments at every position among the ones a batch varies:
    the values, and the gradient of a list per row and of a shared one summed, against
    CentralDifference."""
    ok = _at_values("two ints in two roles", two_roles, [
        (f"(depth, pick) = ({d}, {p})", lambda t, d=d, p=p: (d, t, p))
        for d, p in ((3, 1), (1, 3), (3, 1))])
    g = torch.Generator().manual_seed(7)
    xs = torch.rand(ROWS, 3, generator=g) * 2.0 + 0.3
    w = torch.rand(2, generator=g) * 2.0 + 0.3
    rows = [xs[r].double().tolist() + w.double().tolist() for r in range(ROWS)]

    def objective(t):
        return cudaq.observe(positioned, H, 3, t[:3], True, t[3:], 0.37).expectation()

    cudaq.set_target("qpp-cpu")
    try:
        want = torch.tensor([objective(row) for row in rows], dtype=torch.float64)
        grads = torch.tensor([cudaq.gradients.CentralDifference().compute(
            row, objective, objective(row)) for row in rows], dtype=torch.float64)
    finally:
        cudaq.set_target("cuqml")
    for target in ("cuqml", "cuqml-tensornet"):
        cudaq.set_target(target)
        try:
            tx, tw = xs.cuda().requires_grad_(), w.cuda().requires_grad_()
            got = cuqml.observe_batch(positioned, H, 3, tx, True, tw, 0.37)
            got.sum().backward()
            apart = [(got.detach().double().cpu() - want).abs().max().item(),
                     (tx.grad.double().cpu() - grads[:, :3]).abs().max().item(),
                     (tw.grad.double().cpu() - grads[:, 3:].sum(dim=0)).abs().max().item()]
            said = (f"max |cuqml - cudaq| value, x per row, w summed: {apart[0]:.0e} "
                    f"{apart[1]:.0e} {apart[2]:.0e}")
            passed = max(apart) < TOL
        except Exception as e:  # noqa: BLE001
            said, passed = " ".join(str(e).split())[:70], False
        finally:
            cudaq.set_target("cuqml")
        ok &= _report(f"(int, list, bool, list, number), {target}", passed, said)
    return ok


def check_fixed_beside_captured() -> bool:
    """A fixed int beside a captured float, each changed alone and changed back; and the
    program for a pair of values found again, the program it was."""
    surface = cuqml._torch
    try:
        ok = _at_values("a fixed int beside a captured float", deep_and_scaled, [
            ("depth = 1, SCALE = 0.5", lambda t: (1, t), lambda: _bind(SCALE=0.5)),
            ("depth = 3", lambda t: (3, t)),
            ("SCALE = 2.5", lambda t: (3, t), lambda: _bind(SCALE=2.5)),
            ("depth = 1", lambda t: (1, t)),
            ("SCALE = 0.5", lambda t: (1, t), lambda: _bind(SCALE=0.5))])
        theta = _thetas().cuda()
        key = (deep_and_scaled, (0, 2), "cuda:0", torch.float32, "sv")
        found = []
        for depth, scale in ((1, 0.5), (3, 0.5), (1, 2.5), (1, 0.5)):
            _bind(SCALE=scale)
            cuqml.observe_batch(deep_and_scaled, H2, depth, theta)
            found.append(surface._PROGRAMS[key])
        ok &= _report("a pair of values, found again", found[3] is found[0]
                      and len({id(program) for program in found}) == 3,
                      f"{len({id(program) for program in found})} programs for 3 pairs; "
                      f"the first pair again {'the' if found[3] is found[0] else 'not the'} "
                      f"program it was")
    finally:
        _bind(SCALE=0.5)
        cudaq.set_target("cuqml")
    return ok


def check_fixed_sampled_and_layered() -> bool:
    """``sample_batch`` at a fixed qubit count and a fixed switch, every shot
    ``cudaq.sample``'s key where the outcome is certain, with and without
    ``explicit_measurements``; and beside an angle the kernel computes, which under
    ``explicit_measurements`` has the kernel captured to its end once more, at the count.

    ``TorchLayer(..., args=...)``: its values ``cudaq.observe``'s and its amplitudes
    ``cudaq.get_state``'s as ``layer.args`` is given others and given back, its
    ``n_qubits`` following, and what it refuses on a first forward -- a parameter the
    kernel never reads, a basis state of another width than the state -- refused on the
    forward where the values make it so. Its gradient in inputs and weights against
    ``CentralDifference``, inside ``nn.Sequential``, by both ``diff_method``s. And
    ``args`` out of ``state_dict``, and in ``repr`` where it is given."""
    pi = torch.pi
    angles = torch.tensor([[0.0, 0.0], [pi, 0.0], [0.0, pi], [pi, pi]], dtype=torch.float32)
    ok = True
    try:
        for count, flag in ((2, True), (3, False), (2, True)):
            cudaq.set_target("qpp-cpu")
            want = [cudaq.sample(flips_at, count, flag, row, shots_count=16).most_probable()
                    for row in angles.double().tolist()]
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                for explicit in (False, True):
                    got = cuqml.sample_batch(flips_at, count, flag, angles.cuda(),
                                             shots_count=16, explicit_measurements=explicit)
                    same = got.most_probable() == want and all(
                        bool((got[r] == int(want[r], 2)).all()) for r in range(len(want)))
                    ok &= _report(f"sample_batch, count = {count}, flag = {flag}, {target}"
                                  f"{', explicit' if explicit else ''}", same,
                                  f"every shot is cudaq.sample's key ({want})" if same else
                                  f"cudaq.sample gives {want}, cuqml {got.most_probable()}")
        halves = torch.tensor([[0.0, 0.0], [pi / 2, 0.0], [0.0, pi], [pi / 2, pi]])
        for count in (2, 3, 2):
            cudaq.set_target("qpp-cpu")
            want = [cudaq.sample(flips_scaled, count, row, shots_count=16).most_probable()
                    for row in halves.double().tolist()]
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                for explicit in (False, True):
                    got = cuqml.sample_batch(flips_scaled, count, halves.cuda(),
                                             shots_count=16, explicit_measurements=explicit)
                    same = got.most_probable() == want and all(
                        bool((got[r] == int(want[r], 2)).all()) for r in range(len(want)))
                    ok &= _report(f"sample_batch, a computed angle, count = {count}, {target}"
                                  f"{', explicit' if explicit else ''}", same,
                                  f"every shot is cudaq.sample's key ({want})" if same else
                                  f"cudaq.sample gives {want}, cuqml {got.most_probable()}")

        inputs = torch.rand(ROWS, 2, generator=torch.Generator().manual_seed(6)) + 0.3
        rows = [row + [0.7] for row in inputs.double().tolist()]
        ops = [cudaq.spin.z(0), cudaq.spin.z(1) * cudaq.spin.z(2) + 0.4 * cudaq.spin.x(0)]
        basis = ["000", "111", "101"]

        def weight(weights):
            weights.fill_(0.7)

        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            layers = [("", cuqml.TorchLayer(reads_by, 1, ops, init=weight,
                                            args=(3, 3)).cuda()),
                      (", amplitudes", cuqml.TorchLayer(reads_by, 1, amplitudes=basis,
                                                        init=weight, args=(3, 3)).cuda())]
            for count, read in ((3, 3), (4, 3), (3, 2), (3, 3)):
                cudaq.set_target("qpp-cpu")
                want = [torch.tensor([[cudaq.observe(reads_by, op, count, row, read)
                                       .expectation() for op in ops] for row in rows],
                                     dtype=torch.float64),
                        # Three bits name a basis state of three qubits and of no other.
                        torch.tensor([cudaq.get_state(reads_by, count, row, read)
                                      .amplitudes(basis) for row in rows])
                        if count == 3 else None]
                cudaq.set_target(target)
                for (what, layer), reference in zip(layers, want):
                    layer.args = (count, read)
                    refusal = ("never reads theta[2]" if read == 2 else
                               "the state has 4 qubit(s)" if what and count == 4 else None)
                    try:
                        out = layer(inputs.cuda()).detach()
                        if what:
                            out = torch.view_as_complex(out.reshape(ROWS, len(basis), 2))
                        apart = (float("nan") if reference is None else (
                            out.cpu().to(reference.dtype) - reference).abs().max().item())
                        said = (f"max |cuqml - cudaq| = {apart:.2e}, "
                                f"n_qubits {layer.n_qubits}")
                        passed = refusal is None and apart < TOL and layer.n_qubits == count
                    except (ValueError, RuntimeError) as e:
                        said = " ".join(str(e).split())
                        passed = (refusal is not None and refusal in said
                                  and "cuqml.TorchLayer" in said)
                    ok &= _report(f"TorchLayer{what}, args = {(count, read)}, {target}",
                                  passed, said[:72])

        def objective(t):
            return sum(cudaq.observe(reads_by, op, 3, t, 3).expectation() for op in ops)

        cudaq.set_target("qpp-cpu")
        grads = torch.tensor([cudaq.gradients.CentralDifference().compute(
            row, objective, objective(row)) for row in rows], dtype=torch.float64)
        for target in ("cuqml", "cuqml-tensornet"):
            for method in ("adjoint", "parameter-shift"):
                cudaq.set_target(target)
                layer = cuqml.TorchLayer(reads_by, 1, ops, init=weight, args=(3, 3),
                                         diff_method=method).cuda()
                leaf = inputs.cuda().requires_grad_()
                torch.nn.Sequential(torch.nn.Identity(), layer)(leaf).sum().backward()
                apart = [(leaf.grad.double().cpu() - grads[:, :2]).abs().max().item(),
                         abs(layer.weights.grad.double().item() - grads[:, 2].sum().item())]
                ok &= _report(f"TorchLayer in nn.Sequential, {method}, {target}",
                              max(apart) < TOL,
                              f"max |cuqml - CentralDifference| inputs, weight summed: "
                              f"{apart[0]:.0e} {apart[1]:.0e}")
        layer = cuqml.TorchLayer(reads_by, 1, ops, args=(3, 3))
        plain = cuqml.TorchLayer(one_list, 1, ops)
        kept = list(layer.state_dict())
        ok &= _report("TorchLayer: args out of state_dict, in repr",
                      kept == ["weights"] and "args=(3, 3)" in repr(layer)
                      and "args" not in repr(plain),
                      f"state_dict {kept}; {' '.join(repr(layer).split())}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_fixed_called() -> bool:
    """A fixed int handed on to a called kernel and to cudaq.adjoint of it, changed and
    changed back: the angles are read as arguments negated, the third capture at the
    fixed value."""
    return _at_values("a fixed int, handed to a called kernel", undone_by, [
        (f"n = {v}", lambda t, v=v: (v, t)) for v in (1, 2, 1)])


def check_fixed_held_and_shifted() -> bool:
    """Two more ways a kept program is run. Parameter shift runs it at shifted angles: at
    a fixed loop bound and at a fixed int in arithmetic, each changed and changed back,
    against CentralDifference. And a result holds the program it came from: two results
    either side of a change are differentiated in one backward, against CUDA-Q's two
    values and the sum of its two gradients; and on cuqml-tensornet a state taken at one
    value is read after a call at another, against cudaq.get_state at the first."""
    ok = _at_values("parameter shift, a loop bound", deep_by, [
        (f"layers = {v}", lambda t, v=v: (v, t)) for v in (1, 3, 1)],
        diff_method="parameter-shift")
    ok &= _at_values("parameter shift, an int in arithmetic", scaled_by, [
        (f"scale = {v}", lambda t, v=v: (t, v)) for v in (2, 3, 2)],
        diff_method="parameter-shift")
    theta = _thetas()
    rows = theta.double().tolist()
    op, first, first_grads, first_states = _cudaq_at(deep_by, lambda t: (1, t), rows)
    _, second, second_grads, second_states = _cudaq_at(deep_by, lambda t: (3, t), rows)
    moved = (first_states - second_states).abs().max().item() > MOVED
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            leaf = theta.cuda().requires_grad_()
            one = cuqml.observe_batch(deep_by, op, 1, leaf)
            two = cuqml.observe_batch(deep_by, op, 3, leaf)
            (one + two).sum().backward()
            apart = [(one.detach().double().cpu() - first).abs().max().item(),
                     (two.detach().double().cpu() - second).abs().max().item(),
                     (leaf.grad.double().cpu() - first_grads - second_grads)
                     .abs().max().item()]
            ok &= _report(f"two results either side of a change, one backward, {target}",
                          moved and max(apart) < TOL,
                          f"max |cuqml - cudaq| at layers = 1, at 3, gradient of the sum: "
                          f"{apart[0]:.0e} {apart[1]:.0e} {apart[2]:.0e}")
        cudaq.set_target("cuqml-tensornet")
        held = cuqml.get_state_batch(deep_by, 1, theta.cuda())
        cuqml.get_state_batch(deep_by, 3, theta.cuda())
        psi = held.amplitudes([format(i, "02b")[::-1] for i in range(4)])
        apart = (psi.detach().to(torch.complex128).cpu() - first_states).abs().max().item()
        ok &= _report("a state taken at layers = 1, read after a call at 3",
                      moved and apart < TOL,
                      f"max |cuqml-tensornet - cudaq.get_state at 1| = {apart:.2e}")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_fixed_store() -> bool:
    """A sweep over a fixed value does not grow what is kept without limit, and a value
    still held is not captured again -- as for a captured value (``check_captured_store``).
    A fixed int swept over more values than the store sets aside, each step against
    CUDA-Q: the store that grows by kernel holds as many programs after as before, and the
    programs set aside number the bound, this kernel's all of them; the oldest value still
    held is the program it was, and a value dropped is captured again. A kernel with a
    fixed argument and no capture, at one value, another and the first again, is the
    first one's program, which no kernel with neither would be found by. One value given
    in each spelling CUDA-Q takes for it is one program. A kernel with neither is found
    by its key alone. No key kept holds a call's values, only the widths."""
    surface = cuqml._torch
    kept = surface._DISPLACED_KEPT
    values = list(range(1, kept + 9))
    theta = _thetas()
    rows = theta.double().tolist()
    op = _observable(2)

    def key(kernel, widths=(0, 2)):
        return (kernel, widths, "cuda:0", torch.float32, "sv")

    def at(n):
        return cuqml.observe_batch(swept_by, op, n, theta.cuda()).double().cpu()

    try:
        cudaq.set_target("qpp-cpu")
        want = [torch.tensor([cudaq.observe(swept_by, op, n, row).expectation()
                              for row in rows], dtype=torch.float64) for n in values]
        cudaq.set_target("cuqml")
        at(values[0])
        before = len(surface._PROGRAMS)
        programs, worst = [], 0.0
        for n, value in zip(values, want):
            worst = max(worst, (at(n) - value).abs().max().item())
            programs.append(surface._PROGRAMS[key(swept_by)])
        ok = _report(f"a sweep of {len(values)} values of a fixed int", worst < TOL,
                     f"max |cuqml - cudaq.observe| = {worst:.2e}")
        aside = sum(k[0][0] is swept_by for k in surface._DISPLACED)
        ok &= _report("the store: by kernel, as it was", len(surface._PROGRAMS) == before,
                      f"{before} programs before the sweep, {len(surface._PROGRAMS)} after")
        ok &= _report("the store: set aside, bounded",
                      aside == len(surface._DISPLACED) == kept,
                      f"{aside} of this kernel, {len(surface._DISPLACED)} in all, "
                      f"bound {kept}")
        apart = (at(values[7]) - want[7]).abs().max().item()
        ok &= _report("the store: the oldest value still held",
                      surface._PROGRAMS[key(swept_by)] is programs[7] and apart < TOL,
                      f"the program it was; max |cuqml - cudaq.observe| = {apart:.2e}")
        apart = (at(values[0]) - want[0]).abs().max().item()
        ok &= _report("the store: a value dropped",
                      surface._PROGRAMS[key(swept_by)] is not programs[0] and apart < TOL,
                      f"captured again; max |cuqml - cudaq.observe| = {apart:.2e}")
        found = []
        for n in (5, 6, 5):
            at(n)
            found.append(surface._PROGRAMS[key(swept_by)])
        ok &= _report("the store: one value, another, the first again",
                      found[2] is found[0] and found[1] is not found[0],
                      f"the first value's program {'again' if found[2] is found[0] else 'not'}"
                      f", another between")
        apart = []
        for kernel, spellings in ((swept_by, (2, np.int64(2))),
                                  (evolved_by, ("XY", cudaq.pauli_word("XY"))),
                                  (wired_by, ([0, 1], (0, 1), np.array([0, 1])))):
            found = []
            for value in spellings:
                cuqml.observe_batch(kernel, op, value, theta.cuda())
                found.append(surface._PROGRAMS[key(kernel)])
            apart += [f"{kernel.name} {v!r}" for v, program in zip(spellings, found)
                      if program is not found[0]]
        ok &= _report("the store: one value in each spelling, one program", not apart,
                      f"captured again: {', '.join(apart) or 'none'}")
        cuqml.observe_batch(one_list, op, theta.cuda())
        bare = surface._PROGRAMS[key(one_list, (2,))].bound
        ok &= _report("the store: a kernel with neither, found by its key", bare == (),
                      f"bound {bare!r}")
        # The widths a call hands on carry its fixed values; a program is kept by them as
        # a plain tuple, so that no key holds a call's values while the program is kept.
        held = [k for k in surface._PROGRAMS if type(k[1]) is not tuple]
        held += [k for k, _ in surface._DISPLACED if type(k[1]) is not tuple]
        ok &= _report("the store: kept by the widths alone, holding no call's values",
                      not held, f"{len(held)} key(s) holding more than the widths")
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_fixed_refusals() -> bool:
    """What a fixed argument cannot be is refused by name, on both targets wherever the
    call reaches one: a tensor, of any shape; a value CUDA-Q's own conversion refuses, in
    its words beside cudaq.observe's for the same value, or that its launcher refuses; a
    list for an int first argument, which cudaq.observe broadcasts instead; a kernel whose
    arguments are all fixed; a type no batched call takes yet. In the IR: a fixed value
    read where an angle's number has to be, a word read where rotations are lined up, and
    a branch on an argument a batch varies, beside fixed ones. A branch kept beside an angle
    the kernel computes, which cudaq.observe answers, in words that blame a fixed argument
    or a value captured from Python only where one takes it -- each answered at the value
    where it is not taken -- and that otherwise say what it is on: a loop's counter, an
    argument's length, a list's element not written in. A register started from a fixed
    list, in the target's own words. ``TorchLayer``'s ``args`` that do not match its kernel,
    or are no tuple. An int past what CUDA-Q's int holds, which cudaq.observe fails on, by
    name with the range, its ends answered, and a list[int]'s element past it in CUDA-Q's
    words. Fixed values beside a captured one that leave the kernel no gate, both named, a
    captured kernel by its name. No list[float] or float argument a tensor, beside a fixed
    one."""
    surface = cuqml._torch
    theta = _thetas()
    row = theta[0].double().tolist()
    ok = True

    def named(label, needles, call, targets=("cuqml",), absent=()):
        result = True
        for target in targets:
            cudaq.set_target(target)
            try:
                said = _says(call)
            finally:
                cudaq.set_target("cuqml")
            result &= _report(f"refused: {label}, {target}",
                              all(needle in said for needle in needles)
                              and not any(word in said for word in absent), said[:80])
        return result

    def as_cudaq(label, kernel, args, needles=(), on_target=False):
        """Refused at a batched call, on both targets, in the words ``cudaq.observe``
        refuses the same arguments with -- on qpp-cpu, or on the target itself where the
        refusal is the target's -- beside ``needles``."""
        result = True
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target if on_target else "qpp-cpu")
            try:
                said = _says(lambda: cudaq.observe(kernel, H2, *args(row)))
            finally:
                cudaq.set_target("cuqml")
            cudaq.set_target(target)
            try:
                got = _says(lambda: cuqml.observe_batch(kernel, H2, *args(theta.cuda())))
            finally:
                cudaq.set_target("cuqml")
            result &= _report(f"refused: {label}, {target}",
                              said not in ("was accepted", "") and said in got
                              and all(needle in got for needle in needles),
                              f"in cudaq.observe's words, {said[:50]}" if said in got
                              else got[:80])
        return result

    def answered(label, kernel, args):
        cudaq.set_target("qpp-cpu")
        try:
            want = torch.tensor([cudaq.observe(kernel, H2, *args(r)).expectation()
                                 for r in theta.double().tolist()], dtype=torch.float64)
        finally:
            cudaq.set_target("cuqml")
        result = True
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            try:
                apart = (cuqml.observe_batch(kernel, H2, *args(theta.cuda())).double().cpu()
                         - want).abs().max().item()
                said, passed = f"max |cuqml - cudaq.observe| = {apart:.2e}", apart < TOL
            except Exception as e:  # noqa: BLE001
                said, passed = " ".join(str(e).split())[:80], False
            finally:
                cudaq.set_target("cuqml")
            result &= _report(f"answered: {label}, {target}", passed, said)
        return result

    def fixed(kernel, i, declared):
        return (f"argument {i} of kernel '{kernel.name}' is {declared}, a fixed argument",)

    # A tensor for a fixed argument, of any shape: refused before any target is asked.
    for label, kernel, value, declared in (
            ("a 0-D tensor for an int", deep_by, torch.tensor(2), "int"),
            ("a 1-D tensor for an int", deep_by, torch.tensor([2, 3]), "int"),
            ("a 2-D tensor for an int", deep_by, torch.tensor([[2], [3]]), "int"),
            ("a tensor for a list[int]", wired_by, torch.tensor([0, 1]), "list[int]"),
            ("a tensor for a bool", switched_by, torch.tensor(True), "bool")):
        ok &= named(label, (*fixed(kernel, 0, declared), "got a torch.Tensor"),
                    lambda kernel=kernel, value=value: cuqml.observe_batch(
                        kernel, H2, value, theta.cuda()))

    # What CUDA-Q's conversion refuses, in its words, beside cudaq.observe's.
    for label, kernel, value, declared in (
            ("True for an int", deep_by, True, "int"),
            ("3.0 for an int", deep_by, 3.0, "int"),
            ("a tuple for an int", deep_by, (2,), "int"),
            ("a 0-D array for an int", deep_by, np.array(2), "int"),
            ("1 for a bool", switched_by, 1, "bool"),
            ("np.bool_(True) for a bool", switched_by, np.bool_(True), "bool"),
            ("[0.0, 1.0] for a list[int]", wired_by, [0.0, 1.0], "list[int]")):
        ok &= as_cudaq(label, kernel, lambda t, value=value: (value, t),
                       (*fixed(kernel, 0, declared), "CUDA-Q refuses the value"))
    # What its conversion lets through and its launcher refuses, as cudaq.observe's does.
    ok &= as_cudaq("a tuple for a bool", switched_by, lambda t: ((True,), t))
    # And what its conversion makes of a tuple of floats for a list[int]: the ints.
    ok &= answered("(0.0, 1.5) for a list[int], made [0, 1]", wired_by,
                   lambda t: ((0.0, 1.5), t))

    # A list for an int that comes first: cudaq.observe takes it as a broadcast, a call
    # per element; a batched call refuses it, and keeps no program for it.
    cudaq.set_target("qpp-cpu")
    try:
        broadcast = _says(lambda: cudaq.observe(deep_by, H2, [1, 2], row))
    finally:
        cudaq.set_target("cuqml")
    kept = (len(surface._PROGRAMS), len(surface._DISPLACED))
    said = _says(lambda: cuqml.observe_batch(deep_by, H2, [1, 2], theta.cuda()))
    ok &= _report("refused: a list for an int first argument",
                  all(needle in said for needle in (*fixed(deep_by, 0, "int"),
                                                    "CUDA-Q refuses the value"))
                  and kept == (len(surface._PROGRAMS), len(surface._DISPLACED)),
                  f"the store as it was; cudaq.observe broadcasts, and here says "
                  f"{broadcast[:40]}")

    ok &= named("a kernel whose arguments are all fixed",
                ("kernel 'all_fixed' has no list[float] or float argument",
                 "its arguments are all fixed", "cudaq.observe"),
                lambda: cuqml.observe_batch(all_fixed, H2, 2, True))
    # A fixed value that leaves the kernel no gate, a loop of none: CUDA-Q answers it, and
    # the engine runs no circuit of none, so a batched call refuses it naming the value.
    cudaq.set_target("qpp-cpu")
    try:
        none = _says(lambda: cudaq.observe(deep_by, H2, 0, row))
    finally:
        cudaq.set_target("cuqml")
    ok &= named("a fixed value that leaves the kernel no gate",
                ("'deep_by' applies no gate at the values of its fixed arguments",
                 "argument 0 = 0", "one gate or more", "cudaq.observe"),
                lambda: cuqml.observe_batch(deep_by, H2, 0, theta.cuda()),
                ("cuqml", "cuqml-tensornet"))
    ok &= _report("the same, cudaq.observe answers it", none == "was accepted", none[:70])
    ok &= named("a branch on an argument, beside two fixed ones",
                ("'branches_beside'", "a branch", "depends on the value of an argument",
                 "a fixed argument, an int or a bool"),
                lambda: cuqml.observe_batch(branches_beside, H2, 2, theta.cuda() * 2.0, 0),
                ("cuqml", "cuqml-tensornet"))

    # Read from the IR: a fixed value where an angle's number has to be.
    reads = ("which is not a bool or an int", "a list, a cudaq.pauli_word or a complex",
             "in torch")
    ok &= named("arithmetic on a list[int]'s element",
                ("'element_scaled_by'", "reads fixed argument 0", *reads),
                lambda: cuqml.observe_batch(element_scaled_by, H2, [2, 1], theta.cuda()),
                ("cuqml", "cuqml-tensornet"))
    ok &= named("an angle's index from a list[int]'s element",
                ("'indexed_by'", "reads fixed argument 0", *reads),
                lambda: cuqml.observe_batch(indexed_by, H2, [0, 1], theta.cuda()),
                ("cuqml", "cuqml-tensornet"))
    ok &= named("arithmetic on a complex's real part",
                ("'real_scaled_by'", "'complex.re'", "in torch"),
                lambda: cuqml.observe_batch(real_scaled_by, H2, 0.5 + 2.0j, theta.cuda()),
                ("cuqml", "cuqml-tensornet"))
    ok &= named("a word of a list[cudaq.pauli_word] where rotations are lined up",
                ("'words_by'", "or is handed as an argument",
                 "pass it as a cudaq.pauli_word argument"),
                lambda: cuqml.observe_batch(words_by, H2, ["XY", "ZZ"], theta.cuda()),
                ("cuqml", "cuqml-tensornet"))
    # A branch kept beside an angle the kernel computes, which cudaq.observe answers, each
    # first seen answered there. Blamed on a fixed argument, or on a value captured from
    # Python, only where one takes it; otherwise refused saying what it is on.
    kept = "kept as a branch beside an angle the kernel computes"
    fixed_, captured_ = "a fixed argument", "a value captured from Python"
    plain = ("on what is one value for every row", "a loop's counter, an argument's length",
             kept)
    wide = torch.rand(ROWS, 3, generator=torch.Generator().manual_seed(8)) * 2.0 + 0.3
    try:
        _bind(TAKES=True)
        for label, kernel, args, width, needles, absent in (
                ("a branch a fixed bool takes", taken_beside, lambda t: (True, t), 2,
                 (f"that {fixed_} takes", kept, "a kernel per case"), (captured_,)),
                ("a branch a captured bool takes", taken_beside_captured, lambda t: (t,), 2,
                 (f"that {captured_} takes", kept, "a kernel per case"), (fixed_,)),
                ("a branch a fixed bool takes, a captured float in an angle",
                 taken_beside_scaled, lambda t: (True, t), 2,
                 (f"that {fixed_} takes", kept), (captured_,)),
                ("a branch a captured bool takes, a fixed int in an angle",
                 taken_captured_beside_scaled, lambda t: (2, t), 2,
                 (f"that {captured_} takes", kept), (fixed_,)),
                ("a branch on a loop's counter", loop_if, lambda t: (t,), 3, plain,
                 (fixed_, captured_)),
                ("a branch on an argument's length", len_if, lambda t: (t,), 2, plain,
                 (fixed_, captured_)),
                ("a branch on a loop's counter, the loop a fixed int bounds", counted_loop_if,
                 lambda t: (3, t), 3, plain, (fixed_, captured_)),
                ("a branch a fixed bool does not take, beside one on a loop's counter",
                 skipped_beside_loop_if, lambda t: (False, t), 3, plain, (fixed_, captured_)),
                ("a branch on a list[bool]'s element, taken", flag_beside,
                 lambda t: ([True], t), 2,
                 (f"on what {fixed_} holds", "not written into the IR", kept), (captured_,)),
                ("a branch on a list[bool]'s element, not taken", flag_beside,
                 lambda t: ([False], t), 2,
                 (f"on what {fixed_} holds", "not written into the IR", kept), (captured_,))):
            cudaq.set_target("qpp-cpu")
            try:
                said = _says(lambda: cudaq.observe(kernel, H2, *args(
                    wide[0, :width].double().tolist())))
            finally:
                cudaq.set_target("cuqml")
            ok &= _report(f"{label}: premise, cudaq.observe answers it",
                          said == "was accepted", said[:70])
            ok &= named(label, (f"'{kernel.name}'", *needles),
                        lambda: cuqml.observe_batch(kernel, H2, *args(wide[:, :width].cuda())),
                        ("cuqml", "cuqml-tensornet"), absent)
        ok &= answered("a branch a fixed bool does not take", taken_beside,
                       lambda t: (False, t))
        _bind(TAKES=False)
        ok &= answered("a branch a captured bool does not take", taken_beside_captured,
                       lambda t: (t,))
    finally:
        _bind(TAKES=True)

    # A register started from a fixed list of amplitudes: in the target's own words.
    ok &= as_cudaq("a register started from a list[complex]", started_by,
                   lambda t: ([1.0 + 0j, 0j, 0j, 0j], t), on_target=True)

    # Types no batched call takes yet, each of which CUDA-Q itself takes, refused by name
    # before anything is captured.
    @cudaq.kernel
    def narrow(n: np.int32, theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])

    @cudaq.kernel
    def single_precision(s: np.float32, theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])

    @cudaq.kernel
    def structured(c: Settings, theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])

    @cudaq.kernel
    def paired_up(p: tuple[int, float], theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])

    @cudaq.kernel
    def nested_lists(m: list[list[float]], theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])

    @cudaq.kernel
    def takes_a_state(s: cudaq.State, theta: list[float]):
        q = cudaq.qvector(s)
        ry(theta[0], q[0])

    @cudaq.kernel
    def takes_a_kernel(op: Callable[[cudaq.qview], None], theta: list[float]):
        q = cudaq.qvector(2)
        ry(theta[0], q[0])
        op(q)

    cudaq.set_target("qpp-cpu")
    try:
        state = cudaq.get_state(one_list, [0.3, 0.9])
    finally:
        cudaq.set_target("cuqml")
    for label, kernel, value in (("np.int32", narrow, np.int32(1)),
                                 ("np.float32", single_precision, np.float32(0.5)),
                                 ("a dataclass", structured, Settings(0.5, 1)),
                                 ("a tuple", paired_up, (1, 0.5)),
                                 ("list[list[float]]", nested_lists, [[0.5]]),
                                 ("a cudaq.State", takes_a_state, state),
                                 ("a kernel", takes_a_kernel, part_a)):
        ok &= named(f"{label}, a type not yet taken",
                    (f"argument 0 of kernel '{kernel.name}' is",
                     "a type a batched call does not yet take", "capture the value"),
                    lambda kernel=kernel, value=value: cuqml.observe_batch(
                        kernel, H2, value, theta.cuda()))

    # An internal case: a build handed no value where the kernel has a fixed argument.
    ok &= named("a build with no value for a fixed argument",
                ("kernel 'deep_by' has 1 fixed argument(s)", "handed 0 value(s)"),
                lambda: surface._program(deep_by, theta.cuda(), (0, 2), torch.float32, "sv"))

    # TorchLayer's args: as many as the kernel's fixed arguments, and a tuple.
    ops = [cudaq.spin.z(0)]
    inputs = torch.rand(ROWS, 2, device="cuda")
    for label, needles, call in (
            ("args missing", ("kernel 'reads_by' takes 2 fixed argument(s) beside its "
                              "list[float] (int, int)", "args= gives 1"),
             lambda: cuqml.TorchLayer(reads_by, 1, ops, args=(3,)).cuda()(inputs)),
            ("args extra", ("takes 2 fixed argument(s)", "args= gives 3"),
             lambda: cuqml.TorchLayer(reads_by, 1, ops, args=(3, 3, 1)).cuda()(inputs)),
            ("args for a kernel of one list[float]",
             ("kernel 'one_list' takes 0 fixed argument(s)", "args= gives 1"),
             lambda: cuqml.TorchLayer(one_list, 1, ops, args=(2,)).cuda()(inputs[:, :1])),
            ("args a bare int", ("args is the tuple of the kernel's fixed arguments",
                                 "got the int 3"),
             lambda: cuqml.TorchLayer(one_list, 1, ops, args=3)),
            ("args a str", ("args is the tuple", "got the str 'XY'"),
             lambda: cuqml.TorchLayer(one_list, 1, ops, args="XY")),
            ("args given an int later", ("args is the tuple", "got the int 2"),
             lambda: setattr(cuqml.TorchLayer(one_list, 1, ops), "args", 2)),
            ("a float beside the list", ("exactly one list[float], and no float",
                                         "'floats' takes 1 list[float] and 2 float"),
             lambda: cuqml.TorchLayer(floats, 1, ops).cuda()(inputs)),
            ("a tensor in args", (*fixed(reads_by, 0, "int"), "got a torch.Tensor"),
             lambda: cuqml.TorchLayer(reads_by, 1, ops, args=(torch.tensor(3), 3))
             .cuda()(inputs))):
        ok &= named(f"TorchLayer, {label}", ("cuqml.TorchLayer", *needles), call)

    # An int past what CUDA-Q's int holds, a signed 64-bit integer: its conversion lets it
    # through, and cudaq.observe fails on it, std::bad_cast. Refused by name with the range,
    # a RuntimeError as CUDA-Q's is, by each call on both targets; each end of the range is
    # answered as cudaq.observe answers it. A list[int]'s element past it is refused as
    # CUDA-Q refuses it, in its words.
    def raised(call):
        try:
            call()
        except Exception as e:  # noqa: BLE001
            return type(e).__name__, " ".join(str(e).split())
        return None, "was accepted"

    for value in (2 ** 63, -2 ** 63 - 1):
        cudaq.set_target("qpp-cpu")
        try:
            said = _says(lambda value=value: cudaq.observe(flips_past, H2, value, row))
        finally:
            cudaq.set_target("cuqml")
        ok &= _report(f"{value} for an int: premise, cudaq.observe fails on it",
                      "std::bad_cast" in said, said[:60])
        needles = (*fixed(flips_past, 0, "int"), f"and {value} is past what CUDA-Q's int "
                   f"holds, a signed 64-bit integer", "std::bad_cast")
        for name, call in (
                ("observe_batch", lambda value=value: cuqml.observe_batch(
                    flips_past, H2, value, theta.cuda())),
                ("get_state_batch", lambda value=value: cuqml.get_state_batch(
                    flips_past, value, theta.cuda())),
                ("sample_batch", lambda value=value: cuqml.sample_batch(
                    flips_past, value, theta.cuda(), shots_count=10))):
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                try:
                    kind, words = raised(call)
                finally:
                    cudaq.set_target("cuqml")
                ok &= _report(f"refused: {value} for an int, {name}, {target}",
                              kind == "RuntimeError"
                              and all(needle in words for needle in needles),
                              f"{kind}: {words[:70]}")
    for value in (2 ** 63 - 1, -2 ** 63):
        ok &= answered(f"{value} for an int, an end of the range", flips_past,
                       lambda t, value=value: (value, t))
    ok &= as_cudaq("a list[int]'s element past 64 bits", wired_by,
                   lambda t: ([0, 2 ** 63], t), ("std::bad_cast",))

    # Fixed values beside a captured one that leave the kernel no gate: both named.
    cudaq.set_target("qpp-cpu")
    try:
        none = _says(lambda: cudaq.observe(none_by_captured, H2, row, 1))
    finally:
        cudaq.set_target("cuqml")
    ok &= _report("no gate at a captured value: premise, cudaq.observe answers it",
                  none == "was accepted", none[:70])
    ok &= named("a captured value that leaves the kernel no gate, beside a fixed int",
                ("'none_by_captured' applies no gate at the values of its fixed arguments",
                 "argument 1 = 1", "and of what it captured from Python, 0",
                 "one gate or more"),
                lambda: cuqml.observe_batch(none_by_captured, H2, theta.cuda(), 1),
                ("cuqml", "cuqml-tensornet"))
    # A kernel it calls is captured too, and is named as a kernel, by its name.
    cudaq.set_target("qpp-cpu")
    try:
        called = _says(lambda: cudaq.observe(calls_turned_by, H2, 0, row))
    finally:
        cudaq.set_target("cuqml")
    ok &= _report("no gate at a fixed int, beside a captured kernel: premise, cudaq.observe "
                  "answers it", called == "was accepted", called[:70])
    ok &= named("a fixed int that leaves the kernel no gate, beside a captured kernel",
                ("'calls_turned_by' applies no gate at the values of its fixed arguments",
                 "argument 0 = 0", "and of what it captured from Python, kernel 'turned_by'"),
                lambda: cuqml.observe_batch(calls_turned_by, H2, 0, theta.cuda()),
                ("cuqml", "cuqml-tensornet"), absent=("DecoratorCapture", "at 0x"))

    # Beside a fixed argument, no list[float] or float argument a tensor: cudaq.observe
    # answers it, and a batched call, which a tensor gives its device and dtype, refuses it.
    cudaq.set_target("qpp-cpu")
    try:
        plain = _says(lambda: cudaq.observe(deep_by, H2, 1, row))
    finally:
        cudaq.set_target("cuqml")
    ok &= _report("no tensor beside a fixed int: premise, cudaq.observe answers it",
                  plain == "was accepted", plain[:70])
    ok &= named("no list[float] or float argument a tensor, beside a fixed int",
                ("none of the list[float] and float arguments of kernel 'deep_by' is a "
                 "torch.Tensor", "at least one must be"),
                lambda: cuqml.observe_batch(deep_by, H2, 1, row))
    return ok


def check_fixed_measurement_switch() -> bool:
    """A measurement switched by what is one value for every row, at a value that switches
    it off and at one that leaves it on: a fixed bool, a list[bool]'s element, a list[int]'s
    element compared, a complex's real part, a fixed int that bounds a loop of measurements,
    a list[int]'s element that does, the turn of a loop of 60 a fixed int picks; a captured
    bool, alone and beside a fixed int; a call of a kernel that measures, switched by a
    fixed bool, and a fixed bool handed to a called kernel's switch.

    Off, cudaq.get_state runs no measurement, and get_state_batch on cuqml is held to it on
    qpp-cpu and on nvidia, at fp32 and at fp64, at rows a collapse would move: the state the
    kernel leaves, nothing collapsed. On, it is held to cudaq.get_state on qpp-cpu at rows
    whose outcome is certain. At both: observe_batch as cudaq.observe -- refused in its words
    where the kernel's own measurement is written; where a called kernel's runs, refused by
    name as every expectation of such a kernel is, and answered where none runs --;
    sample_batch every shot cudaq.sample's key, at the certain rows; and get_state_batch on
    cuqml-tensornet refused by name where the kernel is read as one that measures, as it is
    with an argument that requires grad, in words true of what switches it: a fixed argument,
    a captured value, or both. And a TorchLayer's: its state, a list[bool]'s element
    switching the measurement off, where no gradient is taken and where its weights' is; its
    observables, a fixed bool handed to a called kernel's switch, off and on."""
    pi = torch.pi
    certain = torch.tensor([[0.0, 0.0], [pi, 0.0], [0.0, pi], [pi, pi]], dtype=torch.float64)
    loose = _thetas().double()
    op = _observable(2)
    fixed_, captured_ = "a fixed argument", "a captured value"
    written = "as it is written: a branch that {} switches off is read with the rest"
    called = "calls '{}', which measures"
    ok = True

    def states(kernel, args, rows, target, option=None):
        if option:
            cudaq.set_target(target, option=option)
        else:
            cudaq.set_target(target)
        try:
            return torch.from_numpy(np.stack([np.array(cudaq.get_state(kernel, *args(row)),
                                                       dtype=complex)
                                              for row in rows.tolist()]))
        finally:
            cudaq.set_target("cuqml")

    def batched(kernel, args, rows, option=None):
        if option:
            cudaq.set_target("cuqml", option=option)
        try:
            psi = cuqml.get_state_batch(kernel, *args(rows.to(
                torch.float64 if option else torch.float32).cuda()))
            return psi.detach().to(torch.complex128).cpu()
        finally:
            cudaq.set_target("cuqml")

    try:
        for how, kernel, args, off, on, rebind, why in (
                ("a fixed bool", measures_if, lambda v: lambda t: (v, t), False, True, None,
                 written.format(fixed_)),
                ("a list[bool]'s element", measures_if_listed, lambda v: lambda t: (v, t),
                 [False], [True], None, written.format(fixed_)),
                ("a list[int]'s element compared", measures_if_indexed,
                 lambda v: lambda t: (v, t), [0], [2], None, written.format(fixed_)),
                ("a complex's real part", measures_if_real, lambda v: lambda t: (v, t),
                 -1.0 + 0j, 1.0 + 0j, None, written.format(fixed_)),
                ("a fixed int bounding a loop of measurements", measures_by_count,
                 lambda v: lambda t: (v, t), 0, 2, None, written.format(fixed_)),
                ("a list[int]'s element bounding a loop of measurements",
                 measures_by_element, lambda v: lambda t: (v, t), [0], [2], None,
                 written.format(fixed_)),
                ("a fixed int picking a turn of a loop of 60", measures_at_turn,
                 lambda v: lambda t: (v, t), 100, 5, None, written.format(fixed_)),
                ("a captured bool", measures_if_captured, lambda v: lambda t: (t,), False,
                 True, "MEASURES", written.format(captured_)),
                ("a captured bool beside a fixed int", measures_if_captured_beside,
                 lambda v: lambda t: (2, t), False, True, "MEASURES",
                 written.format(f"{fixed_} or {captured_}")),
                ("a fixed bool switching a call of a kernel that measures", calls_measured_if,
                 lambda v: lambda t: (v, t), False, True, None,
                 called.format(measured_all.name)),
                ("a fixed bool handed to a called kernel's switch", hands_measure_switch,
                 lambda v: lambda t: (v, t), False, True, None,
                 called.format(measures_if_handed.name))):
            own = why.startswith("as it is written")  # its own, as CUDA-Q's check reads it
            for switch, value, rows in (("off", off, loose), ("on", on, certain)):
                if rebind:
                    _bind(**{rebind: value})
                at = args(value)
                label = f"{how}, {switch}"
                # The state: off, at rows a collapse would move, against both of CUDA-Q's
                # simulators at both precisions; on, at certain rows, against qpp-cpu.
                for option in (("fp32", "fp64") if switch == "off" else ("fp32",)):
                    refs = {"qpp-cpu": states(kernel, at, rows, "qpp-cpu")}
                    if switch == "off":
                        refs["nvidia"] = states(kernel, at, rows, "nvidia",
                                                "fp64" if option == "fp64" else None)
                    try:
                        psi = batched(kernel, at, rows, "fp64" if option == "fp64" else None)
                        apart = {t: (psi - ref).abs().max().item() for t, ref in refs.items()}
                        said = "; ".join(f"{t} {d:.1e}" for t, d in apart.items())
                        passed = max(apart.values()) < TOL
                    except Exception as e:  # noqa: BLE001
                        said, passed = " ".join(str(e).split())[:72], False
                    ok &= _report(f"{label}: get_state_batch, cuqml, {option}", passed,
                                  f"max |cuqml - cudaq.get_state| on {said}")
                # observe: CUDA-Q's answer or its refusal, beside the batched call's.
                cudaq.set_target("qpp-cpu")
                try:
                    refusal = _says(lambda: cudaq.observe(kernel, op,
                                                          *at(rows[0].tolist())))
                    want = (torch.tensor([cudaq.observe(kernel, op, *at(row)).expectation()
                                          for row in rows.tolist()], dtype=torch.float64)
                            if refusal == "was accepted" else None)
                    keys = [cudaq.sample(kernel, *at(row), shots_count=16).most_probable()
                            for row in certain.tolist()]
                finally:
                    cudaq.set_target("cuqml")
                measuring = own or switch == "on"
                for target in ("cuqml", "cuqml-tensornet"):
                    cudaq.set_target(target)
                    try:
                        if own:
                            got = _says(lambda: cuqml.observe_batch(kernel, op, *at(
                                rows.float().cuda())))
                            passed = refusal != "was accepted" and refusal in got
                            said = ("refused in cudaq.observe's words" if passed
                                    else got[:72])
                        elif switch == "on":
                            got = _says(lambda: cuqml.observe_batch(kernel, op, *at(
                                rows.float().cuda())))
                            passed = (want is not None and why in got
                                      and "without the measurement" in got)
                            said = ("refused by name, where cudaq.observe collapses call by "
                                    "call" if passed else got[:72])
                        else:
                            apart = (cuqml.observe_batch(kernel, op, *at(rows.float().cuda()))
                                     .double().cpu() - want).abs().max().item()
                            said = f"max |cuqml - cudaq.observe| = {apart:.1e}"
                            passed = apart < TOL
                    except Exception as e:  # noqa: BLE001
                        said, passed = " ".join(str(e).split())[:72], False
                    ok &= _report(f"{label}: observe_batch, {target}", passed, said)
                    out = cuqml.sample_batch(kernel, *at(certain.float().cuda()),
                                             shots_count=16)
                    same = out.most_probable() == keys and all(
                        bool((out[r] == int(keys[r], 2)).all()) for r in range(len(keys)))
                    ok &= _report(f"{label}: sample_batch, {target}", same,
                                  f"every shot is cudaq.sample's key ({keys})" if same
                                  else f"cudaq.sample {keys}, cuqml {out.most_probable()}")
                    cudaq.set_target("cuqml")
                # The tensor network holds no state to collapse: refused where the kernel is
                # read as one that measures, and answered, as cudaq.get_state is, where not.
                cudaq.set_target("cuqml-tensornet")
                try:
                    if measuring:
                        said = _says(lambda: cuqml.get_state_batch(kernel, *at(
                            rows.float().cuda())))
                        passed = all(needle in said for needle in (
                            "cuqml.get_state_batch", why, "holds no state to collapse"))
                    else:
                        psi = cuqml.get_state_batch(kernel, *at(rows.float().cuda()))
                        psi = psi.amplitudes([format(i, "02b")[::-1] for i in range(4)])
                        apart = (psi.detach().to(torch.complex128).cpu()
                                 - states(kernel, at, rows, "qpp-cpu")).abs().max().item()
                        said, passed = f"max |cuqml - cudaq.get_state| = {apart:.1e}", (
                            apart < TOL)
                except Exception as e:  # noqa: BLE001
                    said, passed = " ".join(str(e).split()), False
                finally:
                    cudaq.set_target("cuqml")
                ok &= _report(f"{label}: get_state_batch, cuqml-tensornet", passed, said[:72])
                if switch == "off":
                    # An argument that requires grad: refused where the state may be a
                    # projection, in the same words.
                    said = _says(lambda: cuqml.get_state_batch(kernel, *at(
                        rows.float().cuda().requires_grad_())))
                    passed = (all(needle in said for needle in (why, "random projection"))
                              if measuring else said == "was accepted")
                    ok &= _report(f"{label}: get_state_batch, an argument that requires grad",
                                  passed, said[:72])
        # A TorchLayer's state, its fixed list's element switching the measurement off: the
        # state cudaq.get_state returns at [inputs, weights], where no gradient is taken; and
        # refused by name where the weights' gradient is.
        layer = cuqml.TorchLayer(measures_if_listed, 1, init=lambda w: w.fill_(0.7),
                                 args=([False],)).cuda()
        inputs = loose[:, :1].float()
        want = states(measures_if_listed, lambda t: ([False], t),
                      torch.cat([inputs.double(), torch.full_like(inputs.double(), 0.7)], 1),
                      "qpp-cpu")
        try:
            with torch.no_grad():
                out = layer(inputs.cuda())
            apart = (torch.view_as_complex(out.reshape(len(inputs), 4, 2).double()).cpu()
                     - want).abs().max().item()
            said, passed = f"max |cuqml - cudaq.get_state| = {apart:.1e}", apart < TOL
        except Exception as e:  # noqa: BLE001
            said, passed = " ".join(str(e).split())[:72], False
        ok &= _report("a list[bool]'s element, off: TorchLayer's state, no gradient taken",
                      passed, said)
        said = _says(lambda: layer(inputs.cuda()))
        ok &= _report("a list[bool]'s element, off: TorchLayer's state, its weights' gradient",
                      all(needle in said for needle in (written.format(fixed_),
                                                        "random projection")), said[:72])
        # A TorchLayer's observables, its fixed bool handed to a called kernel's switch: off,
        # cudaq.observe's values at [inputs, weights]; on, refused by name, as observe_batch
        # refuses it.
        z0 = cudaq.spin.z(0)
        rows = torch.cat([inputs.double(), torch.full_like(inputs.double(), 0.7)], 1)
        for switch, flag in (("off", False), ("on", True)):
            # A kernel object of its own, so that the layer is the first call to ask whether
            # the measurement in the kernel it calls runs.
            layer = cuqml.TorchLayer(cudaq.kernel(hands_measure_switch.kernelFunction), 1, [z0],
                                     init=lambda w: w.fill_(0.7), args=(flag,)).cuda()
            if flag:
                said = _says(lambda: layer(inputs.cuda()))
                passed = all(needle in said for needle in (
                    "cuqml.TorchLayer", called.format(measures_if_handed.name)))
            else:
                cudaq.set_target("qpp-cpu")
                try:
                    want = torch.tensor([cudaq.observe(hands_measure_switch, z0, flag, row)
                                         .expectation() for row in rows.tolist()])
                finally:
                    cudaq.set_target("cuqml")
                apart = (layer(inputs.cuda()).detach().double().cpu()[:, 0]
                         - want).abs().max().item()
                said, passed = f"max |cuqml - cudaq.observe| = {apart:.1e}", apart < TOL
            ok &= _report(f"a fixed bool handed to a called kernel's switch, {switch}: "
                          f"TorchLayer's observables", passed, said[:72])
    finally:
        _bind(MEASURES=True)
        cudaq.set_target("cuqml")
    return ok


def check_fixed_noise() -> bool:
    """A noise model held is refused for a call with a fixed argument, as for one without."""
    theta = _thetas().cuda()
    model = cudaq.NoiseModel()   # kept to the end: CUDA-Q holds a pointer to it
    model.add_all_qubit_channel("ry", cudaq.DepolarizationChannel(0.02))
    ok = True
    try:
        for target in ("cuqml", "cuqml-tensornet"):
            cudaq.set_target(target)
            cudaq.set_noise(model)
            try:
                for label, call in (
                        ("a fixed argument", lambda: cuqml.observe_batch(deep_by, H2, 2, theta)),
                        ("none, the control", lambda: cuqml.observe_batch(one_list, H2, theta))):
                    said = _says(call)
                    ok &= _report(f"a noise model, {label}, {target}",
                                  said.startswith("cuqml.observe_batch: a noise model is "
                                                  "active"), said[:70])
            finally:
                cudaq.unset_noise()
    finally:
        cudaq.set_target("cuqml")
    return ok


def check_fixed_written() -> bool:
    """Fixed values in a kernel the engine reads through what it writes (``_ir.written``):
    one with a rotation at a number beside one at an argument's angle on a qubit, which
    CUDA-Q could sum into it, read against what CUDA-Q hands over -- at a fixed bool's
    branch, taken and not taken; on a qubit a fixed list's element picks; beside the rz
    NVQIR makes of an exp_pauli by a fixed word; at two float arguments behind a fixed
    bool, each read at its own column. Each switched and switched back, against
    CUDA-Q on both targets, and seen read so; and ``sample_batch`` of such a kernel, with
    and without ``explicit_measurements``, every shot ``cudaq.sample``'s key where the
    outcome is certain."""
    ir = cuqml._torch._ir
    real, reads = ir.written, [0]

    def counting(*args, **kwargs):
        reads[0] += 1
        return real(*args, **kwargs)

    ok = True
    try:
        ir.written = counting
        def floats(t):
            """A row's two angles, or a batch's two columns, as two float arguments."""
            return (t[:, 0], t[:, 1]) if isinstance(t, torch.Tensor) else (t[0], t[1])

        for kind, kernel, name, values, args in (
                ("a fixed bool's branch, read through what is written", held_by_flag, "flag",
                 (True, False, True), lambda v, t: (v, t)),
                ("a qubit a fixed list's element picks, read through what is written",
                 held_on_wires, "wires", ([0, 1], [1, 0], [0, 1]), lambda v, t: (v, t)),
                ("an exp_pauli by a fixed word, read through what is written", held_by_word,
                 "word", ("XZ", "ZZ", "XZ"), lambda v, t: (v, t)),
                ("floats behind a fixed bool, read through what is written",
                 held_beside_floats, "flag", (True, False, True),
                 lambda v, t: (v, *floats(t)))):
            reads[0] = 0
            ok &= _at_values(kind, kernel, [(f"{name} = {v!r}", lambda t, v=v, a=args: a(v, t))
                                            for v in values])
            ok &= _report(f"{kind}: read", reads[0] > 0,
                          f"{reads[0]} readings of what the kernel writes")
        pi = torch.pi
        certain = torch.tensor([[0.0, 0.0], [0.0, pi], [1.1, 0.0], [2.3, pi]])
        for flag in (True, False):
            cudaq.set_target("qpp-cpu")
            want = [cudaq.sample(held_and_measured, flag, row, shots_count=16).most_probable()
                    for row in certain.double().tolist()]
            for target in ("cuqml", "cuqml-tensornet"):
                cudaq.set_target(target)
                for explicit in (False, True):
                    reads[0] = 0
                    got = cuqml.sample_batch(held_and_measured, flag, certain.cuda(),
                                             shots_count=16, explicit_measurements=explicit)
                    same = got.most_probable() == want and all(
                        bool((got[r] == int(want[r], 2)).all()) for r in range(len(want)))
                    ok &= _report(f"sample_batch read through what is written, flag = {flag}, "
                                  f"{target}{', explicit' if explicit else ''}",
                                  same and reads[0] > 0,
                                  f"every shot is cudaq.sample's key ({want}); {reads[0]} "
                                  f"reading(s)" if same else
                                  f"cudaq.sample gives {want}, cuqml {got.most_probable()}")
    finally:
        ir.written = real
        cudaq.set_target("cuqml")
    return ok


#: What ``reads_past_captured`` captured: two values, and read as three.
PAST = [0.3, 0.7]


@cudaq.kernel
def reads_past(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])
    ry(theta[2], q[1])


@cudaq.kernel
def reads_past_layers(theta: list[float], layers: int):
    q = cudaq.qvector(2)
    for l in range(layers):
        ry(theta[2 * l], q[0])
        ry(theta[2 * l + 1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def reads_past_long(theta: list[float]):
    q = cudaq.qvector(2)
    for i in range(60):
        ry(theta[2 * i], q[0])
        ry(theta[2 * i + 1], q[1])
        x.ctrl(q[0], q[1])


@cudaq.kernel
def reads_past_flags(theta: list[float], flags: list[bool]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])
    if flags[2]:
        x(q[1])


@cudaq.kernel
def reads_past_captured(theta: list[float]):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[1], q[1])
    x.ctrl(q[0], q[1])
    ry(PAST[2], q[1])


@cudaq.kernel
def reads_before(theta: list[float], k: int):
    q = cudaq.qvector(2)
    ry(theta[0], q[0])
    ry(theta[k], q[1])
    x.ctrl(q[0], q[1])


def check_reads_past_a_list() -> bool:
    """A kernel that reads a list outside the length the call hands it is refused by name, by
    every call -- observe_batch, get_state_batch, sample_batch, a TorchLayer's forward, and
    observe_batch on a batch of one -- on both targets at both precisions, however the index
    is written -- a number, the count of a loop unrolled, the count of a loop of 60 CUDA-Q
    leaves whole, bounded by its passes -- and whichever list it is: a list[float] argument, a
    fixed list[bool], a list captured from Python; past the list's end, or before its start at
    a fixed int of -1; in words that name the element, the list and its length, and a remedy
    for the side it reads on. Handed a list as long as it reads, or an index inside it, the
    same kernel is answered as CUDA-Q answers it: observe_batch, on a batch and on one row, as
    cudaq.observe; get_state_batch's amplitudes as cudaq.get_state's; and sample_batch, at
    rows of whole and half turns, whose outcome is certain, with cudaq.sample's key at every
    shot.

    CUDA-Q does not check the index and reads on outside the list, so what it hands the
    simulator there is whatever lies in memory -- measured, from one call to the next, an
    angle near nothing, NaN, or another angle -- and no value of CUDA-Q's is a reference for
    such a call. What is held to CUDA-Q is the premise, that cudaq.observe on qpp-cpu takes
    the call without a word (should it ever refuse one, that refusal is the one to make), and
    the answers where the kernel reads inside the list."""
    def raised(call):
        try:
            call()
        except Exception as e:  # noqa: BLE001
            return type(e).__name__, " ".join(str(e).split())
        return None, "was accepted"

    def amplitudes(psi) -> torch.Tensor:
        """A state as get_state_batch returns it, on either target, in cudaq.get_state's
        order: cuqml-tensornet's by basis state, qubit 0 first."""
        if not isinstance(psi, torch.Tensor):
            psi = psi.amplitudes([format(i, "02b")[::-1] for i in range(4)])
        return psi.detach().to(torch.complex128).cpu()

    # Each: theta's width as handed and as long as the kernel reads; its fixed arguments as
    # handed and inside; and what the refusal says: the element, the list and its length, the
    # side it reads on, and the remedy. PAST is two values as handed, three as long.
    end, start = "CUDA-Q does not check the index: it reads past the list's end", (
        "CUDA-Q does not check the index: it reads before the list's start")
    hand, capture, index = ("Hand it a list as long as it reads",
                            "Capture a list as long as it reads",
                            "Read at an index of 0 or more")
    cases = (("a number", reads_past, (2, 3), ((), ()),
              ("element 2 of argument 0, a list this call hands 2 values", end, hand)),
             ("a loop by a fixed int", reads_past_layers, (3, 4), ((2,), (2,)),
              ("element 3 of argument 0, a list this call hands 3 values", end, hand)),
             ("a loop of 60 left whole, at twice its count plus one", reads_past_long,
              (119, 120), ((), ()),
              ("element 119 of argument 0, a list this call hands 119 values", end, hand)),
             ("a fixed list[bool]", reads_past_flags, (2, 2),
              (([False, True],), ([False, True, True],)),
              ("element 2 of argument 1, a list this call hands 2 values", end, hand)),
             ("a list captured from Python", reads_past_captured, (2, 2), ((), ()),
              ("element 2 of a list it captured from Python, which holds 2 values at this "
               "call", end, capture)),
             ("before the start, a fixed int of -1", reads_before, (2, 2), ((-1,), (1,)),
              ("element -1 of argument 0, a list this call hands 2 values", start, index)))
    g = torch.Generator().manual_seed(23)
    ok = True
    try:
        for label, kernel, (width, wide), (fixed, whole), (named, *said_words) in cases:
            rows = torch.rand(ROWS, wide, generator=g, dtype=torch.float64) * 3
            certain = torch.randint(0, 2, (ROWS, wide), generator=g).double() * torch.pi
            cudaq.set_target("qpp-cpu")
            said = _says(lambda: cudaq.observe(kernel, H2, rows[0, :width].tolist(), *fixed))
            ok &= _report(f"outside the list, {label}: premise, cudaq.observe takes it",
                          said == "was accepted", said[:60])
            # Inside the list PAST is three values, the third a half turn, so that the shots
            # of a row of whole and half turns are certain as well.
            _bind(PAST=[0.3, 0.7, torch.pi])
            try:
                want = _reference(kernel, H2, [[row, *whole] for row in rows.tolist()])
                cudaq.set_target("qpp-cpu")
                states = torch.from_numpy(np.stack([np.array(cudaq.get_state(
                    kernel, row, *whole), dtype=complex) for row in rows.tolist()]))
                keys = [int(cudaq.sample(kernel, row, *whole, shots_count=16).most_probable(),
                            2) for row in certain.tolist()]
            finally:
                _bind(PAST=[0.3, 0.7])
                cudaq.set_target("cuqml")
            needles = (f"kernel '{kernel.name}' reads {named}", *said_words)
            for target in ("cuqml", "cuqml-tensornet"):
                for option, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
                    cudaq.set_target(target, option=option)
                    full = rows.to(dtype).cuda()
                    short = full[:, :width]
                    layer = cuqml.TorchLayer(kernel, 1, [H2], args=fixed).cuda().to(dtype)
                    calls = [lambda: cuqml.observe_batch(kernel, H2, short, *fixed),
                             lambda: cuqml.get_state_batch(kernel, short, *fixed),
                             lambda: cuqml.sample_batch(kernel, short, *fixed, shots_count=8),
                             lambda: layer(short[:, :width - 1]),
                             lambda: cuqml.observe_batch(kernel, H2, short[0], *fixed)]
                    # Twice each: a refused build keeps nothing, so each call builds anew.
                    wrong = [(kind, words) for kind, words in map(raised, calls * 2)
                             if kind != "IndexError" or not all(n in words for n in needles)]
                    ok &= _report(f"refused: outside the list, {label}, {target} {option}",
                                  not wrong, "{}: {}".format(*wrong[0])[:70] if wrong else
                                  f"IndexError by each of the {len(calls)} calls, twice")
                    _bind(PAST=[0.3, 0.7, torch.pi])
                    try:
                        value = cuqml.observe_batch(kernel, H2, full, *whole).double().cpu()
                        one = cuqml.observe_batch(kernel, H2, full[0], *whole).double().cpu()
                        psi = amplitudes(cuqml.get_state_batch(kernel, full, *whole))
                        shots = cuqml.sample_batch(kernel, certain.to(dtype).cuda(), *whole,
                                                   shots_count=16).cpu()
                    finally:
                        _bind(PAST=[0.3, 0.7])
                    apart = [(value - want).abs().max().item(), (one - want[0]).abs().item(),
                             (psi - states).abs().max().item()]
                    keyed = all(bool((shots[r] == keys[r]).all()) for r in range(ROWS))
                    ok &= _report(
                        f"inside the list, {label}, {target} {option}",
                        max(apart) < TOL and keyed,
                        "max |cuqml - cudaq| observe, one row, state "
                        + ", ".join(f"{a:.1e}" for a in apart)
                        + ("; every shot cudaq.sample's key" if keyed else
                           f"; cudaq.sample's keys {keys}, cuqml's shots by row "
                           f"{[sorted(set(shots[r].tolist())) for r in range(ROWS)]}"))
    finally:
        _bind(PAST=[0.3, 0.7])
        cudaq.set_target("cuqml")
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    cudaq.set_target("cuqml")
    checks = [check_values_and_shared_gradient, check_float_arguments, check_state,
              check_sample, check_refusals, check_boundary_refusals,
              check_captured_numbers, check_captured_lists, check_captured_kernels,
              check_captured_scopes, check_captured_in_arithmetic,
              check_captured_sampled_and_layered, check_captured_refusals,
              check_captured_at_fp64_and_one_row, check_captured_shifted_and_held,
              check_captured_store, check_fixed_numbers, check_fixed_lists,
              check_fixed_words, check_fixed_other_kinds, check_fixed_positions,
              check_fixed_beside_captured, check_fixed_sampled_and_layered,
              check_fixed_called, check_fixed_held_and_shifted, check_fixed_store,
              check_fixed_refusals, check_fixed_measurement_switch, check_fixed_noise,
              check_fixed_written, check_reads_past_a_list]
    failures = 0
    for check in checks:
        try:
            failures += not check()
        except Exception as e:  # noqa: BLE001
            failures += 1
            _report(f"{check.__name__}: raised", False, " ".join(str(e).split())[:110])
    print("\nALL PASS" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
