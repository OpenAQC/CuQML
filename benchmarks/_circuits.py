"""Circuit families, generated per size.

``@cudaq.kernel`` recovers its own source with ``inspect``, so a kernel cannot be built by
closure — it has to exist as text somewhere the interpreter can read back. Generating that
text and registering it with ``linecache`` is what lets one definition serve every size in
a sweep, without writing a file per cell.

Every kernel here takes exactly one ``list[float]``, which is the signature
``cuqml.observe_batch`` and ``cudaq.observe`` both accept.
"""
from __future__ import annotations

import linecache
import random

import cudaq

_CACHE: dict[tuple, object] = {}


def _kernel(name: str, source: str):
    """Compile generated source into a CUDA-Q kernel."""
    key = f"<cuqml-bench:{name}>"
    linecache.cache[key] = (len(source), None, source.splitlines(True), key)
    namespace = {"cudaq": cudaq}
    exec(compile(source, key, "exec"), namespace)
    return cudaq.kernel(namespace[name])


def hea(n: int, reps: int):
    """A hardware-efficient ansatz: the shape a variational QML model takes, and the
    one a VQE is optimised over on hardware.

    ``reps`` layers of RY/RZ on every wire, each followed by a CNOT chain, so the
    parameter count is ``2 * n * reps`` — the same as ``qaoa(n, reps)``, which is what
    lets a sweep run both against one baseline without the parameter count separating
    them.
    """
    key = ("hea", n, reps)
    if key not in _CACHE:
        name = f"hea_{n}_{reps}"
        body = [f"def {name}(theta: list[float]):", f"    q = cudaq.qvector({n})"]
        i = 0
        for _ in range(reps):
            for w in range(n):
                body.append(f"    ry(theta[{i}], q[{w}])"); i += 1
                body.append(f"    rz(theta[{i}], q[{w}])"); i += 1
            for w in range(n - 1):
                body.append(f"    x.ctrl(q[{w}], q[{w + 1}])")
        _CACHE[key] = (_kernel(name, "\n".join(body) + "\n"), i)
    return _CACHE[key]


def qaoa(n: int, p: int):
    """A QAOA circuit: ring cost layers and an RX mixer, ``(n + n) * p`` parameters."""
    key = ("qaoa", n, p)
    if key not in _CACHE:
        name = f"qaoa_{n}_{p}"
        body = [f"def {name}(theta: list[float]):", f"    q = cudaq.qvector({n})"]
        body += [f"    h(q[{w}])" for w in range(n)]
        i = 0
        for _ in range(p):
            for w in range(n):
                nxt = (w + 1) % n
                body.append(f"    x.ctrl(q[{w}], q[{nxt}])")
                body.append(f"    rz(theta[{i}], q[{nxt}])"); i += 1
                body.append(f"    x.ctrl(q[{w}], q[{nxt}])")
            for w in range(n):
                body.append(f"    rx(theta[{i}], q[{w}])"); i += 1
        _CACHE[key] = (_kernel(name, "\n".join(body) + "\n"), i)
    return _CACHE[key]


def feature_map(n: int, reps: int):
    """An angle-encoding feature map: the state a quantum kernel compares.

    One RY per wire carries the sample's features, a CNOT ring entangles them, and an RZ
    layer makes the encoding non-trivial under that entanglement — the usual
    ``ZZFeatureMap`` shape, written with the gates cuqml and CUDA-Q both run natively. The
    parameter count is ``2 * n * reps``, and every parameter is data rather than a weight,
    which is what makes the batch axis here a batch of *samples*.
    """
    key = ("feature_map", n, reps)
    if key not in _CACHE:
        name = f"feature_map_{n}_{reps}"
        body = [f"def {name}(x: list[float]):", f"    q = cudaq.qvector({n})"]
        body += [f"    h(q[{w}])" for w in range(n)]
        i = 0
        for _ in range(reps):
            for w in range(n):
                body.append(f"    ry(x[{i}], q[{w}])"); i += 1
            for w in range(n):
                body.append(f"    x.ctrl(q[{w}], q[{(w + 1) % n}])")
            for w in range(n):
                body.append(f"    rz(x[{i}], q[{w}])"); i += 1
        _CACHE[key] = (_kernel(name, "\n".join(body) + "\n"), i)
    return _CACHE[key]


def hybrid(n: int, reps: int):
    """An encoding layer of inputs, then ``reps`` entangled layers of weights.

    The shape a hybrid model takes, and the one contract a quantum torch layer imposes:
    ``theta`` is ``[inputs..., weights...]``, with ``n`` inputs and ``reps * n`` weights.
    Returns the kernel, the input width, and the weight shape as ``(reps, n)`` — flattened
    row-major, that is the order the kernel indexes them in.
    """
    key = ("hybrid", n, reps)
    if key not in _CACHE:
        name = f"hybrid_{n}_{reps}"
        body = [f"def {name}(theta: list[float]):", f"    q = cudaq.qvector({n})"]
        body += [f"    ry(theta[{w}], q[{w}])" for w in range(n)]
        i = n
        for _ in range(reps):
            body += [f"    x.ctrl(q[{w}], q[{w + 1}])" for w in range(n - 1)]
            for w in range(n):
                body.append(f"    ry(theta[{i}], q[{w}])"); i += 1
        _CACHE[key] = (_kernel(name, "\n".join(body) + "\n"), n, (reps, n))
    return _CACHE[key]


def ising(n: int):
    """A transverse-field Ising Hamiltonian on a ring — the usual QAOA/VQE objective."""
    terms = [cudaq.spin.z(w) * cudaq.spin.z((w + 1) % n) for w in range(n)]
    terms += [0.5 * cudaq.spin.x(w) for w in range(n)]
    return sum(terms[1:], terms[0])


def mixed(n: int, k: int = 4, seed: int = 7):
    """A random ``k``-local Pauli Hamiltonian — the shape a VQE objective has.

    ``ising`` is Z strings and single X: every term diagonal or weight one. Here each term
    draws its own support and its own bases, so almost every one is a mixed string of
    weight ``k``. It carries ``2 * n`` terms, the same count as ``ising``, so the two
    differ in shape rather than in size, and it is seeded so a number can be reproduced.
    """
    rng = random.Random(seed)
    basis = {"X": cudaq.spin.x, "Y": cudaq.spin.y, "Z": cudaq.spin.z}
    terms = []
    for _ in range(2 * n):
        term = rng.uniform(-1.0, 1.0)
        for w in rng.sample(range(n), min(k, n)):
            term = term * basis[rng.choice("XYZ")](w)
        terms.append(term)
    return sum(terms[1:], terms[0])


def probe(n: int):
    """``Z0 Z1 + 0.5 X(n/2)``: one term at a CNOT chain's start, and one whose light cone
    reaches back over half of it."""
    return cudaq.spin.z(0) * cudaq.spin.z(1) + 0.5 * cudaq.spin.x(n // 2)


def scale(h) -> float:
    """The sum of an observable's coefficient magnitudes, which its rounding scales with."""
    return sum(abs(term.evaluate_coefficient()) for term in cudaq.SpinOperator(h))
