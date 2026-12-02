#!/usr/bin/env python3
"""Time the forward pass, reporting the spread rather than a single number.

Run-to-run variance on a thermally-limited GPU reaches 2x for the same work, so one
timing cannot tell a regression from noise. Every figure here is a median over repeated
trials with the spread beside it; a change is only real if it moves the median by more
than the spread.

    python verify/measure.py
"""

from __future__ import annotations

import statistics
import time

import torch

from cuqml.core.circuit import Circuit

TRIALS = 5
ITERS = 10


def hea(n: int, reps: int) -> Circuit:
    """A hardware-efficient ansatz: the shape a variational QML model takes."""
    c = Circuit(n)
    for _ in range(reps):
        for q in range(n):
            c.ry(q)
            c.rz(q)
        for q in range(n - 1):
            c.cnot(q, q + 1)
    return c


def qaoa(n: int, p: int = 2) -> Circuit:
    """A QAOA circuit: ring cost layers and an RX mixer."""
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(p):
        for q in range(n):
            c.cnot(q, (q + 1) % n)
            c.rz((q + 1) % n)
            c.cnot(q, (q + 1) % n)
        for q in range(n):
            c.rx(q)
    return c


CASES = [
    ("HEA", hea, 16, 4, 32),
    ("HEA", hea, 20, 4, 1),
    ("HEA", hea, 20, 4, 32),
    ("HEA", hea, 22, 4, 1),
    ("QAOA", qaoa, 20, 2, 1),
    ("QAOA", qaoa, 22, 2, 1),
]


def measure(compiled, params, batch) -> list[float]:
    runs = []
    for _ in range(TRIALS):
        for _ in range(3):
            compiled.forward(params, batch, dtype=torch.float32)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(ITERS):
            compiled.forward(params, batch, dtype=torch.float32)
        torch.cuda.synchronize()
        runs.append((time.perf_counter() - t) / ITERS * 1e3)
    return sorted(runs)


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    print(f"{torch.cuda.get_device_name(0)}  |  median of {TRIALS} trials x "
          f"{ITERS} iterations\n")
    print(f"{'circuit':22} {'ops':>4} {'params':>7} {'median ms':>10} "
          f"{'min':>8} {'max':>8} {'spread':>7}")

    for name, build, n, reps, batch in CASES:
        compiled = build(n, reps).compile()
        params = torch.randn(batch, compiled.num_params, device="cuda",
                             dtype=torch.float32)
        runs = measure(compiled, params, batch)
        print(f"{name} n={n} reps={reps} b={batch:<3} {len(compiled.kernel_ops):4d} "
              f"{compiled.num_params:7d} {statistics.median(runs):10.2f} "
              f"{runs[0]:8.2f} {runs[-1]:8.2f} {runs[-1] / runs[0]:6.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
