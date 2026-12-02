#!/usr/bin/env python3
"""Prove the cuqml target really runs the kernels it claims.

A target that silently runs the wrong kernels produces correct results with a wrong
attribution, which is invisible in output and fatal to any performance claim. So kernel
selection is *counted*, not assumed — including calls made through names bound at import
time, which a naive tally cannot see.

Two things are counted. That ``cute_*`` kernels ran at all, and that nothing reached a
name in ``cuqml.core.kernels`` *without* one: those are dispatchers, so a call that
returns without touching a kernel is a path that computed something else. Counting them
as unaccelerated calls outright would be wrong now — there are no stubs left to be
unaccelerated — but a dispatcher that dispatches to nothing is exactly the failure this
file exists to catch.

    python verify/verify_backend_selection.py

Exits non-zero if any target dispatched to the wrong backend, to neither, or through a
dispatcher that reached no kernel.
"""

from __future__ import annotations

import collections
import importlib

import cudaq

# (target, option, expected kernel prefix). The option is named explicitly rather than
# left to the yml's default, so this check fails if the matrix stops resolving fp32 to
# the state-vector plugin.
CASES = [
    ("cuqml", "fp32", "cute_"),
]


def install_tally() -> tuple[collections.Counter, collections.Counter]:
    """Count backend kernel calls and fallback-stub calls.

    Three places, because a kernel can be reached through any of them. The compiler
    namespace matters most: it binds ``cute_*`` into itself at import time, so patching
    only the backend module misses every call the compiler actually makes.
    """
    backend_calls: collections.Counter = collections.Counter()
    bypass_calls: collections.Counter = collections.Counter()

    def wrap(holder, name, sink):
        fn = getattr(holder, name, None)
        if not callable(fn) or getattr(fn, "_tallied", False):
            return

        def wrapper(*a, **k):
            sink[name] += 1
            return fn(*a, **k)

        wrapper._tallied = True
        setattr(holder, name, wrapper)

    def wrap_dispatcher(holder, name):
        """Count a dispatcher only if it returned without reaching a kernel."""
        fn = getattr(holder, name, None)
        if not callable(fn) or getattr(fn, "_tallied", False):
            return

        def wrapper(*a, **k):
            before = sum(backend_calls.values())
            out = fn(*a, **k)
            if sum(backend_calls.values()) == before:
                bypass_calls[f"{holder.__name__}.{name}"] += 1
            return out

        wrapper._tallied = True
        setattr(holder, name, wrapper)

    # 1. the backend kernel module itself
    m = importlib.import_module("cuqml.cute.ops")
    for name in dir(m):
        # `cute_available` is an availability probe, not a kernel; counting it
        # would inflate the tally that is supposed to prove kernels ran.
        if name.startswith("cute_") and name not in ("cute_available",):
            wrap(m, name, backend_calls)

    # 2. the compiler's own bindings, made at import time
    for holder in ("cuqml.core.compiler", "cuqml.core.autograd"):
        mod = importlib.import_module(holder)
        for name in dir(mod):
            if name.startswith("cute_"):
                wrap(mod, name, backend_calls)

    # 3. the dispatch layer, whose names several call sites import inside the
    #    function body and so resolve at call time
    import pkgutil

    import cuqml.core.kernels as K
    for mod_info in pkgutil.iter_modules(K.__path__):
        try:
            m = importlib.import_module(f"cuqml.core.kernels.{mod_info.name}")
        except Exception:  # noqa: BLE001
            continue
        for name in dir(m):
            if name.startswith(("apply_", "fused_", "expectation_")):
                wrap_dispatcher(m, name)

    return backend_calls, bypass_calls


@cudaq.kernel
def workload(n: int, reps: int):
    """Enough gates and variety that a single-op accident cannot pass this."""
    q = cudaq.qvector(n)
    for i in range(n):
        h(q[i])
    for _ in range(reps):
        for i in range(n):
            ry(0.3, q[i])
            rz(0.7, q[i])
        for i in range(n - 1):
            x.ctrl(q[i], q[i + 1])
    mz(q)


def main() -> int:
    backend_calls, bypass_calls = install_tally()
    failures = 0

    for target, option, expected_prefix in CASES:
        backend_calls.clear()
        bypass_calls.clear()

        cudaq.set_target(target, option=option)
        counts = cudaq.sample(workload, 14, 3, shots_count=200)

        wanted = sum(v for k, v in backend_calls.items()
                     if k.startswith(expected_prefix))
        bypassed = sum(bypass_calls.values())

        ok = wanted > 0 and bypassed == 0
        failures += not ok

        print(f"{target} (option={option}) -> {cudaq.get_target().simulator}")
        print(f"  {expected_prefix}* kernel calls : {wanted}")
        print(f"  dispatchers reaching no kernel: {bypassed}")
        print(f"  sampled {len(counts)} distinct bitstrings over 200 shots")
        if wanted:
            top = ", ".join(f"{k}={v}" for k, v in
                            sorted(backend_calls.items(), key=lambda kv: -kv[1])[:4])
            print(f"  busiest kernels    : {top}")
        print(f"  VERDICT: {'PASS' if ok else 'FAIL'}\n")

    print("ALL PASS" if not failures else f"{failures} TARGET(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
