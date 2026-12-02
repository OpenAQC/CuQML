#!/usr/bin/env python3
"""Does the CuTe backend actually build and run here?

The kernels are JIT-compiled from ``cuqml/cute/csrc/*.cu`` at first use, so
``cute_available()`` returning True only means the toolchain *looks* present; the build
can still fail minutes later inside whatever touched it first. This forces the build up
front and runs one kernel, so a broken toolchain fails fast and says so.

``ops.py`` discovers the whole toolchain itself — a CUDA root that actually contains
``nvcc``, the CCCL headers ``cuda_fp16.h`` needs, a ``libcudart.so`` symlink for the
linker, ``-std=c++20`` because torch 2.12's headers require it, and a job count derived
from the host's memory rather than its core count, since an OOM-killed nvcc surfaces only
as ``Killed``. So this check needs no environment variables set, and running it from a
shell with none is the point.
"""
from __future__ import annotations

import time

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("This check needs a CUDA GPU.")
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU SM {major}.{minor} | torch {torch.__version__}")

    from cuqml.cute.ops import cute_available
    print(f"cute_available() : {cute_available()}   <- probe only; the build is the real test")

    print("\nforcing the JIT build (first run compiles; later runs load from cache)...")
    t0 = time.time()
    try:
        from cuqml.cute.ops import _get_ext
        ext = _get_ext()
    except Exception as e:                                            # noqa: BLE001
        print(f"  BUILD FAILED: {type(e).__name__}: {str(e)[:400]}")
        raise SystemExit(1)
    print(f"  extension loaded in {time.time() - t0:.0f}s ({ext is not None})")

    print("\nrunning one CuTe kernel:")
    from cuqml.cute.ops import cute_expectation_z
    n = 8
    real = torch.zeros(1, 1 << n, device="cuda")
    imag = torch.zeros(1, 1 << n, device="cuda")
    real[:, 0] = 1.0                       # |0...0>, so <Z_0> must be exactly +1
    got = float(cute_expectation_z(real, imag, 0, n).item())
    torch.cuda.synchronize()
    print(f"  cute_expectation_z on |0..0> = {got:.6f} (expected 1.0)")

    ok = abs(got - 1.0) < 1e-6
    print("\nVERDICT:", "CuTe is usable here." if ok else
          "CuTe built but returned a wrong value — investigate before benchmarking.")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
