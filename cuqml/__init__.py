"""cuqml — a CUDA-Q simulation backend optimised for QML and torch.

cuqml defines no circuit API. Circuits are ordinary CUDA-Q kernels; cuqml supplies
the simulator behind ``cudaq.set_target("cuqml")``, a batched adjoint gradient, and torch
interop. One import brings in everything it offers:

    import cuqml
    import cudaq, torch

    cudaq.set_target("cuqml")

    @cudaq.kernel                                 # the circuit is CUDA-Q's, always
    def ansatz(theta: list[float]): ...

    params = torch.randn(64, n, device="cuda", requires_grad=True)

    # expectation values -> a scalar loss
    cuqml.observe_batch(ansatz, hamiltonian, params).sum().backward()

    # or the state itself -> a classical layer
    psi = cuqml.get_state_batch(ansatz, params)      # (64, 2**n) complex, differentiable
    classical_net(torch.view_as_real(psi).flatten(1)).sum().backward()

    # or measurement outcomes, one state per row
    out = cuqml.sample_batch(ansatz, params)         # (64, 1000) int64 bitstrings

    # or the kernel as a layer, with weights of its own
    model = torch.nn.Sequential(torch.nn.Linear(8, 4),
                                cuqml.TorchLayer(ansatz, 4, [cudaq.spin.z(0)]),
                                torch.nn.Linear(1, 1))

All three are batched over data samples and cost one adjoint sweep for the whole batch.
``sample``, ``run`` and CUDA-Q's own optimisers come from CUDA-Q, on the cuqml target.

The first import builds the two targets, ``cuqml`` and ``cuqml-tensornet``, in a few
seconds, or about half a minute the first time where CUDA-Q came from pip and its headers
are fetched, and installs them into the CUDA-Q this Python imports, where cudaq.set_target
finds them; it builds them again whenever CUDA-Q or cuqml changes, and says so on stderr
each time. Where CUDA-Q's tree is root-owned it installs with password-free sudo, never
asking for a password; where CUDA-Q came from pip, it fetches CUDA-Q's NVQIR headers once,
which needs network access. Every other import only checks that the targets are current.
cuqml/cute/nvqir.py does this.

Import cuqml before cudaq. CUDA-Q reads its targets once, when cudaq is imported, so where
a build was needed and cudaq came first, the import installs the targets and then raises
an ImportError, as does every later import of cuqml in that process: it cannot use them.
And CUDA-Q embeds LLVM and so does triton, which torch loads lazily, with torch._dynamo:
constructing an optimiser is enough to ask for it. Importing cuqml first loads it while
that is still safe. In the other order that import is refused, with an ImportError saying
so, where it would abort the process. Nothing else about the order matters, and there is
no environment to configure.
"""

import sys

__all__ = ["observe_batch", "get_state_batch", "sample_batch", "TorchLayer"]


class _Refusal:
    """On ``sys.meta_path``: ``import torch._dynamo`` raises where it would abort.

    That it would is a property of the torch, triton and CUDA-Q installed, not of this
    package: verify/gradients.py measures it afresh, and fails if this outlives it.
    """

    @staticmethod
    def find_spec(name: str, path=None, target=None) -> None:
        # Safe after all where triton is loaded already, or is not there to load.
        if name != "torch._dynamo" or sys.modules.get("triton"):
            return None
        import importlib.util

        if importlib.util.find_spec("triton") is None:
            return None
        raise ImportError(
            "cuqml: torch._dynamo cannot be imported after cudaq. It loads triton, and "
            "triton's LLVM on top of CUDA-Q's aborts the process. torch asks for it "
            "lazily -- constructing an optimiser is enough -- so import cuqml before "
            "cudaq, in a new process: that loads it while it is still safe."
        )


def _prepare_torch() -> None:
    """Load torch's compiler stack while that is still safe; refuse it once it is not."""
    if "torch._dynamo" in sys.modules:
        return
    if "cudaq" in sys.modules:
        # Nothing is said until torch asks for it: CUDA-Q loads this package itself when
        # a kernel first runs on the target, and a pure CUDA-Q session never does ask.
        sys.meta_path.insert(0, _Refusal)
        return
    import torch._dynamo  # noqa: F401


_prepare_torch()

# The standard library alone: a build, where one is needed, runs in a child process.
from cuqml.cute import nvqir as _nvqir  # noqa: E402

_nvqir.ensure()


def __getattr__(name: str):
    # Deferred so that importing cuqml costs nothing beyond the above: the simulation
    # core loads on first use, and CUDA-Q loads the backend when the target is selected.
    if name in __all__:
        from cuqml import _torch

        return getattr(_torch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
