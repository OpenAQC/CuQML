"""CUDA kernel wrappers for cuqml: the state vector's CuTe kernels, and the tensor
network's pairwise contraction.

The state vector's use CUTLASS CuTe tensor abstractions, __sincosf intrinsics,
shared-memory trig caching, and warp-shuffle reductions for gradient accumulation.

Loading strategy (flash-attention pattern):
  1. Try importing the pre-built extension ``cuqml._C``
  2. Fall back to JIT compilation via ``torch.utils.cpp_extension.load()``
  3. If neither works, ``_CUTE_AVAILABLE`` stays False

CUTLASS headers are a build-time requirement and are NOT pip-installable as part
of this project (there is no ``[cute]`` extra and no ``setup.py`` that compiles
``csrc/cute_kernels.cu``).  Point the loader at a CUTLASS checkout::

    export CUTLASS_PATH=/path/to/cutlass   # must contain include/cute/tensor.hpp
    # ninja must also be on PATH for the JIT fallback

``_find_cutlass_include`` additionally auto-discovers a few conventional
locations (see below), so an existing checkout is usually picked up with no
configuration.  If no headers are found, ``_CUTE_AVAILABLE`` stays False — and
since CuTe is the only backend, every call site then raises naming the op rather
than degrading to something slower.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil

import torch

# ---------------------------------------------------------------------------
# Extension loading: pre-built -> JIT fallback
# ---------------------------------------------------------------------------

_ext = None
_CUTE_AVAILABLE = False


def _find_cutlass_include() -> str | None:
    """Locate a CUTLASS ``include/`` directory containing the CuTe headers.

    Searched in priority order: ``CUTLASS_PATH``, a checkout beside/inside the
    repo, the system prefixes, then any CUTLASS shipped inside an installed
    wheel (several GPU packages vendor one).  Only the CuTe headers are needed —
    cute_kernels.cu includes ``<cute/tensor.hpp>`` and nothing arch-specific —
    so any CUTLASS 3.x/4.x checkout works, including for sm_120.
    """
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    candidates = [
        os.environ.get("CUTLASS_PATH", ""),
        str(pathlib.Path(__file__).resolve().parents[2] / "cutlass"),
        # ``.cutlass`` beside or inside the repo is a common vendoring convention
        str(repo_root / ".cutlass"),
        str(repo_root.parent / ".cutlass"),
        "/usr/local/cutlass",
        os.path.expanduser("~/cutlass"),
        os.path.expanduser("~/.cutlass"),
    ]
    for base in candidates:
        if not base:
            continue
        inc = os.path.join(base, "include")
        if os.path.isfile(os.path.join(inc, "cute", "tensor.hpp")):
            return inc

    # A CUTLASS shipped inside an installed wheel. `nvidia-cutlass` puts the headers under
    # cutlass_library/source; several GPU packages vendor a plain include/ tree.
    for root in _site_roots():
        for pkg in ("cutlass_library/source", "nvidia_cutlass", "cutlass",
                    "flashinfer/data/cutlass"):
            inc = os.path.join(root, pkg, "include")
            if os.path.isfile(os.path.join(inc, "cute", "tensor.hpp")):
                return inc
    return None


def _site_roots() -> list[str]:
    """Directories that may hold an installed wheel's payload."""
    import site

    roots: list[str] = []
    try:
        roots.extend(site.getsitepackages())
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            roots.append(user_site)
    except Exception:  # noqa: BLE001 -- an embedded interpreter has neither
        pass
    return roots


def _find_cccl_include() -> str | None:
    """Locate the CCCL headers, which CUDA's own ``cuda_fp16.h`` includes.

    Required, not optional: without ``<nv/target>`` every translation unit here fails
    to compile. The pip CUDA layout ships these in a separate ``cuda-cccl`` wheel
    rather than beside ``cuda_fp16.h``, so nvcc cannot find them unaided.
    """
    for root in _site_roots():
        inc = os.path.join(root, "cuda", "cccl", "headers", "include")
        if os.path.isfile(os.path.join(inc, "nv", "target")):
            return inc
    return None


def _cccl_prefix_shim(cccl_inc: str) -> str:
    """An include root under which CCCL also answers to ``cccl/…``.

    On CUDA 13 CUTLASS includes ``<cccl/cuda/std/…>``, while the ``cuda-cccl`` wheel
    lays the same headers out with no such prefix. One symlink reconciles them without
    asking anyone to install a second copy.
    """
    shim = pathlib.Path.home() / ".cache" / "cuqml" / "include"
    shim.mkdir(parents=True, exist_ok=True)
    link = shim / "cccl"
    if not link.is_symlink():
        link.symlink_to(cccl_inc)
    return str(shim)


#: Resident memory one nvcc invocation needs for these sources. An OOM-killed nvcc
#: surfaces only as ``Killed`` with no diagnostic, so the job count comes from memory
#: rather than from core count.
_GB_PER_JOB = 4.0


def _build_jobs() -> int:
    """Concurrent compile jobs that fit in RAM, not just in cores."""
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError):
        return 2
    return max(1, min(os.cpu_count() or 1, int(mem_gb / _GB_PER_JOB)))


def _cuda_root() -> pathlib.Path | None:
    """A CUDA installation that actually contains ``nvcc``.

    torch's ``CUDA_HOME`` is preferred, then the pip CUDA wheels. Images routinely
    point ``CUDA_HOME`` at a runtime-only tree with no compiler in it, which fails the
    build with a bare "nvcc: not found" from inside ninja.
    """
    candidates = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    from torch.utils.cpp_extension import CUDA_HOME

    candidates.insert(0, CUDA_HOME)
    for site_root in _site_roots():
        candidates.extend(str(p) for p in sorted(pathlib.Path(site_root, "nvidia").glob("cu*")))
    for base in filter(None, candidates):
        if (pathlib.Path(base) / "bin" / "nvcc").is_file():
            return pathlib.Path(base)
    return None


def _cudart_link_dir(cuda_root: pathlib.Path) -> str | None:
    """A directory holding an unversioned ``libcudart.so``, or None if one exists.

    ``ld`` resolves ``-lcudart`` only through the unversioned name, and the pip CUDA
    layout ships ``libcudart.so.13`` alone.
    """
    for lib in (cuda_root / "lib", cuda_root / "lib64"):
        if (lib / "libcudart.so").exists():
            return None
        versioned = sorted(lib.glob("libcudart.so.*"))
        if not versioned:
            continue
        link_dir = pathlib.Path.home() / ".cache" / "cuqml" / "link"
        link_dir.mkdir(parents=True, exist_ok=True)
        link = link_dir / "libcudart.so"
        if not link.is_symlink():
            link.symlink_to(versioned[0])
        return str(link_dir)
    return None


def _load_prebuilt():
    """Try importing the extension compiled by setup.py."""
    global _ext, _CUTE_AVAILABLE
    try:
        import cuqml._C as _prebuilt
        _ext = _prebuilt
        _CUTE_AVAILABLE = True
        return _ext
    except ImportError:
        return None


_REGISTER_HOOK_RE = re.compile(
    r"^\s*void\s+(register_[A-Za-z0-9_]+)\s*\(\s*(?:pybind11|py)::module\s*&", re.M
)


def _cu_sources(csrc: pathlib.Path) -> list[str]:
    """Every ``csrc/*.cu``, with the one holding the PYBIND11_MODULE first.

    Globbed rather than hand-listed so adding a translation unit cannot leave it
    compile-dead; ninja orders the actual compiles itself.
    """
    files = sorted(csrc.glob("*.cu"))
    main = csrc / "cute_kernels.cu"
    if main not in files:
        raise FileNotFoundError(f"missing {main}")
    _check_register_hooks(files, main)
    return [str(main)] + [str(f) for f in files if f != main]


def _check_register_hooks(files: list[pathlib.Path], main: pathlib.Path) -> None:
    """Fail loudly when a TU defines a ``register_*`` hook nobody calls.

    The source list and the PYBIND11_MODULE block are two independent lists;
    they have already drifted once, and the failure mode is silent — the file
    compiles (or does not) and its symbols simply never appear on the module,
    so every guarded call site falls back and the code reads as live backend.
    A missing call is a hard error here instead.
    """
    module_src = main.read_text()
    missing = []
    for f in files:
        if f == main:
            continue
        for hook in _REGISTER_HOOK_RE.findall(f.read_text()):
            if f"{hook}(m)" not in module_src:
                missing.append(f"{f.name}: {hook}")
    if missing:
        raise RuntimeError(
            "cuqml/cute: translation unit(s) define a register hook that "
            f"{main.name}'s PYBIND11_MODULE never calls, so their kernels "
            "would be dead: " + ", ".join(missing)
        )


def _load_jit():
    """Compile the kernels with ``torch.utils.cpp_extension``."""
    global _ext, _CUTE_AVAILABLE

    # CCCL is required: CUDA's own cuda_fp16.h includes <nv/target>.
    extra_includes = []
    cccl_inc = _find_cccl_include()
    if cccl_inc:
        extra_includes += [cccl_inc, _cccl_prefix_shim(cccl_inc)]

    # CUTLASS supplies CuTe.
    cutlass_inc = _find_cutlass_include()
    if cutlass_inc:
        extra_includes.append(cutlass_inc)

    cuda_root = _cuda_root()
    if cuda_root is None:
        raise RuntimeError(
            "cuqml/cute: no CUDA installation with bin/nvcc was found. Set "
            "CUDA_HOME to one, or `pip install nvidia-cuda-nvcc`."
        )
    link_dir = _cudart_link_dir(cuda_root)

    from torch.utils import cpp_extension
    from torch.utils.cpp_extension import load

    # torch resolves CUDA_HOME once at import; re-point both it and the environment
    # so nvcc and its bundled headers come from the same root.
    cpp_extension.CUDA_HOME = str(cuda_root)
    os.environ["CUDA_HOME"] = str(cuda_root)
    os.environ.setdefault("MAX_JOBS", str(_build_jobs()))

    csrc = pathlib.Path(__file__).resolve().parent / "csrc"
    _ext = load(
        name="cuqml_cute_ops",
        # Every ``csrc/cute_*.cu``, globbed rather than hand-listed: each registers its
        # own pybind symbols through a ``register_<area>(py::module&)`` hook called from
        # the single PYBIND11_MODULE in cute_kernels.cu, and a source list that drifts
        # from that block leaves kernels compiled-but-unreachable, or uncompiled, with
        # no diagnostic either way. ``_cu_sources`` and ``_check_register_hooks`` close
        # both halves of that gap.
        sources=_cu_sources(csrc),
        extra_include_paths=extra_includes,
        extra_ldflags=[f"-L{link_dir}"] if link_dir else None,
        # C++20 because torch 2.12's headers require it.
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            "-lineinfo",
        ],
        verbose=False,
    )
    _CUTE_AVAILABLE = True
    return _ext


def _get_ext():
    global _ext
    if _ext is not None:
        return _ext
    _ext = _load_prebuilt()
    if _ext is None:
        _ext = _load_jit()
    return _ext


# Probe availability without compiling: a prebuilt extension, or a toolchain that can
# produce one. This is only a probe -- the build can still fail later, which is what
# verify/build_check.py exists to catch up front.
try:
    import cuqml._C  # noqa: F401
    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = shutil.which("ninja") is not None and _cuda_root() is not None


def cute_available() -> bool:
    """Return True if CuTe kernels can be used."""
    return _CUTE_AVAILABLE


# ---------------------------------------------------------------------------
# Forward gate wrappers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# largen routing (csrc/cute_largen.cu)
# ---------------------------------------------------------------------------
# The per-qubit CuTe layer kernels make ONE full HBM pass per gate.  cute_largen
# instead stages a CTA's contiguous amplitude span in shared memory for every
# target qubit below the span bound, and holds the full 2^K orbit of K high
# qubits in registers, so a one-gate-per-qubit layer costs 2-5 launches at
# n=16..26 instead of 16-26.


def _use_largen(dtype: torch.dtype) -> bool:
    return dtype is torch.float32 and hasattr(_get_ext(), "largen_fused_layer")


def _host_desc(vals) -> torch.Tensor:
    """A layer's gate descriptor as a CPU int32 tensor.

    Every layer entry point reads its descriptors on the host — which gate goes on which
    qubit is a host-side decision — so they must not live on the device. A list is
    memoised by value; a device tensor is copied down on every call, which is the caller's
    cue to hold the descriptor on the host instead. It must not be memoised by address:
    the caching allocator recycles addresses, so the next descriptor to land on a freed
    one would be served its predecessor's qubits.
    """
    if not isinstance(vals, torch.Tensor):
        return cached_const(tuple(vals), torch.int32, torch.device("cpu"))
    if vals.device.type == "cpu" and vals.dtype == torch.int32:
        return vals.contiguous()
    return vals.detach().to("cpu", torch.int32).contiguous()


def cute_apply_parametric_single_qubit_gate(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    target_qubit: int,
    n_qubits: int,
    gate_name: str,
):
    """Apply RX/RY/RZ with a per-sample angle, in place."""
    cute_apply_rotation(real, imag, params.reshape(-1, 1).double().contiguous(), 0,
                        gate_name, target_qubit, n_qubits)


def cute_apply_two_qubit_gate(
    real: torch.Tensor,
    imag: torch.Tensor,
    gate_real: torch.Tensor,
    gate_imag: torch.Tensor,
    qubit0: int,
    qubit1: int,
    n_qubits: int,
    gate_type: int = 0,
):
    """Apply a fixed 4x4 to two qubits, in place.

    A gate given as a tensor uses the ``|qubit0 qubit1>`` convention with ``qubit0`` most
    significant; the dense primitive indexes by ascending qubit, so the two agree after
    swapping the middle basis states. Callers that pass a flat list have already done
    that and are handed straight through.
    """
    gr = torch.as_tensor(gate_real, dtype=torch.float64).reshape(4, 4)
    gi = torch.as_tensor(gate_imag, dtype=torch.float64).reshape(4, 4)
    if not isinstance(gate_real, list) and qubit0 < qubit1:
        perm = [0, 2, 1, 3]
        gr = gr[perm][:, perm]
        gi = gi[perm][:, perm]
    cute_apply_dense(real, imag, gr, gi,
                     [min(qubit0, qubit1), max(qubit0, qubit1)], n_qubits)


def cute_apply_param_two_qubit_batched(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    control: int,
    target: int,
    n_qubits: int,
    gate_name: str,
):
    """Apply CRX/CRY/CRZ/CPHASE with one angle per sample, in place.

    The controlled form of a rotation: the same generated 2x2, applied only to the
    amplitude pairs whose control bit is set.
    """
    cute_apply_rotation(real, imag, params.reshape(-1, 1).double().contiguous(), 0,
                        gate_name, target, n_qubits,
                        controls=[control], control_states=[1])


def cute_param_two_qubit_adjoint(
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    params: torch.Tensor,
    control: int,
    target: int,
    n_qubits: int,
    gate_name: str,
) -> None:
    """Propagate the adjoint through a controlled rotation: the same gate at ``-theta``."""
    cute_apply_rotation(adj_real, adj_imag,
                        (-params).reshape(-1, 1).double().contiguous(), 0,
                        gate_name, target, n_qubits,
                        controls=[control], control_states=[1])

def cute_param_two_qubit_grad(
    state_before_real: torch.Tensor,
    state_before_imag: torch.Tensor,
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    grad: torch.Tensor,
    params: torch.Tensor,
    control: int,
    target: int,
    n_qubits: int,
    gate_name: str,
) -> None:
    """The same for a controlled rotation, accumulated into ``grad``.

    The derivative is zero wherever the control does not fire, so only the amplitude
    pairs the control admits are read.
    """
    grad += _get_ext().rotation_gradient(
        state_before_real, state_before_imag, adj_real, adj_imag,
        params.reshape(-1, 1).double().contiguous(), 0,
        _ROT_KIND[gate_name.upper()], [int(control)], [1], int(target),
        int(n_qubits)).to(grad.dtype)

def cute_mega_backward_sweep(
    states_real: torch.Tensor, states_imag: torch.Tensor,
    adj_real: torch.Tensor, adj_imag: torch.Tensor,
    params: torch.Tensor, grad_params: torch.Tensor,
    gate_types_cpu: torch.Tensor,
    gate_types: torch.Tensor, gate_qubits: torch.Tensor,
    gate_qubits1: torch.Tensor, gate_param_idxs: torch.Tensor,
    gate_data: torch.Tensor, n_qubits: int,
) -> None:
    """Whole reverse adjoint sweep driven from C++ (fp32).

    One FULL-GRID launch per gate.  The reference mega_backward loops over gates
    INSIDE the kernel, which is only race-free with grid.x == 1 — a single CTA
    walking the entire statevector — and it re-derives circuit-CONSTANT run
    grouping through four .cpu().tolist() D2H syncs per call.  Measured fp32 GPU
    kernel time: 2.96x (n=12 b=1), 9.93x (n=12 b=8), 11.9x (n=14 b=1), 42.6x
    (n=14 b=8); reference wins below n=10 (0.36x at n=8), so gate on
    n_qubits >= 12.  ``grad_params`` is ACCUMULATED into.
    """
    _get_ext().mega_backward_sweep(
        states_real, states_imag, adj_real, adj_imag,
        params, grad_params, gate_types_cpu,
        gate_types, gate_qubits, gate_qubits1, gate_param_idxs,
        gate_data, n_qubits,
    )


def cute_apply_rzz(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    qubit0: int,
    qubit1: int,
    n_qubits: int,
):
    """Apply ``exp(-i gamma/2 Z Z)`` to a qubit pair, in place.

    A single-edge diagonal pass: ``params`` is the ``(batch,)`` angle vector.
    """
    cute_apply_diagonal(real, imag, params.reshape(-1, 1),
                        torch.tensor([[qubit0, qubit1]], dtype=torch.int32), [0],
                        n_qubits, "rzz")


#: X, the one matrix a CNOT chain applies down every pair.
_X_RE = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
_X_IM = torch.zeros(2, 2, dtype=torch.float64)


def cute_apply_fused_layer(
    real: torch.Tensor,
    imag: torch.Tensor,
    gate_matrices: torch.Tensor,
    active_qubits,
    n_qubits: int,
    active_tensor: torch.Tensor | None = None,
):
    """Apply a layer of non-conflicting fixed 1Q gates.

    ``gate_matrices`` is the ``(n_qubits, 8)`` packed real/imag buffer, identity on the
    inactive qubits; ``active_qubits`` names the rest, and ``active_tensor`` is that same
    list precomputed as a host int32 tensor.
    """
    active = _host_desc(active_tensor if active_tensor is not None else active_qubits)
    if active.numel() == 0:
        return
    ext = _get_ext()
    # largen stages the low qubits in shared memory and needs at least one high qubit for
    # the register-resident orbit, so it covers layers of n >= 2 and costs a few launches
    # instead of one per qubit. A 1-qubit circuit goes gate by gate through the dense
    # primitive instead.
    if n_qubits >= 2 and _use_largen(real.dtype):
        ext.largen_fused_layer(real, imag, gate_matrices.to(real.device), active,
                               n_qubits)
        return
    ext.apply_dense_layer(real, imag, gate_matrices, active.tolist(), n_qubits)


# ---------------------------------------------------------------------------
# Backward gate wrappers
# ---------------------------------------------------------------------------

def cute_param_gate_backward(
    real_before: torch.Tensor,
    imag_before: torch.Tensor,
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    grad_params: torch.Tensor,
    params: torch.Tensor,
    target_qubit: int,
    n_qubits: int,
    gate_type: int,
    propagate: bool = False,
):
    """``Re<adj| dG/dtheta |state>`` for RX/RY/RZ, accumulated into ``grad_params``.

    With ``propagate``, the adjoint is also carried back through ``G-dagger`` in the same
    pass — the sweep's two halves over one read of the amplitudes.
    """
    grad_params += _get_ext().rotation_gradient(
        real_before, imag_before, adj_real, adj_imag,
        params.reshape(-1, 1).double().contiguous(), 0, int(gate_type),
        [], [], int(target_qubit), int(n_qubits),
        bool(propagate)).to(grad_params.dtype)

def cute_adjoint_parametric(
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    params: torch.Tensor,
    target_qubit: int,
    n_qubits: int,
    gate_type: int,
):
    """Propagate the adjoint through ``G(theta)``, in place.

    A rotation is its own inverse under a sign flip — ``G(theta)-dagger = G(-theta)`` —
    so this is the forward primitive with a negated angle, not a kernel of its own.
    """
    cute_apply_rotation(adj_real, adj_imag,
                        (-params).reshape(-1, 1).double().contiguous(), 0,
                        _ROT_NAME[int(gate_type)], target_qubit, n_qubits)

def cute_adjoint_rzz(
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    params: torch.Tensor,
    qubit0: int,
    qubit1: int,
    n_qubits: int,
):
    """Propagate the adjoint through ``RZZ(gamma)``: the same pass at ``-gamma``."""
    cute_apply_rzz(adj_real, adj_imag, -params, qubit0, qubit1, n_qubits)

def cute_fused_same_wire_forward(
    real: torch.Tensor,
    imag: torch.Tensor,
    params_list: list[torch.Tensor],
    gate_types: list[int],
    target_qubit: int,
    n_qubits: int,
):
    """Apply m consecutive 1Q parametric gates on same qubit in ONE kernel launch.

    Kawase technique: 1 global read + 1 global write for m gates.
    """
    ext = _get_ext()
    # Stack params into (batch, m) tensor
    params_2d = torch.stack(params_list, dim=1).contiguous()
    gate_types_t = cached_const(tuple(gate_types), torch.int32, real.device)
    ext.fused_same_wire_forward(
        real, imag, params_2d, gate_types_t,
        target_qubit, n_qubits,
    )


def cute_fused_cnot_chain(
    real: torch.Tensor,
    imag: torch.Tensor,
    ctrl_qubits,
    tgt_qubits,
    n_qubits: int,
):
    """Apply N CNOTs in sequence.

    Consecutive pairs share qubits, so the gates cannot be reordered or overlapped; the
    chain is issued in order on one stream. Descriptors may be lists or int32 tensors.
    """
    _get_ext().apply_masked_chain(real, imag, _X_RE, _X_IM,
                                  _host_desc(ctrl_qubits).tolist(),
                                  _host_desc(tgt_qubits).tolist(), n_qubits)


_CONST_CACHE: dict = {}


def cached_const(vals: tuple, dtype: torch.dtype, device) -> torch.Tensor:
    """Memoise a small host-built constant tensor per (values, dtype, device).

    A Pauli term table (phases, ny) is rebuilt identically on every step that measures
    the same observable, and the H2D copy costs ~7 us — comparable to the kernel it
    feeds.  Caching also keeps the call sites allocation-free.
    """
    key = (vals, dtype, device)
    t = _CONST_CACHE.get(key)
    if t is None:
        if len(_CONST_CACHE) >= 512:
            _CONST_CACHE.clear()
        t = torch.tensor(vals, dtype=dtype, device=device)
        _CONST_CACHE[key] = t
    return t


def _as_int32_contig(t: torch.Tensor) -> torch.Tensor:
    """No-op when tensor is already int32 + contiguous (graph-safe).

    .to(dtype, ...) only returns the same object when the storage matches —
    otherwise it allocates, which is illegal under CUDA graph capture.
    """
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(dtype=torch.int32).contiguous()


def cute_apply_fused_diagonal(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    edge_qubits: torch.Tensor,
    param_indices: torch.Tensor,
    n_qubits: int,
):
    """Apply a run of RZZ gates as one diagonal-phase pass.

    ``edge_qubits`` is ``(n_edges, 2)`` and ``param_indices`` selects each edge's column
    of ``params``.
    """
    cute_apply_diagonal(real, imag, params, edge_qubits, param_indices, n_qubits, "rzz")

def cute_apply_fused_cphase(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    edge_qubits: torch.Tensor,
    param_indices: torch.Tensor,
    n_qubits: int,
):
    """Apply a run of CPHASE gates as one diagonal-phase pass."""
    cute_apply_diagonal(real, imag, params, edge_qubits, param_indices, n_qubits,
                        "cphase")

def cute_apply_multi_controlled_gate(
    real: torch.Tensor,
    imag: torch.Tensor,
    gate_real,
    gate_imag,
    controls,
    control_states,
    target: int,
    n_qubits: int,
):
    """Apply a 2x2 unitary to ``target``, conditioned on arbitrary controls.

    ``control_states`` gives each control's polarity (1 fires on |1>, 0 on |0>, which is
    CUDA-Q's ``!q``). With no controls this is a plain single-qubit gate.

    ``gate_real``/``gate_imag`` are flat length-4 row-major (g00, g01, g10, g11).
    """
    if not controls:
        return cute_apply_dense(real, imag,
                                torch.as_tensor(gate_real, dtype=torch.float64).reshape(2, 2),
                                torch.as_tensor(gate_imag, dtype=torch.float64).reshape(2, 2),
                                [target], n_qubits)
    cute_apply_masked(real, imag, gate_real, gate_imag, controls, control_states,
                      target, n_qubits)


def cute_apply_ccx(real: torch.Tensor, imag: torch.Tensor,
                   ctrl0: int, ctrl1: int, target: int, n_qubits: int):
    """Toffoli: X on ``target`` under two controls."""
    cute_apply_masked(real, imag, [0.0, 1.0, 1.0, 0.0], [0.0] * 4,
                      [ctrl0, ctrl1], [1, 1], target, n_qubits)


def cute_apply_ccz(real: torch.Tensor, imag: torch.Tensor,
                   q0: int, q1: int, q2: int, n_qubits: int):
    """CCZ: Z on ``q2`` under two controls. Symmetric in its three qubits."""
    cute_apply_masked(real, imag, [1.0, 0.0, 0.0, -1.0], [0.0] * 4,
                      [q0, q1], [1, 1], q2, n_qubits)


def cute_apply_fused_multi_parametric(
    real: torch.Tensor,
    imag: torch.Tensor,
    params: torch.Tensor,
    gate_qubits,
    gate_types,
    gate_param_indices,
    n_qubits: int,
):
    """Apply N independent parametric 1Q gates, one per qubit named in ``gate_qubits``.

    ``gate_types`` selects the rotation and ``gate_param_indices`` its column of
    ``params``. Descriptors may be lists or already-materialised int32 tensors.
    """
    ext = _get_ext()
    qubits, kinds = _host_desc(gate_qubits), _host_desc(gate_types)
    slots = _host_desc(gate_param_indices)
    # See cute_apply_fused_layer for the largen bound.
    if n_qubits >= 2 and _use_largen(real.dtype):
        ext.largen_multi_parametric(real, imag, params.contiguous(), qubits, kinds,
                                    slots, n_qubits, 1.0)
        return
    # No largen kernel at this precision or width: each gate takes the launch a lone
    # RX/RY/RZ would. (The gate-type codes are RotKind's.)
    for qubit, kind, slot in zip(qubits.tolist(), kinds.tolist(), slots.tolist()):
        ext.apply_rotation(real, imag, params, slot, kind, [], [], qubit, n_qubits)


def cute_fused_parametric_backward(
    state_before_real: torch.Tensor,
    state_before_imag: torch.Tensor,
    adj_real: torch.Tensor,
    adj_imag: torch.Tensor,
    params_packed: torch.Tensor,
    gate_qubits: torch.Tensor,
    gate_types: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Disjoint parametric-layer backward, all three steps in one C++ call.

    ``params_packed`` is (batch, n_gates) — column ``gi`` is gate ``gi``'s
    angle. Returns a fresh (n_gates, batch) gradient tensor and propagates
    ``adj_real``/``adj_imag`` in place to ``(prod_j G_j)^dag adj``.
    """
    ext = _get_ext()
    return ext.fused_parametric_backward(
        state_before_real, state_before_imag, adj_real, adj_imag,
        params_packed, _as_int32_contig(gate_qubits),
        _as_int32_contig(gate_types), n_qubits,
    )


# ---------------------------------------------------------------------------
# Expectation values
# ---------------------------------------------------------------------------

def cute_expectation_z(real: torch.Tensor, imag: torch.Tensor, qubit: int,
                       n_qubits: int) -> torch.Tensor:
    """``<Z_q>`` for each sample.

    A Z string is the general Pauli kernel's ``flip = 0`` case: nothing pairs, so it
    degenerates to ``sum_j (-1)^popcount(j & phase) |psi_j|^2``. Measured against a
    dedicated Z-string kernel over n=2..16 and every qubit, the two agreed to 1.0e-07 --
    the fp32 accumulation floor -- so the dedicated one was a second implementation of
    this expression rather than a faster path.
    """
    return _get_ext().expectation_pauli(
        real, imag, 0,
        cached_const((1 << int(qubit),), torch.int64, real.device),
        cached_const((0,), torch.int32, real.device),
        int(n_qubits))[:, 0].to(real.dtype)

def cute_expectation_x(real: torch.Tensor, imag: torch.Tensor, qubit: int,
                       n_qubits: int) -> torch.Tensor:
    """``<X_q>`` for each sample."""
    return _get_ext().reduce_pauli(real, imag, int(qubit), False,
                                   int(n_qubits)).to(real.dtype)

def cute_expectation_y(real: torch.Tensor, imag: torch.Tensor, qubit: int,
                       n_qubits: int) -> torch.Tensor:
    """``<Y_q>`` for each sample."""
    return _get_ext().reduce_pauli(real, imag, int(qubit), True,
                                   int(n_qubits)).to(real.dtype)

def cute_apply_dense(real: torch.Tensor, imag: torch.Tensor,
                     mat_re, mat_im, qubits, n_qubits: int,
                     controls=(), control_states=()) -> None:
    """Apply a dense ``2^k x 2^k`` complex matrix to ``k`` qubits under ``c`` controls.

    One entry point for every gate the engine applies from a given matrix: ``k=1`` is any
    single-qubit gate, ``k=2`` any two-qubit gate, and controls turn each of those into
    its controlled form without reading the amplitudes the controls exclude. ``qubits``
    must be ascending; the gate is row-major over the basis they index, least significant
    first. ``controls`` are distinct qubits, none of them a target, listed in any order:
    ``control_states[i]`` is 1 where ``controls[i]`` fires on |1> and 0 where on |0>.
    """
    _get_ext().apply_dense(real, imag,
                           torch.as_tensor(mat_re, dtype=torch.float64),
                           torch.as_tensor(mat_im, dtype=torch.float64),
                           [int(q) for q in qubits],
                           [int(c) for c in controls],
                           [int(s) for s in control_states],
                           int(n_qubits))


def cute_diagonal_gradient(real: torch.Tensor, imag: torch.Tensor,
                           adj_real: torch.Tensor, adj_imag: torch.Tensor,
                           edge_qubits, n_qubits: int,
                           kind: str = "rzz") -> torch.Tensor:
    """``dE/dtheta_e`` for every edge of a diagonal layer, as ``(batch, n_edges)``.

    ``real``/``imag`` are the layer's output. Runs longer than one pass carries are split
    here and concatenated.
    """
    ext = _get_ext()
    eq = edge_qubits if isinstance(edge_qubits, torch.Tensor) else torch.tensor(edge_qubits)
    q0, q1 = eq[:, 0].tolist(), eq[:, 1].tolist()
    limit = ext.max_gradient_edges()
    out = [ext.diagonal_gradient(real, imag, adj_real, adj_imag, q0[lo:lo + limit],
                                 q1[lo:lo + limit], 1 if kind == "cphase" else 0,
                                 int(n_qubits))
           for lo in range(0, len(q0), limit)]
    return torch.cat(out, dim=1)


def cute_apply_diagonal(real: torch.Tensor, imag: torch.Tensor, params: torch.Tensor,
                        edge_qubits, param_indices, n_qubits: int,
                        kind: str = "rzz") -> None:
    """Apply a run of diagonal two-qubit terms in one pass over the state.

    Diagonal gates commute, so a whole layer costs one pass regardless of how many edges
    it holds. ``kind`` is ``"rzz"`` for ``exp(-i gamma/2 Z Z)`` or ``"cphase"`` for a
    phase applied when both qubits read |1>. Runs longer than the kernel carries are
    split by the caller.
    """
    ext = _get_ext()
    eq = edge_qubits if isinstance(edge_qubits, torch.Tensor) else torch.tensor(edge_qubits)
    q0 = eq[:, 0].tolist()
    q1 = eq[:, 1].tolist()
    slots = (param_indices.tolist() if isinstance(param_indices, torch.Tensor)
             else list(param_indices))
    limit = ext.max_diagonal_edges()
    for lo in range(0, len(q0), limit):
        hi = min(lo + limit, len(q0))
        ext.apply_diagonal(real, imag, params, q0[lo:hi], q1[lo:hi], slots[lo:hi],
                           1 if kind == "cphase" else 0, int(n_qubits))


_ROT_NAME = {0: "RX", 1: "RY", 2: "RZ", 3: "PHASE"}
_ROT_KIND = {"RX": 0, "RY": 1, "RZ": 2, "CRX": 0, "CRY": 1, "CRZ": 2,
             "PHASE": 3, "CPHASE": 3}


def cute_apply_rotation(real: torch.Tensor, imag: torch.Tensor, params: torch.Tensor,
                        slot: int, gate: str, target: int, n_qubits: int,
                        controls=(), control_states=()) -> None:
    """Apply RX/RY/RZ/phase, generated per sample from its angle, in place.

    ``params`` is ``(batch, n_params)`` and ``slot`` picks the column, so each sample
    rotates by its own angle. With ``controls`` this is the gate's controlled form, and
    only the amplitude pairs the controls admit are touched.
    """
    _get_ext().apply_rotation(real, imag, params, int(slot), _ROT_KIND[gate.upper()],
                              [int(c) for c in controls],
                              [int(s) for s in control_states],
                              int(target), int(n_qubits))


#: Controls a rotation runs under: its two kernels, the one above and its gradient below,
#: are instantiated for up to five qubits, the target one of them.
ROTATION_CONTROLS = 4


def cute_rotation_gradient(state_real: torch.Tensor, state_imag: torch.Tensor,
                           adj_real: torch.Tensor, adj_imag: torch.Tensor,
                           params: torch.Tensor, slot: int, gate: str, target: int,
                           n_qubits: int, controls=(), control_states=(),
                           propagate: bool = False) -> torch.Tensor:
    """``Re<adj| dG/dtheta |state>`` for the gate ``cute_apply_rotation`` applies, a
    float64 ``(batch,)``.

    ``state`` is the one in front of the gate; the angles, the gate and its qubits are
    given as that call takes them. With ``propagate`` the adjoint is also carried back
    through ``G-dagger`` in the same pass, as in :func:`cute_param_gate_backward`.
    """
    return _get_ext().rotation_gradient(
        state_real, state_imag, adj_real, adj_imag, params, int(slot),
        _ROT_KIND[gate.upper()], [int(c) for c in controls],
        [int(s) for s in control_states], int(target), int(n_qubits), bool(propagate))


def cute_apply_masked(real: torch.Tensor, imag: torch.Tensor,
                      mat_re, mat_im, controls, control_states, target: int,
                      n_qubits: int) -> None:
    """Apply a 2x2 to ``target`` under ``controls``, in place.

    The ``k = 1`` case of :func:`cute_apply_dense`, named for the shape its callers think
    in: CNOT, CY, CH, CCX, CCZ and MCX are all this.
    """
    cute_apply_dense(real, imag,
                     torch.as_tensor(mat_re, dtype=torch.float64).reshape(2, 2),
                     torch.as_tensor(mat_im, dtype=torch.float64).reshape(2, 2),
                     [int(target)], n_qubits,
                     controls=controls, control_states=control_states)


#: Terms per launch for the general Pauli kernels. The expectation kernel chunks in its
#: grid so this is only a shared-memory bound for the adjoint one.
_PAULI_TERM_LIMIT = 256


def cute_expectation_pauli(real: torch.Tensor, imag: torch.Tensor, flip: int,
                           phases, nys, n_qubits: int) -> torch.Tensor:
    """``<P>`` for every term sharing ``flip``, in one pass. ``(batch, len(phases))``.

    A Pauli string is ``(flip, phase, ny)``: the bits carrying X or Y, the bits carrying
    Y or Z, and the number of Y factors mod 4. Terms sharing ``flip`` read the same
    amplitude pairs, so they cost one pass between them. Coefficients are not applied.
    """
    ext = _get_ext()
    ph = cached_const(tuple(int(x) for x in phases), torch.int64, real.device)
    ny = cached_const(tuple(int(x) for x in nys), torch.int32, real.device)
    return ext.expectation_pauli(real, imag, int(flip), ph, ny, int(n_qubits))


def cute_pauli_adjoint_accum(adj_real: torch.Tensor, adj_imag: torch.Tensor,
                             final_real: torch.Tensor, final_imag: torch.Tensor,
                             flip: int, phases, nys, g: torch.Tensor,
                             n_qubits: int) -> None:
    """``adj += sum_t g[:, t] * P_t|psi>`` in place, for terms sharing ``flip``.

    ``g`` is ``(batch, n_terms)`` with the coefficient already folded in. Split here
    rather than in the kernel because the adjoint one holds its term table in shared
    memory, which is what bounds the chunk.
    """
    ext = _get_ext()
    phases = [int(x) for x in phases]
    nys = [int(x) for x in nys]
    for lo in range(0, len(phases), _PAULI_TERM_LIMIT):
        hi = lo + _PAULI_TERM_LIMIT
        ph = cached_const(tuple(phases[lo:hi]), torch.int64, adj_real.device)
        ny = cached_const(tuple(nys[lo:hi]), torch.int32, adj_real.device)
        ext.pauli_adjoint_accum(adj_real, adj_imag, final_real, final_imag,
                                int(flip), ph, ny, g[:, lo:hi].contiguous(),
                                int(n_qubits))


# ---------------------------------------------------------------------------
# Tensor-network pairwise contraction (csrc/contract.cu)
# ---------------------------------------------------------------------------

def cute_contract_pair(x: torch.Tensor, y: torch.Tensor, rows: int,
                       out_x: list[int], out_y: list[int], sum_x: list[int],
                       sum_y: list[int], row_x: int, row_y: int,
                       into: torch.Tensor | None = None) -> torch.Tensor:
    """``x`` and ``y`` contracted in one kernel: a contiguous ``(rows << len(out_x),)``,
    written to ``into`` where it is given.

    Every mode has extent 2 but the batch. Each is named by its dimension in ``x`` and
    in ``y``, -1 where that tensor lacks it: ``out_*`` the result's modes, its last
    first; ``sum_*`` the summed ones; ``row_*`` the batch. Either tensor may be a
    conjugate view, and is read conjugated.
    """
    return _get_ext().contract_pair(x, y, rows, out_x, out_y, sum_x, sum_y, row_x, row_y,
                                    into)


def cute_contract_wave(specs: list[tuple]):
    """The independent steps of one wave as one launcher, their modes fixed now: each spec
    is ``(out_x, out_y, sum_x, sum_y, row_x, row_y, bits, batched)``, as
    ``cute_contract_pair`` names a step's modes, with the result's qubit legs and whether it
    holds the batch. ``run(xs, ys, rows, intos)`` contracts every step's operands into its
    ``into`` or a new ``(rows, 2, ...)`` -- ``(2, ...)`` where it holds no batch -- launching
    a step the tiled kernel takes on its own and the rest several to a launch."""
    return _get_ext().ContractWave(specs)
