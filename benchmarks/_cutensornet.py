"""cuTensorNet, through its C API: the networks the tensor-network sweep hands it.

CUDA-Q ships the library -- ``libcutensornet.so.2`` in the ``cuquantum`` package it
installs -- so the container gains nothing; without it the sweep says what it looked for and
stops. Only the network API is bound: tensors with mode labels and qualifiers, planned by
cuTensorNet's own optimizer or along a given path, contracted, and differentiated by its own
backward pass. Every buffer is handed over, with its strides, before the contraction is
planned -- planned first, it reads every tensor as column-major -- and the backward's buffers
before the backward is prepared: the order NVIDIA's Python wrapper keeps.
"""
from __future__ import annotations

import ctypes
import os
import time

import torch

#: cudaDataType_t and cutensornetComputeType_t for each precision.
_DATA = {torch.complex64: 4, torch.complex128: 5}
_COMPUTE = {torch.complex64: 1 << 2, torch.complex128: 1 << 4}
_SCRATCH, _CACHE = 0, 1                # cutensornetWorkspaceKind_t
_DEVICE = 0                            # cutensornetMemspace_t
_MIN, _RECOMMENDED = 0, 1              # cutensornetWorksizePref_t
_PATH, _SLICES = 0, 10                 # cutensornetContractionOptimizerInfoAttributes_t
_SEED = 60                             # cutensornetContractionOptimizerConfigAttributes_t
_COMPUTE_TYPE = 30                     # cutensornetNetworkAttributes_t

#: A workspace past this share of free memory is taken at its minimum instead: the
#: recommended size can be most of the GPU.
_WORKSPACE_SHARE = 4

#: cutensornetStatus_t, by name, for the statuses a sweep can meet.
_STATUS = {3: "ALLOC_FAILED", 7: "INVALID_VALUE", 13: "EXECUTION_FAILED",
           14: "INTERNAL_ERROR", 15: "NOT_SUPPORTED", 19: "INSUFFICIENT_WORKSPACE"}

_LIB = None
_HANDLE = ctypes.c_void_p()


class _Qualifiers(ctypes.Structure):
    _fields_ = [("isConjugate", ctypes.c_int32), ("isConstant", ctypes.c_int32),
                ("requiresGradient", ctypes.c_int32)]


class _Pair(ctypes.Structure):
    _fields_ = [("first", ctypes.c_int32), ("second", ctypes.c_int32)]


class _Path(ctypes.Structure):
    _fields_ = [("numContractions", ctypes.c_int32), ("data", ctypes.POINTER(_Pair))]


def _lib():
    global _LIB
    if _LIB is None:
        try:
            import cuquantum
            roots = list(cuquantum.__path__)
        except ImportError:
            roots = []
        found = [os.path.join(r, "lib", "libcutensornet.so.2") for r in roots]
        found = [path for path in found if os.path.exists(path)]
        if not found:
            raise SystemExit(
                "cuTensorNet not found: the sweep loads libcutensornet.so.2 from the lib/ "
                f"directory of the cuquantum package CUDA-Q installs, and found none in "
                f"{roots or 'any cuquantum package'}.")
        _LIB = ctypes.CDLL(found[0])
        _ok(_LIB.cutensornetCreate(ctypes.byref(_HANDLE)), "create a handle")
    return _LIB


def _ok(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"cuTensorNet could not {what}: status {status} "
                           f"({_STATUS.get(status, 'see cutensornetStatus_t')})")


def _i64(values) -> ctypes.Array:
    return (ctypes.c_int64 * len(values))(*values)


def _i32(values) -> ctypes.Array:
    return (ctypes.c_int32 * len(values))(*values)


class Network:
    """One network: its input tensors -- with their mode labels and ``(conjugated,
    constant, requires gradient)`` qualifiers -- and the output's labels and buffer.

    Planned by cuTensorNet's optimizer, ``plan_ms`` long, unless ``path`` is given as
    ``numpy.einsum_path`` writes one; ``path`` is then the plan either way, and ``slices``
    how many slices it cut.
    """

    def __init__(self, tensors: list[torch.Tensor], legs: list[tuple], qualifiers: list[tuple],
                 output: tuple, out: torch.Tensor, path: list[tuple] | None = None) -> None:
        self._held = [tensors, out]
        self.net, self.info, self.config = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        self.work = ctypes.c_void_p()
        try:
            self._build(tensors, legs, qualifiers, output, out, path)
        except BaseException:
            self.close()
            raise

    def _build(self, tensors, legs, qualifiers, output, out, path) -> None:
        lib, h = _lib(), _HANDLE
        data = ctypes.c_int(_DATA[out.dtype])
        _ok(lib.cutensornetCreateNetwork(h, ctypes.byref(self.net)), "create a network")
        self.ids = []
        for t, held, q in zip(tensors, legs, qualifiers):
            tid = ctypes.c_int64()
            _ok(lib.cutensornetNetworkAppendTensor(
                h, self.net, ctypes.c_int32(len(held)), _i64(t.shape), _i32(held),
                ctypes.byref(_Qualifiers(*q)), data, ctypes.byref(tid)), "append a tensor")
            self.ids.append(tid.value)
        _ok(lib.cutensornetNetworkSetOutputTensor(h, self.net, ctypes.c_int32(len(output)),
                                                  _i32(output), data), "set the output")
        compute = ctypes.c_uint32(_COMPUTE[out.dtype])
        _ok(lib.cutensornetNetworkSetAttribute(h, self.net, ctypes.c_int(_COMPUTE_TYPE),
                                               ctypes.byref(compute), ctypes.c_size_t(4)),
            "set the compute type")
        for tid, t in zip(self.ids, tensors):
            _ok(lib.cutensornetNetworkSetInputTensorMemory(
                h, self.net, ctypes.c_int64(tid), ctypes.c_void_p(t.data_ptr()),
                _i64(t.stride())), "take an input's memory")
        _ok(lib.cutensornetNetworkSetOutputTensorMemory(
            h, self.net, ctypes.c_void_p(out.data_ptr()), _i64(out.stride())),
            "take the output's memory")

        _ok(lib.cutensornetCreateContractionOptimizerConfig(h, ctypes.byref(self.config)),
            "create an optimizer configuration")
        # Seeded, so that a network is planned the same way from one run to the next.
        seed = ctypes.c_int32(1)
        _ok(lib.cutensornetContractionOptimizerConfigSetAttribute(
            h, self.config, ctypes.c_int(_SEED), ctypes.byref(seed), ctypes.c_size_t(4)),
            "seed its optimizer")
        _ok(lib.cutensornetCreateContractionOptimizerInfo(h, self.net, ctypes.byref(self.info)),
            "create an optimizer record")
        free, _ = torch.cuda.mem_get_info()
        t = time.perf_counter()
        if path is None:
            _ok(lib.cutensornetContractionOptimize(h, self.net, self.config,
                                                   ctypes.c_uint64(free // 2), self.info), "plan")
            pairs = (_Pair * (len(tensors) - 1))()
            chosen = _Path(len(tensors) - 1, ctypes.cast(pairs, ctypes.POINTER(_Pair)))
            _ok(lib.cutensornetContractionOptimizerInfoGetAttribute(
                h, self.info, ctypes.c_int(_PATH), ctypes.byref(chosen), ctypes.sizeof(chosen)),
                "read its plan")
            self.path = [(p.first, p.second) for p in pairs]
        else:
            pairs = (_Pair * len(path))(*[_Pair(a, b) for a, b in path])
            given = _Path(len(path), ctypes.cast(pairs, ctypes.POINTER(_Pair)))
            _ok(lib.cutensornetContractionOptimizerInfoSetAttribute(
                h, self.info, ctypes.c_int(_PATH), ctypes.byref(given), ctypes.sizeof(given)),
                "take a path")
            self.path = list(path)
        self.plan_ms = (time.perf_counter() - t) * 1e3
        slices = ctypes.c_int64()
        _ok(lib.cutensornetContractionOptimizerInfoGetAttribute(
            h, self.info, ctypes.c_int(_SLICES), ctypes.byref(slices), ctypes.c_size_t(8)),
            "read its slices")
        self.slices = slices.value
        _ok(lib.cutensornetNetworkSetOptimizerInfo(h, self.net, self.info), "take the plan")

        _ok(lib.cutensornetCreateWorkspaceDescriptor(h, ctypes.byref(self.work)),
            "create a workspace")
        _ok(lib.cutensornetWorkspaceComputeContractionSizes(h, self.net, self.info, self.work),
            "size the workspace")
        for kind in (_SCRATCH, _CACHE):
            size = self._size(kind, _RECOMMENDED)
            if size > free // _WORKSPACE_SHARE:
                size = self._size(kind, _MIN)
            if size:  # a workspace of no bytes is refused, and none is needed
                buffer = torch.empty(size, dtype=torch.uint8, device=out.device)
                self._held.append(buffer)
                _ok(lib.cutensornetWorkspaceSetMemory(
                    h, self.work, ctypes.c_int(_DEVICE), ctypes.c_int(kind),
                    ctypes.c_void_p(buffer.data_ptr()), ctypes.c_int64(size)),
                    "take the workspace")
        _ok(lib.cutensornetNetworkPrepareContraction(h, self.net, self.work),
            "prepare the contraction")

    def _size(self, kind: int, preference: int) -> int:
        size = ctypes.c_int64()
        _ok(_lib().cutensornetWorkspaceGetMemorySize(
            _HANDLE, self.work, ctypes.c_int(preference), ctypes.c_int(_DEVICE),
            ctypes.c_int(kind), ctypes.byref(size)), "read a workspace size")
        return size.value

    def differentiable(self, gradients: dict[int, torch.Tensor], adjoint: torch.Tensor) -> None:
        """Prepare the backward: each input's gradient written to ``gradients[index]``, the
        output's cotangent read from ``adjoint``. The network is contracted first."""
        lib = _lib()
        self.contract(torch.cuda.current_stream().cuda_stream)
        self._held += [gradients, adjoint]
        for index, g in gradients.items():
            _ok(lib.cutensornetNetworkSetGradientTensorMemory(
                _HANDLE, self.net, ctypes.c_int64(self.ids[index]), ctypes.c_void_p(g.data_ptr()),
                _i64(g.stride())), "take a gradient's memory")
        _ok(lib.cutensornetNetworkSetAdjointTensorMemory(
            _HANDLE, self.net, ctypes.c_void_p(adjoint.data_ptr()), _i64(adjoint.stride())),
            "take the adjoint's memory")
        _ok(lib.cutensornetNetworkPrepareGradientsBackward(_HANDLE, self.net, self.work),
            "prepare the backward")

    def contract(self, stream: int) -> None:
        _ok(_lib().cutensornetNetworkContract(_HANDLE, self.net, ctypes.c_int32(0), self.work,
                                              None, ctypes.c_void_p(stream)), "contract")

    def backward(self, stream: int) -> None:
        _ok(_lib().cutensornetNetworkComputeGradientsBackward(
            _HANDLE, self.net, ctypes.c_int32(0), self.work, None, ctypes.c_void_p(stream)),
            "differentiate")

    def close(self) -> None:
        """Free what cuTensorNet holds for the network; closing twice frees nothing more."""
        lib = _lib()
        for name, destroy in (("work", lib.cutensornetDestroyWorkspaceDescriptor),
                              ("info", lib.cutensornetDestroyContractionOptimizerInfo),
                              ("config", lib.cutensornetDestroyContractionOptimizerConfig),
                              ("net", lib.cutensornetDestroyNetwork)):
            if getattr(self, name):
                destroy(getattr(self, name))
                setattr(self, name, ctypes.c_void_p())
        self._held = []
