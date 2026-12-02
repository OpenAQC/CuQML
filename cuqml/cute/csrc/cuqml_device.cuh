// Device binding for cuqml CuTe host functions.
//
// `at::cuda::getCurrentCUDAStream()` takes no device index, so it returns the
// stream of whatever device is CURRENT on the calling thread -- not the stream
// of the tensor being operated on.  On a single GPU those coincide and the bug
// is invisible.  They diverge the moment a caller has not set the device, which
// is the normal case for a multi-rank run: rank 1 holds tensors on cuda:1 but
// the thread's current device is still cuda:0, so every kernel launches on the
// wrong device's stream.  That is a wrong-device launch, not merely a
// wrong-stream one -- the pointers belong to another context.
//
// Fixing it at each launch site would mean threading a tensor through several
// hundred `<<<..., CUQML_STREAM>>>` expressions.  Binding the thread to the
// tensor's device at function entry fixes all of them at once: with the guard
// in scope, the bare `getCurrentCUDAStream()` already resolves to that device.
// So `CUQML_STREAM` stays exactly as it is and only the entry points change.

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>

// RAII device binding taken from a tensor.
//
// Uses OptionalCUDAGuard rather than CUDAGuard so that a CPU tensor (some host
// functions take CPU-side descriptor tensors) is a no-op instead of a throw --
// those functions validate device placement themselves, and a guard is not the
// right place to raise that error.
struct CuQMLDeviceGuard {
    c10::cuda::OptionalCUDAGuard guard_;

    explicit CuQMLDeviceGuard(const at::Tensor& t) {
        if (t.is_cuda()) {
            guard_.set_device(t.device());
        }
    }
};

#define CUQML_DEVICE_GUARD(t) const CuQMLDeviceGuard __cuqml_device_guard(t)


// Contiguity / dtype guard, returning the ORIGINAL tensor.
//
// Kernels index state as a dense (batch, 2^n) block through a raw `data_ptr`, so
// a non-contiguous tensor silently produces garbage (measured err 6.3e+00 against
// a correct 2.5e-07).  They also write in place, so handing back a `.contiguous()`
// copy would put the results in the copy and drop them.  A non-contiguous tensor,
// or one of a dtype the kernel has no instantiation for, is therefore refused by
// name rather than converted.
//
// A state is float32 (option fp32) or float64 (fp64).
inline at::Tensor cuqml_require_state(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), "cuqml/cute: ", name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kDouble,
                "cuqml/cute: ", name, " must be float32 or float64, got ",
                t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), "cuqml/cute: ", name,
                " must be contiguous (kernel writes in place via raw data_ptr)");
    return t;
}
