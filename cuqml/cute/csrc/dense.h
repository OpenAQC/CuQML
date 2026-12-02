// Raw-pointer entry points for the CuTe primitives.
//
// The boundary between the kernels and torch: kernel translation units include this and
// CUDA headers only, and the binding translation unit adds torch.

#pragma once

#include <cuda_runtime.h>

#include "precision.cuh"

namespace cuqml {

/// Apply a dense 2^k x 2^k complex matrix to `k` target qubits, under `c` controls.
///
/// One primitive for the whole family. `c = 0` is a plain dense gate on k qubits; `k = 1`
/// is a controlled 2x2, so CNOT, CY, CH, CCX and MCX are all this call. It is
/// work-optimal in both limits: with c controls only 2^(n-c-k) blocks can move, and those
/// are the only ones read, so a controlled gate never pays for the amplitudes its
/// controls exclude.
///
/// The state is float or double, as `storage` says. `mat_re` / `mat_im` are row-major
/// host arrays of 4^k *doubles*: a gate matrix is circuit description rather than state
/// storage, so it is built exactly and rounded once, here, at the point of use. `targets`
/// (length k) and `controls` (length c) are host memory, each ascending and disjoint from
/// the other; `control_states[i]` is control i's polarity, 1 firing on |1> and 0 on |0>.
/// Whether the `(k, c)` shape has an instantiated kernel. Callers check this and raise
/// naming the gate, rather than reaching a launch that does not exist.
bool dense_shape_supported(int k, int c);

void apply_dense(Storage storage, void* real, void* imag,
                 const double* mat_re, const double* mat_im,
                 const int* targets, int k,
                 const int* controls, const int* control_states, int c,
                 int n_qubits, int batch, cudaStream_t stream);

/// A layer of independent single-qubit gates, one per entry of `active`.
///
/// `gates` is host memory, `(n_qubits, 8)` row-major, packed
/// `[re00 im00 re01 im01 re10 im10 re11 im11]`. The gates act on disjoint qubits, so the
/// layer is a loop over the k=1 launch rather than a kernel of its own.
void apply_dense_layer(Storage storage, void* real, void* imag, const double* gates,
                       const int* active, int n_active, int n_qubits, int batch,
                       cudaStream_t stream);

}  // namespace cuqml
