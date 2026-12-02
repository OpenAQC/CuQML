#pragma once

#include <cuda_runtime.h>

#include "precision.cuh"
#include "rotation.cuh"

namespace cuqml {

/// A rotation generated per sample from its angle, under `c` controls.
///
/// A GIVEN matrix is `apply_dense` in dense.h, controlled or not; this exists because a
/// per-sample angle has no host matrix to pass.
///
/// `params` is device memory, `(batch, n_params)` in doubles, and `slot` picks the
/// column. With no controls this is a plain RX/RY/RZ; with controls it is their
/// controlled form.
void apply_rotation(Storage storage, RotKind kind, void* real, void* imag,
                    const double* params, int n_params, int slot,
                    const int* qubits, const int* control_states, int target,
                    int k, int n_qubits, int batch, cudaStream_t stream);

/// One 2x2 applied down a chain of (control, target) pairs, in order — a CNOT chain when
/// the matrix is X. Consecutive pairs share qubits, so the launches must not be reordered;
/// issuing them on one stream is what serialises them.
void apply_masked_chain(Storage storage, void* real, void* imag, const double* mat_re,
                        const double* mat_im, const int* controls, const int* targets,
                        int n_gates, int n_qubits, int batch, cudaStream_t stream);

}  // namespace cuqml
