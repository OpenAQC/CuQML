#pragma once

#include <cuda_runtime.h>

#include "precision.cuh"

namespace cuqml {

enum class DiagKind { rzz = 0, cphase = 1 };

/// Apply one diagonal phase pass covering `n_edges` two-qubit terms.
///
/// `params` is device memory, `(batch, n_params)` in doubles; `slots[i]` selects the
/// column holding edge i's angle, so a whole layer shares one pass over the state.
void apply_diagonal(Storage storage, DiagKind kind, void* real, void* imag,
                    const double* params, int n_params,
                    const int* q0, const int* q1, const int* slots, int n_edges,
                    int n_qubits, int batch, cudaStream_t stream);

/// Edges one pass can carry; callers split longer runs.
int max_diagonal_edges();

}  // namespace cuqml
