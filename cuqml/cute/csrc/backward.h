#pragma once

#include <cuda_runtime.h>

#include "diagonal.h"
#include "masked.h"
#include "precision.cuh"

namespace cuqml {

/// `Re<adj| dG/dtheta |state>` for a rotation, as `(batch, blocks)` partial sums.
///
/// The adjoint sweep's gradient step. With `propagate`, the sweep's other half runs in
/// the same pass: the adjoint is carried back through `G†(theta)`, which is `G(-theta)`,
/// over amplitudes this kernel has already loaded. Without it the adjoint is read-only
/// and `apply_rotation` can do that step separately.
///
/// `qubits` holds the controls and the target together, ascending; with no controls this
/// is a plain RX/RY/RZ, and with them it is the controlled form, whose derivative is zero
/// wherever the controls do not fire.
void rotation_gradient(Storage storage, RotKind kind, const void* state_real,
                       const void* state_imag, void* adj_real, void* adj_imag,
                       const double* params, int n_params, int slot,
                       const int* qubits, const int* control_states, int target, int k,
                       bool propagate, double* partials, int blocks, int n_qubits,
                       int batch, cudaStream_t stream);

/// Edges one gradient pass can carry; callers split longer runs.
int max_gradient_edges();

/// `dE/dtheta_e` for every edge of a diagonal layer, as `(batch, blocks, n_edges)`.
///
/// A diagonal gate's derivative is itself times `i` times the edge's weight, so every
/// edge's gradient reads off the layer output in one pass — no per-edge replay.
void diagonal_gradient(Storage storage, DiagKind kind, const void* state_real,
                       const void* state_imag, const void* adj_real,
                       const void* adj_imag, const int* q0, const int* q1, int n_edges,
                       double* partials, int blocks, int n_qubits, int batch,
                       cudaStream_t stream);

}  // namespace cuqml
