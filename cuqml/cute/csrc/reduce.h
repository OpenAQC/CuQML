#pragma once

#include <cuda_runtime.h>

#include "precision.cuh"

namespace cuqml {

/// Blocks a reduction splits the state into. The caller sizes its partial buffer with
/// this and passes the same number back as `blocks`, so the buffer and the launch grid
/// cannot disagree — they are one value, not two derivations of it.
int reduction_blocks(int n_qubits);

/// Each of `rows` rows of `blocks` per-block partials summed, in double and in a fixed
/// order, into one float -- the deterministic end of a reduction whose blocks each write
/// their own partial instead of all adding into one address. `accumulate` adds into
/// `out` instead of overwriting it.
void fold_partials(const float* partials, float* out, int64_t rows, int blocks,
                   bool accumulate, cudaStream_t stream);
void fold_partials(const double* partials, double* out, int64_t rows, int blocks,
                   bool accumulate, cudaStream_t stream);

/// `<X_q>` or `<Y_q>` as `(batch, blocks)` partial sums, over amplitude pairs.
void expectation_pauli(Storage storage, const void* real, const void* imag, int qubit,
                       bool is_y, double* partials, int blocks, int n_qubits, int batch,
                       cudaStream_t stream);

}  // namespace cuqml
