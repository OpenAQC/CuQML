// Qubit-set layouts for a batched state vector.
//
// A state is (batch, 2^n) amplitudes in split real/imag arrays. Every operation on a set
// of K target qubits sees the same two index spaces:
//
//   target — the 2^K amplitudes an operation mixes, at strides 2^q for each target qubit
//   outer  — the 2^(n-K) untouched index combinations, one independent problem each
//
// In CuTe those are a layout and its complement, so both fall out of one declaration
// rather than being open-coded per operation, and adding a qubit costs a mode instead of
// a new kernel.
//
// Kernels speak raw pointers; tensor unwrapping lives in the binding translation unit.

#pragma once

#include <cuda_runtime.h>
#include <cute/layout.hpp>

namespace cuqml {

using namespace cute;

// CUDA caps gridDim.y and gridDim.z at 65535, while gridDim.x is a full 2^31-1. Every
// kernel here carries the batch on .y, so a batch past this many samples is not a large
// launch but an invalid one, and the driver rejects it as cudaErrorInvalidValue from
// inside whatever synchronised next. Launches clamp .y to this and the kernels stride
// over the batch, so the ceiling is a loop trip rather than a limit. A batch at or under
// it makes gridDim.y == batch and the loop runs once, which is what keeps the common
// case exactly what it was.
constexpr int kMaxGridY = 65535;

// Strides of the K target qubits, ascending. Runtime values: which qubits an operation
// acts on is known only when the circuit runs.
template <int K>
struct QubitSet {
    int qubit[K];        // target qubits, ascending
    int64_t stride[K];   // 2^q for each
    int64_t outer_size;  // 2^(n-K), the number of independent problems

    CUTE_HOST_DEVICE
    QubitSet(const int* qubits, int n_qubits) {
        for (int i = 0; i < K; ++i) {
            qubit[i] = qubits[i];
            stride[i] = int64_t(1) << qubits[i];
        }
        outer_size = int64_t(1) << (n_qubits - K);
    }
};

namespace detail {

template <int K, size_t... I>
CUTE_HOST_DEVICE auto binary_modes(const QubitSet<K>& qs, index_sequence<I...>) {
    return make_layout(make_shape((void(I), _2{})...), make_stride(qs.stride[I]...));
}

template <size_t... I>
CUTE_HOST_DEVICE auto modes(const int64_t* shape, const int64_t* stride,
                            index_sequence<I...>) {
    return make_layout(make_shape(shape[I]...), make_stride(stride[I]...));
}

}  // namespace detail

// The 2^K amplitudes an operation mixes, as offsets from a base index.
//
// K binary modes carrying the qubit strides: mode i steps by 2^q_i, so linear index j in
// [0, 2^K) maps to the offset whose bit pattern places j's bits at the target qubits.
template <int K>
CUTE_HOST_DEVICE auto target_layout(const QubitSet<K>& qs) {
    return detail::binary_modes<K>(qs, make_index_sequence<K>{});
}

// The 2^(n-K) untouched index combinations: every index the target layout does not
// reach, in order. This is the complement of the target layout within 2^n.
//
// Written out rather than derived with `cute::complement`, which does not deduce when
// every stride is a runtime value — and they are, since which qubits an operation acts on
// is known only when the circuit runs.
//
// The non-target bit positions form K+1 runs, split by the target qubits: run i holds the
// positions strictly between q[i-1] and q[i], so it has 2^(q[i] - q[i-1] - 1) values at
// stride 2^(q[i-1] + 1). Consecutive runs occupy consecutive bits of p, which is exactly
// a multi-mode layout.
template <int K>
CUTE_HOST_DEVICE auto outer_layout(const QubitSet<K>& qs, int n_qubits) {
    int64_t shape[K + 1], stride[K + 1];
    int prev = -1;
    CUTE_UNROLL
    for (int i = 0; i < K; ++i) {
        const int q = qs.qubit[i];
        shape[i] = int64_t(1) << (q - prev - 1);
        stride[i] = int64_t(1) << (prev + 1);
        prev = q;
    }
    shape[K] = int64_t(1) << (n_qubits - 1 - prev);
    stride[K] = int64_t(1) << (prev + 1);
    return detail::modes(shape, stride, make_index_sequence<K + 1>{});
}

}  // namespace cuqml
