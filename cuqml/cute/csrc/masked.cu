// A rotation generated per sample from its angle, applied under an arbitrary set of
// controls.
//
// What distinguishes this from the dense primitive next door is where the matrix comes
// from, not what it does with it: here each sample carries its own angle, so the 2x2 is
// built in registers rather than passed in the launch. A GIVEN matrix -- controlled or
// not, 2x2 or 2^k x 2^k -- is `apply_dense`, and routing this through it would mean
// materialising one matrix per sample.
//
// Work-optimal the same way: with c controls only 2^(n-1-c) amplitude pairs can move,
// and per-control polarity means a control firing on |0> is a flag rather than a
// decomposition.

#include "dense.h"
#include "layout.cuh"
#include "masked.h"
#include "precision.cuh"
#include "rotation.cuh"

namespace cuqml {
namespace {

constexpr int kBlock = 256;

/// The two live amplitudes for outer problem `p`, with the controls pinned.
template <typename T, typename A, int K, class Layout>
__device__ __forceinline__ void apply_pair(T* re, T* im, const Layout& outer, int64_t p,
                                           int64_t control_offset, int64_t target_stride,
                                           const Mat2<A>& g) {
    const int64_t i0 = outer(p) + control_offset;
    const int64_t i1 = i0 + target_stride;

    const A r0 = to_acc(re[i0]), m0 = to_acc(im[i0]);
    const A r1 = to_acc(re[i1]), m1 = to_acc(im[i1]);

    re[i0] = from_acc<T>(g.re[0] * r0 - g.im[0] * m0 + g.re[1] * r1 - g.im[1] * m1);
    im[i0] = from_acc<T>(g.re[0] * m0 + g.im[0] * r0 + g.re[1] * m1 + g.im[1] * r1);
    re[i1] = from_acc<T>(g.re[2] * r0 - g.im[2] * m0 + g.re[3] * r1 - g.im[3] * m1);
    im[i1] = from_acc<T>(g.re[2] * m0 + g.im[2] * r0 + g.re[3] * m1 + g.im[3] * r1);
}

template <typename T, int K>
__global__ void rotation_kernel(T* __restrict__ real, T* __restrict__ imag,
                                const double* __restrict__ params, int n_params,
                                int slot, RotKind kind, QubitSet<K> qs,
                                int64_t control_offset, int64_t target_stride,
                                int n_qubits, int batch, int batch_offset) {
    using A = acc_t<T>;
    const auto outer = outer_layout<K>(qs, n_qubits);
    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    const int64_t off = int64_t(b) << n_qubits;

    const auto g = rotation<A>(kind,
                               static_cast<A>(params[int64_t(b) * n_params + slot]));

    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         p < qs.outer_size; p += step)
        apply_pair<T, A, K>(real + off, imag + off, outer, p, control_offset,
                            target_stride, g);
}

/// Controls pin their bits; this is the offset those pinned bits contribute.
template <int K>
int64_t pinned_offset(const QubitSet<K>& qs, const int* control_states, int target) {
    int64_t offset = 0;
    for (int i = 0, c = 0; i < K; ++i) {
        if (qs.qubit[i] == target) continue;
        if (control_states[c++]) offset |= qs.stride[i];
    }
    return offset;
}

dim3 grid_for(int64_t work, int batch) {
    const int64_t tiles = (work + kBlock - 1) / kBlock;
    return dim3(static_cast<int>(tiles < 1 ? 1 : (tiles > 65535 ? 65535 : tiles)), batch);
}

template <typename T, int K>
void launch_rotation(void* real, void* imag, const double* params, int n_params,
                     int slot, RotKind kind, const int* qubits,
                     const int* control_states, int target, int n_qubits, int batch,
                     cudaStream_t stream) {
    QubitSet<K> qs(qubits, n_qubits);
    // gridDim.y caps at kMaxGridY; slice the batch, kernel adds the offset.
    for (int off = 0; off < batch; off += kMaxGridY) {
        const int nb = batch - off < kMaxGridY ? batch - off : kMaxGridY;
        rotation_kernel<T, K><<<grid_for(qs.outer_size, nb), kBlock, 0, stream>>>(
            static_cast<T*>(real), static_cast<T*>(imag), params, n_params, slot, kind,
            qs, pinned_offset<K>(qs, control_states, target), int64_t(1) << target,
            n_qubits, batch, off);
    }
}

#define CUQML_BY_K(T, fn, ...)                \
    switch (k) {                              \
        case 1: fn<T, 1>(__VA_ARGS__); break; \
        case 2: fn<T, 2>(__VA_ARGS__); break; \
        case 3: fn<T, 3>(__VA_ARGS__); break; \
        case 4: fn<T, 4>(__VA_ARGS__); break; \
        case 5: fn<T, 5>(__VA_ARGS__); break; \
    }

}  // namespace

void apply_rotation(Storage storage, RotKind kind, void* real, void* imag,
                    const double* params, int n_params, int slot,
                    const int* qubits, const int* control_states, int target,
                    int k, int n_qubits, int batch, cudaStream_t stream) {
    with_storage(storage, [&](auto t) {
        using T = decltype(t);
        CUQML_BY_K(T, launch_rotation, real, imag, params, n_params, slot, kind, qubits,
                  control_states, target, n_qubits, batch, stream)
    });
}

void apply_masked_chain(Storage storage, void* real, void* imag, const double* mat_re,
                        const double* mat_im, const int* controls, const int* targets,
                        int n_gates, int n_qubits, int batch, cudaStream_t stream) {
    // One (c = 1, k = 1) dense call per gate. Consecutive pairs share qubits, so the
    // launches must not be reordered; issuing them on one stream is what serialises them.
    for (int i = 0; i < n_gates; ++i) {
        const int on[1] = {1};
        apply_dense(storage, real, imag, mat_re, mat_im, &targets[i], 1, &controls[i], on,
                    1, n_qubits, batch, stream);
    }
}

}  // namespace cuqml
