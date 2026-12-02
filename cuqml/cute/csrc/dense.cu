// Apply a dense 2^K x 2^K complex matrix to K qubits, under C controls.
//
// One kernel for every shape the engine applies from a GIVEN matrix. A fixed or
// parametric single-qubit gate is (C=0, K=1); any two-qubit gate is (C=0, K=2); CNOT, CY
// and CH are (C=1, K=1); CCX and CCZ are (C=2, K=1); a custom unitary under controls is
// (C>0, K>1). Splitting these into a "dense" and a "masked" primitive meant two
// implementations of one access pattern, and neither could express the last case.
//
// The three index spaces all come from layout.cuh:
//
//   outer   the 2^(n-C-K) untouched combinations of every qubit the gate names
//   pinned  the constant offset the controls contribute, since their bits cannot move
//   target  the 2^K amplitudes the matrix mixes, at strides 2^q
//
// so a block's amplitudes are `outer(p) + control_offset + target(j)`, and C = 0 reduces
// to exactly the uncontrolled walk.

#include <cstdlib>

#include "dense.h"
#include "layout.cuh"
#include "precision.cuh"

namespace cuqml {

// The gate, passed by value: small enough for kernel parameter space, and it keeps the
// launch free of any host-to-device copy.
template <int K, typename A>
struct DenseMat {
    static constexpr int D = 1 << K;
    A re[D * D];
    A im[D * D];
};

template <typename T, int C, int K>
__global__ void dense_kernel(T* __restrict__ real, T* __restrict__ imag,
                             DenseMat<K, acc_t<T>> g,
                             QubitSet<C + K> all, QubitSet<K> targets,
                             int64_t control_offset, int n_qubits, int batch,
                             int batch_offset) {
    using A = acc_t<T>;
    constexpr int D = 1 << K;

    const auto tgt = target_layout<K>(targets);
    const auto outer = outer_layout<C + K>(all, n_qubits);
    const int64_t dim = int64_t(1) << n_qubits;

    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    T* re = real + int64_t(b) * dim;
    T* im = imag + int64_t(b) * dim;

    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         p < all.outer_size; p += step) {
        const int64_t base = outer(p) + control_offset;

        A xr[D], xi[D];
        CUTE_UNROLL
        for (int j = 0; j < D; ++j) {
            const int64_t o = base + tgt(j);
            xr[j] = to_acc(re[o]);
            xi[j] = to_acc(im[o]);
        }

        // Into temporaries: every output amplitude reads every input one.
        A yr[D], yi[D];
        CUTE_UNROLL
        for (int i = 0; i < D; ++i) {
            A ar = A(0), ai = A(0);
            CUTE_UNROLL
            for (int j = 0; j < D; ++j) {
                const A gr = g.re[i * D + j], gi = g.im[i * D + j];
                ar += gr * xr[j] - gi * xi[j];
                ai += gr * xi[j] + gi * xr[j];
            }
            yr[i] = ar;
            yi[i] = ai;
        }

        CUTE_UNROLL
        for (int j = 0; j < D; ++j) {
            const int64_t o = base + tgt(j);
            re[o] = from_acc<T>(yr[j]);
            im[o] = from_acc<T>(yi[j]);
        }
    }
}

namespace {

constexpr int kBlock = 256;

template <typename T, int C, int K>
void launch(void* real, void* imag, const double* mat_re, const double* mat_im,
            const int* targets, const int* controls, const int* control_states,
            int n_qubits, int batch, cudaStream_t stream) {
    using A = acc_t<T>;
    constexpr int D = 1 << K;

    DenseMat<K, A> g{};
    for (int i = 0; i < D * D; ++i) {
        g.re[i] = static_cast<A>(mat_re[i]);
        g.im[i] = static_cast<A>(mat_im[i]);
    }

    // The union, ascending: outer_layout complements every qubit the gate names, controls
    // included, so a control's bit is never walked over.
    int merged[C + K];
    for (int i = 0, ci = 0, ti = 0; i < C + K; ++i) {
        const bool take_c = ci < C && (ti >= K || controls[ci] < targets[ti]);
        merged[i] = take_c ? controls[ci++] : targets[ti++];
    }

    int64_t control_offset = 0;
    for (int i = 0; i < C; ++i)
        if (control_states[i]) control_offset |= int64_t(1) << controls[i];

    QubitSet<C + K> all(merged, n_qubits);
    QubitSet<K> tgt(targets, n_qubits);

    const int64_t tiles = (all.outer_size + kBlock - 1) / kBlock;
    const int grid = static_cast<int>(tiles < 1 ? 1 : (tiles > 65535 ? 65535 : tiles));
    // gridDim.y stops at kMaxGridY, so a batch past it is launched in slices and the
    // kernel adds the slice offset back. One trip for anything at or under the cap.
    for (int off = 0; off < batch; off += kMaxGridY) {
        const int ny = batch - off < kMaxGridY ? batch - off : kMaxGridY;
        dense_kernel<T, C, K><<<dim3(grid, ny), kBlock, 0, stream>>>(
            static_cast<T*>(real), static_cast<T*>(imag), g, all, tgt, control_offset,
            n_qubits, batch, off);
    }
}

// The instantiated (K, C) set. K = 1 and 2 carry controls, which is every controlled gate
// the engine emits plus a custom 1Q/2Q unitary under controls; K = 3 and 4 are
// uncontrolled only. Anything outside raises by name in the binding rather than silently
// finding no kernel -- widening the set is one line here and one there.
template <typename T>
bool launch_by_shape(int k, int c, void* real, void* imag, const double* mat_re,
                     const double* mat_im, const int* targets, const int* controls,
                     const int* control_states, int n_qubits, int batch,
                     cudaStream_t stream) {
#define CUQML_CASE(KK, CC)                                                            \
    if (k == (KK) && c == (CC)) {                                                     \
        launch<T, CC, KK>(real, imag, mat_re, mat_im, targets, controls,              \
                          control_states, n_qubits, batch, stream);                   \
        return true;                                                                  \
    }
    CUQML_CASE(1, 0) CUQML_CASE(1, 1) CUQML_CASE(1, 2) CUQML_CASE(1, 3) CUQML_CASE(1, 4)
    CUQML_CASE(2, 0) CUQML_CASE(2, 1) CUQML_CASE(2, 2) CUQML_CASE(2, 3) CUQML_CASE(2, 4)
    CUQML_CASE(3, 0) CUQML_CASE(4, 0)
#undef CUQML_CASE
    return false;
}

}  // namespace

bool dense_shape_supported(int k, int c) {
    if (k == 1 || k == 2) return c >= 0 && c <= 4;   // every controlled gate, and a
    if (k == 3 || k == 4) return c == 0;             // custom 1Q/2Q under controls
    return false;
}

void apply_dense(Storage storage, void* real, void* imag,
                 const double* mat_re, const double* mat_im,
                 const int* targets, int k,
                 const int* controls, const int* control_states, int c,
                 int n_qubits, int batch, cudaStream_t stream) {
    // The caller checks dense_shape_supported first and raises by name; reaching here
    // with an uninstantiated shape would be a silent no-op, so say so instead.
    bool launched = false;
    with_storage(storage, [&](auto t) {
        launched = launch_by_shape<decltype(t)>(k, c, real, imag, mat_re, mat_im, targets,
                                                controls, control_states, n_qubits, batch,
                                                stream);
    });
    if (!launched) std::abort();
}

void apply_dense_layer(Storage storage, void* real, void* imag, const double* gates,
                       const int* active, int n_active, int n_qubits, int batch,
                       cudaStream_t stream) {
    with_storage(storage, [&](auto t) {
        for (int i = 0; i < n_active; ++i) {
            const int q = active[i];
            const double* g = gates + int64_t(q) * 8;
            const double re[4] = {g[0], g[2], g[4], g[6]};
            const double im[4] = {g[1], g[3], g[5], g[7]};
            launch<decltype(t), 0, 1>(real, imag, re, im, &q, nullptr, nullptr, n_qubits,
                                      batch, stream);
        }
    });
}

}  // namespace cuqml
