// The gradient half of the adjoint sweep.
//
// For a gate G(theta) between states, the parameter's gradient is
// Re<adj| dG/dtheta |state_before>. Only that needs a kernel: propagating the adjoint
// through the gate is G-dagger applied to a state, and for a rotation G†(theta) is
// G(-theta), so the forward primitives already cover it.
//
// A rotation's derivative is generated in registers from the same angle the gate used,
// exactly as the gate itself is. A diagonal layer's derivative is the layer times a
// per-edge weight, so every edge's gradient falls out of one pass over the output.

#include "backward.h"
#include "layout.cuh"
#include "precision.cuh"
#include "rotation.cuh"

namespace cuqml {
namespace {

constexpr int kBlock = 256;
constexpr int kMaxEdges = 8;

__device__ __forceinline__ double block_sum(double value) {
    __shared__ double scratch[kBlock / 32];
    __syncthreads();
    for (int off = 16; off; off >>= 1)
        value += __shfl_down_sync(0xffffffff, value, off);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    value = (threadIdx.x < (kBlock / 32)) ? scratch[threadIdx.x] : 0.0;
    if (warp == 0)
        for (int off = (kBlock / 64); off; off >>= 1)
            value += __shfl_down_sync(0xffffffff, value, off);
    return value;
}

// `Propagate` folds the adjoint's own step into this pass. The sweep has to do both --
// take the gradient against the adjoint, then carry the adjoint back through `G†` -- and
// the amplitudes are the same either way, so doing them separately reads the adjoint pair
// twice. `adj` is `const` when the flag is off, which is what keeps the read-only form
// available to callers that only want the gradient.
template <typename T, int K, bool Propagate>
__global__ void rotation_grad_kernel(
    const T* __restrict__ sr, const T* __restrict__ si,
    T* __restrict__ ar, T* __restrict__ ai,
    const double* __restrict__ params, int n_params, int slot, RotKind kind,
    QubitSet<K> qs, int64_t control_offset, int64_t target_stride,
    double* __restrict__ partials, int n_qubits, int batch, int batch_offset) {
    using A = acc_t<T>;
    const auto outer = outer_layout<K>(qs, n_qubits);
    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    const int64_t off = int64_t(b) << n_qubits;

    const A theta = static_cast<A>(params[int64_t(b) * n_params + slot]);
    const auto d = rotation_derivative<A>(kind, theta);
    // G†(theta) = G(-theta), so the adjoint's step needs no separate definition.
    const auto g = Propagate ? rotation<A>(kind, -theta) : Mat2<A>{};

    // In the state's own accumulator; only the cross-block reduction is double.
    A acc = A(0);
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         p < qs.outer_size; p += step) {
        const int64_t i0 = outer(p) + control_offset;
        const int64_t i1 = i0 + target_stride;

        const A x0r = to_acc(sr[off + i0]), x0i = to_acc(si[off + i0]);
        const A x1r = to_acc(sr[off + i1]), x1i = to_acc(si[off + i1]);
        const A a0r = to_acc(ar[off + i0]), a0i = to_acc(ai[off + i0]);
        const A a1r = to_acc(ar[off + i1]), a1i = to_acc(ai[off + i1]);

        // (dG/dtheta) applied to the state pair, then Re<adj|.>
        const A y0r = d.re[0] * x0r - d.im[0] * x0i + d.re[1] * x1r - d.im[1] * x1i;
        const A y0i = d.re[0] * x0i + d.im[0] * x0r + d.re[1] * x1i + d.im[1] * x1r;
        const A y1r = d.re[2] * x0r - d.im[2] * x0i + d.re[3] * x1r - d.im[3] * x1i;
        const A y1i = d.re[2] * x0i + d.im[2] * x0r + d.re[3] * x1i + d.im[3] * x1r;
        acc += a0r * y0r + a0i * y0i + a1r * y1r + a1i * y1i;

        if constexpr (Propagate) {   // the gradient above already consumed the old values
            ar[off + i0] = from_acc<T>(g.re[0] * a0r - g.im[0] * a0i
                                     + g.re[1] * a1r - g.im[1] * a1i);
            ai[off + i0] = from_acc<T>(g.re[0] * a0i + g.im[0] * a0r
                                     + g.re[1] * a1i + g.im[1] * a1r);
            ar[off + i1] = from_acc<T>(g.re[2] * a0r - g.im[2] * a0i
                                     + g.re[3] * a1r - g.im[3] * a1i);
            ai[off + i1] = from_acc<T>(g.re[2] * a0i + g.im[2] * a0r
                                     + g.re[3] * a1i + g.im[3] * a1r);
        }
    }
    const double total = block_sum(acc);
    if (threadIdx.x == 0) partials[int64_t(b) * gridDim.x + blockIdx.x] = total;
}

struct Edges {
    int q0[kMaxEdges];
    int q1[kMaxEdges];
    int count;
};

// `NE` is a compile-time bucket for the edge count, not a limit: the accumulator is a
// per-thread array, and indexing it through a runtime bound puts it in local memory --
// every accumulate becoming a round-trip to global. With the bound fixed at compile time
// the indices fold away and it stays in registers, so a one-edge layer pays for one
// accumulator rather than for the maximum.
template <typename T, DiagKind Kind, int NE>
__global__ void diagonal_grad_kernel(
    const T* __restrict__ sr, const T* __restrict__ si,
    const T* __restrict__ ar, const T* __restrict__ ai, Edges e,
    double* __restrict__ partials, int n_qubits, int batch, int batch_offset) {
    const int64_t dim = int64_t(1) << n_qubits;
    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    const int64_t off = int64_t(b) * dim;

    // Per-element work in fp32: a double multiply-add per amplitude costs many times a
    // float one on hardware with a low double-precision ratio, and an fp32 state has
    // nothing to gain from it. The cross-warp reduction below still runs in double, where
    // it is one value per thread rather than one per amplitude.
    using A = acc_t<T>;
    A acc[NE];
    CUTE_UNROLL
    for (int j = 0; j < NE; ++j) acc[j] = A(0);

    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < dim; k += step) {
        // dG/dtheta_e = i * w_e * G, so against the layer OUTPUT the gradient is
        // w_e * Im(conj(adj) psi).
        const A cross = to_acc(ai[off + k]) * to_acc(sr[off + k])
                      - to_acc(ar[off + k]) * to_acc(si[off + k]);
        CUTE_UNROLL
        for (int j = 0; j < NE; ++j) {
            if (j >= e.count) break;
            const int b0 = int((k >> e.q0[j]) & 1);
            const int b1 = int((k >> e.q1[j]) & 1);
            if constexpr (Kind == DiagKind::rzz)
                acc[j] += ((b0 ^ b1) ? A(0.5) : A(-0.5)) * cross;
            else if (b0 & b1)
                acc[j] += cross;
        }
    }
    CUTE_UNROLL
    for (int j = 0; j < NE; ++j) {
        if (j >= e.count) break;
        const double total = block_sum(acc[j]);
        if (threadIdx.x == 0)
            partials[(int64_t(b) * gridDim.x + blockIdx.x) * e.count + j] = total;
    }
}

template <typename T, int K, bool Propagate>
void launch_rotation_grad(const void* sr, const void* si, void* ar, void* ai,
                          const double* params, int n_params, int slot, RotKind kind,
                          const int* qubits, const int* control_states, int target,
                          double* partials, int blocks, int n_qubits, int batch,
                          cudaStream_t stream) {
    QubitSet<K> qs(qubits, n_qubits);
    int64_t control_offset = 0;
    for (int i = 0, c = 0; i < K; ++i) {
        if (qs.qubit[i] == target) continue;
        if (control_states[c++]) control_offset |= qs.stride[i];
    }
    // gridDim.y stops at kMaxGridY, so a batch past it is launched in slices and the
    // kernel adds the slice offset back. One trip for anything at or under the cap.
    for (int off = 0; off < batch; off += kMaxGridY) {
        const int ny = batch - off < kMaxGridY ? batch - off : kMaxGridY;
        rotation_grad_kernel<T, K, Propagate>
            <<<dim3(blocks, ny), kBlock, 0, stream>>>(
                static_cast<const T*>(sr), static_cast<const T*>(si),
                static_cast<T*>(ar), static_cast<T*>(ai), params, n_params,
                slot, kind, qs, control_offset, int64_t(1) << target, partials, n_qubits,
                batch, off);
    }
}

#define CUQML_BY_K(T, fn, P, ...)                \
    switch (k) {                                 \
        case 1: fn<T, 1, P>(__VA_ARGS__); break; \
        case 2: fn<T, 2, P>(__VA_ARGS__); break; \
        case 3: fn<T, 3, P>(__VA_ARGS__); break; \
        case 4: fn<T, 4, P>(__VA_ARGS__); break; \
        case 5: fn<T, 5, P>(__VA_ARGS__); break; \
    }

}  // namespace

void rotation_gradient(Storage storage, RotKind kind, const void* state_real,
                       const void* state_imag, void* adj_real, void* adj_imag,
                       const double* params, int n_params, int slot,
                       const int* qubits, const int* control_states, int target, int k,
                       bool propagate, double* partials, int blocks, int n_qubits,
                       int batch, cudaStream_t stream) {
#define CUQML_ROT_GRAD(T, P)                                                            \
    CUQML_BY_K(T, launch_rotation_grad, P, state_real, state_imag, adj_real, adj_imag,  \
              params, n_params, slot, kind, qubits, control_states, target,            \
              partials, blocks, n_qubits, batch, stream)

    with_storage(storage, [&](auto t) {
        using T = decltype(t);
        if (propagate) { CUQML_ROT_GRAD(T, true); }
        else           { CUQML_ROT_GRAD(T, false); }
    });
#undef CUQML_ROT_GRAD
}

void diagonal_gradient(Storage storage, DiagKind kind, const void* state_real,
                       const void* state_imag, const void* adj_real,
                       const void* adj_imag, const int* q0, const int* q1, int n_edges,
                       double* partials, int blocks, int n_qubits, int batch,
                       cudaStream_t stream) {
    Edges e;
    e.count = n_edges < kMaxEdges ? n_edges : kMaxEdges;
    for (int i = 0; i < e.count; ++i) {
        e.q0[i] = q0[i];
        e.q1[i] = q1[i];
    }
#define CUQML_DIAG_GRAD(KIND, NE)                                              \
    diagonal_grad_kernel<T, KIND, NE><<<dim3(blocks, ny), kBlock, 0, stream>>>(     \
        static_cast<const T*>(state_real),                                    \
        static_cast<const T*>(state_imag),                                    \
        static_cast<const T*>(adj_real),                                      \
        static_cast<const T*>(adj_imag), e, partials, n_qubits, batch, off)

#define CUQML_DIAG_GRAD_BY_COUNT(KIND)                     \
    if (e.count <= 1)      CUQML_DIAG_GRAD(KIND, 1);       \
    else if (e.count <= 2) CUQML_DIAG_GRAD(KIND, 2);       \
    else if (e.count <= 4) CUQML_DIAG_GRAD(KIND, 4);       \
    else                   CUQML_DIAG_GRAD(KIND, kMaxEdges)

    // gridDim.y stops at kMaxGridY, so a batch past it is launched in slices and the
    // kernel adds the slice offset back. One trip for anything at or under the cap.
    with_storage(storage, [&](auto t) {
        using T = decltype(t);
        for (int off = 0; off < batch; off += kMaxGridY) {
            const int ny = batch - off < kMaxGridY ? batch - off : kMaxGridY;
            if (kind == DiagKind::rzz) { CUQML_DIAG_GRAD_BY_COUNT(DiagKind::rzz); }
            else                       { CUQML_DIAG_GRAD_BY_COUNT(DiagKind::cphase); }
        }
    });

#undef CUQML_DIAG_GRAD_BY_COUNT
#undef CUQML_DIAG_GRAD
}

int max_gradient_edges() { return kMaxEdges; }

}  // namespace cuqml
