// Apply a diagonal phase to the whole state.
//
// Diagonal gates commute, so a whole run of them collapses into one phase per amplitude
// and one pass over the state, however many edges it holds. Each edge contributes
// ±theta/2 for RZZ, or theta when both qubits are |1> for CPHASE.
//
// Kept apart from the dense primitive on purpose: this is O(1) work per amplitude, and
// expressing it as a 2^K matrix would read 2^K times the memory for the same answer.

#include "diagonal.h"
#include "layout.cuh"
#include "precision.cuh"

namespace cuqml {

namespace {

constexpr int kBlock = 256;
constexpr int kMaxEdges = 64;

struct Edges {
    int q0[kMaxEdges];
    int q1[kMaxEdges];
    int slot[kMaxEdges];   // column of `params` holding this edge's angle
    int count;
};

}  // namespace

template <typename T, DiagKind Kind>
__global__ void diagonal_kernel(T* __restrict__ real, T* __restrict__ imag,
                                const double* __restrict__ params, int n_params,
                                Edges e, int n_qubits, int batch,
                                int batch_offset) {
    using A = acc_t<T>;

    const int64_t dim = int64_t(1) << n_qubits;
    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    T* re = real + int64_t(b) * dim;
    T* im = imag + int64_t(b) * dim;
    const double* p = params + int64_t(b) * n_params;

    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < dim; k += step) {
        A phase = A(0);
        for (int j = 0; j < e.count; ++j) {
            const int b0 = int((k >> e.q0[j]) & 1);
            const int b1 = int((k >> e.q1[j]) & 1);
            const A theta = static_cast<A>(p[e.slot[j]]);
            if constexpr (Kind == DiagKind::rzz) {
                // exp(-i gamma/2 Z Z): the sign is the parity of the two bits.
                phase += (b0 ^ b1) ? theta * A(0.5) : -theta * A(0.5);
            } else {
                phase += (b0 & b1) ? theta : A(0);
            }
        }
        A s, c;
        sincos_accurate(phase, &s, &c);

        const A r = to_acc(re[k]), m = to_acc(im[k]);
        re[k] = from_acc<T>(r * c - m * s);
        im[k] = from_acc<T>(r * s + m * c);
    }
}

void apply_diagonal(Storage storage, DiagKind kind, void* real, void* imag,
                    const double* params, int n_params,
                    const int* q0, const int* q1, const int* slots, int n_edges,
                    int n_qubits, int batch, cudaStream_t stream) {
    Edges e;
    e.count = n_edges < kMaxEdges ? n_edges : kMaxEdges;
    for (int i = 0; i < e.count; ++i) {
        e.q0[i] = q0[i];
        e.q1[i] = q1[i];
        e.slot[i] = slots[i];
    }

    const int64_t dim = int64_t(1) << n_qubits;
    const int64_t tiles = (dim + kBlock - 1) / kBlock;
    const int grid = static_cast<int>(tiles > 65535 ? 65535 : (tiles < 1 ? 1 : tiles));

    // gridDim.y stops at kMaxGridY, so a batch past it is launched in slices and the
    // kernel adds the slice offset back. One trip for anything at or under the cap.
    with_storage(storage, [&](auto t) {
        using T = decltype(t);
        for (int off = 0; off < batch; off += kMaxGridY) {
            const int ny = batch - off < kMaxGridY ? batch - off : kMaxGridY;
            if (kind == DiagKind::rzz) {
                diagonal_kernel<T, DiagKind::rzz><<<dim3(grid, ny), kBlock, 0, stream>>>(
                    static_cast<T*>(real), static_cast<T*>(imag), params,
                    n_params, e, n_qubits, batch, off);
            } else {
                diagonal_kernel<T, DiagKind::cphase><<<dim3(grid, ny), kBlock, 0,
                                                       stream>>>(
                    static_cast<T*>(real), static_cast<T*>(imag), params,
                    n_params, e, n_qubits, batch, off);
            }
        }
    });
}

int max_diagonal_edges() { return kMaxEdges; }

}  // namespace cuqml
