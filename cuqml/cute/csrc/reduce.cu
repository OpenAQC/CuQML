// Expectation values: weighted sums over the state.
//
// An observable here is a weight per amplitude and a sum: <X_q> or <Y_q> reads its weight
// from the partner amplitude across one qubit. A Z string needs no kernel of its own: it
// is cute_measure.cu's general Pauli pass at `flip = 0`, so it is not duplicated here.
//
// Each launch writes per-block partials rather than a finished sum. A float atomicAdd
// would reorder between runs and make the last digits move; a deterministic tree does
// not, and expectation values feed gradients.

#include "layout.cuh"
#include "precision.cuh"
#include "reduce.h"

namespace cuqml {
namespace {

constexpr int kBlock = 256;
constexpr int kMaxBlocks = 1024;

/// Sum `value` across the block, leaving the total in thread 0.
///
/// Safe to call repeatedly: the leading barrier keeps a later call from overwriting the
/// scratch a previous one is still reading.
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

template <typename T>
__global__ void pauli_kernel(const T* __restrict__ real, const T* __restrict__ imag,
                             QubitSet<1> qs, bool is_y, double* __restrict__ partials,
                             int n_qubits, int batch, int batch_offset) {
    const auto outer = outer_layout<1>(qs, n_qubits);
    const int64_t dim = int64_t(1) << n_qubits;
    const int b = blockIdx.y + batch_offset;
    if (b >= batch) return;
    const T* re = real + int64_t(b) * dim;
    const T* im = imag + int64_t(b) * dim;

    // <X> = 2 Re(conj(a0) a1), <Y> = 2 Im(conj(a0) a1): one term per amplitude pair.
    double acc = 0.0;
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < qs.outer_size;
         p += step) {
        const int64_t i0 = outer(p), i1 = i0 + qs.stride[0];
        const double r0 = double(to_acc(re[i0])), m0 = double(to_acc(im[i0]));
        const double r1 = double(to_acc(re[i1])), m1 = double(to_acc(im[i1]));
        acc += is_y ? 2.0 * (r0 * m1 - m0 * r1) : 2.0 * (r0 * r1 + m0 * m1);
    }
    const double total = block_sum(acc);
    if (threadIdx.x == 0) partials[int64_t(b) * gridDim.x + blockIdx.x] = total;
}

int blocks_for(int64_t work) {
    const int64_t tiles = (work + kBlock - 1) / kBlock;
    return static_cast<int>(tiles < 1 ? 1 : (tiles > kMaxBlocks ? kMaxBlocks : tiles));
}

// Every row summed in double and in the same order on every run, so a row of thousands
// of blocks keeps its digits. A short row gets one warp: its lanes stride over the row and
// shuffle the sum down.
template <typename P>
__global__ void fold_kernel(const P* __restrict__ partials, P* __restrict__ out,
                            int64_t rows, int blocks, bool accumulate) {
    const int64_t row = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;   // the whole warp shares `row`, so the shuffles stay full
    const P* src = partials + row * blocks;
    double acc = 0.0;
    for (int k = lane; k < blocks; k += 32) acc += src[k];
    for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) out[row] = accumulate ? out[row] + P(acc) : P(acc);
}

// A long row -- a big state cut into thousands of blocks -- gets a whole block, because
// a warp alone would walk it serially while the rest of the GPU sat idle: measured 29 us
// for 20 rows of 8192 at n=22, against the 2-3 the work takes.
template <typename P>
__global__ void fold_long_kernel(const P* __restrict__ partials, P* __restrict__ out,
                                 int blocks, bool accumulate) {
    const P* src = partials + int64_t(blockIdx.x) * blocks;
    double acc = 0.0;
    for (int k = threadIdx.x; k < blocks; k += kBlock) acc += src[k];
    acc = block_sum(acc);
    if (threadIdx.x == 0)
        out[blockIdx.x] = accumulate ? out[blockIdx.x] + P(acc) : P(acc);
}

template <typename P>
void fold(const P* partials, P* out, int64_t rows, int blocks, bool accumulate,
          cudaStream_t stream) {
    if (rows == 0) return;
    if (blocks > kBlock) {
        fold_long_kernel<P><<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            partials, out, blocks, accumulate);
        return;
    }
    const int64_t warps_per_block = kBlock / 32;
    const int64_t grid = (rows + warps_per_block - 1) / warps_per_block;
    fold_kernel<P><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(partials, out, rows,
                                                                        blocks, accumulate);
}

}  // namespace

int reduction_blocks(int n_qubits) { return blocks_for(int64_t(1) << n_qubits); }

void fold_partials(const float* partials, float* out, int64_t rows, int blocks,
                   bool accumulate, cudaStream_t stream) {
    fold(partials, out, rows, blocks, accumulate, stream);
}

void fold_partials(const double* partials, double* out, int64_t rows, int blocks,
                   bool accumulate, cudaStream_t stream) {
    fold(partials, out, rows, blocks, accumulate, stream);
}

void expectation_pauli(Storage storage, const void* real, const void* imag, int qubit,
                       bool is_y, double* partials, int blocks, int n_qubits, int batch,
                       cudaStream_t stream) {
    QubitSet<1> qs(&qubit, n_qubits);
    const int grid = blocks;
    // gridDim.y stops at kMaxGridY, so a batch past it is launched in slices and the
    // kernel adds the slice offset back. One trip for anything at or under the cap.
    with_storage(storage, [&](auto t) {
        using T = decltype(t);
        for (int off = 0; off < batch; off += kMaxGridY) {
            const int ny = batch - off < kMaxGridY ? batch - off : kMaxGridY;
            pauli_kernel<T><<<dim3(grid, ny), kBlock, 0, stream>>>(
                static_cast<const T*>(real), static_cast<const T*>(imag), qs, is_y,
                partials, n_qubits, batch, off);
        }
    });
}

}  // namespace cuqml
