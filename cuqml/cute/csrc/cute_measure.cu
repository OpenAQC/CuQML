// CuTe measurement / probability kernels for cuqml.
//
// Area key: `measure`.  This translation unit is self-contained: it
// duplicates the handful of tiny __device__ helpers it needs rather than
// linking against cute_kernels.cu.  Expose it through `register_measure`.
//
// Kernels here: the general Pauli string -- any X/Y/Z mixture in one pass, forward
// and adjoint, which is every observable term autograd.py measures except a lone X or
// Y.  An all-Z string is its `flip = 0` case.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include "cuqml_device.cuh"
#include "layout.cuh"   // kMaxGridY

// NOTE: no <cute/tensor.hpp> here.  Every kernel below is a flat 1-D
// bandwidth-bound reduction over a contiguous (batch, 2^n) buffer; CuTe's
// layout algebra buys nothing and only costs compile time.

namespace cuqml_measure {

// ====================================================================
// Duplicated helpers (kept static — do NOT link against cute_kernels.cu)
// ====================================================================

// Always launch on the current stream.  Launching on the legacy default
// stream makes these kernels silently return 0.0 when the caller runs on
// a side stream, and produces empty CUDA graphs under capture.
#define CUQML_STREAM at::cuda::getCurrentCUDAStream()

// The two storage types, fp32 and fp64.  Shaped like AT_DISPATCH so the kernel bodies
// below keep naming `scalar_t`, but it refuses any other dtype rather than
// instantiating a precision cuqml does not support.  The kernels compute in
// `scalar_t` itself: float arithmetic on a float state, double on a double one.
#define CUQML_DISPATCH_STATE(SCALAR_TYPE, NAME, ...)                        \
    do {                                                                   \
        if ((SCALAR_TYPE) == at::kDouble) {                                \
            using scalar_t = double;                                       \
            __VA_ARGS__;                                                   \
        } else {                                                           \
            TORCH_CHECK((SCALAR_TYPE) == at::kFloat, NAME,                 \
                        ": the state must be float32 or float64, got ",    \
                        SCALAR_TYPE);                                      \
            using scalar_t = float;                                        \
            __VA_ARGS__;                                                   \
        }                                                                  \
    } while (0)

template <typename A>
__device__ __forceinline__ A warp_reduce_sum_m(A val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

// In-place buffers are NOT upcast here: the adjoint kernels are templated
// on the storage dtype and read-modify-write through the caller's tensor,
// so we only TORCH_CHECK contiguity (a `.contiguous()` copy would silently
// discard the accumulation).

// Block-wide reduction of `val` into smem; returns the block sum in
// thread 0 (garbage elsewhere).  BLOCK must be a multiple of 32.
template <int BLOCK, typename A>
__device__ __forceinline__ A block_reduce_sum_m(A val, A *smem) {
    constexpr int NUM_WARPS = BLOCK / 32;
    int tid = threadIdx.x;
    A w = warp_reduce_sum_m(val);
    if ((tid & 31) == 0) smem[tid >> 5] = w;
    __syncthreads();
    A out = A(0);
    if (tid < 32) {
        A v = (tid < NUM_WARPS) ? smem[tid] : A(0);
        out = warp_reduce_sum_m(v);
    }
    __syncthreads();  // smem reuse across chunk iterations
    return out;
}

static constexpr int CUQML_BLOCK = 256;
static constexpr int CUQML_MAX_BLOCKS = 256;   // cap on state-dim grid
static constexpr int CUQML_TERM_CHUNK = 8;     // Pauli terms per pass

static inline int grid_for(int64_t n) {
    int64_t g = (n + CUQML_BLOCK - 1) / CUQML_BLOCK;
    if (g > CUQML_MAX_BLOCKS) g = CUQML_MAX_BLOCKS;
    if (g < 1) g = 1;
    return (int)g;
}

// ====================================================================
// General Pauli string: one pass over the state, any X/Y/Z mixture
// ====================================================================
//
// A Pauli string is three integers.  P|j> = c(j) |j ^ flip> with
//
//     flip   bits carrying X or Y   -- which amplitude pairs with which
//     phase  bits carrying Y or Z   -- the (-1) factor, an index parity
//     ny     number of Y factors    -- the i**ny factor, needed only mod 4
//
//     c(j) = i**ny * (-1)**popcount(j & phase)
//
// so  <P> = sum_i conj(psi_i) c(i ^ flip) psi_{i ^ flip}.  Writing j = i ^ flip,
// u = re_i re_j + im_i im_j and v = re_i im_j - im_i re_j, the real part is
// s*u, -s*v, -s*u, s*v for ny = 0, 1, 2, 3, with s the (-1) factor at j.
//
// Terms sharing `flip` read the SAME amplitude pairs and differ only in register
// arithmetic, so one launch carries a chunk of them -- an XX and a YY on the same
// wires cost one pass, not two.
//
// PAIRS, NOT INDICES.  The contributions from i and i^flip are equal for every ny
// (their (-1) factors differ by (-1)**ny, and so does the sign of v), so iterating
// only the indices whose lowest `flip` bit is 0 and doubling reads each amplitude
// once instead of twice.  That is the difference between ~2 sweeps and ~4.

__device__ __forceinline__ int64_t cuqml_insert_zero(int64_t c, int bit) {
    const int64_t low = c & ((1LL << bit) - 1);
    return ((c >> bit) << (bit + 1)) | low;
}

// Real part of conj(psi_i) * i**ny * psi_j, before the (-1) factor.
template <typename A>
__device__ __forceinline__ A cuqml_pauli_real(A ri, A ii, A rj, A ij, int ny) {
    const A u = ri * rj + ii * ij;
    const A v = ri * ij - ii * rj;
    switch (ny) {
        case 0:  return  u;
        case 1:  return -v;
        case 2:  return -u;
        default: return  v;
    }
}

template <typename scalar_t, int BLOCK, int TC>
__global__ void pauli_expect_kernel(
    const scalar_t *__restrict__ real_ptr,
    const scalar_t *__restrict__ imag_ptr,
    const int64_t *__restrict__ phases,
    const int32_t *__restrict__ nys,
    scalar_t *__restrict__ partials,  // (batch, n_terms, num_blocks)
    int64_t flip, int lowbit, int64_t work, int64_t dim,
    int n_terms, int num_blocks,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    const int t0 = blockIdx.z * TC;
    const int64_t off = (int64_t)b * dim;
    const bool paired = (flip != 0);

    int64_t ph[TC];
    int ny[TC];
    #pragma unroll
    for (int j = 0; j < TC; ++j) {
        const int t = t0 + j;
        ph[j] = (t < n_terms) ? phases[t] : 0;
        ny[j] = (t < n_terms) ? nys[t] : 0;
    }

    using A = scalar_t;
    A acc[TC];
    #pragma unroll
    for (int j = 0; j < TC; ++j) acc[j] = A(0);

    const int64_t stride = (int64_t)gridDim.x * BLOCK;
    for (int64_t c = (int64_t)blockIdx.x * BLOCK + threadIdx.x;
         c < work; c += stride) {
        const int64_t i = paired ? cuqml_insert_zero(c, lowbit) : c;
        const int64_t j = i ^ flip;
        const A ri = real_ptr[off + i];
        const A ii = imag_ptr[off + i];
        // Same address as i when flip == 0, and the compiler cannot prove it -- so
        // predicate rather than let a diagonal term issue four loads for two values.
        const A rj = paired ? A(real_ptr[off + j]) : ri;
        const A ij = paired ? A(imag_ptr[off + j]) : ii;
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const A s = A(1) - A(2) * A(__popcll(j & ph[t]) & 1);
            acc[t] += s * cuqml_pauli_real(ri, ii, rj, ij, ny[t]);
        }
    }

    const A scale = paired ? A(2) : A(1);
    __shared__ A smem[BLOCK / 32];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        const A sum = block_reduce_sum_m<BLOCK>(acc[t], smem);
        if (threadIdx.x == 0 && (t0 + t) < n_terms) {
            partials[((int64_t)b * n_terms + (t0 + t)) * num_blocks + blockIdx.x]
                = scale * sum;
        }
    }
}

// Returns (batch, n_terms) raw sums at the state's dtype; coefficients are NOT applied.
torch::Tensor expectation_pauli(
    torch::Tensor real, torch::Tensor imag,
    int64_t flip, torch::Tensor phases, torch::Tensor nys, int n_qubits
) {
    CUQML_DEVICE_GUARD(real);
    TORCH_CHECK(real.is_cuda() && imag.is_cuda(), "expectation_pauli: CUDA only");
    TORCH_CHECK(real.dim() == 2, "expectation_pauli: expected (batch, 2^n) state");
    auto r = real.contiguous();
    auto i = imag.contiguous();
    auto ph = phases.to(real.device(), torch::kInt64).contiguous();
    auto ny = nys.to(real.device(), torch::kInt32).contiguous();

    const int batch = (int)r.size(0);
    const int64_t dim = 1LL << n_qubits;
    TORCH_CHECK(r.size(1) == dim, "expectation_pauli: state dim != 2^n_qubits");
    TORCH_CHECK(flip >= 0 && flip < dim, "expectation_pauli: flip mask out of range");
    const int n_terms = (int)ph.numel();
    auto out = torch::zeros({batch, std::max(n_terms, 1)}, r.options());
    if (n_terms == 0) return out;

    // Half the indices when there is a partner to pair with, all of them otherwise.
    const int lowbit = (flip != 0) ? (int)__builtin_ctzll((unsigned long long)flip) : 0;
    const int64_t work = (flip != 0) ? (dim >> 1) : dim;

    const int num_blocks = grid_for(work);
    const int n_chunks = (n_terms + CUQML_TERM_CHUNK - 1) / CUQML_TERM_CHUNK;
    auto partials = torch::empty({batch, n_terms, num_blocks}, r.options());

    // gridDim.y caps at cuqml::kMaxGridY; slice the batch, kernel adds the offset.
    for (int off = 0; off < batch; off += cuqml::kMaxGridY) {
    const int nb = batch - off < cuqml::kMaxGridY ? batch - off : cuqml::kMaxGridY;
    CUQML_DISPATCH_STATE(r.scalar_type(), "expectation_pauli", {
            pauli_expect_kernel<scalar_t, CUQML_BLOCK, CUQML_TERM_CHUNK>
                <<<dim3(num_blocks, nb, n_chunks), CUQML_BLOCK, 0, CUQML_STREAM>>>(
                    r.data_ptr<scalar_t>(), i.data_ptr<scalar_t>(),
                    ph.data_ptr<int64_t>(), ny.data_ptr<int32_t>(),
                    partials.data_ptr<scalar_t>(),
                    flip, lowbit, work, dim, n_terms, num_blocks, off);
        });
    }
    return partials.sum(-1);
}

// adj += sum_t g[b,t] * P_t|psi>, for terms sharing one flip mask.  `g` arrives
// pre-scaled by the caller (it already carries 2 * grad_output * coeff).  One thread
// owns one amplitude: no atomics, deterministic, and the result accumulates into the
// caller's buffer.
template <typename scalar_t, int BLOCK>
__global__ void pauli_adjoint_kernel(
    scalar_t *__restrict__ adj_real,
    scalar_t *__restrict__ adj_imag,
    const scalar_t *__restrict__ final_real,
    const scalar_t *__restrict__ final_imag,
    const int64_t *__restrict__ phases,
    const int32_t *__restrict__ nys,
    const scalar_t *__restrict__ g,   // (batch, n_terms), coefficient folded in
    int64_t flip, int lowbit, int64_t work, int64_t dim, int n_terms,
    int batch_offset
) {
    using A = scalar_t;
    // int64 phases, then the weights, then the int32 counts: each array starts on a
    // multiple of its own size, whatever n_terms is -- a double after the int32s would
    // not, for odd n_terms.
    extern __shared__ char smem_raw_p[];
    int64_t *s_ph = reinterpret_cast<int64_t *>(smem_raw_p);
    A *s_g = reinterpret_cast<A *>(s_ph + n_terms);
    int32_t *s_ny = reinterpret_cast<int32_t *>(s_g + n_terms);

    const int b = blockIdx.y + batch_offset;
    const int64_t off = (int64_t)b * dim;
    for (int t = threadIdx.x; t < n_terms; t += BLOCK) {
        s_ph[t] = phases[t];
        s_ny[t] = nys[t];
        s_g[t] = g[(int64_t)b * n_terms + t];
    }
    __syncthreads();

    const bool paired = (flip != 0);
    const int64_t stride = (int64_t)gridDim.x * BLOCK;
    for (int64_t c = (int64_t)blockIdx.x * BLOCK + threadIdx.x;
         c < work; c += stride) {
        const int64_t i = paired ? cuqml_insert_zero(c, lowbit) : c;
        const int64_t j = i ^ flip;
        const A ri = final_real[off + i];
        const A ii = final_imag[off + i];
        const A rj = paired ? A(final_real[off + j]) : ri;
        const A ij = paired ? A(final_imag[off + j]) : ii;

        // adj_i gets c(j) psi_j; adj_j gets c(i) psi_i. Writing both here is what
        // lets the loop cover half the indices.
        A ar = A(0), ai = A(0), br = A(0), bi = A(0);
        for (int t = 0; t < n_terms; ++t) {
            const A gt = s_g[t];
            const int ny = s_ny[t];
            const A sj = A(1) - A(2) * A(__popcll(j & s_ph[t]) & 1);
            const A si = A(1) - A(2) * A(__popcll(i & s_ph[t]) & 1);
            // i**ny * (re, im) as a real pair.
            A xr, xi, yr, yi;
            switch (ny) {
                case 0:  xr =  rj; xi =  ij; yr =  ri; yi =  ii; break;
                case 1:  xr = -ij; xi =  rj; yr = -ii; yi =  ri; break;
                case 2:  xr = -rj; xi = -ij; yr = -ri; yi = -ii; break;
                default: xr =  ij; xi = -rj; yr =  ii; yi = -ri; break;
            }
            ar += gt * sj * xr;  ai += gt * sj * xi;
            br += gt * si * yr;  bi += gt * si * yi;
        }
        adj_real[off + i] += ar;
        adj_imag[off + i] += ai;
        if (paired) {
            adj_real[off + j] += br;
            adj_imag[off + j] += bi;
        }
    }
}

void pauli_adjoint_accum(
    torch::Tensor adj_real, torch::Tensor adj_imag,
    torch::Tensor final_real, torch::Tensor final_imag,
    int64_t flip, torch::Tensor phases, torch::Tensor nys,
    torch::Tensor g, int n_qubits
) {
    CUQML_DEVICE_GUARD(adj_real);
    TORCH_CHECK(adj_real.is_cuda(), "pauli_adjoint_accum: CUDA only");
    TORCH_CHECK(adj_real.is_contiguous() && adj_imag.is_contiguous(),
                "pauli_adjoint_accum: adjoint buffers must be contiguous "
                "(this accumulates in place)");
    auto fr = final_real.contiguous();
    auto fi = final_imag.contiguous();
    auto ph = phases.to(adj_real.device(), torch::kInt64).contiguous();
    auto ny = nys.to(adj_real.device(), torch::kInt32).contiguous();
    auto gg = g.to(adj_real.device(), adj_real.scalar_type()).contiguous();

    const int batch = (int)fr.size(0);
    const int64_t dim = 1LL << n_qubits;
    const int n_terms = (int)ph.numel();
    if (n_terms == 0) return;
    TORCH_CHECK(flip >= 0 && flip < dim, "pauli_adjoint_accum: flip out of range");

    const int lowbit = (flip != 0) ? (int)__builtin_ctzll((unsigned long long)flip) : 0;
    const int64_t work = (flip != 0) ? (dim >> 1) : dim;
    const int num_blocks = grid_for(work);
    const size_t shmem = n_terms * (sizeof(int64_t) + sizeof(int32_t)
                                    + adj_real.element_size());

    // gridDim.y caps at cuqml::kMaxGridY; slice the batch, kernel adds the offset.
    for (int off = 0; off < batch; off += cuqml::kMaxGridY) {
    const int nb = batch - off < cuqml::kMaxGridY ? batch - off : cuqml::kMaxGridY;
    CUQML_DISPATCH_STATE(fr.scalar_type(), "pauli_adjoint_accum", {
            pauli_adjoint_kernel<scalar_t, CUQML_BLOCK>
                <<<dim3(num_blocks, nb), CUQML_BLOCK, shmem, CUQML_STREAM>>>(
                    adj_real.data_ptr<scalar_t>(), adj_imag.data_ptr<scalar_t>(),
                    fr.data_ptr<scalar_t>(), fi.data_ptr<scalar_t>(),
                    ph.data_ptr<int64_t>(), ny.data_ptr<int32_t>(),
                    gg.data_ptr<scalar_t>(), flip, lowbit, work, dim, n_terms, off);
        });
    }
}

}  // namespace cuqml_measure

// ====================================================================
// Registration hook — called from the single PYBIND11_MODULE
// ====================================================================

void register_measure(pybind11::module &m) {
    m.def("expectation_pauli", &cuqml_measure::expectation_pauli,
          "CuTe general Pauli-string expectation, one pass, (batch, n_terms)");
    m.def("pauli_adjoint_accum", &cuqml_measure::pauli_adjoint_accum,
          "CuTe general Pauli-string adjoint accumulate (in place)");
}
