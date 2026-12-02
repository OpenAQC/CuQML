// CuTe CUDA kernels for cuqml — "large n" area (largen).
//
// WHY THIS FILE EXISTS
// --------------------
// Applying a layer of N single-qubit gates one kernel per gate makes N full passes over
// the statevector, and above L2 residency each pass is a full HBM round trip — so the
// launch count IS the cost.  This TU cuts it two ways:
//
//   1. LOW pass  (`largen_low_kernel`): stage the CTA's contiguous amplitude
//      span in shared memory, apply every low gate there with __syncthreads()
//      between gates, write back once.  One HBM round trip for log2(M)+1
//      qubits.
//   2. HIGH pass (`largen_high_kernel`): a thread owns the full 2^K-amplitude
//      ORBIT of K distinct high qubits, keeps it in registers, and applies all
//      K gates before writing back.  One HBM round trip for K qubits at ANY
//      qubit index.
//
// Launch counts for a one-gate-per-qubit layer with M = 2048, K = 4:
//   n=24: 24 launches gate-by-gate, against 1 + ceil(12/4) = 4 here.
//
// RACE ANALYSIS — the whole point of the file, read before editing
// ----------------------------------------------------------------
// LOW pass.  Block (bx, b) owns pair indices p in [bx*M, (bx+1)*M).  For a gate
// on qubit q the pair is (idx0, idx1 = idx0 | 2^q) with
//     idx0 = insert_zero_bit(p, q) = ((p >> q) << (q+1)) | (p & (2^q - 1)).
// Write p = bx*M + t, 0 <= t < M.  If 2^q divides M (i.e. q <= log2(M)) then
// (bx*M) >> q is exact and
//     idx0 = 2*bx*M + insert_zero_bit(t, q),      0 <= insert_zero_bit(t,q) < 2M,
//     idx1 = idx0 + 2^q                        <  2*bx*M + 2M.
// So the block's ENTIRE access set is [2*bx*M, 2*(bx+1)*M) — its own staging
// tile — for every q <= log2(M) and no other block can touch it.  Intra-CTA
// __syncthreads() is therefore sufficient, AND ONLY THERE.  At q = log2(M)+1,
// (bx*M) >> q loses a bit and idx1 lands in block bx^1's tile: a silent
// cross-CTA RAW race.  The bound is derived from M and enforced on the host
// (`largen_low_bound`), and `TORCH_CHECK`ed against the actual max q before
// every launch — a wrong partition throws instead of racing.
//
// HIGH pass.  A thread's 2^K amplitudes are the orbit of one coset under
// flipping the K qubit bits.  The orbit is by construction closed under every
// gate in the chunk, so a thread's read-set == its write-set == its private
// register file, and NO thread (in any block) shares an amplitude with it.
// The scheme is race-free for ANY qubit set; only coalescing (not correctness)
// requires the qubits to be high.
//
// GATE ORDER.  Splitting a layer into low/high subsets and into K-qubit chunks
// reorders gates, which is legal precisely because single-qubit gates on
// DISTINCT qubits commute.  Gates that share a qubit are never reordered: the
// low/high split is by qubit value so same-qubit gates land in the same subset;
// chunking walks the gate list in order; and inside `largen_high_kernel` the
// unrolled per-bit loop preserves list order within each bit.
//
// Descriptors are passed BY VALUE as kernel parameters (sm_90+ allows 32 KiB of
// them), not as device tensors.  That keeps the host-side partition free of any
// D2H read and the call free of any H2D copy, so the whole path is CUDA-graph
// capturable.
//
// No <cute/tensor.hpp>: this TU is bandwidth-bound elementwise work.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <vector>
#include "cuqml_device.cuh"
#include "layout.cuh"   // kMaxGridY

// Launch on the CURRENT torch stream, never the legacy default stream.
#define CUQML_STREAM at::cuda::getCurrentCUDAStream()

namespace cuqml_largen {

// --------------------------------------------------------------------
// Tunables.  M and K set the fused-pass width; see the header comment.
// --------------------------------------------------------------------
constexpr int LOW_M   = 2048;   // amplitude PAIRS per CTA in the low pass
constexpr int LOW_NT  = 512;    // threads per CTA in the low pass
constexpr int LOW_LOG = 11;     // log2(LOW_M) — the low/high boundary
constexpr int MAXG    = 32;     // max gates per launch (descriptor capacity)
constexpr int HIGH_NT = 256;    // threads per CTA in the high pass
constexpr int HIGH_K  = 4;      // distinct qubits fused per high pass

static_assert((LOW_M & (LOW_M - 1)) == 0, "LOW_M must be a power of two");
static_assert((1 << LOW_LOG) == LOW_M, "LOW_LOG must be log2(LOW_M)");

// --------------------------------------------------------------------
// Small device helpers (duplicated on purpose: TUs are standalone)
// --------------------------------------------------------------------
static __device__ __forceinline__ int64_t lg_ins0(int64_t p, int q) {
    return ((p >> q) << (q + 1)) | (p & ((1LL << q) - 1));
}
static __device__ __forceinline__ int lg_ins0i(int p, int q) {
    return ((p >> q) << (q + 1)) | (p & ((1 << q) - 1));
}

// The state is fp32, so these are the identity; they stay because the kernels
// below are templated on the storage type and read through them.
template <typename T> static __device__ __forceinline__ float lg_ld(T v);
template <> __device__ __forceinline__ float lg_ld<float>(float v) { return v; }

template <typename T> static __device__ __forceinline__ T lg_st(float v);
template <> __device__ __forceinline__ float lg_st<float>(float v) { return v; }

// Build the 2x2 of a one-parameter rotation into g[8] = {r,i} x {00,01,10,11}.
// Matches gates.py / cute_bwd.cu conventions:
//   RX(t) = [[c, -is], [-is, c]],  RY(t) = [[c, -s], [s, c]],
//   RZ(t) = diag(c - is, c + is),   c = cos(t/2), s = sin(t/2).
static __device__ __forceinline__ void lg_rot2x2(int gtype, float theta, float* g) {
    // Double-precision sincos: computed once per (block, gate), so the cost is
    // negligible, and unlike __sincosf (which --use_fast_math also substitutes
    // for sincosf) it stays accurate for large |theta|.
    double sd, cd;
    sincos((double)theta * 0.5, &sd, &cd);
    const float c = (float)cd, s = (float)sd;
    g[0] = c;    g[1] = 0.0f;   g[2] = 0.0f;  g[3] = 0.0f;
    g[4] = 0.0f; g[5] = 0.0f;   g[6] = c;     g[7] = 0.0f;
    if (gtype == 0) {            // RX
        g[3] = -s;               // g01 = -i s
        g[5] = -s;               // g10 = -i s
    } else if (gtype == 1) {     // RY
        g[2] = -s;               // g01 = -s
        g[4] =  s;               // g10 =  s
    } else {                     // RZ
        g[1] = -s;               // g00 = c - i s
        g[7] =  s;               // g11 = c + i s
    }
}

// --------------------------------------------------------------------
// By-value descriptors
// --------------------------------------------------------------------
struct LowDesc {
    int q[MAXG];
    int gtype[MAXG];   // parametric only
    int pidx[MAXG];    // parametric only
    int n;
};

struct HighDesc {
    int q[HIGH_K];     // SORTED ASCENDING — the index mapping depends on it
    int bit[MAXG];     // which of the K qubits this gate targets
    int gtype[MAXG];
    int pidx[MAXG];
    int n;             // gates
    int k;             // distinct qubits actually used (<= HIGH_K)
};

// ====================================================================
// LOW pass: shared-memory staging, all low gates in one HBM round trip
// ====================================================================
// PARAM=true  -> angles from `params` (batch, num_params), gate type per gate.
// PARAM=false -> fixed 2x2s from `gates` (n_qubits, 8), row = target qubit.
template <typename T, bool PARAM>
__global__ void largen_low_kernel(
    T* __restrict__ real_ptr,
    T* __restrict__ imag_ptr,
    const float* __restrict__ params,     // PARAM only
    const float* __restrict__ gates,      // !PARAM only
    LowDesc d,
    float scale,
    int num_params,
    int n_qubits,
    int batch_offset
) {
    constexpr int SPAN = 2 * LOW_M;
    __shared__ float sr[SPAN];
    __shared__ float si[SPAN];
    __shared__ float sg[MAXG * 8];

    const int b = blockIdx.y + batch_offset;
    const int64_t half_dim = 1LL << (n_qubits - 1);
    const int64_t base_p = (int64_t)blockIdx.x * LOW_M;
    // half_dim and LOW_M are both powers of two, so the tile is either full or
    // the grid is a single block; no other partial case exists.
    const int64_t rem = half_dim - base_p;
    const int pairs = (int)(rem < (int64_t)LOW_M ? rem : (int64_t)LOW_M);
    const int span = 2 * pairs;
    const int64_t base = 2 * base_p + (int64_t)b * (1LL << n_qubits);

    // Gate matrices -> shared.  Every thread reaches the barrier below.
    if ((int)threadIdx.x < d.n) {
        const int g = threadIdx.x;
        if constexpr (PARAM) {
            const float theta =
                scale * params[(int64_t)b * num_params + d.pidx[g]];
            lg_rot2x2(d.gtype[g], theta, sg + g * 8);
        } else {
            const float* src = gates + (int64_t)d.q[g] * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) sg[g * 8 + e] = src[e];
        }
    }

    // Grid-stride staging over the WHOLE span.  A `tid < SPAN` guard with
    // blockDim.x < SPAN would leave the tail uninitialised — silent and
    // repeatable, so determinism tests would pass it.
    for (int i = threadIdx.x; i < span; i += LOW_NT) {
        sr[i] = lg_ld<T>(real_ptr[base + i]);
        si[i] = lg_ld<T>(imag_ptr[base + i]);
    }
    __syncthreads();

    for (int g = 0; g < d.n; ++g) {
        const int q = d.q[g];
        const float g00r = sg[g * 8 + 0], g00i = sg[g * 8 + 1];
        const float g01r = sg[g * 8 + 2], g01i = sg[g * 8 + 3];
        const float g10r = sg[g * 8 + 4], g10i = sg[g * 8 + 5];
        const float g11r = sg[g * 8 + 6], g11i = sg[g * 8 + 7];
        for (int t = threadIdx.x; t < pairs; t += LOW_NT) {
            const int l0 = lg_ins0i(t, q);
            const int l1 = l0 | (1 << q);
            const float r0 = sr[l0], i0 = si[l0];
            const float r1 = sr[l1], i1 = si[l1];
            sr[l0] = g00r * r0 - g00i * i0 + g01r * r1 - g01i * i1;
            si[l0] = g00r * i0 + g00i * r0 + g01r * i1 + g01i * r1;
            sr[l1] = g10r * r0 - g10i * i0 + g11r * r1 - g11i * i1;
            si[l1] = g10r * i0 + g10i * r0 + g11r * i1 + g11i * r1;
        }
        // Gate g+1 repartitions the SAME tile, so its read-set overlaps gate
        // g's write-set.  Threads never early-return above, so all of them
        // reach this barrier.
        __syncthreads();
    }

    for (int i = threadIdx.x; i < span; i += LOW_NT) {
        real_ptr[base + i] = lg_st<T>(sr[i]);
        imag_ptr[base + i] = lg_st<T>(si[i]);
    }
}

// ====================================================================
// HIGH pass: register-resident 2^K orbit, K qubits in one HBM round trip
// ====================================================================
template <typename T, bool PARAM, int K>
__global__ void largen_high_kernel(
    T* __restrict__ real_ptr,
    T* __restrict__ imag_ptr,
    const float* __restrict__ params,
    const float* __restrict__ gates,
    HighDesc d,
    float scale,
    int num_params,
    int n_qubits,
    int batch_offset
) {
    constexpr int NAMP = 1 << K;
    __shared__ float sg[MAXG * 8];

    const int b = blockIdx.y + batch_offset;
    const int64_t sub = 1LL << (n_qubits - K);
    const int64_t p = (int64_t)blockIdx.x * HIGH_NT + threadIdx.x;
    const bool active = (p < sub);

    if ((int)threadIdx.x < d.n) {
        const int g = threadIdx.x;
        if constexpr (PARAM) {
            const float theta =
                scale * params[(int64_t)b * num_params + d.pidx[g]];
            lg_rot2x2(d.gtype[g], theta, sg + g * 8);
        } else {
            const float* src = gates + (int64_t)d.q[d.bit[g]] * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) sg[g * 8 + e] = src[e];
        }
    }
    __syncthreads();
    if (!active) return;   // sole barrier is above: safe to leave here

    int64_t base = p;
    int64_t qoff[K];
    #pragma unroll
    for (int j = 0; j < K; ++j) base = lg_ins0(base, d.q[j]);
    #pragma unroll
    for (int j = 0; j < K; ++j) qoff[j] = 1LL << d.q[j];
    base += (int64_t)b * (1LL << n_qubits);

    float rr[NAMP], ii[NAMP];
    #pragma unroll
    for (int m = 0; m < NAMP; ++m) {
        int64_t o = 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) if (m & (1 << j)) o += qoff[j];
        rr[m] = lg_ld<T>(real_ptr[base + o]);
        ii[m] = lg_ld<T>(imag_ptr[base + o]);
    }

    // Outer loop over the BIT index is unrolled so that `m` and `m | (1<<j)`
    // are compile-time constants and rr/ii stay in registers.  A runtime `j`
    // would index the arrays dynamically and spill them to local memory.
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        for (int g = 0; g < d.n; ++g) {
            if (d.bit[g] != j) continue;    // list order preserved within a bit
            const float g00r = sg[g * 8 + 0], g00i = sg[g * 8 + 1];
            const float g01r = sg[g * 8 + 2], g01i = sg[g * 8 + 3];
            const float g10r = sg[g * 8 + 4], g10i = sg[g * 8 + 5];
            const float g11r = sg[g * 8 + 6], g11i = sg[g * 8 + 7];
            #pragma unroll
            for (int m = 0; m < NAMP; ++m) {
                if (m & (1 << j)) continue;
                const int m1 = m | (1 << j);
                const float r0 = rr[m],  i0 = ii[m];
                const float r1 = rr[m1], i1 = ii[m1];
                rr[m]  = g00r * r0 - g00i * i0 + g01r * r1 - g01i * i1;
                ii[m]  = g00r * i0 + g00i * r0 + g01r * i1 + g01i * r1;
                rr[m1] = g10r * r0 - g10i * i0 + g11r * r1 - g11i * i1;
                ii[m1] = g10r * i0 + g10i * r0 + g11r * i1 + g11i * r1;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < NAMP; ++m) {
        int64_t o = 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) if (m & (1 << j)) o += qoff[j];
        real_ptr[base + o] = lg_st<T>(rr[m]);
        imag_ptr[base + o] = lg_st<T>(ii[m]);
    }
}

// ====================================================================
// Host side
// ====================================================================

static torch::Tensor lg_check_inplace(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    // Reject non-contiguous instead of densifying: these kernels write in place
    // through a raw data_ptr, so a .contiguous() copy discards the result.
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == 2, name, " must be (batch, 2^n)");
    return t;
}

// The low/high boundary for this TU's tiling.  Exposed to Python so the
// dispatch predicate and the tests can reason about the same number.
int64_t largen_low_bound(int64_t n_qubits) {
    return std::min<int64_t>(LOW_LOG, n_qubits - 1);
}

#define LG_DISPATCH(SCALAR_TYPE, NAME, ...)                                    \
    do {                                                                       \
        TORCH_CHECK((SCALAR_TYPE) == torch::kFloat32, NAME,                    \
                    ": the state must be float32, got ", SCALAR_TYPE);         \
        using scalar_t = float;                                                \
        __VA_ARGS__;                                                           \
    } while (0)

// One chunk of the high partition: up to HIGH_K distinct qubits, MAXG gates.
struct HostChunk {
    std::vector<int> qubits;                     // sorted ascending
    std::vector<std::array<int, 3>> gates;       // (qubit, gtype, pidx) in order
};

// Walk the gate list IN ORDER, greedily filling chunks.  Gates sharing a qubit
// therefore stay in order (same chunk, or consecutive chunks).
static std::vector<HostChunk> lg_chunk_high(
    const std::vector<std::array<int, 3>>& high)
{
    std::vector<HostChunk> out;
    HostChunk cur;
    for (const auto& g : high) {
        const bool have = std::find(cur.qubits.begin(), cur.qubits.end(), g[0])
                          != cur.qubits.end();
        const bool full = (!have && (int)cur.qubits.size() >= HIGH_K)
                          || (int)cur.gates.size() >= MAXG;
        if (full) { out.push_back(cur); cur = HostChunk(); }
        if (std::find(cur.qubits.begin(), cur.qubits.end(), g[0]) == cur.qubits.end())
            cur.qubits.push_back(g[0]);
        cur.gates.push_back(g);
    }
    if (!cur.gates.empty()) out.push_back(cur);
    for (auto& c : out) std::sort(c.qubits.begin(), c.qubits.end());
    return out;
}

template <typename scalar_t, bool PARAM>
static void lg_run(
    torch::Tensor& real, torch::Tensor& imag,
    const float* params, const float* gates,
    const std::vector<std::array<int, 3>>& gate_list,   // (qubit, gtype, pidx)
    int n_qubits, int batch_size, int num_params, float scale)
{
    const int64_t half_dim = 1LL << (n_qubits - 1);
    const int low_bound = (int)largen_low_bound(n_qubits);

    std::vector<std::array<int, 3>> low, high;
    for (const auto& g : gate_list) {
        if (g[0] <= low_bound) low.push_back(g); else high.push_back(g);
    }

    auto* rp = reinterpret_cast<scalar_t*>(real.data_ptr());
    auto* ip = reinterpret_cast<scalar_t*>(imag.data_ptr());

    // ---- low pass (possibly several launches if > MAXG low gates) ----
    if (!low.empty()) {
        const int grid_s = (int)((half_dim + LOW_M - 1) / LOW_M);
        for (size_t off = 0; off < low.size(); off += MAXG) {
            LowDesc d{};
            d.n = (int)std::min<size_t>(MAXG, low.size() - off);
            for (int i = 0; i < d.n; ++i) {
                d.q[i]     = low[off + i][0];
                d.gtype[i] = low[off + i][1];
                d.pidx[i]  = low[off + i][2];
                // Hard stop on the cross-CTA race described at the top of this
                // file: throw rather than silently corrupt.
                TORCH_CHECK(d.q[i] <= low_bound,
                            "cuqml/cute largen: low-pass qubit ", d.q[i],
                            " exceeds the CTA span bound ", low_bound);
            }
            // gridDim.y caps at cuqml::kMaxGridY; slice the batch, kernel adds the offset.
            for (int boff = 0; boff < batch_size; boff += cuqml::kMaxGridY) {
                const int ny =
                    batch_size - boff < cuqml::kMaxGridY ? batch_size - boff : cuqml::kMaxGridY;
                largen_low_kernel<scalar_t, PARAM>
                    <<<dim3((unsigned)grid_s, (unsigned)ny), LOW_NT, 0,
                       CUQML_STREAM>>>(
                        rp, ip, params, gates, d, scale, num_params, n_qubits, boff);
            }
        }
    }

    // ---- high passes ----
    if (high.empty()) return;
    const auto chunks = lg_chunk_high(high);
    for (const auto& c : chunks) {
        const int k = (int)c.qubits.size();
        HighDesc d{};
        d.k = k;
        d.n = (int)c.gates.size();
        for (int j = 0; j < k; ++j) d.q[j] = c.qubits[j];
        for (int j = k; j < HIGH_K; ++j) d.q[j] = 0;   // unused
        for (int g = 0; g < d.n; ++g) {
            const int bit = (int)(std::find(c.qubits.begin(), c.qubits.end(),
                                            c.gates[g][0]) - c.qubits.begin());
            d.bit[g]   = bit;
            d.gtype[g] = c.gates[g][1];
            d.pidx[g]  = c.gates[g][2];
        }
        const int64_t sub = 1LL << (n_qubits - k);
        const unsigned gx = (unsigned)((sub + HIGH_NT - 1) / HIGH_NT);
        // gridDim.y caps at cuqml::kMaxGridY; slice the batch, kernel adds the offset.
        for (int boff = 0; boff < batch_size; boff += cuqml::kMaxGridY) {
            const int ny =
                batch_size - boff < cuqml::kMaxGridY ? batch_size - boff : cuqml::kMaxGridY;
            const dim3 grid(gx, (unsigned)ny);
            switch (k) {
                case 1: largen_high_kernel<scalar_t, PARAM, 1><<<grid, HIGH_NT, 0, CUQML_STREAM>>>(
                            rp, ip, params, gates, d, scale, num_params, n_qubits, boff); break;
                case 2: largen_high_kernel<scalar_t, PARAM, 2><<<grid, HIGH_NT, 0, CUQML_STREAM>>>(
                            rp, ip, params, gates, d, scale, num_params, n_qubits, boff); break;
                case 3: largen_high_kernel<scalar_t, PARAM, 3><<<grid, HIGH_NT, 0, CUQML_STREAM>>>(
                            rp, ip, params, gates, d, scale, num_params, n_qubits, boff); break;
                default: largen_high_kernel<scalar_t, PARAM, 4><<<grid, HIGH_NT, 0, CUQML_STREAM>>>(
                            rp, ip, params, gates, d, scale, num_params, n_qubits, boff); break;
            }
        }
    }
}

// Descriptor tensors are int32 CPU tensors (the caller memoises them, so this
// costs no allocation and no H2D/D2H traffic — the whole path is graph-safe).
static std::vector<std::array<int, 3>> lg_gate_list(
    const torch::Tensor& q, const torch::Tensor& t, const torch::Tensor& p,
    int n_qubits)
{
    TORCH_CHECK(q.device().is_cpu() && q.scalar_type() == torch::kInt32 && q.is_contiguous(),
                "gate_qubits must be a contiguous int32 CPU tensor");
    const int n = (int)q.numel();
    TORCH_CHECK(t.numel() == n && p.numel() == n, "descriptor length mismatch");
    const int* qp = q.data_ptr<int>();
    const int* tp = t.data_ptr<int>();
    const int* pp = p.data_ptr<int>();
    std::vector<std::array<int, 3>> out;
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
        TORCH_CHECK(qp[i] >= 0 && qp[i] < n_qubits, "target qubit out of range");
        out.push_back({qp[i], tp[i], pp[i]});
    }
    return out;
}

void largen_multi_parametric(
    torch::Tensor real, torch::Tensor imag,
    torch::Tensor params,                  // (batch, num_params) CUDA fp32
    torch::Tensor gate_qubits_host,        // (N,) int32 CPU
    torch::Tensor gate_types_host,         // (N,) int32 CPU
    torch::Tensor gate_param_indices_host, // (N,) int32 CPU
    int64_t n_qubits, double scale)
{
    CUQML_DEVICE_GUARD(real);
    lg_check_inplace(real, "real");
    lg_check_inplace(imag, "imag");
    TORCH_CHECK(real.scalar_type() == imag.scalar_type(), "real/imag dtype mismatch");
    TORCH_CHECK(n_qubits >= 2, "largen kernels need n_qubits >= 2");
    auto gl = lg_gate_list(gate_qubits_host, gate_types_host,
                           gate_param_indices_host, (int)n_qubits);
    if (gl.empty()) return;
    auto p32 = params.scalar_type() == torch::kFloat32 && params.is_contiguous()
             ? params : params.to(torch::kFloat32).contiguous();
    const int batch_size = (int)real.size(0);
    const int num_params = (int)p32.size(1);
    LG_DISPATCH(real.scalar_type(), "largen_multi_parametric",
        lg_run<scalar_t, true>(real, imag, p32.data_ptr<float>(), nullptr,
                               gl, (int)n_qubits, batch_size, num_params,
                               (float)scale));
}

void largen_fused_layer(
    torch::Tensor real, torch::Tensor imag,
    torch::Tensor gate_matrices,      // (n_qubits, 8) CUDA fp32
    torch::Tensor active_qubits_host, // (n_active,) int32 CPU
    int64_t n_qubits)
{
    CUQML_DEVICE_GUARD(real);
    lg_check_inplace(real, "real");
    lg_check_inplace(imag, "imag");
    TORCH_CHECK(real.scalar_type() == imag.scalar_type(), "real/imag dtype mismatch");
    TORCH_CHECK(n_qubits >= 2, "largen kernels need n_qubits >= 2");
    TORCH_CHECK(active_qubits_host.device().is_cpu()
                && active_qubits_host.scalar_type() == torch::kInt32
                && active_qubits_host.is_contiguous(),
                "active_qubits must be a contiguous int32 CPU tensor");
    const int n_active = (int)active_qubits_host.numel();
    if (n_active == 0) return;
    const int* ap = active_qubits_host.data_ptr<int>();
    std::vector<std::array<int, 3>> gl;
    gl.reserve(n_active);
    for (int i = 0; i < n_active; ++i) {
        TORCH_CHECK(ap[i] >= 0 && ap[i] < n_qubits, "active qubit out of range");
        gl.push_back({ap[i], 0, 0});
    }
    auto g32 = (gate_matrices.scalar_type() == torch::kFloat32
                && gate_matrices.is_contiguous() && gate_matrices.is_cuda())
             ? gate_matrices
             : gate_matrices.to(real.device()).to(torch::kFloat32).contiguous();
    const int batch_size = (int)real.size(0);
    LG_DISPATCH(real.scalar_type(), "largen_fused_layer",
        lg_run<scalar_t, false>(real, imag, nullptr, g32.data_ptr<float>(),
                                gl, (int)n_qubits, batch_size, 0, 1.0f));
}

}  // namespace cuqml_largen

void register_largen(pybind11::module &m) {
    m.def("largen_multi_parametric", &cuqml_largen::largen_multi_parametric,
          "CuTe largen: N parametric 1Q gates with low-qubit + orbit fusion",
          pybind11::arg("real"), pybind11::arg("imag"), pybind11::arg("params"),
          pybind11::arg("gate_qubits_host"), pybind11::arg("gate_types_host"),
          pybind11::arg("gate_param_indices_host"),
          pybind11::arg("n_qubits"), pybind11::arg("scale") = 1.0);
    m.def("largen_fused_layer", &cuqml_largen::largen_fused_layer,
          "CuTe largen: fixed 1Q gate layer with low-qubit + orbit fusion",
          pybind11::arg("real"), pybind11::arg("imag"),
          pybind11::arg("gate_matrices"), pybind11::arg("active_qubits_host"),
          pybind11::arg("n_qubits"));
}
