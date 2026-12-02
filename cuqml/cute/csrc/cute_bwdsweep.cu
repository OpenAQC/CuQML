// CUDA BACKWARD-SWEEP ORCHESTRATION kernels for cuqml (area key: `bwdsweep`).
//
// The backward *primitives* all have CuTe paths; the *orchestrator* did not. This TU
// is that orchestrator:
//
//   mega_backward_sweep -- the whole reverse sweep, driven from C++: one full-grid
//        launch per gate, zero Python per-gate dispatch, zero host syncs.
//
//        NOTE the launch-per-gate structure.  Gate i+1 repartitions the SAME
//        amplitude array that gate i wrote, so the read-set of i+1 overlaps the
//        write-set of i ACROSS blocks.  That needs a GRID-wide barrier, which on
//        CUDA means a launch boundary.  Looping over gates
//        INSIDE one kernel is only safe with grid.x == 1 -- a single CTA walking the
//        entire statevector -- which measured ~2.7x slower at n=14/batch=8.  Driving
//        the loop from C++ keeps the full grid AND removes the Python dispatch, so
//        there is no tradeoff to make here.
//
//        A Python orchestrator would also need `.cpu().tolist()` D2H syncs per
//        call to re-derive circuit-CONSTANT run grouping.  Here the descriptors
//        are device int32 tensors indexed by the kernels, plus ONE host-side
//        int32 CPU tensor of gate types used for launch selection -- no D2H, no
//        per-call H2D, so the sweep is CUDA-graph legal.
//
// NO CUTLASS / CuTe headers.  This is a strided gather/FMA/scatter at ~1
// FLOP/byte -- bandwidth bound, where a tiled layout buys nothing.
//
// This translation unit is INDEPENDENT of csrc/cute_kernels.cu: the device
// helpers it needs are duplicated here as `static` so the two files never
// collide at link time.  Registration goes through `register_bwdsweep()`.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "cuqml_device.cuh"
#include "layout.cuh"   // kMaxGridY
#include "reduce.h"     // fold_partials

// Launch everything on the CURRENT stream.  A bare <<<grid, block>>> targets the
// legacy default stream and silently produced zeros on side streams and EMPTY
// cuda-graph captures elsewhere in this repo.
#define CUQML_STREAM at::cuda::getCurrentCUDAStream()

namespace cuqml_bwdsweep {

// Gate ids 0..2 must match _GATE_TYPE_MAP in cuqml/core/autograd.py; 3..6 must
// match the GATE_* constants in cuqml/core/kernels/mega_backward.py.
enum : int {
    GT_RX = 0, GT_RY = 1, GT_RZ = 2,
    GT_CNOT = 3, GT_CZ = 4, GT_FIXED_1Q = 5, GT_RZZ = 6,
};

constexpr int BS = 256;          // threads per block
// Cap on blocks along the state axis; blocks beyond it grid-stride instead.  A
// parametric gate's block ends in one partial per (row, parameter), so the cap is
// also what bounds that buffer: (batch, num_params, <= 64) floats.
constexpr int MAX_BLOCKS_X = 64;

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Block reduction.  Every warp slot below blockDim.x/32 writes the shared
// staging and the read-back is bounded by that same count, so there is no
// uninitialised tail.  Must be reached by ALL threads.
static __device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[BS / 32];
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    float tot = 0.f;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 0; w < BS / 32; ++w) tot += warp_sums[w];
    }
    return tot;
}

// Map a compacted index p in [0, 2^(n-1)) to the state index with a ZERO bit at
// position q.
static __device__ __forceinline__ int64_t insert_zero_bit(int64_t p, int q) {
    return ((p >> q) << (q + 1)) | (p & ((1LL << q) - 1));
}

// Map p in [0, 2^(n-2)) to the state index with ZERO bits at q0 < q1.
static __device__ __forceinline__ int64_t insert_two_zero_bits(int64_t p, int q0, int q1) {
    const int64_t low = p & ((1LL << q0) - 1);
    const int64_t mid = ((p >> q0) & ((1LL << (q1 - q0 - 1)) - 1)) << (q0 + 1);
    return ((p >> (q1 - 1)) << (q1 + 1)) | mid | low;
}

// Accurate, not __sincosf: see sincos_accurate in precision.cuh.
static __device__ __forceinline__ void trig_half(float theta, float* c, float* s) {
    cuqml::sincos_accurate(theta * 0.5f, s, c);
}

// Derivative dG/dtheta applied to a pair, for RX/RY/RZ.
static __device__ __forceinline__ void deriv_pair(
    int gt, float c, float s,
    float sr0, float si0, float sr1, float si1,
    float* dr0, float* di0, float* dr1, float* di1
) {
    if (gt == GT_RY) {
        *dr0 = 0.5f * (-s * sr0 - c * sr1); *di0 = 0.5f * (-s * si0 - c * si1);
        *dr1 = 0.5f * ( c * sr0 - s * sr1); *di1 = 0.5f * ( c * si0 - s * si1);
    } else if (gt == GT_RX) {
        *dr0 = 0.5f * (-s * sr0 + c * si1); *di0 = 0.5f * (-s * si0 - c * sr1);
        *dr1 = 0.5f * ( c * si0 - s * sr1); *di1 = 0.5f * (-c * sr0 - s * si1);
    } else {  // GT_RZ
        *dr0 =  0.5f * (c * si0 - s * sr0); *di0 = -0.5f * (c * sr0 + s * si0);
        *dr1 = -0.5f * (c * si1 + s * sr1); *di1 =  0.5f * (c * sr1 - s * si1);
    }
}

// lambda <- G(theta)^dag lambda, for RX/RY/RZ.
static __device__ __forceinline__ void adjoint_pair(
    int gt, float c, float s,
    float ar0, float ai0, float ar1, float ai1,
    float* nr0, float* ni0, float* nr1, float* ni1
) {
    if (gt == GT_RX) {
        *nr0 =  c * ar0 - s * ai1; *ni0 = c * ai0 + s * ar1;
        *nr1 = -s * ai0 + c * ar1; *ni1 = s * ar0 + c * ai1;
    } else if (gt == GT_RY) {
        *nr0 =  c * ar0 + s * ar1; *ni0 =  c * ai0 + s * ai1;
        *nr1 = -s * ar0 + c * ar1; *ni1 = -s * ai0 + c * ai1;
    } else {  // GT_RZ
        *nr0 = c * ar0 - s * ai0; *ni0 = c * ai0 + s * ar0;
        *nr1 = c * ar1 + s * ai1; *ni1 = c * ai1 - s * ar1;
    }
}

// ====================================================================
// Sweep kernels -- descriptors on the DEVICE, gate index a launch parameter
// ====================================================================
// states : (n_stored, batch, 2^n); states[si] is the state BEFORE gate gi.

__global__ void sweep_param_kernel(
    const float* __restrict__ states_real,
    const float* __restrict__ states_imag,
    float* __restrict__ adj_real, float* __restrict__ adj_imag,
    const float* __restrict__ params, float* __restrict__ partials,
    const int* __restrict__ g_qubit, const int* __restrict__ g_type,
    const int* __restrict__ g_pidx,
    int gi, int si_slot, int num_params, int part_stride, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;

    const int64_t dim = 1LL << n_qubits;
    const int64_t half_dim = dim >> 1;
    const int64_t n_tiles = (half_dim + BS - 1) / BS;

    const int q = g_qubit[gi], gt = g_type[gi], pidx = g_pidx[gi];
    const int64_t soff = (int64_t)si_slot * batch_size * dim + (int64_t)b * dim;
    const int64_t aoff = (int64_t)b * dim;

    float c, s;
    trig_half(params[(int64_t)b * num_params + pidx], &c, &s);

    float acc = 0.f;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int64_t p = t * BS + threadIdx.x;
        const bool active = (p < half_dim);
        const int64_t idx0 = active ? insert_zero_bit(p, q) : 0;
        const int64_t idx1 = idx0 | (1LL << q);

        float sr0 = 0.f, si0 = 0.f, sr1 = 0.f, si1 = 0.f;
        float ar0 = 0.f, ai0 = 0.f, ar1 = 0.f, ai1 = 0.f;
        if (active) {
            sr0 = states_real[soff + idx0]; si0 = states_imag[soff + idx0];
            sr1 = states_real[soff + idx1]; si1 = states_imag[soff + idx1];
            ar0 = adj_real[aoff + idx0];    ai0 = adj_imag[aoff + idx0];
            ar1 = adj_real[aoff + idx1];    ai1 = adj_imag[aoff + idx1];
        }
        float dr0, di0, dr1, di1;
        deriv_pair(gt, c, s, sr0, si0, sr1, si1, &dr0, &di0, &dr1, &di1);
        acc += ar0 * dr0 + ai0 * di0 + ar1 * dr1 + ai1 * di1;

        if (active) {
            float nr0, ni0, nr1, ni1;
            adjoint_pair(gt, c, s, ar0, ai0, ar1, ai1, &nr0, &ni0, &nr1, &ni1);
            adj_real[aoff + idx0] = nr0; adj_imag[aoff + idx0] = ni0;
            adj_real[aoff + idx1] = nr1; adj_imag[aoff + idx1] = ni1;
        }
    }
    const float tot = block_reduce_sum(acc);
    // One add per (row, parameter, block) per launch, and launches run in gate order
    // on one stream: the additions land in a fixed order, so the same bits on every
    // run -- unlike every block adding into the gradient itself.  Atomic only so the
    // block need not wait on a load to retire.
    if (threadIdx.x == 0)
        atomicAdd(&partials[((int64_t)b * num_params + pidx) * part_stride + blockIdx.x], tot);
}

// CNOT^dag == CNOT: swap the two control=1 amplitudes.
__global__ void sweep_cnot_kernel(
    float* __restrict__ adj_real, float* __restrict__ adj_imag,
    const int* __restrict__ g_qubit, const int* __restrict__ g_qubit1,
    int gi, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;

    const int ctrl = g_qubit[gi], tgt = g_qubit1[gi];
    const int q0 = ctrl < tgt ? ctrl : tgt;
    const int q1 = ctrl < tgt ? tgt : ctrl;
    const int64_t dim = 1LL << n_qubits;
    const int64_t quarter = dim >> 2;
    const int64_t aoff = (int64_t)b * dim;

    for (int64_t p = (int64_t)blockIdx.x * BS + threadIdx.x; p < quarter;
         p += (int64_t)gridDim.x * BS) {
        const int64_t base = insert_two_zero_bits(p, q0, q1);
        const int64_t i10 = base | (1LL << ctrl);
        const int64_t i11 = i10 | (1LL << tgt);
        const float r0 = adj_real[aoff + i10], i0 = adj_imag[aoff + i10];
        const float r1 = adj_real[aoff + i11], i1 = adj_imag[aoff + i11];
        adj_real[aoff + i10] = r1; adj_imag[aoff + i10] = i1;
        adj_real[aoff + i11] = r0; adj_imag[aoff + i11] = i0;
    }
}

// CZ^dag == CZ: negate the |11> amplitudes.
__global__ void sweep_cz_kernel(
    float* __restrict__ adj_real, float* __restrict__ adj_imag,
    const int* __restrict__ g_qubit, const int* __restrict__ g_qubit1,
    int gi, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;

    const int qa = g_qubit[gi], qb = g_qubit1[gi];
    const int q0 = qa < qb ? qa : qb;
    const int q1 = qa < qb ? qb : qa;
    const int64_t dim = 1LL << n_qubits;
    const int64_t quarter = dim >> 2;
    const int64_t aoff = (int64_t)b * dim;

    for (int64_t p = (int64_t)blockIdx.x * BS + threadIdx.x; p < quarter;
         p += (int64_t)gridDim.x * BS) {
        const int64_t i11 = insert_two_zero_bits(p, q0, q1) | (1LL << q0) | (1LL << q1);
        adj_real[aoff + i11] = -adj_real[aoff + i11];
        adj_imag[aoff + i11] = -adj_imag[aoff + i11];
    }
}

// Fixed 1Q gate: gate_data[gi] already holds the ADJOINT matrix
// (r00,i00,r01,i01,r10,i10,r11,i11), matching _get_mega_descriptors.
__global__ void sweep_fixed1q_kernel(
    float* __restrict__ adj_real, float* __restrict__ adj_imag,
    const float* __restrict__ gate_data, const int* __restrict__ g_qubit,
    int gi, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;

    const int q = g_qubit[gi];
    const float* gd = gate_data + (int64_t)gi * 8;
    const float g00r = gd[0], g00i = gd[1], g01r = gd[2], g01i = gd[3];
    const float g10r = gd[4], g10i = gd[5], g11r = gd[6], g11i = gd[7];

    const int64_t dim = 1LL << n_qubits;
    const int64_t half_dim = dim >> 1;
    const int64_t aoff = (int64_t)b * dim;

    for (int64_t p = (int64_t)blockIdx.x * BS + threadIdx.x; p < half_dim;
         p += (int64_t)gridDim.x * BS) {
        const int64_t idx0 = insert_zero_bit(p, q);
        const int64_t idx1 = idx0 | (1LL << q);
        const float ar0 = adj_real[aoff + idx0], ai0 = adj_imag[aoff + idx0];
        const float ar1 = adj_real[aoff + idx1], ai1 = adj_imag[aoff + idx1];
        adj_real[aoff + idx0] = g00r * ar0 - g00i * ai0 + g01r * ar1 - g01i * ai1;
        adj_imag[aoff + idx0] = g00r * ai0 + g00i * ar0 + g01r * ai1 + g01i * ar1;
        adj_real[aoff + idx1] = g10r * ar0 - g10i * ai0 + g11r * ar1 - g11i * ai1;
        adj_imag[aoff + idx1] = g10r * ai0 + g10i * ar0 + g11r * ai1 + g11i * ar1;
    }
}

// RZZ(gamma) = diag(exp(-i gamma/2 * zz)) with zz = +1 when the two bits agree.
// Diagonal, so gradient and adjoint are per-amplitude.
__global__ void sweep_rzz_kernel(
    const float* __restrict__ states_real, const float* __restrict__ states_imag,
    float* __restrict__ adj_real, float* __restrict__ adj_imag,
    const float* __restrict__ params, float* __restrict__ partials,
    const int* __restrict__ g_qubit, const int* __restrict__ g_qubit1,
    const int* __restrict__ g_pidx,
    int gi, int si_slot, int num_params, int part_stride, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;

    const int q0 = g_qubit[gi], q1 = g_qubit1[gi], pidx = g_pidx[gi];
    const int64_t dim = 1LL << n_qubits;
    const int64_t n_tiles = (dim + BS - 1) / BS;
    const int64_t soff = (int64_t)si_slot * batch_size * dim + (int64_t)b * dim;
    const int64_t aoff = (int64_t)b * dim;

    float c, s;
    trig_half(params[(int64_t)b * num_params + pidx], &c, &s);

    float acc = 0.f;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int64_t p = t * BS + threadIdx.x;
        const bool active = (p < dim);
        float sr = 0.f, si = 0.f, ar = 0.f, ai = 0.f, sign = 0.f;
        if (active) {
            sign = 2.f * (float)(((p >> q0) ^ (p >> q1)) & 1LL) - 1.f;  // +1 if bits differ
            sr = states_real[soff + p]; si = states_imag[soff + p];
            ar = adj_real[aoff + p];    ai = adj_imag[aoff + p];
        }
        // Forward output amplitude, then d/dgamma of it (zz = -sign).
        const float rr = c * sr - sign * s * si;
        const float ri = c * si + sign * s * sr;
        const float dr = -0.5f * sign * ri;
        const float di =  0.5f * sign * rr;
        acc += ar * dr + ai * di;
        if (active) {
            adj_real[aoff + p] = c * ar + sign * s * ai;
            adj_imag[aoff + p] = c * ai - sign * s * ar;
        }
    }
    const float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0)
        atomicAdd(&partials[((int64_t)b * num_params + pidx) * part_stride + blockIdx.x], tot);
}

// ====================================================================
// Host wrappers
// ====================================================================

// Reject non-contiguous input rather than densifying it:
// these kernels write in place through a raw data_ptr, so a .contiguous() copy
// would silently discard the result.
static void check_f32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous (kernel writes in place)");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
}

static void check_desc(const torch::Tensor& t, int64_t n, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt32,
                name, " must be a contiguous int32 CUDA tensor");
    TORCH_CHECK(t.size(0) == n, name, " has wrong length");
}

static dim3 make_grid(int64_t n_elems, int batch) {
    const int64_t tiles = (n_elems + BS - 1) / BS;
    const unsigned gx = (unsigned)(tiles < MAX_BLOCKS_X ? tiles : MAX_BLOCKS_X);
    return dim3(gx == 0 ? 1u : gx, (unsigned)batch);
}

// Drive the ENTIRE reverse sweep from C++.
//
// Gate gi is processed for gi = n_gates-1 .. 0, and states[gi] is the state
// BEFORE gate gi -- the same convention _get_mega_descriptors packs them in.
//
// `gate_types_cpu` is a CPU int32 tensor read on the HOST purely to select which
// kernel to launch.  Reading host memory is not a device sync and the control
// flow is fixed at capture time, so this stays CUDA-graph legal; every value the
// KERNELS need lives in the device descriptor tensors.
//
// `grad_params` is caller-owned and ACCUMULATED into -- never zeroed here.
void mega_backward_sweep(
    torch::Tensor states_real, torch::Tensor states_imag,   // (n_gates, batch, 2^n)
    torch::Tensor adj_real, torch::Tensor adj_imag,         // (batch, 2^n)
    torch::Tensor params, torch::Tensor grad_params,        // (batch, num_params)
    torch::Tensor gate_types_cpu,                           // (n_gates,) int32 CPU
    torch::Tensor g_type, torch::Tensor g_qubit,
    torch::Tensor g_qubit1, torch::Tensor g_pidx,           // (n_gates,) int32 CUDA
    torch::Tensor gate_data,                                // (n_gates, 8) fp32 CUDA
    int64_t n_qubits
) {
    CUQML_DEVICE_GUARD(states_real);
    check_f32(states_real, "states_real"); check_f32(states_imag, "states_imag");
    check_f32(adj_real, "adj_real");       check_f32(adj_imag, "adj_imag");
    check_f32(params, "params");           check_f32(grad_params, "grad_params");
    check_f32(gate_data, "gate_data");
    TORCH_CHECK(states_real.dim() == 3, "states_real must be (n_gates, batch, 2^n)");
    TORCH_CHECK(gate_types_cpu.device().is_cpu() &&
                gate_types_cpu.is_contiguous() &&
                gate_types_cpu.scalar_type() == torch::kInt32,
                "gate_types_cpu must be a contiguous int32 CPU tensor");

    const int64_t n_gates = gate_types_cpu.size(0);
    if (n_gates == 0) return;
    check_desc(g_type, n_gates, "g_type");   check_desc(g_qubit, n_gates, "g_qubit");
    check_desc(g_qubit1, n_gates, "g_qubit1"); check_desc(g_pidx, n_gates, "g_pidx");
    TORCH_CHECK(states_real.size(0) >= n_gates, "states_real has too few slots");
    TORCH_CHECK(gate_data.size(0) >= n_gates && gate_data.size(1) == 8,
                "gate_data must be (n_gates, 8)");

    const int batch = (int)adj_real.size(0);
    const int num_params = (int)params.size(1);
    const int64_t dim = 1LL << n_qubits;

    const float* sr = states_real.data_ptr<float>();
    const float* si = states_imag.data_ptr<float>();
    float* ar = adj_real.data_ptr<float>();
    float* ai = adj_imag.data_ptr<float>();
    const float* pp = params.data_ptr<float>();
    // A gradient kernel's block adds one partial per (row, parameter); the widest grid
    // any gate uses -- the full-state one -- sets the stride, and the blocks a
    // narrower grid leaves out stay zero.  fold_partials sums them at the end.
    const int part_stride = (int)make_grid(dim, 1).x;
    auto partials = torch::zeros({(int64_t)batch, (int64_t)num_params, (int64_t)part_stride},
                                 params.options());
    float* gp = partials.data_ptr<float>();
    const int* d_type = g_type.data_ptr<int>();
    const int* d_q = g_qubit.data_ptr<int>();
    const int* d_q1 = g_qubit1.data_ptr<int>();
    const int* d_pi = g_pidx.data_ptr<int>();
    const float* gd = gate_data.data_ptr<float>();
    const int* h_type = gate_types_cpu.data_ptr<int>();

    // One launch per gate == one grid-wide barrier per gate.  That is what makes
    // the overlapping read/write sets between consecutive gates safe; do NOT
    // collapse this into a single kernel with __syncthreads().
    for (int64_t k = n_gates - 1; k >= 0; --k) {
        const int gi = (int)k;
        // gridDim.y caps at kMaxGridY, so a large batch is several launches. The slicing
        // sits inside the gate loop, not around it, so the one-launch-per-gate barrier
        // still holds for every sample.
        for (int off = 0; off < batch; off += cuqml::kMaxGridY) {
            const int nb =
                batch - off < cuqml::kMaxGridY ? batch - off : cuqml::kMaxGridY;
            const dim3 grid_half = make_grid(dim >> 1, nb);
            const dim3 grid_quarter = make_grid(dim >> 2, nb);
            const dim3 grid_full = make_grid(dim, nb);
            switch (h_type[k]) {
            case GT_RX: case GT_RY: case GT_RZ:
                sweep_param_kernel<<<grid_half, BS, 0, CUQML_STREAM>>>(
                    sr, si, ar, ai, pp, gp, d_q, d_type, d_pi,
                    gi, gi, num_params, part_stride, (int)n_qubits, batch, off);
                break;
            case GT_CNOT:
                sweep_cnot_kernel<<<grid_quarter, BS, 0, CUQML_STREAM>>>(
                    ar, ai, d_q, d_q1, gi, (int)n_qubits, batch, off);
                break;
            case GT_CZ:
                sweep_cz_kernel<<<grid_quarter, BS, 0, CUQML_STREAM>>>(
                    ar, ai, d_q, d_q1, gi, (int)n_qubits, batch, off);
                break;
            case GT_FIXED_1Q:
                sweep_fixed1q_kernel<<<grid_half, BS, 0, CUQML_STREAM>>>(
                    ar, ai, gd, d_q, gi, (int)n_qubits, batch, off);
                break;
            case GT_RZZ:
                sweep_rzz_kernel<<<grid_full, BS, 0, CUQML_STREAM>>>(
                    sr, si, ar, ai, pp, gp, d_q, d_q1, d_pi,
                    gi, gi, num_params, part_stride, (int)n_qubits, batch, off);
                break;
            default:
                TORCH_CHECK(false, "mega_backward_sweep: unsupported gate type ",
                            h_type[k]);
            }
        }
    }
    cuqml::fold_partials(partials.data_ptr<float>(), grad_params.data_ptr<float>(),
                         (int64_t)batch * num_params, part_stride, /*accumulate=*/true,
                         CUQML_STREAM);
}

}  // namespace cuqml_bwdsweep

void register_bwdsweep(pybind11::module &m) {
    m.def("mega_backward_sweep", &cuqml_bwdsweep::mega_backward_sweep,
          "Full reverse adjoint sweep driven from C++ (CuTe backend)");
}
