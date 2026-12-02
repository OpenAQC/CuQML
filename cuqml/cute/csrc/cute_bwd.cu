// CuTe CUDA BACKWARD kernels for cuqml (area key: `bwd`).
//
// This translation unit is INDEPENDENT of csrc/cute_kernels.cu: the few tiny
// __device__ helpers it needs are duplicated here as `static` so the two files
// never collide at link time.  Registration goes through `register_bwd()` so
// the orchestrator can fold these ops into the single PYBIND11_MODULE.
//
// Covers the disjoint parametric layer's backward, in three steps and one call:
//   phi = U|psi>, a read-only per-gate gradient pass, then adj <- U^dag adj.
// The layer apply it uses internally keeps its descriptors ON DEVICE, so the whole
// path is free of any host round-trip and stays CUDA-graph capturable.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "cuqml_device.cuh"
#include "layout.cuh"   // kMaxGridY
#include "reduce.h"     // fold_partials


// Launch everything on the CURRENT stream.  Using the legacy default stream
// silently produced zeros / empty graph captures on side streams.
#define CUQML_STREAM at::cuda::getCurrentCUDAStream()

// ====================================================================
// Duplicated device helpers (kept `static` -- see file header)
// ====================================================================

template <typename A>
static __device__ __forceinline__ A cuqml_warp_reduce_sum(A v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Per-slot (gate) reduction staging.
//
// The grad kernel reduces ONE value per slot per thread over the whole block.
// A naive `block_sum` per slot costs 2 __syncthreads() per slot, and with
// 16-64 slots those barriers dominate a kernel whose per-slot arithmetic is a
// handful of FLOPs (a per-slot block_sum measured 0.67x at n=16, 16 slots).
//
// Instead every warp reduces in-register and parks its partial in
// `part[wid * n_slots + slot]`; that needs NO barrier because a warp only ever
// writes its own row.  One __syncthreads() at the very end, then the cross-warp
// sum, which the block stores as its own partial: fold_partials then sums the
// blocks in double and in a fixed order.  (All blocks atomicAdd-ing into one
// address rounded in a different order every run, so the gradient's last digits
// moved.)  `part` is dynamic shared memory of NW * n_slots values of the state's type.
template <typename A>
static __device__ __forceinline__ void cuqml_stage_warp_partial(
    A v, A* part, int slot, int n_slots
) {
    const A w = cuqml_warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) part[(threadIdx.x >> 5) * n_slots + slot] = w;
}

template <int BS, typename A>
static __device__ __forceinline__ void cuqml_flush_partials(
    const A* part, int n_slots, A* out, int64_t slot_stride
) {
    constexpr int NW = BS / 32;
    __syncthreads();
    for (int slot = threadIdx.x; slot < n_slots; slot += BS) {
        A t = A(0);
        #pragma unroll
        for (int w = 0; w < NW; ++w) t += part[w * n_slots + slot];
        out[(int64_t)slot * slot_stride] = t;
    }
}

// Insert a 0 bit at position q of index p.
static __device__ __forceinline__ int64_t cuqml_insert_zero_bit(int64_t p, int q) {
    return ((p >> q) << (q + 1)) | (p & ((1LL << q) - 1));
}

// ====================================================================
// 1) The layer apply the three steps below share
// ====================================================================
// One launch per gate (a launch is a grid-wide sync, so no cross-CTA RAW race
// when a gate's pair straddles a block boundary).  Descriptors stay ON DEVICE:
// the kernel indexes gq/gt/gp itself, so there is no .cpu() round trip.
//
// `scale` multiplies theta; pass -1 to apply the inverse layer
// (RX/RY/RZ are all one-parameter rotations, G(-t) == G(t)^dag).
// `gp == nullptr` means "param index of gate gi is gi".  The trig is
// sincos_accurate, not __sincosf: see precision.cuh.  Everything is in T, the
// state's own type: float at fp32, double at fp64.

template <typename T, int BS>
__global__ void cuqml_single_parametric_dev_kernel(
    T* __restrict__ real_ptr,
    T* __restrict__ imag_ptr,
    const T* __restrict__ params,         // (batch, num_params)
    const int* __restrict__ gq,
    const int* __restrict__ gt,
    const int* __restrict__ gp,           // may be nullptr
    int gi, T scale,
    int num_params, int n_qubits, int batch_size,
    int batch_offset
) {
    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;                     // whole-block uniform, no barriers below

    const int64_t half_dim = 1LL << (n_qubits - 1);
    const int64_t p = (int64_t)blockIdx.x * BS + threadIdx.x;
    if (p >= half_dim) return;                       // uniform-safe: no barriers in this kernel

    const int q     = gq[gi];
    const int gtype = gt[gi];
    const int pidx  = (gp == nullptr) ? gi : gp[gi];

    const int64_t stride_b = 1LL << n_qubits;
    const int64_t off = (int64_t)b * stride_b;

    const T theta = scale * params[(int64_t)b * num_params + pidx];
    T c, s;
    cuqml::sincos_accurate(theta * T(0.5), &s, &c);

    const int64_t idx0 = cuqml_insert_zero_bit(p, q);
    const int64_t idx1 = idx0 | (1LL << q);

    const T r0 = real_ptr[off + idx0];
    const T i0 = imag_ptr[off + idx0];
    const T r1 = real_ptr[off + idx1];
    const T i1 = imag_ptr[off + idx1];

    T nr0, ni0, nr1, ni1;
    if (gtype == 0) {          // RX = [[c, -is], [-is, c]]
        nr0 =  c * r0 + s * i1;  ni0 = c * i0 - s * r1;
        nr1 =  s * i0 + c * r1;  ni1 = -s * r0 + c * i1;
    } else if (gtype == 1) {   // RY = [[c, -s], [s, c]]
        nr0 =  c * r0 - s * r1;  ni0 = c * i0 - s * i1;
        nr1 =  s * r0 + c * r1;  ni1 = s * i0 + c * i1;
    } else {                   // RZ = diag(e^{-i t/2}, e^{+i t/2})
        nr0 =  c * r0 + s * i0;  ni0 = c * i0 - s * r0;
        nr1 =  c * r1 - s * i1;  ni1 = c * i1 + s * r1;
    }

    real_ptr[off + idx0] = nr0;
    imag_ptr[off + idx0] = ni0;
    real_ptr[off + idx1] = nr1;
    imag_ptr[off + idx1] = ni1;
}

template <typename T>
static void cuqml_launch_multi_parametric(
    T* real, T* imag, const T* params,
    const int* gq, const int* gt, const int* gp,
    int n_gates, T scale,
    int num_params, int n_qubits, int batch_size
) {
    constexpr int BS = 256;
    const int64_t half_dim = 1LL << (n_qubits - 1);
    const int grid_s = (int)((half_dim + BS - 1) / BS);
    // gridDim.y caps at cuqml::kMaxGridY; slice the batch and let the kernel add the offset.
    for (int off = 0; off < batch_size; off += cuqml::kMaxGridY) {
        const int ny = batch_size - off < cuqml::kMaxGridY ? batch_size - off : cuqml::kMaxGridY;
        for (int gi = 0; gi < n_gates; ++gi) {
            cuqml_single_parametric_dev_kernel<T, BS>
                <<<dim3(grid_s, ny), BS, 0, CUQML_STREAM>>>(
                    real, imag, params, gq, gt, gp, gi, scale,
                    num_params, n_qubits, batch_size, off);
        }
    }
}

// ====================================================================
// 2) fused_parametric_backward -- disjoint parametric layer gradient
// ====================================================================
// Mirrors cuqml/kernels/fused_parametric.py::fused_parametric_backward.
//
// Gates target DISTINCT qubits, so U = prod_j G_j and
//     d/dtheta_q = Re< lambda | (dG_q/dtheta) G_q^dag | phi >,
// with phi = U|state_before> and lambda the INCOMING (unmutated) adjoint.
//
// The step-2 kernel below is entirely read-only in phi and lambda, so its
// per-gate loop is race-free; the reduction scratch is warp-private until the
// single barrier in cuqml_flush_partials.  One tile per block, as the forward
// layer kernel runs it; the partials it writes are n_gates/512 of a state's size.

template <typename T, int BS>
__global__ void cuqml_disjoint_layer_grad_kernel(
    const T* __restrict__ phi_real,
    const T* __restrict__ phi_imag,
    const T* __restrict__ adj_real,
    const T* __restrict__ adj_imag,
    T* __restrict__ partials,             // (n_gates, batch, gridDim.x)
    const T* __restrict__ params,         // (batch, n_gates) -- column gi == gate gi
    const int* __restrict__ gate_qubits,
    const int* __restrict__ gate_types,
    int n_gates, int n_qubits, int batch_size,
    int batch_offset
) {
    // (BS/32) * n_gates partials, then each gate's cos and sin. Untyped, because one
    // `extern __shared__` name cannot be float in one instantiation and double in another.
    extern __shared__ unsigned char cuqml_bwd_smem[];
    T* part = reinterpret_cast<T*>(cuqml_bwd_smem);
    T* trig = part + (BS / 32) * n_gates;

    const int b = blockIdx.y + batch_offset;
    if (b >= batch_size) return;      // whole-block uniform, before any barrier
    // Each gate's half-angle trig once per block, not once per thread per gate: the
    // accurate sincos is a few dozen multiply-adds, and twenty gates of it per thread
    // measured 14% on this kernel at n=22.
    for (int gi = threadIdx.x; gi < n_gates; gi += BS)
        cuqml::sincos_accurate(params[(int64_t)b * n_gates + gi] * T(0.5),
                               &trig[2 * gi + 1], &trig[2 * gi]);
    __syncthreads();

    const int64_t half_dim = 1LL << (n_qubits - 1);
    const int64_t p = (int64_t)blockIdx.x * BS + threadIdx.x;
    const bool active = p < half_dim;
    const int64_t stride_b = 1LL << n_qubits;
    const int64_t off = (int64_t)b * stride_b;
    const T h = T(0.5);

    for (int gi = 0; gi < n_gates; ++gi) {
        T g = T(0);
        if (active) {
            const int q     = gate_qubits[gi];
            const int gtype = gate_types[gi];
            const T c = trig[2 * gi], s = trig[2 * gi + 1];

            const int64_t idx0 = cuqml_insert_zero_bit(p, q);
            const int64_t idx1 = idx0 | (1LL << q);

            const T fr0 = phi_real[off + idx0];
            const T fi0 = phi_imag[off + idx0];
            const T fr1 = phi_real[off + idx1];
            const T fi1 = phi_imag[off + idx1];

            // Step A: pre = G^dag phi
            T pr0, pi0, pr1, pi1;
            if (gtype == 0) {          // RX^dag
                pr0 =  c * fr0 - s * fi1;  pi0 = c * fi0 + s * fr1;
                pr1 = -s * fi0 + c * fr1;  pi1 = s * fr0 + c * fi1;
            } else if (gtype == 1) {   // RY^dag
                pr0 =  c * fr0 + s * fr1;  pi0 =  c * fi0 + s * fi1;
                pr1 = -s * fr0 + c * fr1;  pi1 = -s * fi0 + c * fi1;
            } else {                   // RZ^dag
                pr0 = c * fr0 - s * fi0;  pi0 = c * fi0 + s * fr0;
                pr1 = c * fr1 + s * fi1;  pi1 = c * fi1 - s * fr1;
            }

            // Step B: d = (dG/dtheta) pre
            T dr0, di0, dr1, di1;
            if (gtype == 1) {          // RY
                dr0 = h * (-s * pr0 - c * pr1);  di0 = h * (-s * pi0 - c * pi1);
                dr1 = h * ( c * pr0 - s * pr1);  di1 = h * ( c * pi0 - s * pi1);
            } else if (gtype == 0) {   // RX
                dr0 = h * (-s * pr0 + c * pi1);  di0 = h * (-s * pi0 - c * pr1);
                dr1 = h * ( c * pi0 - s * pr1);  di1 = h * (-c * pr0 - s * pi1);
            } else {                   // RZ
                dr0 =  h * (c * pi0 - s * pr0);  di0 = -h * (c * pr0 + s * pi0);
                dr1 = -h * (c * pi1 + s * pr1);  di1 =  h * (c * pr1 - s * pi1);
            }

            const T ar0 = adj_real[off + idx0];
            const T ai0 = adj_imag[off + idx0];
            const T ar1 = adj_real[off + idx1];
            const T ai1 = adj_imag[off + idx1];

            g = ar0 * dr0 + ai0 * di0 + ar1 * dr1 + ai1 * di1;
        }
        // No barrier inside the loop -- see cuqml_stage_warp_partial.  This
        // kernel is read-only in phi/adj, so successive gates repartitioning
        // the same amplitude array is harmless here (unlike the forward).
        cuqml_stage_warp_partial(g, part, gi, n_gates);
    }
    cuqml_flush_partials<BS>(part, n_gates,
                             partials + (int64_t)b * gridDim.x + blockIdx.x,
                             (int64_t)batch_size * gridDim.x);
}

// The three steps, at the state's type T.
template <typename T>
static void backward_impl(const torch::Tensor& sbr, const torch::Tensor& sbi,
                          torch::Tensor& adr, torch::Tensor& adi, const torch::Tensor& par,
                          const int* gq, const int* gt, int n_gates, int64_t n_qubits,
                          torch::Tensor& grad_out) {
    const int batch_size = (int)sbr.size(0);
    const T* pp = par.data_ptr<T>();

    // Step 1: phi = U |state_before>
    auto phi_r = sbr.clone();
    auto phi_i = sbi.clone();
    cuqml_launch_multi_parametric<T>(
        phi_r.data_ptr<T>(), phi_i.data_ptr<T>(), pp,
        gq, gt, /*gp=*/nullptr, n_gates, T(1),
        n_gates, (int)n_qubits, batch_size);

    // Step 2: read-only gradient pass. Every block stores its own partial per gate;
    // fold_partials sums them in double and in a fixed order, which is what makes
    // the gradient the same to the last bit on every run.
    {
        constexpr int BS = 256;
        const int64_t half_dim = 1LL << (n_qubits - 1);
        const int grid_s = (int)((half_dim + BS - 1) / BS);
        auto partials = torch::empty({(int64_t)n_gates, (int64_t)batch_size, (int64_t)grid_s},
                                     sbr.options());
        const size_t smem = ((size_t)(BS / 32) * n_gates + 2 * n_gates) * sizeof(T);
    // gridDim.y caps at cuqml::kMaxGridY; slice the batch and let the kernel add the offset.
        for (int off = 0; off < batch_size; off += cuqml::kMaxGridY) {
            const int ny =
                batch_size - off < cuqml::kMaxGridY ? batch_size - off : cuqml::kMaxGridY;
            cuqml_disjoint_layer_grad_kernel<T, BS>
                <<<dim3(grid_s, ny), BS, smem, CUQML_STREAM>>>(
                    phi_r.data_ptr<T>(), phi_i.data_ptr<T>(),
                    adr.data_ptr<T>(), adi.data_ptr<T>(),
                    partials.data_ptr<T>(), pp, gq, gt,
                    n_gates, (int)n_qubits, batch_size, off);
        }
        cuqml::fold_partials(partials.data_ptr<T>(), grad_out.data_ptr<T>(),
                             (int64_t)n_gates * batch_size, grid_s, /*accumulate=*/false,
                             CUQML_STREAM);
    }

    // Step 3: adj <- (prod_j G_j)^dag adj  == apply the layer with -theta.
    cuqml_launch_multi_parametric<T>(
        adr.data_ptr<T>(), adi.data_ptr<T>(), pp,
        gq, gt, /*gp=*/nullptr, n_gates, T(-1),
        n_gates, (int)n_qubits, batch_size);
}

// Full 3-step backward, fully on device.  Returns a FRESH (n_gates, batch)
// gradient tensor (matching the host fn); `adj_real/imag` are updated
// IN PLACE to (prod_j G_j)^dag adj.
torch::Tensor fused_parametric_backward_cute(
    torch::Tensor state_before_real, torch::Tensor state_before_imag,
    torch::Tensor adj_real, torch::Tensor adj_imag,
    torch::Tensor params_packed,          // (batch, n_gates), the state's dtype
    torch::Tensor gate_qubits,            // (n_gates,) int32 cuda
    torch::Tensor gate_types,             // (n_gates,) int32 cuda
    int64_t n_qubits
) {
    CUQML_DEVICE_GUARD(state_before_real);
    auto sbr = cuqml_require_state(state_before_real, "state_before_real");
    auto sbi = cuqml_require_state(state_before_imag, "state_before_imag");
    auto adr = cuqml_require_state(adj_real, "adj_real");
    auto adi = cuqml_require_state(adj_imag, "adj_imag");
    auto par = cuqml_require_state(params_packed, "params_packed");
    // One precision through the whole layer: angles narrowed or widened to meet the
    // state would be the state computing at one precision under another's name.
    TORCH_CHECK(sbi.scalar_type() == sbr.scalar_type() &&
                    adr.scalar_type() == sbr.scalar_type() &&
                    adi.scalar_type() == sbr.scalar_type() &&
                    par.scalar_type() == sbr.scalar_type(),
                "fused_parametric_backward: the state, adjoint and angles must share one "
                "dtype; got ", sbr.scalar_type(), " state, ", adr.scalar_type(),
                " adjoint, ", par.scalar_type(), " angles");

    const int batch_size = (int)sbr.size(0);
    const int n_gates = (int)gate_qubits.size(0);
    // fold_partials writes every entry, so nothing needs zeroing.
    auto grad_out = torch::empty({(int64_t)n_gates, (int64_t)batch_size}, sbr.options());
    if (n_gates == 0) return grad_out;

    TORCH_CHECK((int)par.size(1) == n_gates,
                "params_packed must be (batch, n_gates); got ", par.size(1),
                " cols for ", n_gates, " gates");
    TORCH_CHECK(gate_qubits.scalar_type() == torch::kInt32 &&
                gate_types.scalar_type() == torch::kInt32,
                "gate_qubits / gate_types must be int32");

    const int* gq = gate_qubits.data_ptr<int>();
    const int* gt = gate_types.data_ptr<int>();
    if (sbr.scalar_type() == torch::kFloat64)
        backward_impl<double>(sbr, sbi, adr, adi, par, gq, gt, n_gates, n_qubits, grad_out);
    else
        backward_impl<float>(sbr, sbi, adr, adi, par, gq, gt, n_gates, n_qubits, grad_out);
    return grad_out;
}

// ====================================================================
// Registration hook (orchestrator folds this into the single module)
// ====================================================================

void register_bwd(pybind11::module &m) {
    m.def("fused_parametric_backward", &fused_parametric_backward_cute,
          "CuTe disjoint parametric layer backward -> (n_gates, batch); "
          "propagates adj in place");
}
