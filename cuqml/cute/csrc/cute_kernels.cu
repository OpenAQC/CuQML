// The translation unit holding the module definition, plus the one kernel that has no
// other home: m consecutive parametric gates on a SINGLE wire.
//
// Every other kernel lives in a TU of its own -- the primitives behind bindings.cu, the
// measurement reductions in cute_measure.cu, the backward orchestrators in cute_bwd.cu
// and cute_bwdsweep.cu, the low/high fusion passes in cute_largen.cu, the tensor
// network's pairwise contraction in contract.cu, and the one question put to CUDA-Q in
// noise.cu -- and each registers its own symbols through a `register_<area>(py::module&)`
// hook called from the single PYBIND11_MODULE at the bottom of this file.
//
// The same-wire kernel stays here because it belongs to no primitive family: it is the
// one op whose whole point is that a run of gates on one wire never leaves registers,
// so it reads the amplitude pair once and writes it once for all m gates.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Launch on PyTorch's CURRENT stream, not the legacy default stream. Output tensors are
// allocated and zero-filled by the caching allocator on the current stream; launching
// elsewhere lets that zero-fill race the kernel and makes the kernels uncapturable.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include "cuqml_device.cuh"
#include "precision.cuh"    // sincos_accurate
#include "layout.cuh"   // kMaxGridY

#define CUQML_STREAM at::cuda::getCurrentCUDAStream()


// ====================================================================
// FORWARD: m consecutive parametric gates on one wire (Kawase)
// ====================================================================
// One global read + one global write for m gates: the thread owns one amplitude pair
// and walks the gate list in registers, so there is no cross-gate memory traffic and no
// intra-CTA race. params is (batch, num_gates); gate_types is (num_gates,).

// Bitwise insert_zero_bit: insert a 0 at position q in index p
__device__ __forceinline__ int64_t insert_zero_bit(int64_t p, int q) {
    return ((p >> q) << (q + 1)) | (p & ((1LL << q) - 1));
}


// Device helper: apply one gate (c=cos(t/2), s=sin(t/2)) to amplitude pair
template <typename T>
__device__ __forceinline__ void apply_gate_pair(
    int gate_type, T c, T s,
    T r0, T i0, T r1, T i1,
    T &nr0, T &ni0, T &nr1, T &ni1
) {
    if (gate_type == 0) {
        // RX: [[c, -is], [-is, c]]
        nr0 = c * r0 + s * i1;
        ni0 = c * i0 - s * r1;
        nr1 = s * i0 + c * r1;
        ni1 = -s * r0 + c * i1;
    } else if (gate_type == 1) {
        // RY: [[c, -s], [s, c]]
        nr0 = c * r0 - s * r1;
        ni0 = c * i0 - s * i1;
        nr1 = s * r0 + c * r1;
        ni1 = s * i0 + c * i1;
    } else {
        // RZ: [[e^{-it/2}, 0], [0, e^{it/2}]]
        nr0 = c * r0 + s * i0;
        ni0 = c * i0 - s * r0;
        nr1 = c * r1 - s * i1;
        ni1 = c * i1 + s * r1;
    }
}


template <typename T, int MAX_GATES, int BLOCK_S>
__global__ void fused_same_wire_forward_kernel(
    T* __restrict__ real_ptr,
    T* __restrict__ imag_ptr,
    const T* __restrict__ params_ptr,       // (batch, num_gates)
    const int* __restrict__ gate_types_ptr,  // (num_gates,)
    int target_qubit,
    int n_qubits,
    int batch_size,
    int num_gates,
    int batch_offset
) {
    int tid = threadIdx.x;
    int pid_s = blockIdx.x;
    int b = blockIdx.y + batch_offset;

    if (b >= batch_size) return;

    // Load gate types and sin/cos into registers
    T reg_cos[MAX_GATES], reg_sin[MAX_GATES];
    int   reg_gt[MAX_GATES];

    #pragma unroll
    for (int k = 0; k < MAX_GATES; k++) {
        if (k < num_gates) {
            reg_gt[k] = gate_types_ptr[k];
            const T theta = params_ptr[b * num_gates + k];
            cuqml::sincos_accurate(theta * T(0.5), &reg_sin[k], &reg_cos[k]);
        }
    }

    int64_t p = (int64_t)(pid_s * BLOCK_S + tid);
    int64_t half_dim = 1LL << (n_qubits - 1);
    if (p >= half_dim) return;

    int64_t idx0 = insert_zero_bit(p, target_qubit);
    int64_t idx1 = idx0 | (1LL << target_qubit);
    int64_t stride_b = 1LL << n_qubits;
    int64_t off = b * stride_b;

    // Single global read
    T r0 = real_ptr[off + idx0], i0 = imag_ptr[off + idx0];
    T r1 = real_ptr[off + idx1], i1 = imag_ptr[off + idx1];

    // Apply gates 0..m-1 sequentially in registers
    #pragma unroll
    for (int k = 0; k < MAX_GATES; k++) {
        if (k < num_gates) {
            T nr0, ni0, nr1, ni1;
            apply_gate_pair(reg_gt[k], reg_cos[k], reg_sin[k],
                            r0, i0, r1, i1, nr0, ni0, nr1, ni1);
            r0 = nr0; i0 = ni0; r1 = nr1; i1 = ni1;
        }
    }

    // Single global write
    real_ptr[off + idx0] = r0; imag_ptr[off + idx0] = i0;
    real_ptr[off + idx1] = r1; imag_ptr[off + idx1] = i1;
}

void fused_same_wire_forward(
    torch::Tensor real, torch::Tensor imag,
    torch::Tensor params, torch::Tensor gate_types,
    int target_qubit, int n_qubits
) {
    CUQML_DEVICE_GUARD(real);
    int batch_size = real.size(0);
    int num_gates = gate_types.size(0);
    int64_t half_dim = 1LL << (n_qubits - 1);

    // Refused rather than converted: the kernel writes in place through a raw pointer,
    // so a .contiguous() or dtype copy would put the result somewhere the caller cannot
    // see it.
    cuqml_require_state(real, "real");
    cuqml_require_state(imag, "imag");
    TORCH_CHECK(imag.scalar_type() == real.scalar_type(), "real/imag dtype mismatch");
    // Angles at the state's precision: an fp64 state rotated by fp32-rounded angles
    // would report digits it was never given.
    auto p = params.to(real.scalar_type()).contiguous();
    auto gt = gate_types.to(torch::kInt32).contiguous();

    constexpr int BS = 256;
    int grid_s = (half_dim + BS - 1) / BS;
    dim3 block(BS);

    #define LAUNCH_FUSED_FWD(MG) \
        fused_same_wire_forward_kernel<T, MG, BS> \
            <<<dim3(grid_s, ny), block, 0, CUQML_STREAM>>>( \
            real.data_ptr<T>(), imag.data_ptr<T>(), \
            p.data_ptr<T>(), gt.data_ptr<int>(), \
            target_qubit, n_qubits, batch_size, num_gates, off)

    cuqml::with_storage(real.scalar_type() == torch::kFloat64 ? cuqml::Storage::f64
                                                              : cuqml::Storage::f32,
                        [&](auto t) {
        using T = decltype(t);
        // gridDim.y caps at cuqml::kMaxGridY; slice the batch, the kernel adds the offset.
        for (int off = 0; off < batch_size; off += cuqml::kMaxGridY) {
            const int ny = batch_size - off < cuqml::kMaxGridY ? batch_size - off
                                                               : cuqml::kMaxGridY;
            if      (num_gates <= 4)  { LAUNCH_FUSED_FWD(4);  }
            else if (num_gates <= 8)  { LAUNCH_FUSED_FWD(8);  }
            else if (num_gates <= 16) { LAUNCH_FUSED_FWD(16); }
            else                      { LAUNCH_FUSED_FWD(32); }
        }
    });

    #undef LAUNCH_FUSED_FWD
}


// ====================================================================
// pybind11 module
// ====================================================================

// Each other translation unit registers its own symbols through one of these hooks.
// ops.py's _check_register_hooks fails the build if a TU defines a hook this block does
// not call, so a kernel cannot end up compiled but unreachable.
void register_bindings(pybind11::module &m);
void register_measure(pybind11::module &m);
void register_bwd(pybind11::module &m);
void register_bwdsweep(pybind11::module &m);
void register_largen(pybind11::module &m);
void register_contract(pybind11::module &m);
void register_noise(pybind11::module &m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "cuqml CuTe CUDA kernels";

    register_bindings(m);
    register_measure(m);
    register_bwd(m);
    register_bwdsweep(m);
    register_largen(m);
    register_contract(m);
    register_noise(m);

    m.def("fused_same_wire_forward", &fused_same_wire_forward,
          "m consecutive 1Q parametric gates on one wire: 1 read + 1 write");
}
