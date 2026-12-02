// The one translation unit that knows about torch.
//
// Everything here is unwrapping: tensor to pointer, stream from the ambient context.
// The kernels never see a torch type, which is what confines <torch/extension.h> to
// this file. State dtype is unwrapped too, into the Storage tag the kernels dispatch on:
// float32 or float64, and anything else refused rather than converted.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "dense.h"
#include "diagonal.h"
#include "backward.h"
#include "reduce.h"
#include "masked.h"

namespace {

/// Validate a state pair and hand back what the kernels need: its storage type.
cuqml::Storage check_state(const torch::Tensor& real, const torch::Tensor& imag,
                           int n_qubits) {
    TORCH_CHECK(real.is_cuda() && imag.is_cuda(), "state must be on CUDA");
    TORCH_CHECK(real.scalar_type() == imag.scalar_type(), "real/imag dtype mismatch");
    // A state is float32 (option fp32) or float64 (fp64). Refusing anything else here
    // names the problem; the alternative -- a silent conversion and back -- computes at
    // a precision the caller did not ask for and never says so.
    TORCH_CHECK(real.scalar_type() == torch::kFloat32 ||
                    real.scalar_type() == torch::kFloat64,
                "cuqml/cute: the state must be float32 or float64, got ",
                real.scalar_type());
    TORCH_CHECK(real.sizes() == imag.sizes(), "real/imag shape mismatch");
    TORCH_CHECK(real.dim() == 2, "state must be (batch, 2**n)");
    TORCH_CHECK(real.size(1) == (int64_t(1) << n_qubits),
                "state has ", real.size(1), " amplitudes, expected 2**", n_qubits);
    // The kernels index a dense block through a raw pointer and write in place, so a
    // non-contiguous tensor would silently read and write the wrong addresses.
    TORCH_CHECK(real.is_contiguous() && imag.is_contiguous(),
                "state must be contiguous (kernels write in place)");
    return real.scalar_type() == torch::kFloat64 ? cuqml::Storage::f64
                                                 : cuqml::Storage::f32;
}

/// Validate a target-qubit list and hand back the host-side copy the launch needs.
std::vector<int> check_qubits(const std::vector<int64_t>& qubits, int64_t n_qubits,
                              int max_k = 4) {
    const int k = static_cast<int>(qubits.size());
    TORCH_CHECK(k >= 1 && k <= max_k, "expected 1..", max_k, " qubits, got ", k);
    std::vector<int> q(qubits.begin(), qubits.end());
    for (int i = 1; i < k; ++i)
        TORCH_CHECK(q[i] > q[i - 1], "target qubits must be distinct and ascending");
    TORCH_CHECK(q[0] >= 0 && q[k - 1] < n_qubits, "target qubit out of range");
    return q;
}

/// Validate a layer's qubit list, which is disjoint but in circuit order rather than
/// ascending: sorting it here would silently unpair it from the gate descriptors beside it.
std::vector<int> check_disjoint(const std::vector<int64_t>& qubits, int64_t n_qubits) {
    std::vector<int> q(qubits.begin(), qubits.end());
    std::vector<bool> seen(n_qubits, false);
    for (int64_t x : qubits) {
        TORCH_CHECK(x >= 0 && x < n_qubits, "qubit out of range");
        TORCH_CHECK(!seen[x], "a layer's gates must act on distinct qubits");
        seen[x] = true;
    }
    return q;
}

void apply_dense(torch::Tensor real, torch::Tensor imag,
                 torch::Tensor mat_re, torch::Tensor mat_im,
                 std::vector<int64_t> qubits, std::vector<int64_t> controls,
                 std::vector<int64_t> control_states, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));

    auto q = check_qubits(qubits, n_qubits);
    const int64_t d = int64_t(1) << q.size();
    TORCH_CHECK(mat_re.numel() == d * d && mat_im.numel() == d * d,
                "gate must be 2^k x 2^k");
    TORCH_CHECK(controls.size() == control_states.size(),
                "one polarity per control");

    // A controlled gate does not depend on the order its controls are listed in, and the
    // kernel walks them ascending: so they are put in that order here, each polarity
    // moving with its control. A few entries at most, so an insertion sort over the pair.
    for (size_t i = 1; i < controls.size(); ++i)
        for (size_t j = i; j > 0 && controls[j] < controls[j - 1]; --j) {
            std::swap(controls[j], controls[j - 1]);
            std::swap(control_states[j], control_states[j - 1]);
        }

    // No control may repeat or overlap the targets: the two index spaces are
    // complementary, so an overlap would make outer_layout walk a pinned bit.
    std::vector<int> c(controls.begin(), controls.end());
    std::vector<int> st(control_states.begin(), control_states.end());
    for (size_t i = 0; i < c.size(); ++i) {
        TORCH_CHECK(c[i] >= 0 && c[i] < n_qubits, "control qubit out of range");
        TORCH_CHECK(i == 0 || c[i] > c[i - 1],
                    "cuqml/cute: a ", q.size(), "-qubit gate on ",
                    torch::IntArrayRef(qubits), " lists control qubit ", c[i],
                    " more than once; its controls, in ascending order, are ",
                    torch::IntArrayRef(controls),
                    ". Each control must be a different qubit.");
        TORCH_CHECK(std::find(q.begin(), q.end(), c[i]) == q.end(),
                    "a control and a target must be different qubits; got ", c[i],
                    " in both");
    }
    TORCH_CHECK(cuqml::dense_shape_supported(static_cast<int>(q.size()),
                                             static_cast<int>(c.size())),
                "cuqml/cute: no kernel for a ", q.size(), "-qubit gate under ",
                c.size(), " control(s). Instantiated: 1 or 2 targets under up to 4 "
                "controls, and 3 or 4 targets with none.");

    // Gate and qubit list are host-side: passing them by value in the launch keeps the
    // call free of any per-launch host-to-device copy.
    auto gr = mat_re.to(torch::kCPU, torch::kFloat64).contiguous();
    auto gi = mat_im.to(torch::kCPU, torch::kFloat64).contiguous();

    cuqml::apply_dense(storage, real.data_ptr(), imag.data_ptr(),
                       gr.data_ptr<double>(), gi.data_ptr<double>(),
                       q.data(), static_cast<int>(q.size()),
                       c.data(), st.data(), static_cast<int>(c.size()),
                       static_cast<int>(n_qubits), static_cast<int>(real.size(0)),
                       at::cuda::getCurrentCUDAStream());
}

void apply_diagonal(torch::Tensor real, torch::Tensor imag, torch::Tensor params,
                    std::vector<int64_t> q0, std::vector<int64_t> q1,
                    std::vector<int64_t> slots, int64_t kind, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));
    const int n_edges = static_cast<int>(q0.size());
    TORCH_CHECK(q1.size() == q0.size() && slots.size() == q0.size(),
                "one qubit pair and one parameter slot per edge");
    TORCH_CHECK(n_edges >= 1 && n_edges <= cuqml::max_diagonal_edges(),
                "a diagonal pass carries 1..", cuqml::max_diagonal_edges(),
                " edges, got ", n_edges);
    TORCH_CHECK(params.is_cuda() && params.dim() == 2, "params must be (batch, n)");

    auto p = params.to(torch::kFloat64).contiguous();
    std::vector<int> a(q0.begin(), q0.end()), b(q1.begin(), q1.end()),
        s(slots.begin(), slots.end());

    cuqml::apply_diagonal(storage, kind ? cuqml::DiagKind::cphase : cuqml::DiagKind::rzz,
                          real.data_ptr(), imag.data_ptr(), p.data_ptr<double>(),
                          static_cast<int>(p.size(1)), a.data(), b.data(), s.data(),
                          n_edges, static_cast<int>(n_qubits),
                          static_cast<int>(real.size(0)),
                          at::cuda::getCurrentCUDAStream());
}

void apply_rotation(torch::Tensor real, torch::Tensor imag, torch::Tensor params,
                    int64_t slot, int64_t kind, std::vector<int64_t> controls,
                    std::vector<int64_t> control_states, int64_t target,
                    int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));
    TORCH_CHECK(params.is_cuda() && params.dim() == 2, "params must be (batch, n)");
    TORCH_CHECK(controls.size() == control_states.size(), "one polarity per control");

    std::vector<int64_t> all(controls);
    all.push_back(target);
    std::sort(all.begin(), all.end());
    auto q = check_qubits(all, n_qubits, 5);

    std::vector<int> states;
    for (int64_t qi : q)
        if (qi != target)
            states.push_back(static_cast<int>(
                control_states[std::find(controls.begin(), controls.end(), qi) -
                               controls.begin()]));

    auto p = params.to(torch::kFloat64).contiguous();
    cuqml::apply_rotation(storage, static_cast<cuqml::RotKind>(kind),
                          real.data_ptr(), imag.data_ptr(), p.data_ptr<double>(),
                          static_cast<int>(p.size(1)), static_cast<int>(slot),
                          q.data(), states.data(), static_cast<int>(target),
                          static_cast<int>(q.size()), static_cast<int>(n_qubits),
                          static_cast<int>(real.size(0)),
                          at::cuda::getCurrentCUDAStream());
}

/// Partial sums, shaped so a deterministic torch reduction finishes them.
/// Partial sums for a reduction over `2^n_qubits` items, one row per block.
///
/// `n_qubits` is the *work*, not the register width: a gate gradient sweeps the outer
/// problems, `2^(n - k)` of them, so sizing on `n` would launch blocks with nothing to do
/// and, at mid sizes, spend more on the launch than on the reduction.
torch::Tensor partials_for(const torch::Tensor& real, int64_t n_qubits, int64_t terms) {
    const int64_t blocks = cuqml::reduction_blocks(static_cast<int>(n_qubits));
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(real.device());
    return torch::empty({real.size(0), blocks, terms}, opts);
}

torch::Tensor expectation_pauli(torch::Tensor real, torch::Tensor imag, int64_t qubit,
                                bool is_y, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));
    TORCH_CHECK(qubit >= 0 && qubit < n_qubits, "qubit out of range");
    auto partials = partials_for(real, n_qubits, 1);
    cuqml::expectation_pauli(storage, real.data_ptr(), imag.data_ptr(),
                             static_cast<int>(qubit), is_y, partials.data_ptr<double>(),
                             static_cast<int>(partials.size(1)),
                             static_cast<int>(n_qubits), static_cast<int>(real.size(0)),
                             at::cuda::getCurrentCUDAStream());
    return partials.sum(1).squeeze(1);
}

torch::Tensor rotation_gradient(torch::Tensor state_real, torch::Tensor state_imag,
                                torch::Tensor adj_real, torch::Tensor adj_imag,
                                torch::Tensor params, int64_t slot, int64_t kind,
                                std::vector<int64_t> controls,
                                std::vector<int64_t> control_states, int64_t target,
                                int64_t n_qubits, bool propagate) {
    const c10::cuda::CUDAGuard guard(state_real.device());
    const auto storage = check_state(state_real, state_imag, static_cast<int>(n_qubits));
    TORCH_CHECK(check_state(adj_real, adj_imag, static_cast<int>(n_qubits)) == storage,
                "cuqml/cute: the state and its adjoint must be the same dtype");

    std::vector<int64_t> all(controls);
    all.push_back(target);
    std::sort(all.begin(), all.end());
    auto q = check_qubits(all, n_qubits, 5);
    std::vector<int> states;
    for (int64_t qi : q)
        if (qi != target)
            states.push_back(static_cast<int>(
                control_states[std::find(controls.begin(), controls.end(), qi) -
                               controls.begin()]));

    auto p = params.to(torch::kFloat64).contiguous();
    auto partials = partials_for(state_real, n_qubits - (int64_t)q.size(), 1);
    cuqml::rotation_gradient(storage, static_cast<cuqml::RotKind>(kind),
                             state_real.data_ptr(), state_imag.data_ptr(),
                             adj_real.data_ptr(), adj_imag.data_ptr(),
                             p.data_ptr<double>(), static_cast<int>(p.size(1)),
                             static_cast<int>(slot), q.data(), states.data(),
                             static_cast<int>(target), static_cast<int>(q.size()),
                             propagate, partials.data_ptr<double>(),
                             static_cast<int>(partials.size(1)),
                             static_cast<int>(n_qubits),
                             static_cast<int>(state_real.size(0)),
                             at::cuda::getCurrentCUDAStream());
    return partials.sum(1).squeeze(1);
}

torch::Tensor diagonal_gradient(torch::Tensor state_real, torch::Tensor state_imag,
                                torch::Tensor adj_real, torch::Tensor adj_imag,
                                std::vector<int64_t> q0, std::vector<int64_t> q1,
                                int64_t kind, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(state_real.device());
    const auto storage = check_state(state_real, state_imag, static_cast<int>(n_qubits));
    TORCH_CHECK(check_state(adj_real, adj_imag, static_cast<int>(n_qubits)) == storage,
                "cuqml/cute: the state and its adjoint must be the same dtype");
    const int n_edges = static_cast<int>(q0.size());
    TORCH_CHECK(n_edges >= 1 && n_edges <= cuqml::max_gradient_edges(),
                "a gradient pass carries 1..", cuqml::max_gradient_edges(), " edges");
    std::vector<int> a(q0.begin(), q0.end()), b(q1.begin(), q1.end());
    auto partials = partials_for(state_real, n_qubits, n_edges);
    cuqml::diagonal_gradient(storage, kind ? cuqml::DiagKind::cphase : cuqml::DiagKind::rzz,
                             state_real.data_ptr(), state_imag.data_ptr(),
                             adj_real.data_ptr(), adj_imag.data_ptr(), a.data(),
                             b.data(), n_edges, partials.data_ptr<double>(),
                             static_cast<int>(partials.size(1)),
                             static_cast<int>(n_qubits),
                             static_cast<int>(state_real.size(0)),
                             at::cuda::getCurrentCUDAStream());
    return partials.sum(1);
}

// A layer is a list of gates, not a new kernel: the descriptors are read on the host and
// each gate takes the launch it would have taken alone, so a layer costs one Python call
// instead of one per gate without duplicating any device code.
void apply_dense_layer(torch::Tensor real, torch::Tensor imag, torch::Tensor gates,
                       std::vector<int64_t> active, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));
    TORCH_CHECK(gates.numel() == n_qubits * 8, "gates must be (n_qubits, 8)");
    auto q = check_disjoint(active, n_qubits);
    auto g = gates.to(torch::kCPU, torch::kFloat64).contiguous();

    cuqml::apply_dense_layer(storage, real.data_ptr(), imag.data_ptr(),
                            g.data_ptr<double>(), q.data(), static_cast<int>(q.size()),
                            static_cast<int>(n_qubits),
                            static_cast<int>(real.size(0)),
                            at::cuda::getCurrentCUDAStream());
}

void apply_masked_chain(torch::Tensor real, torch::Tensor imag, torch::Tensor mat_re,
                        torch::Tensor mat_im, std::vector<int64_t> controls,
                        std::vector<int64_t> targets, int64_t n_qubits) {
    const c10::cuda::CUDAGuard guard(real.device());
    const auto storage = check_state(real, imag, static_cast<int>(n_qubits));
    TORCH_CHECK(mat_re.numel() == 4 && mat_im.numel() == 4, "gate must be 2x2");
    TORCH_CHECK(controls.size() == targets.size(), "one target per control");
    for (size_t i = 0; i < controls.size(); ++i)
        TORCH_CHECK(controls[i] != targets[i] && controls[i] >= 0 && targets[i] >= 0 &&
                    controls[i] < n_qubits && targets[i] < n_qubits,
                    "control and target must be distinct qubits in range");
    auto gr = mat_re.to(torch::kCPU, torch::kFloat64).contiguous();
    auto gi = mat_im.to(torch::kCPU, torch::kFloat64).contiguous();
    std::vector<int> c(controls.begin(), controls.end());
    std::vector<int> t(targets.begin(), targets.end());

    cuqml::apply_masked_chain(storage, real.data_ptr(), imag.data_ptr(),
                             gr.data_ptr<double>(), gi.data_ptr<double>(), c.data(),
                             t.data(), static_cast<int>(t.size()),
                             static_cast<int>(n_qubits),
                             static_cast<int>(real.size(0)),
                             at::cuda::getCurrentCUDAStream());
}

}  // namespace

void register_bindings(pybind11::module& m) {
    m.def("apply_dense", &apply_dense,
          "Apply a dense 2^k x 2^k complex matrix to k qubits under c controls, in place",
          py::arg("real"), py::arg("imag"), py::arg("mat_re"), py::arg("mat_im"),
          py::arg("qubits"), py::arg("controls"), py::arg("control_states"),
          py::arg("n_qubits"));
    m.def("rotation_gradient", &rotation_gradient,
          "Re<adj| dG/dtheta |state> for a rotation, optionally controlled",
          py::arg("state_real"), py::arg("state_imag"), py::arg("adj_real"),
          py::arg("adj_imag"), py::arg("params"), py::arg("slot"), py::arg("kind"),
          py::arg("controls"), py::arg("control_states"), py::arg("target"),
          py::arg("n_qubits"), py::arg("propagate") = false);
    m.def("diagonal_gradient", &diagonal_gradient,
          "dE/dtheta for every edge of a diagonal layer, in one pass",
          py::arg("state_real"), py::arg("state_imag"), py::arg("adj_real"),
          py::arg("adj_imag"), py::arg("q0"), py::arg("q1"), py::arg("kind"),
          py::arg("n_qubits"));
    m.def("max_gradient_edges", &cuqml::max_gradient_edges,
          "Edges one gradient pass can carry");
    m.def("reduce_pauli", &expectation_pauli,
          "<X_q> or <Y_q>", py::arg("real"), py::arg("imag"), py::arg("qubit"),
          py::arg("is_y"), py::arg("n_qubits"));
    m.def("apply_diagonal", &apply_diagonal,
          "Apply one diagonal phase pass over a run of two-qubit terms, in place",
          py::arg("real"), py::arg("imag"), py::arg("params"), py::arg("q0"),
          py::arg("q1"), py::arg("slots"), py::arg("kind"), py::arg("n_qubits"));
    m.def("max_diagonal_edges", &cuqml::max_diagonal_edges,
          "Edges one diagonal pass can carry");
    m.def("apply_rotation", &apply_rotation,
          "Apply RX/RY/RZ/phase generated per sample, optionally controlled, in place",
          py::arg("real"), py::arg("imag"), py::arg("params"), py::arg("slot"),
          py::arg("kind"), py::arg("controls"), py::arg("control_states"),
          py::arg("target"), py::arg("n_qubits"));
    m.def("apply_dense_layer", &apply_dense_layer,
          "Apply one single-qubit gate per active qubit, in place",
          py::arg("real"), py::arg("imag"), py::arg("gates"), py::arg("active"),
          py::arg("n_qubits"));
    m.def("apply_masked_chain", &apply_masked_chain,
          "Apply a 2x2 down a chain of (control, target) pairs, in order",
          py::arg("real"), py::arg("imag"), py::arg("mat_re"), py::arg("mat_im"),
          py::arg("controls"), py::arg("targets"), py::arg("n_qubits"));
}
