// Storage dtype and the type arithmetic is carried out in.
//
// The state is stored as float (option fp32, the default) or double (fp64), and the
// kernels compute in `acc_t` of it, which is the same type: float arithmetic on a float
// state, double on a double one. The indirection is kept because the primitives are
// templated on the storage type and read through `to_acc` / `from_acc`, the identity at
// either precision -- this header is what makes the templates resolve rather than a
// conversion layer that costs anything.
//
// Reductions are a separate matter and deliberately unaffected: `reduce.cu` and
// `backward.cu` sum their per-block partials in double regardless, because that is
// one value per thread rather than one per amplitude.

#pragma once

#include <cuda_runtime.h>

namespace cuqml {

template <typename T> struct Accumulator { using type = T; };
template <typename T> using acc_t = typename Accumulator<T>::type;

__device__ __forceinline__ float to_acc(float v) { return v; }
__device__ __forceinline__ double to_acc(double v) { return v; }

template <typename T> __device__ __forceinline__ T from_acc(acc_t<T> v);
template <> __device__ __forceinline__ float from_acc<float>(float v) { return v; }
template <> __device__ __forceinline__ double from_acc<double>(double v) { return v; }

/// Which type a state's untyped pointers hold. Host functions take it beside them, and
/// `with_storage` turns it into the type the kernels are instantiated on.
enum class Storage { f32, f64 };

template <typename F>
inline void with_storage(Storage storage, F&& launch) {
    if (storage == Storage::f64) launch(double{});
    else launch(float{});
}

// sin and cos of `x` radians, accurate in the type they are computed in.
//
// The build passes --use_fast_math, which turns sinf/cosf/sincosf into __sinf/__cosf/
// __sincosf: ~3e-7 off near zero, 1.4e-4 off by |x| = 1000, and cos^2 + sin^2 misses 1
// by up to 5e-7. Every rotation came out slightly non-unitary, gates sharing an angle
// compounded it (a layer's gradients were 4.5e-5 off together), and a trained angle,
// which is unbounded, drifted further. This is Cody-Waite reduction to [-pi/4, pi/4]
// -- pi/2 in three parts, the first two short enough that k times them is exact -- and
// Cephes' single-precision minimax polynomials: within 7.1e-8 of sin and cos for every
// |x| measured up to 2e4, in plain float multiply-adds the flag cannot substitute and a
// bandwidth-bound kernel does not notice. (sincospif was measured too: its x / pi
// rounding grows with x, to 8.8e-5 by 1000.)
__device__ __forceinline__ void sincos_accurate(float x, float* s, float* c) {
    const float k = rintf(x * 0.636619772367581343f);          // nearest multiple of pi/2
    float r = fmaf(k, -1.5703125f, x);
    r = fmaf(k, -4.83751296997070312e-4f, r);
    r = fmaf(k, -7.54978995489188216e-8f, r);                   // r in [-pi/4, pi/4]
    const float r2 = r * r;
    float ps = fmaf(r2, -1.9515295891e-4f, 8.3321608736e-3f);
    ps = fmaf(r2, ps, -1.6666654611e-1f);
    const float sr = fmaf(r * r2, ps, r);
    float pc = fmaf(r2, 2.443315711809948e-5f, -1.388731625493765e-3f);
    pc = fmaf(r2, pc, 4.166664568298827e-2f);
    pc = fmaf(r2, pc, -0.5f);
    const float cr = fmaf(r2, pc, 1.0f);
    switch (static_cast<int>(k) & 3) {                         // the quadrant
        case 0:  *s =  sr; *c =  cr; break;
        case 1:  *s =  cr; *c = -sr; break;
        case 2:  *s = -sr; *c = -cr; break;
        default: *s = -cr; *c =  sr; break;
    }
}
__device__ __forceinline__ void sincos_accurate(double x, double* s, double* c) {
    sincos(x, s, c);
}

}  // namespace cuqml
