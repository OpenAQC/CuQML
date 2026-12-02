#pragma once

// A rotation's matrix and its derivative, both generated from the angle in registers.
//
// Building the 2x2 per thread measures faster than reading a per-sample matrix from
// memory, and the derivative is the same shape at the same angle — so the forward gate and
// the gradient share one definition rather than two that must be kept in step.

#include "precision.cuh"

namespace cuqml {

enum class RotKind { rx = 0, ry = 1, rz = 2, phase = 3 };

/// A 2x2 complex matrix, row-major, split into real and imaginary parts.
template <typename A>
struct Mat2 {
    A re[4], im[4];
};

template <typename A>
__device__ __forceinline__ void sincos_acc(A theta, A* s, A* c) {
    sincos_accurate(theta, s, c);
}

/// `G(theta)`.
template <typename A>
__device__ __forceinline__ Mat2<A> rotation(RotKind kind, A theta) {
    Mat2<A> g{};
    A s, c;
    sincos_acc(theta * A(0.5), &s, &c);
    switch (kind) {
        case RotKind::rx:                        // [[c, -is], [-is, c]]
            g.re[0] = c; g.re[3] = c; g.im[1] = -s; g.im[2] = -s; break;
        case RotKind::ry:                        // [[c, -s], [s, c]]
            g.re[0] = c; g.re[1] = -s; g.re[2] = s; g.re[3] = c; break;
        case RotKind::rz:                        // diag(e^-it/2, e^it/2)
            g.re[0] = c; g.im[0] = -s; g.re[3] = c; g.im[3] = s; break;
        case RotKind::phase: {                   // diag(1, e^it)
            A s1, c1;
            sincos_acc(theta, &s1, &c1);
            g.re[0] = A(1); g.re[3] = c1; g.im[3] = s1; break;
        }
    }
    return g;
}

/// `dG/dtheta`, at the same angle the gate ran at.
template <typename A>
__device__ __forceinline__ Mat2<A> rotation_derivative(RotKind kind, A theta) {
    Mat2<A> d{};
    A s, c;
    sincos_acc(theta * A(0.5), &s, &c);
    const A h = A(0.5);
    switch (kind) {
        case RotKind::rx:                     // 0.5 * [[-s, -ic], [-ic, -s]]
            d.re[0] = -h * s; d.re[3] = -h * s;
            d.im[1] = -h * c; d.im[2] = -h * c; break;
        case RotKind::ry:                     // 0.5 * [[-s, -c], [c, -s]]
            d.re[0] = -h * s; d.re[1] = -h * c;
            d.re[2] = h * c;  d.re[3] = -h * s; break;
        case RotKind::rz:                     // 0.5 * diag(-i e^-it/2, i e^it/2)
            d.re[0] = -h * s; d.im[0] = -h * c;
            d.re[3] = -h * s; d.im[3] = h * c;  break;
        case RotKind::phase: {                // diag(0, i e^it)
            A s1, c1;
            sincos_acc(theta, &s1, &c1);
            d.re[3] = -s1; d.im[3] = c1; break;
        }
    }
    return d;
}

}  // namespace cuqml
