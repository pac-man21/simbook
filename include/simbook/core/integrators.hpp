#pragma once
// Time steppers for x'' = a(x), which is what Newton's second law looks like
// when the force depends only on positions.
//
// All three take a callable accel(x, a) that fills a[i] with the acceleration
// of body i when the bodies sit at positions x. V is the vector type, Vec2 or
// Vec3; it is worked out from the arguments.

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "simbook/core/vec2.hpp"

namespace simbook {

// Forward Euler: first order. On an orbit the energy grows every step, so the
// orbit spirals outwards. Kept as the baseline the other two are compared to.
template <class V, class Accel>
void euler_step(std::span<V> x, std::span<V> v, double h, Accel&& accel) {
  std::vector<V> a(x.size());
  accel(std::span<const V>(x), std::span<V>(a));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] += h * v[i];
    v[i] += h * a[i];
  }
}

// Leapfrog in kick-drift-kick form: second order, time-reversible and
// symplectic, so the energy error oscillates instead of growing.
//
// `a` must hold accel(x) on entry. On exit it holds accel at the new x, ready
// for the next call, so a step costs one force evaluation, the same as Euler.
template <class V, class Accel>
void leapfrog_step(std::span<V> x, std::span<V> v, std::span<V> a, double h, Accel&& accel) {
  for (std::size_t i = 0; i < x.size(); ++i) {
    v[i] += 0.5 * h * a[i];
    x[i] += h * v[i];
  }
  accel(std::span<const V>(x), a);
  for (std::size_t i = 0; i < x.size(); ++i) v[i] += 0.5 * h * a[i];
}

// Yoshida's fourth-order scheme (Phys. Lett. A 150, 1990): three leapfrog
// steps of lengths w1*h, w0*h, w1*h. The weights are chosen so that the h^3
// error terms of the three steps cancel. Note w0 is negative: the middle step
// goes backwards in time. Costs three force evaluations per step.
template <class V, class Accel>
void yoshida4_step(std::span<V> x, std::span<V> v, std::span<V> a, double h, Accel&& accel) {
  const double w1 = 1.0 / (2.0 - std::cbrt(2.0));
  const double w0 = 1.0 - 2.0 * w1;
  leapfrog_step(x, v, a, w1 * h, accel);
  leapfrog_step(x, v, a, w0 * h, accel);
  leapfrog_step(x, v, a, w1 * h, accel);
}

}  // namespace simbook
