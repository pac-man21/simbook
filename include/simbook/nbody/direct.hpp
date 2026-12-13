#pragma once
// Gravity by summing over every pair of bodies: O(N^2), exact up to round-off.
// This is the reference the Barnes-Hut tree is tested against.
//
// Units are chosen so that G = 1. `eps` is the softening length: the pull
// between two bodies is m / (r^2 + eps^2) instead of m / r^2, which keeps it
// finite when they pass very close. eps = 0 gives plain Newtonian gravity.
//
// The functions work in the plane by default. For three dimensions name the
// vector type: direct_accelerations<Vec3>(x, m, eps, a).

#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>

#include "simbook/core/vec2.hpp"

namespace simbook {

// std::type_identity_t stops the compiler trying to work V out from the
// arguments, so that a std::vector can be passed where a span is expected.
template <class V = Vec2>
void direct_accelerations(std::span<const std::type_identity_t<V>> x, std::span<const double> m,
                          double eps, std::span<std::type_identity_t<V>> a) {
  const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(x.size());
  const double eps2 = eps * eps;
  // Each body's sum is independent of the others, so the outer loop can run
  // in parallel. Using Newton's third law to halve the work would make two
  // threads write to the same a[j]. For a handful of bodies, starting the
  // threads costs more than the loop, hence the `if`.
  #pragma omp parallel for schedule(static) if (n > 500)
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    V sum;
    for (std::ptrdiff_t j = 0; j < n; ++j) {
      if (j == i) continue;
      const V d = x[j] - x[i];
      const double r2 = norm2(d) + eps2;
      sum += (m[j] / (r2 * std::sqrt(r2))) * d;
    }
    a[i] = sum;
  }
}

template <class V = Vec2>
double kinetic_energy(std::span<const std::type_identity_t<V>> v, std::span<const double> m) {
  double e = 0;
  for (std::size_t i = 0; i < v.size(); ++i) e += 0.5 * m[i] * norm2(v[i]);
  return e;
}

// Sum over pairs of -m_i m_j / sqrt(r^2 + eps^2), the potential that matches
// the softened force above.
template <class V = Vec2>
double potential_energy(std::span<const std::type_identity_t<V>> x, std::span<const double> m,
                        double eps) {
  const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(x.size());
  const double eps2 = eps * eps;
  double e = 0;
  #pragma omp parallel for schedule(dynamic, 64) reduction(+ : e) if (n > 500)
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    for (std::ptrdiff_t j = i + 1; j < n; ++j) {
      e -= m[i] * m[j] / std::sqrt(norm2(x[j] - x[i]) + eps2);
    }
  }
  return e;
}

}  // namespace simbook
