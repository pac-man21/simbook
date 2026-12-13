// Euler, leapfrog and Yoshida against two problems with exact solutions:
//   1. a body on a spring (a = -x), which moves on a circle;
//   2. two bodies in an eccentric Kepler orbit, in the plane and tilted in 3D.
// For each we check the measured order of accuracy, and for the orbit also
// what happens to the conserved quantities over many periods.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

#include "check.hpp"
#include "simbook/core/convergence.hpp"
#include "simbook/core/integrators.hpp"
#include "simbook/core/vec2.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

enum class Method { euler, leapfrog, yoshida4 };

// Advances (x, v) by `steps` steps of size h with the chosen method.
template <class V, class Accel>
void integrate(Method method, std::vector<V>& x, std::vector<V>& v, double h, int steps, Accel&& accel) {
  std::vector<V> a(x.size());
  accel(std::span<const V>(x), std::span<V>(a));
  for (int s = 0; s < steps; ++s) {
    if (method == Method::euler) euler_step(std::span(x), std::span(v), h, accel);
    if (method == Method::leapfrog) leapfrog_step(std::span(x), std::span(v), std::span(a), h, accel);
    if (method == Method::yoshida4) yoshida4_step(std::span(x), std::span(v), std::span(a), h, accel);
  }
}

// ---- Problem 1: spring -----------------------------------------------------

void spring(std::span<const Vec2> x, std::span<Vec2> a) {
  for (std::size_t i = 0; i < x.size(); ++i) a[i] = -x[i];
}

double spring_error(Method method, double h) {
  const double T = 2.0;
  std::vector<Vec2> x{{1, 0}}, v{{0, 1}};
  integrate(method, x, v, h, static_cast<int>(std::round(T / h)), spring);
  return norm(x[0] - Vec2{std::cos(T), std::sin(T)});
}

// ---- Problem 2: Kepler orbit -----------------------------------------------
//
// Masses 0.7 and 0.3, semi-major axis 1, eccentricity 0.5, starting at closest
// approach with the centre of mass at rest at the origin. With G = 1 and total
// mass 1 the period is 2 pi.

const double ecc = 0.5;
const std::vector<double> kepler_masses{0.7, 0.3};

void kepler_start(std::vector<Vec2>& x, std::vector<Vec2>& v) {
  const Vec2 r{1 - ecc, 0};                               // separation at closest approach
  const Vec2 u{0, std::sqrt((1 + ecc) / (1 - ecc))};      // relative velocity there
  x = {-kepler_masses[1] * r, kepler_masses[0] * r};
  v = {-kepler_masses[1] * u, kepler_masses[0] * u};
}

void kepler_accel(std::span<const Vec2> x, std::span<Vec2> a) {
  direct_accelerations(x, kepler_masses, 0.0, a);
}

// Exact separation vector at time t: solve Kepler's equation
// M = E - e sin E for the eccentric anomaly E by Newton's method.
Vec2 kepler_exact(double t) {
  double E = t;
  for (int it = 0; it < 50; ++it) E -= (E - ecc * std::sin(E) - t) / (1 - ecc * std::cos(E));
  return {std::cos(E) - ecc, std::sqrt(1 - ecc * ecc) * std::sin(E)};
}

double kepler_error(Method method, double h) {
  const double T = 3.0;
  std::vector<Vec2> x, v;
  kepler_start(x, v);
  integrate(method, x, v, h, static_cast<int>(std::round(T / h)), kepler_accel);
  return norm((x[1] - x[0]) - kepler_exact(T));
}

double energy(const std::vector<Vec2>& x, const std::vector<Vec2>& v) {
  return kinetic_energy(v, kepler_masses) + potential_energy(x, kepler_masses, 0.0);
}

double angular_momentum(const std::vector<Vec2>& x, const std::vector<Vec2>& v) {
  double L = 0;
  for (int i = 0; i < 2; ++i) L += kepler_masses[i] * (x[i].x * v[i].y - x[i].y * v[i].x);
  return L;
}

// The same orbit in three dimensions: tilt its plane. `across` and `up` are
// two perpendicular unit vectors that span the tilted plane, so a point
// (p, q) of the flat orbit becomes p * across + q * up.
const Vec3 across{2.0 / 3, 2.0 / 3, 1.0 / 3};
const Vec3 up{-2.0 / 3, 1.0 / 3, 2.0 / 3};

Vec3 tilt(Vec2 p) { return p.x * across + p.y * up; }

void kepler_accel_3d(std::span<const Vec3> x, std::span<Vec3> a) {
  direct_accelerations<Vec3>(x, kepler_masses, 0.0, a);
}

double kepler_error_3d(Method method, double h) {
  const double T = 3.0;
  std::vector<Vec2> flat_x, flat_v;
  kepler_start(flat_x, flat_v);
  std::vector<Vec3> x{tilt(flat_x[0]), tilt(flat_x[1])}, v{tilt(flat_v[0]), tilt(flat_v[1])};
  integrate(method, x, v, h, static_cast<int>(std::round(T / h)), kepler_accel_3d);
  return norm((x[1] - x[0]) - tilt(kepler_exact(T)));
}

}  // namespace

int main() {
  // Order of accuracy on both problems.
  {
    const auto hs = halving_steps(0.1, 6);
    const auto e = convergence_study(hs, [](double h) { return spring_error(Method::euler, h); });
    const auto l = convergence_study(hs, [](double h) { return spring_error(Method::leapfrog, h); });
    const auto y = convergence_study(hs, [](double h) { return spring_error(Method::yoshida4, h); });
    print(e, "spring, Euler");
    print(l, "spring, leapfrog");
    print(y, "spring, Yoshida 4");
    CHECK_NEAR(e.order.back(), 1.0, 0.05);
    CHECK_NEAR(l.order.back(), 2.0, 0.05);
    CHECK_NEAR(y.order.back(), 4.0, 0.05);
  }
  {
    const auto hs = halving_steps(3.0 / 200, 6);
    const auto e = convergence_study(hs, [](double h) { return kepler_error(Method::euler, h); });
    const auto l = convergence_study(hs, [](double h) { return kepler_error(Method::leapfrog, h); });
    const auto y = convergence_study(hs, [](double h) { return kepler_error(Method::yoshida4, h); });
    print(e, "Kepler, Euler");
    print(l, "Kepler, leapfrog");
    print(y, "Kepler, Yoshida 4");
    CHECK_NEAR(e.order.back(), 1.0, 0.1);
    CHECK_NEAR(l.order.back(), 2.0, 0.05);
    CHECK_NEAR(y.order.back(), 4.0, 0.1);
    // At equal step size the higher-order method should simply be better.
    CHECK(y.error.back() < 1e-4 * l.error.back());
    CHECK(l.error.back() < 1e-2 * e.error.back());
  }

  // The same in three dimensions, on the tilted orbit. The errors should be
  // the same numbers as in the plane, because nothing in the method prefers a
  // direction.
  {
    const auto hs = halving_steps(3.0 / 200, 6);
    const auto e = convergence_study(hs, [](double h) { return kepler_error_3d(Method::euler, h); });
    const auto l = convergence_study(hs, [](double h) { return kepler_error_3d(Method::leapfrog, h); });
    const auto y = convergence_study(hs, [](double h) { return kepler_error_3d(Method::yoshida4, h); });
    print(l, "Kepler in 3D, leapfrog");
    CHECK_NEAR(e.order.back(), 1.0, 0.1);
    CHECK_NEAR(l.order.back(), 2.0, 0.05);
    CHECK_NEAR(y.order.back(), 4.0, 0.1);
    CHECK_NEAR(l.error[2] / kepler_error(Method::leapfrog, hs[2]), 1.0, 1e-6);

    // Angular momentum is now a vector, along the normal of the orbit's
    // plane. Leapfrog keeps all three components, so the orbit stays in its
    // plane.
    std::vector<Vec2> flat_x, flat_v;
    kepler_start(flat_x, flat_v);
    std::vector<Vec3> x{tilt(flat_x[0]), tilt(flat_x[1])}, v{tilt(flat_v[0]), tilt(flat_v[1])};
    auto angular_momentum_3d = [&] {
      return kepler_masses[0] * cross(x[0], v[0]) + kepler_masses[1] * cross(x[1], v[1]);
    };
    const Vec3 L0 = angular_momentum_3d();
    CHECK_NEAR(norm(cross(L0, cross(across, up))), 0.0, 1e-15);  // L0 is along the plane's normal
    integrate(Method::leapfrog, x, v, 2 * std::numbers::pi / 200, 100 * 200, kepler_accel_3d);
    CHECK_NEAR(norm(angular_momentum_3d() - L0) / norm(L0), 0.0, 1e-12);
  }

  // The exact solution we compare against must itself be right: after one
  // period the separation is back where it started.
  CHECK_NEAR(norm(kepler_exact(2 * std::numbers::pi) - Vec2{1 - ecc, 0}), 0.0, 1e-13);

  // Leapfrog and Yoshida are time-reversible: go forward, flip the
  // velocities, take the same number of steps, and you are back at the start
  // up to round-off. Euler is not.
  for (Method method : {Method::euler, Method::leapfrog, Method::yoshida4}) {
    std::vector<Vec2> x, v, x0, v0;
    kepler_start(x, v);
    x0 = x;
    integrate(method, x, v, 0.01, 500, kepler_accel);
    for (Vec2& u : v) u = -u;
    integrate(method, x, v, 0.01, 500, kepler_accel);
    const double gap = norm(x[0] - x0[0]) + norm(x[1] - x0[1]);
    if (method == Method::euler) CHECK(gap > 1e-3);
    else CHECK_NEAR(gap, 0.0, 1e-11);
  }

  // Conserved quantities over 100 orbits at 200 steps per orbit.
  {
    const double period = 2 * std::numbers::pi;
    const int steps_per_orbit = 200, orbits = 100;
    const double h = period / steps_per_orbit;

    // Largest relative energy error seen during orbits [first, last).
    auto worst_energy_error = [&](Method method, int first, int last) {
      std::vector<Vec2> x, v;
      kepler_start(x, v);
      const double e0 = energy(x, v);
      integrate(method, x, v, h, first * steps_per_orbit, kepler_accel);
      double worst = 0;
      for (int s = 0; s < (last - first) * steps_per_orbit; ++s) {
        integrate(method, x, v, h, 1, kepler_accel);
        worst = std::max(worst, std::abs(energy(x, v) / e0 - 1));
      }
      return worst;
    };

    // Leapfrog: the energy error is small and no worse at the end than at
    // the start. That is the practical meaning of "symplectic".
    const double early = worst_energy_error(Method::leapfrog, 0, 5);
    const double late = worst_energy_error(Method::leapfrog, orbits - 5, orbits);
    std::cout << "leapfrog energy error: first 5 orbits " << early << ", last 5 " << late << "\n";
    CHECK(early < 5e-3);
    CHECK(late < 1.05 * early);

    // Euler at the same step size: the error is large and keeps growing.
    const double euler_early = worst_energy_error(Method::euler, 0, 1);
    const double euler_later = worst_energy_error(Method::euler, 4, 5);
    std::cout << "Euler energy error: orbit 1 " << euler_early << ", orbit 5 " << euler_later << "\n";
    CHECK(euler_early > 10 * early);
    CHECK(euler_later > euler_early);

    // Gravity is a central force, and leapfrog keeps the angular momentum of
    // such a system exactly; only round-off changes it.
    std::vector<Vec2> x, v;
    kepler_start(x, v);
    const double L0 = angular_momentum(x, v);
    integrate(Method::leapfrog, x, v, h, orbits * steps_per_orbit, kepler_accel);
    CHECK_NEAR(angular_momentum(x, v) / L0, 1.0, 1e-12);

    // Total momentum starts at zero and must stay there.
    const Vec2 p = kepler_masses[0] * v[0] + kepler_masses[1] * v[1];
    CHECK_NEAR(norm(p), 0.0, 1e-12);
  }

  return simbook_test::failures();
}
