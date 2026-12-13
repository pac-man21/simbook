// Measurements behind the two integrator figures.
//
//   integrator_convergence.csv   error after a fixed time against step size
//   integrator_energy.csv        energy error over 50 orbits at a fixed step
//
// The test problem is two bodies (masses 0.7 and 0.3) on a Kepler orbit with
// eccentricity 0.5, for which the exact position at any time is known.
//
// Usage: integrator_study OUTPUT_DIR

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <span>
#include <vector>

#include "simbook/core/convergence.hpp"
#include "simbook/core/integrators.hpp"
#include "simbook/core/vec2.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

const double ecc = 0.5;
const std::vector<double> masses{0.7, 0.3};

void accel(std::span<const Vec2> x, std::span<Vec2> a) { direct_accelerations(x, masses, 0.0, a); }

// Both bodies at closest approach, centre of mass at rest at the origin.
// Semi-major axis 1 and total mass 1, so the period is 2 pi.
void start(std::vector<Vec2>& x, std::vector<Vec2>& v) {
  const Vec2 r{1 - ecc, 0}, u{0, std::sqrt((1 + ecc) / (1 - ecc))};
  x = {-masses[1] * r, masses[0] * r};
  v = {-masses[1] * u, masses[0] * u};
}

// One step of method 0 (Euler), 1 (leapfrog) or 2 (Yoshida).
void step(int method, std::vector<Vec2>& x, std::vector<Vec2>& v, std::vector<Vec2>& a, double h) {
  if (method == 0) euler_step(std::span(x), std::span(v), h, accel);
  if (method == 1) leapfrog_step(std::span(x), std::span(v), std::span(a), h, accel);
  if (method == 2) yoshida4_step(std::span(x), std::span(v), std::span(a), h, accel);
}

// Error in the separation vector after time T, against the exact orbit.
double error_after(int method, double T, double h) {
  std::vector<Vec2> x, v, a(2);
  start(x, v);
  accel(x, a);
  const int steps = static_cast<int>(std::round(T / h));
  for (int s = 0; s < steps; ++s) step(method, x, v, a, h);

  double E = T;  // eccentric anomaly from Kepler's equation, by Newton's method
  for (int it = 0; it < 50; ++it) E -= (E - ecc * std::sin(E) - T) / (1 - ecc * std::cos(E));
  const Vec2 exact{std::cos(E) - ecc, std::sqrt(1 - ecc * ecc) * std::sin(E)};
  return norm((x[1] - x[0]) - exact);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: integrator_study OUTPUT_DIR\n";
    return 2;
  }
  const std::filesystem::path out = argv[1];
  std::filesystem::create_directories(out);
  const char* names[3] = {"Euler", "leapfrog", "Yoshida 4"};

  // Error after T = 3 (about half an orbit) for step sizes from 0.06 down.
  {
    const double T = 3.0;
    const auto hs = halving_steps(T / 50, 9);
    ConvergenceResult result[3];
    for (int method = 0; method < 3; ++method) {
      result[method] = convergence_study(hs, [&](double h) { return error_after(method, T, h); });
      print(result[method], names[method]);
    }
    std::ofstream f(out / "integrator_convergence.csv");
    f << "h,euler,leapfrog,yoshida4\n";
    for (std::size_t i = 0; i < hs.size(); ++i)
      f << hs[i] << ',' << result[0].error[i] << ',' << result[1].error[i] << ','
        << result[2].error[i] << '\n';
  }

  // Relative energy error against time, 200 steps per orbit for 50 orbits.
  // Euler is stopped after 10 orbits: by then its orbit has long since
  // stopped resembling the real one.
  {
    const double period = 2 * std::numbers::pi;
    const int per_orbit = 200, orbits = 50;
    const double h = period / per_orbit;
    std::ofstream f(out / "integrator_energy.csv");
    f << "orbits,euler,leapfrog,yoshida4\n";

    std::vector<Vec2> x[3], v[3], a[3];
    for (int method = 0; method < 3; ++method) {
      start(x[method], v[method]);
      a[method].resize(2);
      accel(x[method], a[method]);
    }
    const double e0 = kinetic_energy(v[0], masses) + potential_energy(x[0], masses, 0.0);
    for (int s = 1; s <= orbits * per_orbit; ++s) {
      f << static_cast<double>(s) / per_orbit;
      for (int method = 0; method < 3; ++method) {
        if (method == 0 && s > 10 * per_orbit) {
          f << ',';
          continue;
        }
        step(method, x[method], v[method], a[method], h);
        const double e = kinetic_energy(v[method], masses) + potential_energy(x[method], masses, 0.0);
        f << ',' << e / e0 - 1;
      }
      f << '\n';
    }
  }

  std::cout << "wrote " << out.string() << "/integrator_{convergence,energy}.csv\n";
  return 0;
}
