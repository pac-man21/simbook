// Two disc galaxies fall past each other on a parabolic orbit.
//
// Each galaxy is a heavy core with a disc of stars in circular orbit around
// it. Every star pulls on every other star, so this is a full N-body problem:
// the forces come from the Barnes-Hut tree and the time stepping is leapfrog.
//
// Galaxy A spins in the same sense as the two galaxies swing past each other
// (prograde); galaxy B spins the opposite way (retrograde). Toomre & Toomre
// (ApJ 178, 1972) showed with far simpler models that it is prograde discs
// that throw out long tidal tails. That is the thing to look for in the
// output.
//
// Usage: galaxy_collision OUTPUT_DIR [STARS_PER_GALAXY] [END_TIME]
//
// Units: G = 1, each galaxy has total mass 1 and disc radius 1.

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "simbook/core/integrators.hpp"
#include "simbook/core/vec2.hpp"
#include "simbook/nbody/barnes_hut.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

const double core_mass = 0.92;  // the rest of the galaxy's unit mass is in the disc
const double inner_radius = 0.15, outer_radius = 1.0;
const double softening = 0.03;
const double theta = 0.5;       // tree opening angle
const double time_step = 0.004; // about 1/100 of the shortest orbital period in the disc

// Appends one galaxy to (x, v, m): the core first, then `stars` disc stars.
// spin = +1 for anticlockwise rotation, -1 for clockwise.
void add_galaxy(int stars, Vec2 centre, Vec2 velocity, int spin, std::mt19937_64& rng,
                std::vector<Vec2>& x, std::vector<Vec2>& v, std::vector<double>& m) {
  const std::size_t first = x.size();
  std::uniform_real_distribution<double> u(0.0, 1.0);

  x.push_back({0, 0});
  m.push_back(core_mass);
  // Radius uniform between the inner and outer edge, so the surface density
  // falls off like 1/r and the disc is brightest in the middle.
  for (int i = 0; i < stars; ++i) {
    const double r = inner_radius + (outer_radius - inner_radius) * u(rng);
    const double angle = 2 * std::numbers::pi * u(rng);
    x.push_back({r * std::cos(angle), r * std::sin(angle)});
    m.push_back((1 - core_mass) / stars);
  }

  // For a circular orbit the inward pull must equal v^2 / r. Rather than
  // guess the pull from a formula, measure it: compute the acceleration of
  // every star in this galaxy on its own and read off the inward part.
  const std::span<const Vec2> xs(x.data() + first, stars + 1);
  const std::span<const double> ms(m.data() + first, stars + 1);
  std::vector<Vec2> a(stars + 1);
  BarnesHutTree tree;
  tree.build(xs, ms);
  tree.accelerations(0.3, softening, true, a);

  v.push_back({0, 0});
  for (int i = 1; i <= stars; ++i) {
    const double r = norm(xs[i]);
    const double inward = -dot(a[i], xs[i]) / r;
    const double speed = std::sqrt(std::max(0.0, inward * r));
    v.push_back({-spin * speed * xs[i].y / r, spin * speed * xs[i].x / r});
  }

  for (std::size_t k = first; k < x.size(); ++k) {
    x[k] += centre;
    v[k] += velocity;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: galaxy_collision OUTPUT_DIR [STARS_PER_GALAXY] [END_TIME]\n";
    return 2;
  }
  const std::filesystem::path out_dir = argv[1];
  const int stars = argc > 2 ? std::stoi(argv[2]) : 20000;
  const double end_time = argc > 3 ? std::stod(argv[3]) : 16.0;
  std::filesystem::create_directories(out_dir);

  // ---- the orbit of the two galaxies ----------------------------------------
  //
  // Treat each galaxy as a point of mass 1 and put the pair on a parabola
  // (the orbit of two bodies that fall together from rest far apart) with
  // closest approach `pericentre`. For a parabola with its closest point on
  // the +x axis, at angle f from that point:
  //   separation      r = 2q / (1 + cos f)
  //   relative speed  sqrt(mu / 2q) * (-sin f, 1 + cos f),   mu = total mass.
  const double pericentre = 2.0, start_angle = -2.0, mu = 2.0;
  const double r0 = 2 * pericentre / (1 + std::cos(start_angle));
  const Vec2 separation{r0 * std::cos(start_angle), r0 * std::sin(start_angle)};
  const Vec2 relative_velocity = std::sqrt(mu / (2 * pericentre)) *
                                 Vec2{-std::sin(start_angle), 1 + std::cos(start_angle)};

  // Equal masses: each sits half the separation from the common centre. The
  // orbit runs anticlockwise, so spin +1 is prograde.
  std::mt19937_64 rng(2004);
  std::vector<Vec2> x, v;
  std::vector<double> m;
  add_galaxy(stars, 0.5 * separation, 0.5 * relative_velocity, +1, rng, x, v, m);
  add_galaxy(stars, -0.5 * separation, -0.5 * relative_velocity, -1, rng, x, v, m);
  const std::size_t n = x.size();

  BarnesHutTree tree;
  auto gravity = [&](std::span<const Vec2> pos, std::span<Vec2> acc) {
    tree.build(pos, m);
    tree.accelerations(theta, softening, true, acc);
  };

  // ---- run ---------------------------------------------------------------------
  //
  // Snapshots are raw float32 (x, y) pairs for every body, galaxy A first.
  // Energy and momentum are logged as a check on the run: the exact dynamics
  // conserve both, so how far they move measures the numerical error.
  const int steps = static_cast<int>(std::round(end_time / time_step));
  const int snapshot_every = 25;
  const int energy_every = 500;  // the energy sum is O(N^2), so not too often

  std::ofstream log(out_dir / "conservation.csv");
  log << "time,energy,momentum_x,momentum_y\n";
  auto record = [&](double t) {
    Vec2 p;
    for (std::size_t i = 0; i < n; ++i) p += m[i] * v[i];
    const double e = kinetic_energy(v, m) + potential_energy(x, m, softening);
    log << t << ',' << e << ',' << p.x << ',' << p.y << '\n';
    return e;
  };
  auto snapshot = [&](int index) {
    char name[32];
    std::snprintf(name, sizeof name, "frame_%04d.bin", index);
    std::vector<float> buffer(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
      buffer[2 * i] = static_cast<float>(x[i].x);
      buffer[2 * i + 1] = static_cast<float>(x[i].y);
    }
    std::ofstream f(out_dir / name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size() * sizeof(float)));
  };

  std::vector<Vec2> a(n);
  gravity(x, a);
  const double e0 = record(0);
  snapshot(0);
  double e_last = e0;
  for (int s = 1; s <= steps; ++s) {
    leapfrog_step(std::span(x), std::span(v), std::span(a), time_step, gravity);
    if (s % snapshot_every == 0) snapshot(s / snapshot_every);
    if (s % energy_every == 0 || s == steps) {
      e_last = record(s * time_step);
      std::printf("t = %6.2f   energy error %+.2e\n", s * time_step, e_last / e0 - 1);
    }
  }

  std::ofstream(out_dir / "run.txt") << n << ' ' << stars + 1 << ' ' << steps / snapshot_every + 1
                                     << ' ' << snapshot_every * time_step << '\n';
  std::printf("%zu bodies, %d steps, relative energy change %+.2e\n", n, steps, e_last / e0 - 1);
  return 0;
}
