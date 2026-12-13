// Walk on spheres against functions that are known to satisfy Laplace's
// equation, so that the right answer at any interior point is just the
// function's value there.
//
// The estimates are random, but every run of this file uses the same seeds
// and therefore the same walks, so the checks cannot fail by bad luck.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "check.hpp"
#include "simbook/core/convergence.hpp"
#include "simbook/core/vec2.hpp"
#include "simbook/montecarlo/walk_on_spheres.hpp"

using namespace simbook;

namespace {

// Regions, each given by the distance from an inside point to its boundary.
double disc(Vec2 p) { return 1 - norm(p); }                                    // unit disc
double square(Vec2 p) { return std::min({p.x, 1 - p.x, p.y, 1 - p.y}); }       // unit square
double ball(Vec3 p) { return 1 - norm(p); }                                    // unit ball
double cube(Vec3 p) { return std::min({p.x, 1 - p.x, p.y, 1 - p.y, p.z, 1 - p.z}); }

// Harmonic functions: each has zero Laplacian, as one can check by hand.
double saddle(Vec2 p) { return p.x * p.x - p.y * p.y; }
double cubic(Vec2 p) { return p.x * p.x * p.x - 3 * p.x * p.y * p.y; }
double wave(Vec2 p) { return std::exp(p.x) * std::sin(p.y); }
double saddle_3d(Vec3 p) { return p.x * p.x + p.y * p.y - 2 * p.z * p.z; }
// The potential of a point charge sitting outside the region, at (2, 0.3, -1).
double charge(Vec3 p) { return 1 / norm(p - Vec3{2, 0.3, -1}); }

}  // namespace

int main() {
  // ---- the random numbers ------------------------------------------------------

  // Uniform numbers: mean 1/2, variance 1/12, all inside [0, 1).
  {
    SplitMix64 rng{42};
    const int n = 1000000;
    double sum = 0, sum_sq = 0, lowest = 1, highest = 0;
    for (int i = 0; i < n; ++i) {
      const double u = rng.uniform();
      sum += u;
      sum_sq += u * u;
      lowest = std::min(lowest, u);
      highest = std::max(highest, u);
    }
    CHECK(lowest >= 0 && highest < 1);
    CHECK_NEAR(sum / n, 0.5, 4 * std::sqrt(1.0 / 12 / n));
    CHECK_NEAR(sum_sq / n - 0.25, 1.0 / 12, 1e-3);
  }

  // Directions: unit length, and no direction preferred. For a uniform
  // direction the mean is zero and the mean of each squared component is
  // 1 / dimension.
  {
    SplitMix64 rng{7};
    const int n = 400000;
    Vec2 mean2;
    Vec3 mean3, squares3;
    double worst_length = 0;
    for (int i = 0; i < n; ++i) {
      const Vec2 d2 = random_direction<Vec2>(rng);
      const Vec3 d3 = random_direction<Vec3>(rng);
      worst_length = std::max({worst_length, std::abs(norm(d2) - 1), std::abs(norm(d3) - 1)});
      mean2 += d2;
      mean3 += d3;
      squares3 += Vec3{d3.x * d3.x, d3.y * d3.y, d3.z * d3.z};
    }
    CHECK_NEAR(worst_length, 0.0, 1e-14);
    CHECK_NEAR(norm(mean2) / n, 0.0, 0.01);
    CHECK_NEAR(norm(mean3) / n, 0.0, 0.01);
    CHECK_NEAR(squares3.x / n, 1.0 / 3, 0.005);
    CHECK_NEAR(squares3.y / n, 1.0 / 3, 0.005);
    CHECK_NEAR(squares3.z / n, 1.0 / 3, 0.005);
  }

  // ---- estimates against exact values ---------------------------------------------
  //
  // Each estimate must land within 4 standard errors of the truth, by its own
  // reckoning of the standard error. (eps is small enough here that the
  // systematic error from stopping early is far below the statistical one.)
  {
    const long walks = 200000;
    const double eps = 1e-5;
    auto check = [](const char* name, WalkEstimate e, double exact) {
      std::printf("%-28s estimate %+.5f  exact %+.5f  standard error %.5f  jumps per walk %.1f\n", name,
                  e.value, exact, e.standard_error, e.mean_steps);
      CHECK(e.standard_error > 0);
      CHECK_NEAR(e.value, exact, 4 * e.standard_error);
    };
    const Vec2 a{0.3, 0.4}, b{-0.6, 0.1}, c{0.7, 0.2};
    check("disc, x^2 - y^2", walk_on_spheres(a, disc, saddle, walks, eps, 1), saddle(a));
    check("disc, x^3 - 3 x y^2", walk_on_spheres(b, disc, cubic, walks, eps, 2), cubic(b));
    check("square, exp(x) sin(y)", walk_on_spheres(c, square, wave, walks, eps, 3), wave(c));
    check("square, x^2 - y^2", walk_on_spheres(Vec2{0.05, 0.9}, square, saddle, walks, eps, 4),
          saddle({0.05, 0.9}));
    const Vec3 p{0.2, -0.3, 0.5}, q{0.8, 0.5, 0.25};
    check("ball, x^2 + y^2 - 2 z^2", walk_on_spheres(p, ball, saddle_3d, walks, eps, 5), saddle_3d(p));
    check("ball, point charge outside", walk_on_spheres(p, ball, charge, walks, eps, 6), charge(p));
    check("cube, point charge outside", walk_on_spheres(q, cube, charge, walks, eps, 7), charge(q));
  }

  // A constant on the boundary gives exactly that constant, with no scatter.
  {
    const auto e = walk_on_spheres(Vec2{0.2, 0.2}, disc, [](Vec2) { return 3.0; }, 1000, 1e-4, 8);
    CHECK(e.value == 3.0);
    CHECK_NEAR(e.standard_error, 0.0, 1e-12);
  }

  // A start that is already within eps of the boundary takes no jumps.
  {
    const auto e = walk_on_spheres(Vec2{1 - 1e-7, 0}, disc, saddle, 100, 1e-4, 9);
    CHECK(e.mean_steps == 0);
    CHECK_NEAR(e.value, 1.0, 1e-6);
  }

  // ---- the error falls like 1 / sqrt(walks) ---------------------------------------
  //
  // Measure the root-mean-square error over 200 independent repetitions at
  // each number of walks. Handing the study h = 1 / walks, the expected order
  // is 1/2.
  {
    const Vec2 a{0.3, 0.4};
    auto rms_error = [&](double one_over_walks) {
      const long walks = std::lround(1 / one_over_walks);
      double sum = 0;
      for (int rep = 0; rep < 200; ++rep) {
        const double error = walk_on_spheres(a, disc, saddle, walks, 1e-6, 1000 + rep).value - saddle(a);
        sum += error * error;
      }
      return std::sqrt(sum / 200);
    };
    const auto study = convergence_study({1.0 / 100, 1.0 / 400, 1.0 / 1600, 1.0 / 6400}, rms_error);
    print(study, "disc: rms error over 200 repetitions (h column is 1 / walks)");
    CHECK_NEAR(study.fitted_order, 0.5, 0.05);
  }

  // The standard error the function reports is honest: about 95% of
  // repetitions should fall within two of them, and about 68% within one.
  {
    const Vec2 a{0.3, 0.4};
    int within_one = 0, within_two = 0;
    const int reps = 1000;
    for (int rep = 0; rep < reps; ++rep) {
      const auto e = walk_on_spheres(a, disc, saddle, 2000, 1e-6, 5000 + rep);
      const double z = std::abs(e.value - saddle(a)) / e.standard_error;
      within_one += z < 1;
      within_two += z < 2;
    }
    std::printf("within one standard error: %.1f%%, within two: %.1f%%\n", 100.0 * within_one / reps,
                100.0 * within_two / reps);
    CHECK_NEAR(static_cast<double>(within_one) / reps, 0.683, 0.04);
    CHECK_NEAR(static_cast<double>(within_two) / reps, 0.954, 0.02);
  }

  // ---- the stopping distance --------------------------------------------------------

  // The number of jumps grows like log(1 / eps): each factor of 10 in eps
  // adds about the same number of jumps.
  {
    std::vector<double> jumps;
    for (double eps : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6})
      jumps.push_back(walk_on_spheres(Vec2{0.3, 0.4}, disc, saddle, 20000, eps, 11).mean_steps);
    std::printf("jumps per walk for eps = 1e-2 ... 1e-6:");
    for (double j : jumps) std::printf(" %.2f", j);
    std::printf("\n");
    const double first_gain = jumps[1] - jumps[0];
    for (std::size_t i = 2; i < jumps.size(); ++i) CHECK_NEAR((jumps[i] - jumps[i - 1]) / first_gain, 1.0, 0.1);
  }

  // Stopping early is a systematic error of order eps. To see it through the
  // noise, use a boundary function that changes quickly near the boundary:
  // g = distance from the centre, which on the true boundary is exactly 1.
  // Every walk stops a little inside, so the estimate is below 1 by between
  // 0 and eps.
  {
    for (double eps : {0.1, 0.01, 0.001}) {
      const auto e = walk_on_spheres(Vec2{0.3, 0.4}, disc, [](Vec2 p) { return norm(p); }, 50000, eps, 12);
      CHECK(e.value < 1 && e.value > 1 - eps);
    }
  }

  // ---- repeatability ---------------------------------------------------------------

  // Same seed, same answer. Different seed, different walks.
  {
    const auto first = walk_on_spheres(Vec2{0.3, 0.4}, disc, saddle, 5000, 1e-4, 77);
    const auto again = walk_on_spheres(Vec2{0.3, 0.4}, disc, saddle, 5000, 1e-4, 77);
    const auto other = walk_on_spheres(Vec2{0.3, 0.4}, disc, saddle, 5000, 1e-4, 78);
    CHECK(first.value == again.value && first.standard_error == again.standard_error);
    CHECK(first.mean_steps == again.mean_steps);
    CHECK(first.value != other.value);
  }

#ifdef _OPENMP
  // The walks are the same whatever the number of threads, and so is the
  // order in which their values are added up: the answer is identical.
  {
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto serial = walk_on_spheres(Vec3{0.2, -0.3, 0.5}, ball, charge, 50000, 1e-4, 13);
    omp_set_num_threads(std::max(4, threads));
    const auto parallel = walk_on_spheres(Vec3{0.2, -0.3, 0.5}, ball, charge, 50000, 1e-4, 13);
    omp_set_num_threads(threads);
    CHECK(parallel.value == serial.value);
    CHECK(parallel.standard_error == serial.standard_error);
    CHECK(parallel.mean_steps == serial.mean_steps);
  }
#endif

  return simbook_test::failures();
}
