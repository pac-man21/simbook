#pragma once
// Walk on spheres: a Monte Carlo method for Laplace's equation (Muller, 1956).
//
// Suppose u satisfies  laplacian(u) = 0  inside a region and u = g on its
// boundary. Think of u as the steady temperature inside a body whose surface
// is held at temperature g. Then u at a point equals the average of u over
// any circle (in 3D, sphere) around that point that fits inside the region.
// So to estimate u(p): take the largest such circle around p, jump to a
// uniformly random point on it, and repeat from there. The jumps shrink as the
// walk nears the boundary; once it is within `eps` of it, read off g there.
// The average of g over many walks is the estimate.
//
// There is no grid. The cost is per point, not per region, and the answer
// comes with a statistical error that falls like 1 / sqrt(number of walks).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#include "simbook/core/vec2.hpp"

namespace simbook {

// A small random number generator (SplitMix64, Steele et al. 2014). Every walk
// gets its own, started from the seed and the walk's number, so a walk's path
// does not depend on which thread runs it or on how many threads there are.
struct SplitMix64 {
  std::uint64_t state;

  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, 1).
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

// A uniformly random direction: a point on the unit circle or unit sphere.
template <class V>
V random_direction(SplitMix64& rng) {
  const double angle = 2 * std::numbers::pi * rng.uniform();
  V d;
  if constexpr (V::dim == 2) {
    d[0] = std::cos(angle);
    d[1] = std::sin(angle);
  } else {
    // On a sphere the height z is itself uniform (Archimedes), and the
    // direction around the axis is a uniform angle.
    const double z = 2 * rng.uniform() - 1;
    const double r = std::sqrt(1 - z * z);
    d[0] = r * std::cos(angle);
    d[1] = r * std::sin(angle);
    d[2] = z;
  }
  return d;
}

struct WalkEstimate {
  double value = 0;           // the estimate of u at the starting point
  double standard_error = 0;  // one standard deviation of that estimate
  double mean_steps = 0;      // average number of jumps per walk
};

// Estimates u(start).
//
//   distance(p)        distance from p to the nearest boundary point, for p
//                      inside the region
//   boundary_value(p)  g at a point p that is within eps of the boundary
//   eps                how close to the boundary a walk has to get before it
//                      stops. Stopping early is a small systematic error, of
//                      the order of eps times the slope of u at the boundary.
template <class V, class Distance, class BoundaryValue>
WalkEstimate walk_on_spheres(V start, Distance&& distance, BoundaryValue&& boundary_value,
                             long walks, double eps, std::uint64_t seed) {
  // The walks are added up in blocks, and the block totals in order at the end.
  // An OpenMP reduction would be shorter, but it combines the threads' partial
  // sums in whatever order they finish, and rounding then makes the last digit
  // of the answer change from run to run.
  const long block = 256;
  const long blocks = (walks + block - 1) / block;
  struct Totals { double sum = 0, sum_of_squares = 0, steps = 0; };
  std::vector<Totals> totals(static_cast<std::size_t>(blocks));

  #pragma omp parallel for schedule(static) if (walks > 500)
  for (long b = 0; b < blocks; ++b) {
    Totals t;
    for (long w = b * block; w < std::min(walks, (b + 1) * block); ++w) {
      // Mix the seed and the walk number through the generator once, so that
      // neighbouring walks do not start from neighbouring states.
      SplitMix64 rng{SplitMix64{seed ^ (0xd1342543de82ef95ull * static_cast<std::uint64_t>(w + 1))}.next()};
      V p = start;
      int jumps = 0;
      for (double r = distance(p); r > eps; r = distance(p)) {
        p += r * random_direction<V>(rng);
        ++jumps;
      }
      const double g = boundary_value(p);
      t.sum += g;
      t.sum_of_squares += g * g;
      t.steps += jumps;
    }
    totals[static_cast<std::size_t>(b)] = t;
  }

  double sum = 0, sum_of_squares = 0, steps = 0;
  for (const Totals& t : totals) {
    sum += t.sum;
    sum_of_squares += t.sum_of_squares;
    steps += t.steps;
  }

  WalkEstimate result;
  result.value = sum / walks;
  // Variance of one walk's value, then of the mean of `walks` of them.
  const double variance = std::max(0.0, sum_of_squares / walks - result.value * result.value);
  result.standard_error = walks > 1 ? std::sqrt(variance / (walks - 1)) : 0.0;
  result.mean_steps = steps / walks;
  return result;
}

}  // namespace simbook
