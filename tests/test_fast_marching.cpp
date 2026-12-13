// Fast marching against cases where the arrival time is known in closed form,
// plus properties any correct solution must have.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <vector>

#include "check.hpp"
#include "simbook/core/convergence.hpp"
#include "simbook/eikonal/fast_marching.hpp"

using namespace simbook;

namespace {

const double inf = std::numeric_limits<double>::infinity();

// The unit square [0,1] x [0,1] sampled on n-by-n points, so h = 1/(n-1).
// `speed_at(x, y)` gives the speed and `exact(x, y)` the true arrival time
// from a point source at (sx, sy), which must fall on a grid point.
//
// Cells within `exact_radius` of the source are started at their exact time.
// With exact_radius = 0 only the source cell itself is.
//
// Returns the mean absolute error over the grid.
template <class Speed, class Exact>
double point_source_error(int n, double sx, double sy, double exact_radius, Speed&& speed_at,
                          Exact&& exact, int order = 1) {
  const double h = 1.0 / (n - 1);
  std::vector<double> speed(n * n);
  std::vector<EikonalSource> sources;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double x = i * h, y = j * h;
      speed[j * n + i] = speed_at(x, y);
      if (std::hypot(x - sx, y - sy) <= exact_radius + 1e-12) sources.push_back({i, j, exact(x, y)});
    }
  }
  const auto T = fast_marching(n, n, speed, h, h, sources, order);
  double total = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) total += std::abs(T[j * n + i] - exact(i * h, j * h));
  return total / (n * n);
}

// Great-circle distance on a unit sphere between two (longitude, latitude)
// points given in radians.
double great_circle(double lon1, double lat1, double lon2, double lat2) {
  const double a = std::pow(std::sin((lat2 - lat1) / 2), 2) +
                   std::cos(lat1) * std::cos(lat2) * std::pow(std::sin((lon2 - lon1) / 2), 2);
  return 2 * std::asin(std::sqrt(a));
}

}  // namespace

int main() {
  // Grids of 41, 81, ... points: h halves each time and (0.5, 0.5) is always
  // a grid point. The study is handed h; n is recovered from it.
  const std::vector<double> hs{1.0 / 40, 1.0 / 80, 1.0 / 160, 1.0 / 320, 1.0 / 640};
  auto points = [](double h) { return static_cast<int>(std::round(1 / h)) + 1; };

  // ---- constant speed: T is the distance from the source ---------------------
  {
    auto speed = [](double, double) { return 1.0; };
    auto exact = [](double x, double y) { return std::hypot(x - 0.5, y - 0.5); };

    // Started from the single source cell. The true solution has a kink at
    // the source (it is a cone), and the error made in the first few cells is
    // carried outwards, so the order comes out below 1.
    const auto bare = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), 0.5, 0.5, 0.0, speed, exact);
    });
    print(bare, "constant speed, point source");
    CHECK(bare.order.back() > 0.7 && bare.order.back() < 1.0);

    // Started from a disc of fixed radius 0.1 with exact values, so the kink
    // is never differenced across. Now the scheme shows its true first order.
    const auto disc = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), 0.5, 0.5, 0.1, speed, exact);
    });
    print(disc, "constant speed, exact start within radius 0.1");
    CHECK_NEAR(disc.order.back(), 1.0, 0.1);
    CHECK(disc.error.back() < bare.error.back());

    // The second-order scheme on the same two starts. With the exact disc it
    // shows second order. From a single cell it cannot: the error made at the
    // kink is first order whatever differences are used further out.
    const auto disc2 = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), 0.5, 0.5, 0.1, speed, exact, 2);
    });
    const auto bare2 = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), 0.5, 0.5, 0.0, speed, exact, 2);
    });
    print(disc2, "second order: constant speed, exact start within radius 0.1");
    print(bare2, "second order: constant speed, point source");
    CHECK(disc2.fitted_order > 1.7);
    CHECK(disc2.error.back() < 0.02 * disc.error.back());
    CHECK(bare2.order.back() < 1.3);
    CHECK(bare2.error.back() < bare.error.back());
  }

  // ---- speed growing linearly with y ------------------------------------------
  //
  // For c = c0 + g*y the rays are arcs of circles and the travel time from
  // (sx, sy) is known:
  //   T = (1/g) * acosh(1 + g^2 * d^2 / (2 * c(source) * c(point))),
  // with d the straight-line distance.
  {
    const double c0 = 0.5, g = 2.0, sx = 0.25, sy = 0.25;
    auto speed = [&](double, double y) { return c0 + g * y; };
    auto exact = [&](double x, double y) {
      const double d2 = (x - sx) * (x - sx) + (y - sy) * (y - sy);
      return std::acosh(1 + g * g * d2 / (2 * speed(sx, sy) * speed(x, y))) / g;
    };
    const auto study = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), sx, sy, 0.1, speed, exact);
    });
    print(study, "speed 0.5 + 2y, exact start within radius 0.1");
    CHECK_NEAR(study.order.back(), 1.0, 0.1);
    CHECK(study.error.back() < 2e-3);

    const auto second = convergence_study(hs, [&](double h) {
      return point_source_error(points(h), sx, sy, 0.1, speed, exact, 2);
    });
    print(second, "second order: speed 0.5 + 2y, exact start within radius 0.1");
    CHECK(second.fitted_order > 1.7);
    CHECK(second.error.back() < 0.02 * study.error.back());
  }

  // ---- a straight front --------------------------------------------------------
  //
  // If the whole left edge starts at T = 0 the front is a vertical line moving
  // right, T = x / c. The one-sided update is exact for this.
  {
    const int nx = 60, ny = 40;
    const double h = 0.1, c = 3.0;
    std::vector<double> speed(nx * ny, c);
    std::vector<EikonalSource> sources;
    for (int j = 0; j < ny; ++j) sources.push_back({0, j, 0.0});
    const auto T = fast_marching(nx, ny, speed, h, h, sources);
    double worst = 0;
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) worst = std::max(worst, std::abs(T[j * nx + i] - i * h / c));
    CHECK_NEAR(worst, 0.0, 1e-12);
  }

  // ---- source cells keep their times -----------------------------------------------
  //
  // The solver must not overwrite a value it was given, even when its own
  // update would come out lower. The second-order update does come out lower
  // near a point source, and before source cells were protected that error
  // spread over the whole grid and cost the scheme its second order.
  for (int order : {1, 2}) {
    const int n = 81;
    const double h = 1.0 / (n - 1);
    std::vector<double> speed(n * n, 1.0);
    std::vector<EikonalSource> sources;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (std::hypot(i * h - 0.5, j * h - 0.5) <= 0.2) sources.push_back({i, j, std::hypot(i * h - 0.5, j * h - 0.5)});
    const auto T = fast_marching(n, n, speed, h, h, sources, order);
    bool kept = true;
    for (const EikonalSource& s : sources) kept &= T[s.j * n + s.i] == s.time;
    CHECK(kept);

    // A straight front is still reproduced exactly at second order, and the
    // solution from a centred source is still symmetric.
    std::vector<EikonalSource> edge;
    for (int j = 0; j < n; ++j) edge.push_back({0, j, 0.0});
    const auto flat = fast_marching(n, n, speed, h, h, edge, order);
    const auto round = fast_marching(n, n, speed, h, h, std::vector<EikonalSource>{{40, 40, 0.0}}, order);
    double worst_flat = 0, worst_asymmetry = 0;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        worst_flat = std::max(worst_flat, std::abs(flat[j * n + i] - i * h));
        worst_asymmetry = std::max(worst_asymmetry, std::abs(round[j * n + i] - round[i * n + j]));
        worst_asymmetry = std::max(worst_asymmetry, std::abs(round[j * n + i] - round[(n - 1 - j) * n + (n - 1 - i)]));
      }
    }
    CHECK_NEAR(worst_flat, 0.0, 1e-12);
    CHECK_NEAR(worst_asymmetry, 0.0, 1e-12);
  }

  // ---- cells that are not square ------------------------------------------------
  //
  // The same unit square on a 201 x 81 grid (dx = 1/200, dy = 1/80). The
  // answer should still be the Euclidean distance.
  {
    const int nx = 201, ny = 81;
    const double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    std::vector<double> speed(nx * ny, 1.0);
    std::vector<EikonalSource> sources{{100, 40, 0.0}};
    const auto T = fast_marching(nx, ny, speed, dx, dy, sources);
    double total = 0;
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        total += std::abs(T[j * nx + i] - std::hypot(i * dx - 0.5, j * dy - 0.5));
    CHECK(total / (nx * ny) < 0.01);
  }

  // ---- a latitude-longitude grid on a sphere --------------------------------------
  //
  // This is the geometry of the tsunami demo: rows are lines of latitude, and
  // a cell's east-west width shrinks with cos(latitude). With constant speed
  // 1 on a unit sphere, T must be the great-circle distance from the source.
  {
    const double deg = std::numbers::pi / 180;
    const double lon0 = 0, lon1 = 80 * deg, lat0 = -40 * deg, lat1 = 60 * deg;
    const double src_lon = 20 * deg, src_lat = 10 * deg;

    const auto study = convergence_study({1.0, 0.5, 0.25, 0.125}, [&](double cell_deg) {
      const double d = cell_deg * deg;
      const int nx = static_cast<int>(std::round((lon1 - lon0) / d)) + 1;
      const int ny = static_cast<int>(std::round((lat1 - lat0) / d)) + 1;
      std::vector<double> speed(nx * ny, 1.0), width(ny);
      for (int j = 0; j < ny; ++j) width[j] = std::cos(lat0 + j * d) * d;
      // Start from exact values within 5 degrees of the source.
      std::vector<EikonalSource> sources;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const double t = great_circle(src_lon, src_lat, lon0 + i * d, lat0 + j * d);
          if (t <= 5 * deg) sources.push_back({i, j, t});
        }
      const auto T = fast_marching(nx, ny, speed, std::span<const double>(width), d, sources);
      double total = 0;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          total += std::abs(T[j * nx + i] - great_circle(src_lon, src_lat, lon0 + i * d, lat0 + j * d));
      return total / (nx * ny);
    });
    print(study, "sphere, great-circle distance (h column is cell size in degrees)");
    CHECK_NEAR(study.order.back(), 1.0, 0.15);
    CHECK(study.error.back() < 1e-3);  // radians; the domain is about 1.5 across
  }

  // ---- walls ------------------------------------------------------------------------
  //
  // A wall along x = 0.5 with a gap for 0.45 <= y <= 0.55. The source is on
  // the left at (0.25, 0.5).
  {
    const int n = 401;
    const double h = 1.0 / (n - 1);
    std::vector<double> speed(n * n, 1.0);
    for (int j = 0; j < n; ++j)
      if (j * h < 0.45 - 1e-9 || j * h > 0.55 + 1e-9) speed[j * n + 200] = 0;
    // And a sealed box in the top right corner.
    for (int k = 320; k < n; ++k) {
      speed[320 * n + k] = 0;
      speed[k * n + 320] = 0;
    }
    std::vector<EikonalSource> sources{{100, 200, 0.0}};
    const auto T = fast_marching(n, n, speed, h, h, sources);
    auto at = [&](double x, double y) {
      return T[static_cast<int>(std::round(y / h)) * n + static_cast<int>(std::round(x / h))];
    };

    // On the source side the wall changes nothing.
    CHECK_NEAR(at(0.1, 0.9), std::hypot(0.15, 0.4), 0.01);
    // Straight through the gap.
    CHECK_NEAR(at(0.75, 0.5), 0.5, 0.01);
    // (0.75, 0.1) cannot be seen from the source. The shortest path bends
    // round the lower end of the gap at (0.5, 0.45).
    CHECK_NEAR(at(0.75, 0.1), std::hypot(0.25, 0.05) + std::hypot(0.25, 0.35), 0.01);
    // Walls and the inside of the sealed box are never reached.
    CHECK(at(0.5, 0.2) == inf);
    CHECK(at(0.9, 0.9) == inf);
    // Just outside the box is reached.
    CHECK(at(0.79, 0.79) < inf);
  }

  // ---- properties of the solution ------------------------------------------------------
  //
  // On a random speed field with random walls there is no exact answer, but
  // the result must still satisfy the discrete equation at every cell: putting
  // each cell's finished neighbours back into the update formula has to give
  // back the cell's own value. This checks the whole heap-ordering machinery,
  // since a cell finalised too early would break it.
  {
    const int nx = 150, ny = 110;
    const double dx = 0.7, dy = 1.3;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> speed(nx * ny);
    for (double& c : speed) c = u(rng) < 0.15 ? 0.0 : 0.5 + 1.5 * u(rng);
    const int src = 55 * nx + 75;
    speed[src] = 1.0;
    std::vector<EikonalSource> sources{{75, 55, 0.0}};
    const auto T = fast_marching(nx, ny, speed, dx, dy, sources);

    bool satisfies_equation = true, causal = true, walls_untouched = true;
    int reached = 0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int k = j * nx + i;
        if (speed[k] <= 0) {
          walls_untouched &= T[k] == inf;
          continue;
        }
        if (T[k] == inf || k == src) continue;
        ++reached;
        // Smallest earlier neighbour along each axis.
        double a = inf, b = inf;
        if (i > 0 && T[k - 1] < T[k]) a = std::min(a, T[k - 1]);
        if (i < nx - 1 && T[k + 1] < T[k]) a = std::min(a, T[k + 1]);
        if (j > 0 && T[k - nx] < T[k]) b = std::min(b, T[k - nx]);
        if (j < ny - 1 && T[k + nx] < T[k]) b = std::min(b, T[k + nx]);
        causal &= std::min(a, b) < T[k];

        const double s = 1 / speed[k];
        double t = std::min(a + dx * s, b + dy * s);
        if (a < inf && b < inf) {
          const double wx = 1 / (dx * dx), wy = 1 / (dy * dy);
          const double A = wx + wy, B = wx * a + wy * b, C = wx * a * a + wy * b * b - s * s;
          if (B * B - A * C >= 0) {
            const double root = (B + std::sqrt(B * B - A * C)) / A;
            if (root >= std::max(a, b)) t = root;
          }
        }
        satisfies_equation &= std::abs(t - T[k]) <= 1e-12 * T[k];
      }
    }
    CHECK(satisfies_equation);
    CHECK(causal);
    CHECK(walls_untouched);
    CHECK(reached > nx * ny / 2);

    // Doubling every speed halves every arrival time.
    std::vector<double> faster = speed;
    for (double& c : faster) c *= 2;
    const auto T2 = fast_marching(nx, ny, faster, dx, dy, sources);
    // Starting the source at t = 5 instead of 0 shifts everything by 5.
    std::vector<EikonalSource> late{{75, 55, 5.0}};
    const auto T3 = fast_marching(nx, ny, speed, dx, dy, late);
    bool halves = true, shifts = true;
    for (std::size_t k = 0; k < T.size(); ++k) {
      if (T[k] == inf) {
        halves &= T2[k] == inf;
        shifts &= T3[k] == inf;
      } else {
        halves &= std::abs(T2[k] - 0.5 * T[k]) <= 1e-12 * T[k];
        shifts &= std::abs(T3[k] - (T[k] + 5.0)) <= 1e-12 * (T[k] + 5.0);
      }
    }
    CHECK(halves);
    CHECK(shifts);
  }

  // With constant speed and a source in the middle, the answer has all the
  // symmetries of the square.
  {
    const int n = 101;
    std::vector<double> speed(n * n, 1.0);
    std::vector<EikonalSource> sources{{50, 50, 0.0}};
    const auto T = fast_marching(n, n, speed, 0.01, 0.01, sources);
    bool symmetric = true;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const double t = T[j * n + i];
        symmetric &= std::abs(t - T[j * n + (n - 1 - i)]) < 1e-13;  // mirror in x
        symmetric &= std::abs(t - T[(n - 1 - j) * n + i]) < 1e-13;  // mirror in y
        symmetric &= std::abs(t - T[i * n + j]) < 1e-13;            // swap x and y
      }
    }
    CHECK(symmetric);

    // Why not just run Dijkstra on the grid graph? Because along a diagonal
    // the graph distance is the Manhattan distance, 41% too long, however
    // fine the grid. Fast marching gets within a few percent here.
    const double corner = T[0], true_distance = std::hypot(0.5, 0.5);
    CHECK(corner < 1.03 * true_distance);
    CHECK(corner > true_distance);
  }

  // Two sources: each cell is reached from whichever is nearer.
  {
    const int n = 201;
    const double h = 1.0 / (n - 1);
    std::vector<double> speed(n * n, 1.0);
    std::vector<EikonalSource> sources{{50, 100, 0.0}, {150, 100, 0.0}};
    const auto T = fast_marching(n, n, speed, h, h, sources);
    double total = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const double d = std::min(std::hypot(i * h - 0.25, j * h - 0.5), std::hypot(i * h - 0.75, j * h - 0.5));
        total += std::abs(T[j * n + i] - d);
      }
    CHECK(total / (n * n) < 0.01);
  }

  // Degenerate inputs: no sources, a source inside a wall, a 1 x 1 grid, a
  // single row.
  {
    std::vector<double> speed(12, 1.0);
    std::vector<EikonalSource> none;
    const auto T = fast_marching(4, 3, speed, 1.0, 1.0, none);
    CHECK(std::all_of(T.begin(), T.end(), [](double t) { return t == inf; }));

    speed[5] = 0;
    std::vector<EikonalSource> in_wall{{1, 1, 0.0}};
    const auto T2 = fast_marching(4, 3, speed, 1.0, 1.0, in_wall);
    CHECK(std::all_of(T2.begin(), T2.end(), [](double t) { return t == inf; }));

    std::vector<double> one(1, 2.0);
    std::vector<EikonalSource> origin{{0, 0, 1.5}};
    CHECK(fast_marching(1, 1, one, 1.0, 1.0, origin)[0] == 1.5);

    std::vector<double> row(10, 2.0);
    const auto T3 = fast_marching(10, 1, row, 0.5, 1.0, origin);
    CHECK_NEAR(T3[9], 1.5 + 9 * 0.5 / 2.0, 1e-13);
  }

  return simbook_test::failures();
}
