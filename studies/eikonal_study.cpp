// Measurements behind the fast marching figures.
//
//   eikonal_convergence.csv   mean error against grid spacing: three cases,
//                             each with the first- and the second-order scheme
//   eikonal_runtime.csv       seconds against number of cells, both schemes
//
// Usage: eikonal_study OUTPUT_DIR

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "simbook/eikonal/fast_marching.hpp"

using namespace simbook;

namespace {

// Mean error on the unit square with n-by-n points for a point source at
// (sx, sy). Cells within exact_radius of the source start at their exact time.
template <class Speed, class Exact>
double mean_error(int n, double sx, double sy, double exact_radius, Speed&& speed_at, Exact&& exact,
                  int order) {
  const double h = 1.0 / (n - 1);
  std::vector<double> speed(static_cast<std::size_t>(n) * n);
  std::vector<EikonalSource> sources;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      speed[j * n + i] = speed_at(i * h, j * h);
      if (std::hypot(i * h - sx, j * h - sy) <= exact_radius + 1e-12)
        sources.push_back({i, j, exact(i * h, j * h)});
    }
  const auto T = fast_marching(n, n, speed, h, h, sources, order);
  double total = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) total += std::abs(T[j * n + i] - exact(i * h, j * h));
  return total / (static_cast<double>(n) * n);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: eikonal_study OUTPUT_DIR\n";
    return 2;
  }
  const std::filesystem::path out = argv[1];
  std::filesystem::create_directories(out);

  // Constant speed (exact answer: distance from the source) and speed
  // 0.5 + 2y (exact answer: the acosh formula in tests/test_fast_marching.cpp).
  {
    auto one = [](double, double) { return 1.0; };
    auto distance = [](double x, double y) { return std::hypot(x - 0.5, y - 0.5); };
    const double g = 2.0, sx = 0.25, sy = 0.25;
    auto linear = [&](double, double y) { return 0.5 + g * y; };
    auto linear_exact = [&](double x, double y) {
      const double d2 = (x - sx) * (x - sx) + (y - sy) * (y - sy);
      return std::acosh(1 + g * g * d2 / (2 * linear(sx, sy) * linear(x, y))) / g;
    };

    std::ofstream f(out / "eikonal_convergence.csv");
    f << "h";
    for (int order : {1, 2})
      for (const char* name : {"constant_point_source", "constant_exact_start", "linear_exact_start"})
        f << ',' << name << "_order" << order;
    f << '\n';
    for (int cells = 40; cells <= 2560; cells *= 2) {
      const int n = cells + 1;
      f << 1.0 / cells;
      for (int order : {1, 2}) {
        f << ',' << mean_error(n, 0.5, 0.5, 0.0, one, distance, order) << ','
          << mean_error(n, 0.5, 0.5, 0.1, one, distance, order) << ','
          << mean_error(n, sx, sy, 0.1, linear, linear_exact, order);
      }
      f << '\n';
    }
  }

  // Running time on n-by-n grids with a bumpy speed field. Each cell goes
  // through the heap, so the cost should grow like (cells) * log(cells).
  {
    std::ofstream f(out / "eikonal_runtime.csv");
    f << "cells,seconds_order1,seconds_order2\n";
    for (int n = 250; n <= 4000; n *= 2) {
      std::vector<double> speed(static_cast<std::size_t>(n) * n);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          speed[static_cast<std::size_t>(j) * n + i] = 1.5 + std::sin(40.0 * i / n) * std::cos(30.0 * j / n);
      std::vector<EikonalSource> sources{{n / 2, n / 2, 0.0}};
      f << static_cast<long long>(n) * n;
      for (int order : {1, 2}) {
        double best = 1e300;
        for (int run = 0; run < 3; ++run) {
          const auto t0 = std::chrono::steady_clock::now();
          const auto T = fast_marching(n, n, speed, 1.0, 1.0, sources, order);
          best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        f << ',' << best;
        std::cout << n << " x " << n << ", order " << order << ": " << best << " s\n";
      }
      f << '\n';
    }
  }

  std::cout << "wrote " << out.string() << "/eikonal_{convergence,runtime}.csv\n";
  return 0;
}
