// Measurements behind the Barnes-Hut figures.
//
//   tree_far_cell.csv   error of the multipole approximation for one distant clump
//   tree_error.csv      force error over all bodies against the opening angle
//   tree_runtime.csv    seconds per force evaluation against N, tree and direct
//   tree_threads.csv    seconds for the build and for the walk against thread
//                       count, visiting bodies in tree order and in input order
//
// The first three are written twice: for the quadtree in the plane, and with
// "_3d" in the name for the octree in space.
//
// Usage: tree_study OUTPUT_DIR
//
// The timings only mean something on an otherwise idle machine.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "simbook/core/vec2.hpp"
#include "simbook/nbody/barnes_hut.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

const double softening = 1e-3;

// n bodies of equal mass spread evenly over the unit square (or cube).
template <class V>
void make_bodies(int n, unsigned seed, std::vector<V>& x, std::vector<double>& m) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  x.resize(n);
  for (V& p : x)
    for (int j = 0; j < V::dim; ++j) p[j] = u(rng);
  m.assign(n, 1.0 / n);
}

template <class V>
double rms_error(const std::vector<V>& a, const std::vector<V>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += norm2(a[i] - ref[i]);
    den += norm2(ref[i]);
  }
  return std::sqrt(num / den);
}

// Fastest run, in seconds. The minimum is the run least disturbed by whatever
// else the machine was doing. At least three runs; short ones are repeated
// until a quarter of a second has gone by, because a run of a millisecond is
// easily doubled by one badly timed interruption.
template <class Work>
double best_time(Work&& work) {
  double best = 1e300, total = 0;
  for (int run = 0; run < 3 || (total < 0.25 && run < 1000); ++run) {
    const auto start = std::chrono::steady_clock::now();
    work();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    best = std::min(best, seconds);
    total += seconds;
  }
  return best;
}

// Accuracy and running time, for V = Vec2 or Vec3. `suffix` goes into the
// file names.
template <class V>
void accuracy_and_runtime(const std::filesystem::path& out, const std::string& suffix) {
  std::vector<V> x;
  std::vector<double> m;

  // One clump of 300 bodies, one unit wide, and a massless test body at
  // distance d. With theta = 1 the test body sees the clump as a single cell,
  // so this isolates the error of the expansion itself.
  {
    make_bodies(300, 1, x, m);
    x.push_back(V{});
    m.push_back(0);
    V centre, direction;  // the direction is a unit vector, off the axes and diagonals
    for (int j = 0; j < V::dim; ++j) centre[j] = 0.5;
    direction[0] = 0.6;
    direction[1] = V::dim == 2 ? 0.8 : 0.64;
    if (V::dim == 3) direction[2] = 0.48;
    std::vector<V> exact(x.size()), mono(x.size()), quad(x.size());
    std::ofstream f(out / ("tree_far_cell" + suffix + ".csv"));
    f << "distance,monopole,quadrupole\n";
    for (double d = 4; d <= 512; d *= 2) {
      x.back() = centre + d * direction;
      direct_accelerations<V>(x, m, 0.0, exact);
      BarnesHutTree<V> tree;
      tree.build(x, m);
      tree.accelerations(1.0, 0.0, false, mono);
      tree.accelerations(1.0, 0.0, true, quad);
      f << d << ',' << norm(mono.back() - exact.back()) / norm(exact.back()) << ','
        << norm(quad.back() - exact.back()) / norm(exact.back()) << '\n';
    }
  }

  // All bodies, error against opening angle.
  {
    const int n = 20000;
    make_bodies(n, 2, x, m);
    std::vector<V> exact(n), a(n);
    direct_accelerations<V>(x, m, softening, exact);
    BarnesHutTree<V> tree;
    tree.build(x, m);
    std::ofstream f(out / ("tree_error" + suffix + ".csv"));
    f << "theta,monopole,quadrupole\n";
    for (double theta = 1.0; theta > 0.06; theta /= std::sqrt(2.0)) {
      f << theta;
      for (bool quadrupole : {false, true}) {
        tree.accelerations(theta, softening, quadrupole, a);
        f << ',' << rms_error(a, exact);
      }
      f << '\n';
    }
  }

  // Time for one full force evaluation (tree: build plus walk, theta = 0.5
  // with quadrupoles) on all threads. The direct sum is skipped past 256,000
  // bodies, where a single evaluation takes the better part of a minute.
  {
    std::ofstream f(out / ("tree_runtime" + suffix + ".csv"));
    f << "n,tree_seconds,direct_seconds\n";
    for (int n = 1000; n <= 4096000; n *= 2) {
      make_bodies(n, 3, x, m);
      std::vector<V> a(n);
      BarnesHutTree<V> tree;
      const double t_tree = best_time([&] {
        tree.build(x, m);
        tree.accelerations(0.5, softening, true, a);
      });
      f << n << ',' << t_tree << ',';
      if (n <= 256000) f << best_time([&] { direct_accelerations<V>(x, m, softening, a); });
      f << std::endl;
      std::cout << V::dim << "D, n = " << n << ": tree " << t_tree << " s" << std::endl;
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: tree_study OUTPUT_DIR\n";
    return 2;
  }
  const std::filesystem::path out = argv[1];
  std::filesystem::create_directories(out);

  accuracy_and_runtime<Vec2>(out, "");
  accuracy_and_runtime<Vec3>(out, "_3d");

#ifdef _OPENMP
  // One million bodies in the plane, 1 thread up to as many as the machine
  // has. The build and the walk are timed separately. The walk is timed twice:
  // visiting the bodies in tree order (what the library does) and in the
  // order they were given, which here is random.
  {
    const int n = 1000000;
    std::vector<Vec2> x;
    std::vector<double> m;
    make_bodies(n, 4, x, m);
    std::vector<Vec2> a(n);
    BarnesHutTree tree;
    const int max_threads = omp_get_max_threads();
    std::ofstream f(out / "tree_threads.csv");
    f << "threads,build_seconds,walk_seconds,walk_seconds_input_order\n";
    for (int threads = 1; threads <= max_threads; threads = threads < 4 ? threads + 1 : threads + 2) {
      omp_set_num_threads(threads);
      const double t_build = best_time([&] { tree.build(x, m); });
      tree.walk_in_tree_order = true;
      const double t_walk = best_time([&] { tree.accelerations(0.5, softening, true, a); });
      tree.walk_in_tree_order = false;
      const double t_unordered = best_time([&] { tree.accelerations(0.5, softening, true, a); });
      f << threads << ',' << t_build << ',' << t_walk << ',' << t_unordered << '\n';
      std::cout << threads << " threads: build " << t_build << " s, walk " << t_walk
                << " s, walk in input order " << t_unordered << " s\n";
    }
    omp_set_num_threads(max_threads);
  }
#endif

  std::cout << "wrote " << out.string() << "/tree_*.csv\n";
  return 0;
}
