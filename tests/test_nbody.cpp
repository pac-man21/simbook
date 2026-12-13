// The direct sum against hand-computed cases, then the Barnes-Hut tree against
// the direct sum, in two and in three dimensions.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "check.hpp"
#include "simbook/core/convergence.hpp"
#include "simbook/core/integrators.hpp"
#include "simbook/core/vec2.hpp"
#include "simbook/nbody/barnes_hut.hpp"
#include "simbook/montecarlo/walk_on_spheres.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

template <class V>
struct Bodies {
  std::vector<V> x;
  std::vector<double> m;
};

// A point with every coordinate drawn from draw().
template <class V, class Draw>
V random_point(Draw&& draw) {
  V p;
  for (int j = 0; j < V::dim; ++j) p[j] = draw();
  return p;
}

// n bodies spread evenly over the unit square (or cube), masses between 0.5
// and 1.5.
template <class V>
Bodies<V> uniform_box(int n, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  Bodies<V> b;
  for (int i = 0; i < n; ++i) {
    b.x.push_back(random_point<V>([&] { return u(rng); }));
    b.m.push_back(0.5 + u(rng));
  }
  return b;
}

// Two tight Gaussian clumps far apart plus a thin background: a very uneven
// distribution, so the tree is deep in some places and shallow in others.
template <class V>
Bodies<V> two_clumps(int n, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  V second_clump;
  for (int j = 0; j < V::dim; ++j) second_clump[j] = 5 - 2 * j;
  Bodies<V> b;
  for (int i = 0; i < n; ++i) {
    const double pick = u(rng);
    if (pick < 0.45) b.x.push_back(random_point<V>([&] { return 0.01 * g(rng); }));
    else if (pick < 0.9) b.x.push_back(second_clump + random_point<V>([&] { return 0.05 * g(rng); }));
    else b.x.push_back(random_point<V>([&] { return 10 * u(rng) - 2; }));
    b.m.push_back(0.5 + u(rng));
  }
  return b;
}

template <class V>
std::vector<V> direct(const Bodies<V>& b, double eps) {
  std::vector<V> a(b.x.size());
  direct_accelerations<V>(b.x, b.m, eps, a);
  return a;
}

template <class V>
std::vector<V> tree(const Bodies<V>& b, double theta, double eps, bool quadrupole) {
  BarnesHutTree<V> t;
  t.build(b.x, b.m);
  std::vector<V> a(b.x.size());
  t.accelerations(theta, eps, quadrupole, a);
  return a;
}

// Root-mean-square difference between two sets of accelerations, relative to
// the size of the reference.
template <class V>
double rms_error(const std::vector<V>& a, const std::vector<V>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += norm2(a[i] - ref[i]);
    den += norm2(ref[i]);
  }
  return std::sqrt(num / den);
}

// The largest error on any single body, relative to that body's acceleration.
template <class V>
double worst_error(const std::vector<V>& a, const std::vector<V>& ref) {
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, norm(a[i] - ref[i]) / norm(ref[i]));
  return worst;
}

// True if the two sets agree to the last bit.
template <class V>
bool identical(const std::vector<V>& a, const std::vector<V>& b) {
  bool same = a.size() == b.size();
  for (std::size_t i = 0; same && i < a.size(); ++i)
    for (int j = 0; j < V::dim; ++j) same &= a[i][j] == b[i][j];
  return same;
}

// Everything about the tree. Run once for the quadtree (V = Vec2) and once
// for the octree (V = Vec3).
template <class V>
void tree_tests(const std::string& name) {
  const int dim = V::dim;

  // ---- tree structure --------------------------------------------------------

  for (const Bodies<V>& b : {uniform_box<V>(2000, 3), two_clumps<V>(2000, 4)}) {
    BarnesHutTree<V> t;
    t.build(b.x, b.m);
    const auto& nodes = t.nodes();
    const auto& sorted = t.bodies();
    const int n = static_cast<int>(b.x.size());

    // The tree sorts the bodies. The sorted list must be a rearrangement of
    // the input: every body appears exactly once, unchanged.
    std::vector<int> seen(n, 0);
    for (const auto& body : sorted) ++seen[body.id];
    CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
    bool unchanged = true;
    for (const auto& body : sorted) unchanged &= norm(body.x - b.x[body.id]) == 0 && body.m == b.m[body.id];
    CHECK(unchanged);

    // The root must carry the total mass, centre of mass and quadrupole of
    // the whole set. Compare with sums done directly over the bodies.
    double mass = 0;
    V com;
    for (int i = 0; i < n; ++i) {
      mass += b.m[i];
      com += b.m[i] * b.x[i];
    }
    com = (1 / mass) * com;
    CHECK_NEAR(nodes[0].mass / mass, 1.0, 1e-13);
    CHECK_NEAR(norm(nodes[0].com - com), 0.0, 1e-12);
    double qscale = 0;
    for (int i = 0; i < n; ++i) qscale += b.m[i] * norm2(b.x[i] - com);
    for (int j = 0; j < dim; ++j) {
      for (int k = 0; k < dim; ++k) {
        double q = 0;
        for (int i = 0; i < n; ++i) {
          const V d = b.x[i] - com;
          q += b.m[i] * (3 * d[j] * d[k] - (j == k ? norm2(d) : 0.0));
        }
        CHECK_NEAR(nodes[0].q[j][k], q, 1e-11 * qscale);
      }
    }
    // In three dimensions the quadrupole has zero trace.
    if (dim == 3) CHECK_NEAR(nodes[0].q[0][0] + nodes[0].q[1][1] + nodes[0].q[2][2], 0.0, 1e-11 * qscale);

    // Every node: its bodies lie inside its cell, and so does its centre of
    // mass. A parent's mass is the sum of its children's, children are half
    // the size, and the children's runs of bodies tile the parent's run.
    int bodies_in_leaves = 0;
    bool bodies_inside = true, com_inside = true, masses_add_up = true, sizes_halve = true;
    bool runs_tile = true, small_leaves = true;
    for (const auto& node : nodes) {
      const double reach = node.half * (1 + 1e-12);
      for (int s = node.begin; s < node.end; ++s)
        for (int j = 0; j < dim; ++j) bodies_inside &= std::abs(sorted[s].x[j] - node.centre[j]) <= reach;
      if (node.mass > 0)
        for (int j = 0; j < dim; ++j) com_inside &= std::abs(node.com[j] - node.centre[j]) <= reach;
      if (node.child < 0) {
        bodies_in_leaves += node.end - node.begin;
        small_leaves &= node.end - node.begin <= 8;  // 8 is the tree's leaf size
      } else {
        double sum = 0;
        int at = node.begin;
        for (int c = 0; c < BarnesHutTree<V>::n_children; ++c) {
          const auto& child = nodes[node.child + c];
          sum += child.mass;
          sizes_halve &= child.half == 0.5 * node.half;
          runs_tile &= child.begin == at;
          at = child.end;
        }
        runs_tile &= at == node.end;
        masses_add_up &= std::abs(sum - node.mass) <= 1e-12 * node.mass;
      }
    }
    CHECK(bodies_inside);
    CHECK(com_inside);
    CHECK(masses_add_up);
    CHECK(sizes_halve);
    CHECK(runs_tile);
    CHECK(small_leaves);
    CHECK(bodies_in_leaves == n);
  }

  // ---- tree forces against the direct sum ------------------------------------

  // theta = 0 never accepts a cell, so the tree does the same sum as the
  // direct method, only in a different order.
  for (double eps : {0.0, 0.02}) {
    const Bodies<V> b = two_clumps<V>(1500, 5);
    CHECK_NEAR(worst_error(tree(b, 0.0, eps, true), direct(b, eps)), 0.0, 1e-10);
  }

  // One far cell, the case the multipole expansion is derived for: a clump of
  // bodies one unit wide, seen by a massless test body a distance d away. The
  // monopole error should fall like (1/d)^2 and the quadrupole error like
  // (1/d)^3; the dipole term in between vanishes because the expansion is
  // about the centre of mass. See docs/methods.md.
  {
    Bodies<V> b = uniform_box<V>(300, 6);
    b.x.push_back(V{});
    b.m.push_back(0);
    V direction;  // a unit vector that is not along an axis or a diagonal
    direction[0] = 0.6;
    direction[1] = dim == 2 ? 0.8 : 0.64;
    if (dim == 3) direction[2] = 0.48;
    // The "step size" handed to the study is 1/d, so the fitted slope is the
    // order in (cell size / distance).
    auto error_at = [&](double inv_d, bool quadrupole) {
      b.x.back() = random_point<V>([] { return 0.5; }) + (1 / inv_d) * direction;
      const V exact = direct(b, 0.0).back();
      return norm(tree(b, 1.0, 0.0, quadrupole).back() - exact) / norm(exact);
    };
    const std::vector<double> inv_d{1.0 / 16, 1.0 / 32, 1.0 / 64, 1.0 / 128, 1.0 / 256};
    const auto mono = convergence_study(inv_d, [&](double h) { return error_at(h, false); });
    const auto quad = convergence_study(inv_d, [&](double h) { return error_at(h, true); });
    print(mono, name + ": one far clump, monopole (h column is 1/distance)");
    print(quad, name + ": one far clump, with quadrupole");
    CHECK_NEAR(mono.order.back(), 2.0, 0.05);
    CHECK_NEAR(quad.order.back(), 3.0, 0.15);
  }

  // The same experiment with a clump that is perfectly regular: a lattice of
  // equal masses filling the unit box. Its mass is spread symmetrically about
  // its centre, which makes every odd moment vanish, and in three dimensions
  // the quadrupole too (a cube has no preferred axis). So with the quadrupole
  // the error skips the (1/d)^3 term and falls like (1/d)^4, and in 3D the
  // monopole alone already does. This is why the error over a whole system,
  // measured next, falls faster than the one-clump rates above: cells that
  // are evenly filled are nearly symmetric.
  {
    const int per_side = dim == 2 ? 16 : 6;
    int count = 1;
    for (int j = 0; j < dim; ++j) count *= per_side;
    Bodies<V> b;
    for (int c = 0; c < count; ++c) {
      V p;
      for (int j = 0, rest = c; j < dim; ++j, rest /= per_side) p[j] = (rest % per_side + 0.5) / per_side;
      b.x.push_back(p);
      b.m.push_back(1.0 / count);
    }
    b.x.push_back(V{});
    b.m.push_back(0);
    V direction;
    direction[0] = 0.6;
    direction[1] = dim == 2 ? 0.8 : 0.64;
    if (dim == 3) direction[2] = 0.48;
    auto error_at = [&](double inv_d, bool quadrupole) {
      b.x.back() = random_point<V>([] { return 0.5; }) + (1 / inv_d) * direction;
      const V exact = direct(b, 0.0).back();
      return norm(tree(b, 1.0, 0.0, quadrupole).back() - exact) / norm(exact);
    };
    const std::vector<double> inv_d{1.0 / 8, 1.0 / 16, 1.0 / 32, 1.0 / 64};
    const auto mono = convergence_study(inv_d, [&](double h) { return error_at(h, false); });
    const auto quad = convergence_study(inv_d, [&](double h) { return error_at(h, true); });
    print(quad, name + ": one far lattice, with quadrupole");
    CHECK_NEAR(mono.order.back(), dim == 2 ? 2.0 : 4.0, 0.05);
    CHECK_NEAR(quad.order.back(), 4.0, 0.05);
  }

  // All bodies at once, error against theta. There is no single exponent to
  // check here, so we only require that smaller theta is always better, that
  // the quadrupole always helps, and that the slopes are at least the
  // one-clump rates of 2 and 3.
  {
    const Bodies<V> b = uniform_box<V>(4000, 6);
    const auto exact = direct(b, 0.0);
    const std::vector<double> thetas{0.8, 0.566, 0.4, 0.283, 0.2};
    const auto mono = convergence_study(thetas, [&](double th) { return rms_error(tree(b, th, 0.0, false), exact); });
    const auto quad = convergence_study(thetas, [&](double th) { return rms_error(tree(b, th, 0.0, true), exact); });
    print(mono, name + ": 4000 bodies, monopole (h column is theta)");
    print(quad, name + ": 4000 bodies, with quadrupole");
    CHECK(mono.fitted_order > 2.0);
    CHECK(quad.fitted_order > 3.0);
    for (std::size_t i = 0; i < thetas.size(); ++i) CHECK(quad.error[i] < mono.error[i]);
    for (std::size_t i = 1; i < thetas.size(); ++i) {
      CHECK(mono.error[i] < mono.error[i - 1]);
      CHECK(quad.error[i] < quad.error[i - 1]);
    }
    // The accuracy at the setting the galaxy demo uses.
    const double at_half = rms_error(tree(b, 0.5, 0.0, true), exact);
    std::printf("%s: theta = 0.5 with quadrupole, rms error %.2e\n", name.c_str(), at_half);
    CHECK(at_half < 1e-3);
  }

  // A very uneven distribution at the same setting. Bodies deep inside a
  // dense clump are the hard case: the pulls from their many close neighbours
  // nearly cancel, so a small absolute error is a large relative one.
  {
    const Bodies<V> b = two_clumps<V>(4000, 7);
    const auto exact = direct(b, 1e-3);
    const auto approx = tree(b, 0.5, 1e-3, true);
    std::printf("%s: two clumps, theta = 0.5: rms error %.2e, worst body %.2e\n", name.c_str(),
                rms_error(approx, exact), worst_error(approx, exact));
    CHECK(rms_error(approx, exact) < 5e-3);
    CHECK(worst_error(approx, exact) < 0.2);
  }

  // ---- awkward inputs --------------------------------------------------------

  // No bodies at all.
  {
    Bodies<V> b;
    BarnesHutTree<V> t;
    t.build(b.x, b.m);
    std::vector<V> a;
    t.accelerations(0.5, 0.01, true, a);
    CHECK(t.nodes().empty());
  }

  // One body: nothing pulls on it.
  {
    Bodies<V> b{{random_point<V>([] { return 0.3; })}, {1.0}};
    CHECK(norm(tree(b, 0.5, 0.0, true)[0]) == 0);
  }

  // Two bodies agree with the direct sum exactly.
  {
    Bodies<V> b{{V{}, random_point<V>([] { return 2.0; })}, {2, 3}};
    CHECK_NEAR(worst_error(tree(b, 0.5, 0.0, true), direct(b, 0.0)), 0.0, 1e-15);
  }

  // All bodies share their second coordinate: a line in 2D, a plane in 3D.
  // The bounding box has zero height.
  {
    Bodies<V> b = uniform_box<V>(300, 8);
    for (V& p : b.x) p[1] = 0.25;
    CHECK(rms_error(tree(b, 0.4, 1e-3, true), direct(b, 1e-3)) < 5e-3);
  }

  // Several bodies at exactly the same position. Splitting can never separate
  // them, so the build has to stop at its depth limit instead of going on
  // forever. Softening keeps their mutual force finite (it is zero).
  {
    Bodies<V> b = uniform_box<V>(200, 9);
    for (int i = 0; i < 20; ++i) b.x[i] = random_point<V>([] { return 0.4; });
    b.x[50] = b.x[51];
    CHECK_NEAR(worst_error(tree(b, 0.0, 0.01, true), direct(b, 0.01)), 0.0, 1e-10);
    CHECK(rms_error(tree(b, 0.5, 0.01, true), direct(b, 0.01)) < 5e-3);
  }

  // Every body in the same place: zero-sized bounding box.
  {
    Bodies<V> b{std::vector<V>(10, random_point<V>([] { return 1.0; })), std::vector<double>(10, 1.0)};
    bool all_zero = true;
    for (const V& ai : tree(b, 0.5, 0.1, true)) all_zero &= norm(ai) == 0;
    CHECK(all_zero);
  }

  // Very different scales in one set: a clump 1e-9 wide inside a box 1e3 wide.
  {
    Bodies<V> b = uniform_box<V>(400, 10);
    for (int i = 0; i < 200; ++i) b.x[i] = 1e-9 * b.x[i];
    for (int i = 200; i < 400; ++i) b.x[i] = 1e3 * b.x[i];
    CHECK_NEAR(worst_error(tree(b, 0.0, 0.0, true), direct(b, 0.0)), 0.0, 1e-9);
    CHECK(rms_error(tree(b, 0.5, 0.0, true), direct(b, 0.0)) < 5e-3);
  }

  // The tree keeps its own copy of the bodies: changing the caller's arrays
  // after build() must not change the answer.
  {
    Bodies<V> b = uniform_box<V>(500, 14);
    BarnesHutTree<V> t;
    t.build(b.x, b.m);
    std::vector<V> before(b.x.size()), after(b.x.size());
    t.accelerations(0.5, 0.01, true, before);
    for (V& p : b.x) p = 3.0 * p;
    for (double& mass : b.m) mass = 0;
    t.accelerations(0.5, 0.01, true, after);
    CHECK(identical(before, after));
  }

  // The same tree object can be rebuilt after the bodies move.
  {
    Bodies<V> b = uniform_box<V>(500, 11);
    BarnesHutTree<V> t;
    std::vector<V> a(b.x.size());
    t.build(b.x, b.m);
    t.accelerations(0.5, 0.01, true, a);
    for (V& p : b.x) {
      p[0] = 1 - p[0];
      p[1] = p[1] * p[1];
    }
    t.build(b.x, b.m);
    t.accelerations(0.5, 0.01, true, a);
    CHECK(rms_error(a, direct(b, 0.01)) < 5e-3);
  }

  // The tree visits bodies in its own order for speed. That must not change
  // anything: each body's sum is still computed the same way.
  {
    const Bodies<V> b = two_clumps<V>(3000, 13);
    BarnesHutTree<V> t;
    t.build(b.x, b.m);
    std::vector<V> ordered(b.x.size()), plain(b.x.size());
    t.accelerations(0.5, 0.01, true, ordered);
    t.walk_in_tree_order = false;
    t.accelerations(0.5, 0.01, true, plain);
    CHECK(identical(ordered, plain));
  }

#ifdef _OPENMP
  // Each body's sum is done by one thread in a fixed order, so the answer
  // must not depend on how many threads there are. The same goes for the
  // build, where each thread sorts cells no other thread touches. A data race
  // would show up here as a difference.
  {
    const Bodies<V> b = two_clumps<V>(5000, 12);
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto serial_tree = tree(b, 0.5, 0.01, true);
    const auto serial_direct = direct(b, 0.01);
    const double serial_energy = potential_energy<V>(b.x, b.m, 0.01);
    omp_set_num_threads(std::max(4, threads));
    const auto parallel_tree = tree(b, 0.5, 0.01, true);
    const auto parallel_direct = direct(b, 0.01);
    const double parallel_energy = potential_energy<V>(b.x, b.m, 0.01);
    omp_set_num_threads(threads);
    CHECK(identical(serial_tree, parallel_tree));
    CHECK(identical(serial_direct, parallel_direct));
    // The energy is a sum reduced across threads, so only the order of
    // additions changes.
    CHECK_NEAR(parallel_energy / serial_energy, 1.0, 1e-12);
  }
#endif
}

}  // namespace

int main() {
  // ---- direct sum, two dimensions ---------------------------------------------

  // Two bodies: masses 2 and 3, a distance 2 apart. Each is pulled towards
  // the other with acceleration (other mass) / r^2.
  {
    Bodies<Vec2> b{{{0, 0}, {2, 0}}, {2, 3}};
    const auto a = direct(b, 0.0);
    CHECK_NEAR(a[0].x, 3.0 / 4, 1e-15);
    CHECK_NEAR(a[1].x, -2.0 / 4, 1e-15);
    CHECK_NEAR(a[0].y, 0.0, 1e-15);
    CHECK_NEAR(potential_energy(b.x, b.m, 0.0), -2.0 * 3.0 / 2.0, 1e-15);

    // With softening 1.5 the same pair: m r / (r^2 + eps^2)^(3/2).
    const auto s = direct(b, 1.5);
    CHECK_NEAR(s[0].x, 3.0 * 2 / std::pow(4 + 2.25, 1.5), 1e-15);
    CHECK_NEAR(potential_energy(b.x, b.m, 1.5), -6.0 / std::sqrt(6.25), 1e-15);
  }

  // Four equal masses on the corners of a square pull each other towards the
  // centre with the same strength, by symmetry.
  {
    Bodies<Vec2> b{{{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}, {1, 1, 1, 1}};
    const auto a = direct(b, 0.0);
    const double expected = 2 * (1.0 / 4) * std::sqrt(0.5) + 1.0 / 8;  // two sides + diagonal
    for (int i = 0; i < 4; ++i) {
      CHECK_NEAR(norm(a[i]), expected, 1e-14);
      CHECK_NEAR(dot(a[i], b.x[i]) / (norm(a[i]) * norm(b.x[i])), -1.0, 1e-14);  // points inwards
    }
  }

  // Internal forces cancel in pairs, so sum of m * a is zero.
  {
    const Bodies<Vec2> b = uniform_box<Vec2>(500, 1);
    const auto a = direct(b, 0.01);
    Vec2 total;
    double scale = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      total += b.m[i] * a[i];
      scale += b.m[i] * norm(a[i]);
    }
    CHECK_NEAR(norm(total) / scale, 0.0, 1e-13);
  }

  // The force is minus the gradient of the potential energy. Move one body a
  // little and compare the energy change with a central difference.
  {
    Bodies<Vec2> b = uniform_box<Vec2>(50, 2);
    const double eps = 0.05, d = 1e-5;
    const auto a = direct(b, eps);
    for (int i : {0, 17, 49}) {
      const Vec2 at = b.x[i];
      b.x[i] = {at.x + d, at.y};
      const double up = potential_energy(b.x, b.m, eps);
      b.x[i] = {at.x - d, at.y};
      const double down = potential_energy(b.x, b.m, eps);
      b.x[i] = at;
      CHECK_NEAR(-(up - down) / (2 * d), b.m[i] * a[i].x, 1e-6 * std::abs(b.m[i] * a[i].x) + 1e-9);
    }
  }

  // ---- direct sum, three dimensions -------------------------------------------

  // Two bodies separated by (1, 2, 2), which has length 3.
  {
    Bodies<Vec3> b{{{0, 0, 0}, {1, 2, 2}}, {2, 5}};
    const auto a = direct(b, 0.0);
    CHECK_NEAR(norm(a[0] - (5.0 / 27) * Vec3{1, 2, 2}), 0.0, 1e-15);
    CHECK_NEAR(norm(a[1] + (2.0 / 27) * Vec3{1, 2, 2}), 0.0, 1e-15);
    CHECK_NEAR(potential_energy<Vec3>(b.x, b.m, 0.0), -10.0 / 3, 1e-15);
    const std::vector<Vec3> v{{1, 2, 2}, {0, 0, 2}};
    CHECK_NEAR(kinetic_energy<Vec3>(v, b.m), 0.5 * 2 * 9 + 0.5 * 5 * 4, 1e-15);
  }

  // Eight equal masses on the corners of a cube of side 2. Each has three
  // neighbours along an edge (distance 2), three across a face (2 sqrt 2) and
  // one across the cube (2 sqrt 3), and the net pull is towards the centre.
  {
    Bodies<Vec3> b;
    for (int c = 0; c < 8; ++c) {
      b.x.push_back({c & 1 ? 1.0 : -1.0, c & 2 ? 1.0 : -1.0, c & 4 ? 1.0 : -1.0});
      b.m.push_back(1);
    }
    const auto a = direct(b, 0.0);
    const double expected = 3 * (1.0 / 4) / std::sqrt(3.0) + 3 * (1.0 / 8) * std::sqrt(2.0 / 3) + 1.0 / 12;
    for (int i = 0; i < 8; ++i) {
      CHECK_NEAR(norm(a[i]), expected, 1e-14);
      CHECK_NEAR(dot(a[i], b.x[i]) / (norm(a[i]) * norm(b.x[i])), -1.0, 1e-14);
    }
  }

  // Force = minus the gradient of the potential, along each of the three axes.
  {
    Bodies<Vec3> b = uniform_box<Vec3>(50, 2);
    const double eps = 0.05, d = 1e-5;
    const auto a = direct(b, eps);
    for (int axis = 0; axis < 3; ++axis) {
      const Vec3 at = b.x[17];
      b.x[17][axis] = at[axis] + d;
      const double up = potential_energy<Vec3>(b.x, b.m, eps);
      b.x[17][axis] = at[axis] - d;
      const double down = potential_energy<Vec3>(b.x, b.m, eps);
      b.x[17] = at;
      CHECK_NEAR(-(up - down) / (2 * d), b.m[17] * a[17][axis], 1e-6 * std::abs(b.m[17] * a[17][axis]) + 1e-9);
    }
  }

  // ---- everything together, in three dimensions -------------------------------------
  //
  // A Plummer sphere: a round cluster of stars whose density falls off as
  // (1 + r^2)^(-5/2), with velocities drawn so that the cluster is in
  // equilibrium. Left alone it should just sit there. This uses the octree
  // and leapfrog together over 500 steps and checks the physics:
  //   - the total energy starts near the known value -3 pi / 64 and stays put;
  //   - twice the kinetic energy stays close to minus the potential energy
  //     (the virial theorem for a system in equilibrium);
  //   - half the mass stays inside the radius that held half of it at the start.
  {
    const int n = 2000;
    const double softening = 0.02;
    std::mt19937_64 rng(21);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    SplitMix64 directions{21};
    std::vector<Vec3> x(n), v(n), a(n);
    std::vector<double> m(n, 1.0 / n);
    for (int i = 0; i < n; ++i) {
      // Radius from the cumulative mass profile M(r) = r^3 / (1 + r^2)^(3/2).
      const double r = 1 / std::sqrt(std::pow(u(rng), -2.0 / 3) - 1);
      // Speed as a fraction q of the escape speed, drawn by rejection from
      // the density q^2 (1 - q^2)^(7/2), whose maximum is below 0.1.
      double q = 0;
      do q = u(rng); while (0.1 * u(rng) > q * q * std::pow(1 - q * q, 3.5));
      x[i] = r * random_direction<Vec3>(directions);
      v[i] = (q * std::sqrt(2.0) * std::pow(1 + r * r, -0.25)) * random_direction<Vec3>(directions);
    }
    // Take out the small net momentum the random draw left behind.
    Vec3 drift;
    for (const Vec3& vi : v) drift += (1.0 / n) * vi;
    for (Vec3& vi : v) vi -= drift;

    BarnesHutTree<Vec3> t;
    auto gravity = [&](std::span<const Vec3> pos, std::span<Vec3> acc) {
      t.build(pos, m);
      t.accelerations(0.5, softening, true, acc);
    };
    auto half_mass_radius = [&] {
      std::vector<double> radii;
      for (const Vec3& p : x) radii.push_back(norm(p));
      std::nth_element(radii.begin(), radii.begin() + n / 2, radii.end());
      return radii[n / 2];
    };

    const double kinetic0 = kinetic_energy<Vec3>(v, m), potential0 = potential_energy<Vec3>(x, m, softening);
    const double radius0 = half_mass_radius();
    CHECK_NEAR(kinetic0 + potential0, -3 * std::numbers::pi / 64, 0.015);
    CHECK_NEAR(2 * kinetic0 / -potential0, 1.0, 0.1);
    CHECK_NEAR(radius0, 1.305, 0.1);  // exact half-mass radius of the Plummer sphere

    gravity(x, a);
    for (int step = 0; step < 500; ++step)
      leapfrog_step(std::span(x), std::span(v), std::span(a), 0.02, gravity);

    const double kinetic1 = kinetic_energy<Vec3>(v, m), potential1 = potential_energy<Vec3>(x, m, softening);
    std::printf("Plummer sphere, 500 steps: energy %.5f -> %.5f, 2K/|W| %.3f -> %.3f, half-mass radius %.3f -> %.3f\n",
                kinetic0 + potential0, kinetic1 + potential1, 2 * kinetic0 / -potential0,
                2 * kinetic1 / -potential1, radius0, half_mass_radius());
    CHECK_NEAR((kinetic1 + potential1) / (kinetic0 + potential0), 1.0, 5e-3);
    CHECK_NEAR(2 * kinetic1 / -potential1, 1.0, 0.1);
    CHECK_NEAR(half_mass_radius() / radius0, 1.0, 0.1);
  }

  // ---- the tree ------------------------------------------------------------------

  tree_tests<Vec2>("2D");
  tree_tests<Vec3>("3D");

  return simbook_test::failures();
}
