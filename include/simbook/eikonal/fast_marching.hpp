#pragma once
// Fast marching method for the Eikonal equation  |grad T| = 1 / c
// (Sethian, PNAS 1996; Tsitsiklis 1995).
//
// c(x, y) is how fast a front moves at each point and T(x, y) is when the
// front first gets there. The algorithm is Dijkstra's with a different
// relaxation step: cells are finalised in order of increasing T using a heap,
// and each newly finalised cell updates its four neighbours. Where Dijkstra
// would take min(T_neighbour + edge), fast marching solves a small quadratic
// that combines the x and y neighbours, because the front can arrive from a
// diagonal direction that is not an edge of the grid.
//
// With order = 2 the one-sided differences in that quadratic use two cells
// behind the front instead of one wherever two are available, which makes the
// method second-order accurate on smooth solutions.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <span>
#include <utility>
#include <vector>

namespace simbook {

// A cell where the arrival time is known in advance. The solver keeps these
// values as given and works outwards from them.
struct EikonalSource {
  int i = 0, j = 0;   // column and row
  double time = 0;    // when the front is at this cell
};

// Solves on an nx-by-ny grid stored row by row: cell (i, j) is at index
// j * nx + i.
//
//   speed  one value per cell. Cells with speed <= 0 are walls: the front
//          never enters them and their T stays infinite.
//   dx     cell width, one value per row. On a latitude-longitude grid the
//          rows get narrower towards the poles, which is why this is not a
//          single number.
//   dy     cell height, the same everywhere.
//   order  1 or 2, the accuracy of the differences (see the top of the file).
//
// Returns T for every cell; infinity where the front cannot reach.
inline std::vector<double> fast_marching(int nx, int ny, std::span<const double> speed,
                                         std::span<const double> dx, double dy,
                                         std::span<const EikonalSource> sources, int order = 1) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> T(static_cast<std::size_t>(nx) * ny, inf);
  std::vector<char> done(T.size(), 0);    // the front has passed; T is final
  std::vector<char> given(T.size(), 0);   // a source cell

  // Min-heap of (tentative time, cell). A cell is pushed again every time its
  // time improves; the outdated entries are skipped when they surface.
  using Entry = std::pair<double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;

  for (const EikonalSource& s : sources) {
    const int k = s.j * nx + s.i;
    if (speed[k] > 0 && s.time < T[k]) {
      T[k] = s.time;
      given[k] = 1;
      heap.push({s.time, k});
    }
  }

  // What cell n sees along one axis: the time `t` behind it and the spacing
  // `h` to use, so that the derivative of T along the axis is (T - t) / h.
  //
  // `pos` is the cell's index along the axis, `count` the number of cells
  // along it and `stride` the index step to the next one. Only finished
  // neighbours count: those are the cells the front has already passed, so
  // information flows the right way. If neither is finished, t is infinite.
  struct Upwind {
    double t, h;
  };
  auto upwind = [&](int n, int pos, int count, int stride, double h) -> Upwind {
    double t = inf;
    int side = 0;
    if (pos > 0 && done[n - stride]) {
      t = T[n - stride];
      side = -1;
    }
    if (pos < count - 1 && done[n + stride] && T[n + stride] < t) {
      t = T[n + stride];
      side = +1;
    }
    // Second order: with T1 one cell back and T2 two cells back, the
    // derivative is (3 T - 4 T1 + T2) / (2 h), which is (T - t') / h' with
    // t' = (4 T1 - T2) / 3 and h' = 2 h / 3. Used only if the second cell is
    // finished and no later than the first, so that it is also upwind.
    const int far = pos + 2 * side;
    if (order == 2 && side != 0 && far >= 0 && far < count) {
      const int k2 = n + 2 * side * stride;
      if (done[k2] && T[k2] <= t) return {(4 * t - T[k2]) / 3, 2 * h / 3};
    }
    return {t, h};
  };

  while (!heap.empty()) {
    const int k = heap.top().second;
    heap.pop();
    if (done[k]) continue;
    done[k] = 1;

    const int ci = k % nx, cj = k / nx;
    const int neighbours[4][2] = {{ci - 1, cj}, {ci + 1, cj}, {ci, cj - 1}, {ci, cj + 1}};
    for (const auto& nb : neighbours) {
      const int i = nb[0], j = nb[1];
      if (i < 0 || i >= nx || j < 0 || j >= ny) continue;
      const int n = j * nx + i;
      if (done[n] || given[n] || speed[n] <= 0) continue;

      const auto [a, hx] = upwind(n, i, nx, 1, dx[j]);  // along x
      const auto [b, hy] = upwind(n, j, ny, nx, dy);    // along y
      const double s = 1.0 / speed[n];

      // Front arriving along one axis only: plain "neighbour + travel time".
      double t = std::min(a + hx * s, b + hy * s);

      // Front arriving at an angle: solve
      //   ((t - a) / hx)^2 + ((t - b) / hy)^2 = s^2
      // for the larger root. It is only valid if it is later than both a and
      // b; otherwise one of them is not really upwind and the one-sided value
      // above stands.
      if (a < inf && b < inf) {
        const double wx = 1.0 / (hx * hx), wy = 1.0 / (hy * hy);
        const double A = wx + wy;
        const double B = wx * a + wy * b;
        const double C = wx * a * a + wy * b * b - s * s;
        const double disc = B * B - A * C;
        if (disc >= 0) {
          const double root = (B + std::sqrt(disc)) / A;
          if (root >= std::max(a, b)) t = root;
        }
      }

      if (t < T[n]) {
        T[n] = t;
        heap.push({t, n});
      }
    }
  }
  return T;
}

// Same, for a grid whose cells all have the same width.
inline std::vector<double> fast_marching(int nx, int ny, std::span<const double> speed, double dx,
                                         double dy, std::span<const EikonalSource> sources,
                                         int order = 1) {
  const std::vector<double> widths(ny, dx);
  return fast_marching(nx, ny, speed, std::span<const double>(widths), dy, sources, order);
}

}  // namespace simbook
