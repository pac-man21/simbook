#pragma once
// Barnes-Hut tree for gravity (Barnes & Hut, Nature 1986).
//
// The bodies go into a tree of square cells, each split into four (a quadtree,
// for Vec2) or of cubes split into eight (an octree, for Vec3). To get the pull
// on one body, walk the tree from the root: a cell that is small compared to
// its distance is replaced by a single point at its centre of mass (plus,
// optionally, a quadrupole correction); a cell that is too close is opened and
// its children are looked at instead. Roughly N log N work for all bodies,
// against N^2 for the direct sum.
//
// G = 1 and `eps` is the softening length, as in direct.hpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "simbook/core/vec2.hpp"

namespace simbook {

template <class V = Vec2>
class BarnesHutTree {
 public:
  static constexpr int dim = V::dim;
  static constexpr int n_children = 1 << dim;

  struct Node {
    V centre;        // the cell this node covers: centre and half its width
    double half = 0;
    double mass = 0;
    V com;           // centre of mass of the bodies inside
    // Quadrupole moment about the centre of mass:
    //   Q = sum of m * (3 d d^T - |d|^2 I),   d = body position - com.
    // q[j] is row j of the matrix. It is symmetric, so this stores a few
    // numbers twice; in return the code below is the same in 2D and 3D.
    std::array<V, V::dim> q{};
    int child = -1;  // index of the first of n_children consecutive children; -1 for a leaf
    // The bodies inside are bodies()[begin], ..., bodies()[end - 1].
    int begin = 0, end = 0;
  };

  struct Body {
    V x;
    double m;
    int id;  // which of the caller's bodies this is
  };

  // Builds the tree. The positions and masses are copied, so the tree does not
  // depend on the caller's arrays afterwards; it must be rebuilt when the
  // bodies move.
  //
  // The build works one level at a time. Every cell on the current level that
  // holds more than leaf_size bodies gets children, and its bodies are sorted
  // by the child they fall in, so that each child's bodies sit next to each
  // other in the array. When the loop ends, the bodies are in the order a
  // depth-first walk meets them, and every node's bodies are one contiguous
  // run of that order.
  void build(std::span<const V> x, std::span<const double> m) {
    const int n = static_cast<int>(x.size());
    nodes_.clear();
    level_start_.clear();
    bodies_.resize(n);
    scratch_.resize(n);
    if (n == 0) return;
    for (int i = 0; i < n; ++i) bodies_[i] = {x[i], m[i], i};

    // Root: the smallest square (cube) that holds every body.
    V lo = x[0], hi = x[0];
    for (const V& p : x) {
      for (int j = 0; j < dim; ++j) {
        lo[j] = std::min(lo[j], p[j]);
        hi[j] = std::max(hi[j], p[j]);
      }
    }
    Node root;
    root.centre = 0.5 * (lo + hi);
    for (int j = 0; j < dim; ++j) root.half = std::max(root.half, 0.5 * (hi[j] - lo[j]));
    if (root.half == 0) root.half = 1;  // a single body, or all in one spot
    root.end = n;
    nodes_.push_back(root);

    int level_begin = 0;
    for (int depth = 0; level_begin < static_cast<int>(nodes_.size()); ++depth) {
      const int level_end = static_cast<int>(nodes_.size());
      level_start_.push_back(level_begin);

      // Hand out children. Past max_depth we stop splitting whatever the
      // count: bodies at the same position would otherwise split forever.
      // This loop grows the node array, so it runs on one thread.
      for (int k = level_begin; k < level_end && depth < max_depth; ++k) {
        if (nodes_[k].end - nodes_[k].begin <= leaf_size) continue;
        nodes_[k].child = static_cast<int>(nodes_.size());
        const Node parent = nodes_[k];  // copy: push_back may reallocate
        for (int c = 0; c < n_children; ++c) {
          Node child;
          child.half = 0.5 * parent.half;
          for (int j = 0; j < dim; ++j)
            child.centre[j] = parent.centre[j] + ((c >> j) & 1 ? child.half : -child.half);
          nodes_.push_back(child);
        }
      }

      // Sort each split cell's bodies by child: count how many go to each,
      // then move them to their places. Different cells own different
      // stretches of the body array, so they can be sorted at the same time.
      #pragma omp parallel for schedule(guided) if (n > 500)
      for (int k = level_begin; k < level_end; ++k) {
        const Node& node = nodes_[k];
        if (node.child < 0) continue;
        int count[n_children] = {};
        for (int i = node.begin; i < node.end; ++i) ++count[child_of(node, bodies_[i].x)];
        int place[n_children];
        int at = node.begin;
        for (int c = 0; c < n_children; ++c) {
          place[c] = at;
          nodes_[node.child + c].begin = at;
          at += count[c];
          nodes_[node.child + c].end = at;
        }
        for (int i = node.begin; i < node.end; ++i) scratch_[place[child_of(node, bodies_[i].x)]++] = bodies_[i];
        std::copy(scratch_.begin() + node.begin, scratch_.begin() + node.end, bodies_.begin() + node.begin);
      }
      level_begin = level_end;
    }

    // Masses and moments, deepest level first so that children are done
    // before their parents. Nodes on one level do not depend on each other.
    for (int level = static_cast<int>(level_start_.size()) - 1; level >= 0; --level) {
      const int first = level_start_[level];
      const int last = level + 1 < static_cast<int>(level_start_.size()) ? level_start_[level + 1]
                                                                         : static_cast<int>(nodes_.size());
      #pragma omp parallel for schedule(guided) if (last - first > 500)
      for (int k = first; k < last; ++k) {
        Node& node = nodes_[k];
        V weighted;
        if (node.child < 0) {
          for (int i = node.begin; i < node.end; ++i) {
            node.mass += bodies_[i].m;
            weighted += bodies_[i].m * bodies_[i].x;
          }
          if (node.mass == 0) continue;
          node.com = (1.0 / node.mass) * weighted;
          for (int i = node.begin; i < node.end; ++i)
            add_quadrupole(node, bodies_[i].m, bodies_[i].x - node.com);
        } else {
          for (int c = 0; c < n_children; ++c) {
            const Node& child = nodes_[node.child + c];
            node.mass += child.mass;
            weighted += child.mass * child.com;
          }
          if (node.mass == 0) continue;
          node.com = (1.0 / node.mass) * weighted;
          // Parallel-axis rule: a child's quadrupole about our centre of mass
          // is its own quadrupole plus that of a point mass sitting at its com.
          for (int c = 0; c < n_children; ++c) {
            const Node& child = nodes_[node.child + c];
            for (int j = 0; j < dim; ++j) node.q[j] += child.q[j];
            add_quadrupole(node, child.mass, child.com - node.com);
          }
        }
      }
    }
  }

  // Fills a[i] with the acceleration of body i, numbered as they were given
  // to build().
  //
  // theta is the opening angle: smaller is more accurate and slower, and
  // theta = 0 opens every cell, which reproduces the direct sum. With
  // use_quadrupole the far-cell approximation keeps one more term of the
  // multipole expansion, so the error falls off faster as theta shrinks.
  void accelerations(double theta, double eps, bool use_quadrupole, std::span<V> a) const {
    const int n_bodies = static_cast<int>(bodies_.size());
    const double eps2 = eps * eps;

    // Bodies are visited in sorted order, not in the order they were given.
    // Two bodies close together in space open almost the same cells, so the
    // nodes one walk pulled into the cache are still there for the next. On a
    // million bodies this makes the walk several times faster than going
    // through them in input order (measured in studies/tree_study.cpp).
    std::vector<int> sorted_index;
    if (!walk_in_tree_order) {
      sorted_index.resize(n_bodies);
      for (int s = 0; s < n_bodies; ++s) sorted_index[bodies_[s].id] = s;
    }

    #pragma omp parallel for schedule(dynamic, 256) if (n_bodies > 500)
    for (int visit = 0; visit < n_bodies; ++visit) {
      const int self = walk_in_tree_order ? visit : sorted_index[visit];
      const V p = bodies_[self].x;
      V sum;
      // Depth-first walk with an explicit stack. Each level leaves at most
      // n_children - 1 siblings waiting, so this size is always enough.
      int stack[(n_children - 1) * max_depth + 1];
      int top = 0;
      stack[top++] = 0;
      while (top > 0) {
        const Node& node = nodes_[stack[--top]];
        if (node.mass == 0) continue;

        if (node.child < 0) {
          for (int k = node.begin; k < node.end; ++k) {
            if (k == self) continue;
            const V d = bodies_[k].x - p;
            const double r2 = norm2(d) + eps2;
            sum += (bodies_[k].m / (r2 * std::sqrt(r2))) * d;
          }
          continue;
        }

        // Accept the cell if  width / theta + offset < distance,  where offset
        // is how far the centre of mass sits from the middle of the cell. The
        // textbook test is just width / distance < theta; the offset term is
        // Barnes' 1994 fix. Without it a cell whose mass is bunched in one
        // corner can be accepted by a body that lies inside the cell.
        const V r = p - node.com;  // from the cell to the body
        const double dist2 = norm2(r);
        const double reach = 2 * node.half / theta + norm(node.com - node.centre);
        if (reach * reach < dist2) {
          const double r2 = dist2 + eps2;
          const double inv_r = 1.0 / std::sqrt(r2);
          const double inv_r3 = inv_r / r2;
          sum -= (node.mass * inv_r3) * r;
          if (use_quadrupole) {
            // a = Q r / r^5 - (5/2) (r.Q r) r / r^7
            V qr;
            for (int j = 0; j < dim; ++j) qr[j] = dot(node.q[j], r);
            const double inv_r5 = inv_r3 / r2;
            sum += inv_r5 * qr - (2.5 * dot(r, qr) * inv_r5 / r2) * r;
          }
        } else {
          for (int c = 0; c < n_children; ++c) stack[top++] = node.child + c;
        }
      }
      a[bodies_[self].id] = sum;
    }
  }

  const std::vector<Node>& nodes() const { return nodes_; }

  // The bodies in the tree's sorted order.
  const std::vector<Body>& bodies() const { return bodies_; }

  // Only here so the effect of the visiting order can be measured. Leave it on.
  bool walk_in_tree_order = true;

 private:
  // 2^-48 of the root's width is far below the spacing of any real set of
  // distinct points, so only (near-)coincident bodies ever reach this depth.
  static constexpr int max_depth = 48;

  // A cell with this many bodies or fewer is not split further. Leaves with
  // several bodies make the tree much smaller, and the walk then handles each
  // leaf's bodies exactly, one by one. 8 was the fastest of 1, 4, 8 and 16
  // when measured on a million bodies.
  static constexpr int leaf_size = 8;

  // Which child of `node` the point p falls in: bit j is set if p is on the
  // upper side of the cell's centre along axis j.
  static int child_of(const Node& node, const V& p) {
    int c = 0;
    for (int j = 0; j < dim; ++j) c |= (p[j] > node.centre[j] ? 1 : 0) << j;
    return c;
  }

  static void add_quadrupole(Node& node, double mass, V d) {
    const double d2 = norm2(d);
    for (int j = 0; j < dim; ++j) {
      node.q[j] += (3 * mass * d[j]) * d;
      node.q[j][j] -= mass * d2;
    }
  }

  std::vector<Body> bodies_;   // sorted into tree order
  std::vector<Body> scratch_;  // working space for the sort
  std::vector<Node> nodes_;    // level by level, root first
  std::vector<int> level_start_;  // index of the first node of each level
};

}  // namespace simbook
