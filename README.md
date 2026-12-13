# simbook

Header-only C++20 implementations of a few standard simulation methods, with
tests against problems that have exact solutions.

- Time integrators for N-body problems: Euler, leapfrog, Yoshida 4th order
- Barnes-Hut tree for gravity in 2D and 3D, with quadrupole moments, parallel
  with OpenMP
- Fast marching for the Eikonal equation, first and second order
- Walk on spheres, a Monte Carlo solver for Laplace's equation

There are two demos: a [collision of two disc galaxies](demos/galaxy_collision)
and the [arrival time of the 2004 Indian Ocean tsunami](demos/tsunami)
compared with tide-gauge records.

| | |
|---|---|
| ![Two disc galaxies passing each other](docs/figures/galaxy_collision.gif) | ![Computed arrival time of the 2004 Indian Ocean tsunami](docs/figures/tsunami_map.png) |

The maths behind each method, with derivations and references, is in
[docs/methods.md](docs/methods.md). [docs/report.pdf](docs/report.pdf) is a
shorter version of the same.

## Build

Needs a C++20 compiler and CMake 3.20 or newer. OpenMP is used if it is found.

```sh
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The tests run in a few seconds and print the convergence tables they measure.

Options:

- `-DSIMBOOK_OPENMP=OFF` builds without OpenMP.
- `-DSIMBOOK_SANITIZE=ON` builds with the address and undefined-behaviour
  sanitizers.

`gpu_study` is built only if OpenCL is found (on Ubuntu,
`sudo apt install ocl-icd-opencl-dev`).

The plotting scripts need matplotlib:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Convergence

Each method is run at several resolutions on a problem with a known answer,
and the slope of error against resolution is compared with the theoretical
order.

| Method | Reference | Expected | Measured |
|---|---|---|---|
| Euler | Kepler orbit | 1 | 1.00 |
| Leapfrog | Kepler orbit | 2 | 2.00 |
| Yoshida | Kepler orbit | 4 | 3.99 |
| Tree, monopole, 2D / 3D | direct sum | 2 | 2.01 / 2.02 |
| Tree, quadrupole, 2D / 3D | direct sum | 3 | 3.15 / 2.97 |
| Fast marching, first order | closed form | 1 | 1.01 |
| Fast marching, second order | closed form | 2 | 2.06 |
| Fast marching, lat-lon grid | great-circle distance | 1 | 1.00 |
| Walk on spheres, in number of walks | harmonic functions | 1/2 | 0.50 |

For the tree the order is in (cell size / distance) for a single distant
cell. The fast marching orders need the cells around the source to be
initialised exactly; started from a single cell, the measured orders drop to
0.78 and 1.02. Details are in [docs/methods.md](docs/methods.md).

![Fast marching error against grid spacing](docs/figures/eikonal_convergence.png)

## Performance

Measured on an 8-core i7-11800H (16 threads) with GCC 15 at `-O3`. One force
evaluation with the tree at opening angle 0.5, with quadrupoles:

| Bodies | Direct sum, 2D | Tree, 2D | Tree, 3D |
|---|---|---|---|
| 256,000 | 27.2 s | 0.11 s | 0.40 s |
| 1,024,000 | | 0.55 s | 1.88 s |
| 4,096,000 | | 2.5 s | 8.6 s |

The RMS force error at this setting is 0.04%.

![Time and speed-up against threads](docs/figures/tree_threads.png)

The force walk speeds up 6.3 times on 16 threads. Walking the bodies in tree
order instead of input order is 2.2 times faster on one thread, because
neighbouring bodies visit mostly the same nodes. The tree build takes about
15% of the total and does not get faster with more threads.

`studies/gpu_study.cpp` runs the direct sum on a GPU through OpenCL for
comparison. On an RTX 3050 Ti in single precision it is 56 times faster than
the CPU direct sum at 256,000 bodies, and slower than the CPU tree above
roughly 32,000.

[studies/README.md](studies/README.md) lists the programs that produce these
numbers and the figures.

## Usage

Add `include/` to the include path.

Gravity with the tree and leapfrog (`Vec2` works the same way):

```cpp
#include "simbook/core/integrators.hpp"
#include "simbook/nbody/barnes_hut.hpp"

using simbook::Vec3;

std::vector<Vec3> x, v;    // positions and velocities
std::vector<double> m;     // masses

simbook::BarnesHutTree<Vec3> tree;
auto gravity = [&](std::span<const Vec3> pos, std::span<Vec3> acc) {
  tree.build(pos, m);
  tree.accelerations(0.5, 0.01, true, acc);   // opening angle, softening, quadrupole
};

std::vector<Vec3> a(x.size());
gravity(x, a);
for (int step = 0; step < 1000; ++step)
  simbook::leapfrog_step(std::span(x), std::span(v), std::span(a), 0.01, gravity);
```

Arrival times on a grid:

```cpp
#include "simbook/eikonal/fast_marching.hpp"

int nx = 400, ny = 300;
std::vector<double> speed(nx * ny, 1.0);                        // speed <= 0 is a wall
std::vector<simbook::EikonalSource> sources{{200, 150, 0.0}};   // column, row, start time

// Cell spacing 0.1 in x and y, second-order scheme.
std::vector<double> T = simbook::fast_marching(nx, ny, speed, 0.1, 0.1, sources, 2);
// T[j * nx + i] is the arrival time at column i, row j.
```

Laplace's equation at one point of the unit disc, with boundary values `g`:

```cpp
#include "simbook/montecarlo/walk_on_spheres.hpp"

using simbook::Vec2;

auto distance_to_boundary = [](Vec2 p) { return 1 - norm(p); };
auto g = [](Vec2 p) { return p.x * p.x - p.y * p.y; };

// 100000 walks, stopping distance 1e-5, seed 42.
auto u = simbook::walk_on_spheres(Vec2{0.3, 0.4}, distance_to_boundary, g, 100000, 1e-5, 42);
// u.value, u.standard_error
```

## Layout

```
include/simbook/
  core/vec2.hpp                    Vec2 and Vec3
  core/integrators.hpp             Euler, leapfrog, Yoshida
  core/convergence.hpp             fits the order of a method from a set of runs
  nbody/direct.hpp                 pairwise gravity, kinetic and potential energy
  nbody/barnes_hut.hpp             quadtree / octree
  eikonal/fast_marching.hpp
  montecarlo/walk_on_spheres.hpp
tests/                             one program per area
studies/                           convergence and timing measurements
demos/                             galaxy collision, tsunami
scripts/                           plotting
docs/                              methods.md, report, figures
```

## Limitations

- The tree build is not parallel in any useful sense: at most 1.3 times
  faster with more threads.
- The GPU code is only the direct sum. There is no tree on the GPU.
- Fast marching works on 2D grids only.
- Walk on spheres handles Laplace's equation with Dirichlet boundary values
  only.
- The galaxy demo is 2D. The 3D code is covered by the tests and timing
  studies but has no demo.
- The tsunami demo gives first-arrival times, not wave heights.

## Licence

MIT, see [LICENSE](LICENSE).
