# Methods

Notes on why each method in simbook works, how accurate it should be, and what
was measured. The measured numbers come from the programs in `studies/`; the
commands to reproduce them are in the [README](../README.md).

Units throughout: $G = 1$. Timings were taken on a laptop with an 8-core Intel
i7-11800H (16 hardware threads) and an NVIDIA RTX 3050 Ti, with GCC 15 at
`-O3`. Each is the fastest of at least three runs.

- [1. Time stepping](#1-time-stepping)
- [2. Gravity with a Barnes-Hut tree](#2-gravity-with-a-barnes-hut-tree)
- [3. Fast marching for the Eikonal equation](#3-fast-marching-for-the-eikonal-equation)
- [4. Walk on spheres for Laplace's equation](#4-walk-on-spheres-for-laplaces-equation)
- [References](#references)

## 1. Time stepping

The N-body problem is a system of ordinary differential equations

$$\dot x = v, \qquad \dot v = a(x),$$

where $x$ collects all positions and $a(x)$ is the gravitational acceleration.
An integrator turns $(x, v)$ at time $t$ into an approximation at time $t + h$.
Code: [`core/integrators.hpp`](../include/simbook/core/integrators.hpp). The
same code runs in two and in three dimensions; the tests repeat the orbit below
tilted out of the plane and get the same errors.

### Euler

$$x_{n+1} = x_n + h\,v_n, \qquad v_{n+1} = v_n + h\,a(x_n).$$

The Taylor series of the exact solution is
$x(t+h) = x + h v + \tfrac12 h^2 a + \dots$, so one Euler step is wrong by a
term of size $h^2$. Reaching a fixed time $T$ takes $T/h$ steps, and the errors
add up to something of size $h$. Euler is a first-order method: halve the step
and the error halves.

### Leapfrog

In kick-drift-kick form:

$$v_{n+1/2} = v_n + \tfrac{h}{2}\,a(x_n), \qquad
  x_{n+1} = x_n + h\,v_{n+1/2}, \qquad
  v_{n+1} = v_{n+1/2} + \tfrac{h}{2}\,a(x_{n+1}).$$

The last acceleration of one step is the first of the next, so it costs one
force evaluation per step, the same as Euler.

**Why it is second order.** The step is symmetric in time: running it with
$-h$ undoes it exactly. A symmetric method cannot have odd order. To see this,
write the numerical step as $\Phi_h$ and the exact solution over time $h$ as
$\varphi_h$, and suppose the method has order $p$:

$$\Phi_h(y) = \varphi_h(y) + C(y)\,h^{p+1} + O(h^{p+2}).$$

Apply a step of $-h$ after a step of $h$. The exact parts cancel, and the two
error terms add up to $\bigl(1 + (-1)^{p+1}\bigr)\,C\,h^{p+1}$ plus higher
orders. Symmetry says the result is exactly $y$, so that coefficient is zero,
which forces $p + 1$ to be odd. Leapfrog is clearly at least first order, so
it is at least second.

**Why the energy does not drift.** Each of the three sub-steps is a shear of
phase space: a kick changes $v$ by an amount that depends only on $x$, and a
drift changes $x$ by an amount that depends only on $v$. Shears preserve
phase-space volume, and more precisely they are symplectic maps, the same kind
of map as the exact flow of a Hamiltonian system. The consequence, proved by
backward error analysis (Hairer, Lubich & Wanner 2003), is that the leapfrog
trajectory is, to very high accuracy, the exact trajectory of a slightly
different Hamiltonian $\tilde H = H + O(h^2)$. That nearby energy is conserved,
so the true energy can only wobble by $O(h^2)$ around its starting value.
That result is quoted here, not derived.

**Angular momentum is conserved exactly.** The total angular momentum is
$L = \sum_i m_i\, x_i \times v_i$. A drift adds $h\,v_i$ to $x_i$, which changes
$L$ by $h \sum m_i\, v_i \times v_i = 0$. A kick adds a multiple of $a_i$ to
$v_i$, which changes $L$ by a multiple of $\sum m_i\, x_i \times a_i$. That is
the total torque of the internal forces, and it vanishes because the force
between any pair of bodies points along the line joining them. So $L$ changes
only by round-off, whatever the step size. The test suite checks this to 12
digits over 100 orbits.

### Yoshida's fourth-order scheme

Write $S_h$ for one leapfrog step. Yoshida (1990) composes three of them,

$$Y_h = S_{w_1 h} \circ S_{w_0 h} \circ S_{w_1 h},$$

and picks the weights to cancel the leading error. Leapfrog's local error is
$C h^3 + O(h^5)$ (only odd powers, by the symmetry argument). The three
sub-steps must cover a total time $h$, and their $h^3$ errors must sum to zero:

$$2 w_1 + w_0 = 1, \qquad 2 w_1^3 + w_0^3 = 0
\quad\Longrightarrow\quad
w_1 = \frac{1}{2 - 2^{1/3}}, \quad w_0 = -\frac{2^{1/3}}{2 - 2^{1/3}}.$$

The composition is again symmetric, so its order is even, and with the $h^3$
term gone it is fourth order. Note $w_0 \approx -1.70$ is negative: the middle
sub-step runs backwards. It costs three force evaluations per step.

### Measured

Two bodies on a Kepler orbit with eccentricity 0.5, compared with the exact
solution (obtained by solving Kepler's equation) at $t = 3$:

![Error against step size for the three integrators](figures/integrator_convergence.png)

| Method | Expected order | Measured slope | Error at $h = 0.00375$ |
|---|---|---|---|
| Euler | 1 | 0.94, rising to 1.00 as $h$ shrinks | $1.1 \times 10^{-1}$ |
| Leapfrog | 2 | 2.00 | $1.5 \times 10^{-4}$ |
| Yoshida | 4 | 3.99 | $3.1 \times 10^{-8}$ |

Euler's slope is below 1 on the coarse steps because its error there is as
large as the orbit itself. Between the two finest steps it is 0.997. Yoshida's
last point, at $5 \times 10^{-13}$, is starting to feel round-off.

The same orbit followed for many periods at 200 steps per orbit:

![Energy error over many orbits](figures/integrator_energy.png)

Leapfrog's energy error swings between 0 and $2.7 \times 10^{-3}$ within
every orbit, and that range is the same in orbit 50 as in orbit 1. Yoshida
does the same with a range of $2.0 \times 10^{-5}$. Euler has lost 40% of the
orbit's binding energy after one orbit and 93% after ten, at which point the
two bodies are close to flying apart.

## 2. Gravity with a Barnes-Hut tree

Code: [`nbody/barnes_hut.hpp`](../include/simbook/nbody/barnes_hut.hpp), with
the exact pairwise sum it is tested against in
[`nbody/direct.hpp`](../include/simbook/nbody/direct.hpp).

Both are written once for two and three dimensions. In the two-dimensional
case the bodies move in a plane but the force law is still the ordinary
$m / r^2$. Think of a thin disc galaxy seen face-on.

### The idea

Summing the pull of every body on every other costs $N^2$ operations. Barnes
and Hut (1986) put the bodies in a tree of cells: squares that split into four
in the plane (a quadtree), cubes that split into eight in space (an octree).
Every cell stores the total mass and centre of mass of what is inside. Seen
from far enough away, a cell can be replaced by a single point. "Far enough"
is controlled by one number, the opening angle $\theta$: a cell of width $s$
at distance $d$ is accepted if $s/d < \theta$ and opened into its children
otherwise. Each body then interacts with about $\log N$ cells instead of $N$
bodies.

### The multipole expansion

Take a cell with bodies of mass $m_k$ at positions $c + d_k$, where $c$ is the
cell's centre of mass, and a point at $c + r$ with $r = |r|$ much larger than
any $|d_k|$. The potential there is

$$\phi = -\sum_k \frac{m_k}{|r - d_k|}.$$

Expanding in powers of $d_k / r$:

$$\frac{1}{|r - d|} = \frac{1}{r} + \frac{r \cdot d}{r^3}
  + \frac{3 (r \cdot d)^2 - r^2 d^2}{2 r^5} + O\!\left(\frac{d^3}{r^4}\right).$$

Summing over the bodies gives three terms.

- **Monopole:** $-M/r$ with $M = \sum m_k$. This is the single point at the
  centre of mass.
- **Dipole:** $-\,r \cdot \bigl(\sum m_k d_k\bigr) / r^3$. But $\sum m_k d_k = 0$,
  because the $d_k$ are measured from the centre of mass. So this term
  vanishes, which is the whole reason for expanding about the centre of mass
  and not the middle of the cell.
- **Quadrupole:** $-\tfrac12\, r^{\mathsf T} Q\, r / r^5$ with
  $Q = \sum_k m_k \bigl(3\, d_k d_k^{\mathsf T} - |d_k|^2 I\bigr)$.

The acceleration is minus the gradient:

$$a = -\frac{M\, r}{r^3} + \frac{Q\, r}{r^5} - \frac{5}{2}\,\frac{(r^{\mathsf T} Q\, r)\; r}{r^7}.$$

Since the dipole is zero, stopping at the monopole leaves a relative error of
order $(s/d)^2$, and keeping the quadrupole leaves $(s/d)^3$.

A parent's $Q$ follows from its children's without going back to the bodies:
shift each child's $Q$ to the parent's centre of mass by adding the quadrupole
of a point mass $M_{\text{child}}$ at the child's centre of mass (the
parallel-axis rule), then add them up.

One approximation to be aware of: with softening, the code simply replaces
$r^2$ by $r^2 + \epsilon^2$ in the formula above. That is exact for the
monopole of a single body and approximate otherwise. It is harmless in
practice, since accepted cells are many softening lengths away, and the tests
with softening confirm it.

### When to accept a cell

The textbook rule $s/d < \theta$ has a known flaw. If a cell's mass is bunched
in one corner, the centre of mass is in that corner, and a body near the
opposite corner can be further than $s/\theta$ from it while still being
*inside* the cell. The expansion is not valid there at all. Salmon and Warren
(1994) showed how badly this can go wrong. The code uses Barnes's fix: accept
only if

$$d > \frac{s}{\theta} + \delta,$$

where $\delta$ is the distance from the cell's centre of mass to its
geometric centre. This can never accept a cell that contains the body, as long
as $\theta$ is not too large. Any point of the cell is within half a diagonal
of the centre, $s\sqrt{D}/2$ in $D$ dimensions, and so within
$s\sqrt{D}/2 + \delta$ of the centre of mass. That is no more than
$s/\theta + \delta$ whenever $\theta \le 2/\sqrt{D}$: 1.41 in the plane and
1.15 in space.

### Building the tree

The build sorts the bodies. Start with all of them in the root cell. Take
every cell on the current level that holds more than 8 bodies, give it
children, and reorder its bodies so that those falling in the first child come
first, then those in the second, and so on (count how many go to each child,
then move each body to its place). Repeat on the next level. At the end the
bodies are in the order a depth-first walk of the tree would meet them, each
cell's bodies are one contiguous run of that order, and a cell only needs to
remember where its run starts and ends.

Three details matter in practice.

- **Leaves hold up to 8 bodies.** With one body per leaf the tree for a
  million bodies in the plane has 2.9 million nodes; with 8 it has 0.36
  million. The walk handles a leaf's bodies one by one, exactly. On a million
  bodies, 8 was the fastest of the sizes tried (1, 4, 8, 16), and the force
  error at $\theta = 0.5$ also came out three times smaller than with single
  bodies, because more of the near field is summed exactly.
- **Coincident bodies.** Two bodies at the same position can never be
  separated by splitting. The build stops at 48 levels and lets them share a
  leaf.
- **The walk visits bodies in tree order.** Two bodies close together open
  almost the same cells, so if they are processed one after the other, the
  nodes the first walk loaded are still in the cache for the second.

### Measured: accuracy

![Force error of the tree in two dimensions](figures/tree_accuracy.png)

**Left:** a clump of 300 randomly placed bodies one unit wide, and a test body
at increasing distance. This isolates the error of the expansion. The fitted
slopes are $-2.01$ for the monopole and $-3.15$ with the quadrupole, in line
with $(s/d)^2$ and $(s/d)^3$. (The second is still settling towards $-3$:
between the last two distances it is $-3.01$.)

**Right:** 20,000 bodies spread evenly over a square, all forces compared with
the direct sum, as $\theta$ varies. At $\theta = 0.5$ with quadrupoles, the
setting the galaxy demo uses, the RMS force error is 0.04%.

The slopes on the right are steeper than on the left: 2.45 for the monopole
and 4.24 with the quadrupole, and they are not constant along the curve
(between 2.3 and 2.9, and between 4.1 and 4.5). There is no single exponent
here and no formula for one is offered. One cause can be pinned down, though.
A cell that is evenly filled is nearly symmetric about its centre, and
symmetry kills moments. Every odd moment of a symmetric cell is zero, so the
octupole term that would give $(s/d)^3$ is missing and the error with
quadrupoles starts at $(s/d)^4$. The test suite checks this on a single
distant clump made of a regular lattice instead of random points: the measured
order with quadrupoles is then 4.00, not 3. In three dimensions a cube filled
evenly has no quadrupole either, and for the lattice the monopole alone
already gives order 4.00, with the quadrupole adding nothing.

So in the whole-system measurement the leading error terms of the big, evenly
filled cells largely cancel, and what remains comes from the next term and
from the unevenness of cells with few bodies. The same experiment in three
dimensions shows it more strongly: the monopole slope there is 3.55, well
above the 2 of a single random clump.

![Force error of the tree in three dimensions](figures/tree_accuracy_3d.png)

The practical reading: the one-clump rates of 2 and 3 are what the expansion
guarantees, and a smooth distribution does better than that.

### Measured: cost

![Cost against N](figures/tree_runtime.png)

One force evaluation (build plus walk, $\theta = 0.5$ with quadrupoles) on all
16 hardware threads. The direct sum's fitted slope is 2.02. The tree's is 1.15
in the plane and 1.18 in space, which is what $N \log N$ looks like over this
range.

| Bodies | Direct sum, 2D | Tree, 2D | Tree, 3D |
|---|---|---|---|
| 256,000 | 27.2 s | 0.106 s | 0.40 s |
| 1,024,000 | | 0.55 s | 1.88 s |
| 4,096,000 | | 2.5 s | 8.6 s |

At 256,000 bodies the tree is 257 times faster than the direct sum in the
plane. The two cross between 1000 and 2000 bodies. The octree is three to four
times slower than the quadtree at the same $N$ and $\theta$, because a body in
space has more cells around it to deal with.

![Time and speed-up against threads](figures/tree_threads.png)

**The walk** is parallel: each body's walk only reads the tree, so the loop
over bodies is split across threads with one OpenMP pragma. On one million
bodies it goes from 2.79 s on one thread to 0.44 s on sixteen, a speed-up of
6.3. The machine has 8 physical cores; at 8 threads the speed-up is 6.0, and
the second hardware thread on each core adds almost nothing.

**Tree order** matters as well. Visiting the
bodies in the order they were given (random, here) takes 6.08 s on one thread
against 2.79 s in tree order, and the results agree to the last bit.

**The build** takes 0.08 s on one thread and does not get faster with more:
the best is 0.066 s, a speed-up of 1.3, and beyond four threads it gets
slightly worse. Its loops over the cells of a level are parallel, but each
level passes over the whole array of bodies, so the likely limit is how fast
memory can be read and written, not how fast the cores can compute. That was
not measured directly. A second design
was tried, in which the top few levels are split first and each subtree below
is then built by one thread while its bodies fit in that core's cache. It was
no faster on this machine and was dropped for being more complicated. What
did help was not parallelism: an earlier version inserted bodies one at a
time into single-body leaves and took 0.41 s for the same million bodies.
Sorting by level into 8-body leaves is five times faster on one thread.

At sixteen threads the build is now 15% of a force evaluation.

### Measured: the direct sum on a GPU

The direct sum has no branches and no shared state: every body runs the same
loop over all the others. That is the ideal shape for a graphics card.
[`studies/gpu_study.cpp`](../studies/gpu_study.cpp) runs it through OpenCL
with one GPU thread per body, in single and in double precision.

![Direct sum on the GPU against the CPU](figures/gpu_runtime.png)

| 256,000 bodies | Time | RMS error against the CPU direct sum |
|---|---|---|
| Direct sum, CPU, 16 threads | 28.0 s | (reference) |
| Direct sum, GPU, double precision | 24.1 s | $2 \times 10^{-16}$ |
| Direct sum, GPU, single precision | 0.50 s | $1.8 \times 10^{-5}$ |
| Tree, CPU, 16 threads, $\theta = 0.5$ | 0.10 s | $9 \times 10^{-4}$ |

Three things to read off.

- In single precision the card is 56 times faster than the sixteen CPU
  threads. In double precision it is barely faster at all. This is a consumer
  card, built for single precision.
- Single precision costs accuracy: the error is $2 \times 10^{-5}$, a few
  hundred times the rounding error of one single-precision operation, since
  each force is a sum over all the other bodies. That is still far below the
  tree's error at $\theta = 0.5$.
- For large $N$ the algorithm matters more than the hardware. The GPU direct
  sum is faster than the CPU tree up to about 32,000 bodies. At a million the
  tree takes 0.56 s and the GPU 12.7 s.

The timings include copying the bodies to the card and the result back.

## 3. Fast marching for the Eikonal equation

Code: [`eikonal/fast_marching.hpp`](../include/simbook/eikonal/fast_marching.hpp).

### The equation

A front moves across the plane with speed $c(x, y)$, always perpendicular to
itself. Let $T(x, y)$ be the time at which it reaches each point. Along the
direction of travel, a distance $\mathrm{d}s$ takes time $\mathrm{d}s / c$, and
that direction is the direction of $\nabla T$. So

$$|\nabla T| = \frac{1}{c}.$$

This is the Eikonal equation. It is nonlinear, and its solutions have kinks
wherever fronts coming from different directions meet.

### The update

On a grid with spacings $h_x$, $h_y$, the scheme of Sethian (1996) replaces
each partial derivative with a one-sided difference taken *towards the side
the front came from*. For a cell with unknown $T$, let $a$ be the smaller of
its left and right neighbours' values and $b$ the smaller of its lower and
upper neighbours'. Then

$$\left(\frac{T - a}{h_x}\right)^2 + \left(\frac{T - b}{h_y}\right)^2 = \frac{1}{c^2},$$

a quadratic in $T$, of which we take the larger root. The root is only
meaningful if it is at least $\max(a, b)$. If it is not (or the discriminant
is negative), the front is arriving almost along one axis, the later of the
two neighbours is not really upstream, and the update falls back to the
one-sided value $\min(a + h_x/c,\; b + h_y/c)$.

### Why Dijkstra's ordering works

The value the update produces is never smaller than the neighbour values it
used. So $T$ at a cell depends only on cells with smaller $T$, exactly the
property that makes Dijkstra's algorithm correct on a graph with non-negative
edge weights. Keep tentative values in a min-heap, repeatedly finalise the
smallest, and update its neighbours; each cell is finalised once, for a total
cost of $O(N \log N)$ on $N$ cells.

Plain Dijkstra on the grid graph would have the same cost and the wrong
answer. Its paths can only run along grid lines, so along a diagonal it
returns the Manhattan distance, 41% too long, and refining the grid does not
help. The quadratic update is what lets the front arrive from any direction.

### Second order

The one-sided difference $(T - a)/h$ is first-order accurate. If the cell one
further back is also known, with value $a_2$, three points give a second-order
difference,

$$\frac{\partial T}{\partial x} \approx \frac{3T - 4a + a_2}{2h}
  = \frac{T - a'}{h'}, \qquad a' = \frac{4a - a_2}{3}, \quad h' = \frac{2h}{3}.$$

Written that way it has the same form as before, so the same quadratic is
solved with $a'$ and $h'$ in place of $a$ and $h$. The code does this along
each axis separately, whenever the second cell back is finished and not later
than the first; otherwise it uses the first-order difference for that axis.
This is the higher-accuracy variant described by Sethian (1999).

### Measured

![Error against grid spacing](figures/eikonal_convergence.png)

Three cases on the unit square, each compared with a closed-form answer:

| Case | Slope, first order | Slope, second order |
|---|---|---|
| Constant speed, started from the single source cell | 0.78 | 1.02 |
| Constant speed, cells within 0.1 of the source started exactly | 1.01 | 2.06 |
| Speed $0.5 + 2y$, cells within 0.1 of the source started exactly | 1.01 | 2.07 |

**The source limits everything.** Started from a single cell, neither scheme
reaches its order. The exact solution there is a cone, $T = |x - x_0| / c$,
whose second derivatives blow up at the tip. Differences taken across the
first few cells around it are inaccurate, and that error is then carried
outwards along every ray. For the first-order scheme the slope between
successive grids creeps upwards, from 0.71 on the coarsest pair to 0.83 on the
finest, which is how an error of the form $h \log(1/h)$ would behave. The
second-order scheme is held to first order.

Starting from exact values in a small disc of fixed radius around the source
keeps the differences away from the tip, and both schemes then show their
order cleanly. The third case, where the speed varies and the rays are curved
(circular arcs, with travel time
$T = \tfrac{1}{g} \cosh^{-1}\bigl(1 + g^2 d^2 / (2 c_0 c)\bigr)$ for speed
gradient $g$), behaves the same. At $h = 1/640$ the second-order error is 95
times smaller than the first-order one, for 3% more running time.

**Source cells must be left alone.** The first version of the second-order
code converged at first order even with the exact disc. The error map showed
why: the error was already there at the edge of the disc, where the values
were supposed to be exact. Source cells were being treated as tentative, and
the solver replaced a given value whenever its own update came out lower. With
first-order differences that did not happen in these tests. With second-order
differences across the tip of the cone the update undershoots, and the exact
values were overwritten with worse ones. The solver now keeps the values it is given, and a test checks
that they come back unchanged.

Running time grows with fitted slope 1.09 against the number of cells: 16
million cells take 4.2 s on one core.

### Latitude and longitude

For the tsunami demo the grid is in longitude $\lambda$ and latitude $\varphi$
on a sphere of radius $R$. The gradient there is

$$|\nabla T|^2 = \left(\frac{1}{R \cos\varphi}\,\frac{\partial T}{\partial \lambda}\right)^2
  + \left(\frac{1}{R}\,\frac{\partial T}{\partial \varphi}\right)^2,$$

which is the flat-grid formula with $h_x = R \cos\varphi\,\Delta\lambda$ and
$h_y = R\,\Delta\varphi$. So the only change is that the cell width depends on
the row. The solver takes one $h_x$ per row for this reason. The test suite
checks it against great-circle distances on a sphere, where it converges at
first order like the flat case.

## 4. Walk on spheres for Laplace's equation

Code: [`montecarlo/walk_on_spheres.hpp`](../include/simbook/montecarlo/walk_on_spheres.hpp).

### The problem

Find $u$ inside a region with $\nabla^2 u = 0$ there and $u = g$ on the
boundary. This is the steady temperature in a body whose surface is held at
temperature $g$, or the electric potential in a charge-free space with the
potential fixed on its walls.

### The method

A function with zero Laplacian has the **mean value property**: its value at a
point equals its average over any circle (in space, any sphere) centred on
that point, as long as the circle lies inside the region.

That turns into an algorithm (Muller 1956). To estimate $u(p)$:

1. Find the distance $r$ from $p$ to the boundary. The circle of radius $r$
   around $p$ is the largest that fits.
2. Jump to a uniformly random point on that circle. By the mean value
   property, $u(p)$ is the average of $u$ over where the jump could land.
3. Repeat from the new point. The jumps shrink as the walk nears the boundary.
4. When the walk is within a small distance $\varepsilon$ of the boundary,
   stop and take the value of $g$ there.

The average of the values collected by many independent walks estimates
$u(p)$. There is no grid: the method needs only a function that returns the
distance to the boundary. It gives the answer at one point without solving for
the rest, and every walk is independent of every other, so it parallelises
trivially.

### Two kinds of error

**Statistical.** The estimate is the mean of $n$ independent samples, so its
standard deviation is $\sigma / \sqrt{n}$, where $\sigma$ is the spread of
$g$ over the places where walks end. Halving the error costs four times the
work. This is slow compared with the grid methods above, and it is the price
of having no grid. The function returns its own estimate of this error, from
the sample variance.

**Systematic.** Stopping at distance $\varepsilon$ instead of on the boundary
shifts the answer by an amount proportional to $\varepsilon$. Making
$\varepsilon$ smaller is cheap: the number of jumps grows only like
$\log(1/\varepsilon)$, because each jump covers a fixed fraction of the
remaining distance on average.

### Measured

![Walk on spheres: error and cost](figures/walk_on_spheres.png)

**Left:** root-mean-square error over 400 independent repetitions, for
$u = x^2 - y^2$ in the unit disc and for the potential of an outside point
charge in the unit ball. The fitted slopes are $-0.50$ and $-0.51$. The error
the function reports for itself agrees with the measured one to within 10%
at every size, and in the tests 68.0% of estimates fall within one
reported standard error and 95.4% within two (a normal distribution gives
68.3% and 95.4%).

**Right:** every factor of ten in $\varepsilon$ adds a fixed number of jumps,
3.3 in the disc and 7.5 in the ball. The systematic error was measured with a
boundary function chosen so that it could be read off directly. It is
proportional to $\varepsilon$ over six decades: $0.34\,\varepsilon$ in the
disc and $0.50\,\varepsilon$ in the ball.

Each walk draws its random numbers from its own generator, seeded from the
run's seed and the walk's number, so the set of walks is the same whatever
the number of threads. Their values are added up in fixed blocks and the
blocks in order, so the result is the same to the last bit as well. (An
OpenMP reduction was used at first. It adds the threads' partial sums in the
order they happen to finish, and the last digit changed from run to run; the
repeatability test caught it, though only on some runs.)

## References

- J. Barnes and P. Hut, "A hierarchical O(N log N) force-calculation
  algorithm", *Nature* 324, 446 (1986).
- J. E. Barnes, "Treecode2: the power of pluralism. I. Static tests",
  arXiv:2602.06295 (2026). Section 2.3 states the acceptance rule with the
  offset term (eq. 9) and credits it to his own chapter in *The Formation and
  Evolution of Galaxies*, eds. C. Muñoz-Tuñón and F. Sánchez, Cambridge
  University Press (1994). That chapter was not consulted.
- J. Dubinski, "A parallel tree code", *New Astronomy* 1, 133 (1996),
  arXiv:astro-ph/9603097. States the same rule as its eq. 2.
- E. Hairer, C. Lubich and G. Wanner, "Geometric numerical integration
  illustrated by the Störmer-Verlet method", *Acta Numerica* 12, 399 (2003).
- M. E. Muller, "Some continuous Monte Carlo methods for the Dirichlet
  problem", *Annals of Mathematical Statistics* 27, 569 (1956).
- J. K. Salmon and M. S. Warren, "Skeletons from the treecode closet",
  *Journal of Computational Physics* 111, 136 (1994).
- J. A. Sethian, "A fast marching level set method for monotonically advancing
  fronts", *PNAS* 93, 1591 (1996).
- J. A. Sethian, *Level Set Methods and Fast Marching Methods*, 2nd edition,
  Cambridge University Press (1999). The second-order update.
- G. L. Steele, D. Lea and C. H. Flood, "Fast splittable pseudorandom number
  generators", *OOPSLA* (2014). The SplitMix64 generator.
- J. N. Tsitsiklis, "Efficient algorithms for globally optimal trajectories",
  *IEEE Trans. Automatic Control* 40, 1528 (1995).
- A. Toomre and J. Toomre, "Galactic bridges and tails", *Astrophysical
  Journal* 178, 623 (1972).
- H. Yoshida, "Construction of higher order symplectic integrators",
  *Physics Letters A* 150, 262 (1990).
