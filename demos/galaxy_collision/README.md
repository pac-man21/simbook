# Galaxy collision

Two disc galaxies, 20,000 stars each, swing past each other on a parabolic
orbit. Every star pulls on every other star. Forces come from the
[Barnes-Hut tree](../../docs/methods.md#2-gravity-with-a-barnes-hut-tree) and
time stepping is [leapfrog](../../docs/methods.md#1-time-stepping).

![The encounter](../../docs/figures/galaxy_collision.gif)

## What to look for

The two discs are identical except for the direction they spin.

- The **blue** disc spins the same way the galaxies orbit each other
  (prograde).
- The **orange** disc spins the opposite way (retrograde).

After the closest pass, the blue disc throws a long tail of stars outwards and
a bridge towards its neighbour. The orange disc is shaken but stays compact.

![Six moments of the encounter](../../docs/figures/galaxy_collision.png)

This asymmetry is the main result of Toomre & Toomre's 1972 paper "Galactic
bridges and tails", which explained the long filaments seen on real pairs of
galaxies such as the Antennae. The reason is a resonance. A star on the near
side of a prograde disc moves along with the passing galaxy, so it feels a
steady pull in one direction for a long time. A star in a retrograde disc
sweeps past the perturber quickly and the pull averages out.

Their model used massless test stars around two point masses. Here the stars
have mass and attract each other, which is also why spiral arms appear in both
discs before the galaxies are anywhere near each other: a cold, self-gravitating
disc does that on its own.

## Running it

```sh
./build/galaxy_collision results/galaxy            # about a minute and a half on 8 cores
.venv/bin/python demos/galaxy_collision/render.py results/galaxy docs/figures
```

Optional arguments: stars per galaxy (default 20000) and end time (default 16).

## Setup

Units are $G = 1$, with each galaxy having total mass 1 and disc radius 1.

| | |
|---|---|
| Core | one body holding 92% of the galaxy's mass |
| Disc | 20,000 equal stars between radius 0.15 and 1, surface density falling like 1/r |
| Orbit | parabola with closest approach 2.0, reached at about t = 8 |
| Softening length | 0.03 |
| Opening angle | 0.5, with quadrupole terms |
| Time step | 0.004, about 1/100 of the shortest orbital period in the disc |
| Steps | 4000 |

Each star starts on a circular orbit. The speed for that is not taken from a
formula. The program computes the actual pull on every star from the rest of
its own galaxy and sets $v = \sqrt{r \cdot a_{\text{inward}}}$, so the disc
starts in balance whatever its mass distribution.

## How much to trust it

The exact equations conserve energy and momentum, so their drift during the
run is a direct measure of numerical error. For the run shown:

- **Energy** changed by 0.02% from start to finish.
- **Momentum** drifted by about $4 \times 10^{-5}$, in units where the total
  mass is 2 and the galaxies move at speeds of order 1.

Momentum is not conserved exactly, because the tree's approximate force of A
on B is not exactly the opposite of B on A.

What this demo is not: a model of real galaxies. There is no dark matter halo,
no gas, and the discs are flat and two-dimensional. It shows that the tree and
the integrator can carry a 40,000-body system through a violent event while
keeping its conserved quantities, and that the well-known qualitative result
comes out.
