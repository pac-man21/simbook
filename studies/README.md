# Studies

Programs that measure the library and write CSV files. Every number and plot
in the main README and in `docs/methods.md` comes from these.

| Program | What it measures |
|---|---|
| `integrator_study` | Error against step size, and energy error over many orbits, for Euler, leapfrog and Yoshida on a Kepler orbit |
| `tree_study` | Accuracy of the Barnes-Hut force against the direct sum, and running time against N, in 2D and 3D; build and walk time against thread count |
| `eikonal_study` | Error of fast marching against grid spacing, first and second order; running time against grid size |
| `montecarlo_study` | Walk on spheres: error against number of walks; jumps and systematic error against the stopping distance |
| `gpu_study` | The direct sum on a GPU in single and double precision, against the direct sum and the tree on the CPU. Built only if OpenCL is installed |

To regenerate everything:

```sh
./build/integrator_study results
./build/tree_study results          # about eight minutes; goes up to 4 million bodies
./build/eikonal_study results
./build/montecarlo_study results
./build/gpu_study results           # about four minutes; needs a GPU
.venv/bin/python scripts/plot_studies.py results docs/figures
```

The accuracy numbers are the same on any machine. The timings are not, and
they are only meaningful if nothing else is running. The ones in the README
were taken on a laptop with an 8-core Intel i7-11800H (16 hardware threads)
and an NVIDIA RTX 3050 Ti, with GCC 15 at `-O3`. Each is the fastest of at
least three runs; runs shorter than a quarter of a second are repeated more
often, because one interruption can double a millisecond.

These are separate from the tests in `tests/`. The tests check that the code
is right and finish in seconds; the studies take measurements and can run for
minutes.
