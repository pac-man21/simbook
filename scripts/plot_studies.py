#!/usr/bin/env python3
"""Draw the figures in the README and docs from the CSV files the study programs write.

Usage: plot_studies.py RESULTS_DIR FIGURES_DIR

Every figure with a rate of convergence shows the fitted slope in its labels,
measured from the data in the CSV, so the pictures cannot drift away from the
numbers.
"""
import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read(path):
    """Columns of a CSV as lists of floats. Empty cells are dropped."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(r[key]) for r in rows if r[key] != ""] for key in rows[0]}


def slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def integrator_convergence(results, out):
    d = read(results / "integrator_convergence.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for key, name, colour in [("euler", "Euler", ORANGE), ("leapfrog", "leapfrog", BLUE),
                              ("yoshida4", "Yoshida 4", AQUA)]:
        # Fit only where the error is clear of round-off.
        pairs = [(h, e) for h, e in zip(d["h"], d[key]) if e > 1e-11]
        ax.loglog(d["h"], d[key], "o-", color=colour,
                  label=f"{name}: slope {slope(*zip(*pairs)):.2f}")
    ax.set_xlabel("step size h")
    ax.set_ylabel("error in position at t = 3")
    ax.set_title("Kepler orbit, eccentricity 0.5: error against step size")
    ax.legend()
    fig.savefig(out)
    plt.close(fig)


def integrator_energy(results, out):
    d = read(results / "integrator_energy.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    # The error oscillates within every orbit. Plot the largest value reached
    # in each orbit, which is what shows whether it is growing.
    for key, name, colour in [("euler", "Euler", ORANGE), ("leapfrog", "leapfrog", BLUE),
                              ("yoshida4", "Yoshida 4", AQUA)]:
        worst = {}
        for orbit, e in zip(d["orbits"], d[key]):
            index = math.ceil(orbit)
            worst[index] = max(worst.get(index, 0.0), abs(e))
        ax.semilogy(list(worst), list(worst.values()), "o-", color=colour, markersize=3.5, label=name)
    ax.set_xlabel("orbit number")
    ax.set_ylabel("largest relative energy error in the orbit")
    ax.set_title("Kepler orbit, 200 steps per orbit: energy error")
    ax.legend(loc="upper right")
    fig.savefig(out)
    plt.close(fig)


def tree_accuracy(results, out, suffix="", shape="square"):
    far = read(results / f"tree_far_cell{suffix}.csv")
    err = read(results / f"tree_error{suffix}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, d, x in [(axes[0], far, "distance"), (axes[1], err, "theta")]:
        for key, name, colour in [("monopole", "monopole", ORANGE), ("quadrupole", "with quadrupole", BLUE)]:
            ax.loglog(d[x], d[key], "o-", color=colour,
                      label=f"{name}: slope {slope(d[x], d[key]):.2f}")
        ax.legend()
        ax.set_ylabel("relative force error")
    axes[0].set_xlabel("distance to the clump (clump width = 1)")
    axes[0].set_title("One distant clump")
    axes[1].set_xlabel("opening angle theta")
    axes[1].set_xticks([0.0625, 0.125, 0.25, 0.5, 1.0], labels=["0.0625", "0.125", "0.25", "0.5", "1"])
    axes[1].minorticks_off()
    axes[1].set_title(f"20,000 bodies in a {shape}, all forces")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def tree_accuracy_3d(results, out):
    tree_accuracy(results, out, "_3d", "cube")


def tree_runtime(results, out):
    flat, space = read(results / "tree_runtime.csv"), read(results / "tree_runtime_3d.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    # Slopes are fitted from 4000 bodies up; below that the cost of starting
    # the threads shows.
    n_direct = len(flat["direct_seconds"])
    ax.loglog(flat["n"][:n_direct], flat["direct_seconds"], "o-", color=ORANGE,
              label=f"direct sum, 2D: slope {slope(flat['n'][2:n_direct], flat['direct_seconds'][2:]):.2f}")
    ax.loglog(space["n"], space["tree_seconds"], "o-", color=AQUA,
              label=f"tree, 3D: slope {slope(space['n'][2:], space['tree_seconds'][2:]):.2f}")
    ax.loglog(flat["n"], flat["tree_seconds"], "o-", color=BLUE,
              label=f"tree, 2D: slope {slope(flat['n'][2:], flat['tree_seconds'][2:]):.2f}")
    ax.set_xlabel("number of bodies N")
    ax.set_ylabel("seconds per force evaluation")
    ax.set_title("Cost of one force evaluation, all threads")
    ax.legend()
    fig.savefig(out)
    plt.close(fig)


def tree_threads(results, out):
    d = read(results / "tree_threads.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))

    ax = axes[0]
    ax.plot(d["threads"], d["walk_seconds_input_order"], "o-", color=ORANGE, label="walk, bodies in input order")
    ax.plot(d["threads"], d["walk_seconds"], "o-", color=BLUE, label="walk, bodies in tree order")
    ax.plot(d["threads"], d["build_seconds"], "o-", color=AQUA, label="build")
    ax.set_yscale("log")
    ax.set_xlabel("threads")
    ax.set_ylabel("seconds")
    ax.set_title("One million bodies: time")
    ax.set_xticks(range(2, int(max(d["threads"])) + 1, 2))
    ax.set_ylim(top=20)
    ax.legend(loc="upper right")

    ax = axes[1]
    top = max(d["threads"])
    ax.plot([1, top], [1, top], color="#c2c2c2", linewidth=1)
    ax.annotate("ideal", (top * 0.80, top * 0.86), color=MUTED, fontsize=9)
    for key, name, colour in [("walk_seconds", "walk", BLUE), ("build_seconds", "build", AQUA)]:
        speedup = [d[key][0] / t for t in d[key]]
        ax.plot(d["threads"], speedup, "o-", color=colour)
        ax.annotate(f"{name} {speedup[-1]:.1f}x", (d["threads"][-1], speedup[-1]), xytext=(0, 8),
                    textcoords="offset points", ha="right", color=INK)
    ax.set_xlabel("threads")
    ax.set_ylabel("speed-up over 1 thread")
    ax.set_title("Speed-up")
    ax.set_xticks(range(0, int(top) + 1, 2))
    ax.set_xlim(0, top + 1)
    ax.set_ylim(0, top + 1)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def gpu_runtime(results, out):
    d = read(results / "gpu_runtime.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for key, name, colour, style in [
            ("cpu_direct_seconds", "direct sum, CPU (16 threads)", ORANGE, "o-"),
            ("gpu_double_seconds", "direct sum, GPU, double precision", BLUE, "o--"),
            ("gpu_single_seconds", "direct sum, GPU, single precision", BLUE, "o-"),
            ("cpu_tree_seconds", "tree, CPU (16 threads)", AQUA, "o-")]:
        ax.loglog(d["n"][:len(d[key])], d[key], style, color=colour, label=name)
    ax.set_xlabel("number of bodies N")
    ax.set_ylabel("seconds per force evaluation")
    ax.set_title("Direct sum on a GPU against the CPU")
    ax.legend(fontsize=8.5)
    fig.savefig(out)
    plt.close(fig)


def eikonal_convergence(results, out):
    d = read(results / "eikonal_convergence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, order in [(axes[0], 1), (axes[1], 2)]:
        for key, name, colour in [
                ("constant_point_source", "constant speed, one source cell", ORANGE),
                ("constant_exact_start", "constant speed, exact start", BLUE),
                ("linear_exact_start", "speed 0.5 + 2y, exact start", AQUA)]:
            errors = d[f"{key}_order{order}"]
            ax.loglog(d["h"], errors, "o-", color=colour, label=f"{name}: slope {slope(d['h'], errors):.2f}")
        ax.set_xlabel("grid spacing h")
        ax.set_title("First-order scheme" if order == 1 else "Second-order scheme")
        ax.legend(fontsize=8.5, loc="upper left")
    axes[0].set_ylabel("mean error in arrival time")
    axes[0].set_ylim(top=0.5)  # room for the legends above the curves
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def walk_on_spheres(results, out):
    err, eps = read(results / "wos_error.csv"), read(results / "wos_eps.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))

    ax = axes[0]
    for key, name, colour in [("disc", "disc (2D)", ORANGE), ("ball", "ball (3D)", BLUE)]:
        ax.loglog(err["walks"], err[f"{key}_error"], "o-", color=colour,
                  label=f"{name}: slope {slope(err['walks'], err[f'{key}_error']):.2f}")
    ax.set_xlabel("number of walks")
    ax.set_ylabel("root-mean-square error of the estimate")
    ax.set_title("Error against number of walks")
    ax.legend()

    ax = axes[1]
    for key, name, colour in [("disc", "disc (2D)", ORANGE), ("ball", "ball (3D)", BLUE)]:
        ax.semilogx(eps["eps"], eps[f"{key}_jumps"], "o-", color=colour, label=name)
    ax.invert_xaxis()
    ax.set_xlabel("stopping distance eps")
    ax.set_ylabel("jumps per walk")
    ax.set_title("Cost against stopping distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    results, figures = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    figures.mkdir(parents=True, exist_ok=True)
    jobs = [(integrator_convergence, "integrator_convergence.png"),
            (integrator_energy, "integrator_energy.png"),
            (tree_accuracy, "tree_accuracy.png"),
            (tree_accuracy_3d, "tree_accuracy_3d.png"),
            (tree_runtime, "tree_runtime.png"),
            (tree_threads, "tree_threads.png"),
            (eikonal_convergence, "eikonal_convergence.png"),
            (walk_on_spheres, "walk_on_spheres.png")]
    # The GPU study only runs where OpenCL is installed.
    if (results / "gpu_runtime.csv").exists():
        jobs.append((gpu_runtime, "gpu_runtime.png"))
    for draw, name in jobs:
        draw(results, figures / name)
        print(f"wrote {figures / name}")


if __name__ == "__main__":
    main()
