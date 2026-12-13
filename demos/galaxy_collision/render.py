#!/usr/bin/env python3
"""Turn the snapshots written by `galaxy_collision` into pictures.

Usage: render.py RESULTS_DIR FIGURES_DIR

  galaxy_collision.png   six moments of the encounter side by side
  galaxy_collision.gif   the whole run as an animation
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

BACKGROUND = "#0b0b0b"
PROGRADE, RETROGRADE = "#6aabf1", "#f47230"  # galaxy A, galaxy B
HALF_WIDTH = 6.0                             # the view is this far either side of the centre


def load(results):
    bodies, per_galaxy, frames, frame_dt = open(results / "run.txt").read().split()
    return int(bodies), int(per_galaxy), int(frames), float(frame_dt)


def frame(results, index, bodies):
    return np.fromfile(results / f"frame_{index:04d}.bin", dtype="<f4").reshape(bodies, 2)


def draw(ax, xy, per_galaxy, size):
    ax.set_facecolor(BACKGROUND)
    # Centre the view on the midpoint of the two cores (bodies 0 and per_galaxy).
    mid = 0.5 * (xy[0] + xy[per_galaxy])
    a, b = xy[:per_galaxy] - mid, xy[per_galaxy:] - mid
    ax.scatter(b[:, 0], b[:, 1], s=size, color=RETROGRADE, alpha=0.5, linewidths=0)
    ax.scatter(a[:, 0], a[:, 1], s=size, color=PROGRADE, alpha=0.5, linewidths=0)
    ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
    ax.set_ylim(-HALF_WIDTH, HALF_WIDTH)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def stills(results, out):
    bodies, per_galaxy, frames, frame_dt = load(results)
    picks = np.linspace(0, frames - 1, 6).round().astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), facecolor=BACKGROUND)
    for ax, index in zip(axes.flat, picks):
        draw(ax, frame(results, index, bodies), per_galaxy, size=0.6)
        ax.text(0.04, 0.94, f"t = {index * frame_dt:.1f}", transform=ax.transAxes, color="#efefef",
                fontsize=10, va="top")
    axes[0, 0].text(0.04, 0.06, "blue: prograde disc\norange: retrograde disc",
                    transform=axes[0, 0].transAxes, color="#efefef", fontsize=9, va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(out, dpi=160, facecolor=BACKGROUND)
    plt.close(fig)
    print(f"wrote {out}")


def animation(results, out):
    bodies, per_galaxy, frames, frame_dt = load(results)
    fig, ax = plt.subplots(figsize=(4.8, 4.8), facecolor=BACKGROUND)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def update(index):
        ax.clear()
        draw(ax, frame(results, index, bodies), per_galaxy, size=0.5)
        ax.text(0.04, 0.95, f"t = {index * frame_dt:.1f}", transform=ax.transAxes, color="#efefef",
                fontsize=10, va="top")

    # Every second snapshot keeps the file a reasonable size for a README.
    FuncAnimation(fig, update, frames=range(0, frames, 2)).save(out, writer=PillowWriter(fps=20), dpi=80)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    results, figures = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    figures.mkdir(parents=True, exist_ok=True)
    stills(results, figures / "galaxy_collision.png")
    animation(results, figures / "galaxy_collision.gif")


if __name__ == "__main__":
    main()
