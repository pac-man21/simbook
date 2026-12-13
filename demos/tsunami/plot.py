#!/usr/bin/env python3
"""Draw the two tsunami figures from the files written by the `tsunami` program.

Usage: plot.py RESULTS_DIR FIGURES_DIR

  tsunami_map.png      arrival time of the first wave across the Indian Ocean
  tsunami_gauges.png   predicted against observed arrival at the tide gauges
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
# One hue, light to dark: later arrival is darker.
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def draw_map(results, out):
    nx, ny, lon0, lat0, cell = open(results / "grid.txt").read().split()
    nx, ny, lon0, lat0, cell = int(nx), int(ny), float(lon0), float(lat0), float(cell)
    hours = np.fromfile(results / "arrival_hours.bin", dtype="<f4").reshape(ny, nx)
    elevation = np.fromfile(results / "elevation_m.bin", dtype="<f4").reshape(ny, nx)

    # The full grid has more points than the figure has pixels; thin it.
    step = max(1, nx // 1200)
    hours, elevation = hours[::step, ::step], elevation[::step, ::step]
    lon = lon0 + cell * step * np.arange(hours.shape[1])
    lat = lat0 + cell * step * np.arange(hours.shape[0])

    fig, ax = plt.subplots(figsize=(9, 7))
    levels = np.arange(0, len(BLUE_RAMP) + 1)
    reached = np.ma.masked_invalid(np.where(np.isfinite(hours), hours, np.nan))
    filled = ax.contourf(lon, lat, reached, levels=levels, cmap=ListedColormap(BLUE_RAMP), extend="max")
    lines = ax.contour(lon, lat, reached, levels=levels[1:], colors="white", linewidths=0.6)
    ax.clabel(lines, levels=levels[2::2], fmt="%d h", fontsize=8, colors="white")
    ax.contourf(lon, lat, elevation, levels=[0, 1e5], colors=["#d9d9d9"])

    # Outline of each fault segment: four corners per segment.
    fault = np.loadtxt(results / "fault.csv", delimiter=",", skiprows=1)
    for k in np.unique(fault[:, 0]):
        corners = fault[fault[:, 0] == k][:, 1:]
        ax.plot(*np.vstack([corners, corners[:1]]).T, color=INK, linewidth=1.2)
    ax.annotate("fault", (93.2, 6.5), xytext=(86.0, 1.0), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.8})

    with open(results / "stations.csv", newline="") as f:
        gauges = list(csv.DictReader(f))
    ax.scatter([float(g["lon"]) for g in gauges], [float(g["lat"]) for g in gauges], s=26,
               color=ORANGE, edgecolor="white", linewidth=1, zorder=3, label="tide gauge")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none")

    ax.set_xlim(25, 125)
    ax.set_ylim(-50, 30)
    ax.set_aspect("equal")
    ax.set_xlabel("longitude (degrees east)")
    ax.set_ylabel("latitude (degrees north)")
    ax.set_title("Computed arrival of the first wave, 26 December 2004")
    bar = fig.colorbar(filled, ax=ax, shrink=0.75, pad=0.02, ticks=levels[::2])
    bar.set_label("hours after the earthquake")
    bar.outline.set_visible(False)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def draw_gauges(results, out):
    with open(results / "stations.csv", newline="") as f:
        gauges = list(csv.DictReader(f))
    observed = np.array([float(g["observed_minutes"]) for g in gauges]) / 60
    point = np.array([float(g["point_minutes"]) for g in gauges]) / 60
    timed = np.array([float(g["timed_minutes"]) for g in gauges]) / 60
    uncertain = np.array([g["uncertain"] == "1" for g in gauges])

    fig, ax = plt.subplots(figsize=(6, 5.6))
    ax.plot([0, 14], [0, 14], color="#c2c2c2", linewidth=1, zorder=1)
    ax.annotate("predicted = observed", (11.2, 11.5), rotation=45, color=MUTED, fontsize=8,
                ha="center", va="bottom", rotation_mode="anchor")
    ax.scatter(observed[~uncertain], point[~uncertain], s=30, color=ORANGE, edgecolor="white",
               linewidth=1, zorder=2, label="source: epicentre only")
    ax.scatter(observed[~uncertain], timed[~uncertain], s=30, color=BLUE, edgecolor="white",
               linewidth=1, zorder=3, label="source: five fault segments")
    # Gauges whose arrival the database marks as uncertain: drawn hollow, named.
    ax.scatter(observed[uncertain], timed[uncertain], s=30, facecolor="white", edgecolor=BLUE,
               linewidth=1.2, zorder=3, label="arrival marked uncertain")
    for k in np.flatnonzero(uncertain):
        ax.annotate(gauges[k]["name"].split(",")[0], (observed[k], timed[k]), xytext=(8, -4),
                    textcoords="offset points", fontsize=8, color=INK)

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14)
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("observed arrival (hours after the earthquake)")
    ax.set_ylabel("predicted arrival (hours)")
    ax.set_title(f"Predicted against observed arrival at {len(gauges)} tide gauges")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    results, figures = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    figures.mkdir(parents=True, exist_ok=True)
    draw_map(results, figures / "tsunami_map.png")
    draw_gauges(results, figures / "tsunami_gauges.png")


if __name__ == "__main__":
    main()
