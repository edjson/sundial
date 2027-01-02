"""The height-error figure for the paper, and the table behind it."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .optics import ramp
from .scene import PANEL_ACROSS

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# 7 inches is the most that fits between 0.75 inch margins on letter paper. Placed at full size,
# every word in the figure is then 11 pt, the smallest the challenge allows.
WIDTH = 7.0
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 11,
    "axes.labelcolor": QUIET,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": QUIET,
    "ytick.color": QUIET,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "text.color": INK,
    "lines.linewidth": 1.6,
    "lines.markersize": 6,
    "savefig.dpi": 300,
}


def rms_with_range(rows):
    """RMS error in mm, and the range that holds its true value about 9 times out of 10."""
    squares = np.square([row["error_mm"] for row in rows])
    mean_square, count = squares.mean(), len(squares)
    if count < 2:
        return np.sqrt(mean_square), np.nan, np.nan
    unsure = squares.std(ddof=1) / np.sqrt(count) / mean_square  # as a fraction
    student_t = np.quantile(np.random.default_rng(0).standard_t(count - 1, 100_000), 0.95)
    # Worked out for the logarithm, because an RMS can be off by more upwards than downwards.
    return tuple(np.sqrt(mean_square * np.exp(student_t * unsure * np.array([0, -1, 1]))))


def summarise(rows):
    """One line per condition, camera resolution and method."""
    groups = defaultdict(list)
    keys = ("sun_deg", "slope_deg", "roughness_mm", "albedo_spread", "camera_px", "method")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    table = []
    for key, same in sorted(groups.items()):
        good = [r for r in same if np.isfinite(r["error_mm"])]
        line = dict(zip(keys, key)) | {"renders": len(same), "failed": len(same) - len(good)}
        rms, low, high = rms_with_range(good) if good else (np.nan,) * 3
        bias = np.mean([r["error_mm"] for r in good]) if good else np.nan
        table.append(line | {"rms_mm": rms, "rms_low": low, "rms_high": high, "bias_mm": bias})
    return table


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def error_figure(rows, base, path):
    """Error against camera resolution, ground slope and ground roughness, on one shared scale."""
    panels = [
        ("camera_px", "Camera pixels across", "Resolution"),
        ("slope_deg", "Ground slope (degrees)", "Slope"),
        ("roughness_mm", "Ground bumps (mm RMS)", "Roughness"),
    ]
    methods = [("flat", ORANGE, "s", -0.12), ("panel", BLUE, "o", 0.12)]  # last: sideways nudge
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), sharey=True, layout="constrained")
        for axis, (key, label, title) in zip(axes, panels):
            alone = [r for r in rows if _varies_alone(r, key, base)]
            values = sorted({r[key] for r in alone})
            for method, colour, mark, nudge in methods:
                stats = []
                for i, value in enumerate(values):
                    same = [r for r in alone if r["method"] == method and r[key] == value]
                    good = [r for r in same if np.isfinite(r["error_mm"])]
                    # With half of them lost, one whole Sun height can be missing: no dot, or it would mislead.
                    if len(good) > len(same) / 2:
                        stats.append((i + nudge, *rms_with_range(good)))
                    if method == "panel" and len(good) < len(same):  # say so: the dot leaves them out
                        lost = f"{1 - len(good) / len(same):.0%}\nfail"
                        where = dict(transform=axis.get_xaxis_transform(), ha="center", va="top")
                        axis.text(i, 0.98, lost, color=QUIET, linespacing=1, **where)
                if stats:
                    x, rms, low, high = np.transpose(stats)
                    ranged = np.isfinite(low)  # one reading has no range
                    axis.plot(x, rms, color=colour, marker=mark, label=method)
                    # On top and dark, because with many readings a range is shorter than its dot.
                    axis.vlines(x[ranged], low[ranged], high[ranged], color=INK, linewidth=1.2, zorder=3)
            # Evenly spaced settings: the axis names what was tested, not a scale.
            axis.set_xticks(range(len(values)), [f"{v / 1024:g}k" if v >= 1024 else f"{v:g}" for v in values])
            axis.set(title=title, xlabel=label, yscale="log", xlim=(-0.5, len(values) - 0.5))
            axis.grid(False, axis="x")
            axis.minorticks_off()
        axes[0].set_ylabel("Height error, 1 m wall (mm)")
        axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        names = {"flat": "Assuming flat ground", "panel": "With reference panel"}
        handles, labels = axes[1].get_legend_handles_labels()
        figure.legend(handles, [names[n] for n in labels], loc="outside upper left", ncols=2, frameon=False)
        for suffix in (".pdf", ".png"):
            figure.savefig(path.with_suffix(suffix))
        plt.close(figure)


def _varies_alone(row, key, base):
    return all(row[k] == v for k, v in base.items() if k != key)


def label_picture(path, scene, view, out):
    """Name the parts of the rendered scene. The camera's own geometry says where they are."""
    start, end = ramp(scene.wall_height, scene.sun_elevation)
    wall = (0, 0, scene.wall_height)
    panel = (0, PANEL_ACROSS, scene.panel_height)
    blurry_end = ((start + end) / 2, PANEL_ACROSS / 2, 0)
    labels = [  # text, the point it names, and where the text goes (fraction of the width)
        ("Wall\nheight to check", wall, 0.11),
        ("Reference panel\nheight known", panel, 0.33),
        (f"Shadow's blurry end\n{end - start:.0f} m long", blurry_end, 0.61),
        ("Rover camera\nreads the blur", scene.camera(1024).position, 0.87),
    ]
    with plt.rc_context(STYLE):
        size = WIDTH, WIDTH * view.height / view.width
        figure = plt.figure(figsize=size)
        axis = figure.add_axes((0, 0, 1, 1))
        axis.imshow(plt.imread(path), extent=(0, view.width, view.height, 0))
        axis.axis("off")
        line = dict(arrowstyle="-", color="white", linewidth=1, shrinkA=2, shrinkB=3)
        for text, point, x in labels:
            axis.annotate(
                text,
                xy=view.pixel(point),
                xytext=(x * view.width, 0.13 * view.height),
                color="white",
                ha="center",
                va="bottom",
                linespacing=1.15,
                arrowprops=line,
            )
        # Sunlight travels along the shadows, so draw its arrow that way too.
        tail, tip = (view.pixel(p) for p in ((-3, -8, 0), (3, -8, 0)))
        axis.annotate("", xy=tip, xytext=tail, arrowprops=dict(arrowstyle="-|>", color="white", linewidth=2))
        axis.annotate(
            f"Sunlight, {scene.sun_elevation:g}\N{DEGREE SIGN} above the horizon",
            xy=tip,
            xytext=(8, -4),
            textcoords="offset points",
            color="white",
            va="center",
        )
        figure.savefig(out)
        plt.close(figure)
