"""Turn the sweep's runs into the table and figure for the paper."""

import json
import sys
from collections import defaultdict

import numpy as np

# Heater energy NASA estimates the whole crewed rover (Lunar Terrain Vehicle) needs for one
# 150-hour polar night, nominal case: https://ntrs.nasa.gov/citations/20240004621
# Its average, 9,700 Wh / 150 h = 65 W, only goes with that 150-hour night, not a 354-hour one.
NIGHT_WATT_HOURS = 9_700
FOR_THE_WHEELS = 0.9  # "over 90%" of it keeps the wheel modules warm, says the same study

# As sweep saves them with each run.
SETTINGS = "images", "warm_up_s", "idle_s", "fake_watts", "batch", "picture", "torch", "l4t"


def finished_run(path):
    """One run's results, or None if it is not there or a power cut left it empty."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def report(folder, allow_simulated=False):
    paths = sorted(folder.glob("*.json"))
    runs = [finished_run(p) for p in paths]
    if None in runs:
        sys.exit("A power cut left a run empty. Repeat the sweep: it only measures what is missing.")
    simulated = [r for r in runs if r["power_source"] == "SIMULATED"]
    _made_alike({p.name: r for p, r in zip(paths, runs) if r not in simulated})  # try-outs differ by design
    if simulated and not allow_simulated:
        print(f"Leaving out {len(simulated)} runs with made-up power (--allow-simulated keeps them)")
        runs = [r for r in runs if r not in simulated]
    if not runs:
        sys.exit(f"No measured runs in {folder}. First: python -m furnace sweep")

    by_mode = defaultdict(list)
    for run in runs:
        by_mode[run["mode"]].append(run)
    rows = sorted((_summary(mode, group) for mode, group in by_mode.items()), key=lambda r: r["watts"])

    print("Mode        runs  idle W  training W  images per Wh       images/s  GPU load  error after")
    for r in rows:
        spread = f"± {r['spread']:,.0f}" if r["runs"] > 1 else ""
        load = f"{r['gpu_load']:.0f}%" if r["gpu_load"] is not None else "?"
        print(
            f"{r['mode']:<11} {r['runs']:<5} {r['idle_watts']:<7.1f} {r['watts']:<11.1f} "
            f"{r['images_per_watt_hour']:<8,.0f} {spread:<10} {r['images_per_second']:<9.0f} "
            f"{load:<9} {r['error_mm']:.1f} mm"
        )
    for mode, group in by_mode.items():
        events = sum(r["throttled"] for r in group)
        if events and not mode.startswith("MAXN"):  # which has no limit, so always runs into the board's
            print(
                f"\nCareful: in {mode} the board slowed itself down {events} times, for drawing too much power."
            )

    best = max(rows, key=lambda r: r["images_per_watt_hour"])
    body = (1 - FOR_THE_WHEELS) * NIGHT_WATT_HOURS
    print(f"""
Scaled up, at the {best["mode"]} efficiency: NASA estimates that its crewed rover needs {NIGHT_WATT_HOURS:,} Wh of heat
in a 150-hour polar night. That much would pay for {_worth(NIGHT_WATT_HOURS, best)}.
But over {FOR_THE_WHEELS:.0%} of it keeps the wheels warm. A computer in the rover's body can replace {body:,.0f} Wh at
most: {_worth(body, best)}.
Both assume that a rover-sized module learns as many images per Wh as the Orin Nano.""")
    figure(rows, by_mode, folder / "images_per_wh", bool(simulated and allow_simulated))
    print(f"\nWrote images_per_wh.pdf/.png to {folder}")


def _made_alike(runs):
    """Stop unless these runs saved the same settings, as only then can they be averaged and compared. A run
    missing one of them may have been made any way: sweep did not always save them all."""
    made = {name: run.get("settings") or {} for name, run in runs.items()}
    saved = made.values()
    keys = dict.fromkeys([*SETTINGS, *(k for s in saved for k in s)])  # others saved must match too
    said = lambda s, k: f"{k} {s[k]}" if k in s else f"{k} not saved"
    first = next(iter(saved), {})
    differ = [k for k in keys if any(k not in s or s[k] != first.get(k) for s in saved)]  # 60 and 60.0 are equal
    if len(made) < 2 or not differ:
        return
    groups = defaultdict(list)
    for name, s in made.items():
        groups[", ".join(said(s, k) for k in differ)].append(name)
    lines = "".join(f"\n  {', '.join(names)}: {text}" for text, names in groups.items())
    sys.exit(
        f"Runs can be averaged or compared only if they saved the same settings, and these did not:{lines}\n"
        "Repeat the sweep with one set of settings for all of them, or move those you do not want to another folder."
    )


def _summary(mode, group):
    mean = lambda key: float(np.mean([r[key] for r in group]))
    loads = [r["gpu_load"] for r in group if r["gpu_load"] is not None]
    return {
        "mode": mode,
        "runs": len(group),
        "spread": float(np.std([r["images_per_watt_hour"] for r in group], ddof=min(1, len(group) - 1))),
        "gpu_load": float(np.mean(loads)) if loads else None,
        "error_mm": float(np.mean([r["curve"][-1]["error_mm"] for r in group])),
    } | {
        k: mean(k) for k in ("watts", "idle_watts", "images_per_watt_hour", "images_per_second", "watt_hours")
    }


def _worth(watt_hours, row):
    """What this much energy buys, in images and in whole runs like the ones measured."""
    millions = row["images_per_watt_hour"] * watt_hours / 1e6
    images = f"{millions:,.0f}" if millions >= 10 else f"{millions:,.1f}"
    return f"{images} million training images, or {watt_hours / row['watt_hours']:,.0f} runs like these"


def figure(rows, by_mode, path, simulated):
    from matplotlib.colors import LinearSegmentedColormap

    from shadow_ruler.plots import BLUE, INK, QUIET, STYLE, WIDTH, plt

    shades = ["#84b9f3", BLUE, "#0f4a96", INK]  # light to dark with rising power
    if len(rows) > len(shades):
        shades = LinearSegmentedColormap.from_list("shades", shades)(np.linspace(0, 1, len(rows)))
    short = lambda row: row["mode"].removesuffix("_SUPER")
    with plt.rc_context(STYLE):
        page, (bars, curves) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
        for i, (row, shade) in enumerate(zip(rows, shades)):
            value = row["images_per_watt_hour"]
            bars.bar(i, value, width=0.5, color=shade)
            if row["runs"] > 1:
                bars.errorbar(i, value, row["spread"], color=INK, linewidth=1.2)
            top = value + (row["spread"] if row["runs"] > 1 else 0)
            bars.annotate(f"{value:,.0f}", (i, top), (0, 3), textcoords="offset points", ha="center")
            for n, run in enumerate(by_mode[row["mode"]]):
                x, y = zip(*[(c["watt_hours"], c["error_mm"]) for c in run["curve"]])
                curves.plot(x, y, color=shade, linewidth=1.2, label=None if n else short(row))
        bars.set_xticks(range(len(rows)), [f"{short(r)}\n({r['watts']:.1f} W)" for r in rows])
        bars.set(title="Images learned per Wh", xlabel="Power mode (measured draw)")
        bars.grid(False, axis="x")
        bars.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        bars.margins(y=0.15)
        curves.set(title="What the energy buys", xlabel="Heater energy used (Wh)")
        curves.set_ylabel("Height error (mm)")
        curves.set_ylim(bottom=0)
        curves.set_xlim(left=0)
        curves.legend(frameon=False)
        if simulated:
            page.text(
                0.5,
                0.5,
                "SIMULATED POWER",
                fontsize=30,
                color=QUIET,
                alpha=0.4,
                ha="center",
                va="center",
                rotation=20,
            )
        for suffix in (".pdf", ".png"):
            page.savefig(path.with_suffix(suffix))
        plt.close(page)
