"""Command line for the Shadow Ruler simulation. See README.md, or run with --help."""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import plots
from .measure import compare_with_formula, measure_file
from .scene import Camera, Scene

# Slope and roughness are varied one at a time around flat ground with 10 mm bumps, NASA's target
# for a graded site (which also allows a slope of up to 1 degree). Every render is made once at
# full width and shrunk later, so camera resolution costs no extra renders.
BASE = {"slope_deg": 0.0, "roughness_mm": 10.0}
CAMERA = 2048  # pixels across, where slope and roughness are compared
FULL = dict(suns=[1.5, 2.0], slopes=[-0.5, 0.0, 0.5, 1.0, 2.0], bumps=[0.0, 2.0, 5.0, 10.0, 20.0])
PRESETS = {
    # Does it run? 9 renders.
    "quick": dict(suns=[2.0], slopes=[0.0, 1.0], bumps=[0.0, 10.0], grounds=3, width=1024, samples=16),
    # Every condition, coarse enough for a computer without a GPU. 144 renders.
    "cpu": FULL | dict(grounds=8, width=2048, samples=16),
    # The numbers for the paper. 720 renders. Stop it any time: what is finished can be measured.
    "paper": FULL | dict(grounds=40, width=4096, samples=64),
}


def scenes(suns, slopes, bumps, grounds, **_):
    pairs = [(s, BASE["roughness_mm"]) for s in slopes]
    pairs += [(BASE["slope_deg"], b) for b in bumps if b != BASE["roughness_mm"]]
    for n in range(grounds):
        for i, sun in enumerate(suns):
            seed = n + i * grounds  # new ground for each Sun: the same one twice would tell little more
            # Up to 10% off the target height, which is what the robot needs to notice.
            height = round(1 + np.random.default_rng(seed).uniform(-0.1, 0.1), 4)
            for slope, bump in pairs:
                yield Scene(sun, slope, height, roughness_mm=bump, seed=seed)


def check(args):
    """Smooth ground has a known answer, so any gap is this computer's rendering error."""
    smooth = dict(roughness_mm=0.0, albedo_spread=0.0)
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = {args.out / f"{s.name}.npz": s for s in (Scene(2.0, 0.0, **smooth), Scene(1.5, 1.0, **smooth))}
    render_scenes(wanted, 1024, 64, args)
    passed = True
    for path in wanted:
        scene, gap, error = compare_with_formula(path)
        good = gap < 0.01 and abs(error) < 1
        passed &= good
        print(
            f"Sun {scene.sun_elevation:g} deg, slope {scene.slope:g} deg: light within {gap:.4f} "
            f"of the formula, height off by {error:+.2f} mm  {'ok' if good else 'NOT OK'}"
        )
    if not passed:
        sys.exit(
            "Do not use renders from this setup. Try --device CUDA; if that passes, add it to render and "
            "picture too. If not, try another Blender version."
        )


def render(args):
    preset = PRESETS[args.preset]
    out = args.out / "renders"
    out.mkdir(parents=True, exist_ok=True)
    wanted = {out / f"{s.name}.npz": s for s in scenes(**preset)}
    todo = {path: s for path, s in wanted.items() if not _done(path, s, preset, args.device)}
    print(f"{len(wanted)} scenes, {len(wanted) - len(todo)} already rendered")
    if todo:
        render_scenes(todo, preset["width"], preset["samples"], args)
    print(f"Next: python -m shadow_ruler measure {args.preset}")


def render_scenes(scenes, width, samples, args):
    jobs = [{"scene": asdict(s), "out": str(path.resolve())} for path, s in scenes.items()]
    job = {"device": args.device, "width": width, "samples": samples, "scenes": jobs}
    run_blender("blender_render.py", job, args)


def picture(args):
    """The scene as people would see it, plus a copy with labels for the Visual Aid Page."""
    args.out.mkdir(parents=True, exist_ok=True)
    scene = Scene()
    view = Camera((-12, -18, 6), (16, 0, 0), width=2100, height=1180, field_of_view=58)
    plain = args.out / "scene.png"
    job = {"device": args.device, "samples": 64, "out": str(plain.resolve())}
    job |= {"scene": asdict(scene), "view": asdict(view)}
    run_blender("blender_picture.py", job, args)
    plots.label_picture(plain, scene, view, args.out / "scene_labelled.jpg")
    print(f"Wrote scene.png and scene_labelled.jpg to {args.out}")


def _done(path, scene, preset, device):
    """True if this exact scene is already on disk, made the same way, so a sweep can be resumed."""
    try:
        with np.load(path) as saved:
            about = json.loads(str(saved["about"]))
            saved["light"]  # fails if the picture is damaged
    except Exception:  # or not there, or left empty by a power cut
        return False
    layout = scene.layout(preset["width"])
    wanted = {"scene": asdict(scene), "layout": layout, "samples": preset["samples"], "device": device}
    return all(about.get(k) == v for k, v in wanted.items())


def run_blender(script, job, args):
    folder = args.out.resolve()
    todo, log = folder / "job.json", folder / "blender.log"
    todo.write_text(json.dumps(job))
    command = [*blender_command(args.blender, Path(__file__).with_name(script)), "--", str(todo)]
    tail = []
    with (
        log.open("w", encoding="utf-8") as f,  # as Blender writes, also on Windows
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace"
        ) as blender,
    ):
        for line in blender.stdout:
            f.write(line)
            tail = [*tail[-14:], line]
            if re.match(r"\[\d+/|Rendering on", line):
                print(line, end="", flush=True)
    if blender.returncode:
        sys.exit(f"Blender stopped with an error (full log: {log})\n" + "".join(tail))


def blender_command(given, script):
    """How to start our script: the Blender app if there is one, else the bpy Python module."""
    found = given or os.environ.get("BLENDER") or shutil.which("blender") or _installed_blender()
    if found:
        options = ["--background", "--factory-startup", "--python-exit-code", "1", "--python"]
        return [str(found), *options, str(script)]
    if importlib.util.find_spec("bpy"):
        return [sys.executable, str(script)]
    sys.exit("Blender not found. Install it from blender.org, or pass --blender <path to blender>.")


def _installed_blender():
    """Newest Blender in the places its installers use on Windows and macOS."""
    windows = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    number = lambda p: [int(n) for n in re.findall(r"\d+", p.parent.name)]
    installed = sorted(windows.glob("Blender */blender.exe"), key=number)
    mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return installed[-1] if installed else mac if mac.exists() else None


def measure(args):
    files = sorted((args.out / "renders").glob("*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        sys.exit(f"No renders in {args.out}. First: python -m shadow_ruler render {args.preset}")
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        try:
            results = list(pool.map(measure_file, files))
        except ValueError as problem:
            sys.exit(str(problem))
    rows = [row for found, _ in results for row in found]
    versions = ", ".join(sorted({blender for _, blender in results}))
    camera = min(CAMERA, max(r["camera_px"] for r in rows))
    table = plots.summarise(rows)
    plots.write_csv(args.out / "heights.csv", rows)
    plots.write_csv(args.out / "summary.csv", table)
    plots.error_figure(rows, BASE | {"camera_px": camera}, args.out / "height_error")

    print(f"{len(files)} renders (Blender {versions}). RMS height error")
    print(f"for a 1 m wall seen by a {camera:,} pixel wide camera, with its 90% range:\n")
    print("Sun   Slope  Bumps  Renders  With panel              Assuming flat ground")
    conditions = {}
    for t in table:
        if t["camera_px"] == camera:
            key = t["sun_deg"], t["slope_deg"], t["roughness_mm"]
            conditions.setdefault(key, {})[t["method"]] = t
    for (sun, slope, bumps), t in sorted(conditions.items()):
        panel, flat = t["panel"], t["flat"]
        spread = f"({panel['rms_low']:.1f} to {panel['rms_high']:.1f})"
        print(
            f"{sun:<5g} {slope:<+6g} {bumps:<6g} {panel['renders']:<8} {panel['rms_mm']:5.1f} mm "
            f"{spread:<15}{flat['rms_mm']:8.1f} mm"
            + (f"   {panel['failed']} not resolved" if panel["failed"] else "")
        )
    print(f"\nWrote heights.csv, summary.csv and height_error.pdf/.png to {args.out}")


def main():
    parser = argparse.ArgumentParser(prog="python -m shadow_ruler", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for function, about in (
        (check, "test this computer's Blender against the formula"),
        (render, "make the simulated shadows in Blender"),
        (measure, "read wall heights from the renders and plot the error"),
        (picture, "render the labelled scene picture for the visuals page"),
    ):
        command = commands.add_parser(function.__name__, help=about)
        command.set_defaults(function=function)
        if function in (render, measure):
            command.add_argument("preset", choices=PRESETS)
        if function is not measure:
            command.add_argument("--device", default="OPTIX", help="OPTIX, CUDA, HIP, METAL or CPU")
            command.add_argument("--blender", help="path to Blender, if it is not found by itself")
        command.add_argument("--out", type=Path, help="default: a folder in runs/")
    args = parser.parse_args()
    args.out = args.out or Path("runs") / f"shadow-{getattr(args, 'preset', args.command)}"
    args.function(args)


if __name__ == "__main__":
    main()
