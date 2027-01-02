"""Command line for the Night-Shift Furnace. See README.md, or run with --help."""

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import modes
from .power import FakeMeter, Tegrastats
from .report import finished_run

IMAGES, HELD_OUT = 4608, 512  # images per day, of which this many are only used for checking


def check(args):
    """Is this Jetson ready? One line per thing that has to work."""
    ready = True

    def report(name, good, text):
        nonlocal ready
        ready &= bool(good)
        print(f"{'ok ' if good else 'NO '} {name:<12} {text}", flush=True)

    board = _read("/proc/device-tree/model") or platform.platform()
    report("Board", "Jetson" in board, f"{board}, {_read('/etc/nv_tegra_release')[:30]}")
    report("Power modes", *_look_at_modes())
    try:
        with Tegrastats() as meter:
            time.sleep(1)
            report("Power meter", True, f"{meter.readings[-1][1]:.1f} W now ({meter.source})")
    except SystemExit as problem:
        report("Power meter", False, problem)
    try:
        report("PyTorch", *_try_training())
    except Exception as problem:  # without CUDA's libraries, the import itself ends in a ValueError
        reason = (str(problem).strip() or repr(problem)).splitlines()[0]
        report("PyTorch", False, f"{reason}. See 'Install PyTorch' in README.md")
    sys.exit(None if ready else "\nFix the lines marked NO first.")


def _look_at_modes():
    offered = modes.available()
    if not offered:
        return False, f"none found in {modes.CONFIG}"
    now = modes.current()
    text = f"{', '.join(offered)}; " + (f"now in {now}" if now else "the board will not say which mode it is in")
    if "25W" not in offered:
        text += ". No 25W: this board was flashed without the Super configuration"
    elif "7W" not in offered:
        text += ". No 7W: only JetPack 6.2 and 6.2.1 offer it next to 25W"
    if wrong := modes.wrong_clocks():
        return False, f"{text}. But {'; '.join(wrong)}. {modes.IN_NAME_ONLY}"
    return bool(now), text


def _try_training():
    """A wrong PyTorch build can claim to see the GPU, then fail its first real work or get it wrong."""
    import torch

    from . import images, train

    if not torch.cuda.is_available():
        build = f"built for CUDA {torch.version.cuda}" if torch.version.cuda else "a CPU-only build"
        raise RuntimeError(f"{torch.__version__} cannot use this GPU: it is {build}")
    return train.try_out(images.SIZE)


def sweep(args):
    """Repeat the same training at every power mode and save what each run cost and learned."""
    import torch

    from . import images, train

    if args.fake_watts:
        order = ["simulated"]
    else:
        _need_gpu()
        offered = modes.available()
        wanted = args.modes or offered
        for name in (m for m in wanted if m not in offered):
            print(f"Skipping {name}: this board only offers {', '.join(offered) or 'no modes'}")
        now = modes.current()  # starting with this one saves a reboot
        order = sorted((m for m in wanted if m in offered), key=lambda m: m != now)
        if not order:
            sys.exit("No power mode to measure. To see what is wrong: python -m furnace check")

    # Every mode once, then round again: a room that slowly warms up then affects all modes alike.
    rounds = range(1, args.repeats + 1)
    runs = [(name, args.out / f"{name}-{i}.json") for i in rounds for name in order]
    # Runs can only be averaged if made with all of these alike. A run made otherwise is measured again.
    settings = {
        "images": args.images,
        "warm_up_s": args.warm_up,
        "idle_s": args.idle,
        "fake_watts": args.fake_watts,
        "batch": train.BATCH,
        "picture": images.SIZE,
        "torch": str(torch.__version__),
        "l4t": _read("/etc/nv_tegra_release").split(", GCID")[0].lstrip("# "),  # what JetPack installed
    }
    todo = [(name, path) for name, path in runs if not _done(path, settings)]
    if not args.fake_watts and any(name != now for name, _ in todo):
        modes.ask_password_once()
    reboots = {}
    try:
        for name, path in todo:
            if name in reboots:
                continue
            if not args.fake_watts:
                try:
                    modes.switch(name)
                except modes.NeedsReboot as how:
                    reboots[name] = how
                    continue
            print(f"\n{path.stem}: training on {args.images:,} images", flush=True)
            _measured_run(name, path, args, settings)
    finally:
        if not args.fake_watts:
            modes.restore(now)

    if reboots:
        print(
            "\nStill to do. The board has to reboot to enter these modes. For each one, run the"
            "\ncommand, answer YES, stop the desktop again (sudo init 3), then repeat this sweep;"
            "\nfinished runs are kept."
        )
        print("\n".join(f"  {name}: {how}" for name, how in reboots.items()))
    else:
        print(f"\nAll runs done. Next: python -m furnace report --out {args.out}")


def _done(path, settings):
    """True if this run is on disk, made the same way, so a sweep can be resumed. Says so if made otherwise."""
    saved = finished_run(path)
    if saved is None:  # not there, or left empty by a power cut
        return False
    made = saved.get("settings", {})
    changed = [f"{k} {made.get(k)} instead of {v}" for k, v in settings.items() if made.get(k) != v]
    if changed:
        print(f"Measuring {path.stem} again: it was made with {', '.join(changed)}")
    return not changed


def _measured_run(name, path, args, settings):
    from . import images, train

    pictures, labels = train.to_device(*images.load_or_make(args.out / "images", IMAGES, seed=0))
    net = train.new_model()  # same start and same images every time, so only the power differs
    throttled = modes.throttle_count()
    with FakeMeter(args.fake_watts) if args.fake_watts else Tegrastats() as meter:
        began = train.now()
        time.sleep(args.idle)
        ended = time.monotonic()
        idle = 3600 * meter.watt_hours(began, ended) / (ended - began)
        result = train.train(
            net,
            (pictures[:-HELD_OUT], labels[:-HELD_OUT]),
            (pictures[-HELD_OUT:], labels[-HELD_OUT:]),
            meter,
            goal=args.images,
            warm_up=args.warm_up,
        )
    first, last = result["stretches"][0][0], result["stretches"][-1][1]
    during = [r for r in meter.readings if first <= r[0] <= last]
    loads, heat = [r[2] for r in during if r[2] is not None], [r[3] for r in during if r[3]]
    result |= {
        "mode": name,
        "power_source": meter.source,
        "idle_watts": idle,
        "gpu_load": float(np.mean(loads)) if loads else None,
        "hottest_celsius": max(heat, default=None),
        "throttled": modes.throttle_count() - throttled,
        "started": time.strftime("%Y-%m-%d %H:%M"),
        "system": _system(),
        "settings": settings,
    }
    with path.with_suffix(".power.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seconds", "watts", "gpu_load_percent", "hottest_celsius"])
        out.writerows((f"{t - first:.2f}", *rest) for t, *rest in meter.readings)
    path.write_text(json.dumps(result, indent=1))
    print(f"  {result['watts']:.1f} W, {result['images_per_watt_hour']:,.0f} images per Wh")


def night(args):
    """One lunar night: retrain on the day's images, then deploy only if the new model is better."""
    import torch

    from . import gate, images, train

    if not args.fake_watts:
        _need_gpu()
    args.out.mkdir(parents=True, exist_ok=True)
    pictures, labels = train.to_device(*images.load_or_make(args.out / "images", IMAGES, args.day))
    held_out = pictures[-HELD_OUT:], labels[-HELD_OUT:]
    deployed = args.out / "deployed.pt"
    net = train.new_model()
    if deployed.exists():
        net.load_state_dict(torch.load(deployed, map_location=train.device(), weights_only=True))
        old = train.errors(net, *held_out)
    else:
        print("No model deployed yet: tonight's has to beat assuming every wall is on target.")
        old = -held_out[1].cpu().numpy()

    with FakeMeter(args.fake_watts) if args.fake_watts else Tegrastats() as meter:
        result = train.train(
            net,
            (pictures[:-HELD_OUT], labels[:-HELD_OUT]),
            held_out,
            meter,
            watt_hours=args.watt_hours,
            warm_up=0,
            seed=args.day,
        )
    verdict = gate.compare(old, train.errors(net, *held_out))
    if verdict.deploy:
        partial = deployed.with_suffix(".tmp.pt")  # rename when done, so a failed save keeps the old model
        with partial.open("wb") as f:
            torch.save(net.state_dict(), f)
            f.flush()
            os.fsync(f.fileno())  # on disk before the rename, or a power cut can leave deployed.pt empty
        partial.replace(deployed)
    print(
        f"Day {args.day}: learned {result['images']:,} images from {result['watt_hours']:.2f} Wh "
        f"({meter.source}).\nAverage error {abs(old).mean():.1f} mm before, "
        f"{abs(old).mean() - verdict.gain_mm:.1f} mm after. "
        + ("New model deployed." if verdict.deploy else "Not clearly better, so the old one stays.")
    )


def report(args):
    from .report import report

    report(args.out, args.allow_simulated)


def _need_gpu():
    if not _gpu():
        sys.exit(
            "PyTorch cannot use the GPU, so this would measure the CPU instead. "
            "To see what is wrong: python -m furnace check, and 'Install PyTorch' in README.md"
        )


def _gpu():
    """Name of the GPU that PyTorch trains on, or None if it can only use the CPU."""
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else None


def _system():
    import torch

    return {
        "board": _read("/proc/device-tree/model") or platform.platform(),
        "l4t": _read("/etc/nv_tegra_release"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": _gpu(),
    }


def _read(path):
    path = Path(path)
    return path.read_text().strip("\0\n ") if path.exists() else ""


def main():
    parser = argparse.ArgumentParser(prog="python -m furnace", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(function, about, *options):
        command = commands.add_parser(function.__name__, help=about)
        command.set_defaults(function=function)
        for name, settings in options:
            command.add_argument(name, **settings)

    out = "--out", dict(type=Path, default=Path("runs/furnace"), help="results folder")
    which = "--modes", dict(nargs="+", help="for example 15W 25W; default: all the board offers")
    fake = "--fake-watts", dict(type=float, help="try the code without a Jetson; marked simulated")
    add(check, "is this Jetson ready?")
    add(
        sweep,
        "measure images per watt-hour at each power mode",
        which,
        out,
        fake,
        ("--images", dict(type=int, default=100_000, help="to train on in each run")),
        ("--repeats", dict(type=int, default=3)),
        ("--warm-up", dict(type=float, default=60, help="unmetered seconds before each run")),
        ("--idle", dict(type=float, default=20, help="seconds of idle power to record first")),
    )
    simulated = "--allow-simulated", dict(action="store_true", help="include --fake-watts runs")
    add(report, "table, figure and scaling to a lunar night", out, simulated)
    add(
        night,
        "retrain on one day's images and deploy only if better",
        fake,
        ("--out", dict(type=Path, default=Path("runs/nights"), help="where the model lives")),
        ("--day", dict(type=int, required=True, help="which day's images: 1, 2, 3, ...")),
        ("--watt-hours", dict(type=float, default=2.0, help="energy to spend tonight")),
    )
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
