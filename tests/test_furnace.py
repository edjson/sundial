"""Checks for the Night-Shift Furnace. A stand-in Jetson replaces the real board's two commands."""

import contextlib
import json
import os
import sys
import time

import numpy as np
import pytest

from furnace import __main__ as cli
from furnace import gate, images, modes
from furnace.power import FakeMeter, Meter, parse

# Lines captured on real boards: with sudo, without sudo, and a newer version with three values.
WITH_SUDO = (
    "10-06-2026 17:49:30 RAM 460/7620MB (lfb 2x4MB) SWAP 0/3810MB (cached 0MB) CPU [0%@1344,0%@729,"
    "0%@729,0%@729,0%@729,0%@729] EMC_FREQ 16%@204 GR3D_FREQ 0%@[305] NVDEC off NVJPG off NVJPG1 off "
    "VIC off OFA off APE 200 cpu@47.375C soc2@47.062C soc0@47.593C gpu@48.562C tj@48.562C "
    "soc1@46.937C VDD_IN 5191mW/5191mW VDD_CPU_GPU_CV 519mW/519mW VDD_SOC 2555mW/2555mW"
)
WITHOUT_SUDO = (
    "04-24-2026 13:35:49 RAM 5488/7620MB (lfb 3x4MB) SWAP 250/3810MB (cached 0MB) CPU [40%@729,17%@729,"
    "24%@729,32%@729,21%@729,28%@729] GR3D_FREQ 78% cpu@56.5C soc2@55.562C soc0@55.687C gpu@57.781C "
    "tj@57.781C soc1@55.312C VDD_IN 15429mW/9815mW VDD_CPU_GPU_CV 6944mW/3851mW VDD_SOC 4047mW/2521mW"
)
THREE_VALUES = (
    "08-22-2026 00:02:36 RAM 2149/7486MB (lfb 8x4MB) CPU [0%@729,0%@729,12%@729,0%@729,0%@729,0%@729] "
    "EMC_FREQ 43%@2133 GR3D_FREQ 99%@[610] NVDEC0 off NVJPG0 off NVJPG1 off VIC off OFA off APE 200 "
    "cpu@53.375C/53.375C soc2@51.968C/51.968C soc0@52.25C/52.25C gpu@53.562C/53.656C "
    "tj@53.562C/53.656C soc1@50.437C/50.625C VDD_IN 10947mW/7603mW/10987mW "
    "VDD_CPU_GPU_CV 4840mW/2894mW/4880mW VDD_SOC 2384mW/1894mW/2384mW"
)


def test_tegrastats_lines():
    first, second, third = map(parse, (WITH_SUDO, WITHOUT_SUDO, THREE_VALUES))
    assert first["milliwatts"] == {"VDD_IN": 5191, "VDD_CPU_GPU_CV": 519, "VDD_SOC": 2555}
    assert first["gpu_load"] == 0 and first["celsius"]["gpu"] == 48.562
    assert second["milliwatts"]["VDD_IN"] == 15429  # the current value, not the 9815 average
    assert second["gpu_load"] == 78
    assert third["milliwatts"]["VDD_IN"] == 10947 and third["celsius"]["gpu"] == 53.562
    assert third["gpu_load"] == 99


def test_energy_adds_up_and_holes_are_refused():
    meter = Meter()
    meter.readings = [(t / 10, t / 10, None, None) for t in range(101)]  # 0 to 10 W over 10 s
    assert meter.watt_hours(2, 8) * 3600 == pytest.approx(30)  # 6 s at 5 W on average
    assert meter.watt_hours(2.05, 2.15) * 3600 == pytest.approx(0.21)  # between readings
    meter.readings = [r for r in meter.readings if not 3 < r[0] < 6]
    for window in (2, 8), (3.5, 4.5):
        with pytest.raises(RuntimeError, match="silent"):
            meter.watt_hours(*window)


@pytest.mark.parametrize("new, deploys", [(0.5, True), (1.0, False), (1.3, False), (np.nan, False)])
def test_only_a_better_model_is_deployed(new, deploys):
    old = np.random.default_rng(0).normal(0, 10, 512)
    assert gate.compare(old, old * new).deploy is deploys


def test_luck_is_not_enough():
    """Two equally good models that err on different images: neither may replace the other."""
    rng = np.random.default_rng(1)
    wins = sum(gate.compare(*rng.normal(0, 10, (2, 512))).deploy for _ in range(100))
    assert wins <= 12  # about 5 in 100 is what 95% confidence means


def test_images_show_their_labels():
    pictures, labels = images.make_images(60, seed=3)
    assert pictures.shape == (60, images.SIZE, images.SIZE)
    again = images.make_images(60, seed=3)
    assert (again[0] == pictures).all() and (again[1] == labels).all()
    # A wall taller than the panel throws a longer shadow, so its lane is darker than the panel's.
    wall, panel = pictures[:, 130:].mean((1, 2)), pictures[:, 25:62].mean((1, 2))
    assert np.corrcoef(labels, wall / panel)[0, 1] < -0.6


JETSON = f"""#!{sys.executable}
import sys, time, pathlib
here = pathlib.Path(__file__).parent
mode = (here / "mode").read_text()
name = pathlib.Path(sys.argv[0]).name
if name == "tegrastats":
    watts = dict(zip("0123", (13000, 21000, 25000, 6500)))[mode]
    print("a warning that is not a reading", flush=True)
    while True:
        print({WITH_SUDO!r}.replace("VDD_IN 5191mW", f"VDD_IN {{watts}}mW"), flush=True)
        time.sleep(0.02)
if name == "sudo":
    sys.argv = sys.argv[1:]
    if sys.argv[-1] == "-v":
        (here / "asked").touch()
        sys.exit()
if "-q" in sys.argv:
    print("NV Power Mode:", dict(zip("0123", ("15W", "25W", "MAXN_SUPER", "7W")))[mode])
    print(mode)
    if "--verbose" in sys.argv:
        if (here / "unreadable limits").exists():
            sys.exit("NVPM ERROR: could not read clock limits")
        wanted = dict(zip("0123", (612000000, 918000000, 9223372036854775807, 408000000)))[mode]
        real = 1020000000 if (here / "stuck").exists() or mode == "2" else wanted
        capped = (here / "no super firmware").exists()
        real = min(real, 624750000) if capped else real
        path = "PATH /sys/devices/platform/17000000.gpu/devfreq_dev"
        print(f"NVPM VERB: PARAM GPU: ARG MIN_FREQ: {{path}}/min_freq: REAL_VAL: 306000000 CONF_VAL: 0")
        print(f"NVPM VERB: PARAM GPU: ARG MAX_FREQ: {{path}}/max_freq: REAL_VAL: {{real}} CONF_VAL: {{wanted}}")
        slow = capped or mode in "03" and not (here / "fast memory").exists()
        path = "PATH /sys/kernel/nvpmodel_clk_cap/emc"
        cache = 0 if (here / "failed boot").exists() else 2
        print(f"NVPM VERB: PARAM FBP_POWER_GATING: ARG FBP_PG_MASK: "
              f"PATH /sys/devices/platform/gpu.0/fbp_pg_mask: REAL_VAL: {{cache}} CONF_VAL: 2")
        print(f"NVPM VERB: PARAM EMC: ARG MAX_FREQ: {{path}}: REAL_VAL: {{2133000000 if slow else 3199000000}} "
              f"CONF_VAL: {{dict(zip('0123', (2133000000, 3199000000, 9223372036854775807, 2133000000)))[mode]}}")
elif sys.argv[-1] == "3":
    print("NVPM WARN: Golden image context is already created")
    print("NVPM WARN: Reboot required for changing to this power mode: 3")
    print("NVPM WARN: DO YOU WANT TO REBOOT NOW? enter YES/yes to confirm:")
    assert sys.stdin.readline().strip() == "no", "would have rebooted the board"
else:
    (here / "mode").write_text(sys.argv[-1])
"""

# As in JetPack 6.2, the only version that offers all four.
MODES = """
# < POWER_MODEL ID=id_num NAME=mode_name >
# < POWER_MODEL ID=9 NAME=COMMENTED_OUT >
< POWER_MODEL ID=0 NAME=15W >
GPU MAX_FREQ 612000000
EMC MAX_FREQ 2133000000
< POWER_MODEL ID=1 NAME=25W >
GPU MAX_FREQ 918000000
EMC MAX_FREQ 3199000000
< POWER_MODEL ID=2 NAME=MAXN_SUPER >
GPU MAX_FREQ -1
EMC MAX_FREQ -1
< POWER_MODEL ID=3 NAME=7W >
GPU MAX_FREQ 408000000
EMC MAX_FREQ 2133000000
< PM_CONFIG DEFAULT=1 >
"""


@pytest.fixture
def jetson(tmp_path, monkeypatch):
    """A folder of stand-in commands, plus settings small enough to train on any computer."""
    pytest.importorskip("torch")
    if os.name == "nt":
        pytest.skip("the stand-in commands need Linux or macOS")
    board = tmp_path / "board"
    board.mkdir()
    for name in ("tegrastats", "nvpmodel", "sudo"):
        (board / name).write_text(JETSON)
        (board / name).chmod(0o755)
    (board / "mode").write_text("0")
    (board / "nvpmodel.conf").write_text(MODES)
    monkeypatch.setattr(modes, "CONFIG", board / "nvpmodel.conf")
    monkeypatch.setenv("PATH", f"{board}{os.pathsep}{os.environ['PATH']}")
    # The stand-in's GPU, which a sweep needs. Training itself runs on whatever this computer has.
    monkeypatch.setattr(cli, "_gpu", lambda: None if (board / "no gpu").exists() else "Orin")
    _small(monkeypatch)
    return board


def _small(monkeypatch):
    import torch

    from furnace import train

    torch.set_num_threads(1)  # a network this small only gets slower with more
    monkeypatch.setattr(images, "SIZE", 32)
    monkeypatch.setattr(cli, "IMAGES", 48)
    monkeypatch.setattr(cli, "HELD_OUT", 16)
    monkeypatch.setattr(train, "BATCH", 4)
    monkeypatch.setattr(train, "STRETCH", 8)


def run(monkeypatch, *words):
    monkeypatch.setattr(sys, "argv", ["furnace", *map(str, words)])
    cli.main()


QUICK = "--images", 24, "--warm-up", 0, "--idle", 0.1


def test_sweep_on_a_stand_in_jetson(jetson, tmp_path, monkeypatch, capsys):
    out = tmp_path / "runs"
    run(monkeypatch, "sweep", "--out", out, "--repeats", 2, *QUICK)
    said = capsys.readouterr().out
    assert (jetson / "asked").exists()  # for the password, before the first long run
    assert (jetson / "mode").read_text() == "0"  # left as it was found
    assert "7W: sudo nvpmodel -m 3" in said  # needs a reboot, which is left to the user
    assert said.index("MAXN_SUPER-1:") < said.index("15W-2:")  # each mode once, then round again
    assert sorted(p.name for p in out.glob("*.json")) == [
        "15W-1.json",
        "15W-2.json",
        "25W-1.json",
        "25W-2.json",
        "MAXN_SUPER-1.json",
        "MAXN_SUPER-2.json",
    ]
    result = json.loads((out / "25W-1.json").read_text())
    assert result["watts"] == pytest.approx(21, rel=1e-3)
    assert result["power_source"] == "tegrastats VDD_IN"
    energy = result["watts"] * result["seconds"] / 3600
    assert result["images"] == 24 and [c["images"] for c in result["curve"]] == [0, 8, 16, 24]
    assert result["images_per_watt_hour"] == pytest.approx(result["images"] / energy)

    # After the reboot the same command does only what is missing.
    (jetson / "mode").write_text("3")
    before = (out / "15W-1.json").stat().st_mtime_ns
    (out / "25W-2.json").write_text("")  # as a power cut can leave it
    with pytest.raises(SystemExit, match="Repeat the sweep"):
        run(monkeypatch, "report", "--out", out)
    run(monkeypatch, "sweep", "--out", out, "--repeats", 2, *QUICK)
    assert (out / "7W-2.json").exists() and (out / "15W-1.json").stat().st_mtime_ns == before
    run(monkeypatch, "report", "--out", out)
    assert (out / "images_per_wh.pdf").exists()
    table = [line.split()[0] for line in capsys.readouterr().out.splitlines() if " mm" in line]
    assert table[-4:] == ["7W", "15W", "25W", "MAXN_SUPER"]  # by measured watts


def test_a_run_made_another_way_is_measured_again(jetson, tmp_path, monkeypatch, capsys):
    """The trial sweep run without --out runs/trial: its short runs must not be averaged in with the real ones."""
    out = tmp_path / "runs"
    run(monkeypatch, "sweep", "--modes", "15W", "--out", out, "--repeats", 1, *QUICK, "--images", 8)
    run(monkeypatch, "sweep", "--modes", "15W", "--out", out, "--repeats", 2, *QUICK)
    assert [json.loads(p.read_text())["images"] for p in sorted(out.glob("*.json"))] == [24, 24]
    assert "Measuring 15W-1 again: it was made with images 8 instead of 24" in capsys.readouterr().out


def test_a_try_out_at_other_watts_is_measured_again(tmp_path, monkeypatch):
    """Every try-out is saved as simulated-1, whatever watts it makes up."""
    pytest.importorskip("torch")
    _small(monkeypatch)
    for watts in 15, 25:
        run(monkeypatch, "sweep", "--fake-watts", watts, "--out", tmp_path, "--repeats", 1, *QUICK)
    assert json.loads((tmp_path / "simulated-1.json").read_text())["watts"] == pytest.approx(25)


def test_report_will_not_average_runs_made_another_way(jetson, tmp_path, monkeypatch, capsys):
    """A trial of more rounds left in the folder: the real sweep redoes only its own, then says "All runs done"."""
    out = tmp_path / "runs"
    run(monkeypatch, "sweep", "--modes", "15W", "--out", out, "--repeats", 2, *QUICK, "--images", 8)
    run(monkeypatch, "sweep", "--modes", "15W", "--out", out, "--repeats", 1, *QUICK)
    run(monkeypatch, "sweep", "--fake-watts", 15, "--out", out, "--repeats", 1, *QUICK, "--images", 16)  # a try-out
    for simulated in [], ["--allow-simulated"]:
        with pytest.raises(SystemExit, match="15W-1.json: images 24") as refused:
            run(monkeypatch, "report", "--out", out, *simulated)
        assert "15W-2.json: images 8" in str(refused.value) and "simulated-1" not in str(refused.value)
    assert "another folder" in str(refused.value) and not (out / "images_per_wh.pdf").exists()

    (out / "15W-2.json").rename(tmp_path / "15W-2.json")
    run(monkeypatch, "report", "--out", out, "--allow-simulated")
    table = [line.split()[0] for line in capsys.readouterr().out.splitlines() if " mm" in line]
    assert table[-2:] == ["15W", "simulated"]  # the try-out is still drawn, watermarked, beside the real run

    old = json.loads((out / "15W-1.json").read_text())
    old["settings"] = {k: old["settings"][k] for k in ("batch", "picture", "warm_up_s")}  # all sweep used to save
    for name in "15W-1.json", "15W-2.json":
        (out / name).write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="15W-1.json, 15W-2.json: images not saved"):
        run(monkeypatch, "report", "--out", out)


def test_settings_typed_out_count_as_the_defaults(jetson, tmp_path, monkeypatch):
    """A default of 60 seconds is saved as 60, a typed one as 60.0. sweep takes them as equal, so report must too."""
    monkeypatch.setattr(cli, "_measured_run", lambda name, path, args, settings: path.write_text(json.dumps(
        {"settings": settings, "mode": name, "power_source": "tegrastats VDD_IN", "throttled": 0, "gpu_load": 99}
        | dict.fromkeys(("watts", "idle_watts", "images_per_watt_hour", "images_per_second", "watt_hours"), 1.0)
        | {"curve": [{"watt_hours": 0.0, "error_mm": 40.0}, {"watt_hours": 1.0, "error_mm": 4.0}]}
    )))
    sweep = "sweep", "--modes", "15W", "--out", tmp_path
    run(monkeypatch, *sweep, "--repeats", 1)
    run(monkeypatch, *sweep, "--repeats", 2, "--warm-up", 60, "--idle", 20)
    run(monkeypatch, "report", "--out", tmp_path)
    assert (tmp_path / "images_per_wh.pdf").exists()


def test_runs_made_with_other_software_are_not_mixed(jetson, tmp_path, monkeypatch, capsys):
    """JetPack 6.2 for its 7 W mode, 7.2 for the rest: the PyTorch build alone can change the speed."""
    import torch

    def install(release, version):
        monkeypatch.setattr(cli, "_read", lambda path: f"# {release}, GCID: 1" if "tegra" in path else "Jetson")
        monkeypatch.setattr(torch, "__version__", version)

    out = tmp_path / "runs"
    install("R36 (release), REVISION: 4.4", "2.10.0")
    run(monkeypatch, "sweep", "--modes", "15W", "25W", "--out", out, "--repeats", 1, *QUICK)
    install("R39 (release), REVISION: 2.1", "2.15.0")
    run(monkeypatch, "sweep", "--modes", "15W", "--out", out, "--repeats", 1, *QUICK)
    said = capsys.readouterr().out
    assert "Measuring 15W-1 again: it was made with torch 2.10.0 instead of 2.15.0, l4t R36 (release)" in said
    with pytest.raises(SystemExit, match="25W-1.json: torch 2.10.0, l4t R36"):
        run(monkeypatch, "report", "--out", out)
    run(monkeypatch, "sweep", "--modes", "15W", "25W", "--out", out, "--repeats", 1, *QUICK)
    run(monkeypatch, "report", "--out", out)


def test_a_sweep_without_the_gpu_is_refused(jetson, tmp_path, monkeypatch):
    """With a CPU-only PyTorch, the sweep would save what the CPU learns per Wh as the power mode's."""
    (jetson / "no gpu").touch()
    out = tmp_path / "runs"
    with pytest.raises(SystemExit, match="python -m furnace check"):
        run(monkeypatch, "sweep", "--modes", "25W", "--out", out, "--repeats", 1, *QUICK)
    assert not (jetson / "asked").exists() and (jetson / "mode").read_text() == "0" and not out.exists()
    run(monkeypatch, "sweep", "--fake-watts", 15, "--out", out, "--repeats", 1, *QUICK)  # a try-out still runs
    assert (out / "simulated-1.json").exists()


def test_a_night_without_the_gpu_is_refused(jetson, tmp_path, monkeypatch):
    """Or it would spend the night's energy on the CPU and print the images as learned from metered heat."""
    (jetson / "no gpu").touch()
    night = "night", "--day", 1, "--watt-hours", 0.001, "--out", tmp_path / "nights"
    with pytest.raises(SystemExit, match="python -m furnace check"):
        run(monkeypatch, *night)
    assert not (tmp_path / "nights").exists()
    run(monkeypatch, *night, "--fake-watts", 15)  # a try-out still runs
    (jetson / "no gpu").unlink()
    run(monkeypatch, *night)


def test_a_missing_mode_is_skipped(jetson, tmp_path, monkeypatch, capsys):
    modes.CONFIG.write_text("< POWER_MODEL ID=0 NAME=15W >\n< POWER_MODEL ID=1 NAME=25W >\n")
    assert "No 7W" in cli._look_at_modes()[1]
    run(monkeypatch, "sweep", "--modes", "7W", "15W", "--out", tmp_path / "runs", "--repeats", 1, *QUICK)
    assert "Skipping 7W" in capsys.readouterr().out and (tmp_path / "runs/15W-1.json").exists()
    with pytest.raises(SystemExit, match="No power mode"):  # and not "All runs done"
        run(monkeypatch, "sweep", "--modes", "7W", "--out", tmp_path / "none")


def test_a_mode_in_name_only_is_refused(jetson, tmp_path, monkeypatch):
    """Seen on real boards: nvpmodel says 15W while the GPU runs at its full 1,020 MHz."""
    assert modes.wrong_clocks() == [] and cli._look_at_modes()[0]
    (jetson / "stuck").touch()
    assert not cli._look_at_modes()[0]
    with pytest.raises(RuntimeError, match="GPU runs up to 1020 MHz instead of 612"):
        run(monkeypatch, "sweep", "--out", tmp_path / "runs", *QUICK)


def test_a_mode_that_cannot_be_checked_is_refused(jetson, tmp_path, monkeypatch, capsys):
    """When nvpmodel fails to show the speed limits, a stuck GPU must not pass unseen."""
    (jetson / "stuck").touch()
    (jetson / "unreadable limits").touch()
    with pytest.raises(SystemExit, match="marked NO"):
        run(monkeypatch, "check")
    line = next(line for line in capsys.readouterr().out.splitlines() if "Power modes" in line)
    assert line.startswith("NO ") and "could not read clock limits" in line
    with pytest.raises(RuntimeError, match="could not read clock limits"):
        run(monkeypatch, "sweep", "--out", tmp_path / "runs", *QUICK)
    assert not list(tmp_path.glob("runs/*.json"))


def test_a_board_that_will_not_name_its_mode_is_not_ready(jetson, monkeypatch, capsys):
    """sweep cannot switch modes on a board that will not say which one it is in."""
    (jetson / "nvpmodel").write_text("#!/bin/sh\n")  # answers nothing at all
    with pytest.raises(SystemExit, match="marked NO"):
        run(monkeypatch, "check")
    line = next(line for line in capsys.readouterr().out.splitlines() if "Power modes" in line)
    assert line.startswith("NO ") and "will not say which mode it is in" in line


def test_memory_left_at_full_speed_is_noticed(jetson):
    """Seen on a real board after jetson_clocks: it adds about 1 W to a 15 W run."""
    (jetson / "fast memory").touch()
    assert modes.wrong_clocks() == ["EMC runs up to 3199 MHz instead of 2133"]
    modes.switch("25W")  # where the memory is meant to be that fast


def test_no_speed_limit_is_written_in_two_ways(monkeypatch):
    """Lines from a real board: 0 for its memory, a huge number for its GPU."""
    said = """
NVPM VERB: PARAM GPU: ARG MAX_FREQ: PATH /sys/x/max_freq: REAL_VAL: 1300500000 CONF_VAL: 9223372036854775807
NVPM VERB: PARAM EMC: ARG MAX_FREQ: PATH /sys/kernel/nvpmodel_emc_cap/emc_iso_cap: REAL_VAL: 0 CONF_VAL: 0
"""
    monkeypatch.setattr(modes, "_run", lambda command, answer="": said)
    assert modes.wrong_clocks() == []


def test_a_mode_that_failed_at_boot_is_noticed_even_without_speed_limits(jetson):
    """Seen on real boards: a service opened the GPU before nvpmodel could set it up."""
    modes.switch("MAXN_SUPER")
    (jetson / "failed boot").touch()
    assert len(modes.wrong_clocks()) == 1 and "cache" in modes.wrong_clocks()[0]


def test_a_mode_without_limits_is_refused_on_a_board_that_stays_slow(jetson, tmp_path, monkeypatch):
    """Seen on real boards flashed without the Super firmware: nvpmodel says MAXN_SUPER, the GPU stops at 625 MHz."""
    (jetson / "mode").write_text("2")
    assert modes.wrong_clocks() == [] and cli._look_at_modes()[0]
    (jetson / "no super firmware").touch()
    good, text = cli._look_at_modes()
    assert not good and "GPU runs up to 625 MHz, but 25W allows 918" in text
    assert "EMC runs up to 2133 MHz, but 25W allows 3199" in text
    with pytest.raises(RuntimeError, match="in MAXN_SUPER, but GPU runs up to 625 MHz"):
        run(monkeypatch, "sweep", "--modes", "MAXN_SUPER", "--out", tmp_path / "runs", *QUICK)
    assert not list(tmp_path.glob("runs/*.json"))


def test_the_mode_is_restored_after_a_crash(jetson, tmp_path, monkeypatch):
    def crash(name, path, args, settings):
        assert (jetson / "mode").read_text() == "1"
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_measured_run", crash)
    with pytest.raises(KeyboardInterrupt):
        run(monkeypatch, "sweep", "--modes", "25W", "--out", tmp_path / "runs")
    assert (jetson / "mode").read_text() == "0"


def test_check_names_what_is_missing(jetson, monkeypatch, capsys):
    import torch

    monkeypatch.setattr(cli, "_read", lambda path: "")  # not a Jetson, wherever this runs
    with pytest.raises(SystemExit, match="marked NO"):
        run(monkeypatch, "check")
    said = capsys.readouterr().out
    assert "ok  Power modes" in said and "ok  Power meter  13.0 W" in said and "NO  Board" in said
    assert torch.cuda.is_available() or "NO  PyTorch" in said

    def without_cuda():
        raise ValueError("libcublas.so.*[0-9] not found in the system path")

    monkeypatch.setattr(cli, "_try_training", without_cuda)
    with pytest.raises(SystemExit, match="marked NO"):
        run(monkeypatch, "check")
    assert "NO  PyTorch      libcublas" in capsys.readouterr().out


def test_training_try_out(monkeypatch):
    pytest.importorskip("torch")
    from furnace import train

    _small(monkeypatch)
    works, what = train.try_out(size=32, seconds=0.2)
    assert works and "images per second" in what


def test_the_curve_shows_the_measured_model_only(monkeypatch):
    torch = pytest.importorskip("torch")
    from furnace import train

    _small(monkeypatch)
    day = train.to_device(*images.make_images(24, seed=0))
    with FakeMeter(15) as meter:
        cold, warm = (
            train.train(train.new_model(), day, day, meter, goal=8, warm_up=seconds)["curve"][0]
            for seconds in (0, 0.3)
        )
    assert warm == cold  # so what it learns while warming up is not passed off as free
    assert cold["error_mm"] == pytest.approx(abs(day[1]).mean().item())  # knows nothing: "on target"
    net = train.new_model()
    torch.nn.init.ones_(net.head.weight)  # or it would answer 0 whatever happens before
    right = train._check(net, day, day, 0, 0)
    for average in net.buffers():
        average.fill_(50)  # BatchNorm's averages trail behind a network that changes fast
    assert train._check(net, day, day, 0, 0) == right


def test_one_step_does_not_swing_every_answer(monkeypatch):
    torch = pytest.importorskip("torch")
    from furnace import train

    _small(monkeypatch)
    pictures, labels = train.to_device(*images.make_images(16, seed=0))
    net = train.new_model()
    # Asking for much more than 5 mm would overflow in half precision, and a GPU then skips the step.
    train.Trainer(net, pictures, torch.full_like(labels, 5)).step(train.PEAK_RATE)
    assert 0 < net(pictures).mean() < 10


def test_made_up_power_never_reaches_the_paper(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _small(monkeypatch)
    run(monkeypatch, "sweep", "--fake-watts", 15, "--out", tmp_path, "--repeats", 1, *QUICK)
    with pytest.raises(SystemExit, match="No measured runs"):
        run(monkeypatch, "report", "--out", tmp_path)
    run(monkeypatch, "report", "--out", tmp_path, "--allow-simulated")


def test_the_figure_shows_every_mode(tmp_path, monkeypatch):
    """JetPack 6.2's four modes plus README's --fake-watts try-out, kept in one folder by --allow-simulated."""
    import matplotlib.figure
    from matplotlib.colors import to_rgba

    from furnace import report

    names = ["7W", "15W", "simulated", "25W", "MAXN_SUPER"]  # by measured watts, as report sorts them
    rows = [
        {"mode": name, "watts": 5.0 * n, "images_per_watt_hour": 1000.0 * n, "runs": 1, "spread": 0.0}
        for n, name in enumerate(names, 1)
    ]
    curve = [{"watt_hours": 0.0, "error_mm": 40.0}, {"watt_hours": 0.5, "error_mm": 20.0}]
    pages, save = [], matplotlib.figure.Figure.savefig
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", lambda page, path: pages.append(page) or save(page, path))
    report.figure(rows, {name: [{"curve": curve}] for name in names}, tmp_path / "images_per_wh", simulated=True)
    bars, curves = pages[0].axes
    drawn = sorted(bars.patches, key=lambda bar: bar.get_x())
    assert [bar.get_height() for bar in drawn] == [row["images_per_watt_hour"] for row in rows]
    legend = curves.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["7W", "15W", "simulated", "25W", "MAXN"]
    shades = [bar.get_facecolor() for bar in drawn]
    assert [to_rgba(line.get_color()) for line in legend.legend_handles] == shades  # each curve in its bar's shade
    assert all(sum(a[:3]) > sum(b[:3]) for a, b in zip(shades, shades[1:]))  # light to dark with rising power


def test_nights_deploy_only_what_passes_the_gate(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    _small(monkeypatch)
    night = "night", "--fake-watts", 15, "--watt-hours", 0.001, "--out", tmp_path, "--day"
    monkeypatch.setattr(gate, "compare", lambda old, new: gate.Decision(False, -1.0, -2.0))
    run(monkeypatch, *night, 1)
    assert "old one stays" in capsys.readouterr().out and not (tmp_path / "deployed.pt").exists()
    monkeypatch.setattr(gate, "compare", lambda old, new: gate.Decision(True, 1.0, 0.5))
    run(monkeypatch, *night, 1)
    assert "New model deployed" in capsys.readouterr().out and (tmp_path / "deployed.pt").exists()
    run(monkeypatch, *night, 2)
    assert "No model deployed yet" not in capsys.readouterr().out  # built on last night's model
    (tmp_path / "deployed.pt").write_bytes(b"PK\3\4")  # damaged by something else, say a copy cut short
    with pytest.raises(RuntimeError):  # rather than replaced by a model that only has to beat guessing
        run(monkeypatch, *night, 3)
    assert (tmp_path / "deployed.pt").read_bytes() == b"PK\3\4"


def test_a_save_cut_short_keeps_the_deployed_model(tmp_path, monkeypatch, capsys):
    """A full disk or a power cut can stop a save partway: the model from the night before must survive it."""
    torch = pytest.importorskip("torch")
    _small(monkeypatch)
    night = "night", "--fake-watts", 15, "--watt-hours", 0.001, "--out", tmp_path, "--day"
    monkeypatch.setattr(gate, "compare", lambda old, new: gate.Decision(True, 1.0, 0.5))
    run(monkeypatch, *night, 1)
    assert "No model deployed yet" in capsys.readouterr().out
    deployed = (tmp_path / "deployed.pt").read_bytes()

    def cut_short(state, f):  # torch.save takes a file name or an open file
        with open(f, "wb") if isinstance(f, (str, os.PathLike)) else contextlib.nullcontext(f) as out:
            out.write(b"PK\3\4")  # the first bytes of a model
        raise OSError("No space left on device")

    with monkeypatch.context() as full_disk, pytest.raises(OSError, match="No space"):
        full_disk.setattr(torch, "save", cut_short)
        run(monkeypatch, *night, 2)
    assert (tmp_path / "deployed.pt").read_bytes() == deployed
    run(monkeypatch, *night, 3)
    assert "No model deployed yet" not in capsys.readouterr().out  # measured against night 1's model


def test_fake_meter_keeps_time():
    with FakeMeter(15) as meter:
        start = time.monotonic()
        time.sleep(0.3)
        end = time.monotonic()
        assert meter.watt_hours(start, end) * 3600 == pytest.approx(15 * (end - start), rel=0.01)
