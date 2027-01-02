"""Shadow Ruler checks. The Blender one is skipped where Blender is not installed."""

import csv
import itertools
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes

from shadow_ruler import __main__ as cli
from shadow_ruler import measure, optics, plots
from shadow_ruler.scene import Scene, natural_field

RNG = np.random.default_rng(0)


def pretend_render(scene, width=1024):
    """The picture a perfect renderer would make of smooth ground: the formula, seen by the camera."""
    camera = scene.camera(width)
    distance, across = camera.ground_points
    light = np.ones(distance.shape)
    for lane, height in zip(scene.lanes(), (scene.wall_height, scene.panel_height)):
        inside = np.abs(across - lane.across) < lane.half_width + 0.1
        light[inside] = optics.sunlight(distance[inside], height, scene.sun_elevation, scene.slope)
    return light


@pytest.mark.parametrize("sun, slope", [(2.0, 0.0), (1.5, 0.5), (2.0, -0.5), (1.5, 2.0)])
def test_formula_matches_adding_up_the_sun_ray_by_ray(sun, slope):
    height, count = 1.0, 400_000
    start, end = optics.ramp(height, sun, slope)
    distance = np.linspace(0.8 * start, 1.2 * end, 9)
    r, turn = np.radians(optics.SUN_RADIUS) * np.sqrt(RNG.random(count)), RNG.random(count) * 2 * np.pi
    ray = np.radians(sun) + r * np.sin(turn)  # elevation of each ray from the Sun's disk
    s = np.radians(slope)
    strength = np.sin(ray + s) * (ray > -s)
    for d in distance:
        clears_wall = d * np.cos(s) * np.tan(ray) + d * np.sin(s) > height
        light = (strength * clears_wall).mean() / strength.mean()
        assert light == pytest.approx(optics.sunlight(d, height, sun, slope), abs=0.004)


def test_known_shadow_lengths():
    assert optics.shadow_length(1.0, 2.0) == pytest.approx(28.6, abs=0.05)
    assert optics.shadow_length(1.0, 1.5) == pytest.approx(38.2, abs=0.05)
    assert optics.ramp(1.0, 2.0) == pytest.approx((25.3, 33.0), abs=0.05)
    assert optics.ramp(1.0, 1.5) == pytest.approx((32.4, 46.4), abs=0.05)


@pytest.mark.parametrize("slope, height", [(-0.5, 1.07), (0.0, 0.9), (0.0, 1.1), (1.0, 0.92), (2.0, 1.07)])
def test_panel_cancels_the_slope_and_the_flat_assumption_does_not(slope, height):
    scene = Scene(slope=slope, wall_height=height, roughness_mm=0, albedo_spread=0)
    panel, flat = measure.measure(pretend_render(scene), scene, 1024, np.random.default_rng(1))
    assert panel["error_mm"] == pytest.approx(0, abs=7)  # what evening out the soil's brightness leaves
    assert panel["slope_found_deg"] == pytest.approx(slope, abs=0.02)
    assert abs(flat["error_mm"]) < 15 if slope == 0 else abs(flat["error_mm"]) > 200


def test_the_soils_brightness_has_to_be_evened_out(monkeypatch):
    """Dividing by one number, the average brightness of the sunlit ground, is not enough."""
    scene = Scene(wall_height=1.07, roughness_mm=0, albedo_spread=0)

    def one_number(picture, camera, scene):
        return picture / np.mean([measure.profile(picture, camera, s)[1].mean() for s in scene.lanes()[2:]])

    monkeypatch.setattr(measure, "even_out", one_number)
    panel, _ = measure.measure(pretend_render(scene), scene, 1024, np.random.default_rng(1))
    assert abs(panel["error_mm"]) > 30


@pytest.mark.parametrize("sun, height", [(1.5, 0.93), (2.0, 1.07)])
def test_glare_in_the_lens_does_no_harm(monkeypatch, sun, height):
    """The soil's brightness changes several times over along the shadow. Once that has been divided
    out, light that was spread evenly over the picture is not even any more."""
    monkeypatch.setattr(measure, "GLARE", 0.05)
    scene = Scene(sun, wall_height=height, roughness_mm=0, albedo_spread=0)
    for row in measure.measure(pretend_render(scene), scene, 1024, np.random.default_rng(1)):
        assert row["error_mm"] == pytest.approx(0, abs=5), row["method"]


def test_wall_and_panel_stand_on_the_bumps():
    feet = 1000 * np.array([Scene(roughness_mm=10, seed=seed).feet() for seed in range(100)])
    assert (feet.std(axis=0) > 4).all() and (feet.std(axis=0) < 12).all()
    assert Scene(roughness_mm=0).feet() == [0, 0]


def test_bumps_at_the_end_of_a_shadow_do_not_run_away_with_the_fit():
    """If the fit could choose how bright full sun is, this profile would read 1.26 m."""
    distance = np.linspace(22, 37, 120)
    light = optics.sunlight(distance, 1.0, 2.0)
    light[(distance > 29) & (distance < 33)] *= 0.2
    light[distance > 35] *= 2
    assert optics.fit_height(distance, light, np.ones(120), 2.0).value == pytest.approx(1, abs=0.05)


def test_panel_also_absorbs_a_wrong_sun_elevation():
    distance = np.linspace(20, 40, 200)
    wall, panel = (optics.sunlight(distance, h, 2.05) for h in (1.07, 1.0))
    slope = optics.fit_slope(distance, panel, np.ones(200), 2.0, 1.0).value
    assert optics.fit_height(distance, wall, np.ones(200), 2.0, slope).value == pytest.approx(1.07, abs=0.002)


@pytest.mark.parametrize(
    "tilt, phase, expected", [(0, 88.5, 0.0117), (60, 28.5, 0.0472), (60, 148.5, 0.0109)]
)
def test_lunar_soil_is_brighter_with_the_sun_behind_the_camera(tilt, phase, expected):
    """Values worked out separately from the same two published formulas, for a 1.5 degree Sun."""
    sun = np.sin(np.radians(1.5))
    assert sun * optics.soil_brightness(sun, np.cos(np.radians(tilt)), phase) == pytest.approx(
        expected, abs=5e-5
    )


def test_no_shadow_edge_gives_no_height():
    distance, evenly_lit = np.linspace(20, 40, 200), np.ones(200)
    assert np.isnan(optics.fit_height(distance, evenly_lit, np.ones(200), 2.0).value)


def test_misfit_grows_with_disturbance():
    distance = np.linspace(20, 40, 200)
    light = optics.sunlight(distance, 1.0, 2.0)
    wobble = np.sin(distance)
    calm, rough = (
        optics.fit_height(distance, light * (1 + a * wobble), np.ones(200), 2.0) for a in (0.01, 0.1)
    )
    assert rough.misfit > 5 * calm.misfit


def test_too_few_pixels_is_reported_as_a_failure_not_a_number():
    scene = Scene(sun_elevation=1.5, slope=-0.5, roughness_mm=0, albedo_spread=0)
    panel, _ = measure.measure(pretend_render(scene, 256), scene, 256, np.random.default_rng(1))
    assert np.isnan(panel["height_m"])
    line = next(t for t in plots.summarise([panel]) if t["method"] == "panel")
    assert (line["renders"], line["failed"]) == (1, 1)


def test_heights_csv_gives_back_the_readings_as_measured(tmp_path):
    """Rounded to 4 digits, the heights in a row would disagree with its own error_mm by up to 0.9 mm."""
    scene = Scene(wall_height=1.0385, roughness_mm=0, albedo_spread=0)
    rows = measure.measure(pretend_render(scene), scene, 1024, np.random.default_rng(1))
    plots.write_csv(tmp_path / "heights.csv", rows)
    with open(tmp_path / "heights.csv", newline="") as f:
        written = [{k: v if k == "method" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    np.testing.assert_equal(written, rows)


def test_the_range_holds_the_truth_nine_times_out_of_ten():
    trials = np.random.default_rng(0).normal(0, 10, (400, 80))  # as many readings as in the paper's dots
    ranges = [plots.rms_with_range([{"error_mm": e} for e in errors])[1:] for errors in trials]
    assert 0.85 < np.mean([low <= 10 <= high for low, high in ranges]) < 0.95


def test_no_dot_where_half_of_the_readings_failed(tmp_path, monkeypatch):
    """At 256 pixels nothing can be read under the lower Sun. A dot for the higher one alone would look too good."""
    table = Path(__file__).parents[1] / "examples" / "heights.csv"
    with open(table, newline="") as f:
        rows = [{k: v if k == "method" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    dots = set()
    monkeypatch.setattr(plots, "rms_with_range", lambda good: dots.add(good[0]["camera_px"]) or (1, 1, 1))
    plots.error_figure(rows, cli.BASE | {"camera_px": 2048}, tmp_path / "figure")
    assert dots == {512, 1024, 2048} and (tmp_path / "figure.pdf").exists()


@pytest.mark.filterwarnings("error")
def test_one_good_reading_is_enough_for_a_dot(tmp_path, monkeypatch):
    """`measure paper` works with what is finished. After the first ground, each condition has one reading."""
    table = Path(__file__).parents[1] / "examples" / "heights.csv"
    with open(table, newline="") as f:
        rows = [{k: v if k == "method" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    figures, close = [], plots.plt.close
    monkeypatch.setattr(plots.plt, "close", lambda figure: figures.append(figure) or close(figure))
    plots.error_figure([r for r in rows if r["seed"] == 0], cli.BASE | {"camera_px": 2048}, tmp_path / "figure")
    dots = [sum(len(line.get_xdata()) for line in axis.get_lines()) for axis in figures[0].axes]
    assert dots == [6, 10, 10]  # both methods, at every setting but 256 pixels, where nothing could be read


def test_every_range_shows_in_the_figure(tmp_path, monkeypatch):
    """With the 80 readings behind each of the paper's dots, a range is shorter than the dot itself."""
    rng = np.random.default_rng(0)
    settings = [(1024, 0.0, 10.0, 0, 10), (2048, 0.0, 10.0, 0, 10), (2048, 2.0, 10.0, 500, 50), (2048, 0.0, 0.0, 0, 2)]
    rows = [
        {"camera_px": px, "slope_deg": slope, "roughness_mm": bumps, "method": method, "error_mm": error}
        for px, slope, bumps, bias, spread in settings
        for method in ("panel", "flat")
        for error in rng.normal(bias, spread, 80)
    ]
    base, vlines = cli.BASE | {"camera_px": 2048}, Axes.vlines
    plots.error_figure(rows, base, tmp_path / "with")
    for hidden in range(12):  # leave out one at a time: 2 settings in each of 3 plots, by 2 methods
        drawn = iter(range(12))

        def all_but_one(axis, x, low, high, **how):
            lines = vlines(axis, x, low, high, **how)
            lines.set_alpha([0 if next(drawn) == hidden else 1 for _ in x])
            return lines

        with monkeypatch.context() as change:
            change.setattr(Axes, "vlines", all_but_one)
            plots.error_figure(rows, base, tmp_path / "without")
        a, b = (plots.plt.imread(tmp_path / f"{name}.png")[..., :3] for name in ("with", "without"))
        assert (np.abs(a - b).max(axis=-1) > 0.1).sum() > 5, f"range {hidden} cannot be seen"


def test_endless_shadow_is_refused():
    with pytest.raises(ValueError, match="never ends"):
        Scene(slope=-1.9).view()


def test_a_thin_post_cannot_be_the_reference():
    assert optics.side_cover(29.0, 0.0, 0.25) < 1  # narrower than the Sun looks from there
    assert optics.side_cover(29.0, 0.0, 1.5) == 1


def test_camera_pixels_and_ground_points_agree():
    camera = Scene().camera(1024)
    distance, across = camera.ground_points
    points = np.stack([distance, across, np.zeros_like(distance)], axis=-1)
    column, row = camera.pixel(points)
    assert np.abs(column - (np.arange(camera.width) + 0.5)).max() < 1e-6
    assert np.abs(row - (np.arange(camera.height)[:, None] + 0.5)).max() < 1e-6


def test_ground_has_the_roughness_asked_for():
    field = natural_field((400, 400), (0.05, 0.05), np.random.default_rng(3))
    assert field.std() == pytest.approx(1, abs=0.35)


def test_renders_of_an_older_layout_are_refused(tmp_path):
    about = json.dumps({"scene": {}, "layout": {"GAP": 0.9}, "blender": "5.3.1"})
    np.savez(tmp_path / "old.npz", light=np.ones((2, 2)), about=about)
    with pytest.raises(ValueError, match="Render it again"):
        measure.load(tmp_path / "old.npz")


def test_only_good_renders_made_the_same_way_are_kept(tmp_path):
    scene, path, preset = Scene(), tmp_path / "one.npz", cli.PRESETS["quick"]
    about = {"scene": asdict(scene), "layout": scene.layout(1024), "samples": 16}
    about |= {"device": "OPTIX", "blender": "5.3.0"}
    np.savez(path, light=np.ones((2, 2)), about=json.dumps(about))
    assert cli._done(path, scene, preset, "OPTIX", "5.3.0")
    assert not cli._done(path, scene, preset, "CUDA", "5.3.0")  # OPTIX may have failed the check
    assert not cli._done(path, scene, preset, "OPTIX", "5.3.1")  # or this version of Blender
    whole = path.read_bytes()
    spot = whole.index(np.ones(4).tobytes())
    for broken in (b"", whole[:spot] + bytes(8) + whole[spot + 8 :]):  # as a power cut can leave it
        path.write_bytes(broken)
        assert not cli._done(path, scene, preset, "OPTIX", "5.3.0")
        with pytest.raises(ValueError, match="one.npz is damaged"):
            measure.load(path)


def _save_renders(folder, preset, count, **made):
    """The first renders of a preset, as a perfect Blender would leave them."""
    (folder / "renders").mkdir(exist_ok=True)
    settings = cli.PRESETS[preset]
    for scene in itertools.islice(cli.scenes(**settings), count):
        about = {"scene": asdict(scene), "layout": scene.layout(settings["width"]), "samples": settings["samples"]}
        about |= {"device": "OPTIX", "blender": "5.3.1"} | made
        light = pretend_render(scene, settings["width"])
        np.savez(folder / "renders" / f"{scene.name}.npz", light=light, about=json.dumps(about))


def _measure(folder, preset):
    command = [sys.executable, "-m", "shadow_ruler", "measure", preset, "--out", str(folder)]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.mark.parametrize("other", [{"device": "CUDA"}, {"blender": "5.2.6 LTS"}])
def test_renders_of_two_set_ups_are_not_averaged(tmp_path, other):
    """After a failed check, `render` makes all again with another set-up. Stopped halfway, both are in the folder."""
    _save_renders(tmp_path, "quick", 3)
    assert "3 renders (Blender 5.3.1)" in _measure(tmp_path, "quick").stdout
    (tmp_path / "heights.csv").unlink()
    _save_renders(tmp_path, "quick", 1, **other)
    refused = _measure(tmp_path, "quick")
    assert refused.returncode == 1 and "different set-ups" in refused.stderr
    assert "2 by OPTIX, Blender 5.3.1" in refused.stderr and not (tmp_path / "heights.csv").exists()


def test_renders_of_another_preset_are_left_out(tmp_path):
    _save_renders(tmp_path, "cpu", 1)
    _save_renders(tmp_path, "quick", 3)
    said = _measure(tmp_path, "quick").stdout
    assert "Leaving out 1 render" in said and "3 renders (Blender 5.3.1)" in said


def test_the_check_looks_at_every_strip(tmp_path):
    scene = Scene(roughness_mm=0, albedo_spread=0)
    about = json.dumps({"scene": asdict(scene), "layout": scene.layout(1024)})
    good, across = pretend_render(scene), scene.camera(1024).ground_points[1]
    for lane in (None, *scene.lanes()):
        light = good if lane is None else np.where(np.abs(across - lane.across) < lane.half_width, 0.5, good)
        np.savez(tmp_path / "one.npz", light=light, about=about)
        gap = measure.compare_with_formula(tmp_path / "one.npz")[1]
        assert gap < 0.01 if lane is None else gap > 0.3


def test_presets_have_the_advertised_number_of_renders():
    assert {name: len(list(cli.scenes(**p))) for name, p in cli.PRESETS.items()} == {
        "quick": 9,
        "cpu": 144,
        "paper": 720,
    }


def test_no_ground_is_used_under_two_suns():
    """The same bumps cause much the same error under both, so that would be no new evidence."""
    used = {(scene.seed, scene.sun_elevation) for scene in cli.scenes(**cli.PRESETS["paper"])}
    assert len(used) == len({seed for seed, _ in used}) == 80


def _blender():
    try:
        cli.blender_command(None, "x")
        return True
    except SystemExit:
        return False


@pytest.mark.skipif(not _blender(), reason="Blender is not installed")
def test_blender_says_its_version():
    """In the same words as it saves with each render, or every render would be made again each time."""
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", cli.blender_version(None))


@pytest.mark.skipif(not _blender(), reason="Blender is not installed")
def test_blender_agrees_with_the_formula(tmp_path):
    command = [sys.executable, "-m", "shadow_ruler", "check", "--device", "CPU", "--out", str(tmp_path)]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("  ok") == 2
