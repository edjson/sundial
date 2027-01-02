"""From a rendered shadow to a wall height, the way the rover would do it.

1. Shrink the render to the camera resolution under test, then add how the Moon's soil looks from
   the camera's side and what a real lens and sensor do to the picture.
2. Take off the lens's stray light, seen where the panel's shadow is full.
3. Divide out how bright sunlit ground looks from there, learned from the ground beside the shadow.
4. Average each shadow across its width into one brightness profile.
5. Fit the light ramp: first the panel's, whose known height gives away the slope, then the wall's.
"""

import json
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .optics import Fit, fit_height, fit_slope, soil_brightness, sunlight
from .scene import Scene

BINS = 120  # points per profile
WIDTHS = (256, 512, 1024, 2048, 4096)  # camera resolutions compared, pixels across

# A typical 12-bit industrial camera, exposed so sunlit ground reaches 60% of saturation.
EXPOSURE = 0.6
FULL_WELL = 10_000  # electrons
READ_NOISE = 5  # electrons
LENS_BLUR = 0.6  # pixels, standard deviation
GLARE = 0.02  # share of the light that the lens spreads evenly over the whole picture


def photograph(light, rng):
    """What the camera records: glare, lens blur, photon and read noise, 12 bits. 1 = saturated."""
    light = light + GLARE * (light.mean() - light)
    tap = np.exp(-0.5 * (np.arange(-2, 3) / LENS_BLUR) ** 2)
    tap /= tap.sum()
    for axis in (0, 1):
        pad = [(2, 2) if a == axis else (0, 0) for a in (0, 1)]
        padded = np.pad(light, pad, mode="edge")
        size = light.shape[axis]
        light = sum(t * padded.take(range(i, i + size), axis) for i, t in enumerate(tap))
    electrons = rng.poisson(np.clip(light, 0, None) * EXPOSURE * FULL_WELL)
    electrons = electrons + rng.normal(0, READ_NOISE, light.shape)
    return np.clip(np.round(electrons / FULL_WELL * 4095) / 4095, 0, 1)


def shrink(light, factor):
    """Average blocks of pixels: the same lens in front of a sensor with fewer, bigger pixels."""
    rows, columns = light.shape[0] // factor, light.shape[1] // factor
    return light.reshape(rows, factor, columns, factor).mean(axis=(1, 3))


def view_angles(camera, scene):
    """For the ground in each pixel: cosines of the angles from straight up to the Sun and to the
    camera, and the angle between Sun and camera in degrees. Sky pixels are NaN."""
    distance, across = camera.ground_points
    x, y, z = camera.position
    to_camera = np.stack([x - distance, y - across, np.full_like(distance, z)], axis=-1)
    to_camera /= np.linalg.norm(to_camera, axis=-1, keepdims=True)
    sun = np.radians(scene.sun_elevation + scene.slope)  # its height above this ground
    between = np.degrees(np.arccos(to_camera @ (-np.cos(sun), 0, np.sin(sun))))
    return np.sin(sun), to_camera[..., 2], between


def soil_look(camera, scene):
    """How bright smooth sunlit soil looks in each pixel; the brightest is 1.

    The renders are matte, lunar soil is not. On level ground it looks 7 to 10 times brighter beyond
    the shadow's end, where the camera faces away from the Sun, than on the side of the wall.
    """
    look = soil_brightness(*view_angles(camera, scene))
    return np.nan_to_num(look / np.nanmax(look))


def even_out(picture, camera, scene):
    """Divide out how bright sunlit ground looks from where the camera stands.

    The sunlit strips on both sides of the wall's shadow show it, so no formula for lunar soil has
    to be trusted. One smooth surface is fitted through both strips and used for the whole picture:
    a cubic in the angle between Sun and camera, and a power of how steeply the camera looks down.
    Smooth, because otherwise the strips' own bumps would be copied into the shadows.
    """
    _, steepness, angle = view_angles(camera, scene)
    terms = [np.ones_like(angle), *((angle / 90 - 1) ** n for n in (1, 2, 3)), np.log(steepness)]
    seen, light, trust = [], [], []
    for strip in scene.lanes()[2:]:
        sample = sampler(camera, strip)
        if sample is None:
            return None
        seen.append(np.transpose([sample.average(term) for term in terms]))
        light.append(sample.average(picture))
        trust.append(np.sqrt(sample.count / sample.count.sum()))  # both strips count the same
    seen, light, trust = np.concatenate(seen), np.concatenate(light), np.concatenate(trust)

    # Fitting the logarithm would let a spot shaded black by a bump outweigh all the rest. Instead,
    # start from even light and correct by how many percent each spot is off, until it settles.
    share = np.zeros(len(terms))
    share[0] = np.log(light.mean())
    for _ in range(20):
        guess = np.clip(seen @ share, -12, 3)
        better = guess + light / np.exp(guess) - 1
        share = np.linalg.lstsq(seen * trust[:, None], better * trust, rcond=None)[0]
    return picture / np.exp(sum(s * term for s, term in zip(share, terms)))


class Sample(NamedTuple):
    """Steps along a lane: how far from the wall, how many pixels, and how to average a picture."""

    distance: np.ndarray
    count: np.ndarray
    average: Callable


def sampler(camera, lane):
    """How to average pictures from this camera across this lane, or None if it is too thin to see."""
    distance, across = camera.ground_points
    row_depth = np.abs(np.gradient(across, axis=0))  # ground covered by one pixel, front to back
    inside = np.abs(across - lane.across) + row_depth / 2 < lane.half_width
    inside &= (distance > lane.start) & (distance < lane.end)
    if not inside.any():
        return None
    where = ((distance[inside] - lane.start) / (lane.end - lane.start) * BINS).astype(int)
    count = np.bincount(where, minlength=BINS)
    used = count > 0
    average = lambda picture: np.bincount(where, picture[inside], BINS)[used] / count[used]
    return Sample(average(distance), count[used], average)


def profile(picture, camera, lane):
    """(distance, brightness, pixel count) along one lane, or None if it is too thin to see."""
    sample = sampler(camera, lane)
    return sample and (sample.distance, sample.average(picture), sample.count)


def measure(light, scene, width, rng):
    """Height by both methods at one camera resolution. NaN where a method fails."""
    camera = scene.camera(light.shape[1])
    factor = camera.width // width
    camera = camera.shrunk(factor)
    picture = photograph(shrink(light, factor) * soil_look(camera, scene), rng)
    if shade := profile(picture, camera, scene.lanes()[1]):
        picture = picture - shade[1][:4].mean()  # the stray light, in the darkest half metre or so
    picture = even_out(picture, camera, scene)
    wall = panel = None
    if picture is not None:
        wall, panel = (profile(picture, camera, lane) for lane in scene.lanes()[:2])

    sun, known = scene.sun_elevation, scene.panel_height
    flat = slope = with_panel = Fit(np.nan, np.nan)
    if wall:
        flat = fit_height(*wall, sun, expected=known)
    if wall and panel:
        slope = fit_slope(*panel, sun, known)
        if np.isfinite(slope.value):
            with_panel = fit_height(*wall, sun, slope.value, expected=known)

    middle = np.abs(camera.ground_points[1][:, 0]).argmin()
    spacing = np.diff(camera.ground_points[0][middle]).mean()
    shared = {
        "sun_deg": sun,
        "slope_deg": scene.slope,
        "roughness_mm": scene.roughness_mm,
        "albedo_spread": scene.albedo_spread,
        "seed": scene.seed,
        "camera_px": width,
        "ground_mm_per_px": round(1000 * spacing, 2),
        "true_height_m": scene.wall_height,
    }
    both = np.hypot(slope.misfit, with_panel.misfit)
    return [
        shared
        | {
            "method": method,
            "height_m": height,
            "error_mm": 1000 * (height - scene.wall_height),
            "slope_found_deg": found,
            "misfit": misfit,  # grows with rough ground, but shows neither a wrong slope nor an uneven foot
        }
        for method, height, found, misfit in (
            ("panel", with_panel.value, slope.value, both),
            ("flat", flat.value, np.nan, flat.misfit),
        )
    ]


def measure_file(path):
    """All rows from one saved render, and which Blender made it."""
    light, scene, about = load(path)
    rows = []
    for width in (w for w in WIDTHS if w <= light.shape[1]):
        rows += measure(light, scene, width, np.random.default_rng([scene.seed, width]))
    return rows, about["blender"]


def compare_with_formula(path):
    """(scene, largest brightness gap, height error in mm) for a render of smooth ground."""
    light, scene, _ = load(path)
    lanes = [profile(light, scene.camera(light.shape[1]), lane) for lane in scene.lanes()]
    gaps = [
        np.abs(brightness - sunlight(distance, height, scene.sun_elevation, scene.slope)).max()
        for (distance, brightness, _), height in zip(lanes, (scene.wall_height, scene.panel_height, 0, 0))
    ]
    height = fit_height(*lanes[0], scene.sun_elevation, scene.slope).value
    return scene, max(gaps), 1000 * (height - scene.wall_height)


def how_made(path):
    """The notes saved with one render, without reading its picture."""
    try:
        with np.load(path) as saved:
            return json.loads(str(saved["about"]))
    except Exception:
        raise _damaged(path) from None


def _damaged(path):
    return ValueError(f"{path} is damaged. Render again: it is the only one that will be redone.")


def load(path):
    """(light, scene, notes on how it was rendered) from one saved render."""
    try:
        with np.load(path) as saved:
            light, about = saved["light"].astype(float), json.loads(str(saved["about"]))
    except Exception:
        raise _damaged(path) from None
    scene = Scene(**about["scene"])
    if about.get("layout") != scene.layout(light.shape[1]):
        raise ValueError(f"{path} was made with other measurements than scene.py has now. Render it again.")
    return light, scene, about
