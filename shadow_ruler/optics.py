"""How a low Sun lights the ground behind a wall, and how to read the height back out.

The Sun is a disk about half a degree wide, so a wall's shadow has no sharp end. Ground
close to the wall sees none of the disk, ground far away sees all of it, and in between the
light ramps up. With the Sun 1.5 to 2 degrees high that ramp is 27 to 37% as long as the
shadow itself: 8 to 14 m for a 1 m wall. So instead of looking for an edge, we fit the
whole ramp with the formula in `sunlight`.

Distances are metres along the ground from the foot of the wall. Angles are degrees.
A positive slope means the ground rises as you walk away from the wall.
"""

from typing import NamedTuple

import numpy as np

SUN_DIAMETER = 0.533  # degrees, mean value seen from the Moon
SUN_RADIUS = SUN_DIAMETER / 2


def shadow_length(height, sun_elevation, slope=0.0):
    """Distance at which the wall's top lines up with the given Sun elevation."""
    e, s = np.radians(sun_elevation), np.radians(slope)
    rise = np.cos(s) * np.tan(e) + np.sin(s)
    return height / rise if rise > 0 else np.inf  # inf: ground falls away faster than the light


def ramp(height, sun_elevation, slope=0.0):
    """(start, end) of the ramp: last point in full shade, first point in full sun."""
    return (
        shadow_length(height, sun_elevation + SUN_RADIUS, slope),
        shadow_length(height, sun_elevation - SUN_RADIUS, slope),
    )


def sunlight(distance, height, sun_elevation, slope=0.0):
    """Light on the ground behind a long wall, from 0 (full shade) to 1 (full sun).

    The wall's top edge hides the part of the Sun's disk below it. What is left is added up
    with each strip of the disk weighted by the angle at which it strikes the ground. That
    weight matters: at this elevation the top of the disk lights the ground about 1.3 times
    as strongly as the bottom.
    """
    e, s, r = np.radians(sun_elevation), np.radians(slope), np.radians(SUN_RADIUS)
    edge = np.arctan2(height - distance * np.sin(s), distance * np.cos(s))
    hidden_below = np.maximum(edge, -s)  # -s is the ground's own horizon towards the Sun
    u = np.clip((hidden_below - e) / r, -1.0, 1.0)  # -1: whole disk visible, 1: all hidden
    horizon = np.clip((-s - e) / r, -1.0, 1.0)
    return _disk_light(u, e + s, r) / _disk_light(horizon, e + s, r)


def _disk_light(u, tilt, r):
    """Light from the part of the disk above the cut `u`, on ground tilted `tilt` to its centre."""
    chord = np.sqrt(1 - u * u)
    area = np.arccos(u) - u * chord
    lean = (2 / 3) * chord**3
    return np.sin(tilt) * area + r * np.cos(tilt) * lean


def side_cover(distance, across, width):
    """Fraction of the Sun's width that a wall `width` metres wide blocks, `across` from its middle.

    This is why the reference panel cannot be a thin post: 29 m away, anything narrower than
    27 cm is smaller than the Sun and never casts a full shadow.
    """
    r = np.radians(SUN_RADIUS)
    left = np.clip((-width / 2 - across) / (distance * r), -1.0, 1.0)
    right = np.clip((width / 2 - across) / (distance * r), -1.0, 1.0)
    below = lambda u: 1 - (np.arccos(u) - u * np.sqrt(1 - u * u)) / np.pi  # disk area below u
    return below(right) - below(left)


def soil_brightness(sun_cosine, view_cosine, phase):
    """How bright lunar soil looks from one direction, relative to matte soil of the same albedo.

    Lunar soil throws light back towards the Sun, so it looks several times brighter with the Sun
    behind you than ahead of you. This is McEwen's lunar-Lambert law as coded in the US Geological
    Survey's ISIS, times Allen's curve of how the Moon dims through its phases, combined as in
    celestiary's lunarPhotometry.js (links in README.md). Neither was fitted this close to the
    horizon, so expect the right size of effect, not exact values.

    Cosines are of the angles between straight up and the Sun or the viewer; `phase` is the angle
    between Sun and viewer in degrees.
    """
    g = np.clip(phase, 0.01, 179.9)
    mix = np.clip(1 - 0.019 * g + 2.42e-4 * g**2 - 1.46e-6 * g**3, 0, 1)
    r = np.radians(g)
    whole_moon = 10 ** (-0.4 * (0.026 * g + 4e-9 * g**4))
    lunar_ball = 1 - np.sin(r / 2) * np.tan(r / 2) * np.log(1 / np.tan(r / 4))
    matte_ball = (np.sin(r) + (np.pi - r) * np.cos(r)) / np.pi
    curve = whole_moon / (mix * lunar_ball + (1 - mix) * 2 / 3 * matte_ball)
    return curve * (2 * mix / (sun_cosine + view_cosine) + 1 - mix)


class Fit(NamedTuple):
    value: float  # the fitted height (m) or slope (degrees)
    misfit: float  # RMS leftover; 1 is the whole step from shade to sun


def fit_height(distance, brightness, weight, sun_elevation, slope=0.0, expected=1.0):
    """Wall height that best explains a brightness profile, given the ground slope.

    Brightness has to be 0 in full shade and 1 beyond the shadow.
    """
    return _fit(
        lambda h: sunlight(distance, h[:, None], sun_elevation, slope),
        brightness,
        weight,
        low=0.25 * expected,
        high=4 * expected,
    )


def fit_slope(distance, brightness, weight, sun_elevation, height):
    """Ground slope that best explains the shadow of a panel whose height is known.

    Any error in the assumed Sun elevation is soaked up too, because a steeper Sun and a
    rising slope shorten a shadow in the same way.
    """
    steepest_fall = -(sun_elevation - SUN_RADIUS) + 0.05
    return _fit(
        lambda s: sunlight(distance, height, sun_elevation, s[:, None]),
        brightness,
        weight,
        low=steepest_fall,
        high=8.0,
    )


def _fit(model, brightness, weight, low, high):
    """Best single unknown, with full shade held at 0 and sunlit ground at 1.

    Letting the fit choose the upper level too is a trap: where bumps shade the end of a shadow, it
    stretches the ramp to several times full sunlight and reports a wall 100 mm off.

    Bumps brighten and darken the ground in proportion to the light on it, so bright points are
    the noisy ones. After a plain first pass, each point is weighted by 1 / brightness squared.
    """
    y, count = np.asarray(brightness, float), np.asarray(weight, float)
    trust = count
    for _ in range(3):
        value, light, misfit = _zoom(model, y, trust / trust.sum(), low, high)
        if value is None:
            return Fit(np.nan, np.nan)
        trust = count / (light + 0.1) ** 2  # 0.1: noise that does not scale with the light
    return Fit(value, misfit)


def _zoom(model, y, w, low, high):
    """Try a row of candidates, then finer rows around the best one."""
    span = (low, high)
    for _ in range(7):
        grid = np.linspace(*span, 61)
        light = model(grid)
        error = (y - light) ** 2 @ w
        best = int(np.argmin(error))
        span = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    at_limit = min(grid[best] - low, high - grid[best]) < 1e-3 * (high - low)
    if at_limit or np.ptp(light[best]) < 0.5:
        return None, None, None  # the answer is outside the range, or no ramp is in view
    return float(grid[best]), light[best], float(np.sqrt(error[best]))
