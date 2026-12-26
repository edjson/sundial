"""The simulated measurement: what stands where, and where the camera looks.

Everything is laid out in ground coordinates, which tilt with the slope:
    distance  along the shadow, away from the Sun, from the foot of the wall
    across    along the wall
    up        out of the ground
The wall and a reference panel of known height stand side by side at distance 0. The rover
parks beside the shadow's blurry end with a camera on a 2 m mast, looking across it.

This file and optics.py need only numpy, because Blender's own Python imports them.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np

from .optics import SUN_RADIUS, ramp

WALL_WIDTH = 4.0
WALL_THICKNESS = 0.3
PANEL_WIDTH = 1.5  # must stay wider than the Sun looks from the shadow's far end; see side_cover
GAP = 1.5  # sunlit ground between the two shadows, wide enough to stay sunlit at their far ends
BEYOND = 3.0  # sunlit ground used on the other side of the wall's shadow
PANEL_ACROSS = -(WALL_WIDTH / 2 + GAP + PANEL_WIDTH / 2)  # on the camera's side of the wall
MAST_HEIGHT = 2.0
FIELD_OF_VIEW = 90.0  # wide, like a Mars rover's navigation camera
MIN_STANDOFF = 4.0  # closest the rover parks to the nearer shadow
MARGIN = 0.1  # how far off the panel's height the wall may be, as a fraction
GROUND_STEP = 0.04  # metres between the points of the ground's surface where the camera looks
ALBEDO = 0.12


class Lane(NamedTuple):
    """A strip of ground running away from the wall, all in shade or all in sun from side to side."""

    across: float
    half_width: float
    start: float
    end: float


@dataclass(frozen=True)
class Camera:
    position: tuple  # (distance, across, up)
    target: tuple
    width: int
    height: int
    field_of_view: float = FIELD_OF_VIEW

    @property
    def focal(self):
        return self.width / 2 / np.tan(np.radians(self.field_of_view) / 2)  # pixels

    def axes(self):
        """Unit vectors to the camera's right, up and forward."""
        forward = np.subtract(self.target, self.position)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, (0, 0, 1))
        right /= np.linalg.norm(right)
        return right, np.cross(right, forward), forward

    @cached_property
    def ground_points(self):
        """Where each pixel's centre lands on smooth ground: (distance, across), rows top first."""
        right, up, forward = self.axes()
        x = (np.arange(self.width) + 0.5 - self.width / 2) / self.focal
        y = (self.height / 2 - np.arange(self.height) - 0.5) / self.focal
        rays = forward + x[None, :, None] * right + y[:, None, None] * up
        with np.errstate(divide="ignore"):
            reach = -self.position[2] / rays[..., 2]
        reach = np.where(rays[..., 2] < 0, reach, np.nan)  # sky
        return self.position[0] + reach * rays[..., 0], self.position[1] + reach * rays[..., 1]

    def pixel(self, points):
        """(column, row) of ground-coordinate points, the inverse of `ground_points`."""
        right, up, forward = self.axes()
        v = np.asarray(points, float) - self.position
        depth = v @ forward
        return (
            self.width / 2 + self.focal * (v @ right) / depth,
            self.height / 2 - self.focal * (v @ up) / depth,
        )

    def shrunk(self, factor):
        """The same view through a sensor with `factor` times fewer pixels each way."""
        return replace(self, width=self.width // factor, height=self.height // factor)


@dataclass(frozen=True)
class Scene:
    sun_elevation: float = 2.0  # degrees
    slope: float = 0.0  # degrees, + rises away from the wall
    wall_height: float = 1.0  # metres; the answer the method has to find
    panel_height: float = 1.0  # metres; known
    roughness_mm: float = 10.0  # RMS bumps left after the ground is graded
    albedo_spread: float = 0.03  # RMS patchiness of the ground's brightness
    seed: int = 0

    @property
    def name(self):
        return (
            f"sun{self.sun_elevation:g}_slope{self.slope:+g}_rough{self.roughness_mm:g}"
            f"_patchy{self.albedo_spread:g}_seed{self.seed:03d}"
        )

    def view(self):
        """(start, end) of the ground the rover looks at, in metres from the wall.

        It starts a little before the lowest wall's ramp. Without some full shade in view such walls
        are read much worse; with a lot of it, the soil's look varies too much to be evened out.
        """
        start, end = ramp(self.panel_height, self.sun_elevation, self.slope)
        if not np.isfinite(end):
            raise ValueError(
                f"ground falling {-self.slope:g} deg under a {self.sun_elevation:g} deg Sun: "
                "the shadow never ends"
            )
        return (1 - 1.5 * MARGIN) * start, (1 + MARGIN) * end

    def lanes(self):
        """Clean strips of ground: the wall's shadow, the panel's, and the full sun on both sides
        of the wall's shadow, nearest first."""
        start, end = self.view()
        leak = end * np.tan(np.radians(SUN_RADIUS))  # how far light and shade mix at the sides
        strips = [(0, WALL_WIDTH), (PANEL_ACROSS, PANEL_WIDTH)]
        strips += [(-(WALL_WIDTH + GAP) / 2, GAP), ((WALL_WIDTH + BEYOND) / 2, BEYOND)]
        lanes = [Lane(middle, 0.9 * (width / 2 - leak), start, end) for middle, width in strips]
        if min(lane.half_width for lane in lanes) < 0.1:
            raise ValueError(f"{end:.0f} m from the wall, light leaks over the panel's whole shadow")
        return lanes

    def feet(self):
        """How far the bumps lift the wall and the panel, in metres: the average ground under each.

        They stand over 10 m from the ground in view, so their bumps have nothing to do with it.
        """
        across = np.arange(PANEL_ACROSS - PANEL_WIDTH / 2, WALL_WIDTH / 2, GROUND_STEP)
        rng = np.random.default_rng([self.seed, 1])
        strip = natural_field((int(WALL_THICKNESS / GROUND_STEP), len(across)), [GROUND_STEP] * 2, rng)
        return [
            float(self.roughness_mm / 1000 * strip[:, np.abs(across - middle) < width / 2].mean())
            for middle, width in ((0, WALL_WIDTH), (PANEL_ACROSS, PANEL_WIDTH))
        ]

    def camera(self, width):
        """Camera parked just far enough back to see all of the panel's lane.

        Only the sensor rows that show the lanes are kept, to save rendering time.
        """
        wall, panel, _, beyond = self.lanes()
        middle = (wall.start + wall.end) / 2
        half_view = np.tan(np.radians(FIELD_OF_VIEW) / 2)
        standoff = max((wall.end - wall.start) / 2 / half_view, MIN_STANDOFF)
        near, far = panel.across - panel.half_width, beyond.across + beyond.half_width
        position = (middle, near - standoff, MAST_HEIGHT)
        # Aim halfway, in angle, between the near and far edges so the kept rows are centred.
        dips = [np.arctan(MAST_HEIGHT / (a - position[1])) for a in (near, far)]
        target = (middle, position[1] + MAST_HEIGHT / np.tan(np.mean(dips)), 0.0)
        rows = width / half_view * np.tan((dips[0] - dips[1]) / 2)
        return Camera(position, target, width, int(np.ceil(rows / 64 + 0.5)) * 64)

    def layout(self, width):
        """What this file decided for a render: the constants above, the camera and the feet. Kept with
        each render, so that one made before a change here is never used by mistake."""
        camera = self.camera(width)
        view = *camera.position, *camera.target, camera.width, camera.height, camera.field_of_view
        constants = {name: value for name, value in globals().items() if name.isupper()}
        return constants | {
            "camera": [round(float(v), 4) for v in view],
            "feet": [round(v, 5) for v in self.feet()],
        }


def to_world(points, slope):
    """Ground coordinates to Blender's level x (away from the Sun), y (across), z (up)."""
    s = np.radians(slope)
    p = np.asarray(points, float)
    return np.stack(
        [
            p[..., 0] * np.cos(s) - p[..., 2] * np.sin(s),
            p[..., 1],
            p[..., 0] * np.sin(s) + p[..., 2] * np.cos(s),
        ],
        axis=-1,
    )


def natural_field(shape, spacing, rng, longest=10.0):
    """Random field that looks like soil: big swells, ever smaller bumps on top. RMS 1, mean 0.

    `spacing` is the distance between points along each axis. Amplitude falls with wavelength as
    in natural terrain (Hurst exponent 0.8). Swells longer than `longest` metres are left out,
    because grading targets are given for sites about that size.
    """
    # Work on a bigger patch and cut the wanted piece out, or opposite edges would match.
    full = [max(n, int(2 * longest / s)) for n, s in zip(shape, spacing)]
    k = np.hypot(np.fft.fftfreq(full[0], spacing[0])[:, None], np.fft.rfftfreq(full[1], spacing[1]))
    amplitude = np.where(k >= 1 / longest, np.maximum(k, 1e-9) ** -1.8, 0)
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(full)) * amplitude, full)
    return field[: shape[0], : shape[1]] / field.std()
