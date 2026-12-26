"""Stand-in for the day's wall images, so the furnace can be measured before Blender is set up.

Each picture is the rover's view straightened into a map of the ground, with the soil's uneven
brightness divided out: distance from the wall runs left to right, the wall's shadow is at the
bottom, the reference panel's at the top. The label is how far the wall is off its 1 m target
height, in mm. The light comes from the same formula that the Blender renders were checked against.
"""

import zipfile
from pathlib import Path

import numpy as np

from shadow_ruler.optics import shadow_length, side_cover, sunlight
from shadow_ruler.scene import GAP, PANEL_ACROSS, PANEL_WIDTH, WALL_WIDTH, natural_field

SIZE = 224  # pixels each way, the usual input size for image networks
OFF_TARGET = 100.0  # walls are up to this many mm too tall or too short


def make_images(count, seed):
    """`count` pictures (uint8, count x SIZE x SIZE) and their labels in mm."""
    rng = np.random.default_rng(seed)
    pictures = np.empty((count, SIZE, SIZE), np.uint8)
    labels = rng.uniform(-OFF_TARGET, OFF_TARGET, count).astype(np.float32)
    for i, off in enumerate(labels):
        pictures[i] = _picture(1 + off / 1000, rng)
    return pictures, labels


def _picture(wall_height, rng):
    sun, slope = rng.uniform(1.5, 2.0), rng.uniform(-0.3, 1.5)
    length = shadow_length(1.0, sun, slope) * rng.uniform(0.97, 1.03)  # rover parks imprecisely
    distance = length * np.linspace(0.72, 1.42, SIZE)
    across = np.linspace(-5.5, 1.0, SIZE)[:, None]

    spacing = across[1, 0] - across[0, 0], distance[1] - distance[0]
    bumps = rng.uniform(0, 0.008) * natural_field((SIZE, SIZE), spacing, rng, longest=4)
    facing = 1 + np.gradient(bumps, spacing[1], axis=1) / np.sin(np.radians(sun + slope))
    patches = 1 + 0.03 * natural_field((SIZE, SIZE), spacing, rng, longest=4)

    behind_wall = across > -(WALL_WIDTH + GAP) / 2  # middle of the gap between the two
    height = np.where(behind_wall, wall_height, 1.0) - bumps  # raised ground sees a lower wall
    cover = side_cover(distance, across, WALL_WIDTH)
    cover = cover + side_cover(distance, across - PANEL_ACROSS, PANEL_WIDTH)
    light = 1 - cover * (1 - sunlight(distance, height, sun, slope))

    picture = light * np.clip(facing, 0, None) * patches * rng.uniform(0.45, 0.7)
    picture = picture + rng.uniform(0, 0.03) + rng.normal(0, 0.01, picture.shape)
    return np.clip(picture * 255, 0, 255).astype(np.uint8)


def load_or_make(folder, count, seed):
    """Same as make_images, kept on disk because it takes minutes on the Jetson's CPU."""
    path = Path(folder) / f"images_{count}_seed{seed}.npz"
    if not zipfile.is_zipfile(path):  # not there, or left empty by a power cut
        print(f"Making {count:,} training images (once; kept in {path})", flush=True)
        pictures, labels = make_images(count, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp.npz")
        np.savez(partial, pictures=pictures, labels=labels)
        partial.replace(path)
    with np.load(path) as saved:
        return saved["pictures"], saved["labels"]
