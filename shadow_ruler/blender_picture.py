"""Runs inside Blender: the scene picture for the paper's Visual Aid Page.

Same Sun, wall, panel and rover position as the measurements, plus rocks, rough natural ground
and a rover so people can see what is going on. Nothing is measured from it.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shadow_ruler import blender_render as kit
from shadow_ruler import scene as layout


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    kit.use_device(job["device"])
    rng = np.random.default_rng(4)
    scene, view = layout.Scene(**job["scene"]), layout.Camera(**job["view"])

    add_landscape()
    add_rocks(rng)
    add_brick_wall(scene.wall_height, rng)
    add_panel(scene.panel_height)
    add_rover(scene.camera(1024).position)
    kit.add_sun(scene.sun_elevation)
    # Bright enough that ground in full sun comes out at its own albedo.
    bpy.data.lights["sun"].energy = np.pi / np.sin(np.radians(scene.sun_elevation))
    kit.add_camera(view, slope=0)

    render, cycles = bpy.context.scene.render, bpy.context.scene.cycles
    render.resolution_x, render.resolution_y = view.width, view.height
    cycles.samples, cycles.use_denoising = job["samples"], True
    cycles.max_bounces = 4
    colour = bpy.context.scene.view_settings
    colour.view_transform, colour.exposure = "AgX", 0.6
    render.image_settings.file_format = "PNG"
    render.filepath = job["out"]
    bpy.ops.render.render(write_still=True)
    print("[1/1] picture", flush=True)


def smooth_step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ground_height(x, y):
    """Graded strip where the shadows fall, rough ground around it, low hills on the horizon."""
    rng = np.random.default_rng(21)
    outside = np.maximum(np.maximum(-25 - x, x - 41), np.maximum(-12 - y, y - 4))
    rough = 0.1 + 0.9 * smooth_step(outside / 3)
    away = np.hypot(np.maximum(np.abs(x - 19) - 27, 0), np.maximum(np.abs(y + 6) - 15, 0))
    z = np.zeros(np.broadcast(x, y).shape)
    for wavelength in np.geomspace(0.25, 14, 220):
        angle, phase = rng.uniform(0, 2 * np.pi, 2)
        k = 2 * np.pi / wavelength
        wave = np.sin(k * (x * np.cos(angle) + y * np.sin(angle)) + phase)
        near = 1 - smooth_step(away / (6 * wavelength) - 0.3)  # drop bumps too small to see there
        z += 0.005 * (wavelength / 3) ** 0.8 * wave * rough * near
    for wavelength in np.geomspace(50, 220, 12):
        angle, phase = rng.uniform(0, 2 * np.pi, 2)
        k = 2 * np.pi / wavelength
        hill = 1 + np.sin(k * (x * np.cos(angle) + y * np.sin(angle)) + phase)
        z += 0.45 * hill * smooth_step((away - 60) / 120)
    return z


def add_landscape():
    def lines(low, high, step=0.07, growth=1.04):  # fine where the camera is, coarser far away
        away = np.cumsum(step * growth ** np.arange(1, 135))
        return np.concatenate([(low - away)[::-1], np.arange(low, high, step), high + away])

    x, y = lines(-8, 46), lines(-21, 9)
    z = ground_height(x[:, None], y[None, :])
    points = np.stack([*np.meshgrid(x, y, indexing="ij"), z], axis=-1).reshape(-1, 3)
    corner = np.arange(z.size).reshape(z.shape)
    faces = np.stack([corner[:-1, :-1], corner[1:, :-1], corner[1:, 1:], corner[:-1, 1:]], axis=-1)
    kit.add_mesh("ground", points.tolist(), faces.reshape(-1, 4).tolist(), kit.matte("soil", 0.16))


def add_rocks(rng, count=900):
    material, shapes = kit.matte("rock", 0.2), []
    for i in range(6):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
        rock = bpy.context.object
        bumps = rng.normal(1, 0.13, len(rock.data.vertices))
        for vertex, bump in zip(rock.data.vertices, bumps):
            vertex.co *= bump
        rock.data.materials.append(material)
        shapes.append(rock.data)
        bpy.data.objects.remove(rock)
    for _ in range(count):
        x, y = rng.uniform(-20, 80), rng.uniform(-28, 60)
        if -28 < x < 43 and -15 < y < 6:
            continue  # the graded strip has been cleared
        size = 0.025 * (1 - rng.random()) ** -0.55  # many pebbles, few boulders
        rock = bpy.data.objects.new("rock", shapes[rng.integers(6)])
        rock.scale = min(size, 0.4) * rng.uniform(0.7, 1.2, 3)
        rock.rotation_euler = rng.uniform(0, 6.3, 3)
        rock.location = x, y, float(ground_height(np.array(x), np.array(y)))
        bpy.context.collection.objects.link(rock)


def box(name, low, high, material):
    points = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return kit.add_mesh(name, points, faces, material)


def add_brick_wall(height, rng, courses=10, brick=0.5):
    shades = [kit.matte(f"brick{i}", a) for i, a in enumerate((0.10, 0.12, 0.14, 0.17))]
    tall, half = height / courses, layout.WALL_WIDTH / 2
    for c in range(courses):
        edges = np.arange(-half - (c % 2) * brick / 2, half + brick, brick).clip(-half, half)
        for left, right in zip(edges[:-1], edges[1:]):
            if right - left < 0.01:
                continue
            shift = rng.uniform(-0.006, 0.006)
            low = (-layout.WALL_THICKNESS + shift, left + 0.003, c * tall - (0.1 if c == 0 else 0))
            box("brick", low, (shift, right - 0.003, (c + 1) * tall - 0.004), shades[rng.integers(4)])
    # A solid core, so that no light gets through the joints.
    box("core", (-0.28, -half + 0.01, 0), (-0.02, half - 0.01, height), shades[0])


def add_panel(height, bands=10):
    """White board with a dark band every 10 cm, like a surveyor's staff."""
    white, dark = kit.matte("white", 0.7), kit.matte("dark", 0.03)
    left = layout.PANEL_ACROSS - layout.PANEL_WIDTH / 2
    for i in range(bands):
        low, high = i * height / bands - (0.1 if i == 0 else 0), (i + 1) * height / bands
        box("band", (-0.05, left, low), (0, left + layout.PANEL_WIDTH, high), (white, dark)[i % 2])


def add_rover(eye):
    """Boxes and cylinders are enough at this distance. The camera sits at `eye`."""
    x, y, top = eye
    light, dark = kit.matte("rover", 0.45), kit.matte("wheels", 0.05)
    box("body", (x - 0.8, y - 1.0, 0.5), (x + 0.8, y + 0.05, 0.85), light)
    box("head", (x - 0.16, y - 0.12, top - 0.07), (x + 0.16, y + 0.06, top + 0.07), light)
    parts = [((x, y - 0.06, (0.85 + top) / 2), 0.035, top - 0.85, (0, 0, 0), light)]
    for wheel_x in (x - 0.6, x + 0.6):
        for wheel_y in (y - 1.1, y + 0.15):
            parts.append(((wheel_x, wheel_y, 0.29), 0.3, 0.2, (np.pi / 2, 0, 0), dark))
    for where, radius, depth, turn, material in parts:
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=where, rotation=turn)
        bpy.context.object.data.materials.append(material)


if __name__ == "__main__":
    main()
