"""Runs inside Blender. Builds each scene, renders it with Cycles and saves the light as numbers.

`python -m shadow_ruler render` starts this for you. By hand it is:
    blender --background --factory-startup --python-exit-code 1 \
        --python shadow_ruler/blender_render.py -- jobs.json
"""

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shadow_ruler import scene as layout
from shadow_ruler.optics import SUN_DIAMETER
from shadow_ruler.scene import GROUND_STEP

SUN_STRENGTH = 1000.0  # W/m2; cancels out, because each render is divided by full sunlight


def main():
    jobs = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    use_device(jobs["device"])
    began, total = time.time(), len(jobs["scenes"])
    for i, job in enumerate(jobs["scenes"], 1):
        scene, out = layout.Scene(**job["scene"]), Path(job["out"])
        light = render_measurement(scene, jobs["width"], jobs["samples"], out.with_suffix(".exr"))
        about = {
            "scene": job["scene"],
            "layout": scene.layout(jobs["width"]),
            "samples": jobs["samples"],
            "device": jobs["device"],
            "blender": bpy.app.version_string,
        }
        partial = out.with_suffix(".tmp.npz")  # rename when done, so a crash leaves no half file
        np.savez_compressed(partial, light=light, about=json.dumps(about))
        partial.replace(out)
        left = (time.time() - began) / i * (total - i) / 60
        print(f"[{i}/{total}] {scene.name}  about {left:.0f} min left", flush=True)


def use_device(kind):
    """Render on exactly the device asked for. Left alone, Cycles falls back to the CPU silently."""
    bpy.context.scene.render.engine = "CYCLES"
    cycles = bpy.context.scene.cycles
    cycles.device = "CPU" if kind == "CPU" else "GPU"
    if kind == "CPU":
        return
    preferences = bpy.context.preferences.addons["cycles"].preferences
    try:
        preferences.compute_device_type = kind
    except TypeError:
        sys.exit(f"This Blender build has no {kind} support.")
    preferences.refresh_devices()
    found = [d for d in preferences.devices if d.type == kind]
    for device in preferences.devices:
        device.use = device.type == kind
    if not found:
        sys.exit(f"Blender sees no {kind} device. Update the GPU driver, or use --device CPU.")
    if not preferences.has_active_device():
        names = ", ".join(d.name for d in found)
        sys.exit(f"Blender sees {names} but cannot use it. The GPU driver is probably too old.")
    print("Rendering on", ", ".join(d.name for d in found), flush=True)


def render_measurement(scene, width, samples, exr):
    """Light leaving the ground per pixel, where 1 is smooth, average ground in full sun."""
    clear()
    rng = np.random.default_rng(scene.seed)
    add_ground(scene, rng)
    wall_foot, panel_foot = scene.feet()
    add_box(0.0, layout.WALL_WIDTH, wall_foot + scene.wall_height)
    add_box(layout.PANEL_ACROSS, layout.PANEL_WIDTH, panel_foot + scene.panel_height)
    add_sun(scene.sun_elevation)
    camera = scene.camera(width)
    add_camera(camera, scene.slope)

    render, cycles = bpy.context.scene.render, bpy.context.scene.cycles
    render.resolution_x, render.resolution_y = camera.width, camera.height
    render.resolution_percentage = 100
    cycles.samples = samples
    cycles.seed = scene.seed
    # Everything that trades accuracy for a prettier or faster picture is off.
    cycles.use_adaptive_sampling = False
    cycles.use_denoising = False
    cycles.light_sampling_threshold = 0
    cycles.sample_clamp_direct = cycles.sample_clamp_indirect = 0
    cycles.max_bounces = cycles.diffuse_bounces = 2
    cycles.pixel_filter_type = "BOX"  # each pixel is the plain average over its own area

    full_sun = layout.ALBEDO / np.pi * SUN_STRENGTH * np.sin(np.radians(scene.sun_elevation + scene.slope))
    return (render_linear(exr) / full_sun).astype(np.float16)


def render_linear(exr):
    """Render and return unprocessed light values, top row first."""
    render = bpy.context.scene.render
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "32"
    render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(exr))
    image.colorspace_settings.name = "Non-Color"
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(image.size[1], image.size[0], -1)[::-1, :, 0]
    bpy.data.images.remove(image)
    exr.unlink()
    return pixels


def clear():
    data = bpy.data
    for kind in (data.objects, data.meshes, data.lights, data.cameras, data.materials):
        for item in list(kind):
            kind.remove(item)


def add_mesh(name, points, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.materials.append(material)
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(thing)
    return thing


def matte(name, albedo, attribute=None):
    """Plain matte surface. `attribute` names a per-point value that multiplies the albedo."""
    material = bpy.data.materials.new(name)
    if material.node_tree is None:  # Blender 4; from 5.0 every material has nodes already
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    surface, output = nodes.new("ShaderNodeBsdfDiffuse"), nodes.new("ShaderNodeOutputMaterial")
    surface.inputs["Color"].default_value = (albedo, albedo, albedo, 1)
    surface.inputs["Roughness"].default_value = 0
    links.new(surface.outputs[0], output.inputs["Surface"])
    if attribute:
        lookup = nodes.new("ShaderNodeAttribute")
        lookup.attribute_name = attribute
        links.new(lookup.outputs["Color"], surface.inputs["Color"])
    return material


def add_box(across, width, height):
    """A plumb wall whose far face stands on distance 0, sunk a little so no light gets under."""
    x, y = (-layout.WALL_THICKNESS, 0.0), (across - width / 2, across + width / 2)
    points = [(a, b, c) for a in x for b in y for c in (-0.5, height)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return add_mesh("wall", points, faces, matte("wall", layout.ALBEDO))


def add_ground(scene, rng):
    """One sheet: finely bumpy where the two shadows end, smooth and coarse everywhere else."""
    wall, panel, _, beyond = scene.lanes()
    # Bumps up to 2 m sunward of the view can throw shadows into it.
    fine_x = np.arange(wall.start - 3, wall.end + 1.5, GROUND_STEP)
    fine_y = np.arange(panel.across - 1.5, beyond.across + beyond.half_width + 1, GROUND_STEP)
    reach = scene.camera(1024).position[1]
    x = np.concatenate([[-20, fine_x[0] - 0.5], fine_x, [fine_x[-1] + 0.5, fine_x[-1] + 200]])
    y = np.concatenate([[reach - 5, fine_y[0] - 0.5], fine_y, [fine_y[-1] + 0.5, 200]])

    fade = np.minimum.outer(_ease(fine_x), _ease(fine_y))  # blend into the smooth part
    bumps, patches = np.zeros((2, len(x), len(y)))
    for field, size in (bumps, scene.roughness_mm / 1000), (patches, scene.albedo_spread):
        field[2:-2, 2:-2] = size * fade * layout.natural_field(fade.shape, [GROUND_STEP] * 2, rng)

    points = np.stack([*np.meshgrid(x, y, indexing="ij"), bumps], axis=-1).reshape(-1, 3)
    corner = np.arange(len(x) * len(y)).reshape(len(x), len(y))
    faces = np.stack([corner[:-1, :-1], corner[1:, :-1], corner[1:, 1:], corner[:-1, 1:]], axis=-1)
    ground = add_mesh(
        "ground",
        layout.to_world(points, scene.slope).tolist(),
        faces.reshape(-1, 4).tolist(),
        matte("ground", layout.ALBEDO, attribute="albedo"),
    )
    values = ground.data.attributes.new("albedo", "FLOAT", "POINT")
    values.data.foreach_set("value", (layout.ALBEDO * (1 + patches)).ravel().astype(np.float32))


def _ease(line, margin=0.6):
    """0 at both ends of a line of positions, 1 from `margin` metres inwards."""
    inward = np.minimum(line - line[0], line[-1] - line)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(inward / margin, 0, 1))


def add_sun(elevation):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = SUN_STRENGTH
    light.angle = np.radians(SUN_DIAMETER)  # Blender wants the full diameter
    sun = bpy.data.objects.new("sun", light)
    e = np.radians(elevation)
    travel = Vector((np.cos(e), 0, -np.sin(e)))
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = travel.to_track_quat("-Z", "Y")
    bpy.context.collection.objects.link(sun)


def add_camera(camera, slope):
    right, up, forward = camera.axes()
    position, *axes = layout.to_world([camera.position, right, up, -forward], slope)
    lens = bpy.data.cameras.new("camera")
    lens.sensor_fit = "HORIZONTAL"
    lens.angle = np.radians(camera.field_of_view)
    lens.clip_end = 1000
    eye = bpy.data.objects.new("camera", lens)
    eye.matrix_world = Matrix.Translation(position) @ Matrix(np.transpose(axes)).to_4x4()
    bpy.context.collection.objects.link(eye)
    bpy.context.scene.camera = eye


if __name__ == "__main__":
    main()
