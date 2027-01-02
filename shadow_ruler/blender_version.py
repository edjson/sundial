"""Runs inside Blender: says its version, in the same words that blender_render.py saves with each render."""

import bpy

print("Blender version:", bpy.app.version_string, flush=True)
