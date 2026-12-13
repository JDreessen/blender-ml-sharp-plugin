"""Blender addon for running ML-Sharp on videos or image sequences."""

from __future__ import annotations

bl_info = {
    "name": "ML-Sharp Gaussian Splats",
    "author": "Community",
    "version": (0, 1, 0),
    "blender": (4, 3, 0),
    "location": "View3D > Sidebar > ML-Sharp",
    "description": "Generate, inspect, align, and merge ML-Sharp Gaussian splat frames",
    "category": "3D View",
}


def register() -> None:
    import bpy

    from .blender_ops import CLASSES, register_properties

    register_properties()
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    import bpy

    from .blender_ops import CLASSES, unregister_properties

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    unregister_properties()
