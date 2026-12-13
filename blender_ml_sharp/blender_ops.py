"""Blender UI and operators for the ML-Sharp pipeline."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from .geometry import PointCloud, centroid, merge_clouds
from .pipeline import run_pipeline


ADDON_ID = __package__ or "blender_ml_sharp"
_OUTPUT_UPDATE_IN_PROGRESS = False


def _default_output_path(input_path: str) -> str:
    """Return a sibling working directory for a selected input file or folder."""
    path = Path(input_path).expanduser()
    if not path.name:
        return ""
    stem = path.stem if path.suffix else path.name
    return str(path.parent / f"{stem}_ml_sharp")


def _update_input_path(scene: bpy.types.Scene, _context: bpy.types.Context) -> None:
    """Keep the output beside a newly selected input while auto-output is enabled."""
    global _OUTPUT_UPDATE_IN_PROGRESS
    if not scene.ml_sharp_output_auto:
        return
    default_output = _default_output_path(scene.ml_sharp_input_path)
    if not default_output:
        return
    _OUTPUT_UPDATE_IN_PROGRESS = True
    try:
        scene.ml_sharp_output_path = default_output
    finally:
        _OUTPUT_UPDATE_IN_PROGRESS = False


def _update_output_path(scene: bpy.types.Scene, _context: bpy.types.Context) -> None:
    """Stop replacing a manually edited output path on later input changes."""
    if not _OUTPUT_UPDATE_IN_PROGRESS:
        scene.ml_sharp_output_auto = False


def _tag_redraw() -> None:
    """Request redraws for every open Blender area."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()


def _set_progress(
    context: bpy.types.Context,
    value: float,
    phase: str,
    current: int | None = None,
    total: int | None = None,
) -> None:
    """Update visible progress and force the panel/status bar to redraw."""
    scene = context.scene
    scene.ml_sharp_progress = max(0.0, min(value * 100.0, 100.0))
    scene.ml_sharp_phase = phase
    if current is not None:
        scene.ml_sharp_current = current
    if total is not None:
        scene.ml_sharp_total = total
    _tag_redraw()


def _set_log(context: bpy.types.Context, line: str) -> None:
    """Store the latest subprocess line and request an immediate panel redraw."""
    context.scene.ml_sharp_log = line[-500:]
    _tag_redraw()


def _update_output_auto(scene: bpy.types.Scene, context: bpy.types.Context) -> None:
    """Restore the sibling default when the Auto output toggle is enabled."""
    if scene.ml_sharp_output_auto:
        _update_input_path(scene, context)


class SHARP_AddonPreferences(bpy.types.AddonPreferences):
    """Persistent executable overrides for the addon."""

    bl_idname = ADDON_ID

    sharp_executable: bpy.props.StringProperty(
        name="sharp executable",
        description="Optional absolute path to the ML-Sharp sharp executable",
        default="",
        subtype="FILE_PATH",
    )
    venv_path: bpy.props.StringProperty(
        name="ML-Sharp venv",
        description="Optional venv directory containing sharp",
        default="",
        subtype="DIR_PATH",
    )
    ffmpeg_executable: bpy.props.StringProperty(
        name="ffmpeg executable",
        description="Optional absolute path to ffmpeg",
        default="",
        subtype="FILE_PATH",
    )

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "venv_path")
        layout.prop(self, "sharp_executable")
        layout.prop(self, "ffmpeg_executable")
        layout.label(text="Leave fields blank to use automatic discovery and PATH.")


class SHARP_OT_select_input_file(bpy.types.Operator):
    """Select a video or single image as the ML-Sharp input."""

    bl_idname = "ml_sharp.select_input_file"
    bl_label = "Select Video or Image"

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(
        default=(
            "*.avi;*.bmp;*.gif;*.heic;*.jpeg;*.jpg;*.m4v;*.mkv;*.mov;"
            "*.mp4;*.png;*.tif;*.tiff;*.webm;*.webp"
        ),
        options={"HIDDEN"},
    )

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        current = Path(context.scene.ml_sharp_input_path).expanduser()
        self.filepath = str(current) if current.is_file() else ""
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not self.filepath:
            return {"CANCELLED"}
        context.scene.ml_sharp_input_path = self.filepath
        return {"FINISHED"}


class SHARP_OT_select_input_folder(bpy.types.Operator):
    """Select a folder containing an image sequence."""

    bl_idname = "ml_sharp.select_input_folder"
    bl_label = "Select Image Folder"

    directory: bpy.props.StringProperty(subtype="DIR_PATH")

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        current = Path(context.scene.ml_sharp_input_path).expanduser()
        self.directory = str(current if current.is_dir() else Path.cwd())
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not self.directory:
            return {"CANCELLED"}
        context.scene.ml_sharp_input_path = self.directory
        return {"FINISHED"}


def _world_positions(obj: bpy.types.Object) -> list[tuple[float, float, float]]:
    return [tuple(obj.matrix_world @ point.co) for point in obj.data.points]


def _is_splat(obj: bpy.types.Object) -> bool:
    return obj.type == "POINTCLOUD" and bool(obj.get("ml_sharp_gaussian_splat", False))


def _cloud_from_object(obj: bpy.types.Object) -> PointCloud:
    positions = _world_positions(obj)
    attributes = obj.data.attributes
    colors = [tuple(attributes["radiance:base"].data[index].vector) for index in range(len(positions))]
    scales = [tuple(attributes["scale"].data[index].vector) for index in range(len(positions))]
    rotations = [tuple(attributes["rotation"].data[index].value) for index in range(len(positions))]
    return PointCloud(tuple(positions), tuple(colors), tuple(scales), tuple(rotations))


def create_pointcloud_object(
    cloud: PointCloud,
    name: str,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a native Blender point cloud with Gaussian attributes."""
    pointcloud = bpy.data.pointclouds.new(f"{name}_PointCloud")
    pointcloud.resize(len(cloud.positions))
    color_attribute = pointcloud.attributes.new("radiance:base", "FLOAT4", "POINT")
    scale_attribute = pointcloud.attributes.new("scale", "FLOAT_VECTOR", "POINT")
    rotation_attribute = pointcloud.attributes.new("rotation", "QUATERNION", "POINT")
    for index, (position, color, scale, rotation) in enumerate(
        zip(cloud.positions, cloud.colors, cloud.scales, cloud.rotations)
    ):
        pointcloud.points[index].co = position
        color_attribute.data[index].vector = color
        scale_attribute.data[index].vector = scale
        rotation_attribute.data[index].value = rotation
    obj = bpy.data.objects.new(name, pointcloud)
    collection.objects.link(obj)
    obj["ml_sharp_gaussian_splat"] = True
    obj["gaussian_count"] = len(cloud.positions)
    return obj


def import_ply(path: Path, collection: bpy.types.Collection) -> bpy.types.Object:
    """Import a Gaussian PLY through Blender's native PLY importer."""
    before = set(bpy.data.objects)
    result = bpy.ops.wm.ply_import(filepath=str(path), import_attributes=True)
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender could not import Gaussian PLY: {path}")
    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        raise RuntimeError(f"Blender imported no object from Gaussian PLY: {path}")
    obj = imported[-1]
    for linked_collection in tuple(obj.users_collection):
        linked_collection.objects.unlink(obj)
    collection.objects.link(obj)
    obj.name = path.stem
    obj["ml_sharp_gaussian_splat"] = True
    obj["gaussian_count"] = len(obj.data.points) if obj.type == "POINTCLOUD" else 0
    obj["source_ply"] = str(path)
    return obj


def _prepare_import(operator: Any, context: bpy.types.Context, paths: tuple[Path, ...]) -> None:
    """Initialize shared incremental-import state for an operator."""
    operator._import_paths = paths
    operator._import_index = 0
    operator._import_collection = get_splat_collection()
    context.scene.ml_sharp_current = 0
    context.scene.ml_sharp_total = len(paths)
    _set_progress(context, 0.92, f"Importing 0/{len(paths)} splat frame(s)", 0, len(paths))


def _advance_import(operator: Any, context: bpy.types.Context) -> set[str] | None:
    """Import one PLY and return an operator result when the job is complete."""
    paths = operator._import_paths
    collection = operator._import_collection
    assert paths is not None and collection is not None
    try:
        import_ply(paths[operator._import_index], collection)
    except Exception as error:  # noqa: BLE001 - report malformed output in UI.
        _set_progress(context, 0.0, "Import failed")
        operator.report({"ERROR"}, str(error))
        return {"CANCELLED"}
    operator._import_index += 1
    total = len(paths)
    fraction = operator._import_index / total if total else 1.0
    _set_progress(
        context,
        0.92 + 0.08 * fraction,
        f"Importing {operator._import_index}/{total} splat frame(s)",
        operator._import_index,
        total,
    )
    if operator._import_index < total:
        return None
    _set_progress(context, 1.0, f"Imported {total} splat frame(s)", total, total)
    return {"FINISHED"}


class SHARP_OT_generate(bpy.types.Operator):
    """Run frame extraction and ML-Sharp inference without blocking Blender."""

    bl_idname = "ml_sharp.generate"
    bl_label = "Generate Gaussian Splats"
    bl_options = {"REGISTER"}

    _timer: Any
    _queue: queue.Queue[tuple[str, Any]]
    _import_paths: tuple[Path, ...] | None = None
    _import_index: int = 0
    _import_collection: bpy.types.Collection | None = None

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        input_path = Path(scene.ml_sharp_input_path).expanduser()
        output_path = Path(scene.ml_sharp_output_path).expanduser()
        if not input_path.exists():
            self.report({"ERROR"}, f"Input does not exist: {input_path}")
            return {"CANCELLED"}
        if input_path.is_dir() and not any(input_path.iterdir()):
            self.report({"ERROR"}, f"Input directory is empty: {input_path}")
            return {"CANCELLED"}
        if not scene.ml_sharp_output_path.strip():
            self.report({"ERROR"}, "Choose an output directory")
            return {"CANCELLED"}

        checkpoint = (
            Path(scene.ml_sharp_checkpoint_path).expanduser()
            if scene.ml_sharp_checkpoint_path.strip()
            else None
        )
        addon = context.preferences.addons.get(ADDON_ID)
        preferences = addon.preferences if addon is not None else None
        sharp_executable = preferences.sharp_executable if preferences else ""
        venv_path = (
            Path(preferences.venv_path).expanduser()
            if preferences and preferences.venv_path.strip()
            else None
        )
        ffmpeg_executable = preferences.ffmpeg_executable if preferences else ""
        video_fps = scene.ml_sharp_video_fps
        device = scene.ml_sharp_device
        self._queue = queue.Queue()
        self._import_paths = None
        self._import_index = 0
        scene.ml_sharp_log = ""
        scene.ml_sharp_current = 0
        scene.ml_sharp_total = 0
        _set_progress(context, 0.0, "Starting ML-Sharp")

        def worker() -> None:
            try:
                result = run_pipeline(
                    input_path=input_path,
                    output_dir=output_path,
                    sharp_executable=sharp_executable,
                    ffmpeg_executable=ffmpeg_executable,
                    fps=video_fps,
                    checkpoint_path=checkpoint,
                    device=device,
                    log=lambda line: self._queue.put(("log", line)),
                    venv_path=venv_path,
                    progress=lambda value, phase: self._queue.put(
                        ("progress", (value, phase))
                    ),
                )
                self._queue.put(("done", result))
            except Exception as error:  # noqa: BLE001 - report worker errors in Blender UI.
                self._queue.put(("error", str(error)))

        threading.Thread(target=worker, name="ml-sharp-inference", daemon=True).start()
        self._timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self._import_paths is not None:
            result = _advance_import(self, context)
            if result is not None:
                return self._finish(context, result)
            return {"RUNNING_MODAL"}
        while True:
            try:
                message, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if message == "log":
                _set_log(context, str(payload))
            elif message == "progress":
                value, phase = payload
                _set_progress(context, value, phase)
            elif message == "error":
                _set_progress(context, 0.0, "Failed")
                self.report({"ERROR"}, str(payload))
                return self._finish(context, {"CANCELLED"})
            elif message == "done":
                _prepare_import(self, context, tuple(payload.ply_paths))
                result = _advance_import(self, context)
                if result is not None:
                    return self._finish(context, result)
        return {"RUNNING_MODAL"}

    def _finish(self, context: bpy.types.Context, result: set[str]) -> set[str]:
        context.window_manager.event_timer_remove(self._timer)
        _tag_redraw()
        return result


class SHARP_OT_import(bpy.types.Operator):
    """Import existing PLY outputs without blocking Blender between files."""

    bl_idname = "ml_sharp.import_outputs"
    bl_label = "Import Existing Splats"

    _timer: Any
    _import_paths: tuple[Path, ...] | None = None
    _import_index: int = 0
    _import_collection: bpy.types.Collection | None = None

    def execute(self, context: bpy.types.Context) -> set[str]:
        output_path = Path(context.scene.ml_sharp_output_path).expanduser() / "splats"
        paths = tuple(sorted(output_path.glob("*.ply"), key=lambda path: path.name.lower()))
        if not paths:
            self.report({"ERROR"}, f"No PLY files found in {output_path}")
            return {"CANCELLED"}
        _prepare_import(self, context, paths)
        context.scene.ml_sharp_log = ""
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        result = _advance_import(self, context)
        if result is not None:
            return self._finish(context, result)
        return {"RUNNING_MODAL"}

    def _finish(self, context: bpy.types.Context, result: set[str]) -> set[str]:
        context.window_manager.event_timer_remove(self._timer)
        _tag_redraw()
        return result


class SHARP_OT_align_centroids(bpy.types.Operator):
    """Translate selected splat objects so their centroids match the active object."""

    bl_idname = "ml_sharp.align_centroids"
    bl_label = "Align Selected to Active (Centroid)"

    def execute(self, context: bpy.types.Context) -> set[str]:
        active = context.view_layer.objects.active
        selected = [obj for obj in context.selected_objects if _is_splat(obj)]
        if active is None or not _is_splat(active) or len(selected) < 2:
            self.report({"ERROR"}, "Select at least two splats and make the target active")
            return {"CANCELLED"}
        target_center = Vector(centroid(_world_positions(active)))
        for obj in selected:
            if obj == active:
                continue
            source_center = Vector(centroid(_world_positions(obj)))
            obj.location += target_center - source_center
        self.report({"INFO"}, f"Aligned {len(selected) - 1} splat(s) by centroid")
        return {"FINISHED"}


class SHARP_OT_merge(bpy.types.Operator):
    """Merge selected Gaussian splats into one world-space object."""

    bl_idname = "ml_sharp.merge_selected"
    bl_label = "Merge Selected Splats"

    def execute(self, context: bpy.types.Context) -> set[str]:
        selected = [obj for obj in context.selected_objects if _is_splat(obj)]
        if len(selected) < 2:
            self.report({"ERROR"}, "Select at least two Gaussian splat objects")
            return {"CANCELLED"}
        cloud = merge_clouds(_cloud_from_object(obj) for obj in selected)
        collection = context.collection or context.scene.collection
        merged = create_pointcloud_object(cloud, "SHARP_Merged", collection)
        for obj in selected:
            bpy.data.objects.remove(obj, do_unlink=True)
        context.view_layer.objects.active = merged
        merged.select_set(True)
        self.report({"INFO"}, f"Merged {len(selected)} splats ({len(cloud.positions)} points)")
        return {"FINISHED"}


def get_splat_collection() -> bpy.types.Collection:
    """Return the collection used for imported Gaussian splats."""
    collection = bpy.data.collections.get("ML-Sharp Splats")
    if collection is None:
        collection = bpy.data.collections.new("ML-Sharp Splats")
        bpy.context.scene.collection.children.link(collection)
    return collection


def import_outputs(paths: tuple[Path, ...]) -> int:
    collection = get_splat_collection()
    imported = 0
    for path in paths:
        import_ply(path, collection)
        imported += 1
    return imported


class SHARP_PT_panel(bpy.types.Panel):
    bl_label = "ML-Sharp Gaussian Splats"
    bl_idname = "SHARP_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ML-Sharp"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        input_row = layout.row(align=True)
        input_row.prop(scene, "ml_sharp_input_path", text="Video or frames")
        input_row.operator(SHARP_OT_select_input_file.bl_idname, text="", icon="FILE")
        input_row.operator(SHARP_OT_select_input_folder.bl_idname, text="", icon="FILE_FOLDER")
        output_row = layout.row(align=True)
        output_row.prop(scene, "ml_sharp_output_path", text="Output")
        output_row.prop(scene, "ml_sharp_output_auto", text="Auto", toggle=True)
        layout.prop(scene, "ml_sharp_video_fps", text="Video FPS")
        layout.prop(scene, "ml_sharp_device", text="Device")
        layout.prop(scene, "ml_sharp_checkpoint_path", text="Checkpoint (optional)")
        layout.label(text="Executable overrides: Preferences > Add-ons > ML-Sharp")
        layout.operator(SHARP_OT_generate.bl_idname, icon="RENDER_STILL")
        layout.operator(SHARP_OT_import.bl_idname, icon="IMPORT")
        layout.separator()
        layout.operator(SHARP_OT_align_centroids.bl_idname, icon="CONSTRAINT")
        layout.operator(SHARP_OT_merge.bl_idname, icon="AUTOMERGE_ON")
        progress_box = layout.box()
        progress_box.prop(
            scene,
            "ml_sharp_progress",
            text=scene.ml_sharp_phase,
            slider=True,
        )
        if scene.ml_sharp_total:
            progress_box.label(
                text=f"Files: {scene.ml_sharp_current}/{scene.ml_sharp_total}"
            )
        if scene.ml_sharp_log:
            progress_box.label(text=f"Log: {scene.ml_sharp_log}")


CLASSES = (
    SHARP_AddonPreferences,
    SHARP_OT_select_input_file,
    SHARP_OT_select_input_folder,
    SHARP_OT_generate,
    SHARP_OT_import,
    SHARP_OT_align_centroids,
    SHARP_OT_merge,
    SHARP_PT_panel,
)


def register_properties() -> None:
    bpy.types.Scene.ml_sharp_input_path = bpy.props.StringProperty(
        name="Input",
        description="A video file or a directory of frames",
        default="",
        subtype="NONE",
        update=_update_input_path,
    )
    bpy.types.Scene.ml_sharp_output_path = bpy.props.StringProperty(
        name="Output",
        description="Working directory for extracted frames and PLY files",
        default="",
        subtype="DIR_PATH",
        update=_update_output_path,
    )
    bpy.types.Scene.ml_sharp_output_auto = bpy.props.BoolProperty(
        name="Auto output",
        description="Keep output beside the selected input",
        default=True,
        update=_update_output_auto,
    )
    bpy.types.Scene.ml_sharp_checkpoint_path = bpy.props.StringProperty(
        name="Checkpoint",
        description="Optional local SHARP checkpoint",
        default="",
        subtype="FILE_PATH",
    )
    bpy.types.Scene.ml_sharp_video_fps = bpy.props.FloatProperty(
        name="Video FPS",
        description="Frames per second extracted from a video",
        default=8.0,
        min=0.1,
    )
    bpy.types.Scene.ml_sharp_device = bpy.props.EnumProperty(
        name="Device",
        items=(
            ("default", "Default", "Auto-select CUDA, MPS, or CPU"),
            ("cuda", "CUDA", ""),
            ("mps", "MPS", ""),
            ("cpu", "CPU", ""),
        ),
        default="default",
    )
    bpy.types.Scene.ml_sharp_phase = bpy.props.StringProperty(name="Phase", default="Idle")
    bpy.types.Scene.ml_sharp_log = bpy.props.StringProperty(name="Latest log", default="")
    bpy.types.Scene.ml_sharp_progress = bpy.props.FloatProperty(
        name="Progress", default=0.0, min=0.0, max=100.0, subtype="PERCENTAGE"
    )
    bpy.types.Scene.ml_sharp_current = bpy.props.IntProperty(name="Current file", default=0)
    bpy.types.Scene.ml_sharp_total = bpy.props.IntProperty(name="Total files", default=0)


def unregister_properties() -> None:
    for name in (
        "ml_sharp_input_path",
        "ml_sharp_output_path",
        "ml_sharp_output_auto",
        "ml_sharp_checkpoint_path",
        "ml_sharp_video_fps",
        "ml_sharp_device",
        "ml_sharp_phase",
        "ml_sharp_log",
        "ml_sharp_progress",
        "ml_sharp_current",
        "ml_sharp_total",
    ):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
