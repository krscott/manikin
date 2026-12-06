"""Runs inside headless Blender for tests/test_blender.py.

Usage: blender -b --factory-startup --python blender_driver.py -- ADDON KIND FILE OUT
Generates a rig from Rigify's human metarig, applies FILE (a pose or animation,
per KIND) through the add-on's import operator, and writes measurements to OUT
as JSON.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    addon_path, kind, file_path, out_path = Path(args[0]), args[1], *map(Path, args[2:])
    bpy.ops.preferences.addon_enable(module="rigify")
    bpy.ops.object.armature_human_metarig_add()
    bpy.ops.pose.rigify_generate()
    rig = next(o for o in bpy.data.objects if "rig_id" in o.data)
    bpy.context.view_layer.objects.active = rig

    spec = importlib.util.spec_from_file_location("manikin_rigify", addon_path)
    assert spec is not None and spec.loader is not None
    addon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(addon)
    addon.register()

    if kind == "pose":
        result = pose(addon, rig, file_path)
    else:
        result = animation(addon, rig, file_path)
    out_path.write_text(json.dumps(result))


def pose(addon: Any, rig: Any, path: Path) -> dict[str, Any]:
    result = bpy.ops.import_anim.manikin_pose(filepath=str(path), insert_keyframe=True)
    document = addon.load_pose_file(path)
    action = rig.animation_data.action if rig.animation_data else None
    return {
        "operator": sorted(result),
        "errors": errors(addon, rig, document["bones"]),
        "ik_fk": {name: rig.pose.bones[name]["IK_FK"] for name in addon.IK_FK_HOLDERS},
        "keyed": (
            action is not None and len(action.fcurves) > 0
            if hasattr(action, "fcurves")
            else action is not None
        ),
    }


def animation(addon: Any, rig: Any, path: Path) -> dict[str, Any]:
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_set(10)
    result = bpy.ops.import_anim.manikin_animation(
        filepath=str(path), key_step=4, root_motion=True
    )
    document = addon.load_animation_file(path)
    frames = document["frames"]
    scale = addon._leg_length(rig) / document["leg_length"]

    # Measure every keyed frame after Blender evaluates the keys, keeping each
    # bone's worst error; and the root at the last keyed frame.
    keyed = keyed_frames(rig)
    worst: dict[str, dict[str, float]] = {}
    for frame in keyed:
        scene.frame_set(frame)
        index = min(len(frames) - 1, round((frame - 10) / 24 * document["fps"]))
        expected = frames[index]["pose"]
        for bone, error in errors(addon, rig, expected["bones"]).items():
            previous = worst.setdefault(bone, error)
            for key, value in error.items():
                previous[key] = max(previous[key], value)
    torso = rig.pose.bones[addon.ROOT_CONTROL]
    moved = torso.head - rig.data.bones[addon.ROOT_CONTROL].head_local
    return {
        "operator": sorted(result),
        "keyed": keyed,
        "frame_end": scene.frame_end,
        "last_time": frames[-1]["time"],
        "root": list(moved),
        "expected_root": [v * scale for v in expected["root"]],
        "errors": worst,
    }


def keyed_frames(rig: Any) -> list[int]:
    """Frames keyed on the root control's location."""
    action = rig.animation_data.action
    # Blender 4.4+ layered actions keep fcurves in channelbags; older ones on the action.
    curves = (
        list(action.fcurves)
        if hasattr(action, "fcurves")
        else [
            curve
            for layer in action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for curve in bag.fcurves
        ]
    )
    path = 'pose.bones["torso"].location'
    points = {
        round(point.co[0])
        for c in curves
        if c.data_path == path
        for point in c.keyframe_points
    }
    return sorted(points)


def errors(addon: Any, rig: Any, bones: dict[str, Any]) -> dict[str, dict[str, float]]:
    result = {}
    for bone, spec in bones.items():
        target = addon._Target(rig, bone, spec)
        current = target.current_frame(rig)
        result[bone] = {
            name: math.degrees(target.frame.col[i].angle(current.col[i], 0.0))
            for i, name in enumerate(("direction", "reference"))
        }
    return result


main()
