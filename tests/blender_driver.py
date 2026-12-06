"""Runs inside headless Blender for tests/test_blender.py.

Usage: blender -b --factory-startup --python blender_driver.py -- ADDON KIND FILE OUT
Generates a rig from Rigify's human metarig, applies FILE through the add-on's
import operator, and writes measurements to OUT as JSON. KIND is `pose`,
`animation` (with the rig's `root` control moved and turned), or `spin` (FILE's
animation turned a full circle).
"""

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix, Vector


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
    elif kind == "animation":
        result = animation(addon, rig, file_path)
    else:
        result = spin(addon, rig, file_path, out_path.with_suffix(".spin.json"))
    out_path.write_text(json.dumps(result))


def pose(addon: Any, rig: Any, path: Path) -> dict[str, Any]:
    result = bpy.ops.import_anim.manikin_pose(filepath=str(path), insert_keyframe=True)
    document = addon.load_pose_file(path)
    return {
        "operator": sorted(result),
        "errors": errors(addon, rig, document["bones"]),
        "ik_fk": {name: rig.pose.bones[name]["IK_FK"] for name in addon.IK_FK_HOLDERS},
        "keyed": bool(addon._fcurves(rig)),
    }


def animation(addon: Any, rig: Any, path: Path) -> dict[str, Any]:
    scene = bpy.context.scene
    scene.render.fps = 24
    # The animation should follow the character's placement.
    root = rig.pose.bones["root"]
    root.matrix = (
        Matrix.Translation((2.0, 1.0, 0.0)) @ Matrix.Rotation(math.radians(90), 4, "Z")
    ) @ root.matrix
    bpy.context.view_layer.update()
    document = addon.load_animation_file(path)
    frames = document["frames"]
    # Importing again at the same frame replaces the first import's keys. With
    # undo, as from the menu, Blender starts from the last import's options.
    scene.frame_set(10)
    import_animation = bpy.ops.import_anim.manikin_animation
    import_animation(
        "EXEC_DEFAULT", True, filepath=str(path), key_step=2, smoothing="off"
    )
    raw_error = root_error(addon, rig, document, smoothing=0.0)
    scene.frame_set(10)
    result = import_animation("EXEC_DEFAULT", True, filepath=str(path), key_step=4)

    # Measure every keyed frame after Blender evaluates the keys, keeping each
    # bone's worst error.
    keyed = keyed_frames(addon, rig)
    worst: dict[str, dict[str, float]] = {}
    for frame in keyed:
        scene.frame_set(frame)
        expected = frames[video_index(document, frame)]
        for bone, error in errors(addon, rig, expected["bones"]).items():
            previous = worst.setdefault(bone, error)
            for key, value in error.items():
                previous[key] = max(previous[key], value)
    return {
        "operator": sorted(result),
        "keyed": keyed,
        "frame_end": scene.frame_end,
        "last_time": (len(frames) - 1) / document["fps"],
        "raw_root_error": raw_error,
        "root_error": root_error(addon, rig, document, document["smoothing"]),
        "errors": worst,
    }


def video_index(document: dict[str, Any], frame: int) -> int:
    """The video frame nearest to a scene frame of `animation`'s import."""
    index = round((frame - 10) / 24 * document["fps"])
    return min(len(document["frames"]) - 1, index)


def root_error(
    addon: Any, rig: Any, document: dict[str, Any], smoothing: float
) -> float:
    """The hips' worst distance, over the keyed frames, from the smoothed root."""
    roots = addon.smoothed_roots(
        [pose and pose["root"] for pose in document["frames"]],
        camera=document["camera"],
        fps=document["fps"],
        seconds=smoothing,
    )
    scale = addon._leg_length(rig) / document["leg_length"]
    rest_hips = addon._hips(rig.data.bones, "head_local")
    placed = root_placement(rig)
    worst = 0.0
    for frame in keyed_frames(addon, rig):
        bpy.context.scene.frame_set(frame)
        root = Vector(roots[video_index(document, frame)])
        target = placed @ (rest_hips + root * scale)
        worst = max(worst, (addon._hips(rig.pose.bones, "head") - target).length)
    return worst


def spin(addon: Any, rig: Any, path: Path, spun: Path) -> dict[str, Any]:
    """Turn every pose about +Z, a full circle over the clip, and import it.

    Returns the largest change in the pelvis's facing between scene frames.
    """
    document = json.loads(path.read_text())
    count = len(document["frames"])
    for index, pose in enumerate(document["frames"]):
        if pose is None:
            continue
        turn = Matrix.Rotation(2 * math.pi * index / (count - 1), 3, "Z")
        for spec in pose["bones"].values():
            for key in ("direction", "reference"):
                spec[key] = list(turn @ Vector(spec[key]))
    spun.write_text(json.dumps(document))

    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_set(1)
    bpy.ops.import_anim.manikin_animation(filepath=str(spun), key_step=4)
    torso = rig.pose.bones[addon.ROOT_CONTROL]
    rest = rig.data.bones[addon.ROOT_CONTROL].matrix_local.to_3x3()
    facings = []
    for frame in range(1, max(keyed_frames(addon, rig)) + 1):
        scene.frame_set(frame)
        turn = torso.matrix.to_3x3() @ rest.inverted()
        forward = turn @ Vector((0, -1, 0))
        facings.append(math.degrees(math.atan2(forward.x, -forward.y)))
    steps = [abs((b - a + 180) % 360 - 180) for a, b in zip(facings, facings[1:])]
    return {"largest_step": max(steps), "total": sum(steps)}


def keyed_frames(addon: Any, rig: Any) -> list[int]:
    """Frames keyed on the root control's location."""
    curves = addon._fcurves(rig)
    path = 'pose.bones["torso"].location'
    points = {
        round(point.co[0])
        for c in curves
        if c.data_path == path
        for point in c.keyframe_points
    }
    return sorted(points)


def root_placement(rig: Any) -> Matrix:
    """How the animator moved Rigify's `root` control from rest."""
    root = rig.pose.bones["root"]
    return root.matrix @ root.bone.matrix_local.inverted()


def errors(addon: Any, rig: Any, bones: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Angles between where each bone points and where `bones`, turned with the
    rig's `root` control, says it should."""
    turn = root_placement(rig).decompose()[1].to_matrix()
    result = {}
    for bone, spec in bones.items():
        target = addon._Target(rig, bone, spec, turn=turn)
        current = target.current_frame(rig)
        result[bone] = {
            name: math.degrees(target.frame.col[i].angle(current.col[i], 0.0))
            for i, name in enumerate(("direction", "reference"))
        }
    return result


main()
