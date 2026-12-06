# Copyright (C) 2026 Kris Scott
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apply a pose or animation saved by manikin to a Rigify-generated rig.

Install from Blender: Edit > Preferences > Add-ons > Install from Disk.
Then select the generated rig and use File > Import > manikin pose (.json) or
manikin animation (.json).

Each pose bone stores a direction and a twist reference in character space
(+X the character's left, -Y forward, +Z up), read here as the rig's armature
space. For every bone, the add-on builds the same frame from the rig's own rest
pose, and rotates the matching FK control by the difference. The rig keeps its
own proportions, rest pose, and bone roll.

An animation is a pose per video frame, plus the pelvis's movement. The add-on
keys every Nth scene frame, and moves the `torso` control by the pelvis's
movement scaled from the subject's leg length to the rig's.
"""

import json
import math
from pathlib import Path
from typing import Any

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector

bl_info = {
    "name": "manikin pose importer",
    "author": "manikin",
    "version": (1, 1, 0),
    "blender": (4, 2, 0),
    "location": "File > Import > manikin pose / manikin animation (.json)",
    "description": "Apply a pose or animation captured by manikin to a Rigify rig",
    "category": "Import-Export",
}

POSE_FORMAT = "manikin-pose"
POSE_FORMAT_VERSION = 1
ANIMATION_FORMAT = "manikin-animation"
ANIMATION_FORMAT_VERSION = 1

# Control moved by an animation's root motion.
ROOT_CONTROL = "torso"
# Bones whose lengths give the rig's leg length, per side.
LEG_BONES = ("ORG-thigh", "ORG-shin")

# Pose bone -> (FK control, first and last bone of the span that shows the body
# part). The span's first bone also carries its twist. The pelvis has no span:
# its rest direction is up, and the control carries its twist.
#
# Spine ORG bones are rigidly parented to tweak bones, while the visible spine is
# the DEF chain stretched between tweaks, so the spine is measured on DEF bones.
_TORSO: dict[str, tuple[str, tuple[str, str] | None]] = {
    "pelvis": ("torso", None),
    "spine_0": ("spine_fk", ("DEF-spine", "DEF-spine")),
    "spine_1": ("spine_fk.001", ("DEF-spine.001", "DEF-spine.001")),
    "spine_2": ("spine_fk.002", ("DEF-spine.002", "DEF-spine.002")),
    "spine_3": ("spine_fk.003", ("DEF-spine.003", "DEF-spine.003")),
    "neck": ("neck", ("ORG-spine.004", "ORG-spine.005")),
    "head": ("head", ("ORG-spine.006", "ORG-spine.006")),
}
_LIMB_CONTROLS = {
    "shoulder": "shoulder",
    "upper_arm": "upper_arm_fk",
    "forearm": "forearm_fk",
    "hand": "hand_fk",
    "thigh": "thigh_fk",
    "shin": "shin_fk",
    "foot": "foot_fk",
    "toe": "toe_fk",
}
CONTROLS: dict[str, tuple[str, tuple[str, str] | None]] = {
    **_TORSO,
    **{
        f"{bone}.{side}": (f"{control}.{side}", (f"ORG-{bone}.{side}",) * 2)
        for side in ("L", "R")
        for bone, control in _LIMB_CONTROLS.items()
    },
}

# Bones holding Rigify's IK/FK switch; 1.0 is FK.
IK_FK_HOLDERS = (
    "upper_arm_parent.L",
    "upper_arm_parent.R",
    "thigh_parent.L",
    "thigh_parent.R",
)

_AXES = {"forward": Vector((0.0, -1.0, 0.0)), "up": Vector((0.0, 0.0, 1.0))}


class PoseError(Exception):
    """A problem with the pose file or the rig, shown to the user."""


def load_pose_file(path: Path) -> dict[str, Any]:
    document = _load_document(path, POSE_FORMAT, POSE_FORMAT_VERSION, kind="pose")
    _check_bones(document.get("bones"), where=str(path))
    return document


def load_animation_file(path: Path) -> dict[str, Any]:
    document = _load_document(
        path, ANIMATION_FORMAT, ANIMATION_FORMAT_VERSION, kind="animation"
    )
    fps, leg = document.get("fps"), document.get("leg_length")
    if not (_number(fps) and fps > 0 and _number(leg) and leg > 0):
        raise PoseError(f"{path} has an invalid fps or leg_length")
    frames = document.get("frames")
    if not isinstance(frames, list) or not frames:
        raise PoseError(f"{path} has no frames")
    for index, frame in enumerate(frames):
        where = f"{path}, frame {index}"
        if not isinstance(frame, dict) or not _number(frame.get("time")):
            raise PoseError(f"{where} is invalid")
        pose = frame.get("pose")
        if pose is None:
            continue
        if not isinstance(pose, dict) or not _valid_vector(
            pose.get("root"), nonzero=False
        ):
            raise PoseError(f"{where} has an invalid root")
        _check_bones(pose.get("bones"), where=where)
    if all(frame["pose"] is None for frame in frames):
        raise PoseError(f"{path} has no poses")
    return document


def _load_document(path: Path, kind_format: str, version: int, *, kind: str) -> Any:
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise PoseError(f"Cannot read {path}: {e}") from e
    if not isinstance(document, dict) or document.get("format") != kind_format:
        raise PoseError(f"{path} is not a manikin {kind} file")
    found = document.get("version")
    if found != version:
        raise PoseError(
            f"{path} uses {kind} format version {found}, but this add-on reads "
            f"version {version}. Run `manikin blender-script` from the "
            f"manikin that saved it (version {document.get('manikin_version')}) "
            "and reinstall the add-on."
        )
    return document


def _check_bones(bones: Any, *, where: str) -> None:
    if not isinstance(bones, dict):
        raise PoseError(f"{where} has no bones")
    missing = sorted(set(CONTROLS) - set(bones))
    if missing:
        raise PoseError(f"{where} is missing bones: {', '.join(missing)}")
    for bone in CONTROLS:
        if not _valid_bone(bones[bone]):
            raise PoseError(f"{where} has an invalid entry for bone {bone}")


def _number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # An integer too large for a float.
        return False


def _valid_vector(value: Any, *, nonzero: bool = True) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(_number(v) for v in value)
        and (not nonzero or any(v != 0 for v in value))
    )


def _valid_bone(spec: Any) -> bool:
    axis = spec.get("reference_axis") if isinstance(spec, dict) else None
    return (
        isinstance(spec, dict)
        and _valid_vector(spec.get("direction"))
        and _valid_vector(spec.get("reference"))
        and isinstance(axis, str)
        and axis in _AXES
    )


def apply_pose(
    rig: bpy.types.Object, document: dict[str, Any], *, insert_keyframe: bool
) -> dict[str, float]:
    """Pose the rig's FK controls; return each bone's remaining error in degrees.

    Each control starts from its rest rotation and is rotated by the difference
    between where its bone points and where it should point, repeated until the
    bones settle. Rigify moves some bones (such as the middle of the spine)
    through tweak bones rather than rigidly, so a single step is not always
    exact. Starting from rest matters: from some other poses, the coupled spine
    controls settle on a wrong twist.
    """
    _check_rig(rig)
    targets = {
        bone: _Target(rig, bone, spec)
        for bone, spec in document["bones"].items()
        if bone in CONTROLS
    }
    for target in targets.values():
        _reset_rotation(rig.pose.bones[target.control])

    for holder in IK_FK_HOLDERS:
        pose_bone = rig.pose.bones.get(holder)
        if pose_bone is not None and "IK_FK" in pose_bone:
            pose_bone["IK_FK"] = 1.0
            if insert_keyframe:
                pose_bone.keyframe_insert(data_path='["IK_FK"]')
    bpy.context.view_layer.update()

    # Parents first, so each control's parent is already close to its final pose.
    def depth(target: _Target) -> int:
        return len(rig.pose.bones[target.control].parent_recursive)

    ordered = sorted(targets.values(), key=depth)
    for _ in range(_MAX_PASSES):
        worst = 0.0
        for target in ordered:
            correction = target.frame @ target.current_frame(rig).transposed()
            angle = correction.to_quaternion().angle
            worst = max(worst, angle)
            if angle > _TOLERANCE:
                pose_bone = rig.pose.bones[target.control]
                _set_rotation(rig, pose_bone, correction @ pose_bone.matrix.to_3x3())
                bpy.context.view_layer.update()
        if worst <= _TOLERANCE:
            break

    if insert_keyframe:
        for target in ordered:
            pose_bone = rig.pose.bones[target.control]
            pose_bone.keyframe_insert(data_path=_rotation_path(pose_bone))

    return {
        bone: math.degrees(
            (target.frame @ target.current_frame(rig).transposed())
            .to_quaternion()
            .angle
        )
        for bone, target in targets.items()
    }


_MAX_PASSES = 8
_TOLERANCE = math.radians(0.05)


def apply_animation(
    rig: bpy.types.Object,
    document: dict[str, Any],
    *,
    start_frame: int,
    key_step: int,
    root_motion: bool,
) -> tuple[list[int], float]:
    """Key every `key_step`-th scene frame from `start_frame`, and the last one.

    Scene frames take the nearest video frame's pose; frames without a pose are
    skipped, so Blender interpolates across them. Returns the keyed scene frames
    and the largest remaining bone error in degrees.
    """
    _check_rig(rig)
    scene = bpy.context.scene
    scene_fps = scene.render.fps / scene.render.fps_base
    frames = document["frames"]
    video_fps = document["fps"]
    last = round(frames[-1]["time"] * scene_fps)
    offsets = list(range(0, last + 1, key_step))
    if offsets[-1] != last:
        offsets.append(last)
    scale = _leg_length(rig) / document["leg_length"]

    keyed: list[int] = []
    worst = 0.0
    for offset in offsets:
        index = min(len(frames) - 1, round(offset / scene_fps * video_fps))
        pose = frames[index]["pose"]
        if pose is None:
            continue
        scene.frame_set(start_frame + offset)
        if root_motion:
            _move_root(rig, Vector(pose["root"]) * scale)
        errors = apply_pose(rig, pose, insert_keyframe=True)
        worst = max(worst, *errors.values())
        keyed.append(start_frame + offset)

    if not keyed:
        raise PoseError("No poses fall on the keyed frames; use a smaller key step")
    scene.frame_end = max(scene.frame_end, start_frame + last)
    scene.frame_set(start_frame)
    return keyed, worst


def _leg_length(rig: bpy.types.Object) -> float:
    bones = rig.data.bones
    return (
        sum(bones[f"{name}.{side}"].length for name in LEG_BONES for side in "LR") / 2
    )


def _move_root(rig: bpy.types.Object, offset: Vector) -> None:
    """Key the root control `offset` from its rest position, in armature space."""
    pose_bone = rig.pose.bones[ROOT_CONTROL]
    target = pose_bone.matrix.copy()
    target.translation = rig.data.bones[ROOT_CONTROL].head_local + offset
    local = rig.convert_space(
        pose_bone=pose_bone, matrix=target, from_space="POSE", to_space="LOCAL"
    )
    pose_bone.location = local.to_translation()
    pose_bone.keyframe_insert(data_path="location")
    bpy.context.view_layer.update()


class _Target:
    """Where one pose bone should point, and how to measure where it points now."""

    def __init__(self, rig: bpy.types.Object, bone: str, spec: dict[str, Any]):
        self.control, self.span = CONTROLS[bone]
        self.frame = _frame(_vector(spec["direction"]), _vector(spec["reference"]))
        # Catches values Blender's single-precision vectors turn into inf or 0,
        # and a reference parallel to its direction.
        finite = all(math.isfinite(v) for column in self.frame.col for v in column)
        if not finite or abs(self.frame.determinant() - 1.0) > 1e-3:
            raise PoseError(f"The pose has an unusable direction for bone {bone}")
        self.rest_direction = _rest_direction(rig, self.span)
        axis = _AXES[spec["reference_axis"]]
        self.rest_reference = _perpendicular(axis, self.rest_direction, bone=bone)
        # The bone whose rotation carries the twist: the span's first ORG bone,
        # or the control itself for the pelvis.
        self.measured = self.span[0] if self.span else self.control

    def current_frame(self, rig: bpy.types.Object) -> Matrix:
        rest = rig.data.bones[self.measured].matrix_local.to_3x3()
        rotation = rig.pose.bones[self.measured].matrix.to_3x3() @ rest.inverted()
        if self.span is None:
            direction = rotation @ self.rest_direction
        else:
            first, last = self.span
            direction = rig.pose.bones[last].tail - rig.pose.bones[first].head
        return _frame(direction, rotation @ self.rest_reference)


def _check_rig(rig: bpy.types.Object | None) -> None:
    if rig is None or rig.type != "ARMATURE" or "rig_id" not in rig.data:
        raise PoseError("Select a Rigify-generated rig (not the metarig) first")
    names = (
        {control for control, _ in CONTROLS.values()}
        | {name for _, span in CONTROLS.values() if span for name in span}
        | {f"{name}.{side}" for name in LEG_BONES for side in "LR"}
    )
    missing = sorted(name for name in names if name not in rig.pose.bones)
    if missing:
        raise PoseError(
            "The rig is missing bones from Rigify's human metarig: "
            + ", ".join(missing)
        )


def _rest_direction(rig: bpy.types.Object, span: tuple[str, str] | None) -> Vector:
    if span is None:
        return _AXES["up"].copy()
    first, last = span
    bones = rig.data.bones
    return (bones[last].tail_local - bones[first].head_local).normalized()


def _set_rotation(
    rig: bpy.types.Object, pose_bone: bpy.types.PoseBone, rotation: Matrix
) -> None:
    """Give `pose_bone` this armature-space rotation, keeping its position."""
    target = Matrix.Translation(pose_bone.matrix.translation) @ rotation.to_4x4()
    local = rig.convert_space(
        pose_bone=pose_bone, matrix=target, from_space="POSE", to_space="LOCAL"
    )
    quaternion = local.to_quaternion()
    mode = pose_bone.rotation_mode
    if mode == "QUATERNION":
        if pose_bone.rotation_quaternion.dot(quaternion) < 0:
            quaternion.negate()
        pose_bone.rotation_quaternion = quaternion
    elif mode == "AXIS_ANGLE":
        axis, angle = quaternion.to_axis_angle()
        pose_bone.rotation_axis_angle = (angle, *axis)
    else:
        pose_bone.rotation_euler = quaternion.to_euler(mode, pose_bone.rotation_euler)


def _reset_rotation(pose_bone: bpy.types.PoseBone) -> None:
    pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    pose_bone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
    pose_bone.rotation_euler = (0.0, 0.0, 0.0)


def _rotation_path(pose_bone: bpy.types.PoseBone) -> str:
    if pose_bone.rotation_mode == "QUATERNION":
        return "rotation_quaternion"
    if pose_bone.rotation_mode == "AXIS_ANGLE":
        return "rotation_axis_angle"
    return "rotation_euler"


def _frame(direction: Vector, reference: Vector) -> Matrix:
    """Orthonormal basis: direction, reference made perpendicular, their cross."""
    d = direction.normalized()
    r = (reference - reference.dot(d) * d).normalized()
    return Matrix((d, r, d.cross(r))).transposed()


def _perpendicular(v: Vector, direction: Vector, *, bone: str) -> Vector:
    result = v - v.dot(direction) * direction
    if result.length < 1e-3:
        raise PoseError(f"The rig's {bone} rest direction is parallel to its axis")
    return result.normalized()


def _vector(values: Any) -> Vector:
    return Vector([float(v) for v in values])


class IMPORT_OT_manikin_pose(bpy.types.Operator, ImportHelper):
    """Apply a manikin pose to the selected Rigify rig"""

    bl_idname = "import_anim.manikin_pose"
    bl_label = "Import manikin pose"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})  # type: ignore
    insert_keyframe: BoolProperty(  # type: ignore
        name="Insert keyframe",
        description="Key the posed controls and IK/FK switches on the current frame",
        default=False,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            document = load_pose_file(Path(self.filepath))
            errors = apply_pose(
                context.active_object, document, insert_keyframe=self.insert_keyframe
            )
        except PoseError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        worst = max(errors, key=errors.__getitem__)
        self.report(
            {"INFO"},
            f"Posed {len(errors)} bones; largest remaining error "
            f"{errors[worst]:.1f}° ({worst})",
        )
        return {"FINISHED"}


class IMPORT_OT_manikin_animation(bpy.types.Operator, ImportHelper):
    """Key a manikin animation on the selected Rigify rig from the current frame"""

    bl_idname = "import_anim.manikin_animation"
    bl_label = "Import manikin animation"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})  # type: ignore
    key_step: IntProperty(  # type: ignore
        name="Key every N frames",
        description="Scene frames between keys; Blender interpolates between them",
        default=4,
        min=1,
    )
    root_motion: BoolProperty(  # type: ignore
        name="Root motion",
        description=(
            "Move the torso control as the subject moved, scaled to the rig's "
            "leg length. Assumes the camera did not move"
        ),
        default=True,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            document = load_animation_file(Path(self.filepath))
            keyed, worst = apply_animation(
                context.active_object,
                document,
                start_frame=context.scene.frame_current,
                key_step=self.key_step,
                root_motion=self.root_motion,
            )
        except PoseError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Keyed {len(keyed)} poses on frames {keyed[0]}-{keyed[-1]}; "
            f"largest remaining error {worst:.1f}°",
        )
        return {"FINISHED"}


_OPERATORS = (
    (IMPORT_OT_manikin_pose, "manikin pose (.json)"),
    (IMPORT_OT_manikin_animation, "manikin animation (.json)"),
)


def _menu(self: bpy.types.Menu, _: bpy.types.Context) -> None:
    for operator, text in _OPERATORS:
        self.layout.operator(operator.bl_idname, text=text)


def register() -> None:
    for operator, _ in _OPERATORS:
        bpy.utils.register_class(operator)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    for operator, _ in reversed(_OPERATORS):
        bpy.utils.unregister_class(operator)
