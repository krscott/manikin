"""Animations: the poses estimated from each frame of a clip.

A still pose faces -Y with the pelvis at the origin. An animation keeps the
subject's turns and movement instead. It starts facing -Y, and later poses turn
as the subject turned. Horizontally, the root moves as the subject moved from the
first pose. Vertically, it is the hips' height above the ground relative to the
subject's standing height, so a clip that starts crouched stays on the ground.
This assumes a static, level camera, so the ground is at a fixed height relative
to it.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from manikin.mhr import rotation_z
from manikin.pose import (
    Bone,
    BoneFrame,
    Joint,
    Pose,
    Vec3,
    bones_json,
    out_of_frame_joints,
    preview_edges,
)

ANIMATION_FORMAT = "manikin-animation"
ANIMATION_FORMAT_VERSION = 1


@dataclass(frozen=True, kw_only=True)
class Animation:
    fps: float
    # One entry per clip frame, at time index / fps; None where no person was found.
    frames: Sequence[Pose | None]


@dataclass(frozen=True, kw_only=True)
class AnimatedPose:
    """A pose turned and moved relative to the animation's first pose."""

    bones: Mapping[Bone, BoneFrame]
    # Meters: X and Y from the pelvis's position in the first pose, and Z from
    # the hips' standing height above the ground.
    root: Vec3
    # Joint positions including `root`, for previews.
    joints: Mapping[Joint, Vec3]


def first_pose(animation: Animation) -> Pose | None:
    return next((pose for pose in animation.frames if pose is not None), None)


def animated_poses(animation: Animation) -> list[AnimatedPose | None]:
    first = first_pose(animation)
    if first is None:
        return [None] * len(animation.frames)
    # Undo the first pose's facing, so the animation starts facing -Y.
    to_start = rotation_z(-first.facing)
    origin = np.array(first.position)
    ground = _ground(animation)
    standing = leg_length(animation) + _ankle_height(animation, ground)

    def animate(pose: Pose) -> AnimatedPose:
        turn = rotation_z(pose.facing - first.facing)
        x, y, _ = to_start @ (np.array(pose.position) - origin)
        root = np.array([x, y, _height(pose, _HIPS) - ground - standing])
        return AnimatedPose(
            bones={
                bone: BoneFrame(
                    direction=_vec3(turn @ frame.direction),
                    reference=_vec3(turn @ frame.reference),
                )
                for bone, frame in pose.bones.items()
            },
            root=_vec3(root),
            joints={
                joint: _vec3(turn @ position + root)
                for joint, position in pose.joints.items()
            },
        )

    return [None if pose is None else animate(pose) for pose in animation.frames]


_HIPS = (Joint.HIP_L, Joint.HIP_R)
_ANKLES = (Joint.ANKLE_L, Joint.ANKLE_R)
_FEET = (*_ANKLES, Joint.BALL_L, Joint.BALL_R, Joint.TOE_TIP_L, Joint.TOE_TIP_R)


def _poses(animation: Animation) -> list[Pose]:
    return [pose for pose in animation.frames if pose is not None]


def _height(pose: Pose, joints: tuple[Joint, ...], *, lowest: bool = False) -> float:
    """Height relative to the camera of the joints' mean, or of the lowest one."""
    heights = [pose.joints[joint][2] for joint in joints]
    relative = min(heights) if lowest else sum(heights) / len(heights)
    return pose.position[2] + relative


def _ground(animation: Animation) -> float:
    """Height of the ground relative to the camera.

    Feet touch the ground in most clips, so the lowest foot points over the clip
    mark it. A low percentile ignores a few frames with misplaced feet.
    """
    lowest = [_height(pose, _FEET, lowest=True) for pose in _poses(animation)]
    return float(np.percentile(lowest, 5))


def _ankle_height(animation: Animation, ground: float) -> float:
    """The subject's typical ankle height above the ground with a foot down."""
    return statistics.median(
        _height(pose, _ANKLES, lowest=True) - ground for pose in _poses(animation)
    )


def leg_length(animation: Animation) -> float:
    """The subject's median hip-to-ankle length along the leg, in meters."""
    lengths = [
        _distance(pose.joints[hip], pose.joints[knee])
        + _distance(pose.joints[knee], pose.joints[ankle])
        for pose in animation.frames
        if pose is not None
        for hip, knee, ankle in (
            (Joint.HIP_L, Joint.KNEE_L, Joint.ANKLE_L),
            (Joint.HIP_R, Joint.KNEE_R, Joint.ANKLE_R),
        )
    ]
    return statistics.median(lengths)


def animation_file(
    animation: Animation, *, backend: str, manikin_version: str
) -> dict[str, Any]:
    """The JSON document saved as `animation.json`.

    Requires at least one pose.
    """
    return {
        "format": ANIMATION_FORMAT,
        "version": ANIMATION_FORMAT_VERSION,
        "manikin_version": manikin_version,
        "backend": backend,
        "fps": animation.fps,
        "leg_length": round(leg_length(animation), 4),
        "frames": [
            {
                "time": round(index / animation.fps, 4),
                "pose": (
                    None
                    if pose is None
                    else {
                        "root": [round(v, 4) for v in pose.root],
                        "bones": bones_json(pose.bones),
                    }
                ),
            }
            for index, pose in enumerate(animated_poses(animation))
        ],
    }


def preview_json(animation: Animation) -> dict[str, Any]:
    poses = animated_poses(animation)
    missing = sum(pose is None for pose in poses)
    outside = sorted(
        {
            joint.value
            for pose in animation.frames
            if pose is not None
            for joint in out_of_frame_joints(pose)
        }
    )
    warnings: list[str] = []
    if missing:
        warnings.append(f"No person found in {missing} of {len(poses)} frames")
    if outside:
        warnings.append(f"Outside the video in some frames: {', '.join(outside)}")
    first = first_pose(animation)
    return {
        "fps": animation.fps,
        "image_size": list(first.image_size) if first else [0, 0],
        "edges": [[a.value, b.value] for a, b in preview_edges()],
        "warnings": warnings,
        "frames": [
            (
                None
                if animated is None or pose is None
                else {
                    "joints": {
                        j.value: [round(v, 3) for v in p]
                        for j, p in animated.joints.items()
                    },
                    "image_points": {
                        j.value: [round(v, 1) for v in p]
                        for j, p in pose.image_points.items()
                    },
                }
            )
            for animated, pose in zip(poses, animation.frames)
        ],
    }


def _distance(a: Vec3, b: Vec3) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def _vec3(v: Any) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))
