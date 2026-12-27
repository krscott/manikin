"""Animations: the poses estimated from each frame of a clip.

A still pose faces -Y with the pelvis at the origin. An animation keeps the
subject's turns and movement instead. It starts facing -Y, and later poses turn
as the subject turned. The root follows the midpoint of the hip joints, which
legs swing about. Horizontally, it moves as the hips moved from the first pose.
Vertically, it is the hips' height above the ground relative to the subject's
standing height, so a clip that starts crouched stays on the ground.
This assumes a static, level camera, so the ground is at a fixed height relative
to it.

The saved motion is raw. Smoothing is saved beside it as a setting, for the
preview and the Blender add-on to apply.
"""

import math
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

# The Blender add-on can't import manikin, so it has its own copy of these levels
# and of `smoothed_roots`; tests/test_cli.py checks that they match.
# Standard deviations in seconds for `smoothed_roots`.
SMOOTHING_LEVELS = {"off": 0.0, "light": 0.1, "strong": 0.2}


@dataclass(frozen=True, kw_only=True)
class Animation:
    fps: float
    # One entry per clip frame, at time index / fps; None where no person was found.
    frames: Sequence[Pose | None]


@dataclass(frozen=True, kw_only=True)
class AnimatedPose:
    """A pose turned and moved relative to the animation's first pose."""

    bones: Mapping[Bone, BoneFrame]
    # Meters: the hips' midpoint, X and Y from its position in the first pose,
    # and Z from its standing height above the ground.
    root: Vec3
    # Joint positions for previews: X and Y moved with `root`, Z above the ground.
    joints: Mapping[Joint, Vec3]


def first_pose(animation: Animation) -> Pose | None:
    return next((pose for pose in animation.frames if pose is not None), None)


def animated_poses(animation: Animation) -> list[AnimatedPose | None]:
    first = first_pose(animation)
    if first is None:
        return [None] * len(animation.frames)
    # Undo the first pose's facing, so the animation starts facing -Y.
    to_start = rotation_z(-first.facing)
    origin = _hips(first)
    ground = _ground(animation)
    standing = _standing_height(animation)

    def animate(pose: Pose) -> AnimatedPose:
        turn = rotation_z(pose.facing - first.facing)
        hips = _hips(pose)
        x, y, _ = to_start @ (hips - origin)
        height = hips[2] - ground
        # Joints are relative to the pelvis; this puts the hips at (x, y, height).
        offset = np.array([x, y, height]) - turn @ _mean(pose, _HIPS)
        return AnimatedPose(
            bones={
                bone: BoneFrame(
                    direction=_vec3(turn @ frame.direction),
                    reference=_vec3(turn @ frame.reference),
                )
                for bone, frame in pose.bones.items()
            },
            root=(float(x), float(y), float(height - standing)),
            joints={
                joint: _vec3(turn @ position + offset)
                for joint, position in pose.joints.items()
            },
        )

    return [None if pose is None else animate(pose) for pose in animation.frames]


def camera_position(animation: Animation) -> Vec3:
    """Where the camera is in the same axes and from the same origin as `root`.

    Requires at least one pose.
    """
    first = first_pose(animation)
    assert first is not None, "the animation has no poses"
    x, y, _ = rotation_z(-first.facing) @ -_hips(first)
    return (float(x), float(y), -_ground(animation) - _standing_height(animation))


def smoothed_roots(
    roots: Sequence[Sequence[float] | None],
    *,
    camera: Sequence[float],
    fps: float,
    seconds: float,
) -> list[list[float] | None]:
    """Smooth each root's distance from the camera, keeping its line of sight.

    Distance is inferred from apparent size in each frame alone, so it is far
    noisier than the rest of the movement. Each distance is read off a line
    fitted to its neighbors, with Gaussian weights of standard deviation
    `seconds`. Unlike an average, a line doesn't pull the ends of a clip that
    starts or stops mid-movement toward its middle.
    """
    if seconds <= 0:
        return [None if root is None else list(root) for root in roots]
    distances = [None if root is None else math.dist(root, camera) for root in roots]
    reach = math.ceil(4 * seconds * fps)
    result: list[list[float] | None] = []
    for i, root in enumerate(roots):
        if root is None:
            result.append(None)
            continue
        # Weighted sums for a least-squares line through (time from i, distance).
        w0 = w1 = w2 = d0 = d1 = 0.0
        for j in range(max(0, i - reach), min(len(roots), i + reach + 1)):
            distance = distances[j]
            if distance is None:
                continue
            t = (j - i) / fps
            x = t / seconds
            w = math.exp(-x * x / 2)
            w0 += w
            w1 += w * t
            w2 += w * t * t
            d0 += w * distance
            d1 += w * t * distance
        spread = w0 * w2 - w1 * w1
        fitted = (w2 * d0 - w1 * d1) / spread if spread > 0 else d0 / w0
        ratio = fitted / (distances[i] or 1.0)
        result.append([c + (r - c) * ratio for r, c in zip(root, camera)])
    return result


_HIPS = (Joint.HIP_L, Joint.HIP_R)
_ANKLES = (Joint.ANKLE_L, Joint.ANKLE_R)
_FEET = (*_ANKLES, Joint.BALL_L, Joint.BALL_R, Joint.TOE_TIP_L, Joint.TOE_TIP_R)


def _poses(animation: Animation) -> list[Pose]:
    return [pose for pose in animation.frames if pose is not None]


def _mean(pose: Pose, joints: tuple[Joint, ...]) -> np.ndarray:
    """The joints' mean relative to the pelvis, with the pose's facing removed."""
    return np.mean([pose.joints[joint] for joint in joints], axis=0)


def _hips(pose: Pose) -> np.ndarray:
    """The hips' midpoint relative to the camera, in camera-aligned axes."""
    turned = rotation_z(pose.facing) @ _mean(pose, _HIPS)
    hips: np.ndarray = np.array(pose.position) + turned
    return hips


def _lowest(pose: Pose, joints: tuple[Joint, ...]) -> float:
    """Height of the lowest of the joints relative to the camera."""
    return pose.position[2] + min(pose.joints[joint][2] for joint in joints)


def _ground(animation: Animation) -> float:
    """Height of the ground relative to the camera.

    Feet touch the ground in most clips, so the lowest foot points over the clip
    mark it. A low percentile ignores a few frames with misplaced feet.
    """
    lowest = [_lowest(pose, _FEET) for pose in _poses(animation)]
    return float(np.percentile(lowest, 5))


def _standing_height(animation: Animation) -> float:
    """The hips' height above the ground when the subject stands straight."""
    return leg_length(animation) + _ankle_height(animation)


def _ankle_height(animation: Animation) -> float:
    """The subject's typical height of the lower ankle above the lowest foot point.

    Measured within each frame, so it holds when the subject is off the ground.
    """
    return statistics.median(
        _lowest(pose, _ANKLES) - _lowest(pose, _FEET) for pose in _poses(animation)
    )


def leg_length(animation: Animation) -> float:
    """The subject's median hip-to-ankle length along the leg, in meters."""
    lengths = [
        _distance(pose.joints[hip], pose.joints[knee])
        + _distance(pose.joints[knee], pose.joints[ankle])
        for pose in _poses(animation)
        for hip, knee, ankle in (
            (Joint.HIP_L, Joint.KNEE_L, Joint.ANKLE_L),
            (Joint.HIP_R, Joint.KNEE_R, Joint.ANKLE_R),
        )
    ]
    return statistics.median(lengths)


def animation_file(
    animation: Animation, *, smoothing: float, backend: str, manikin_version: str
) -> dict[str, Any]:
    """The JSON document saved as `animation.json`.

    `smoothing` is saved for the importer to apply; the frames stay raw.
    Requires at least one pose.
    """
    return {
        "format": ANIMATION_FORMAT,
        "version": ANIMATION_FORMAT_VERSION,
        "manikin_version": manikin_version,
        "backend": backend,
        "fps": animation.fps,
        "leg_length": round(leg_length(animation), 4),
        "smoothing": smoothing,
        "camera": [round(v, 4) for v in camera_position(animation)],
        # Frame i of the clip is at i / fps; null where no person was found.
        "frames": [
            (
                None
                if pose is None
                else {
                    "root": [round(v, 4) for v in pose.root],
                    "bones": bones_json(pose.bones),
                }
            )
            for pose in animated_poses(animation)
        ],
    }


def preview_json(
    animation: Animation, *, warnings: Sequence[str] = ()
) -> dict[str, Any]:
    """What the phone shows. Requires at least one pose.

    `warnings` come before those about the poses.
    """
    poses = animated_poses(animation)
    roots = [None if pose is None else pose.root for pose in poses]
    camera = camera_position(animation)
    missing = sum(pose is None for pose in poses)
    outside = sorted(
        {
            joint.value
            for pose in animation.frames
            if pose is not None
            for joint in out_of_frame_joints(pose)
        }
    )
    messages = list(warnings)
    if missing:
        messages.append(f"No person found in {missing} of {len(poses)} frames")
    if outside:
        messages.append(f"Outside the video in some frames: {', '.join(outside)}")
    first = first_pose(animation)
    return {
        "fps": animation.fps,
        "image_size": list(first.image_size) if first else [0, 0],
        "edges": [[a.value, b.value] for a, b in preview_edges()],
        "warnings": messages,
        # How far each smoothing level moves each frame's joints.
        "smoothing": {
            level: [
                (
                    None
                    if raw is None or smooth is None
                    else [round(s - r, 3) for s, r in zip(smooth, raw)]
                )
                for raw, smooth in zip(
                    roots,
                    smoothed_roots(
                        roots, camera=camera, fps=animation.fps, seconds=seconds
                    ),
                )
            ]
            for level, seconds in SMOOTHING_LEVELS.items()
        },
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
