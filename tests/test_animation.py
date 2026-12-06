import math
from dataclasses import replace

import pytest

from manikin.animation import (
    ANIMATION_FORMAT,
    Animation,
    animated_poses,
    animation_file,
    leg_length,
    preview_json,
)
from manikin.pose import Bone, Joint, Pose


def turned(pose: Pose, facing: float, position: tuple[float, float, float]) -> Pose:
    return replace(pose, facing=facing, position=position)


def test_motion_is_relative_to_the_first_pose(sample_pose: Pose) -> None:
    first = turned(sample_pose, math.radians(30), (1.0, 3.0, 1.0))
    # Turned 90° further, and stepped 1 m along camera +X.
    later = turned(sample_pose, math.radians(120), (2.0, 3.0, 1.0))
    poses = animated_poses(Animation(fps=30, frames=[first, None, later]))

    start, gap, end = poses
    assert gap is None
    assert start is not None and end is not None
    assert start.root == pytest.approx((0, 0, 0))
    assert start.bones[Bone.PELVIS].reference == pytest.approx((0, -1, 0))
    # Facing -Y at 30° means camera +X is 30° away from character +X.
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert end.root == pytest.approx((c, -s, 0), abs=1e-9)
    # The pelvis's forward (-Y) turned 90° toward +X.
    assert end.bones[Bone.PELVIS].reference == pytest.approx((1, 0, 0), abs=1e-9)
    assert end.bones[Bone.PELVIS].direction == pytest.approx((0, 0, 1))
    # Joints move with the root.
    assert end.joints[Joint.PELVIS] == pytest.approx(end.root)


def test_animation_file(sample_pose: Pose) -> None:
    animation = Animation(fps=30, frames=[sample_pose, None, sample_pose])
    document = animation_file(animation, backend="fake", manikin_version="0")
    assert document["format"] == ANIMATION_FORMAT
    assert document["fps"] == 30
    frames = document["frames"]
    assert [f["time"] for f in frames] == [0, 0.0333, 0.0667]
    assert frames[1]["pose"] is None
    pose = frames[2]["pose"]
    assert pose["root"] == [0, 0, 0]
    assert set(pose["bones"]["thigh.L"]) == {"direction", "reference", "reference_axis"}
    assert document["leg_length"] == pytest.approx(leg_length(animation), abs=1e-4)


def test_leg_length(sample_pose: Pose) -> None:
    joints = dict(sample_pose.joints)
    for side, x in (("L", 0.1), ("R", -0.1)):
        joints[Joint(f"hip.{side}")] = (x, 0.0, 0.0)
        joints[Joint(f"knee.{side}")] = (x, 0.0, -0.4)
        joints[Joint(f"ankle.{side}")] = (x, 0.0, -0.8)
    pose = replace(sample_pose, joints=joints)
    assert leg_length(Animation(fps=30, frames=[pose])) == pytest.approx(0.8)


def test_preview_warns_about_gaps(sample_pose: Pose) -> None:
    preview = preview_json(Animation(fps=30, frames=[sample_pose, None]))
    assert preview["frames"][1] is None
    assert preview["warnings"] == ["No person found in 1 of 2 frames"]
    assert set(preview["frames"][0]) == {"joints", "image_points"}
