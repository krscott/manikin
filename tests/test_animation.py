import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from manikin.animation import (
    ANIMATION_FORMAT,
    Animation,
    animated_poses,
    animation_file,
    camera_position,
    leg_length,
    preview_json,
    smoothed_roots,
)
from manikin.pose import Bone, Joint, Pose

type Vec3 = tuple[float, float, float]


def with_legs(pose: Pose, *, knee: Vec3, ankle: Vec3) -> Pose:
    """Both legs from hips 5 cm below the pelvis; feet 5 cm below the ankles."""
    joints = dict(pose.joints)
    for side, x in (("L", 0.1), ("R", -0.1)):
        joints[Joint(f"hip.{side}")] = (x, 0.0, -0.05)
        joints[Joint(f"knee.{side}")] = (x, knee[1], knee[2])
        joints[Joint(f"ankle.{side}")] = (x, ankle[1], ankle[2])
        for foot in ("ball", "toe_tip"):
            joints[Joint(f"{foot}.{side}")] = (x, ankle[1] - 0.1, ankle[2] - 0.05)
    return replace(pose, joints=joints)


@pytest.fixture
def standing(sample_pose: Pose) -> Pose:
    """Legs 0.9 m long, straight down. At height 1 m, the feet touch z = 0."""
    legs = with_legs(sample_pose, knee=(0, 0, -0.5), ankle=(0, 0, -0.95))
    return replace(legs, position=(0.0, 3.0, 1.0))


@pytest.fixture
def crouched(sample_pose: Pose) -> Pose:
    """Knees forward, pelvis 0.4 m lower than standing, feet still at z = 0."""
    legs = with_legs(sample_pose, knee=(0, -0.38, -0.3), ankle=(0, 0, -0.55))
    return replace(legs, position=(0.0, 3.0, 0.6))


def turned(pose: Pose, facing: float, position: Vec3) -> Pose:
    return replace(pose, facing=facing, position=position)


def test_motion_is_relative_to_the_first_pose(standing: Pose) -> None:
    first = turned(standing, math.radians(30), (1.0, 3.0, 1.0))
    # Turned 90° further, and stepped 1 m along camera +X.
    later = turned(standing, math.radians(120), (2.0, 3.0, 1.0))
    poses = animated_poses(Animation(fps=30, frames=[first, None, later]))

    start, gap, end = poses
    assert gap is None
    assert start is not None and end is not None
    assert start.root == pytest.approx((0, 0, 0), abs=1e-9)
    assert start.bones[Bone.PELVIS].reference == pytest.approx((0, -1, 0))
    # Facing -Y at 30° means camera +X is 30° away from character +X.
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    assert end.root == pytest.approx((c, -s, 0), abs=1e-9)
    # The pelvis's forward (-Y) turned 90° toward +X.
    assert end.bones[Bone.PELVIS].reference == pytest.approx((1, 0, 0), abs=1e-9)
    assert end.bones[Bone.PELVIS].direction == pytest.approx((0, 0, 1))
    # Joints move with the root, with the ground at z = 0.
    assert end.joints[Joint.PELVIS][:2] == pytest.approx(end.root[:2])
    assert end.joints[Joint.PELVIS][2] == pytest.approx(1.0)


def test_turning_in_place_keeps_the_root_still(standing: Pose) -> None:
    # The hips' midpoint is 10 cm in front of the pelvis joint.
    joints = dict(standing.joints)
    for hip in (Joint.HIP_L, Joint.HIP_R):
        x, _, z = joints[hip]
        joints[hip] = (x, -0.1, z)
    first = replace(standing, joints=joints)
    # Turned 90° about the hips: the pelvis joint swings 10 cm each way.
    later = turned(first, math.radians(90), (-0.1, 2.9, 1.0))
    _, end = animated_poses(Animation(fps=30, frames=[first, later]))
    assert end is not None
    assert end.root[:2] == pytest.approx((0, 0), abs=1e-9)


def test_a_crouched_start_stays_on_the_ground(standing: Pose, crouched: Pose) -> None:
    poses = animated_poses(Animation(fps=30, frames=[crouched, standing, standing]))
    start, up, _ = poses
    assert start is not None and up is not None
    # Measured from standing height, not from the first pose.
    assert start.root[2] == pytest.approx(-0.4, abs=0.01)
    assert up.root[2] == pytest.approx(0, abs=0.01)
    # Previews put the ground at z = 0.
    assert min(p[2] for p in start.joints.values()) == pytest.approx(0)


def test_animation_file(standing: Pose) -> None:
    animation = Animation(fps=30, frames=[standing, None, standing])
    document = animation_file(
        animation, smoothing=0.1, backend="fake", manikin_version="0"
    )
    assert document["format"] == ANIMATION_FORMAT
    assert document["fps"] == 30
    assert document["smoothing"] == 0.1
    frames = document["frames"]
    assert len(frames) == 3
    assert frames[1] is None
    pose = frames[2]
    assert pose["root"] == pytest.approx([0, 0, 0], abs=1e-4)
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


def test_camera_position(standing: Pose) -> None:
    first = turned(standing, math.radians(30), (1.0, 3.0, -0.2))
    later = turned(standing, math.radians(120), (2.0, 4.0, -0.2))
    animation = Animation(fps=30, frames=[first, later])
    camera = camera_position(animation)
    # The hips are 5 cm below the pelvis, and the camera is at the origin of
    # `position`.
    for pose, animated in zip((first, later), animated_poses(animation)):
        assert animated is not None
        x, y, z = pose.position
        assert math.dist(animated.root, camera) == pytest.approx(
            math.hypot(x, y, z - 0.05)
        )
        assert animated.root[2] - camera[2] == pytest.approx(z - 0.05)


CAMERA = (1.0, 4.0, 0.3)


def smooth(roots: Sequence[Sequence[float] | None], seconds: float = 0.1) -> np.ndarray:
    smoothed = smoothed_roots(roots, camera=CAMERA, fps=30, seconds=seconds)
    return np.array([root for root in smoothed if root is not None])


def roughness(values: np.ndarray) -> float:
    return float(np.abs(np.diff(values, n=2)).max())


def test_smoothing_steadies_distance_along_the_line_of_sight() -> None:
    # Standing still, with a distance error that alternates between frames.
    ray = np.array([0.0, 0.0, 0.0]) - CAMERA
    roots = np.array([CAMERA + ray * (1 + 0.01 * (-1) ** i) for i in range(60)])
    smoothed = smooth(roots.tolist())
    assert roughness(np.linalg.norm(roots - CAMERA, axis=1)) > 0.1
    assert roughness(np.linalg.norm(smoothed - CAMERA, axis=1)) < 0.005
    # Still in line with the same point in the video.
    assert np.cross(smoothed - CAMERA, ray) == pytest.approx(0, abs=1e-9)


def test_smoothing_keeps_steady_movement_through_gaps_and_to_the_ends() -> None:
    # Walking straight away from the camera at 1.5 m/s.
    ray = -np.array(CAMERA) / math.hypot(*CAMERA)
    roots = [(CAMERA + ray * (3 + 1.5 * i / 30)).tolist() for i in range(60)]
    gaps = [None if 20 <= i < 30 else root for i, root in enumerate(roots)]
    smoothed = smoothed_roots(gaps, camera=CAMERA, fps=30, seconds=0.2)
    assert [root is None for root in smoothed] == [root is None for root in gaps]
    expected = [root for root in gaps if root is not None]
    assert smooth(gaps, 0.2) == pytest.approx(np.array(expected))


def test_smoothing_a_single_pose_keeps_it() -> None:
    assert smooth([None, (0.1, 0.2, 0.3), None])[0] == pytest.approx((0.1, 0.2, 0.3))


def test_preview_shifts_joints_by_smoothing_level(standing: Pose) -> None:
    # The hips, 5 cm below the pelvis, are level with the camera.
    frames = [
        replace(standing, position=(0.0, 3.0 + 0.05 * (-1) ** i, 0.05))
        for i in range(30)
    ]
    shifts = preview_json(Animation(fps=30, frames=[*frames, None]))["smoothing"]
    assert set(shifts) == {"off", "light", "strong"}
    assert shifts["off"] == [[0, 0, 0]] * 30 + [None]
    # The error is along camera Y, which is the character's Y here.
    assert abs(shifts["light"][15][1]) == pytest.approx(0.05, abs=0.005)
    assert shifts["light"][15][::2] == pytest.approx([0, 0])
