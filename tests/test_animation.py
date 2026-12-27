import math
from dataclasses import replace

import pytest

from manikin.animation import (
    ANIMATION_FORMAT,
    Animation,
    animated_poses,
    animation_file,
    camera_position,
    leg_length,
    preview_json,
    raw_motion,
)
from manikin.pose import Bone, Joint, Pose
from manikin.root_motion import SMOOTHINGS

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
        animation, smoothing="off", backend="fake", manikin_version="0"
    )
    assert document["format"] == ANIMATION_FORMAT
    assert document["fps"] == 30
    assert document["smoothing"] == "off"
    assert set(document["smoothings"]) == set(SMOOTHINGS)
    frames = document["frames"]
    assert len(frames) == 3
    assert frames[1] is None
    pose = frames[2]
    assert set(pose["roots"]) == set(SMOOTHINGS)
    assert pose["roots"]["off"] == pytest.approx([0, 0, 0], abs=1e-4)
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
    assert set(preview["frames"][0]) == {"joints", "image_points", "planted"}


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


def test_preview_smoothings_and_planted_feet(standing: Pose) -> None:
    # The hips, 5 cm below the pelvis, are level with the camera.
    frames = [
        replace(standing, position=(0.0, 3.0 + 0.01 * (-1) ** i, 0.05))
        for i in range(30)
    ]
    preview = preview_json(Animation(fps=30, frames=[*frames, None]))
    assert preview["default_smoothing"] in preview["smoothings"]
    shifts = {name: each["shifts"] for name, each in preview["smoothings"].items()}
    assert shifts["off"] == [[0, 0, 0]] * 30 + [None]
    for name in SMOOTHINGS.keys() - {"off"}:
        # The error is along camera Y, which is the character's Y here.
        assert abs(shifts[name][15][1]) == pytest.approx(0.01, abs=0.002)
        assert shifts[name][15][::2] == pytest.approx([0, 0])
    assert preview["frames"][15]["planted"] == ["ball.L", "ball.R"]


def test_feet_outside_the_picture_are_left_out(standing: Pose) -> None:
    points = {**standing.image_points, Joint.BALL_L: (10.0, 48.0)}
    animation = Animation(fps=30, frames=[replace(standing, image_points=points), None])
    motion = raw_motion(animation, animated_poses(animation))
    frame, gap = motion.frames
    assert frame is not None and gap is None
    assert set(frame.feet) == {Joint.BALL_R}
    assert frame.feet[Joint.BALL_R][2] == pytest.approx(motion.ground)
