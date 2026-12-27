"""Two synthetic cameras film a moving body whose true motion is known."""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pytest

from manikin.animation import (
    SMOOTHING_LEVELS,
    Animation,
    animated_poses,
    camera_position,
    smoothed_roots,
)
from manikin.mhr import Array, facing_angle, rotation_z
from manikin.pose import SKELETON, Bone, BoneFrame, Joint, Pose
from manikin.two_view import Combined, MatchError, View, combine_views

FPS = 15
SECONDS = 6
SIZE = (1280, 720)
# The backend assumes a longer lens than the camera has, as for most phones.
ASSUMED_FOCAL = math.hypot(*SIZE)
FOCAL = 0.8 * ASSUMED_FOCAL
# Without calibration, distance from the camera is known to about 5%.
DISTANCE_ERROR = 0.05 * 3.2
SIDE_POSITION = np.array([2.9, 3.1, 0.1])

_HALF = {
    "clavicle": (0.03, 0.0, 0.42),
    "shoulder": (0.18, 0.0, 0.42),
    "elbow": (0.30, 0.02, 0.18),
    "wrist": (0.36, -0.06, -0.06),
    "knuckles": (0.37, -0.09, -0.15),
    "hip": (0.10, 0.0, -0.05),
    "knee": (0.11, -0.03, -0.46),
    "ankle": (0.12, 0.0, -0.86),
    "ball": (0.13, -0.14, -0.92),
    "toe_tip": (0.13, -0.21, -0.92),
}
REST: dict[Joint, Array] = {
    Joint.PELVIS: np.zeros(3),
    Joint.SPINE_0: np.array([0, 0.03, 0.05]),
    Joint.SPINE_1: np.array([0, 0.03, 0.15]),
    Joint.SPINE_2: np.array([0, 0.03, 0.26]),
    Joint.SPINE_3: np.array([0, 0.03, 0.38]),
    Joint.NECK: np.array([0, 0.02, 0.48]),
    Joint.HEAD: np.array([0, 0.0, 0.58]),
    Joint.HEAD_TOP: np.array([0, 0.0, 0.76]),
    **{
        Joint(f"{name}.{side}"): np.array([sign * x, y, z])
        for name, (x, y, z) in _HALF.items()
        for side, sign in (("L", 1), ("R", -1))
    },
}


def rotation_x(angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def body(t: float) -> dict[Joint, Array]:
    """The true joints at a time, in the main camera's axes."""
    joints = {joint: position.copy() for joint, position in REST.items()}

    def swing(pivot: Joint, moved: tuple[str, ...], side: str, angle: float) -> None:
        center = joints[pivot].copy()
        for name in moved:
            joint = Joint(f"{name}.{side}")
            joints[joint] = center + rotation_x(angle) @ (joints[joint] - center)

    for side, phase in (("L", 0.0), ("R", 2.0)):
        leg, arm = ("knee", "ankle", "ball", "toe_tip"), ("elbow", "wrist", "knuckles")
        swing(Joint(f"hip.{side}"), leg, side, 0.5 * math.sin(2.1 * t + phase))
        swing(Joint(f"knee.{side}"), leg[1:], side, -0.4 + 0.4 * math.sin(1.7 * t))
        swing(Joint(f"shoulder.{side}"), arm, side, 0.9 * math.sin(2.6 * t - phase))
        swing(Joint(f"elbow.{side}"), arm[1:], side, 0.6 + 0.5 * math.sin(3 * t))
    turn = rotation_z(0.6 * math.sin(0.9 * t))
    pelvis = np.array([0.2 * math.sin(t), 3.2 + 0.3 * math.sin(0.8 * t), -0.1])
    return {joint: pelvis + turn @ position for joint, position in joints.items()}


def seen(joints: dict[Joint, Array], stretch: float = 1.0) -> Pose:
    """The pose a backend would estimate from one camera.

    `stretch` misjudges every joint's depth relative to the pelvis.
    """
    pixels = {
        joint: (
            SIZE[0] / 2 + FOCAL * float(x / y),
            SIZE[1] / 2 - FOCAL * float(z / y),
        )
        for joint, (x, y, z) in joints.items()
    }
    pelvis = joints[Joint.PELVIS]
    body = {j: (p - pelvis) * [1, stretch, 1] for j, p in joints.items()}
    across = body[Joint.HIP_L] - body[Joint.HIP_R]
    forward = np.array([across[1], -across[0], 0.0])
    facing = facing_angle(forward / np.linalg.norm(forward))
    back = rotation_z(-facing)

    def frame(bone: Bone) -> BoneFrame:
        spec = SKELETON[bone]
        direction = np.array([0.0, 0.0, 1.0])
        if bone is not Bone.PELVIS:
            direction = back @ (body[spec.tail] - body[spec.head])
            direction /= np.linalg.norm(direction)
        forward = spec.reference_axis == "forward"
        axis = np.array([0.0, -1.0, 0.0] if forward else [0.0, 0.0, 1.0])
        reference: Array = axis - float(np.dot(axis, direction)) * direction
        reference /= np.linalg.norm(reference)
        x, y, z = map(float, direction)
        rx, ry, rz = map(float, reference)
        return BoneFrame(direction=(x, y, z), reference=(rx, ry, rz))

    def turned(v: Array) -> tuple[float, float, float]:
        x, y, z = map(float, back @ v)
        return x, y, z

    # The backend infers distance with the focal length it assumes.
    x, y, z = map(float, pelvis)
    return Pose(
        bones={bone: frame(bone) for bone in SKELETON},
        joints={joint: turned(p) for joint, p in body.items()},
        facing=facing,
        position=(x, y * ASSUMED_FOCAL / FOCAL, z),
        image_points=pixels,
        image_size=SIZE,
        focal_length=ASSUMED_FOCAL,
        bounds=(0.0, 0.0, float(SIZE[0]), float(SIZE[1])),
    )


def film(
    pose_at: Callable[[float], Pose], *, late: float = 0.0, fps: float = FPS
) -> View:
    """Film for a few seconds. A `late` camera's clock is behind by that much."""
    times = [i / fps for i in range(int(SECONDS * fps))]
    return View(times=times, poses=[pose_at(t + late) for t in times])


def from_side(joints: dict[Joint, Array], position: Array = SIDE_POSITION) -> Pose:
    """Seen by a camera at `position`, aimed at where the body stands."""
    x, y, _ = np.array([0, 3.2, 0]) - position
    turn = rotation_z(math.atan2(x, y))
    return seen({joint: turn @ (p - position) for joint, p in joints.items()})


@pytest.fixture
def main() -> View:
    """The main view, which misjudges depth by a fifth."""
    return film(lambda t: seen(body(t), stretch=0.8))


@pytest.fixture
def side() -> View:
    return film(lambda t: from_side(body(t)), fps=12)


def true_joints(pose: Pose) -> dict[Joint, Array]:
    turn = rotation_z(pose.facing)
    return {j: pose.position + turn @ np.array(p) for j, p in pose.joints.items()}


def errors(view: View, poses: Sequence[Pose | None], joint: Joint) -> Array:
    """Distance of a joint from the truth in each frame, in meters."""
    return np.array(
        [
            np.linalg.norm(true_joints(pose)[joint] - body(t)[joint])
            for t, pose in zip(view.times, poses)
            if pose is not None
        ]
    )


def combined(main: View, side: View) -> Sequence[Pose | None]:
    result = combine_views(main, side)
    assert isinstance(result, Combined), result
    return result.poses


def largest_step(poses: Sequence[Pose | None], joint: Joint) -> float:
    """The furthest a joint moves between frames, in meters."""
    path = np.array([true_joints(pose)[joint] for pose in poses if pose is not None])
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).max())


@pytest.mark.parametrize(
    "joint", [Joint.HIP_L, Joint.WRIST_R, Joint.ANKLE_L, Joint.BALL_R]
)
def test_recovers_true_positions(main: View, side: View, joint: Joint) -> None:
    assert np.median(errors(main, list(main.poses), joint)) > 0.5
    result = errors(main, combined(main, side), joint)
    assert np.median(result) < DISTANCE_ERROR
    assert np.ptp(result) < 0.15


def test_bones_point_the_right_way_and_stay_consistent(main: View, side: View) -> None:
    for t, pose in zip(main.times, combined(main, side)):
        assert pose is not None
        joints = true_joints(pose)
        actual = body(t)
        turn = rotation_z(pose.facing)
        for bone, frame in pose.bones.items():
            assert np.dot(frame.direction, frame.reference) == pytest.approx(
                0, abs=1e-6
            )
            assert np.linalg.norm(frame.direction) == pytest.approx(1)
            if bone.startswith(("thigh", "shin", "forearm")):
                spec = SKELETON[bone]
                along = joints[spec.tail] - joints[spec.head]
                along /= np.linalg.norm(along)
                assert turn @ frame.direction == pytest.approx(along, abs=1e-6)
                truth = actual[spec.tail] - actual[spec.head]
                truth /= np.linalg.norm(truth)
                assert np.dot(along, truth) > math.cos(math.radians(10))
        # Hands and toes turn with the bone before them.
        own = main.poses[int(round(t * FPS))]
        assert own is not None
        for bone, before in ((Bone.HAND_L, Bone.FOREARM_L), (Bone.TOE_R, Bone.FOOT_R)):
            bend = np.dot(pose.bones[bone].direction, pose.bones[before].direction)
            expected = np.dot(own.bones[bone].direction, own.bones[before].direction)
            assert bend == pytest.approx(expected, abs=1e-6)
        # Poses still face -Y once `facing` is removed.
        assert pose.bones[Bone.PELVIS].reference[0] == pytest.approx(0, abs=1e-6)


def test_movement_corrects_the_clocks(main: View) -> None:
    late = film(lambda t: from_side(body(t)), late=0.2)
    result = errors(main, combined(main, late), Joint.ANKLE_L)
    assert np.median(result) < DISTANCE_ERROR


def nobody(_: float) -> None:
    return None


def someone_else(t: float) -> Pose:
    return from_side({j: p + [0.9, 0.8, 0.0] for j, p in body(t + 1.5).items()})


def someone_taller(t: float) -> Pose:
    return from_side({j: p + [-0.6, 0.3, 0.2] for j, p in body(t + 1.5).items()})


def someone_close(t: float) -> Pose:
    return from_side({j: p + [0.0, 0.8, 0.0] for j, p in body(t).items()})


def out_of_view(t: float) -> Pose:
    pose = from_side(body(t))
    points = {j: (x + SIZE[0], y) for j, (x, y) in pose.image_points.items()}
    return replace(pose, image_points=points)


@pytest.mark.parametrize(
    "instead", [nobody, someone_else, someone_taller, someone_close, out_of_view]
)
@pytest.mark.parametrize("span", [(2, 3), (5, 6)])
def test_losing_the_side_view_for_a_while_does_not_jump(
    main: View,
    side: View,
    instead: Callable[[float], Pose | None],
    span: tuple[int, int],
) -> None:
    poses = [
        instead(t) if span[0] <= t <= span[1] else pose
        for t, pose in zip(side.times, side.poses)
    ]
    result = combine_views(main, replace(side, poses=poses))
    assert isinstance(result, Combined), result
    assert 0.5 < result.measured < 0.95
    truth = film(lambda t: seen(body(t)))
    for joint in (Joint.HIP_L, Joint.ANKLE_L, Joint.HEAD):
        expected = max(
            float(np.linalg.norm(body(t + 1 / FPS)[joint] - body(t)[joint]))
            for t in truth.times
        )
        assert largest_step(result.poses, joint) < expected + 0.05


def test_keeps_frames_without_a_person(main: View, side: View) -> None:
    poses = [None if i % 10 == 3 else pose for i, pose in enumerate(main.poses)]
    result = combined(replace(main, poses=poses), side)
    assert [p is None for p in result] == [p is None for p in poses]


def test_a_joint_misplaced_for_a_while_is_ignored(main: View, side: View) -> None:
    def misplaced(pose: Pose | None) -> Pose:
        assert pose is not None
        x, y = pose.image_points[Joint.WRIST_L]
        points = {**pose.image_points, Joint.WRIST_L: (x, y - 200)}
        return replace(pose, image_points=points)

    wrong = replace(
        side,
        poses=[
            misplaced(pose) if 2 < t < 4 else pose
            for t, pose in zip(side.times, side.poses)
        ],
    )
    expected = errors(main, combined(main, side), Joint.ANKLE_L)
    result = errors(main, combined(main, wrong), Joint.ANKLE_L)
    assert np.median(result) == pytest.approx(np.median(expected), abs=0.03)


def test_side_view_of_nobody(main: View, side: View) -> None:
    empty = replace(side, poses=[None] * len(side.times))
    result = combine_views(main, empty)
    assert isinstance(result, MatchError) and "no person" in result.message
    brief = [pose if t < 0.5 else None for t, pose in zip(side.times, side.poses)]
    result = combine_views(main, replace(side, poses=brief))
    assert isinstance(result, MatchError) and "too few" in result.message


def test_cameras_side_by_side(main: View) -> None:
    near = np.array([0.4, 0.0, 0.0])
    result = combine_views(main, film(lambda t: from_side(body(t), near)))
    assert isinstance(result, MatchError)
    assert "90° apart" in result.message


def test_moving_side_camera_does_not_match(main: View) -> None:
    def drifting(t: float) -> Pose:
        away = np.array([-0.2 * t, 0.0, 0.1 * t])
        return from_side(body(t), SIDE_POSITION + away)

    result = combine_views(main, film(drifting))
    assert isinstance(result, MatchError)
    assert "don't match" in result.message


def test_clocks_too_far_apart(main: View) -> None:
    result = combine_views(main, film(lambda t: from_side(body(t)), late=0.65))
    assert isinstance(result, MatchError)
    assert "times don't match" in result.message


def test_planted_foot_drifts_less_than_half_as_much() -> None:
    """With Light smoothing on both, as in the preview."""

    def lean(t: float) -> dict[Joint, Array]:
        """The body sways over a left foot that stays in place."""
        joints = body(t)
        away = np.array([0.1, 3.2, -1.0]) - joints[Joint.BALL_L]
        return {joint: p + away for joint, p in joints.items()}

    def drift(poses: Sequence[Pose | None]) -> float:
        animation = Animation(fps=FPS, frames=poses)
        animated = animated_poses(animation)
        roots = smoothed_roots(
            [pose.root if pose else None for pose in animated],
            camera=camera_position(animation),
            fps=FPS,
            seconds=SMOOTHING_LEVELS["light"],
        )
        foot = np.array(
            [
                np.array(pose.joints[Joint.BALL_L]) - pose.root + root
                for pose, root in zip(animated, roots)
                if pose is not None and root is not None
            ]
        )
        return float(np.ptp(foot, axis=0).max())

    main = film(lambda t: seen(lean(t), stretch=0.8))
    side = film(lambda t: from_side(lean(t)), fps=12)
    assert drift(combined(main, side)) < drift(main.poses) / 2


@pytest.mark.parametrize("cycle", [0.9, 1.1])
def test_a_short_symmetric_walk_keeps_left_and_right(cycle: float) -> None:
    """Half a cycle off, a walk looks the same but with the legs swapped."""

    def walk(t: float) -> dict[Joint, Array]:
        joints = {joint: p.copy() for joint, p in REST.items()}
        for side, sign in (("L", 1), ("R", -1)):
            swing = sign * math.sin(2 * math.pi * t / cycle)
            for name, reach in (("knee", 0.2), ("ankle", 0.45), ("ball", 0.45)):
                joints[Joint(f"{name}.{side}")] += [0, reach * swing, 0]
            for name, reach in (("elbow", 0.1), ("wrist", 0.25), ("knuckles", 0.3)):
                joints[Joint(f"{name}.{side}")] -= [0, reach * swing, 0]
        return {joint: p + [0.0, 3.2, -0.1] for joint, p in joints.items()}

    noise = np.random.default_rng(1)

    def noisy(joints: dict[Joint, Array]) -> dict[Joint, Array]:
        return {joint: p + noise.normal(0, 0.02, 3) for joint, p in joints.items()}

    short = [i / FPS for i in range(3 * FPS)]
    main = View(times=short, poses=[seen(noisy(walk(t)), stretch=0.8) for t in short])
    side = View(times=short, poses=[from_side(noisy(walk(t + 0.1))) for t in short])
    result = combined(main, side)
    for t, pose in zip(short[3:-3], result[3:-3]):
        assert pose is not None
        joints = true_joints(pose)
        apart = float((joints[Joint.ANKLE_L] - joints[Joint.ANKLE_R])[1])
        truth = float((walk(t)[Joint.ANKLE_L] - walk(t)[Joint.ANKLE_R])[1])
        assert apart == pytest.approx(truth, abs=0.45)
