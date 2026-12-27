import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from manikin.mhr import Array
from manikin.pose import Joint, Vec3
from manikin.root_motion import (
    SMOOTHINGS,
    RawFrame,
    RawMotion,
    find_plants,
    hold_feet,
    raw_roots,
    smooth,
)

FPS = 30
# 4 m in front of the start and 1 m to the side, 1.2 m above the ground.
CAMERA = (1.0, -4.0, 0.3)
CAMERA_AT: Array = np.array(CAMERA)
GROUND = -0.9
LEFT, RIGHT = Joint.BALL_L, Joint.BALL_R


def motion(
    roots: Sequence[Vec3 | None], feet: Sequence[dict[Joint, Vec3]] | None = None
) -> RawMotion:
    return RawMotion(
        fps=FPS,
        camera=CAMERA,
        ground=GROUND,
        frames=[
            None if root is None else RawFrame(root=root, feet=feet[i] if feet else {})
            for i, root in enumerate(roots)
        ],
    )


def vec3(v: Array) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def walk(count: int = 60, speed: float = 1.0) -> tuple[Array, list[Joint]]:
    """The true hips, walking away from the camera, and the foot stood on.

    Steps last 15 frames, and the feet never both leave the ground.
    """
    hips: Array = np.array([(0.0, speed * i / FPS, 0.0) for i in range(count)])
    return hips, [LEFT if i // 15 % 2 == 0 else RIGHT for i in range(count)]


def misjudged_walk(
    error: Array,
) -> tuple[RawMotion, Array, list[Joint]]:
    """`walk` with each frame's whole body moved along the sight line of the hips."""
    hips, stance = walk(len(error))
    seen: list[Vec3] = []
    feet: list[dict[Joint, Vec3]] = []
    for i, foot in enumerate(stance):
        hip: Array = hips[i]
        ray: Array = (hip - CAMERA_AT) / math.dist(hip, CAMERA)
        shift: Array = ray * error[i]
        middle = hips[i // 15 * 15 + 7]
        planted = np.array([0.1 if foot is LEFT else -0.1, middle[1], GROUND])
        # The other foot swings by at twice the hips' speed.
        swing = np.array([0.0, hip[1] + (i % 15 - 7) / FPS, GROUND + 0.05])
        other = RIGHT if foot is LEFT else LEFT
        seen.append(vec3(hip + shift))
        feet.append({foot: vec3(planted + shift), other: vec3(swing + shift)})
    return motion(seen, feet), hips, stance


def drift(raw: RawMotion, roots: Sequence[Vec3 | None]) -> float:
    """The furthest any planted foot moves toward or away from the camera."""
    ranges: list[float] = []
    for plant in find_plants(raw):
        depths: list[float] = []
        for i in plant.frames:
            frame, root = raw.frames[i], roots[i]
            assert frame is not None and root is not None
            depths.append(frame.feet[plant.foot][1] + root[1] - frame.root[1])
        ranges.append(max(depths) - min(depths))
    return max(ranges)


def distances(roots: Sequence[Vec3 | None]) -> Array:
    return np.array([math.dist(root, CAMERA) for root in roots if root is not None])


def roughness(roots: Sequence[Vec3 | None]) -> float:
    return float(np.abs(np.diff(distances(roots), n=2)).max())


# A slow wave of 15 cm each way, as when apparent size is misjudged.
SLOW_ERROR = 0.15 * np.sin(np.arange(60) / 8)


def test_plants_are_the_feet_stood_on() -> None:
    raw, _, stance = misjudged_walk(np.zeros(60))
    plants = find_plants(raw)
    planted = {(plant.foot, i) for plant in plants for i in plant.frames}
    assert planted <= {(foot, i) for i, foot in enumerate(stance)}
    # The first and last frames of a plant touch a moving one.
    assert len(planted) >= 60 - 2 * 4


def test_plants_are_found_despite_misjudged_distance() -> None:
    raw, _, stance = misjudged_walk(SLOW_ERROR)
    planted = {(p.foot, i) for p in find_plants(raw) for i in p.frames}
    assert planted <= {(foot, i) for i, foot in enumerate(stance)}
    assert len(planted) >= 60 - 2 * 4


@pytest.mark.parametrize(
    "foot",
    [
        pytest.param([(0.0, 0.0, GROUND + 0.3)] * 30, id="held up"),
        pytest.param([(0.5 * i / FPS, 0.0, GROUND) for i in range(30)], id="slides"),
        pytest.param([(i // 2 % 2 * 0.1, 0.0, GROUND) for i in range(30)], id="taps"),
    ],
)
def test_no_plants(foot: list[Vec3]) -> None:
    raw = motion([(0.0, 0.0, 0.0)] * 30, [{LEFT: at} for at in foot])
    assert find_plants(raw) == []


def test_a_gap_ends_a_plant() -> None:
    raw = motion(
        [None if i == 10 else (0.0, 0.0, 0.0) for i in range(20)],
        [{LEFT: (0.0, 0.0, GROUND)}] * 20,
    )
    assert [plant.frames for plant in find_plants(raw)] == [range(10), range(11, 20)]


def test_hold_feet_keeps_planted_feet_still() -> None:
    raw, hips, _ = misjudged_walk(SLOW_ERROR)
    held = hold_feet(raw)
    assert drift(raw, raw_roots(raw)) > 0.15
    assert drift(raw, smooth(raw)) > 0.15
    assert drift(raw, held) < 0.03
    # The hips also move as they really did, apart from a constant offset.
    error = distances(held) - np.linalg.norm(hips - CAMERA_AT, axis=1)
    assert np.ptp(error) < 0.1


def test_hold_feet_without_plants_only_smooths() -> None:
    noise: Array = 0.02 * np.cos(np.pi * np.arange(60))
    raw, _, _ = misjudged_walk(noise)
    footless = motion(raw_roots(raw))
    assert hold_feet(footless) == smooth(footless)


def test_hold_feet_keeps_hops_between_plants() -> None:
    # 0.4 s on both feet, then 0.4 s in the air, 0.6 m toward or away from the camera.
    roots: list[Vec3] = []
    feet: list[dict[Joint, Vec3]] = []
    for i in range(96):
        flight = max(0.0, i % 24 - 12) / 12
        y = 0.6 * (flight if i // 24 % 2 == 0 else 1 - flight)
        z = 0.8 * flight * (1 - flight)
        roots.append((0.0, y, z))
        feet.append({LEFT: (0.1, y, GROUND + z), RIGHT: (-0.1, y, GROUND + z)})
    raw = motion(roots, feet)
    assert find_plants(raw)
    travel = np.ptp([root[1] for root in hold_feet(raw) if root is not None])
    assert travel > 0.45


def test_hold_feet_adds_little_movement_to_hops_on_the_spot() -> None:
    # 0.6 s on both feet, then 0.4 s in the air, with distance misjudged by a wave.
    # Landings can't be told from real travel, so some of the wave remains.
    roots: list[Vec3] = []
    feet: list[dict[Joint, Vec3]] = []
    for i in range(90):
        flight = max(0.0, i / FPS % 1 - 0.6) / 0.4
        hips: Array = np.array([0.0, 0.0, 0.16 * flight * (1 - flight)])
        ray: Array = (hips - CAMERA_AT) / math.dist(hips, CAMERA)
        body: Array = hips + ray * 0.1 * math.sin(2 * math.pi * i / FPS)
        roots.append(vec3(body))
        feet.append({LEFT: vec3(body + [0.1, 0, GROUND])})
    raw = motion(roots, feet)
    assert find_plants(raw)
    assert np.ptp(distances(hold_feet(raw))) < 0.3


@pytest.mark.parametrize("height", [0.3, 1.0])
def test_hold_feet_keeps_the_length_of_a_walk_from_any_camera_height(
    height: float,
) -> None:
    """A foot stepping away from a low camera barely moves across the view."""
    speed, stride_frames, stance_frames = 1.2, 30, 18
    roots: list[Vec3] = []
    feet: list[dict[Joint, Vec3]] = []
    for i in range(120):
        roots.append((0.0, speed * i / FPS, 0.0))
        at: dict[Joint, Vec3] = {}
        for foot, x, offset in ((LEFT, 0.1, 0), (RIGHT, -0.1, 15)):
            stride, frame = divmod(i + offset, stride_frames)
            swing = max(0, frame - stance_frames) / (stride_frames - stance_frames)
            start = speed * (stride * stride_frames - offset + 9) / FPS
            y = start + swing * speed * stride_frames / FPS
            at[foot] = (x, y, GROUND + 0.08 * math.sin(math.pi * swing))
        feet.append(at)
    raw = replace(motion(roots, feet), camera=(0.0, -4.0, GROUND + height))
    assert find_plants(raw)
    held = [root[1] for root in hold_feet(raw) if root is not None]
    assert held == pytest.approx([root[1] for root in roots], abs=0.1)


@pytest.mark.parametrize("name", ["smooth", "hold_feet"])
def test_smoothings_steady_distance_along_the_line_of_sight(name: str) -> None:
    # Standing still, with a distance error that alternates between frames.
    ray = -CAMERA_AT
    raw = motion([vec3(CAMERA_AT + ray * (1 + 0.01 * (-1) ** i)) for i in range(60)])
    roots = SMOOTHINGS[name].apply(raw)
    assert roughness(raw_roots(raw)) > 0.1
    assert roughness(roots) < 0.005
    for root in roots:
        assert root is not None
        assert np.cross(np.subtract(root, CAMERA), ray) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("name", ["smooth", "hold_feet"])
def test_smoothings_keep_steady_movement_through_gaps_and_to_the_ends(
    name: str,
) -> None:
    # Walking straight away from the camera at 1.5 m/s.
    ray = -CAMERA_AT / math.hypot(*CAMERA)
    roots = [vec3(CAMERA_AT + ray * (3 + 1.5 * i / FPS)) for i in range(60)]
    gaps = [None if i < 3 or 20 <= i < 30 else root for i, root in enumerate(roots)]
    smoothed = SMOOTHINGS[name].apply(motion(gaps))
    for got, want in zip(smoothed, gaps, strict=True):
        assert got == (want if want is None else pytest.approx(want))


@pytest.mark.parametrize("name", SMOOTHINGS)
@pytest.mark.parametrize(
    "roots",
    [[None, (0.1, 0.2, 0.3), None], [(0.1, 0.2, 0.3), None, None, (0.4, 0.2, 0.3)]],
)
def test_smoothings_keep_very_few_poses(name: str, roots: list[Vec3 | None]) -> None:
    smoothed = SMOOTHINGS[name].apply(motion(roots))
    for got, want in zip(smoothed, roots, strict=True):
        assert got == (want if want is None else pytest.approx(want))
