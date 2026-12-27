"""Ways to steady an animation's root motion: the smoothings.

Distance from the camera is inferred from apparent size in each frame alone, so
it is far noisier than the rest of the movement. Each smoothing changes only that
distance, and keeps the hips in line with the same point in the video.

`SMOOTHINGS` is the only list of them. The preview, the server, `animation.json`,
and the Blender add-on's import options all follow it.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from manikin.mhr import Array
from manikin.pose import Joint, Vec3

type Roots = list[Vec3 | None]


@dataclass(frozen=True, kw_only=True)
class RawFrame:
    # The hips' midpoint.
    root: Vec3
    # The balls of the feet that are in the picture.
    feet: Mapping[Joint, Vec3]


@dataclass(frozen=True, kw_only=True)
class RawMotion:
    """What the smoothings work from, in the axes of `AnimatedPose.root`."""

    fps: float
    camera: Vec3
    ground: float  # Height.
    # None where no person was found.
    frames: Sequence[RawFrame | None]


@dataclass(frozen=True, kw_only=True)
class Smoothing:
    label: str
    description: str
    apply: Callable[[RawMotion], Roots]


def raw_roots(motion: RawMotion) -> Roots:
    return [None if frame is None else frame.root for frame in motion.frames]


# Standard deviation of `smooth`'s weights.
SMOOTH_SECONDS = 0.1


def smooth(motion: RawMotion) -> Roots:
    """Read each distance off a line fitted to its neighbors.

    Unlike an average, a line doesn't pull the ends of a clip that starts or
    stops mid-movement toward its middle.
    """
    present, _, distances = _sight_lines(motion)
    times = present / motion.fps
    # Row i: every pose's time from pose i, and its Gaussian weight.
    t = times - times[:, None]
    w = np.exp(-((t / SMOOTH_SECONDS) ** 2) / 2)
    # Weighted sums for least-squares lines through (t, distance).
    w0, w1, w2 = w.sum(axis=1), (w * t).sum(axis=1), (w * t * t).sum(axis=1)
    d0, d1 = w @ distances, (w * t) @ distances
    spread = w0 * w2 - w1 * w1
    alone = spread < 1e-12  # No neighbors to fit a line through.
    fitted = np.where(
        alone, distances, (w2 * d0 - w1 * d1) / np.where(alone, 1.0, spread)
    )
    return _at_distances(motion, fitted)


# A planted foot moves slower than this across the view, in m/s, and is lower than
# this above the ground, in meters, for at least this long, in seconds.
PLANT_SPEED = 0.35
PLANT_HEIGHT = 0.15
PLANT_SECONDS = 0.12

# How strongly `hold_feet` keeps to the estimated distances and avoids changes of
# speed, relative to keeping planted feet still.
KEEP_DISTANCE = 0.05
KEEP_SPEED = 6.0  # At 30 fps.


@dataclass(frozen=True, kw_only=True)
class Plant:
    foot: Joint
    # Indices into the motion's frames.
    frames: range


def find_plants(motion: RawMotion) -> list[Plant]:
    """Where a foot stays still on the ground.

    The camera is still, so a planted foot also stays still in the picture. That
    barely depends on the estimated distance, which is what plants correct.
    """
    shortest = max(2, round(PLANT_SECONDS * motion.fps))
    plants: list[Plant] = []
    for foot in (Joint.BALL_L, Joint.BALL_R):
        planted = _planted(motion, foot)
        start = 0
        for i in range(len(planted) + 1):
            if i < len(planted) and planted[i]:
                continue
            if i - start >= shortest:
                plants.append(Plant(foot=foot, frames=range(start, i)))
            start = i + 1
    return plants


def hold_feet(motion: RawMotion) -> Roots:
    """Choose the distances that keep each planted foot closest to one place.

    That place is the average of the foot's positions over the plant. All
    distances are solved for together, by least squares, so that they also stay
    near the estimates and change speed gradually. Without plants, this only
    smooths.
    """
    present, rays, distances = _sight_lines(motion)
    if len(present) < 3:
        return raw_roots(motion)
    # Also solve for the distances in gaps, to join the movement on both sides.
    first = int(present[0])
    count = int(present[-1]) - first + 1
    # Accumulate the normal equations: a @ solution = b.
    a = np.zeros((count, count))
    b = np.zeros(count)
    at = present - first
    a[at, at] = KEEP_DISTANCE**2
    b[at] = KEEP_DISTANCE**2 * distances
    bends = np.diff(np.eye(count), 2, axis=0) * KEEP_SPEED * (motion.fps / 30) ** 2
    a += bends.T @ bends
    index = {int(frame): i for i, frame in enumerate(present)}
    for plant in find_plants(motion):
        frames = [f for i in plant.frames if (f := motion.frames[i]) is not None]
        ray = rays[[index[i] for i in plant.frames]]
        from_hips = np.array([np.subtract(f.feet[plant.foot], f.root) for f in frames])
        n = len(frames)
        deviation = np.eye(n) - 1 / n  # From the plant's average.
        rows = np.array(plant.frames) - first
        for axis in (0, 1):  # Along the ground.
            moved = deviation * ray[:, axis]
            a[np.ix_(rows, rows)] += moved.T @ moved
            b[rows] -= moved.T @ from_hips[:, axis]
    return _at_distances(motion, np.linalg.solve(a, b)[at])


SMOOTHINGS: Mapping[str, Smoothing] = {
    "off": Smoothing(label="Off", description="Use the raw movement", apply=raw_roots),
    "smooth": Smoothing(label="Smooth", description="Remove jitter", apply=smooth),
    "hold_feet": Smoothing(
        label="Hold feet",
        description="Remove jitter, and keep feet still while they are planted",
        apply=hold_feet,
    ),
}
DEFAULT_SMOOTHING = "hold_feet"


def _sight_lines(motion: RawMotion) -> tuple[npt.NDArray[np.int_], Array, Array]:
    """The frames with a pose, and the hips' direction and distance in each."""
    present = [i for i, frame in enumerate(motion.frames) if frame is not None]
    roots = [frame.root for frame in motion.frames if frame is not None]
    rays: Array = np.array(roots).reshape(-1, 3) - np.array(motion.camera)
    distances = np.linalg.norm(rays, axis=1)
    return np.array(present, dtype=np.int_), rays / distances[:, None], distances


def _at_distances(motion: RawMotion, distances: Array) -> Roots:
    present, rays, _ = _sight_lines(motion)
    roots: Roots = [None] * len(motion.frames)
    for i, (x, y, z) in zip(
        present, np.array(motion.camera) + rays * distances[:, None]
    ):
        roots[i] = (float(x), float(y), float(z))
    return roots


def _planted(motion: RawMotion, foot: Joint) -> list[bool]:
    """Whether the foot is slow and low enough in each frame."""
    camera: Array = np.array(motion.camera)

    def speed(i: int, j: int) -> float | None:
        """Across the view between two frames, or None if either lacks the foot."""
        if not (0 <= i and j < len(motion.frames)):
            return None
        a, b = motion.frames[i], motion.frames[j]
        if a is None or b is None or foot not in a.feet or foot not in b.feet:
            return None
        rays: Array = np.array([a.feet[foot], b.feet[foot]]) - camera
        distances = np.linalg.norm(rays, axis=1)
        directions = rays / distances[:, None]
        turned = math.dist(directions[0], directions[1])
        return turned * float(distances.mean()) * motion.fps

    def planted(i: int) -> bool:
        frame = motion.frames[i]
        if frame is None or foot not in frame.feet:
            return False
        speeds = [s for s in (speed(i - 1, i), speed(i, i + 1)) if s is not None]
        return (
            frame.feet[foot][2] - motion.ground < PLANT_HEIGHT
            and bool(speeds)
            and max(speeds) < PLANT_SPEED
        )

    return [planted(i) for i in range(len(motion.frames))]
