"""Ways to steady an animation's root motion: the smoothings.

Distance from the camera is inferred from apparent size in each frame alone, so
it is far noisier than the rest of the movement. Each smoothing changes only that
distance, and keeps the hips in line with the same point in the video.

`SMOOTHINGS` is the only list of them. The preview, the server, `animation.json`,
and the Blender add-on's import options all follow it. Keep "off" in it: it is how
`animation.json` holds the raw root motion.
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


# A planted foot is lower than this above the ground, in meters, for at least this
# long, in seconds.
PLANT_HEIGHT = 0.15
PLANT_SECONDS = 0.12
# It also moves slower than these, in m/s. Across the view, speed is reliable. Along
# the ground it includes the misjudged distance, so only a clear step counts: seen
# from a low camera, a foot stepping toward it barely moves across the view.
PLANT_SPEED_ACROSS_VIEW = 0.35
PLANT_SPEED_ALONG_GROUND = 1.3

# How strongly `hold_feet` avoids large and sudden corrections, relative to keeping
# planted feet still.
SMALL_CORRECTION = 0.1
GRADUAL_CORRECTION = 8.0  # At 30 fps.


@dataclass(frozen=True, kw_only=True)
class Plant:
    foot: Joint
    # Indices into the motion's frames.
    frames: range


def find_plants(motion: RawMotion) -> list[Plant]:
    """Where a foot stays still on the ground.

    The camera is still, so a planted foot also stays still in the picture. That
    mostly doesn't depend on the estimated distance, which is what plants correct.
    """
    steadied = _steadied(motion)
    shortest = max(2, round(PLANT_SECONDS * motion.fps))
    plants: list[Plant] = []
    for foot in (Joint.BALL_L, Joint.BALL_R):
        planted = _planted(motion, foot, steadied)
        start = 0
        for i in range(len(planted) + 1):
            if i < len(planted) and planted[i]:
                continue
            if i - start >= shortest:
                plants.append(Plant(foot=foot, frames=range(start, i)))
            start = i + 1
    return plants


def hold_feet(motion: RawMotion) -> Roots:
    """Correct the distances from `smooth` to keep each planted foot in place.

    That place is the average of the foot's positions over the plant. All
    corrections are solved for together, by least squares, so that they also stay
    small and change gradually. Without plants, they are zero.
    """
    steadied = _steadied(motion)
    plants = find_plants(motion)
    if not plants:
        return raw_roots(steadied)
    present, rays, distances = _sight_lines(steadied)
    # Also solve for corrections in gaps, to join the ones on both sides.
    first = int(present[0])
    count = int(present[-1]) - first + 1
    # Accumulate the normal equations: a @ corrections = b.
    a = np.zeros((count, count))
    b = np.zeros(count)
    a[present - first, present - first] = SMALL_CORRECTION**2
    bends = np.diff(np.eye(count), 2, axis=0) * (motion.fps / 30) ** 2
    a += GRADUAL_CORRECTION**2 * bends.T @ bends
    index = {int(frame): i for i, frame in enumerate(present)}
    for plant in plants:
        frames = [f for i in plant.frames if (f := steadied.frames[i]) is not None]
        plant_rays = rays[[index[i] for i in plant.frames]]
        # Only movement toward or away from the camera can be corrected.
        away = plant_rays[:, :2].mean(axis=0)
        away /= np.linalg.norm(away)
        feet = np.array([f.feet[plant.foot][:2] for f in frames]) @ away
        reach = plant_rays[:, :2] @ away  # A foot's movement per correction.
        rows = np.array(plant.frames) - first
        deviation = np.eye(len(frames)) - 1 / len(frames)  # From the average.
        a[np.ix_(rows, rows)] += reach[:, None] * deviation * reach
        b[rows] -= reach * (feet - feet.mean())
    corrections = np.linalg.solve(a, b)[present - first]
    return _at_distances(steadied, distances + corrections)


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


def _steadied(motion: RawMotion) -> RawMotion:
    """The motion with `smooth` applied to the whole body."""
    return RawMotion(
        fps=motion.fps,
        camera=motion.camera,
        ground=motion.ground,
        frames=[
            None if frame is None or root is None else _moved(frame, root)
            for frame, root in zip(motion.frames, smooth(motion))
        ],
    )


def _moved(frame: RawFrame, root: Vec3) -> RawFrame:
    """The frame with the whole body moved to put the hips at `root`."""
    x, y, z = (new - old for new, old in zip(root, frame.root))
    feet = {foot: (at[0] + x, at[1] + y, at[2] + z) for foot, at in frame.feet.items()}
    return RawFrame(root=root, feet=feet)


def _planted(motion: RawMotion, foot: Joint, steadied: RawMotion) -> list[bool]:
    """Whether the foot is slow and low enough in each frame."""

    def moves(i: int, j: int) -> bool | None:
        """Whether it moves between two frames, or None if either lacks the foot."""
        if not (0 <= i and j < len(motion.frames)):
            return None
        a, b = motion.frames[i], motion.frames[j]
        c, d = steadied.frames[i], steadied.frames[j]
        if a is None or b is None or c is None or d is None:
            return None
        if foot not in a.feet or foot not in b.feet:
            return None
        rays: Array = np.array([a.feet[foot], b.feet[foot]]) - np.array(motion.camera)
        distances = np.linalg.norm(rays, axis=1)
        directions = rays / distances[:, None]
        across = math.dist(directions[0], directions[1]) * float(distances.mean())
        along = math.dist(c.feet[foot][:2], d.feet[foot][:2])
        return (
            across * motion.fps >= PLANT_SPEED_ACROSS_VIEW
            or along * motion.fps >= PLANT_SPEED_ALONG_GROUND
        )

    def planted(i: int) -> bool:
        frame = motion.frames[i]
        if frame is None or foot not in frame.feet:
            return False
        steps = [m for m in (moves(i - 1, i), moves(i, i + 1)) if m is not None]
        low = frame.feet[foot][2] - motion.ground < PLANT_HEIGHT
        return low and bool(steps) and not any(steps)

    return [planted(i) for i in range(len(motion.frames))]
