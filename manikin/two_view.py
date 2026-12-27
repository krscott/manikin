"""Correct poses from a main camera with a second view of the same movement.

One camera infers depth from apparent size and from what a pose looks like, so
positions along its line of sight are its least accurate. A second camera from
the side sees that direction directly. Nothing is calibrated beforehand: the
subject's own body locates the side camera.

Camera axes here are the character axes seen from a camera: +X right, +Y away
from the camera, +Z up, in meters.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from manikin.mhr import Array, facing_angle, rotation_z
from manikin.pose import (
    CONNECTORS,
    SKELETON,
    Bone,
    BoneFrame,
    Joint,
    Pose,
    Vec3,
    out_of_frame_joints,
)

# How far movement may shift the side view from the time its clock gives.
MAX_SYNC_ERROR = 0.5
# Correlation of the views' movement needed to trust it over the clocks.
MIN_SYNC_CORRELATION = 0.6
# Repeated movement matches at several shifts. Of those whose correlation is this
# close to the best, the one nearest the clocks' time is used.
SAME_CORRELATION = 0.03
# Correlation that a match beyond MAX_SYNC_ERROR must gain over the clocks' time
# to show that the clocks are wrong.
CLEARLY_BETTER = 0.1
# Side poses this far apart in seconds are not interpolated between.
MAX_GAP = 0.25
MIN_SHARED_FRAMES = 15
# Between the cameras as seen from the subject. Near 0 or 180 degrees, both
# cameras look along the same line and neither sees the other's depth.
MIN_ANGLE = 25.0
# Meters by which the views may typically disagree about where a joint is.
MAX_MEDIAN_DISAGREEMENT = 0.05
# Meters of miss, and relative error in bone length, at which a joint or bone
# seen by both cameras counts half.
HALF_TRUST_MISS = 0.05
HALF_TRUST_LENGTH = 0.25
# Average trust in the joints that place the body, below which a frame's side view
# is not used. It is about 0 where the side camera follows someone else.
MIN_FRAME_TRUST = 0.3
# Meters from the usual correction of the body's position, beyond which the side
# camera must be following someone else. One camera's own error varies less.
MAX_UNUSUAL_SHIFT = 0.5
FIT_FRAMES = 60
# Actual focal lengths relative to the one the backend assumes, which is the
# image's diagonal. Phones' main cameras and webcams see about 55 to 80 degrees
# across, so theirs are shorter.
MIN_FOCAL = 0.45
TYPICAL_FOCAL = 0.72
MAX_FOCAL = 1.2


@dataclass(frozen=True, kw_only=True)
class View:
    """Poses seen by one camera, at times in seconds on a shared clock."""

    times: Sequence[float]
    poses: Sequence[Pose | None]


@dataclass(frozen=True, kw_only=True)
class Combined:
    """The main view's poses, corrected by the side view."""

    poses: Sequence[Pose | None]
    # The share of poses measured from both views. The others take their
    # correction from the nearest measured ones.
    measured: float


@dataclass(frozen=True)
class MatchError:
    message: str


DONT_MATCH = (
    "the two views don't match; keep both cameras still, with only one person in view"
)

# scipy-stubs leaves part of the constructors' overloads unknown.
_ROTATION: Any = Rotation

_JOINTS = tuple(Joint)
_INDEX = {joint: i for i, joint in enumerate(_JOINTS)}


def _indices(*joints: Joint) -> list[int]:
    return [_INDEX[joint] for joint in joints]


_HIPS = _indices(Joint.HIP_L, Joint.HIP_R)
_TORSO = _indices(
    Joint.HIP_L, Joint.HIP_R, Joint.SHOULDER_L, Joint.SHOULDER_R, Joint.NECK
)
# Joints well defined in both views, for locating the side camera.
_LANDMARKS = _TORSO + _indices(
    *(
        Joint(f"{name}.{side}")
        for name in ("elbow", "wrist", "knee", "ankle", "ball")
        for side in "LR"
    )
)
# Joints that place the body. The legs keep planted feet still.
_ANCHORS = _TORSO + _indices(
    *(Joint(f"{name}.{side}") for name in ("knee", "ankle", "ball") for side in "LR")
)
# Long enough that their direction can be measured from their ends.
_MEASURED = [
    Bone(f"{name}.{side}")
    for name in ("upper_arm", "forearm", "thigh", "shin", "foot")
    for side in "LR"
]
# Short bones at the end of a limb turn with the bone before them. Every other
# bone turns with the torso.
_FOLLOWS = {
    Bone(f"{name}.{side}"): Bone(f"{before}.{side}")
    for name, before in (("hand", "forearm"), ("toe", "foot"))
    for side in "LR"
}
# Distances that change with the pose but not with the point of view.
_MOVEMENT = [
    (_INDEX[a], _INDEX[b])
    for a, b in (
        (Joint.ANKLE_L, Joint.HIP_L),
        (Joint.ANKLE_R, Joint.HIP_R),
        (Joint.WRIST_L, Joint.SHOULDER_L),
        (Joint.WRIST_R, Joint.SHOULDER_R),
        (Joint.ANKLE_L, Joint.ANKLE_R),
        (Joint.WRIST_L, Joint.WRIST_R),
        (Joint.WRIST_L, Joint.PELVIS),
        (Joint.WRIST_R, Joint.PELVIS),
    )
]


def _ends(bone: Bone) -> tuple[int, int]:
    spec = SKELETON[bone]
    return _INDEX[spec.head], _INDEX[spec.tail]


_LEG_BONES = [_ends(Bone(f"{b}.{s}")) for b in ("thigh", "shin") for s in "LR"]


def _tree() -> list[tuple[int, int, Bone]]:
    """Joint pairs from the pelvis outward, with the bone each turns with."""
    edges = [(*_ends(bone), bone) for bone in SKELETON]
    edges += [(_INDEX[a], _INDEX[b], Bone.PELVIS) for a, b in CONNECTORS]
    ordered: list[tuple[int, int, Bone]] = []
    placed = {_INDEX[Joint.PELVIS]}
    while edges:
        ready = [edge for edge in edges if edge[0] in placed]
        assert ready, "the skeleton is not connected"
        ordered += ready
        placed |= {tail for _, tail, _ in ready}
        edges = [edge for edge in edges if edge not in ready]
    return ordered


_TREE = _tree()


@dataclass(frozen=True, kw_only=True)
class _Track:
    """One view's poses as arrays over frames, in its camera's axes."""

    times: Array  # (frames,)
    joints: Array  # (frames, joints, 3), relative to the pelvis
    position: Array  # (frames, 3), the pelvis from the camera
    # Tangents of the angles right of and above the camera's axis, by the
    # focal length the backend assumed.
    slopes: Array  # (frames, joints, 2)
    visible: Array  # (frames, joints), 1 inside the picture and 0 outside

    def at(self, indices: NDArray[Any]) -> "_Track":
        return _Track(
            times=self.times[indices],
            joints=self.joints[indices],
            position=self.position[indices],
            slopes=self.slopes[indices],
            visible=self.visible[indices],
        )


@dataclass(frozen=True, kw_only=True)
class _Rig:
    """The side camera in the main camera's axes."""

    rotation: Array
    position: Array
    # Actual focal length over the one the backend assumed, for each camera.
    main_focal: float
    side_focal: float


def combine_views(main: View, side: View) -> Combined | MatchError:
    """Correct the main view's positions and bones with the side view.

    Bones keep their twist from the main view. Frames that the side camera can't
    correct, because it lost the person or sees something else, interpolate the
    correction between their neighbors so that the body doesn't jump.
    """
    a = _track(main)
    b = _track(side)
    if len(a.times) < 2 or len(b.times) < 2:
        return MatchError("the second camera saw no person")
    offset = _sync(a, b)
    if isinstance(offset, MatchError):
        return offset
    shared, resampled = _resample(b, a.times + offset)
    if len(shared) < MIN_SHARED_FRAMES:
        return MatchError("the second camera saw the person in too few frames")
    both = a.at(shared)

    rig = _locate(both, resampled)
    points, miss = _triangulate(both, resampled, rig)
    error = _check(both, resampled, rig, points, miss)
    if error is not None:
        return error

    trust = _trust(both, resampled, miss)
    usable = trust[:, _ANCHORS].mean(axis=1) > MIN_FRAME_TRUST
    if np.count_nonzero(usable) < MIN_SHARED_FRAMES:
        return MatchError(DONT_MATCH)
    shared, both = shared[usable], both.at(np.flatnonzero(usable))
    measured, positions = _correct(both, points[usable], trust[usable])
    base = a.position * np.array([1.0, rig.main_focal, 1.0])
    shift = positions - base[shared]
    unusual = np.linalg.norm(shift - np.median(shift, axis=0), axis=1)
    usual = np.pad(unusual < MAX_UNUSUAL_SHIFT, 1, constant_values=True)
    # Frames next to an unusual one can mix two people.
    kept = np.flatnonzero(usual[:-2] & usual[1:-1] & usual[2:])
    if len(kept) < MIN_SHARED_FRAMES:
        return MatchError(DONT_MATCH)

    times = both.times[kept]
    at = np.clip(a.times, times[0], times[-1])
    turns = {bone: _between(times, turn[kept], at) for bone, turn in measured.items()}
    moved = base + _interpolate(times, shift[kept], at)
    poses = list(main.poses)
    seen = [(i, pose) for i, pose in enumerate(main.poses) if pose is not None]
    for row, (frame, pose) in enumerate(seen):
        turned = _turned(pose, {bone: turn[row] for bone, turn in turns.items()})
        poses[frame] = replace(turned, position=_vec3(moved[row]))
    return Combined(poses=poses, measured=len(kept) / len(seen))


def _track(view: View) -> _Track:
    seen = [(t, pose) for t, pose in zip(view.times, view.poses) if pose is not None]
    return _Track(
        times=np.array([t for t, _ in seen], dtype=np.float64),
        joints=np.array([_camera_joints(pose) for _, pose in seen]),
        position=np.array([pose.position for _, pose in seen]),
        slopes=np.array([_slopes(pose) for _, pose in seen]),
        visible=np.array([_visible(pose) for _, pose in seen]),
    )


def _camera_joints(pose: Pose) -> Array:
    joints = np.array([pose.joints[joint] for joint in _JOINTS])
    turned: Array = joints @ rotation_z(pose.facing).T
    return turned


def _slopes(pose: Pose) -> Array:
    pixels = np.array([pose.image_points[joint] for joint in _JOINTS])
    center = np.array(pose.image_size) / 2
    slopes: Array = (pixels - center) * [1.0, -1.0] / pose.focal_length
    return slopes


def _visible(pose: Pose) -> list[float]:
    outside = set(out_of_frame_joints(pose))
    return [0.0 if joint in outside else 1.0 for joint in _JOINTS]


def _interpolate(times: Array, values: Array, at: Array) -> Array:
    after = np.clip(np.searchsorted(times, at), 1, len(times) - 1)
    span = times[after] - times[after - 1]
    weight = np.clip((at - times[after - 1]) / span, 0, 1)
    weight = weight.reshape(-1, *[1] * (values.ndim - 1))
    mixed: Array = values[after - 1] * (1 - weight) + values[after] * weight
    return mixed


def _sync(a: _Track, b: _Track) -> float | MatchError:
    """Seconds to add to the main view's times to match the side view's.

    Devices start recording at slightly different delays that their clocks don't
    show, so find the shift where both views see the same movement.
    """

    def movement(track: _Track, at: Array) -> Array:
        ends = np.array(_MOVEMENT)
        between = track.joints[:, ends[:, 0]] - track.joints[:, ends[:, 1]]
        return _interpolate(track.times, np.linalg.norm(between, axis=2), at)

    margin = MAX_SYNC_ERROR
    start = max(a.times[0], b.times[0] + margin)
    end = min(a.times[-1], b.times[-1] - margin)
    if end - start < 1.0:
        return 0.0
    at = np.arange(start, end, 1 / 30)
    reference = _standardized(movement(a, at))
    offsets = np.arange(-margin, margin + 1e-9, 0.01)
    scores = np.array(
        [
            np.sum(reference * _standardized(movement(b, at + offset))) / len(at)
            for offset in offsets
        ]
    )
    if scores.max() < MIN_SYNC_CORRELATION:
        return 0.0
    around = np.pad(scores, 1, constant_values=-np.inf)
    peaks = np.flatnonzero(
        (scores >= around[:-2])
        & (scores >= around[2:])
        & (scores >= scores.max() - SAME_CORRELATION)
    )
    best = peaks[np.argmin(np.abs(offsets[peaks]))]
    if best in (0, len(offsets) - 1):  # The match, if any, is further away.
        if scores[best] > scores[len(offsets) // 2] + CLEARLY_BETTER:
            return MatchError("the two videos' times don't match; record again")
        return 0.0
    return float(offsets[best])


def _standardized(values: Array) -> Array:
    """Center each column, and scale them together so that small movements, which
    are mostly noise, count little. The mean product of two results, summed over
    columns, is their correlation."""
    centered = values - values.mean(axis=0)
    standardized: Array = centered / max(
        1e-6, float(np.sqrt(np.sum(centered**2) / len(values)))
    )
    return standardized


def _resample(track: _Track, at: Array) -> tuple[NDArray[Any], _Track]:
    """The track at the times it covers, with the indices of those times."""
    after = np.clip(np.searchsorted(track.times, at), 1, len(track.times) - 1)
    covered = (
        (at >= track.times[0])
        & (at <= track.times[-1])
        & (track.times[after] - track.times[after - 1] <= MAX_GAP)
    )
    indices = np.flatnonzero(covered)
    at = at[indices]

    def sample(values: Array) -> Array:
        return _interpolate(track.times, values, at)

    return indices, _Track(
        times=at,
        joints=sample(track.joints),
        position=sample(track.position),
        slopes=sample(track.slopes),
        visible=(sample(track.visible) > 0.999).astype(np.float64),
    )


def _rays(slopes: Array, focal: float) -> Array:
    """Unit vectors from the camera toward each joint."""
    x, z = slopes[..., 0] / focal, slopes[..., 1] / focal
    rays = np.stack([x, np.ones_like(x), z], axis=-1)
    unit: Array = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return unit


def _triangulate(a: _Track, b: _Track, rig: _Rig) -> tuple[Array, Array]:
    """Points midway between the views' lines of sight, and the vector between them."""
    ra = _rays(a.slopes, rig.main_focal)
    rb = _rays(b.slopes, rig.side_focal) @ rig.rotation.T
    cosine = np.sum(ra * rb, axis=-1)
    da, db = ra @ rig.position, rb @ rig.position
    # The floor only matters for parallel lines, which `_check` rejects.
    scale = np.maximum(1 - cosine**2, 1e-6)
    on_a = ra * ((da - cosine * db) / scale)[..., None]
    on_b = rig.position + rb * ((cosine * da - db) / scale)[..., None]
    return (on_a + on_b) / 2, on_a - on_b


def _disagreement(a: _Track, b: _Track, rig: _Rig, points: Array, miss: Array) -> Array:
    """How far apart the views see each joint, in meters at the body's distance.

    Unlike `miss`, this doesn't shrink for a wrong rig that puts the cameras next
    to each other or the body next to a camera. A rig that puts them far away
    doesn't make it smaller than `miss`.
    """

    def scale(track: _Track, away: Array) -> Array:
        expected = TYPICAL_FOCAL * track.position[:, 1:2]
        distance = np.maximum(np.linalg.norm(away, axis=2), 0.05)
        scaled: Array = np.maximum(expected / distance, 1)
        return scaled

    apart: Array = (
        miss * ((scale(a, points) + scale(b, points - rig.position)) / 2)[..., None]
    )
    return apart


def _locate(a: _Track, b: _Track) -> _Rig:
    """Find the side camera from the body both cameras see."""
    step = max(1, len(a.times) // FIT_FRAMES)
    sampled = np.arange(0, len(a.times), step)
    a, b = a.at(sampled), b.at(sampled)

    # Each view's own estimate of the body gives a starting point.
    rough, _ = Rotation.align_vectors(a.joints.reshape(-1, 3), b.joints.reshape(-1, 3))
    start = rough.as_matrix()
    lens = [1.0, TYPICAL_FOCAL, 1.0]
    away = np.median(a.position * lens - (b.position * lens) @ start.T, axis=0)

    seen = (a.visible * b.visible)[:, _LANDMARKS, None]
    heads, tails = np.array(_LEG_BONES).T
    legs = np.median(
        np.linalg.norm(a.joints[:, heads] - a.joints[:, tails], axis=2), axis=0
    )
    legs_seen = (a.visible * b.visible)[:, heads] * (a.visible * b.visible)[:, tails]
    weight = np.sqrt(len(a.times))

    def typical(lengths: Array) -> Array:
        """The median of each leg bone, or its expected length if never seen."""
        return np.array(
            [
                np.median(length[seen]) if seen.any() else expected
                for length, seen, expected in zip(lengths.T, legs_seen.T > 0, legs)
            ]
        )

    def rig(p: Array) -> _Rig:
        return _Rig(
            rotation=_rotations(p[:3]) @ start,
            position=p[3:6],
            main_focal=float(np.exp(p[6])),
            side_focal=float(np.exp(p[7])),
        )

    def residuals(p: Array, seen: Array) -> Array:
        found = rig(p)
        points, miss = _triangulate(a, b, found)
        apart = _disagreement(a, b, found, points, miss)
        hips = points[:, _HIPS].mean(axis=1)
        side_hips = (hips - found.position) @ found.rotation
        lengths = np.linalg.norm(points[:, heads] - points[:, tails], axis=2)
        return np.concatenate(
            [
                (apart[:, _LANDMARKS] * seen).ravel() / 0.02,
                # Lines of sight alone don't fix the scale; the legs do.
                (typical(lengths) / legs - 1) * weight / 0.03,
                # Lines of sight also meet if the cameras face each other. Each
                # view's own rough distance and orientation rule that out.
                hips[:, 1] - a.position[:, 1] * found.main_focal,
                side_hips[:, 1] - b.position[:, 1] * found.side_focal,
                p[:3] * weight / 0.5,
                # Focal length and distance are hard to tell apart.
                (p[6:] - np.log(TYPICAL_FOCAL)) * weight / 0.3,
            ]
        )

    free = np.full(6, np.inf)
    bounds = (
        np.r_[-free, np.log([MIN_FOCAL, MIN_FOCAL])],
        np.r_[free, np.log([MAX_FOCAL, MAX_FOCAL])],
    )

    def fit(start: Array, seen: Array) -> Array:
        result = least_squares(
            residuals,
            start,
            bounds=bounds,
            args=(seen,),
            max_nfev=30,
            # The default's SVD of so few columns is slow with threaded BLAS.
            tr_solver="lsmr",
        )
        return np.asarray(result.x)

    focal = np.log([TYPICAL_FOCAL, TYPICAL_FOCAL])
    first = fit(np.r_[np.zeros(3), away, focal], seen)
    # Joints misplaced in one view stand out now; fit again without them.
    apart = _disagreement(a, b, rig(first), *_triangulate(a, b, rig(first)))
    distance = np.linalg.norm(apart[:, _LANDMARKS], axis=2, keepdims=True)
    usual = np.median(distance[seen > 0]) if seen.any() else 0.0
    return rig(fit(first, seen * (distance < 4 * usual + 0.01)))


def _check(
    a: _Track, b: _Track, rig: _Rig, points: Array, miss: Array
) -> MatchError | None:
    seen = (a.visible * b.visible)[:, _LANDMARKS] > 0
    if not seen.any():
        return MatchError("no part of the person was in view of both cameras")
    apart = np.linalg.norm(_disagreement(a, b, rig, points, miss), axis=2)
    if float(np.median(apart[:, _LANDMARKS][seen])) > MAX_MEDIAN_DISAGREEMENT:
        return MatchError(DONT_MATCH)
    subject = np.median(points[:, _TORSO].mean(axis=1), axis=0)
    from_side = subject - rig.position
    cosine = subject @ from_side / np.linalg.norm(subject) / np.linalg.norm(from_side)
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    if not MIN_ANGLE <= angle <= 180 - MIN_ANGLE:
        return MatchError(
            f"the cameras were {angle:.0f}° apart around the person; place them "
            "about 90° apart"
        )
    return None


def _trust(a: _Track, b: _Track, miss: Array) -> Array:
    """How much to rely on each triangulated joint, from 0 to 1."""
    distance = np.linalg.norm(miss, axis=2)
    trust: Array = a.visible * b.visible / (1 + (distance / HALF_TRUST_MISS) ** 2)
    return trust


def _correct(a: _Track, points: Array, trust: Array) -> tuple[dict[Bone, Array], Array]:
    """The turn to apply to each bone, and where the pelvis goes, for each frame."""
    torso = np.stack(
        [
            _alignment(body, seen, weight)
            for body, seen, weight in zip(
                a.joints[:, _TORSO], points[:, _TORSO], trust[:, _TORSO]
            )
        ]
    )
    turns = {bone: torso for bone in SKELETON}
    for bone in _MEASURED:
        head, tail = _ends(bone)
        own = a.joints[:, tail] - a.joints[:, head]
        seen = points[:, tail] - points[:, head]
        own_length = np.linalg.norm(own, axis=1)
        stretch = np.linalg.norm(seen, axis=1) / own_length - 1
        weight = np.minimum(trust[:, head], trust[:, tail])
        weight = weight / (1 + (stretch / HALF_TRUST_LENGTH) ** 2)
        turns[bone] = _swing(np.einsum("nij,nj->ni", torso, own), seen, weight) @ torso
    for bone, before in _FOLLOWS.items():
        turns[bone] = turns[before]

    joints = np.zeros_like(a.joints)
    for head, tail, bone in _TREE:
        segment = a.joints[:, tail] - a.joints[:, head]
        joints[:, tail] = joints[:, head] + np.einsum(
            "nij,nj->ni", turns[bone], segment
        )
    weights = trust[:, _ANCHORS, None]
    away = points[:, _ANCHORS] - joints[:, _ANCHORS]
    position: Array = np.sum(away * weights, axis=1) / np.sum(weights, axis=1)
    return turns, position


def _alignment(body: Array, seen: Array, weights: Array) -> Array:
    """The rotation that best turns `body` to match `seen`, ignoring position."""
    if np.count_nonzero(weights > 0.1) < 3:
        return np.eye(3)
    center = weights / weights.sum()
    rotation, _ = Rotation.align_vectors(
        seen - center @ seen, body - center @ body, weights=weights
    )
    matrix: Array = rotation.as_matrix()
    return matrix


def _swing(start: Array, end: Array, weight: Array) -> Array:
    """Rotations by `weight` of the way from each `start` to `end`, without twist."""
    start = start / np.linalg.norm(start, axis=1, keepdims=True)
    end = end / np.maximum(np.linalg.norm(end, axis=1, keepdims=True), 1e-9)
    axis = np.cross(start, end)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, np.sum(start * end, axis=1))
    vector = axis * (angle * weight / np.maximum(sine, 1e-9))[:, None]
    return _rotations(vector)


def _between(times: Array, turns: Array, at: Array) -> Array:
    """Rotations at other times, turning evenly from one given to the next."""
    matrices: Array = Slerp(times, _ROTATION.from_matrix(turns))(at).as_matrix()
    return matrices


def _rotations(vectors: Array) -> Array:
    """Matrices for rotation vectors: axes scaled by angles in radians."""
    matrices: Array = _ROTATION.from_rotvec(vectors).as_matrix()
    return matrices


def _turned(pose: Pose, turns: Mapping[Bone, Array]) -> Pose:
    """The pose with each bone turned in its camera's axes."""
    to_camera = rotation_z(pose.facing)
    facing = facing_angle(
        turns[Bone.PELVIS] @ to_camera @ pose.bones[Bone.PELVIS].reference
    )
    from_camera = rotation_z(-facing)
    turn = {bone: from_camera @ turns[bone] @ to_camera for bone in SKELETON}
    joints: dict[Joint, Array] = {Joint.PELVIS: np.zeros(3)}
    for head, tail, bone in _TREE:
        a, b = _JOINTS[head], _JOINTS[tail]
        segment = np.subtract(pose.joints[b], pose.joints[a])
        joints[b] = joints[a] + turn[bone] @ segment
    return replace(
        pose,
        bones={
            bone: BoneFrame(
                direction=_vec3(turn[bone] @ frame.direction),
                reference=_vec3(turn[bone] @ frame.reference),
            )
            for bone, frame in pose.bones.items()
        },
        joints={joint: _vec3(joints[joint]) for joint in pose.joints},
        facing=facing,
    )


def _vec3(v: Array) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))
