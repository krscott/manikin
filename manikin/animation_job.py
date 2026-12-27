"""Turn an uploaded video, or a two-camera recording, into an animation.

The work runs in a worker thread.
"""

import logging
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manikin.animation import Animation, first_pose
from manikin.cameras import Role
from manikin.clip import ClipError, clip_info, read_frames, trim_clip
from manikin.pose import EstimateError, NoPerson, Pose, PoseBackend
from manikin.two_view import Combined, MatchError, View, combine_views

log = logging.getLogger(__name__)

# Below this share of poses measured from both cameras, the preview says so.
MOSTLY_MEASURED = 0.8


@dataclass(frozen=True)
class Uploading:
    pass


@dataclass(frozen=True, kw_only=True)
class Recording:
    """Two cameras are recording or sending their videos, until the user trims.

    Times are in milliseconds on the server's clock, which the devices follow.
    """

    created: float
    start: float
    stop: float


@dataclass(frozen=True)
class Trimming:
    pass


@dataclass(frozen=True, kw_only=True)
class Estimating:
    done: int
    total: int


@dataclass(frozen=True, kw_only=True)
class Ready:
    animation: Animation
    warnings: Sequence[str]
    finished: float


@dataclass(frozen=True, kw_only=True)
class Saving:
    """Accepted and being written; `ready` is restored if saving fails."""

    ready: Ready


@dataclass(frozen=True)
class Failed:
    message: str


type JobState = Uploading | Recording | Trimming | Estimating | Ready | Saving | Failed


class AnimationJob:
    """One uploaded video or two-camera recording, until Accept or Retake.

    Its files live in `staging`, a directory under out_dir that Accept renames
    into the saved animation.
    """

    def __init__(self, staging: Path, state: JobState | None = None) -> None:
        self.id = secrets.token_urlsafe(12)
        self.staging = staging
        # Replaced, never mutated, so other threads always see a whole state.
        self.state: JobState = state or Uploading()
        self.cancelled = threading.Event()
        # For a two-camera recording, the videos received so far, and when each
        # started in milliseconds on the server's clock.
        self.received: dict[Role, float] = {}

    def source(self, role: Role = Role.MAIN) -> Path:
        return self.staging / f"{role}-source"

    def keep_only_clips(self) -> None:
        """Remove uploads, even unfinished ones, so that they aren't saved."""
        for path in self.staging.iterdir():
            if path not in (self.clip, self.side_clip):
                path.unlink(missing_ok=True)

    @property
    def clip(self) -> Path:
        return self.staging / "clip.mp4"

    @property
    def side_clip(self) -> Path:
        return self.staging / "side.mp4"

    def status_json(self) -> dict[str, Any]:
        state = self.state
        status: dict[str, Any] = {"id": self.id, "state": _STATE_NAMES[type(state)]}
        if isinstance(state, Recording):
            status.update(
                start=state.start, stop=state.stop, received=sorted(self.received)
            )
        if isinstance(state, Estimating):
            status.update(done=state.done, total=state.total)
        if isinstance(state, Failed):
            status["error"] = state.message
        return status


_STATE_NAMES: dict[type, str] = {
    Uploading: "uploading",
    Recording: "recording",
    Trimming: "trimming",
    Estimating: "estimating",
    Ready: "ready",
    Saving: "saving",
    Failed: "failed",
}


def process_clip(
    job: AnimationJob,
    backend: PoseBackend,
    *,
    start: float,
    end: float,
    clock: Callable[[], float],
) -> None:
    """Trim the upload and estimate every frame, leaving the result in job.state."""
    try:
        job.state = _process(job, backend, start=start, end=end, clock=clock)
    except Exception as e:  # Report it on the phone instead of losing the job.
        log.exception("Processing a video failed")
        job.state = Failed(f"Processing the video failed: {e}")


def _process(
    job: AnimationJob,
    backend: PoseBackend,
    *,
    start: float,
    end: float,
    clock: Callable[[], float],
) -> JobState:
    trimmed = trim_clip(job.source(), job.clip, start=start, end=end)
    job.source().unlink(missing_ok=True)
    if isinstance(trimmed, ClipError):
        return Failed(trimmed.message)
    info = clip_info(job.clip)
    if isinstance(info, ClipError):
        return Failed(info.message)
    side = _trim_side(job, start=start, end=end)

    total = info.frame_count + (side.frame_count if isinstance(side, _Side) else 0)
    job.state = Estimating(done=0, total=total)
    estimated = _estimate(job, backend, job.clip)
    if isinstance(estimated, Failed):
        return estimated
    frames: Sequence[Pose | None] = estimated
    warnings: list[str] = []
    result: Combined | MatchError | None = None
    if isinstance(side, MatchError):
        result = side
    elif side is not None:
        main_view = View(times=[i / info.fps for i in range(len(frames))], poses=frames)
        result = _combine_side(job, backend, main_view, side)
        if job.cancelled.is_set():
            return Failed("Cancelled")
    if isinstance(result, MatchError):
        warnings.append(f"Used only the main camera: {result.message}")
    if isinstance(result, Combined):
        frames = result.poses
        if result.measured < MOSTLY_MEASURED:
            warnings.append(
                "The second camera could correct only "
                f"{result.measured:.0%} of the video directly"
            )

    animation = Animation(fps=info.fps, frames=frames)
    if first_pose(animation) is None:
        return Failed("No person found in the video")
    return Ready(animation=animation, warnings=warnings, finished=clock())


@dataclass(frozen=True, kw_only=True)
class _Side:
    """The side camera's clip."""

    start: float  # Seconds after the main clip's first frame.
    fps: float
    frame_count: int


def _trim_side(
    job: AnimationJob, *, start: float, end: float
) -> _Side | MatchError | None:
    """Trim the side video to the span of the main one; None without two cameras."""
    if not job.received:
        return None
    if Role.SIDE not in job.received:
        return MatchError("the second camera's video did not arrive")
    ahead = (job.received[Role.MAIN] - job.received[Role.SIDE]) / 1000
    first = max(0.0, start + ahead)
    if end + ahead <= first:
        return MatchError("the second camera was not recording during this span")
    source = job.source(Role.SIDE)
    trimmed = trim_clip(source, job.side_clip, start=first, end=end + ahead)
    source.unlink(missing_ok=True)
    info = trimmed or clip_info(job.side_clip)
    if isinstance(info, ClipError):
        log.warning("Cannot use the side video: %s", info.message)
        job.side_clip.unlink(missing_ok=True)
        return MatchError("the second camera's video could not be read")
    return _Side(
        start=first - (start + ahead), fps=info.fps, frame_count=info.frame_count
    )


def _combine_side(
    job: AnimationJob, backend: PoseBackend, main: View, side: _Side
) -> Combined | MatchError:
    """Correct the main view, which is still good if anything here fails."""
    try:
        poses = _estimate(job, backend, job.side_clip)
        if isinstance(poses, Failed):
            return MatchError(poses.message)
        times = [side.start + i / side.fps for i in range(len(poses))]
        return combine_views(main, View(times=times, poses=poses))
    except Exception as e:
        log.exception("Combining the two cameras failed")
        return MatchError(f"combining the views failed: {e}")


def _estimate(
    job: AnimationJob, backend: PoseBackend, clip: Path
) -> list[Pose | None] | Failed:
    """The pose in each frame of a clip, adding to the job's progress."""
    frames: list[Pose | None] = []
    previous: Pose | None = None
    for image in read_frames(clip):
        if job.cancelled.is_set():
            return Failed("Cancelled")
        result = backend.estimate(image, previous)
        if isinstance(result, EstimateError):
            return Failed(result.message)
        previous = None if isinstance(result, NoPerson) else result
        frames.append(previous)
        if isinstance(job.state, Estimating):
            done = job.state.done + 1
            # Containers' frame counts are estimates; never show more than 100%.
            job.state = Estimating(done=done, total=max(job.state.total, done))
    return frames
