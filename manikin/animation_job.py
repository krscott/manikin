"""Turn an uploaded video into an animation in a worker thread."""

import logging
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manikin.animation import Animation, first_pose
from manikin.clip import ClipError, clip_info, read_frames, trim_clip
from manikin.pose import EstimateError, NoPerson, Pose, PoseBackend

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Uploading:
    pass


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
    finished: float


@dataclass(frozen=True, kw_only=True)
class Saving:
    """Accepted and being written; `ready` is restored if saving fails."""

    ready: Ready


@dataclass(frozen=True)
class Failed:
    message: str


type JobState = Uploading | Trimming | Estimating | Ready | Saving | Failed


class AnimationJob:
    """One uploaded video, from upload until Accept or Retake.

    Its files live in `staging`, a directory under out_dir that Accept renames
    into the saved animation.
    """

    def __init__(self, staging: Path) -> None:
        self.id = secrets.token_urlsafe(12)
        self.staging = staging
        # Replaced, never mutated, so other threads always see a whole state.
        self.state: JobState = Uploading()
        self.cancelled = threading.Event()

    @property
    def source(self) -> Path:
        return self.staging / "source"

    @property
    def clip(self) -> Path:
        return self.staging / "clip.mp4"

    def status_json(self) -> dict[str, Any]:
        state = self.state
        status: dict[str, Any] = {"id": self.id, "state": _STATE_NAMES[type(state)]}
        if isinstance(state, Estimating):
            status.update(done=state.done, total=state.total)
        if isinstance(state, Failed):
            status["error"] = state.message
        return status


_STATE_NAMES: dict[type, str] = {
    Uploading: "uploading",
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
    trimmed = trim_clip(job.source, job.clip, start=start, end=end)
    job.source.unlink(missing_ok=True)
    if isinstance(trimmed, ClipError):
        return Failed(trimmed.message)
    info = clip_info(job.clip)
    if isinstance(info, ClipError):
        return Failed(info.message)

    frames: list[Pose | None] = []
    previous: Pose | None = None
    job.state = Estimating(done=0, total=info.frame_count)
    for image in read_frames(job.clip):
        if job.cancelled.is_set():
            return Failed("Cancelled")
        result = backend.estimate(image, previous)
        if isinstance(result, EstimateError):
            return Failed(result.message)
        previous = None if isinstance(result, NoPerson) else result
        frames.append(previous)
        # The container's frame count is an estimate, so never show more than 100%.
        total = max(info.frame_count, len(frames))
        job.state = Estimating(done=len(frames), total=total)

    animation = Animation(fps=info.fps, frames=frames)
    if first_pose(animation) is None:
        return Failed("No person found in the video")
    return Ready(animation=animation, finished=clock())
