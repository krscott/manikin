"""HTTP app the phone talks to: upload a photo or video, preview, accept or retake."""

import contextlib
import logging
import math
import secrets
import shutil
import threading
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import anyio
import numpy as np
from anyio.abc import TaskGroup
from starlette.applications import Starlette
from starlette.convertors import Convertor, register_url_convertor
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from manikin import __version__
from manikin import animation as anim
from manikin.animation_job import (
    AnimationJob,
    Failed,
    Ready,
    Recording,
    Saving,
    Trimming,
    process_clip,
)
from manikin.cameras import Cameras, Role
from manikin.clip import MAX_CLIP_SECONDS
from manikin.photo import Photo, PhotoError, decode_photo
from manikin.pose import (
    EstimateError,
    NoPerson,
    Pose,
    PoseBackend,
    out_of_frame_joints,
    preview_edges,
)
from manikin.saved_pose import (
    SaveError,
    make_staging_dir,
    remove_stale_staging_dirs,
    save_animation,
    save_pose,
)

log = logging.getLogger(__name__)

STATIC_DIR = Path(str(files("manikin") / "static"))
MAX_PHOTO_BYTES = 50 * 1024 * 1024
MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024
PENDING_TTL = 30 * 60.0
# A finished video is on disk and took minutes to estimate, so it waits longer.
# It blocks new videos meanwhile; the start page offers to view it.
ANIMATION_TTL = 24 * 60 * 60.0
HOUSEKEEPING_INTERVAL = 30.0
MAX_VIEW_BYTES = 1024 * 1024
RECORDING_COUNTDOWN = 3.0
MAX_RECORDING_SECONDS = 180.0
MISSING_POSE = (
    "This pose is no longer waiting: it was already saved, or it expired. "
    "Take the photo again if it isn't in your poses folder."
)
MISSING_ANIMATION = (
    "This video is no longer waiting: it was already saved, retaken, or it "
    "expired. Record it again if it isn't in your poses folder."
)
BUSY = (
    "Another video is still being processed or waiting in its preview. "
    "Go to the start page to view or discard it."
)

ROLE_TAKEN = {
    Role.MAIN: "Another device is already the main camera. Close manikin there first.",
    Role.SIDE: "Another device is already the second camera. Close manikin there first.",
}


class _RoleConvertor(Convertor[Role]):
    regex = "|".join(Role)

    def convert(self, value: str) -> Role:
        return Role(value)

    def to_string(self, value: Role) -> str:
        return value.value


register_url_convertor("role", _RoleConvertor())


@dataclass(frozen=True, kw_only=True)
class PendingPose:
    """A pose shown in the preview, waiting for Accept or Retake."""

    photo: Photo
    pose: Pose
    created: float


def create_app(
    *,
    backend: PoseBackend,
    out_dir: Path,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = datetime.now,
    https_url: str | None = None,
) -> Starlette:
    """`https_url` is where browsers allow the camera access that two cameras need."""
    pending: dict[str, PendingPose] = {}
    # At most one video at a time: being uploaded, processed, or previewed.
    job: AnimationJob | None = None
    tasks: TaskGroup | None = None
    cameras = Cameras(clock)

    def expire_pending() -> None:
        t = clock()
        for key in [k for k, p in pending.items() if p.created < t - PENDING_TTL]:
            del pending[key]
        if job is not None and isinstance(job.state, Ready):
            if job.state.finished < t - ANIMATION_TTL:
                discard_job()
        elif job is not None and isinstance(job.state, Recording):
            if job.state.created < t - PENDING_TTL:
                discard_job()

    def discard_job() -> None:
        nonlocal job
        if job is not None:
            job.cancelled.set()
            shutil.rmtree(job.staging, ignore_errors=True)
            job = None

    def current_job(request: Request) -> AnimationJob | None:
        expire_pending()
        if job is None or job.id != request.path_params["job_id"]:
            return None
        return job

    async def index(_: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html")

    async def status(_: Request) -> Response:
        return JSONResponse({"model_loaded": backend.loaded, "https_url": https_url})

    async def create_pose(request: Request) -> Response:
        # Reject oversized uploads before Starlette spools them to disk.
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_PHOTO_BYTES + 64 * 1024:
            return _error(413, "The photo is larger than 50 MB")
        async with request.form(max_files=1, max_fields=0) as form:
            upload = form.get("photo")
            if not isinstance(upload, UploadFile):
                return _error(400, "Send the photo as the 'photo' form field")
            data = await upload.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            return _error(413, "The photo is larger than 50 MB")

        photo = await anyio.to_thread.run_sync(decode_photo, data)
        if isinstance(photo, PhotoError):
            return _error(400, photo.message)
        image = np.asarray(photo.image)
        # Backends serialize GPU work themselves; this keeps the event loop free.
        pose = await anyio.to_thread.run_sync(backend.estimate, image)
        if isinstance(pose, NoPerson):
            return _error(
                422,
                "No person found in the photo. Get the whole body in view, and "
                "move closer if they are small in the picture.",
            )
        if isinstance(pose, EstimateError):
            return _error(422, pose.message)

        pose_id = secrets.token_urlsafe(12)
        pending[pose_id] = PendingPose(photo=photo, pose=pose, created=clock())
        return JSONResponse({"id": pose_id, "preview": preview_json(pose)})

    async def accept_pose(request: Request) -> Response:
        expire_pending()
        pose_id = request.path_params["pose_id"]
        name = await _read_text(request, "name")
        if isinstance(name, Response):
            return name
        # Pop first so a repeated Accept cannot save the same pose twice.
        item = pending.pop(pose_id, None)
        if item is None:
            return _error(404, MISSING_POSE)
        try:
            saved = await anyio.to_thread.run_sync(
                lambda: save_pose(
                    out_dir=out_dir,
                    photo=item.photo,
                    pose=item.pose,
                    name=name,
                    now=now(),
                    backend=backend.name,
                    manikin_version=__version__,
                )
            )
        except BaseException:
            pending[pose_id] = item  # Keep it so Accept can be retried.
            raise
        if isinstance(saved, SaveError):
            pending[pose_id] = item
            log.error("%s", saved.message)
            return _error(500, saved.message)
        log.info("Saved pose to %s", saved)
        return JSONResponse({"saved": saved.name})

    async def discard_pose(request: Request) -> Response:
        pending.pop(request.path_params["pose_id"], None)
        return Response(status_code=204)

    async def create_animation(request: Request) -> Response:
        """Receive a whole video as the request body, with the span to trim."""
        nonlocal job
        expire_pending()
        if job is not None and not isinstance(job.state, Failed):
            return _error(409, BUSY)
        span = _span(request.query_params.get("start"), request.query_params.get("end"))
        if isinstance(span, str):
            return _error(400, span)
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_VIDEO_BYTES:
            return _error(413, "The video is larger than 2 GB")
        assert tasks is not None, "the app's lifespan has not started"

        discard_job()  # A failed job, kept until now to report its error.
        # Called directly so the new job is claimed before any await; a
        # concurrent upload then sees it as busy.
        staging = make_staging_dir(out_dir)
        if isinstance(staging, SaveError):
            return _error(500, staging.message)
        new = job = AnimationJob(staging)
        try:
            received = await _receive_video(request, new.source(), new.cancelled)
        except BaseException:
            if job is new:  # Don't leave the slot taken by a dead upload.
                discard_job()
            raise
        if job is not new:  # Retaken while uploading.
            return _error(404, MISSING_ANIMATION)
        if received is not None:
            discard_job()
            return received

        start_processing(new, *span)
        return JSONResponse(new.status_json())

    def start_processing(started: AnimationJob, start: float, end: float) -> None:
        assert tasks is not None, "the app's lifespan has not started"
        started.state = Trimming()  # The uploads are done; report the next step.

        async def run() -> None:
            await anyio.to_thread.run_sync(
                lambda: process_clip(
                    started, backend, start=start, end=end, clock=clock
                ),
                abandon_on_cancel=True,
            )
            if isinstance(started.state, Failed):
                shutil.rmtree(started.staging, ignore_errors=True)

        tasks.start_soon(run)

    async def server_clock(_: Request) -> Response:
        return JSONResponse({"now": _clock_ms()})

    async def report_camera(request: Request) -> Response:
        """A camera page's heartbeat; the reply tells it what to do."""
        role: Role = request.path_params["role"]
        device = await _read_text(request, "device")
        if isinstance(device, Response):
            return device
        state = await _read_text(request, "state")
        if isinstance(state, Response):
            return state
        expire_pending()
        if not cameras.report(role, device=device, state=state):
            return _error(409, ROLE_TAKEN[role])
        other = cameras.get(role.other)
        recording = job if job and isinstance(job.state, Recording) else None
        return JSONResponse(
            {
                "other": other.state if other else None,
                "recording": recording.status_json() if recording else None,
            }
        )

    async def leave_camera(request: Request) -> Response:
        cameras.leave(
            request.path_params["role"],
            device=request.query_params.get("device", ""),
        )
        return Response(status_code=204)

    async def put_camera_view(request: Request) -> Response:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_VIEW_BYTES:
                return _error(413, "The camera's picture is too large")
        role: Role = request.path_params["role"]
        device = request.query_params.get("device", "")
        if not cameras.set_view(role, bytes(data), device=device):
            return _error(409, ROLE_TAKEN[role])
        return Response(status_code=204)

    async def get_camera_view(request: Request) -> Response:
        view = cameras.view(request.path_params["role"])
        if view is None:
            return Response(status_code=204)
        return Response(view, media_type="image/jpeg")

    async def create_recording(_: Request) -> Response:
        """Start both cameras together, after a countdown."""
        nonlocal job
        expire_pending()
        if job is not None and not isinstance(job.state, Failed):
            return _error(409, BUSY)
        if not cameras.ready:
            return _error(409, "Both cameras must be ready before recording")
        discard_job()
        staging = make_staging_dir(out_dir)
        if isinstance(staging, SaveError):
            return _error(500, staging.message)
        start = _clock_ms() + RECORDING_COUNTDOWN * 1000
        stop = start + MAX_RECORDING_SECONDS * 1000
        job = AnimationJob(staging, Recording(created=clock(), start=start, stop=stop))
        return JSONResponse(job.status_json())

    def current_recording(request: Request) -> tuple[AnimationJob, Recording] | None:
        found = current_job(request)
        if found is None or not isinstance(found.state, Recording):
            return None
        return found, found.state

    async def stop_recording(request: Request) -> Response:
        found = current_recording(request)
        if found is None:
            return _error(404, MISSING_ANIMATION)
        recorded, state = found
        recorded.state = replace(state, stop=min(state.stop, _clock_ms()))
        return JSONResponse(recorded.status_json())

    async def upload_recording(request: Request) -> Response:
        """Receive one camera's whole video as the request body."""
        role: Role = request.path_params["role"]
        found = current_recording(request)
        if found is None:
            return _error(404, MISSING_ANIMATION)
        recorded, _ = found
        try:
            started = float(request.query_params.get("started", ""))
        except ValueError:
            started = math.nan
        if not math.isfinite(started):
            return _error(400, "Send when the video started, in milliseconds")
        # Only a complete video gets its real name; the user may stop waiting.
        partial = recorded.source(role).with_suffix(f".{secrets.token_hex(4)}")
        received = await _receive_video(request, partial, recorded.cancelled)
        if received is not None:
            partial.unlink(missing_ok=True)
            return received
        if job is not recorded or not isinstance(recorded.state, Recording):
            partial.unlink(missing_ok=True)
            return _error(404, MISSING_ANIMATION)
        partial.rename(recorded.source(role))
        recorded.received[role] = started
        return JSONResponse(recorded.status_json())

    async def animate_recording(request: Request) -> Response:
        """Animate a span of the main video, with the side video if it arrived."""
        found = current_recording(request)
        if found is None:
            return _error(404, MISSING_ANIMATION)
        span = _span(request.query_params.get("start"), request.query_params.get("end"))
        if isinstance(span, str):
            return _error(400, span)
        recorded, _ = found
        if Role.MAIN not in recorded.received:
            return _error(409, "The main camera's video has not arrived yet")
        start_processing(recorded, *span)
        return JSONResponse(recorded.status_json())

    async def current_animation(_: Request) -> Response:
        expire_pending()
        return JSONResponse(job.status_json() if job else {"id": None})

    async def animation_status(request: Request) -> Response:
        found = current_job(request)
        if found is None:
            return _error(404, MISSING_ANIMATION)
        return JSONResponse(found.status_json())

    async def animation_preview(request: Request) -> Response:
        found = current_job(request)
        if found is None or not isinstance(found.state, Ready):
            return _error(404, MISSING_ANIMATION)
        ready = found.state
        preview = await anyio.to_thread.run_sync(
            lambda: anim.preview_json(ready.animation, warnings=ready.warnings)
        )
        return JSONResponse(preview)

    async def animation_clip(request: Request) -> Response:
        found = current_job(request)
        if found is None or not isinstance(found.state, Ready):
            return _error(404, MISSING_ANIMATION)
        return FileResponse(found.clip, media_type="video/mp4")

    async def accept_animation(request: Request) -> Response:
        nonlocal job
        found = current_job(request)
        if found is None or not isinstance(found.state, Ready):
            return _error(404, MISSING_ANIMATION)
        ready = found.state
        name = await _read_text(request, "name")
        if isinstance(name, Response):
            return name
        level = await _read_text(request, "smoothing")
        if isinstance(level, Response):
            return level
        smoothing = anim.SMOOTHING_LEVELS.get(level)
        if smoothing is None:
            levels = ", ".join(anim.SMOOTHING_LEVELS)
            return _error(400, f"smoothing must be one of: {levels}")
        if job is not found or found.state is not ready:
            # Accepted or retaken while reading the request.
            return _error(404, MISSING_ANIMATION)
        animation = ready.animation
        # Not Ready, so a repeated Accept can't save it twice, and still the
        # job, so a new video waits.
        found.state = Saving(ready=ready)

        def save() -> Path | SaveError:
            found.keep_only_clips()
            document = anim.animation_file(
                animation,
                smoothing=smoothing,
                backend=backend.name,
                manikin_version=__version__,
            )
            return save_animation(
                staging=found.staging,
                out_dir=out_dir,
                document=document,
                name=name,
                now=now(),
            )

        try:
            saved = await anyio.to_thread.run_sync(save)
        except BaseException:
            found.state = ready  # Keep it so Accept can be retried.
            raise
        if isinstance(saved, SaveError):
            found.state = ready
            log.error("%s", saved.message)
            return _error(500, saved.message)
        if job is found:
            job = None
        log.info("Saved animation to %s", saved)
        return JSONResponse({"saved": saved.name})

    async def discard_animation(request: Request) -> Response:
        found = current_job(request)
        # Accept came first, from another tab: let it finish.
        if found is not None and not isinstance(found.state, Saving):
            discard_job()
        return Response(status_code=204)

    async def housekeeping() -> None:
        while True:
            await anyio.sleep(HOUSEKEEPING_INTERVAL)
            expire_pending()
            await anyio.to_thread.run_sync(backend.unload_if_idle)

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        nonlocal tasks
        await anyio.to_thread.run_sync(remove_stale_staging_dirs, out_dir)
        async with anyio.create_task_group() as group:
            tasks = group
            group.start_soon(housekeeping)
            try:
                yield
            finally:
                discard_job()
                group.cancel_scope.cancel()

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/status", status),
            Route("/api/poses", create_pose, methods=["POST"]),
            Route("/api/poses/{pose_id}/accept", accept_pose, methods=["POST"]),
            Route("/api/poses/{pose_id}", discard_pose, methods=["DELETE"]),
            Route("/api/animations", create_animation, methods=["POST"]),
            Route("/api/animations/current", current_animation),
            Route("/api/animations/{job_id}", animation_status),
            Route("/api/animations/{job_id}", discard_animation, methods=["DELETE"]),
            Route("/api/animations/{job_id}/preview", animation_preview),
            Route("/api/animations/{job_id}/clip.mp4", animation_clip),
            Route(
                "/api/animations/{job_id}/accept", accept_animation, methods=["POST"]
            ),
            Route("/api/clock", server_clock),
            Route("/api/cameras/{role:role}", report_camera, methods=["POST"]),
            Route("/api/cameras/{role:role}", leave_camera, methods=["DELETE"]),
            Route("/api/cameras/{role:role}/view", put_camera_view, methods=["PUT"]),
            Route("/api/cameras/{role:role}/view", get_camera_view),
            Route("/api/recordings", create_recording, methods=["POST"]),
            Route("/api/recordings/{job_id}/stop", stop_recording, methods=["POST"]),
            Route(
                "/api/recordings/{job_id}/animate", animate_recording, methods=["POST"]
            ),
            Route(
                "/api/recordings/{job_id}/videos/{role:role}",
                upload_recording,
                methods=["PUT"],
            ),
            Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        ],
        # Nix store files all have the same mtime, so Starlette's validators can't
        # tell versions apart; never let the phone cache the page or its scripts.
        middleware=[Middleware(_NoStore)],
        lifespan=lifespan,
    )


def preview_json(pose: Pose) -> dict[str, Any]:
    outside = out_of_frame_joints(pose)
    warnings = (
        [f"Outside the photo: {', '.join(j.value for j in outside)}"] if outside else []
    )
    return {
        "joints": {j.value: list(p) for j, p in pose.joints.items()},
        "image_points": {j.value: list(p) for j, p in pose.image_points.items()},
        "image_size": list(pose.image_size),
        "edges": [[a.value, b.value] for a, b in preview_edges()],
        "warnings": warnings,
    }


class _NoStore:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_no_store)


async def _read_text(request: Request, key: str) -> str | Response:
    """A string in an Accept request's JSON body, empty if missing."""
    try:
        body: object = await request.json() if await request.body() else {}
    except ValueError:
        return _error(400, "The request body must be JSON")
    value = cast(dict[str, object], body).get(key, "") if isinstance(body, dict) else ""
    if not isinstance(value, str):
        return _error(400, f"{key} must be a string")
    return value


def _span(start: str | None, end: str | None) -> tuple[float, float] | str:
    """The trim span from query parameters, or an error message."""
    try:
        span = float(start or ""), float(end or "")
    except ValueError:
        return "Send the trim span as start and end query parameters, in seconds"
    first, last = span
    if not (math.isfinite(first) and math.isfinite(last) and 0 <= first < last):
        return "The trim span must have 0 <= start < end"
    # Allow for the phone rounding a full-length selection.
    if last - first > MAX_CLIP_SECONDS + 0.05:
        return f"Trim the video to {MAX_CLIP_SECONDS:.0f} seconds or less"
    return span


async def _receive_video(
    request: Request, path: Path, cancelled: threading.Event
) -> Response | None:
    """Stream the request body to `path`; return an error response on failure."""
    size = 0
    try:
        async with await anyio.open_file(path, "wb") as f:
            async for chunk in request.stream():
                if cancelled.is_set():
                    return _error(404, MISSING_ANIMATION)
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    return _error(413, "The video is larger than 2 GB")
                await f.write(chunk)
    except ClientDisconnect:
        return _error(400, "The upload was interrupted")
    except OSError as e:
        return _error(500, f"Cannot store the upload: {e.strerror or e}")
    if size == 0:
        return _error(400, "Send the video as the request body")
    return None


def _clock_ms() -> float:
    """The time devices align their recordings to."""
    return time.time() * 1000


def _error(status_code: int, message: str) -> Response:
    return JSONResponse({"error": message}, status_code=status_code)
