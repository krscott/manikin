"""Trim uploaded videos into clips and read their frames."""

import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAX_CLIP_SECONDS = 60.0
# Frames above this rate are dropped; every remaining frame is estimated.
MAX_FPS = 30
# Longest side of the saved clip. The backend downsizes frames anyway.
MAX_SIZE = 1920


@dataclass(frozen=True)
class ClipError:
    message: str


@dataclass(frozen=True, kw_only=True)
class ClipInfo:
    fps: float
    frame_count: int


def trim_clip(source: Path, out: Path, *, start: float, end: float) -> ClipError | None:
    """Re-encode `source` from `start` to `end` seconds as an upright H.264 MP4.

    Re-encoding cuts exactly at `start`, so the clip's frame times match the
    animation's. ffmpeg applies the phone's rotation metadata.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return ClipError("ffmpeg is not on PATH; manikin needs it to read videos")
    filters = (
        # Timestamps here count from `start`. Keep the span, and start the
        # video at 0 even if its track starts after the audio's, so frame i is
        # at i / fps.
        f"trim=end={end - start:.3f},setpts=PTS-STARTPTS,"
        # A filter rather than -fpsmax, which keeps the first few frames at the
        # source's spacing; this keeps each frame near its time.
        f"fps=fps='min(source_fps,{MAX_FPS})',"
        f"scale=w='min({MAX_SIZE},iw)':h='min({MAX_SIZE},ih)'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        # Stops reading the source after the span.
        "-t",
        f"{end - start:.3f}",
        "-map",
        "0:v:0",
        "-vf",
        filters,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(out),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()[-3:]
        return ClipError(
            "The video could not be read. Try recording it again, or choose a "
            f"different video. (ffmpeg: {' '.join(detail) or result.returncode})"
        )
    return None


def clip_info(path: Path) -> ClipInfo | ClipError:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if fps <= 0 or count <= 0:
        return ClipError("The trimmed video has no frames; choose a longer span")
    return ClipInfo(fps=fps, frame_count=count)


def read_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield each frame as an upright RGB image."""
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
