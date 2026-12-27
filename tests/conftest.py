import io
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from manikin.pose import SKELETON, BoneFrame, Joint, Pose


@pytest.fixture
def sample_pose() -> Pose:
    """A simple pose with every bone and joint, for tests that don't check math."""
    return Pose(
        bones={
            bone: BoneFrame(direction=(0.0, 0.0, 1.0), reference=(0.0, -1.0, 0.0))
            for bone in SKELETON
        },
        joints={joint: (0.0, 0.0, 0.1 * i) for i, joint in enumerate(Joint)},
        image_points={joint: (10.0 + i, 20.0) for i, joint in enumerate(Joint)},
        image_size=(64, 48),
        focal_length=80.0,
        bounds=(10.0, 20.0, 40.0, 40.0),
        facing=0.0,
        position=(0.0, 3.0, 1.0),
    )


@pytest.fixture
def jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buffer, format="JPEG")
    return buffer.getvalue()


def make_video(
    path: Path, *, seconds: float, fps: int = 60, size: str = "64x48", rotate: int = 0
) -> Path:
    """Write a test-pattern MP4 with audio, optionally tagged as rotated."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    command += ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:d={seconds}"]
    command += ["-f", "lavfi", "-i", f"sine=d={seconds}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"]
    if rotate:
        plain = path.with_suffix(".plain.mp4")
        subprocess.run([*command, str(plain)], check=True)
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        command += ["-display_rotation", str(rotate), "-i", str(plain), "-c", "copy"]
    subprocess.run([*command, str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three seconds at 60 fps, 64x48."""
    return make_video(tmp_path_factory.mktemp("video") / "v.mp4", seconds=3)
