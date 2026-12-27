"""Manual tests that run SAM 3D Body on the GPU. Run with `just test-gpu`.

They need the model weights (see 'Model weights' in the README) and a CUDA GPU.
Set MANIKIN_UPDATE_FIXTURES=1 to rewrite tests/data/kungfu.pose.json and
tests/data/kettlebell.animation.json instead of comparing against them.
"""

import json
import math
import multiprocessing
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from manikin import __version__
from manikin.animation import Animation, animation_file
from manikin.animation_job import AnimationJob, Ready, process_clip
from manikin.config import defaults
from manikin.photo import Photo, decode_photo
from manikin.pose import SKELETON, Bone, Joint, NoPerson, Pose, pose_file
from manikin.root_motion import DEFAULT_SMOOTHING
from manikin.weights import BACKEND_NAME, missing_weights_error
from manikin.worker import WorkerBackend, sam_worker_backend

pytestmark = pytest.mark.gpu

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "kungfu.pose.json"
VIDEO = DATA / "kettlebell.mp4"
ANIMATION_FIXTURE = DATA / "kettlebell.animation.json"


@pytest.fixture(scope="module")
def model_dir() -> Path:
    path = Path(os.environ.get("MANIKIN_MODEL_DIR") or defaults()["model_dir"])
    error = missing_weights_error(path)
    if error is not None:
        pytest.skip(error)
    return path


@pytest.fixture(scope="module")
def backend(model_dir: Path) -> WorkerBackend:
    return sam_worker_backend(model_dir=model_dir, idle_timeout=0)


@pytest.fixture(scope="module")
def kungfu(backend: WorkerBackend) -> tuple[Photo, Pose]:
    photo = decode_photo((DATA / "kungfu.jpg").read_bytes())
    assert isinstance(photo, Photo)
    pose = backend.estimate(np.asarray(photo.image))
    assert isinstance(pose, Pose), pose
    return photo, pose


def test_pose_matches_fixture(kungfu: tuple[Photo, Pose]) -> None:
    _, pose = kungfu
    document = pose_file(pose, backend=BACKEND_NAME, manikin_version=__version__)
    if os.environ.get("MANIKIN_UPDATE_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(document, indent=2) + "\n")
    expected = json.loads(FIXTURE.read_text())
    for bone, spec in expected["bones"].items():
        for key in ("direction", "reference"):
            angle = _angle(document["bones"][bone][key], spec[key])
            assert angle < 3.0, f"{bone} {key} moved {angle:.1f}°"


def test_raised_knee_and_extended_arms(kungfu: tuple[Photo, Pose]) -> None:
    """Sanity checks a person can verify by looking at the photo."""
    _, pose = kungfu
    joints = pose.joints
    # The subject's left knee is raised to hip height; the right leg stands.
    assert joints[Joint.KNEE_L][2] > joints[Joint.KNEE_R][2] + 0.3
    # Both arms reach out to their own side.
    assert joints[Joint.WRIST_L][0] > joints[Joint.SHOULDER_L][0] + 0.2
    assert joints[Joint.WRIST_R][0] < joints[Joint.SHOULDER_R][0] - 0.2
    # The pelvis faces -Y after removing camera yaw.
    forward = pose.bones[Bone.PELVIS].reference
    assert forward[1] < -0.9


def test_image_points_land_on_the_person(kungfu: tuple[Photo, Pose]) -> None:
    photo, pose = kungfu
    assert pose.image_size == photo.image.size
    # Rough bounds of the person in the 960x1440 photo.
    for joint, (x, y) in pose.image_points.items():
        assert 250 < x < 900 and 550 < y < 1250, f"{joint} at {(x, y)}"


def test_scenery_has_no_person(
    backend: WorkerBackend, kungfu: tuple[Photo, Pose]
) -> None:
    """The model returns a body for any image; the backend must reject it."""
    photo, _ = kungfu
    above_the_person = np.asarray(photo.image)[:500]
    assert backend.estimate(above_the_person) == NoPerson()


def test_all_bones_present(kungfu: tuple[Photo, Pose]) -> None:
    _, pose = kungfu
    assert set(pose.bones) == set(SKELETON)


def _angle(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def gpu_pids() -> set[int]:
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    result = subprocess.run(query, capture_output=True, text=True, check=True)
    return {int(line) for line in result.stdout.split()}


def test_idle_unload_leaves_nothing_on_the_gpu(backend: WorkerBackend) -> None:
    photo = decode_photo((DATA / "kungfu.jpg").read_bytes())
    assert isinstance(photo, Photo)
    assert isinstance(backend.estimate(np.asarray(photo.image)), Pose)
    (worker,) = multiprocessing.active_children()
    assert worker.pid in gpu_pids()

    assert backend.unload_if_idle()
    assert gpu_pids().isdisjoint({worker.pid, os.getpid()})


@pytest.fixture(scope="module")
def kettlebell(
    backend: WorkerBackend, tmp_path_factory: pytest.TempPathFactory
) -> Animation:
    job = AnimationJob(tmp_path_factory.mktemp("job"))
    shutil.copy(VIDEO, job.source())
    process_clip(job, backend, start=0, end=60, clock=time.monotonic)
    assert isinstance(job.state, Ready), job.state
    return job.state.animation


def test_animation_matches_fixture(kettlebell: Animation) -> None:
    document = animation_file(
        kettlebell,
        smoothing=DEFAULT_SMOOTHING,
        backend=BACKEND_NAME,
        manikin_version=__version__,
    )
    if os.environ.get("MANIKIN_UPDATE_FIXTURES") == "1":
        ANIMATION_FIXTURE.write_text(json.dumps(document, separators=(",", ":")))
    expected = json.loads(ANIMATION_FIXTURE.read_text())
    assert len(document["frames"]) == len(expected["frames"])
    for index, (got, want) in enumerate(zip(document["frames"], expected["frames"])):
        assert (got is None) == (want is None), index
        if want is not None:
            _assert_pose_close(got, want, where=f"frame {index}")


def _assert_pose_close(got: dict[str, Any], want: dict[str, Any], where: str) -> None:
    for name, root in want["roots"].items():
        assert math.dist(got["roots"][name], root) < 0.05, f"{where}: {name}"
    for bone, spec in want["bones"].items():
        for key in ("direction", "reference"):
            angle = _angle(got["bones"][bone][key], spec[key])
            # GPU rounding carries from frame to frame, so runs differ by up to 4°.
            assert angle < 6.0, f"{where}: {bone} {key} moved {angle:.1f}°"


def test_kettlebell_overhead_and_lunges(kettlebell: Animation) -> None:
    """Sanity checks a person can verify by watching the video."""
    poses = [pose for pose in kettlebell.frames if pose is not None]
    assert len(poses) == len(kettlebell.frames)
    # The kettlebell goes overhead: a wrist above the top of the head.
    overhead = [
        max(pose.joints[Joint.WRIST_L][2], pose.joints[Joint.WRIST_R][2])
        - pose.joints[Joint.HEAD_TOP][2]
        for pose in poses
    ]
    assert max(overhead) > 0.0 and min(overhead) < -0.5
    # Lunges: one knee drops well below the other.
    knees = [
        abs(pose.joints[Joint.KNEE_L][2] - pose.joints[Joint.KNEE_R][2])
        for pose in poses
    ]
    assert max(knees) > 0.2
