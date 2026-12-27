import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from manikin.cameras import PRESENCE_TIMEOUT
from manikin.clip import read_frames, trim_clip
from manikin.pose import EstimateError, NoPerson, Pose
from manikin.root_motion import DEFAULT_SMOOTHING, SMOOTHINGS
from manikin.saved_pose import STAGING_PREFIX
from manikin.server import ANIMATION_TTL, MAX_PHOTO_BYTES, PENDING_TTL, create_app

type Result = Pose | NoPerson | EstimateError


class FakeBackend:
    name = "fake"

    def __init__(self, result: Result | Callable[[int], Result]) -> None:
        """`result`, or a function from the image's index to its result."""
        self.result = result
        self.images: list[np.ndarray] = []
        self.previous: list[Pose | None] = []

    @property
    def loaded(self) -> bool:
        return bool(self.images)

    def estimate(self, image: np.ndarray, previous: Pose | None = None) -> Result:
        self.images.append(image)
        self.previous.append(previous)
        if callable(self.result):
            return self.result(len(self.images) - 1)
        return self.result

    def unload_if_idle(self) -> bool:
        return False


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def client(backend: FakeBackend, out_dir: Path, clock: Clock) -> TestClient:
    app = create_app(
        backend=backend,
        out_dir=out_dir,
        clock=clock,
        now=lambda: datetime(2026, 11, 21, 12, 0, 0),
    )
    return TestClient(app)


def upload(c: TestClient, data: bytes) -> dict[str, object]:
    response = c.post("/api/poses", files={"photo": ("p.jpg", data, "image/jpeg")})
    body: dict[str, object] = response.json()
    body["status"] = response.status_code
    return body


def test_index_and_status(tmp_path: Path, sample_pose: Pose, clock: Clock) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        index = c.get("/")
        assert "<title>manikin</title>" in index.text
        assert index.headers["cache-control"] == "no-store"
        script = c.get("/static/app.js")
        assert script.status_code == 200
        assert script.headers["cache-control"] == "no-store"
        assert c.get("/api/status").json() == {
            "model_loaded": False,
            "https_url": None,
        }


def test_preview_then_accept(
    tmp_path: Path, sample_pose: Pose, jpeg_bytes: bytes, clock: Clock
) -> None:
    backend = FakeBackend(sample_pose)
    with client(backend, tmp_path, clock) as c:
        body = upload(c, jpeg_bytes)
        assert body["status"] == 200
        preview = body["preview"]
        assert isinstance(preview, dict)
        assert preview["image_size"] == [64, 48]
        assert preview["warnings"] == []
        assert backend.images[0].shape == (48, 64, 3)

        accepted = c.post(f"/api/poses/{body['id']}/accept", json={"name": "Kick"})
        assert accepted.json() == {"saved": "20261121-120000-kick"}
        assert (tmp_path / "20261121-120000-kick" / "pose.json").is_file()

        again = c.post(f"/api/poses/{body['id']}/accept", json={})
        assert again.status_code == 404


def test_retake_discards(
    tmp_path: Path, sample_pose: Pose, jpeg_bytes: bytes, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        body = upload(c, jpeg_bytes)
        assert c.delete(f"/api/poses/{body['id']}").status_code == 204
        assert c.post(f"/api/poses/{body['id']}/accept").status_code == 404
    assert not tmp_path.exists() or not any(tmp_path.iterdir())


def test_pending_poses_expire(
    tmp_path: Path, sample_pose: Pose, jpeg_bytes: bytes, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        body = upload(c, jpeg_bytes)
        clock.now += PENDING_TTL + 1
        assert c.post(f"/api/poses/{body['id']}/accept").status_code == 404


def test_errors(tmp_path: Path, jpeg_bytes: bytes, clock: Clock) -> None:
    backend = FakeBackend(NoPerson())
    with client(backend, tmp_path, clock) as c:
        assert upload(c, jpeg_bytes) == {
            "error": "No person found in the photo. Get the whole body in view, and move closer if they are small in the picture.",
            "status": 422,
        }
        bad = upload(c, b"nope")
        assert bad["status"] == 400 and "Unsupported" in str(bad["error"])
        missing = c.post("/api/poses", data={"other": "x"})
        assert missing.status_code == 400


def test_failed_save_keeps_the_pose(
    tmp_path: Path, sample_pose: Pose, jpeg_bytes: bytes, clock: Clock
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    with client(FakeBackend(sample_pose), blocker / "poses", clock) as c:
        body = upload(c, jpeg_bytes)
        for _ in range(2):  # Still pending after the first failure.
            failed = c.post(f"/api/poses/{body['id']}/accept", json={})
            assert failed.status_code == 500
            assert "Cannot write to" in failed.json()["error"]


def test_accept_rejects_invalid_json(
    tmp_path: Path, sample_pose: Pose, jpeg_bytes: bytes, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        body = upload(c, jpeg_bytes)
        bad = c.post(f"/api/poses/{body['id']}/accept", content=b"{nope")
        assert bad.status_code == 400
        assert c.post(f"/api/poses/{body['id']}/accept").status_code == 200


def test_oversized_upload_rejected_by_length(
    tmp_path: Path, sample_pose: Pose, clock: Clock
) -> None:
    backend = FakeBackend(sample_pose)
    with client(backend, tmp_path, clock) as c:
        response = c.post(
            "/api/poses",
            content=b"x",
            headers={"content-length": str(MAX_PHOTO_BYTES * 2)},
        )
        assert response.status_code == 413
        assert backend.images == []


def upload_video(
    c: TestClient, video: Path, start: float = 0.5, end: float = 1.5
) -> dict[str, object]:
    response = c.post(
        f"/api/animations?start={start}&end={end}", content=video.read_bytes()
    )
    body: dict[str, object] = response.json()
    body["status"] = response.status_code
    return body


def wait_for_job(c: TestClient, job_id: object) -> dict[str, object]:
    status: dict[str, object] = {}
    for _ in range(200):
        status = c.get(f"/api/animations/{job_id}").json()
        if status["state"] in ("ready", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError(f"job still {status}")


def staging_dirs(out_dir: Path) -> list[Path]:
    return list(out_dir.glob(f"{STAGING_PREFIX}*"))


def test_video_preview_then_accept(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    # Every fourth frame has no person.
    backend = FakeBackend(lambda i: NoPerson() if i % 4 == 1 else sample_pose)
    with client(backend, tmp_path, clock) as c:
        created = upload_video(c, video)
        assert created["status"] == 200
        status = wait_for_job(c, created["id"])
        assert status["state"] == "ready", status
        # Each frame follows the person from the frame before, if one was found.
        assert backend.previous[:4] == [None, sample_pose, None, sample_pose]
        assert c.get("/api/animations/current").json()["id"] == created["id"]

        preview = c.get(f"/api/animations/{created['id']}/preview").json()
        assert preview["fps"] == 30
        assert len(preview["frames"]) == 30
        assert preview["frames"][1] is None
        assert preview["warnings"][0].startswith("No person found in")
        clip = c.get(f"/api/animations/{created['id']}/clip.mp4")
        assert clip.headers["content-type"] == "video/mp4"

        bad = c.post(
            f"/api/animations/{created['id']}/accept", json={"smoothing": "max"}
        )
        assert bad.status_code == 400
        assert ", ".join(SMOOTHINGS) in bad.json()["error"]

        accepted = c.post(
            f"/api/animations/{created['id']}/accept",
            json={"name": "Hop", "smoothing": DEFAULT_SMOOTHING},
        )
        assert accepted.json() == {"saved": "20261121-120000-hop"}
        saved = tmp_path / "20261121-120000-hop"
        assert sorted(p.name for p in saved.iterdir()) == ["animation.json", "clip.mp4"]
        document = json.loads((saved / "animation.json").read_text())
        assert document["frames"][1] is None
        assert document["smoothing"] == DEFAULT_SMOOTHING
        assert staging_dirs(tmp_path) == []

        again = c.post(f"/api/animations/{created['id']}/accept", json={})
        assert again.status_code == 404
        assert c.get("/api/animations/current").json() == {"id": None}


def test_one_video_at_a_time(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        first = upload_video(c, video)
        wait_for_job(c, first["id"])
        busy = upload_video(c, video)
        assert busy["status"] == 409

        assert c.delete(f"/api/animations/{first['id']}").status_code == 204
        assert staging_dirs(tmp_path) == []
        assert upload_video(c, video)["status"] == 200


def test_failed_video_save_keeps_it_ready(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        created = upload_video(c, video)
        wait_for_job(c, created["id"])
        tmp_path.chmod(0o500)  # Saving renames into out_dir, which now fails.
        try:
            failed = c.post(
                f"/api/animations/{created['id']}/accept", json={"smoothing": "off"}
            )
        finally:
            tmp_path.chmod(0o700)
        assert failed.status_code == 500
        assert c.get(f"/api/animations/{created['id']}").json()["state"] == "ready"
        assert upload_video(c, video)["status"] == 409
        saved = c.post(
            f"/api/animations/{created['id']}/accept", json={"smoothing": "off"}
        )
        assert saved.status_code == 200


def test_ready_video_expires(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        created = upload_video(c, video)
        wait_for_job(c, created["id"])
        clock.now += ANIMATION_TTL - 1
        assert c.get(f"/api/animations/{created['id']}").status_code == 200
        clock.now += 2
        assert c.get(f"/api/animations/{created['id']}").status_code == 404
        assert staging_dirs(tmp_path) == []


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (NoPerson(), "No person found in the video"),
        (EstimateError("Not enough free GPU memory"), "Not enough free GPU memory"),
    ],
)
def test_failed_video(
    tmp_path: Path, video: Path, clock: Clock, result: Result, message: str
) -> None:
    with client(FakeBackend(result), tmp_path, clock) as c:
        created = upload_video(c, video)
        status = wait_for_job(c, created["id"])
        assert status["state"] == "failed"
        assert status["error"] == message
        assert staging_dirs(tmp_path) == []
        # A failed job doesn't block the next video.
        assert upload_video(c, video)["status"] == 200


def test_unreadable_video_fails(
    tmp_path: Path, sample_pose: Pose, clock: Clock
) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with client(FakeBackend(sample_pose), tmp_path / "out", clock) as c:
        status = wait_for_job(c, upload_video(c, bad)["id"])
        assert "could not be read" in str(status["error"])


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("", "query parameters"),
        ("start=2&end=1", "0 <= start < end"),
        ("start=0&end=nan", "0 <= start < end"),
        ("start=0&end=61", "60 seconds or less"),
    ],
)
def test_video_span_errors(
    tmp_path: Path, sample_pose: Pose, clock: Clock, query: str, message: str
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        response = c.post(f"/api/animations?{query}", content=b"x")
        assert response.status_code == 400
        assert message in response.json()["error"]


def test_empty_video_upload(tmp_path: Path, sample_pose: Pose, clock: Clock) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        response = c.post("/api/animations?start=0&end=1", content=b"")
        assert response.status_code == 400
        assert staging_dirs(tmp_path) == []
        assert c.get("/api/animations/current").json() == {"id": None}


def test_stale_staging_removed_at_startup(
    tmp_path: Path, sample_pose: Pose, clock: Clock
) -> None:
    stale = tmp_path / f"{STAGING_PREFIX}abc"
    stale.mkdir()
    (stale / "source").write_bytes(b"x")
    with client(FakeBackend(sample_pose), tmp_path, clock):
        assert not stale.exists()


def report(
    c: TestClient, role: str, device: str = "", state: str = "ready"
) -> dict[str, Any]:
    response = c.post(
        f"/api/cameras/{role}", json={"device": device or role, "state": state}
    )
    body: dict[str, Any] = response.json()
    body["status"] = response.status_code
    return body


def start_recording(c: TestClient) -> dict[str, Any]:
    report(c, "main")
    report(c, "side")
    response = c.post("/api/recordings")
    assert response.status_code == 200, response.text
    recording: dict[str, Any] = response.json()
    return recording


def send(c: TestClient, job_id: str, role: str, data: bytes, started: float) -> int:
    response = c.put(
        f"/api/recordings/{job_id}/videos/{role}?started={started}", content=data
    )
    return response.status_code


def test_cameras_see_each_other(
    tmp_path: Path, sample_pose: Pose, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        assert report(c, "main")["other"] is None
        assert report(c, "side", state="starting")["other"] == "ready"
        taken = report(c, "side", device="third")
        assert taken["status"] == 409
        assert c.post("/api/recordings").status_code == 409  # Side isn't ready.

        assert c.get("/api/cameras/main/view").status_code == 204
        assert (
            c.put("/api/cameras/main/view?device=main", content=b"jpeg").status_code
            == 204
        )
        other = c.put("/api/cameras/main/view?device=third", content=b"x")
        assert other.status_code == 409
        assert c.get("/api/cameras/main/view").content == b"jpeg"

        # Leaving, or going silent, frees the role.
        c.delete("/api/cameras/side?device=third")
        assert report(c, "main")["other"] == "starting"
        c.delete("/api/cameras/side?device=side")
        assert report(c, "main")["other"] is None
        clock.now += PRESENCE_TIMEOUT + 1
        assert report(c, "main", device="new")["status"] == 200
        assert c.post("/api/cameras/third", json={}).status_code == 404


def test_two_camera_recording(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        recording = start_recording(c)
        job_id = recording["id"]
        assert report(c, "side")["recording"] == recording
        assert upload_video(c, video)["status"] == 409
        stopped = c.post(f"/api/recordings/{job_id}/stop").json()
        assert stopped["stop"] < recording["stop"]

        animate = f"/api/recordings/{job_id}/animate?start=1&end=2"
        data = video.read_bytes()
        # The side camera started half a second before the main one.
        assert send(c, job_id, "side", data, 1000) == 200
        assert c.post(animate).status_code == 409
        assert send(c, job_id, "main", data, 1500) == 200
        status = c.get(f"/api/animations/{job_id}").json()
        assert status["received"] == ["main", "side"]
        assert c.post(animate).status_code == 200
        assert wait_for_job(c, job_id)["state"] == "ready"
        assert report(c, "side")["recording"] is None

        # The fake backend sees the same picture from both cameras.
        preview = c.get(f"/api/animations/{job_id}/preview").json()
        assert preview["warnings"][0].startswith("Used only the main camera")
        assert len(preview["frames"]) == 30
        saved = c.post(f"/api/animations/{job_id}/accept", json={"smoothing": "off"})
        files = tmp_path / saved.json()["saved"]
        assert sorted(p.name for p in files.iterdir()) == [
            "animation.json",
            "clip.mp4",
            "side.mp4",
        ]
        # Frames at the same time: 1 s into the main video, 1.5 s into the side.
        side = next(read_frames(files / "side.mp4"))
        expected = next(read_frames(trimmed(video, tmp_path / "e.mp4", 1.5, 2.5)))
        assert np.abs(side.astype(int) - expected).mean() < 3


def trimmed(video: Path, out: Path, start: float, end: float) -> Path:
    assert trim_clip(video, out, start=start, end=end) is None
    return out


def test_recording_goes_on_without_the_second_video(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        job_id = start_recording(c)["id"]
        assert send(c, job_id, "main", video.read_bytes(), 0) == 200
        c.post(f"/api/recordings/{job_id}/animate?start=0&end=1")
        # Too late to be used.
        assert send(c, job_id, "side", video.read_bytes(), 0) == 404
        assert wait_for_job(c, job_id)["state"] == "ready"
        preview = c.get(f"/api/animations/{job_id}/preview").json()
        assert "did not arrive" in preview["warnings"][0]


@pytest.mark.parametrize(
    ("data", "started", "message"),
    [(b"junk", 0, "could not be read"), (None, 60_000, "was not recording")],
)
def test_unusable_second_video(
    tmp_path: Path,
    sample_pose: Pose,
    video: Path,
    clock: Clock,
    data: bytes | None,
    started: float,
    message: str,
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        job_id = start_recording(c)["id"]
        send(c, job_id, "main", video.read_bytes(), 0)
        send(c, job_id, "side", data or video.read_bytes(), started)
        c.post(f"/api/recordings/{job_id}/animate?start=0&end=1")
        assert wait_for_job(c, job_id)["state"] == "ready"
        preview = c.get(f"/api/animations/{job_id}/preview").json()
        assert message in preview["warnings"][0]


def test_side_camera_failure_keeps_the_main_result(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    backend = FakeBackend(
        lambda i: sample_pose if i < 30 else EstimateError("Not enough GPU memory")
    )
    with client(backend, tmp_path, clock) as c:
        job_id = start_recording(c)["id"]
        for role in ("main", "side"):
            assert send(c, job_id, role, video.read_bytes(), 0) == 200
        c.post(f"/api/recordings/{job_id}/animate?start=0&end=1")
        assert wait_for_job(c, job_id)["state"] == "ready"
        preview = c.get(f"/api/animations/{job_id}/preview").json()
        assert "Not enough GPU memory" in preview["warnings"][0]


def test_saves_no_untrimmed_video(
    tmp_path: Path, sample_pose: Pose, video: Path, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        job_id = start_recording(c)["id"]
        assert send(c, job_id, "main", video.read_bytes(), 0) == 200
        # The second camera started after the trimmed span.
        assert send(c, job_id, "side", video.read_bytes(), 60_000) == 200
        c.post(f"/api/recordings/{job_id}/animate?start=0&end=1")
        assert wait_for_job(c, job_id)["state"] == "ready"
        [staging] = staging_dirs(tmp_path)
        (staging / "side-source.0123").write_bytes(b"still uploading")
        saved = c.post(f"/api/animations/{job_id}/accept", json={"smoothing": "off"})
        files = tmp_path / saved.json()["saved"]
        assert sorted(p.name for p in files.iterdir()) == ["animation.json", "clip.mp4"]


def test_abandoned_recording_expires(
    tmp_path: Path, sample_pose: Pose, clock: Clock
) -> None:
    with client(FakeBackend(sample_pose), tmp_path, clock) as c:
        job_id = start_recording(c)["id"]
        assert send(c, job_id, "main", b"", 0) == 400
        clock.now += PENDING_TTL + 1
        assert c.get(f"/api/animations/{job_id}").status_code == 404
        assert staging_dirs(tmp_path) == []
