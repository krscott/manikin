import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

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
        assert c.get("/api/status").json() == {"model_loaded": False}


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
