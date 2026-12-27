import multiprocessing
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from manikin.pose import EstimateError, NoPerson, Pose
from manikin.worker import Estimate, WorkerBackend

IMAGE = np.zeros((2, 2, 3), dtype=np.uint8)


# These run in the worker process. An error is the only result with a message,
# but it also ends the worker, so `record_pid` reports through a file.
def record_pid() -> Estimate:
    def estimate(_: np.ndarray, previous: Pose | None) -> NoPerson:
        with Path(os.environ["MANIKIN_TEST_PIDS"]).open("a") as f:
            f.write(f"{os.getpid()}\n")
        return NoPerson()

    return estimate


def fail() -> Estimate:
    return lambda image, previous: EstimateError(f"no memory for {image.shape}")


def crash() -> Estimate:
    raise RuntimeError("broken model")


def worker_backend(
    create: Callable[[], Estimate], clock: Callable[[], float] = time.monotonic
) -> WorkerBackend:
    return WorkerBackend(name="fake", create=create, idle_timeout=60, clock=clock)


@pytest.fixture
def pids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[int]]:
    path = tmp_path / "pids"
    monkeypatch.setenv("MANIKIN_TEST_PIDS", str(path))
    return lambda: [int(line) for line in path.read_text().split()]


def running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_worker_exits_when_idle_and_restarts(pids: Callable[[], list[int]]) -> None:
    now = [0.0]
    backend = worker_backend(record_pid, clock=lambda: now[0])
    assert not backend.loaded
    assert not backend.unload_if_idle()

    assert backend.estimate(IMAGE) == NoPerson()
    now[0] = 50.0
    assert backend.estimate(IMAGE) == NoPerson()
    first, second = pids()
    assert first == second != os.getpid()

    now[0] = 109.0
    assert not backend.unload_if_idle()
    assert backend.loaded and running(first)
    now[0] = 111.0
    assert backend.unload_if_idle()
    assert not backend.loaded and not running(first)

    assert backend.estimate(IMAGE) == NoPerson()
    assert pids()[-1] != first


def test_worker_killed_while_idle_is_replaced(pids: Callable[[], list[int]]) -> None:
    backend = worker_backend(record_pid)
    assert backend.estimate(IMAGE) == NoPerson()
    (worker,) = (p for p in multiprocessing.active_children() if p.pid == pids()[0])
    worker.kill()
    worker.join()
    assert backend.estimate(IMAGE) == NoPerson()
    first, second = pids()
    assert first != second


def test_error_ends_the_worker() -> None:
    backend = worker_backend(fail)
    assert backend.estimate(IMAGE) == EstimateError("no memory for (2, 2, 3)")
    assert not backend.loaded


def test_crash_is_reported() -> None:
    backend = worker_backend(crash)
    result = backend.estimate(IMAGE)
    assert isinstance(result, EstimateError)
    assert "stopped unexpectedly" in result.message
    assert not backend.loaded
