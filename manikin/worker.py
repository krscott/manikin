"""Runs the pose model in a worker process that exists only while it is in use.

A CUDA context holds hundreds of MB of GPU memory until its process exits, even
with no model loaded, so unloading means ending the process.
"""

import logging
import multiprocessing
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path

import numpy as np
from setproctitle import setproctitle

from manikin.pose import EstimateError, NoPerson, Pose
from manikin.weights import BACKEND_NAME

log = logging.getLogger(__name__)

type Estimate = Callable[[np.ndarray, Pose | None], Pose | NoPerson | EstimateError]


@dataclass(frozen=True, kw_only=True)
class _Worker:
    process: SpawnProcess
    connection: Connection


class WorkerBackend:
    """Thread-safe pose estimation in a worker started on demand.

    `create` runs in the worker and returns its estimate function. It must be
    picklable.
    """

    def __init__(
        self,
        *,
        name: str,
        create: Callable[[], Estimate],
        idle_timeout: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._create = create
        self._idle_timeout = idle_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._worker: _Worker | None = None
        self._last_used = 0.0

    @property
    def loaded(self) -> bool:
        return self._worker is not None

    def estimate(
        self, image: np.ndarray, previous: Pose | None = None
    ) -> Pose | NoPerson | EstimateError:
        """Estimate the pose of the person in an upright RGB image.

        For a frame of a clip, `previous` is the person's pose in the frame
        before, to follow them instead of searching the whole image.
        """
        with self._lock:
            # The system may have killed an idle worker, such as to free memory.
            if self._worker is None or not self._worker.process.is_alive():
                self._stop()
                self._worker = _start(self._create)
            result = _request(self._worker, image, previous)
            self._last_used = self._clock()
            if isinstance(result, EstimateError):
                # Free the GPU, which may be out of memory, and start afresh.
                self._stop()
            return result

    def unload_if_idle(self) -> bool:
        with self._lock:
            if self._worker is None:
                return False
            if self._clock() - self._last_used < self._idle_timeout:
                return False
            self._stop()
            log.info("Unloaded the pose model after %.0f s idle", self._idle_timeout)
            return True

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.process.kill()  # It has no state worth a clean exit.
            self._worker.process.join()
            self._worker.connection.close()
            self._worker = None


def sam_worker_backend(*, model_dir: Path, idle_timeout: float) -> WorkerBackend:
    return WorkerBackend(
        name=BACKEND_NAME,
        create=partial(_create_sam, model_dir),
        idle_timeout=idle_timeout,
    )


def _create_sam(model_dir: Path) -> Estimate:
    # Imported here so that only the worker loads torch.
    from manikin.sam_backend import SamBackend

    return SamBackend(model_dir).estimate


def _start(create: Callable[[], Estimate]) -> _Worker:
    # CUDA does not work in forked processes.
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    process = context.Process(
        target=_work, args=(theirs, create, log.getEffectiveLevel()), daemon=True
    )
    process.start()
    # Only the worker holds its end now, so its death ends our recv().
    theirs.close()
    return _Worker(process=process, connection=ours)


def _request(
    worker: _Worker, image: np.ndarray, previous: Pose | None
) -> Pose | NoPerson | EstimateError:
    try:
        worker.connection.send((image, previous))
        result: Pose | NoPerson | EstimateError = worker.connection.recv()
        return result
    except (EOFError, OSError):
        worker.process.join(timeout=5)  # For its exit code; it may be hung.
        log.error("The pose worker exited with code %s", worker.process.exitcode)
        return EstimateError(
            "The pose model stopped unexpectedly. Try again; if it keeps "
            "happening, check manikin's log."
        )


def _work(
    connection: Connection, create: Callable[[], Estimate], log_level: int
) -> None:
    setproctitle("manikin-worker")
    # Ctrl-C reaches the whole process group; the server decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=log_level, format="%(message)s")
    estimate = create()
    while True:
        try:
            image, previous = connection.recv()
        except EOFError:  # The server is gone.
            return
        connection.send(estimate(image, previous))
