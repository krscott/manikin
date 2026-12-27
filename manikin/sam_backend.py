"""SAM 3D Body backend. `worker` runs it in a process of its own."""

import contextlib
import io
import logging
import time
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from manikin.mhr import (
    Array,
    MhrState,
    check_skeleton,
    joint_positions,
    pose_from_mhr,
    project,
)
from manikin.person import find_person, points_bounds
from manikin.pose import EstimateError, Joint, NoPerson, Pose, Vec2
from manikin.weights import HF_REPO, HF_REVISION, missing_weights_error

log = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class _Loaded:
    estimator: Any  # sam_3d_body.SAM3DBodyEstimator
    rest: MhrState


class SamBackend:
    """Pose estimation that loads the model with the first image."""

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._loaded: _Loaded | None = None

    def estimate(
        self, image: np.ndarray, previous: Pose | None = None
    ) -> Pose | NoPerson | EstimateError:
        """Estimate the pose of the person in an upright RGB image.

        For a frame of a clip, `previous` is the person's pose in the frame
        before, to follow them instead of searching the whole image.
        """
        try:
            return self._load_and_estimate(image, previous)
        except RuntimeError as e:
            # CUDA context and cuBLAS failures report OOM as a plain RuntimeError.
            if not isinstance(e, torch.OutOfMemoryError) and not any(
                text in str(e) for text in ("out of memory", "ALLOC_FAILED")
            ):
                raise
            log.warning("Out of GPU memory while estimating a pose: %s", e)
            return EstimateError(
                "Not enough free GPU memory (manikin needs about 4 GB). "
                "Close other GPU apps and try again."
            )

    def _load_and_estimate(
        self, image: np.ndarray, previous: Pose | None
    ) -> Pose | NoPerson | EstimateError:
        if self._loaded is None:
            loaded = self._load()
            if isinstance(loaded, EstimateError):
                return loaded
            self._loaded = loaded
        return _estimate(self._loaded, image, previous)

    def _load(self) -> _Loaded | EstimateError:
        error = missing_weights_error(self._model_dir)
        if error is not None:
            return EstimateError(error)

        log.info("Loading the pose model from %s", self._model_dir)
        start = time.monotonic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Upstream warns about optional deps.
            from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

        if not torch.cuda.is_available():
            return EstimateError("CUDA is not available; SAM 3D Body needs a GPU")

        model: Any
        model_cfg: Any
        with _quiet():
            model, model_cfg = load_sam_3d_body(
                checkpoint_path=str(self._model_dir / "model.ckpt"),
                mhr_path=str(self._model_dir / "assets" / "mhr_model.pt"),
            )
            estimator = SAM3DBodyEstimator(model, model_cfg)
        head: Any = model.head_pose

        parents = head.mhr.character_torch.skeleton.joint_parents.cpu().numpy()
        skeleton_error = check_skeleton(parents)
        if skeleton_error is not None:
            return EstimateError(
                f"{skeleton_error}. manikin supports {HF_REPO} "
                f"revision {HF_REVISION}."
            )

        def zeros(n: int) -> Any:
            return torch.zeros(1, n, device="cuda")

        with torch.no_grad():
            _, keypoints, joints, rotations = head.mhr_forward(
                global_trans=zeros(3),
                global_rot=zeros(3),
                body_pose_params=zeros(133),
                hand_pose_params=zeros(108),
                scale_params=zeros(28),
                shape_params=zeros(45),
                expr_params=zeros(72),
                return_keypoints=True,
                return_joint_coords=True,
                return_joint_rotations=True,
            )
        rest = MhrState(
            joints=_numpy(joints),
            rotations=_numpy(rotations),
            keypoints=_numpy(keypoints)[:70],
        )
        log.info("Loaded the pose model in %.1f s", time.monotonic() - start)
        return _Loaded(estimator=estimator, rest=rest)


def _estimate(
    loaded: _Loaded, image: np.ndarray, previous: Pose | None
) -> Pose | NoPerson | EstimateError:
    height, width = image.shape[:2]
    size = (width, height)

    def estimate(bounds: Array | None) -> dict[str, Any] | None:
        outputs: list[dict[str, Any]] = loaded.estimator.process_one_image(
            image,
            bboxes=None if bounds is None else bounds[None],
            inference_type="body",
        )
        return outputs[0] if outputs else None

    bounds: Array | None = None
    if previous is not None:
        points = np.array(list(previous.image_points.values()))
        bounds = points_bounds(points, image_size=size)
    with _quiet():
        out = find_person(estimate, bounds=bounds, image_size=size)
    if out is None:
        return NoPerson()

    flip = np.array([1.0, -1.0, -1.0])  # SAM 3D Body camera frame -> MHR frame.
    posed = MhrState(
        joints=out["pred_joint_coords"].astype(np.float64) * flip,
        rotations=out["pred_global_rots"].astype(np.float64),
        keypoints=out["pred_keypoints_3d"].astype(np.float64) * flip,
    )
    positions = joint_positions(posed)
    joints = list(positions)
    pixels = project(
        np.stack([positions[j] for j in joints]),
        focal_length=float(out["focal_length"]),
        cam_t=out["pred_cam_t"].astype(np.float64),
        image_size=size,
    )
    image_points: dict[Joint, Vec2] = {
        joint: (float(x), float(y)) for joint, (x, y) in zip(joints, pixels)
    }
    return pose_from_mhr(
        posed=posed,
        rest=loaded.rest,
        image_points=image_points,
        image_size=size,
        camera_offset=out["pred_cam_t"].astype(np.float64) * flip,
    )


def _numpy(tensor: Any) -> Array:
    array: Array = tensor[0].float().cpu().numpy().astype(np.float64)
    return array


@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """Send upstream print(), warning, and log noise to the debug log."""
    buffer = io.StringIO()
    # Upstream loads with strict=False and logs every buffer the checkpoint
    # omits; those buffers come from mhr_model.pt instead.
    checkpoint_log = logging.getLogger("sam_3d_body.utils.checkpoint")
    level = checkpoint_log.level
    checkpoint_log.setLevel(logging.ERROR)
    try:
        with contextlib.redirect_stdout(buffer), warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            yield
    finally:
        checkpoint_log.setLevel(level)
    for line in buffer.getvalue().splitlines():
        log.debug("sam-3d-body: %s", line)
