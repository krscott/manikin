"""Find the person in an image with a model that always returns a body."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from manikin.mhr import Array
from manikin.pose import Box

# A person's bounds usually settle within 3 passes.
MAX_PASSES = 6
# Lower values accept background objects whose bounds happen to move slowly.
SETTLED_OVERLAP = 0.95


@dataclass(frozen=True, kw_only=True)
class Person:
    output: dict[str, Any]
    bounds: Box


def find_person(
    estimate: Callable[[Array | None], dict[str, Any]],
    *,
    bounds: Array | None,
) -> Person | None:
    """The model's output for the person in the image, or None if there is none.

    `estimate` runs the model on the given bounds, or on the whole image. It
    returns a body even where there is no person. Around a person, the body has
    the bounds it was given. Elsewhere, such as on furniture, the bounds usually
    keep moving from pass to pass.

    `bounds` is where to look first, or None to search the whole image.
    """
    for _ in range(MAX_PASSES):
        output = estimate(bounds)
        found = points_bounds(output["pred_keypoints_2d"])
        if bounds is not None and overlap(bounds, found) >= SETTLED_OVERLAP:
            x0, y0, x1, y1 = (float(v) for v in found)
            return Person(output=output, bounds=(x0, y0, x1, y1))
        bounds = found
    return None


def points_bounds(points: Array) -> Array:
    """The box around the points as x0, y0, x1, y1.

    It can extend past the image. Clipped to the image, a body invented mostly
    outside it would seem to settle, as only the sliver inside is compared.
    """
    return np.concatenate([points.min(axis=0), points.max(axis=0)])


def overlap(a: Array, b: Array) -> float:
    """The boxes' shared area over their combined area; 0 if both are empty."""
    sides = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    shared = float(np.prod(np.maximum(sides, 0)))
    combined = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])) - shared
    return shared / combined if combined > 0 else 0.0
