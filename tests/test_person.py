from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from manikin.mhr import Array
from manikin.person import MAX_PASSES, find_person, overlap, points_bounds

PERSON = np.array([20.0, 10.0, 40.0, 70.0])


def model(
    answer: Callable[[Array | None], Array],
) -> tuple[Callable[[Array | None], dict[str, Any]], list[Array | None]]:
    """A model whose body fills the box `answer` gives, and the bounds it ran on."""
    calls: list[Array | None] = []

    def estimate(bounds: Array | None) -> dict[str, Any]:
        calls.append(bounds)
        return {"pred_keypoints_2d": answer(bounds).reshape(2, 2)}

    return estimate, calls


def test_whole_image_guess_is_checked_on_its_own_bounds() -> None:
    estimate, calls = model(lambda _: PERSON)
    person = find_person(estimate, bounds=None)
    assert person is not None and person.bounds == tuple(PERSON)
    assert len(calls) == 2 and calls[0] is None
    assert calls[1] == pytest.approx(PERSON)


def test_person_near_the_given_bounds_needs_no_search() -> None:
    estimate, calls = model(lambda _: PERSON)
    assert find_person(estimate, bounds=PERSON + 0.2) is not None
    assert len(calls) == 1


def test_body_that_never_settles_is_not_a_person() -> None:
    def drift(bounds: Array | None) -> Array:
        return PERSON if bounds is None else bounds + [6, 0, 6, 0]

    estimate, calls = model(drift)
    assert find_person(estimate, bounds=None) is None
    assert len(calls) == MAX_PASSES


def test_bounds_are_not_clipped_to_the_image() -> None:
    points = np.array([[-5.0, 10.0], [50.0, 95.0], [20.0, 30.0]])
    assert points_bounds(points).tolist() == [-5, 10, 50, 95]


def test_overlap() -> None:
    a = np.array([0.0, 0.0, 10.0, 10.0])
    assert overlap(a, a) == 1.0
    assert overlap(a, a + [5, 0, 5, 0]) == pytest.approx(50 / 150)
    assert overlap(a, a + 20) == 0.0
    assert overlap(np.zeros(4), np.zeros(4)) == 0.0
