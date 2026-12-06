"""Manual tests that run the Blender add-on in headless Blender.

Run with `just test-blender`, which provides Blender from the locked nixpkgs.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.blender

ROOT = Path(__file__).parent.parent
ADDON = ROOT / "manikin" / "blender" / "manikin_rigify.py"
DRIVER = Path(__file__).parent / "blender_driver.py"
DATA = Path(__file__).parent / "data"
POSE = DATA / "kungfu.pose.json"
ANIMATION = DATA / "kettlebell.animation.json"


def run_blender(tmp_path: Path, kind: str, path: Path) -> dict[str, Any]:
    blender = os.environ.get("MANIKIN_BLENDER")
    if not blender:
        pytest.skip("Set MANIKIN_BLENDER to a Blender executable")
    out = tmp_path / "result.json"
    subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(DRIVER),
            "--",
            str(ADDON),
            kind,
            str(path),
            str(out),
        ],
        check=True,
    )
    result: dict[str, Any] = json.loads(out.read_text())
    return result


@pytest.fixture(scope="module")
def applied(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_blender(tmp_path_factory.mktemp("pose"), "pose", POSE)


@pytest.fixture(scope="module")
def spun(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_blender(tmp_path_factory.mktemp("spin"), "spin", ANIMATION)


@pytest.fixture(scope="module")
def animated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_blender(tmp_path_factory.mktemp("animation"), "animation", ANIMATION)


def test_operator_finishes(applied: dict[str, Any]) -> None:
    assert applied["operator"] == ["FINISHED"]


def assert_bones_match(
    errors: dict[str, dict[str, float]], *, spine_twist: float = 2.0
) -> None:
    # Rigify's spine gives two adjacent segments the same twist source, so their
    # twists cannot match independently; allow a little twist error, and more
    # for the spine in motion.
    def twist_tolerance(bone: str) -> float:
        return spine_twist if bone.startswith("spine_") else 2.0

    bad = {
        bone: error
        for bone, error in errors.items()
        if error["direction"] > 0.5 or error["reference"] > twist_tolerance(bone)
    }
    assert not bad, json.dumps(bad, indent=2)


def test_bones_point_where_the_pose_says(applied: dict[str, Any]) -> None:
    assert_bones_match(applied["errors"])


def test_limbs_switch_to_fk_and_are_keyed(applied: dict[str, Any]) -> None:
    ik_fk: dict[str, float] = applied["ik_fk"]
    assert set(ik_fk.values()) == {1.0}
    assert applied["keyed"] is True


def test_animation_keys_every_fourth_frame(animated: dict[str, Any]) -> None:
    assert animated["operator"] == ["FINISHED"]
    # Imported at frame 10 into a 24 fps scene.
    last = 10 + round(animated["last_time"] * 24)
    keyed: list[int] = animated["keyed"]
    assert keyed[0] == 10 and keyed[-1] == last
    assert all(frame == last or (frame - 10) % 4 == 0 for frame in keyed)
    assert animated["frame_end"] >= last


def test_animation_poses_and_moves_the_rig(animated: dict[str, Any]) -> None:
    assert_bones_match(animated["errors"], spine_twist=5.0)
    # As saved by default, or with the smoothing chosen at import.
    assert animated["root_error"] < 1e-3
    assert animated["raw_root_error"] < 1e-3


def test_a_full_turn_takes_the_short_way_between_keys(spun: dict[str, Any]) -> None:
    # 360° over 5 s at 24 fps is 3° per frame; the clip's own motion adds some.
    assert spun["largest_step"] < 20
    assert spun["total"] == pytest.approx(360, abs=90)
