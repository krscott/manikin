import ast
import inspect
import os
import socket
import subprocess
import sys
from pathlib import Path

from manikin.__main__ import EXIT_CONFIG, EXIT_SETUP
from manikin.animation import (
    ANIMATION_FORMAT,
    ANIMATION_FORMAT_VERSION,
    SMOOTHING_LEVELS,
    smoothed_roots,
)
from manikin.pose import POSE_FORMAT, POSE_FORMAT_VERSION
from manikin.saved_pose import make_staging_dir
from manikin.weights import MODEL_FILES

ADDON = Path(__file__).parent.parent / "manikin" / "blender" / "manikin_rigify.py"


def addon_constant(name: str) -> object:
    tree = ast.parse(ADDON.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {ADDON}")


def test_addon_reads_the_current_pose_format() -> None:
    assert addon_constant("POSE_FORMAT") == POSE_FORMAT
    assert addon_constant("POSE_FORMAT_VERSION") == POSE_FORMAT_VERSION
    assert addon_constant("ANIMATION_FORMAT") == ANIMATION_FORMAT
    assert addon_constant("ANIMATION_FORMAT_VERSION") == ANIMATION_FORMAT_VERSION


def test_addon_smooths_as_the_preview_does() -> None:
    assert addon_constant("SMOOTHING_LEVELS") == SMOOTHING_LEVELS
    assert inspect.getsource(smoothed_roots) in ADDON.read_text()


def test_blender_script_command(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "manikin", "blender-script", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    written = tmp_path / "manikin_rigify.py"
    assert written.read_text() == ADDON.read_text()
    assert str(written) in result.stdout


def test_url_with_configured_host(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "manikin", "url", "--host", "127.0.0.1", "--port", "9"],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("http://127.0.0.1:9/\n")


def test_config_error_exit_code(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("nope = 1\n")
    result = subprocess.run(
        [sys.executable, "-m", "manikin", "--config", str(config), "url"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Unknown setting(s)" in result.stderr


def run_serve(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "manikin", "serve", "--host", "127.0.0.1", *args],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(tmp_path)},
    )


def test_serve_missing_weights_exit_code(tmp_path: Path) -> None:
    result = run_serve(
        tmp_path, "--out-dir", str(tmp_path / "poses"), "--model-dir", str(tmp_path)
    )
    assert result.returncode == EXIT_SETUP
    assert "hf download" in result.stderr


def test_serve_busy_port_allows_restart_and_keeps_videos(tmp_path: Path) -> None:
    unfinished = make_staging_dir(tmp_path)
    assert isinstance(unfinished, Path)
    for name in MODEL_FILES:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    with socket.create_server(("127.0.0.1", 0)) as busy:
        port = busy.getsockname()[1]
        result = run_serve(
            tmp_path,
            "--out-dir",
            str(tmp_path),
            "--model-dir",
            str(tmp_path),
            "--port",
            str(port),
        )
    assert "address already in use" in result.stderr.lower()
    assert unfinished.is_dir()
    assert result.returncode not in (0, EXIT_CONFIG, EXIT_SETUP)
