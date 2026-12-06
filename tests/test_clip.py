from pathlib import Path

from conftest import make_video

from manikin.clip import ClipError, ClipInfo, clip_info, read_frames, trim_clip


def test_trim_caps_fps_and_keeps_the_span(video: Path, tmp_path: Path) -> None:
    out = tmp_path / "clip.mp4"
    assert trim_clip(video, out, start=1.0, end=2.0) is None
    info = clip_info(out)
    assert isinstance(info, ClipInfo)
    assert info.fps == 30
    frames = list(read_frames(out))
    assert 30 <= len(frames) <= 32
    assert frames[0].shape == (48, 64, 3)


def test_trim_applies_rotation(tmp_path: Path) -> None:
    rotated = make_video(tmp_path / "r.mp4", seconds=1, rotate=90)
    out = tmp_path / "clip.mp4"
    assert trim_clip(rotated, out, start=0, end=1) is None
    assert next(read_frames(out)).shape == (64, 48, 3)


def test_unreadable_video(tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.write_bytes(b"not a video")
    error = trim_clip(bad, tmp_path / "clip.mp4", start=0, end=1)
    assert isinstance(error, ClipError)
    assert "could not be read" in error.message
