import subprocess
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
    assert len(frames) == 30
    assert frames[0].shape == (48, 64, 3)


def test_trim_keeps_each_frame_at_its_time(tmp_path: Path) -> None:
    # Each 60 fps source frame's brightness is its frame number.
    numbered = tmp_path / "numbered.mp4"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi"]
    command += ["-i", "color=gray:size=64x48:rate=60:duration=3"]
    command += ["-vf", "geq=lum='16+N':cb=128:cr=128", "-c:v", "libx264", "-qp", "0"]
    subprocess.run([*command, str(numbered)], check=True)
    out = tmp_path / "clip.mp4"
    assert trim_clip(numbered, out, start=1.0, end=2.0) is None
    # Undo the limited-range conversion to RGB to read the number back.
    sources = [round(frame.mean() * 219 / 255) for frame in read_frames(out)]
    expected = [60 + 2 * i for i in range(30)]
    assert len(sources) == len(expected)
    assert max(abs(a - b) for a, b in zip(sources, expected)) <= 1, sources


def test_trim_starts_a_late_video_track_at_zero(tmp_path: Path) -> None:
    # Audio from 0 s and video from 0.2 s, as some phones record.
    late = tmp_path / "late.mp4"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    command += ["-f", "lavfi", "-i", "sine=duration=3"]
    command += ["-itsoffset", "0.2", "-f", "lavfi"]
    command += ["-i", "testsrc2=size=64x48:rate=30:duration=3"]
    command += ["-map", "0:a", "-map", "1:v", "-c:v", "libx264", "-c:a", "aac"]
    subprocess.run([*command, str(late)], check=True)
    out = tmp_path / "clip.mp4"
    assert trim_clip(late, out, start=0, end=2) is None
    # Frame i must be at i / fps, as the animation assumes.
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    probe += ["-show_entries", "stream=start_time", "-of", "csv=p=0", str(out)]
    start = subprocess.run(probe, capture_output=True, text=True, check=True).stdout
    assert float(start) == 0
    # The span's video: 0.2 s to 2 s.
    assert len(list(read_frames(out))) == 54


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
