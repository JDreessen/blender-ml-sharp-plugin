from pathlib import Path

import pytest

from blender_ml_sharp.pipeline import (
    build_frame_extraction_command,
    build_predict_command,
    choose_executable,
    discover_images,
    resolve_sharp_executable,
)


def test_discover_images_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "z.txt").write_text("ignore")
    (tmp_path / "b.JPG").write_bytes(b"")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "a.png").write_bytes(b"")

    assert discover_images(tmp_path) == [nested / "a.png", tmp_path / "b.JPG"]


def test_build_video_command_validates_fps(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_frame_extraction_command("ffmpeg", tmp_path / "clip.mp4", tmp_path, 0)

    command = build_frame_extraction_command("ffmpeg", tmp_path / "clip.mp4", tmp_path, 12.5)
    assert command[-3:] == ["-start_number", "0", str(tmp_path / "frame_%06d.png")]
    assert "fps=12.5" in command


def test_empty_sharp_command_prefers_configured_venv(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "bin" / "sharp"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\n")
    monkeypatch.setenv("ML_SHARP_VENV", str(tmp_path))

    assert choose_executable("", "sharp") == str(executable)


def test_resolve_sharp_executable_reports_missing_installation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="setup_ml_sharp.py"):
        resolve_sharp_executable("", tmp_path / "missing-venv")


def test_build_predict_command_includes_optional_values(tmp_path: Path) -> None:
    command = build_predict_command(
        "sharp",
        tmp_path / "frames",
        tmp_path / "splats",
        tmp_path / "model.pt",
        "cuda",
    )
    assert command[:2] == ["sharp", "predict"]
    assert "--no-render" in command
    assert command[-2:] == ["--checkpoint-path", str(tmp_path / "model.pt")]
