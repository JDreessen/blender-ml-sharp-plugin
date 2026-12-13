"""Pure-Python pipeline helpers used by the Blender addon and tests."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

ProgressCallback = Callable[[float, str], None]

IMAGE_EXTENSIONS = frozenset(
    {".bmp", ".gif", ".heic", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)
VIDEO_EXTENSIONS = frozenset({".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"})


@dataclass(frozen=True)
class PipelineResult:
    """Paths produced by one inference run."""

    frames_dir: Path
    splats_dir: Path
    ply_paths: tuple[Path, ...]


def discover_images(path: Path) -> list[Path]:
    """Return supported images in deterministic order from a file or directory."""
    path = path.expanduser().resolve()
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTENSIONS else []
    if not path.is_dir():
        return []
    return sorted(
        (
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda candidate: candidate.as_posix().lower(),
    )


def is_video(path: Path) -> bool:
    """Return whether ``path`` has a supported video extension."""
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def _venv_executable(environment: Path, name: str) -> Path:
    """Return the executable path for a POSIX or Windows virtual environment."""
    directory = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return environment / directory / f"{name}{suffix}"


def _user_venv_config_path() -> Path:
    """Return the per-user file written by the ML-Sharp setup script."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "ml-sharp" / "venv"


def _configured_venv_paths(venv_path: Path | None = None) -> list[Path]:
    """Collect explicit and conventional venv locations in priority order."""
    paths: list[Path] = []
    if venv_path is not None:
        paths.append(venv_path.expanduser())
    environment = os.environ.get("ML_SHARP_VENV", "").strip()
    if environment:
        paths.append(Path(environment).expanduser())
    config_path = _user_venv_config_path()
    if config_path.is_file():
        configured = config_path.read_text(encoding="utf-8").strip()
        if configured:
            paths.append(Path(configured).expanduser())
    active_environment = os.environ.get("VIRTUAL_ENV", "").strip()
    if active_environment:
        paths.append(Path(active_environment).expanduser())
    project_root = Path(__file__).resolve().parents[1]
    paths.extend(
        (
            project_root / ".venv",
            project_root / "ml-sharp" / ".venv",
            Path.cwd() / ".venv",
        )
    )
    unique_paths: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in unique_paths:
            unique_paths.append(resolved)
    return unique_paths


def find_sharp_executable(venv_path: Path | None = None) -> str | None:
    """Find the ML-Sharp entry point in a configured venv or on ``PATH``."""
    for environment in _configured_venv_paths(venv_path):
        executable = _venv_executable(environment, "sharp")
        if executable.is_file():
            return str(executable)
    return shutil.which("sharp")


def choose_executable(configured: str, fallback: str) -> str:
    """Resolve configured tools, preferring the ML-Sharp project venv when unset."""
    configured = configured.strip()
    if configured:
        return configured
    if fallback == "sharp":
        return find_sharp_executable() or fallback
    return shutil.which(fallback) or fallback


def resolve_sharp_executable(configured: str, venv_path: Path | None = None) -> str:
    """Resolve ``sharp`` or raise an actionable error before starting inference."""
    configured = configured.strip()
    if configured:
        return configured
    executable = find_sharp_executable(venv_path)
    if executable:
        return executable
    raise FileNotFoundError(
        "ML-Sharp executable was not found. Run 'python setup_ml_sharp.py', "
        "set the ML_SHARP_VENV environment variable, or enter the absolute "
        "path to the venv's sharp executable in the addon panel."
    )


def build_frame_extraction_command(
    ffmpeg_executable: str,
    video_path: Path,
    frames_dir: Path,
    fps: float,
) -> list[str]:
    """Build an ffmpeg command that extracts numbered RGB PNG frames."""
    if fps <= 0:
        raise ValueError("fps must be greater than zero")
    output_pattern = frames_dir / "frame_%06d.png"
    return [
        ffmpeg_executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:g}",
        "-start_number",
        "0",
        str(output_pattern),
    ]


def build_predict_command(
    sharp_executable: str,
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path | None = None,
    device: str = "default",
) -> list[str]:
    """Build the command for the fork's existing ``sharp predict`` CLI."""
    command = [
        sharp_executable,
        "predict",
        "--input-path",
        str(input_path),
        "--output-path",
        str(output_path),
        "--device",
        device,
        "--no-render",
    ]
    if checkpoint_path is not None:
        command.extend(("--checkpoint-path", str(checkpoint_path)))
    return command


def run_command(
    command: Sequence[str],
    cwd: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> None:
    """Run a command and raise a useful error when it fails."""
    process = subprocess.Popen(
        list(command),
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        if log:
            log(line.rstrip())
    return_code = process.wait()
    if return_code:
        rendered = " ".join(command)
        raise RuntimeError(f"Command failed with exit code {return_code}: {rendered}")


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    sharp_executable: str = "sharp",
    ffmpeg_executable: str = "ffmpeg",
    fps: float = 8.0,
    checkpoint_path: Path | None = None,
    device: str = "default",
    log: Callable[[str], None] | None = None,
    venv_path: Path | None = None,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Extract video frames when needed and run SHARP over the resulting images."""
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    inference_dir = output_dir / "splats"

    if progress:
        progress(0.0, "Preparing input")
    if is_video(input_path):
        frames_dir.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(0.05, "Extracting video frames")
        run_command(
            build_frame_extraction_command(
                choose_executable(ffmpeg_executable, "ffmpeg"), input_path, frames_dir, fps
            ),
            log=log,
        )
        inference_input = frames_dir
    else:
        inference_input = input_path

    image_paths = discover_images(inference_input)
    if not image_paths:
        raise ValueError(f"No supported images found in {input_path}")
    total_images = len(image_paths)
    if progress:
        progress(0.15, f"Found {total_images} input image(s)")

    inference_dir.mkdir(parents=True, exist_ok=True)
    processed_images = 0

    def inference_log(line: str) -> None:
        nonlocal processed_images
        if log:
            log(line)
        if "Processing " in line and "valid image files" not in line:
            processed_images += 1
            if progress:
                fraction = min(processed_images / total_images, 1.0)
                progress(
                    0.15 + 0.75 * fraction,
                    f"Running inference {processed_images}/{total_images}",
                )

    if progress:
        progress(0.15, f"Running inference 0/{total_images}")
    run_command(
        build_predict_command(
            resolve_sharp_executable(sharp_executable, venv_path),
            inference_input,
            inference_dir,
            checkpoint_path,
            device,
        ),
        log=inference_log,
    )
    ply_paths = tuple(sorted(inference_dir.glob("*.ply"), key=lambda path: path.name.lower()))
    if not ply_paths:
        raise RuntimeError(f"SHARP completed without producing PLY files in {inference_dir}")
    if progress:
        progress(0.92, f"Inference complete; {len(ply_paths)} splat file(s) ready to import")
    return PipelineResult(frames_dir, inference_dir, ply_paths)
