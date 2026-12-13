"""Create and populate the ML-Sharp virtual environment.

The environment deliberately exposes system site packages so existing PyTorch and
related GPU packages can be reused instead of being copied into a second environment.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_ENV = ROOT / ".venv"


def has_system_site_packages(environment: Path) -> bool | None:
    """Read the venv setting, returning ``None`` when it has no configuration."""
    config = environment / "pyvenv.cfg"
    if not config.is_file():
        return None
    values: dict[str, str] = {}
    for line in config.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip().lower()] = value.strip().lower()
    return values.get("include-system-site-packages") == "true"


def ensure_environment(environment: Path) -> Path:
    """Create a system-site-packages venv or validate an existing one."""
    environment = environment.expanduser().resolve()
    setting = has_system_site_packages(environment)
    if setting is False:
        raise RuntimeError(
            f"{environment} is an existing venv without system site packages. "
            "Remove it and rerun this script, or create it with "
            "'python -m venv --system-site-packages .venv'."
        )
    if setting is None:
        print(f"Creating system-site-packages venv at {environment}")
        venv.EnvBuilder(system_site_packages=True, with_pip=True).create(environment)
    return environment


def environment_python(environment: Path) -> Path:
    """Return the interpreter path for a POSIX or Windows venv."""
    executable = "python.exe" if sys.platform == "win32" else "python"
    directory = "Scripts" if sys.platform == "win32" else "bin"
    return environment / directory / executable


def install_ml_sharp(environment: Path) -> None:
    """Install the editable ML-Sharp runtime into the selected venv."""
    python = environment_python(environment)
    package = f"{ROOT / 'ml-sharp'}[runtime]"
    subprocess.run([str(python), "-m", "pip", "install", "-e", package], check=True)


def environment_config_path() -> Path:
    """Return the per-user venv configuration path used by the Blender addon."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "ml-sharp" / "venv"


def write_environment_config(environment: Path) -> Path:
    """Make the selected venv discoverable by an addon installed outside this checkout."""
    config_path = environment_config_path()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(f"{environment.resolve()}\n", encoding="utf-8")
    return config_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--venv",
        type=Path,
        default=DEFAULT_ENV,
        help="Virtual environment directory (default: .venv)",
    )
    args = parser.parse_args()
    environment = ensure_environment(args.venv)
    install_ml_sharp(environment)
    config_path = write_environment_config(environment)
    print(f"ML-Sharp is ready: {environment_python(environment)}")
    print(f"Blender venv discovery configured in {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
