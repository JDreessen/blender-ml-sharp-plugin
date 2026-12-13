from pathlib import Path

from setup_ml_sharp import has_system_site_packages


def test_system_site_packages_setting_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyvenv.cfg").write_text(
        "home = /usr/bin\ninclude-system-site-packages = true\n",
        encoding="utf-8",
    )
    assert has_system_site_packages(tmp_path) is True


def test_missing_venv_configuration_is_unknown(tmp_path: Path) -> None:
    assert has_system_site_packages(tmp_path) is None
