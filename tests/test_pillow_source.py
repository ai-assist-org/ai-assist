import tomllib
from pathlib import Path


def test_pillow_source_includes_imagemath_fix() -> None:
    root = Path(__file__).resolve().parents[1]
    packages = tomllib.loads((root / "uv.lock").read_text())["package"]
    pillow = next(package for package in packages if package["name"] == "pillow")
    assert pillow["source"]["git"].endswith("#f1d7ae17507a9131ee5f7599dd045a6ef4d40e08")
