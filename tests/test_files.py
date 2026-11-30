"""Model files are complete and match their manifests (no browser needed)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_photo_model_parts_match_manifest():
    m = json.loads((ROOT / "model" / "manifest.json").read_text())
    sizes = [(ROOT / "model" / p).stat().st_size for p in m["parts"]]
    assert sum(sizes) == m["bytes"], "part sizes do not add up to the manifest total"
    assert 0.0 < m["threshold"] < 1.0


def test_classic_version_has_its_own_model():
    m = json.loads((ROOT / "classic" / "model" / "manifest.json").read_text())
    sizes = [(ROOT / "classic" / "model" / p).stat().st_size for p in m["parts"]]
    assert sum(sizes) == m["bytes"]
