"""Model files are complete and match their manifests (no browser needed)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_photo_model_parts_match_manifest():
    m = json.loads((ROOT / "model" / "manifest.json").read_text())
    sizes = [(ROOT / "model" / p).stat().st_size for p in m["parts"]]
    assert sum(sizes) == m["bytes"], "part sizes do not add up to the manifest total"
    assert 0.0 < m["threshold"] < 1.0


def test_face_model_parts_match_manifest_checksum():
    d = ROOT / "v2" / "faces"
    m = json.loads((d / "forged_manifest.json").read_text())
    h = hashlib.sha256()
    total = 0
    for p in m["parts"]:
        name = p["name"] if isinstance(p, dict) else p
        b = (d / name).read_bytes()
        h.update(b)
        total += len(b)
    assert total == m["bytes"]
    assert h.hexdigest() == m["sha256"]


def test_face_finder_present():
    assert (ROOT / "v2" / "faces" / "yunet.onnx").stat().st_size > 100_000
