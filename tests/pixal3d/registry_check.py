"""CPU check of Pixal3D's availability (stages/pixal3d.py): no GPU, no weights read.

Usage: python tests/pixal3d/registry_check.py
Checks: available as soon as the packages and the weights are there; the pins of the availability message are those of
setup.sh and setup.ps1; a missing package (each alone, and both) makes the model unavailable and names the command; the check imports
neither torch, moge nor the model code; the weight pins equal download_models.py's.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import stages.pixal3d as P
from download_models import PINS
from models.pixal3d.weights import FLOW_FILES, REVISION

assert P.PIXAL3D[1] == REVISION and all(PINS[r] == v for r, v in P.TRELLIS)
for f in ("setup.sh", "setup.ps1"):
    text = (ROOT / f).read_text()
    assert all(pin in text for pin in P.PACKAGES.values()), f
real = importlib.util.find_spec
real_dir, real_present = P.converted_dir, P.weights_present
with tempfile.TemporaryDirectory() as tmp:   # packages and (empty) weight files present: nothing else may gate the model
    P.converted_dir, P.weights_present = lambda: Path(tmp), lambda repo, rev: True
    importlib.util.find_spec = lambda name, package=None: real(name, package) or True
    try:
        ok, why = P.available()
        assert not ok and "weights not downloaded" in why and "packages" not in why, why
        for name in ["pipeline.json", "naf_release.pth", "moge/moge.json", "moge/moge.safetensors"] + [
                f"ckpts/{flow}.safetensors" for flow in FLOW_FILES]:
            (Path(tmp) / name).parent.mkdir(exist_ok=True)
            (Path(tmp) / name).touch()
        assert P.available() == (True, ""), P.available()
    finally:
        importlib.util.find_spec, P.converted_dir, P.weights_present = real, real_dir, real_present
for gone in [{n} for n in P.PACKAGES] + [set(P.PACKAGES)]:
    importlib.util.find_spec = lambda name, package=None: None if name in gone else (real(name, package) or True)
    try:
        ok, why = P.available()
    finally:
        importlib.util.find_spec = real
    assert not ok and "uv pip install" in why and all((P.PACKAGES[n] in why) == (n in gone) for n in P.PACKAGES), (gone, why)
print("missing packages reported:", why)
code = ("import sys; import stages.pixal3d as P; P.available(); print([m for m in ('torch', 'moge', 'utils3d_moge', 'trellis2', "
        "'engine', 'models.pixal3d.engine', 'models.pixal3d.pipeline', 'models.pixal3d.build') if m in sys.modules])")
loaded = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
assert loaded == "[]", loaded
print("available() here:", P.available(), "PASS")
