"""The app must start without the libraries that only training needs."""
import subprocess
import sys

import pytest

from heartsense.config import ROOT


def test_app_starts_without_training_libraries():
    code = ("import sys\n"
            "for n in ('sklearn', 'matplotlib', 'seaborn', 'wfdb'): sys.modules[n] = None\n"
            "import heartsense.web.server as s\n"
            "r = s.analyse('sample:steady')\n"
            "assert r['summary']['beats'] > 40\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_mri_works_without_unlisted_libraries():
    """MONAI can use these if present, but requirements-mri.txt does not install them."""
    if not ((ROOT / "models/mri_unet/model.pt").exists() and (ROOT / "samples/mri/la_003.nii.gz").exists()):
        pytest.skip("needs the trained MRI model and a sample scan")
    pytest.importorskip("monai")
    code = ("import sys\n"
            "for n in ('skimage', 'sklearn', 'cucim', 'itk', 'einops', 'matplotlib'): sys.modules[n] = None\n"
            "from heartsense.mri.api import segment\n"
            "assert segment('la_003')['dice'] > 0.9\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
