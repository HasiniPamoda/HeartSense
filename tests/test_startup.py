"""The app must start without the libraries that only training needs."""
import subprocess
import sys

from heartsense.config import ROOT


def test_app_starts_without_training_libraries():
    code = ("import sys\n"
            "for n in ('sklearn', 'matplotlib', 'seaborn', 'wfdb'): sys.modules[n] = None\n"
            "import heartsense.web.server as s\n"
            "r = s.analyse('sample:steady')\n"
            "assert r['summary']['beats'] > 40\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
