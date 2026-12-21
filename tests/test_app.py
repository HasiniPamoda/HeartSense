"""End-to-end checks of the web app with the trained models in models/."""
import pytest
from fastapi.testclient import TestClient

from heartsense.config import MODELS
from heartsense.web.server import app

pytestmark = pytest.mark.skipif(not (MODELS / "ecg_wide" / "model.pt").exists(),
                                reason="train the ECG models first")
client = TestClient(app)


def test_home_page_shows_the_disclaimer():
    assert "Its predictions are not medical diagnoses" in client.get("/").text


def test_every_sample_can_be_analysed():
    samples = client.get("/api/samples").json()
    assert len(samples) == 5
    for s in samples:
        r = client.post("/api/analyse", params={"source": f"sample:{s['id']}"}).json()
        assert r["summary"]["beats"] > 40
        assert sum(r["summary"]["counts"].values()) == r["summary"]["beats"]
        assert all(abs(sum(b["p"]) - 1) < 0.01 for b in r["beats"])
        assert sum("expert" in b for b in r["beats"]) > 0.9 * len(r["beats"])


@pytest.mark.parametrize("kind", ["strip", "beats"])
def test_example_files_can_be_uploaded_and_analysed(kind):
    raw = client.get(f"/api/template/{kind}").content
    up = client.post("/api/upload", files={"file": ("mine.csv", raw)}).json()
    r = client.post("/api/analyse", params={"source": up["source"]}).json()
    assert r["kind"] == ("strip" if kind == "strip" else "beats") and r["summary"]["beats"] >= 25


def test_bad_upload_is_explained():
    r = client.post("/api/upload", files={"file": ("x.csv", b"hello")})
    assert r.status_code == 422 and "numbers" in r.json()["detail"]


def test_unknown_recording():
    assert client.post("/api/analyse", params={"source": "upload:nope"}).status_code == 404


def test_export_has_one_row_per_beat():
    text = client.post("/api/export", params={"source": "sample:steady"}).text.splitlines()
    n = client.post("/api/analyse", params={"source": "sample:steady"}).json()["summary"]["beats"]
    assert len(text) == n + 2


def test_page_scripts_are_valid_javascript(tmp_path):
    """A typo in the page code breaks every page, and the Python tests above would not notice."""
    import shutil
    import subprocess

    from heartsense.config import ROOT

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    for js in (ROOT / "heartsense/web/static").glob("*.js"):
        copy = tmp_path / f"{js.stem}.mjs"
        copy.write_text(js.read_text(encoding="utf-8"), encoding="utf-8")
        done = subprocess.run([node, "--check", str(copy)], capture_output=True, text=True)
        assert done.returncode == 0, f"{js.name}: {done.stderr}"
