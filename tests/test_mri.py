"""Checks for the optional MRI part. Skipped when MONAI is not installed."""
import json

import numpy as np
import pytest

pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
import torch  # noqa: E402

from heartsense.mri.metrics import score  # noqa: E402
from heartsense.mri.pipeline import AtriumSegmenter, build_unet, train_transforms  # noqa: E402
from heartsense.mri.render import _view, image_png, mask_png, outline_png  # noqa: E402


def ball(shape, centre, radius):
    grid = np.indices(shape)
    return sum((g - c) ** 2 for g, c in zip(grid, centre)) <= radius**2


def test_perfect_empty_and_shifted_masks():
    a, b = ball((40, 40, 40), (20, 20, 20), 8), ball((40, 40, 40), (23, 20, 20), 8)
    assert score(a, a, (1, 1, 1))["dice"] == 1 and score(a, a, (1, 1, 1))["hd95_mm"] == 0
    assert score(np.zeros_like(a), a, (1, 1, 1))["dice"] == 0
    assert 0.7 < score(b, a, (1, 1, 1))["dice"] < 0.85
    assert score(b, a, (2, 2, 2))["hd95_mm"] == pytest.approx(2 * score(b, a, (1, 1, 1))["hd95_mm"])


def test_prediction_comes_back_on_the_original_grid(tmp_path):
    """An untrained network is fine here: only geometry is checked."""
    shape, zooms = (90, 84, 60), (1.25, 1.25, 1.37)
    affine = np.diag([*zooms, 1.0])
    rng = np.random.default_rng(0)
    nib.save(nib.Nifti1Image(rng.random(shape, dtype=np.float32), affine), tmp_path / "x.nii.gz")
    profile = {"spacing": [2.0] * 3, "patch": [32] * 3, "channels": [4, 8, 16], "patches_per_scan": 1}
    torch.save(build_unet(profile["channels"]).state_dict(), tmp_path / "model.pt")
    (tmp_path / "config.json").write_text(json.dumps({"profile": profile}))
    prob = AtriumSegmenter(tmp_path).predict(tmp_path / "x.nii.gz")
    assert prob.shape == shape and 0 <= prob.min() and prob.max() <= 1.001


@pytest.mark.parametrize("flip", [1, -1])
def test_prediction_lands_in_the_right_place(tmp_path, flip):
    """Swap the network for a brightness threshold: the mask must sit on the bright ball."""
    shape, zooms = (90, 84, 60), (1.25, 1.25, 1.37)
    mask = ball(shape, (30, 55, 22), 12)
    affine = np.diag([flip * zooms[0], zooms[1], zooms[2], 1.0])
    affine[:3, 3] = (40, -25, 10)
    nib.save(nib.Nifti1Image(mask.astype(np.float32) * 100, affine), tmp_path / "x.nii.gz")
    profile = {"spacing": [2.0] * 3, "patch": [32] * 3, "channels": [4, 8, 16], "patches_per_scan": 1}
    torch.save(build_unet(profile["channels"]).state_dict(), tmp_path / "model.pt")
    (tmp_path / "config.json").write_text(json.dumps({"profile": profile}))
    model = AtriumSegmenter(tmp_path)
    halfway = float((lambda v: (v.max() + v.min()) / 2)(model.pre({"image": str(tmp_path / "x.nii.gz")})["image"]))
    model.model = lambda x: torch.cat([halfway - x, x - halfway], dim=1) * 5
    assert score(model.predict(tmp_path / "x.nii.gz") > 0.5, mask, zooms)["dice"] > 0.93


def test_training_patches_contain_matching_image_and_label(tmp_path):
    shape = (96, 96, 70)
    mask = ball(shape, (48, 48, 35), 14)
    affine = np.diag([1.25, 1.25, 1.37, 1.0])
    nib.save(nib.Nifti1Image(mask.astype(np.float32) * 100, affine), tmp_path / "i.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), tmp_path / "l.nii.gz")
    t = train_transforms({"spacing": [2.0] * 3, "patch": [32] * 3, "patches_per_scan": 2})
    t.set_random_state(0)
    for p in t({"image": str(tmp_path / "i.nii.gz"), "label": str(tmp_path / "l.nii.gz")}):
        assert p["image"].shape == p["label"].shape == (1, 32, 32, 32)
        assert set(np.unique(p["label"])) <= {0.0, 1.0}
        bright, inside = p["image"] > p["image"].mean(), p["label"] > 0
        if inside.any():
            assert (bright == inside).float().mean() > 0.9


def test_pictures_are_pngs_and_turned_upright():
    v = np.zeros((100, 100, 4), np.float32)
    v[60, 80, 2] = 1  # must end up near the top left
    row, col = np.argwhere(_view(v, 2))[0]
    assert row < 35 and col < 35
    for png in (image_png(v, 2, (0, 1)), mask_png(v, 2), outline_png(v, 2)):
        assert png[:4] == b"\x89PNG"


def _client():
    from fastapi.testclient import TestClient

    from heartsense.config import MODELS, SAMPLES
    if not (MODELS / "mri_unet" / "model.pt").exists() or not (SAMPLES / "mri" / "la_003.nii.gz").exists():
        pytest.skip("needs the trained MRI model and a sample scan")
    from heartsense.web.server import app
    return TestClient(app)


def _nifti(tmp_path, shape, zooms=(1.25, 1.25, 1.37)):
    affine = np.diag([*zooms[:3], 1.0])
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), affine), tmp_path / "x.nii.gz")
    return (tmp_path / "x.nii.gz").read_bytes()


def test_uploaded_scan_gets_a_volume_but_no_score():
    from heartsense.config import SAMPLES

    client = _client()
    up = client.post("/api/mri/upload", files={"file": ("mine.nii.gz", (SAMPLES / "mri" / "la_003.nii.gz").read_bytes())})
    assert up.status_code == 200, up.text
    scan = up.json()
    assert scan["title"] == "Your scan" and not scan["expert"]
    facts = client.post("/api/mri/segment", params={"scan": scan["id"]}).json()
    assert facts["found"] and facts["dice"] is None and 80 < facts["volume_ml"] < 120  # the expert says 96 ml
    assert client.get("/api/mri/slice", params={"scan": scan["id"], "k": facts["best_slice"], "layer": "mask"}).status_code == 200
    assert client.get("/api/mri/slice", params={"scan": scan["id"], "k": 0, "layer": "truth"}).status_code == 404


@pytest.mark.parametrize("make, words", [
    (lambda t: b"\x89PNG\r\n\x1a\n" + b"0" * 400, "picture"),
    (lambda t: b"hello, this is not a scan" * 30, "isn't a NIfTI"),
    (lambda t: b"\x00" * 128 + b"DICM" + b"\x00" * 400, "DICOM"),
    (lambda t: _nifti(t, (64, 64, 40, 20)), "over time"),
    (lambda t: _nifti(t, (256, 256, 1)), "flat"),
    (lambda t: _nifti(t, (64, 64, 40), (0.01, 0.01, 0.01)), "voxels"),
    (lambda t: b"", "empty"),
])
def test_wrong_files_are_explained(tmp_path, make, words):
    r = _client().post("/api/mri/upload", files={"file": ("x", make(tmp_path))})
    assert r.status_code == 422 and words in r.json()["detail"]


def test_scan_saved_in_another_orientation_gives_the_same_volume(tmp_path):
    """Same scan, different axis order in the file: the upload is turned back and measured alike."""
    from heartsense.config import SAMPLES

    client = _client()
    image = nib.load(SAMPLES / "mri" / "la_003.nii.gz")
    turned = image.as_reoriented(nib.orientations.axcodes2ornt(("P", "S", "R")))
    nib.save(turned, tmp_path / "turned.nii.gz")
    volumes = []
    for raw in ((SAMPLES / "mri" / "la_003.nii.gz").read_bytes(), (tmp_path / "turned.nii.gz").read_bytes()):
        scan = client.post("/api/mri/upload", files={"file": ("x.nii.gz", raw)}).json()
        facts = client.post("/api/mri/segment", params={"scan": scan["id"]}).json()
        assert not facts["unsure"]
        volumes.append(facts["volume_ml"])
    assert abs(volumes[0] - volumes[1]) < 1


def test_unsuitable_scan_gets_a_warning(tmp_path):
    from heartsense.config import SAMPLES

    image = nib.load(SAMPLES / "mri" / "la_003.nii.gz")
    data = np.rot90(np.asarray(image.dataobj, np.float32), 1, (0, 2))  # scrambled anatomy, same header
    nib.save(nib.Nifti1Image(np.ascontiguousarray(data), image.affine), tmp_path / "odd.nii.gz")
    client = _client()
    scan = client.post("/api/mri/upload", files={"file": ("odd.nii.gz", (tmp_path / "odd.nii.gz").read_bytes())}).json()
    facts = client.post("/api/mri/segment", params={"scan": scan["id"]}).json()
    assert facts["unsure"] or not facts["found"]
