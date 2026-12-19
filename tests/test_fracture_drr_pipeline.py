"""Temporary NIfTI → native S1 export → FRAC-02 review round-trip, without patient data."""

import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from ribmapx.drr.dataset import build_drr_manifest, export_drr_sample
from ribmapx.drr.renderer import DRRQAConfig, load_drr_camera_config, render_pa_drr
from ribmapx.drr.ribseg_data import audit_ct_and_label_bytes

ROOT = Path(__file__).resolve().parents[1]
generate = runpy.run_path(str(ROOT / "scripts/generate_fracture_drr.py"))["generate"]


def put(path, obj):
    path.write_text(json.dumps(obj))
    return path


def get(path):
    return json.loads(path.read_text())


@pytest.fixture
def inputs(tmp_path, request):
    base = tmp_path
    split = get(ROOT / "configs/splits/ribseg_ct_v1.json")
    camera = replace(
        load_drr_camera_config(ROOT / "configs/drr/pa_calibrated_v1.yaml"),
        detector_width_mm=48.0,
        detector_height_mm=48.0,
        output_width=48,
        output_height=48,
    )
    shape = (32, 12, 32)
    ribs = np.zeros(shape, dtype=np.int16)
    ribs[4:8, 2:10, 10:22] = 13
    ribs[23:27, 2:10, 10:22] = 1
    ids = np.zeros_like(ribs)
    ids[4:8, 2:5, 12:16] = 3
    ids[23:27, 2:5, 18:21] = 52
    row = {
        "ct_id": getattr(request, "param", "RibFrac422"),
        "split": "train",
        "official_split": "val",
        "status": "verified",
        "instance_ids": [3, 52],
    }
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    for name, arr in (
        ("ct", np.where(ribs, 900, -600).astype(np.int16)),
        ("ribseg", ribs),
        ("fracture", ids),
    ):
        # Fracture source stored RAS; physical voxel centers match LPS anatomy exactly.
        img = nib.Nifti1Image(arr, affine)
        if name == "fracture":
            img = nib.as_closest_canonical(img)
        filename = f"{name}.nii.gz"
        nib.save(img, base / filename)
        row[f"{name}_path"] = filename
        row[f"{name}_sha256"] = hashlib.sha256(
            (base / filename).read_bytes()
        ).hexdigest()
    _, vol = audit_ct_and_label_bytes(
        row["ct_id"],
        (base / row["ct_path"]).read_bytes(),
        (base / row["ribseg_path"]).read_bytes(),
        split="train",
    )
    qa = DRRQAConfig(
        min_valid_ribs=2,
        require_anatomical_overlap=False,
        min_rib_area_px=1,
        min_lr_separation_px=5.0,
        min_p99_p1_dynamic_range=0.0,
        max_saturated_high_fraction=1.0,
    )
    render = render_pa_drr(vol, camera, device="cpu", qa_config=qa)
    assert render.qa_status == "valid", render.qa_reasons
    rec = export_drr_sample(render, base, split_manifest=split)
    s1 = put(base / "drr_manifest.json", build_drr_manifest([rec], split, camera))
    frac = put(
        base / "frac.json",
        {
            "verification_ref": "temporary phantom",
            "verified_by": "pytest",
            "cases": [row],
        },
    )
    return frac, s1, camera, split


@pytest.mark.parametrize("inputs", ["RibFrac1"], indirect=True)
def test_official_train_case_cannot_be_submitted_as_validation(inputs, tmp_path):
    frac, s1, camera, split = inputs
    out = tmp_path / "out"
    with pytest.raises(
        ValueError, match="RibFrac1: expected official RibFrac split 'train'"
    ):
        generate(frac, s1, None, out, 0.1, camera, split)
    assert not out.exists()


def test_review_round_trip_and_stale_rejection(inputs, tmp_path):
    frac, s1, camera, split = inputs

    def run(out, reviews=None, cutoff=0.1):
        generate(frac, s1, reviews, tmp_path / out, cutoff, camera, split)
        return tmp_path / out

    first = run("candidates")
    assert get(first / "detector.json") == {"train": [], "val": []}
    (case,) = get(first / "manifest.json")["cases"]
    left, right = sorted(case["lesions"], key=lambda l: l["instance_id"])
    assert left["rib_id"] == "R1" and right["rib_id"] == "L1"
    assert left["bbox_xyxy"][2] < right["bbox_xyxy"][0]
    for lesion in case["lesions"]:
        assert (
            list(Image.open(first / lesion["mask_path"]).getbbox())
            == lesion["bbox_xyxy"]
        )
    assert Image.open(first / case["overlay_path"]).size == (48, 48)
    template = get(first / "review_template.json")
    for r in template:
        r.update(
            decision="visible_aligned" if r["instance_id"] == 3 else "ambiguous",
            reviewer="test reader",
        )
    reviews = put(tmp_path / "reviews.json", template)
    mixed = run("mixed", reviews)
    assert get(mixed / "detector.json") == {"train": [], "val": []}
    next(r for r in template if r["instance_id"] == 52)["decision"] = (
        "not_visible_aligned"
    )
    put(reviews, template)
    released = run("released", reviews)
    exported = get(released / "detector.json")
    assert exported["train"] == []  # S1 training membership is not the detector split.
    (image,) = exported["val"]
    assert image["s1_split"] == "train"
    assert image["boxes"] == [
        {"instance_id": 3, "bbox_xyxy": left["bbox_xyxy"], "rib_id": "R1"}
    ]
    assert get(released / "qa.json")["detector_boxes"] == 1
    with pytest.raises(ValueError, match="stale"):
        run("changed", reviews, cutoff=0.2)
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "unverified",
        "split",
        "official_test",
        "geometry",
        "affine",
        "ids",
        "source",
        "image",
    ],
)
def test_incompatible_input_publishes_nothing(inputs, tmp_path, fault):
    frac, s1, camera, split = inputs
    doc = get(frac)
    row = doc["cases"][0]
    (rec,) = get(s1)["samples"]
    if fault == "unverified":
        row["status"] = "pending"
    elif fault == "official_test":
        row["official_split"] = "test"
    elif fault == "split":
        row["split"] = "val"
    elif fault == "geometry":
        rec["effective_geometry"]["source_lps_mm"][0] += 1
        put(s1, build_drr_manifest([rec], split, camera))
    elif fault == "affine":
        path = tmp_path / row["fracture_path"]
        img = nib.load(path)
        affine = img.affine.copy()
        affine[0, 3] += 1
        nib.save(nib.Nifti1Image(np.array(img.dataobj), affine), path)
        row["fracture_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif fault == "ids":
        row["instance_ids"] = [3]
    elif fault == "source":
        row["ribseg_sha256"] = "0" * 64
    elif fault == "image":
        (tmp_path / rec["image_relpath"]).write_bytes(b"wrong DRR")
    put(frac, doc)
    with pytest.raises(ValueError):
        generate(frac, s1, None, tmp_path / "out", 0.1, camera, split)
    assert not (tmp_path / "out").exists()
