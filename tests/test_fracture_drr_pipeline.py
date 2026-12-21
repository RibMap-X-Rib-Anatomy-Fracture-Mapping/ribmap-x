"""Temporary NIfTI → native S1 export → FRAC-02 review round-trip, without patient data."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from ribmapx.detection import release
from ribmapx.drr import generate_fracture_dataset as generate
from ribmapx.drr.dataset import build_drr_manifest, export_drr_sample
from ribmapx.drr.renderer import DRRQAConfig, load_drr_camera_config, render_pa_drr
from ribmapx.drr.ribseg_data import audit_ct_and_label_bytes
from scripts.generate_fracture_drr import generate_from_raw

ROOT = Path(__file__).resolve().parents[1]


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
    outside = getattr(request, "param", None) == "outside"
    shape = (96 if outside else 32, 12, 32)
    ribs = np.zeros(shape, dtype=np.int16)
    ribs[4:8, 2:10, 10:22] = 13
    ribs[23:27, 2:10, 10:22] = 1
    ids = np.zeros_like(ribs)
    ids[4:8, 2:5, 12:16] = 3
    ids[23:27, 2:5, 18:21] = 52
    row = {
        "ct_id": "RibFrac422" if outside else getattr(request, "param", "RibFrac422"),
        "split": "train",
        "official_split": "val",
        "status": "verified",
        "instance_ids": [3, 52],
        "instance_label_codes": {"3": -1, "52": 2},
        "annotation_status": "positive",
    }
    if outside:
        ids[90, 6, 12] = 99
        row["instance_ids"].append(99)
        row["instance_label_codes"]["99"] = 1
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
            "verification_ref": "phantom.json#sha256="
            + hashlib.sha256(b"phantom").hexdigest(),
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


@pytest.mark.parametrize("inputs", ["RibFrac422", "outside"], indirect=True)
def test_projected_labels_export_without_reader_review(inputs, tmp_path):
    frac, s1, camera, split = inputs
    out = tmp_path / "projected"
    with pytest.raises(ValueError, match="threshold-mm=0"):
        generate(frac, s1, None, out, 0.1, camera, split, projected_labels=True)
    counts = generate(frac, s1, None, out, 0, camera, split, projected_labels=True)
    doc = get(out / "detector_projected.json")
    assert doc["provenance"]["label_source"] == "projection_only"
    assert not (out / "detector.json").exists()
    assert not (out / "review_template.json").exists()
    validation = doc["partitions"]["val"]
    if counts["lost"]:
        assert validation == []  # The phantom has an instance entirely outside the PA.
    else:
        (row,) = validation
        assert row["image_status"] == "projected_positive"
        assert {box["instance_id"] for box in row["boxes"]} == {3, 52}
        assert row["ignore_boxes"] == []


def test_projected_batch_audits_raw_inputs_and_keeps_source_provenance(
    inputs, tmp_path, monkeypatch
):
    frac, s1, camera, split = inputs
    row = get(frac)["cases"][0]
    raw = tmp_path / "ribfrac"
    raw.mkdir()
    for field, role in (("ct", "image"), ("ribseg", "rib-seg"), ("fracture", "label")):
        shutil.copyfile(
            tmp_path / row[f"{field}_path"], raw / f"RibFrac422-{role}.nii.gz"
        )
    (raw / "ribfrac-val-info.csv").write_text(
        "public_id,label_id,label_code\nRibFrac422,0,0\nRibFrac422,3,-1\nRibFrac422,52,2\n",
        encoding="utf-8",
    )
    (raw / "RibFrac501-image.nii.gz").write_bytes(b"untouched test case")

    checked = []

    def validate_candidate(candidate, root, gate):
        assert candidate.name == "detector_projected.json"
        assert root == s1.parent and gate is None
        checked.append(True)

    monkeypatch.setattr(release, "load_drr", validate_candidate)
    out = tmp_path / "projected"
    counts = generate_from_raw(
        raw, s1, ROOT / "configs/splits/ribseg_ct_v1.json", out, camera, split, 0.5
    )
    assert checked == [True] and counts["detector_images"] == 1
    audit = get(out / "ct_manifest.json")
    assert all(case["official_split"] != "test" for case in audit["cases"])
    assert get(out / "projection_inputs.json")["verified_by"] == "automatic_sha256"


def test_review_round_trip_and_stale_rejection(inputs, tmp_path):
    frac, s1, camera, split = inputs

    def run(out, reviews=None, cutoff=0.1):
        generate(frac, s1, reviews, tmp_path / out, cutoff, camera, split)
        return tmp_path / out

    first = run("candidates")
    assert get(first / "detector.json")["partitions"] == {"train": [], "val": []}
    qa = get(first / "qa.json")
    assert qa["official_x_s1_split"] == {"val/train": 1}
    assert qa["detector_official_x_s1_split"] == {}
    assert qa["detector_ignore_boxes"] == 0
    (case,) = get(first / "manifest.json")["cases"]
    left, right = sorted(case["lesions"], key=lambda l: l["instance_id"])
    assert left["rib_id"] == "R1" and right["rib_id"] == "L1"
    assert left["bbox_xyxy"][2] < right["bbox_xyxy"][0]
    for lesion in case["lesions"]:
        assert (
            list(Image.open(first / lesion["mask_path"]).getbbox())
            == lesion["bbox_xyxy"]
        )
    assert (
        hashlib.sha256((first / case["overlay_path"]).read_bytes()).hexdigest()
        == case["overlay_sha256"]
    )
    template = get(first / "review_template.json")
    with pytest.raises(ValueError, match="Missing"):
        run("partial", put(tmp_path / "partial.json", template[:1]))
    for bad in ({}, [None]):
        with pytest.raises(ValueError, match="list"):
            run("malformed", put(tmp_path / "malformed.json", bad))
    for r in template:
        r.update(
            decision="visible_aligned" if r["instance_id"] == 3 else "ambiguous",
            reviewer="test reader",
            notes="phantom visibility QA",
        )
    with pytest.raises(ValueError, match="Unknown review decision"):
        run(
            "invalid",
            put(
                tmp_path / "invalid.json",
                [dict(r, decision="confirmed_negative") for r in template],
            ),
        )
    reviews = put(tmp_path / "reviews.json", template)
    mixed = run("mixed", reviews)
    qa = get(mixed / "qa.json")
    assert qa["detector_ignore_boxes"] == 1
    assert qa["detector_official_x_s1_split"] == {"val/train": 1}
    (partial,) = get(mixed / "detector.json")["partitions"]["val"]
    assert partial["image_status"] == "positive_with_ignore"
    assert [b["instance_id"] for b in partial["boxes"]] == [3]
    assert [b["instance_id"] for b in partial["ignore_boxes"]] == [52]
    assert (
        get(mixed / "manifest.json")["cases"][0]["lesions"][0]["review"]["notes"]
        == "phantom visibility QA"
    )
    next(r for r in template if r["instance_id"] == 52)["decision"] = (
        "not_visible_aligned"
    )
    put(reviews, template)
    released = run("released", reviews)
    doc = get(released / "detector.json")
    assert doc["provenance"] == get(released / "manifest.json")["provenance"]
    for field in ("verification_ref", "verified_by"):
        assert doc["provenance"][field] == get(frac)[field]
    digest = doc.pop("sha256")
    assert (
        hashlib.sha256(
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == digest
    )
    exported = doc["partitions"]
    assert exported["train"] == []  # S1 training membership is not the detector split.
    (image,) = exported["val"]
    assert image["s1_split"] == "train"
    assert image["boxes"] == [
        {
            "instance_id": 3,
            "bbox_xyxy": left["bbox_xyxy"],
            "rib_id": "R1",
            "label_code": -1,
            "rib_scope": "target_20",
        }
    ]
    assert get(released / "qa.json")["detector_boxes"] == 1
    assert image["shape_hw"] == [48, 48] and image["image_status"] == "positive_clean"
    for path in ["image_relpath", "mask_relpath"]:
        assert (
            not Path(image[path]).is_absolute() and (s1.parent / image[path]).is_file()
        )
    with pytest.raises(ValueError, match="stale"):
        run("changed", reviews, cutoff=0.2)
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize("inputs", ["outside"], indirect=True)
def test_reviewed_off_detector_sibling_preserves_positives(inputs, tmp_path):
    frac, s1, camera, split = inputs
    out = tmp_path / "candidates"
    generate(frac, s1, None, out, 0.1, camera, split)
    reviews = get(out / "review_template.json")
    for entry in reviews:
        outside = entry["instance_id"] == 99
        if outside:
            assert entry["context"]["bbox_xyxy"] is None
            assert entry["context"]["loss_reason"] == "outside_detector_fov"
        entry.update(
            decision="not_visible_aligned" if outside else "visible_aligned",
            reviewer="phantom reader",
        )
    reviewed = tmp_path / "reviewed"
    generate(frac, s1, put(tmp_path / "r.json", reviews), reviewed, 0.1, camera, split)
    (im,) = get(reviewed / "detector.json")["partitions"]["val"]
    assert {b["instance_id"] for b in im["boxes"]} == {3, 52}
    assert im["image_status"] == "positive_clean"


def test_background_only_audited_negative_at_zero_threshold(inputs, tmp_path):
    frac, s1, camera, split = inputs
    doc = get(frac)
    row = doc["cases"][0]
    path = tmp_path / row["fracture_path"]
    img = nib.load(path)
    nib.save(nib.Nifti1Image(np.zeros(img.shape, np.int16), img.affine), path)
    row.update(
        fracture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        instance_ids=[],
        instance_label_codes={},
        annotation_status="negative",
    )
    put(frac, doc)
    out = tmp_path / "negative"
    generate(frac, s1, None, out, 0.0, camera, split)
    assert get(out / "detector.json")["partitions"] == {"train": [], "val": []}
    assert get(out / "qa.json")["image_status"] == {"withheld": 1}
    (entry,) = get(out / "review_template.json")
    assert entry["instance_id"] is None
    assert entry["context"]["annotation_status"] == "negative"
    assert entry["context"]["image_sha256"] == get(s1)["samples"][0]["image_sha256"]

    def submit(name, entries):
        target = tmp_path / name
        generate(
            frac,
            s1,
            put(tmp_path / "reviews.json", entries),
            target,
            0.0,
            camera,
            split,
        )
        return target

    with pytest.raises(ValueError, match="Missing"):
        submit("missing", [])
    with pytest.raises(ValueError, match="identified reviewer"):
        submit("anonymous", [dict(entry, decision="confirmed_negative")])
    with pytest.raises(ValueError, match="Unknown review decision"):
        submit("invalid", [dict(entry, decision="visible_aligned", reviewer="QA")])
    for decision in ("unreviewed", "ambiguous", "misaligned"):
        withheld = submit(decision, [dict(entry, decision=decision, reviewer="QA")])
        assert get(withheld / "detector.json")["partitions"]["val"] == []

    entry.update(decision="confirmed_negative", reviewer="QA", notes="phantom checked")
    released = submit("confirmed", [entry])
    (case,) = get(released / "manifest.json")["cases"]
    assert case["image_review"]["notes"] == "phantom checked"
    assert case["image_review"]["reviewer"] == "QA"
    assert case["lesions"] == []
    qa = get(released / "qa.json")
    assert qa["detector_official_x_s1_split"] == {"val/train": 1}
    assert qa["instances"] == qa["detector_ignore_boxes"] == 0
    (image,) = get(released / "detector.json")["partitions"]["val"]
    assert image["image_status"] == "confirmed_negative"
    assert image["boxes"] == image["ignore_boxes"] == []
    row["annotation_status"] = "positive"
    put(frac, doc)
    with pytest.raises(ValueError):
        generate(frac, s1, None, tmp_path / "false-negative", 0.0, camera, split)


def test_reviewed_missing_box_does_not_discard_visible_sibling(inputs, tmp_path):
    frac, s1, camera, split = inputs
    # Add a thin sibling. A high physical cutoff removes this one but not the others.
    doc = get(frac)
    row = doc["cases"][0]
    path = tmp_path / row["fracture_path"]
    img = nib.load(path)
    vox = np.array(img.dataobj)
    vox[12, 6, 12] = 99
    nib.save(nib.Nifti1Image(vox, img.affine), path)
    row["fracture_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    row["instance_ids"].append(99)
    row["instance_label_codes"]["99"] = 1
    put(frac, doc)
    first = tmp_path / "thin"
    generate(frac, s1, None, first, 1.9, camera, split)
    reviews = get(first / "review_template.json")
    for entry in reviews:
        missing = entry["instance_id"] == 99
        assert (entry["context"]["bbox_xyxy"] is None) == missing
        entry.update(
            decision="not_visible_aligned" if missing else "visible_aligned",
            reviewer="phantom reader",
        )
    reviewed = tmp_path / "reviewed"
    generate(
        frac, s1, put(tmp_path / "reviews.json", reviews), reviewed, 1.9, camera, split
    )
    (image,) = get(reviewed / "detector.json")["partitions"]["val"]
    assert {b["instance_id"] for b in image["boxes"]} == {3, 52} and image[
        "ignore_boxes"
    ] == []


@pytest.mark.parametrize(
    "fault",
    [
        "unverified",
        "absolute_audit_path",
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
    elif fault == "absolute_audit_path":
        doc["verification_ref"] = str(tmp_path / doc["verification_ref"])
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
