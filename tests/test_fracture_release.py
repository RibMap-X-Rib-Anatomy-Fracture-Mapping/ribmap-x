"""FRAC-03 intake. All files here are made in temporary directories."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ribmapx.detection import pipeline, xraydar
from ribmapx.detection import release as r
from ribmapx.detection.data import FractureDataset
from ribmapx.detection.pipeline import run_pipeline
from ribmapx.detection.trainer import save_json
from scripts import train_fracture


@pytest.mark.parametrize("condition", ["F0", "F1"])
def test_real_runs_require_selected_release(tmp_path: Path, condition: str) -> None:
    required = "Missing X-Raydar" if condition == "F0" else "BLOCKED"
    with pytest.raises(ValueError, match=required):
        run_pipeline(condition, 1, runs=tmp_path)
    with pytest.raises(ValueError, match="Synthetic"):
        run_pipeline(condition, 1, real_root=tmp_path, smoke="offline", runs=tmp_path)
    assert not list(tmp_path.iterdir())


def test_projected_f1_uses_real_gate_and_distinct_run(tmp_path, monkeypatch):
    def choose_gate(condition):
        assert condition == "F0"
        return {"real": {"plan_sha256": "stub", "release_sha256": "stub"}}

    real = r.Cohort({}, {"source": "real"})
    drr = r.Cohort({}, {"source": "DRR", "label_source": "projection_only"})

    def load_projected(release, root, gate):
        assert release == tmp_path / "detector_projected.json"
        assert root == tmp_path and gate is None
        return drr

    stages = []

    def stage(name, run, context, config, data, device, resume, parent, end_epoch):
        assert context["seed"] == 42
        assert data is (drr if name == "pretrain" else real)
        assert parent is (stages[-1] if stages else None)
        result = dict.fromkeys(
            (
                "best_epoch",
                "best",
                "best_sha256",
                "last_sha256",
                "elapsed_seconds",
                "peak_vram_bytes",
                "gpu_hours",
                "epochs",
                "steps",
            ),
            0,
        )
        result["status"] = "completed"
        stages.append(result)
        return result

    monkeypatch.setattr(pipeline, "approval", choose_gate)
    monkeypatch.setattr(pipeline, "load_real", lambda *args: real)
    monkeypatch.setattr(pipeline, "load_drr", load_projected)
    monkeypatch.setattr(pipeline, "_stage", stage)
    result = run_pipeline(
        "F1",
        1,
        device="cpu",
        real_release=tmp_path,
        real_root=tmp_path,
        drr_release=tmp_path / "detector_projected.json",
        drr_root=tmp_path,
        projected_drr=True,
        runs=tmp_path,
    )
    assert result["status"] == "completed"
    assert list(result["stages"]) == ["pretrain", "finetune"]
    assert result["identity"]["run_id"] == "XRAYDAR-DET-F1-PROJECTED-42-001"


def test_independent_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = r.read_json(r.APPROVAL)
    monkeypatch.setattr(r, "APPROVAL", tmp_path / "permission.json")
    monkeypatch.setattr(r, "PROTOCOL", tmp_path / "test.md")
    r.PROTOCOL.write_text("## fixture — DET-F0\n## fixture — DET-F1", encoding="utf-8")
    doc.update(
        protocol_amendment="fixture",
        protocol_sha256=r.file_sha(r.PROTOCOL),
        config_sha256=r.CONFIG_SHA,
    )
    doc["real"].update(
        status="APPROVED",
        plan_sha256="e" * 64,
        release_sha256="f" * 64,
        source="X-Raydar",
    )
    save_json(r.APPROVAL, doc)
    assert r.approval("F0") == doc
    with pytest.raises(ValueError, match="DET-F1"):
        r.approval("F1")
    doc["drr"].update(
        status="APPROVED",
        reviewed_release_sha256="d" * 64,
        threshold_mm=0.1,
        independent_review_complete=True,
    )
    save_json(r.APPROVAL, doc)
    assert r.approval("F1") == doc
    doc["real"]["source"] = "wrong source"
    save_json(r.APPROVAL, doc)
    with pytest.raises(ValueError, match="DET-F0"):
        r.approval("F1")


@pytest.fixture
def raydar(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    annotations, entries = [], []
    contents = {}

    def mark(reader, xyxy):
        return {
            "label": "rib_fracture",
            "annotator": reader,
            **dict(zip(("x_min", "y_min", "x_max", "y_max"), xyxy, strict=True)),
        }

    for i in range(12):
        name = f"images/{i}.png"
        native = (np.arange(400 * 448, dtype=np.uint32) + i) % 256
        Image.fromarray(native.reshape(400, 448).astype(np.uint8)).save(source / name)
        raw = (source / name).read_bytes()
        contents[name] = raw
        entries.append(
            {
                "path": name,
                "size": len(raw),
                "lfs": {"oid": hashlib.sha256(raw).hexdigest()},
            }
        )
        boxes = [] if i < 5 else [mark("a", (10, 12, 28, 38))]
        if i == 10:
            boxes.extend([mark("b", (12, 14, 30, 40)), mark("b", (80, 100, 110, 120))])
        if i == 11:
            boxes.append(mark("b", (190, 194, 230, 224)))
        annotations.append(
            {
                "xray_id": str(i),
                "image_file": name,
                "consensus_labels": ["rib_fracture"] if i >= 5 else [],
                "bounding_boxes": boxes,
                "report_text": "private example",
            }
        )
    raw = "\n".join(map(json.dumps, annotations)).encode()
    monkeypatch.setattr(xraydar, "ANNOTATION_SHA", hashlib.sha256(raw).hexdigest())
    plan = xraydar.build_plan(raw, entries)
    return source, plan, raw, entries, contents


def test_xraydar_release_and_png_dataloader(raydar, tmp_path):
    source, plan, raw, entries, _ = raydar
    expected = r.canonical_digest(plan)
    assert xraydar.build_plan(raw, entries[::-1]) == plan
    assert plan["withheld"] == 1
    assert "report_text" not in json.dumps(plan)
    paired = next(
        row
        for row in plan["partitions"]["train"]
        if row["label_group"] == "paired_readers"
    )
    assert paired["boxes"] == [{"bbox_xyxy": [11, 13, 29, 39], "reader_count": 2}]
    assert paired["image_status"] == "positive_with_ignore"
    assert len(paired["ignore_boxes"]) == 1
    for row in plan["partitions"]["test"]:
        (source / row["image_relpath"]).unlink()
    output = tmp_path / "release.json"
    result = r.finalize_real(plan, source, output, expected)
    assert result["reserved_test"] == 2
    cohort = r.load_real(output, source, expected)
    dataset = FractureDataset(
        cohort.samples["val"], "val", {**r.load_config(), "model": {"input_size": 128}}
    )
    index = next(i for i, sample in enumerate(cohort.samples["val"]) if sample.boxes)
    tensor, target, _ = dataset[index]
    assert tuple(tensor.shape) == (3, 128, 128)
    assert target["boxes"].shape == (1, 4)
    with pytest.raises(ValueError, match="plan SHA-256"):
        r.load_real(output, source, "0" * 64)
    cohort.samples["val"][index].path.write_bytes(b"tampered png")
    with pytest.raises(ValueError, match="digest changed"):
        dataset[index]


def test_stage_development_excludes_holdout_and_cleans(raydar, tmp_path, monkeypatch):
    _, plan, _, _, contents = raydar
    downloaded = set()

    def fetch(url, length):
        name = "images/" + url.rsplit("/", 1)[-1]
        downloaded.add(name)
        assert len(contents[name]) == length
        return contents[name]

    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setattr(xraydar, "_fetch", fetch)
    with xraydar.stage_development(plan) as staged:
        assert all((staged / name).is_file() for name in downloaded)
        assert staged.parent == tmp_path
        planned = {
            row["image_relpath"]
            for k in xraydar.DEVELOPMENT
            for row in plan["partitions"][k]
        }
        assert downloaded == planned
    assert not staged.exists()


def test_first_train_stages_once_and_finalizes_missing_manifest(
    raydar, tmp_path, monkeypatch
):
    _, plan, _, _, contents = raydar
    expected = r.canonical_digest(plan)
    source = raydar[0]
    known = r.finalize_real(plan, source, tmp_path / "verified.json", expected)
    output = tmp_path / "new.json"
    calls = []

    def fetch(url, length):
        calls.append(url)
        return contents["images/" + url.rsplit("/", 1)[-1]]

    def train(condition, sequence, *, real_release, real_root, **kwargs):
        assert (condition, sequence, real_release) == ("F0", 1, output)
        cohort = r.load_real(real_release, real_root, expected, known["release_sha256"])
        assert cohort.provenance == known
        return {"status": "completed"}

    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setattr(xraydar, "_fetch", fetch)
    monkeypatch.setattr(train_fracture, "fetch_plan", lambda: plan)
    monkeypatch.setattr(train_fracture, "approval", lambda _: {"real": known})
    monkeypatch.setattr(train_fracture, "run_pipeline", train)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_fracture", "--stage-xraydar", "--real-release", str(output)],
    )
    train_fracture.main()
    assert output.is_file()
    assert (
        len(calls)
        == len(set(calls))
        == sum(len(plan["partitions"][sp]) for sp in xraydar.DEVELOPMENT)
    )


def test_xraydar_rejects_repeat_bytes_and_bad_download(raydar, monkeypatch):
    source, plan, raw, tree, _ = raydar
    tree[1]["lfs"]["oid"] = tree[0]["lfs"]["oid"]
    with pytest.raises(ValueError, match="duplicate"):
        xraydar.build_plan(raw, tree)
    row = plan["partitions"]["train"][0]
    monkeypatch.setattr(xraydar, "_fetch", lambda *_: b"corrupt")
    with pytest.raises(ValueError, match="pinned source"):
        xraydar._download(source, row)


@pytest.mark.parametrize("projected", [False, True])
def test_drr_v2_label_source_official_split_and_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, projected: bool
) -> None:
    split = r.read_json(r.ROOT / "configs/splits/ribseg_ct_v1.json")
    s1 = {"sha256": r.S1, "ct_split_sha256": split["sha256"], "samples": []}
    monkeypatch.setattr(r, "validate_drr_manifest", lambda *args, **kwargs: None)
    release = {
        "schema_version": 2,
        "class_names": ["rib_fracture"],
        "bbox_format": r.BOX_FORMAT,
        "partitions": {"train": [], "val": []},
        "provenance": {
            "s1_sha256": r.S1,
            "camera_sha256": r.CAMERA,
            "core_partitions_sha256": r.CT_CORE,
            "s1_ct_split_sha256": split["sha256"],
            "ct_split_sha256": split["sha256"],
            "threshold_mm": 0 if projected else 0.1,
            "frac01_sha256": "1" * 64,
            "verified_by": "fixture",
            "verification_ref": "fixture.json#sha256=" + "a" * 64,
        },
    }
    if projected:
        release["provenance"]["label_source"] = "projection_only"
        positive, negative = "projected_positive", "annotation_negative"
    else:
        positive, negative = "positive_clean", "confirmed_negative"
    for i, cid in enumerate(("RibFrac1", "RibFrac421", "RibFrac422")):
        official = r.official_split(cid)
        path = tmp_path / f"{i}.png"
        Image.fromarray(np.arange(512 * 512, dtype=np.uint16) + i).save(path)
        mask = tmp_path / f"{i}.npz"
        mask.write_bytes(bytes([i]))
        base = {
            "ct_id": cid,
            "sample_id": str(i),
            "image_relpath": path.name,
            "image_sha256": r.file_sha(path),
            "mask_relpath": mask.name,
            "mask_sha256": r.file_sha(mask),
            "shape_hw": [512, 512],
        }
        s1["samples"].append(
            {**base, "qa_status": "valid", "view_id": "pa_00", "split": "train"}
        )
        release["partitions"][official].append(
            {
                **base,
                "official_split": official,
                "s1_split": "train",
                "ignore_boxes": [],
                "image_status": positive if i != 2 else negative,
                "boxes": [
                    {"instance_id": 1, "label_code": -1, "bbox_xyxy": [1, 2, 3, 4]}
                ]
                if i != 2
                else [],
            }
        )
    save_json(tmp_path / "drr_manifest.json", s1)

    def read(*, mismatch: bool = False) -> r.Cohort:
        doc = tmp_path / "detector.json"
        save_json(doc, {**release, "sha256": r.canonical_digest(release)})
        gate = {"reviewed_release_sha256": r.file_sha(doc), "threshold_mm": 0.1}
        return r.load_drr(doc, tmp_path, None if projected != mismatch else gate)

    assert len(read().samples["val"]) == 2
    with pytest.raises(ValueError, match="label source"):
        read(mismatch=True)
    val = release["partitions"]["val"]
    val[0]["official_split"] = "train"
    with pytest.raises(ValueError, match="misplaced"):
        read()
    val[0]["official_split"] = "val"
    mask.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        read()
    release["partitions"]["val"] = []
    with pytest.raises(ValueError, match="positive"):
        read()
