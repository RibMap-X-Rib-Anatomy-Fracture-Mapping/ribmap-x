"""FRAC-03 intake. All files here are made in temporary directories."""

import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid,
)

from ribmapx.detection import kaggle_source, pipeline, real_staging
from ribmapx.detection import release as r
from ribmapx.detection.data import FractureDataset
from ribmapx.detection.kaggle_source import COMPETITION, _fetch
from ribmapx.detection.pipeline import run_pipeline
from ribmapx.detection.trainer import save_json
from scripts.finalize_fracture_release import finalize


@pytest.mark.parametrize("condition", ["F0", "F1"])
def test_current_gate_blocks_before_data(tmp_path: Path, condition: str) -> None:
    with pytest.raises(ValueError, match="BLOCKED"):
        run_pipeline(condition, 1, bundle=tmp_path / "missing", runs=tmp_path)
    with pytest.raises(ValueError, match="Synthetic"):
        run_pipeline(condition, 1, bundle=tmp_path, smoke="offline", runs=tmp_path)
    assert not list(tmp_path.iterdir())


def test_projected_f1_uses_real_gate_and_distinct_run(tmp_path, monkeypatch):
    def choose_gate(condition):
        assert condition == "F0"
        return {"real": {"reviewed_release_sha256": "stub"}}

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
        bundle=tmp_path,
        real_release=tmp_path,
        real_root=tmp_path,
        drr_release=tmp_path / "detector_projected.json",
        drr_root=tmp_path,
        projected_drr=True,
        runs=tmp_path,
    )
    assert result["status"] == "completed"
    assert list(result["stages"]) == ["pretrain", "finetune"]
    assert result["identity"]["run_id"] == "DET-F1-PROJECTED-42-001"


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
        reviewed_release_sha256="e" * 64,
        reader_review_complete=True,
        overlap_cleared=True,
        dua_verified=True,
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
    doc["real"]["dua_verified"] = False
    save_json(r.APPROVAL, doc)
    with pytest.raises(ValueError, match="DET-F0"):
        r.approval("F1")


def dicom(path: Path, i: int) -> None:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = 512, 640
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.SamplesPerPixel = 1
    ds.PixelRepresentation = 0
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelData = (np.arange(512 * 640, dtype=np.uint16) + i).tobytes()
    ds.save_as(path, enforce_file_format=True)


@pytest.fixture
def real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    parts = {"train": ["a", "b", "e"], "val": ["c", "d"], "test": ["reserved"]}
    labels = {}
    for key in "abcde":
        pos = key in "ac"
        labels[key] = {
            "image_id": key,
            "label_group": "positive_consensus" if pos else "consensus_no_finding",
            "iou_components": [{"component_id": k} for k in ("A", "B")] if pos else [],
            "source_split": "train",
            "malformed_rows": [],
        }
    digest = r.canonical_digest(parts)
    save_json(
        tmp_path / "split.json",
        {
            "seed": 42,
            "version": "frac01_v1",
            "partitions": parts,
            "partitions_sha256": digest,
            "official_test": {"image_ids": ["official"]},
        },
    )
    save_json(tmp_path / "labels.json", {"images": labels})
    monkeypatch.setattr(r, "PARTITIONS", digest)
    monkeypatch.setattr(r, "SPLIT_FILE", r.file_sha(tmp_path / "split.json"))
    monkeypatch.setattr(r, "LABELS_FILE", r.file_sha(tmp_path / "labels.json"))
    path = tmp_path / "template.json"
    r.review_template(tmp_path, path)
    doc = r.read_json(path)
    doc["review_ref"] = "fixture"
    assert set(doc["images"]) == set("abcde")
    doc["images"]["e"]["image_status"] = "withheld"
    for i, key in enumerate("abcd"):
        row = doc["images"][key]
        file = tmp_path / f"{key}.dcm"
        dicom(file, i)
        row.update(
            image_relpath=file.name, image_sha256=r.file_sha(file), shape_hw=[512, 640]
        )
        if key in "ac":
            row.update(
                image_status="positive_with_ignore",
                boxes=[{"component_id": "A", "bbox_xyxy": [2, 3, 9, 10]}],
                ignore_boxes=[{"component_id": "B", "bbox_xyxy": [5, 12, 31, 20]}],
            )
        else:
            row.update(image_status="confirmed_negative")
    return doc


def load(tmp_path: Path, doc: dict) -> r.Cohort:
    path = tmp_path / "release.json"
    save_json(path, doc)
    return r.load_real(tmp_path, path, tmp_path, r.file_sha(path))


def test_native_dicom_review_intake(real: dict, tmp_path: Path) -> None:
    cohort = load(tmp_path, real)
    ds = FractureDataset(cohort.samples["val"], "val", r.load_config())
    assert len(ds) == 2 and cohort.provenance["withheld"] == 1
    assert ds.pixels(0)[0, 0] > ds.pixels(0)[0, 1]
    _, target, _ = ds[0]
    # The resize rounds 1638.4 rows to 1638 before adding 205 px of padding.
    np.testing.assert_allclose(
        target["boxes"], [[6.4, 205 + 3 * 1638 / 512, 28.8, 205 + 10 * 1638 / 512]]
    )
    assert target["ignore_boxes"].shape == (1, 4)
    assert ds[1][1]["boxes"].shape == (0, 4)


def test_finalize_real_review_hashes_actual_images(real: dict, tmp_path: Path) -> None:
    real["images"]["a"]["image_sha256"] = None
    real["images"]["a"]["native_bbox_review_candidates"] = ["review workspace only"]
    review = tmp_path / "decisions.json"
    final = tmp_path / "reviewed.json"
    save_json(review, real)
    summary = finalize(tmp_path, review, tmp_path, final)
    doc = r.read_json(final, summary["sha256"])
    assert doc["images"]["a"]["image_sha256"] == r.file_sha(tmp_path / "a.dcm")
    assert doc["images"]["a"]["boxes"] == real["images"]["a"]["boxes"]
    assert "native_bbox_review_candidates" not in doc["images"]["a"]
    assert doc["images"]["e"]["image_status"] == "withheld"
    assert r.read_json(review) == real
    with pytest.raises(ValueError, match="already exists"):
        finalize(tmp_path, review, tmp_path, final)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("image_status", "unreviewed", "Inconsistent positive"),
        ("shape_hw", [640, 512], "dimensions"),
        ("image_sha256", "0" * 64, "bytes changed"),
    ],
)
def test_finalize_refuses_to_publish_bad_review(
    real: dict, tmp_path: Path, field: str, value: object, error: str
) -> None:
    real["images"]["a"][field] = value
    review = tmp_path / "decisions.json"
    final = tmp_path / "reviewed.json"
    save_json(review, real)
    with pytest.raises(ValueError, match=error):
        finalize(tmp_path, review, tmp_path, final)
    assert not final.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("image_status", "unreviewed"),
        ("image_relpath", "a.png"),
        ("split", "test"),
        ("ignore_boxes", []),
        ("image_sha256", "0" * 64),
        ("image_relpath", "../a.dcm"),
        ("shape_hw", [384, 384]),
        ("boxes", []),
        ("boxes", [{"component_id": "A", "bbox_xyxy": [5, 2, 3, 8]}]),
    ],
)
def test_reject_real_drift(real: dict, tmp_path: Path, key: str, value: object) -> None:
    real["images"]["a"][key] = value
    with pytest.raises(ValueError):
        load(tmp_path, real)


def test_reject_extra_image_or_wrong_roster(real: dict, tmp_path: Path) -> None:
    real["images"]["reserved"] = {}
    with pytest.raises(ValueError, match="development"):
        load(tmp_path, real)
    (tmp_path / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        load(tmp_path, real)


@pytest.mark.parametrize(
    ("source", "corrupt", "prepare"),
    [
        ("physionet", False, False),
        ("physionet", True, False),
        ("kaggle", False, False),
        ("kaggle", True, False),
        ("kaggle", False, True),
    ],
)
def test_staging_verifies_and_cleans(
    real: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    corrupt: bool,
    prepare: bool,
) -> None:
    split_path = tmp_path / "split.json"
    labels_path = tmp_path / "labels.json"
    split = r.read_json(split_path)
    parts = split["partitions"]
    for partition in ("train", "val"):
        parts[partition] = [key * 32 for key in parts[partition]]
    split["partitions_sha256"] = r.canonical_digest(parts)
    real["partitions_sha256"] = split["partitions_sha256"]
    labels = r.read_json(labels_path)
    labels["images"] = {key * 32: row for key, row in labels["images"].items()}
    real["images"] = {key * 32: row for key, row in real["images"].items()}
    for key, row in real["images"].items():
        if row["image_status"] != "withheld":
            row["image_relpath"] = f"train/{key}.dicom"
            if prepare:
                row["image_sha256"] = None
    save_json(split_path, split)
    save_json(labels_path, labels)
    release = tmp_path / "release.json"
    save_json(release, real)
    monkeypatch.setattr(r, "PARTITIONS", split["partitions_sha256"])
    monkeypatch.setattr(r, "SPLIT_FILE", r.file_sha(split_path))
    monkeypatch.setattr(r, "LABELS_FILE", r.file_sha(labels_path))
    monkeypatch.setattr(
        real_staging,
        "approval",
        lambda _: {"real": {"reviewed_release_sha256": r.file_sha(release)}},
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_TMPDIR", str(scratch))
    calls = []

    def fake_transfer(root: Path, files: dict[str, str]) -> None:
        assert root.is_relative_to(scratch)
        for remote, local in files.items():
            key = Path(remote).stem
            assert remote == f"train/{key}.dicom"
            calls.append(key)
            out = root / local
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(
                b"corrupt"
                if corrupt and key[0] == "a"
                else (tmp_path / f"{key[0]}.dcm").read_bytes()
            )

    def fake_physionet(slug: str, **options) -> None:
        assert slug == "vindr-cxr" and options["version"] == "1.0.0"
        assert options["source"] == "physionet"
        assert options["base_url"] == "https://physionet.org"
        assert options["show_progress"] is False
        fake_transfer(Path(options["output_dir"]), options["files"])

    monkeypatch.setitem(
        sys.modules, "physionet", SimpleNamespace(download=fake_physionet)
    )
    monkeypatch.setattr(real_staging, "download_kaggle", fake_transfer)
    ctx = (
        real_staging.stage_review_data(tmp_path, release, source)
        if prepare
        else real_staging.stage_training_data("F0", tmp_path, release, source)
    )
    if corrupt:
        with pytest.raises(ValueError, match="SHA-256"), ctx:
            pytest.fail("A corrupt transfer must prevent training")
    else:
        with ctx as staged:
            if prepare:
                summary = finalize(
                    tmp_path, release, staged, tmp_path / "reviewed.json"
                )
                assert summary["counts"]["val"]["images"] == 2
            else:
                cohort = r.load_real(tmp_path, release, staged, r.file_sha(release))
                assert cohort.provenance["counts"]["val"]["images"] == 2
                assert cohort.provenance["withheld"] == 1
    assert sorted(calls) == [key * 32 for key in "abcd"]
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("archive_member", [None, "train/x.dicom", "../x.dicom"])
def test_kaggle_one_file_isolated(tmp_path: Path, archive_member: str | None) -> None:
    def fetch(competition, filename, path, *, quiet, unzip):
        assert competition == COMPETITION and filename == "train/x.dicom"
        assert quiet and not unzip
        d = Path(path) / "train"
        d.mkdir()
        if archive_member is None:
            (d / "x.dicom").write_bytes(b"fixture")
        else:
            with ZipFile(d / "x.dicom.zip", "w") as archive:
                archive.writestr(archive_member, b"fixture")

    api = SimpleNamespace(competition_download_file=fetch)
    if archive_member == "../x.dicom":
        with pytest.raises(ValueError, match="single expected DICOM"):
            _fetch(api, tmp_path, "train/x.dicom", "my/train/x.dcm")
        assert not (tmp_path / "my/train/x.dcm").exists()
    else:
        _fetch(api, tmp_path, "train/x.dicom", "my/train/x.dcm")
        assert (tmp_path / "my/train/x.dcm").read_bytes() == b"fixture"
    assert not list(tmp_path.glob("kaggle-*"))


def test_kaggle_archive_retries_and_only_opens_selected_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    errors = pytest.importorskip("requests.exceptions")
    monkeypatch.setattr(kaggle_source.time, "sleep", lambda _: None)
    paths = []
    opened = []
    read_member = ZipFile.open

    def track_member(archive, member, mode="r", *args, **kwargs):
        if mode == "r":
            opened.append(member.filename)
        return read_member(archive, member, mode, *args, **kwargs)

    def transfer(competition, path, *, force, quiet, unzip):
        assert competition == COMPETITION
        assert (force, quiet, unzip) == (False, True, False)
        paths.append(Path(path))
        assert paths[-1].parent == tmp_path
        package = paths[-1] / f"{competition}.zip"
        if len(paths) == 1:
            package.write_bytes(b"partial transfer")
            raise errors.ConnectTimeout("test timeout")
        assert package.read_bytes() == b"partial transfer"
        with ZipFile(package, "w") as archive:
            archive.writestr("test/held_out.dicom", b"held out")
            archive.writestr("train/withheld.dicom", b"withheld")
            archive.writestr("../escape.dicom", b"unexpected")
            archive.writestr("train/wanted.dicom", b"selected DICOM")

    monkeypatch.setattr(ZipFile, "open", track_member)
    log = StringIO()
    kaggle_source._download_archive(
        SimpleNamespace(competition_download_files=transfer),
        tmp_path,
        {"train/wanted.dicom": "images/wanted.dicom"},
        log,
    )
    assert len(paths) == 2 and paths[0] == paths[1]
    assert opened == ["train/wanted.dicom"]
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "images",
        "images/wanted.dicom",
    ]
    assert (tmp_path / "images/wanted.dicom").read_bytes() == b"selected DICOM"
    assert "archive download: ConnectTimeout" in log.getvalue()
    assert "Kaggle extracted 1/1" in log.getvalue()


def test_kaggle_archive_missing_selected_member_is_rejected_before_extraction(
    tmp_path: Path,
) -> None:
    package = tmp_path / "test.zip"
    with ZipFile(package, "w") as archive:
        archive.writestr("train/present.dicom", b"test")
    with pytest.raises(ValueError, match="Kaggle ZIP is missing 1 selected DICOMs"):
        kaggle_source._extract_selected(
            package,
            tmp_path,
            {"train/present.dicom": "a.dicom", "train/absent.dicom": "b.dicom"},
            StringIO(),
        )
    assert list(tmp_path.iterdir()) == [package]


def test_kaggle_retries_connect_timeout_and_redacts_url(monkeypatch) -> None:
    requests = pytest.importorskip("requests")
    waits = []
    monkeypatch.setattr(kaggle_source.time, "sleep", waits.append)
    log = StringIO()
    request = requests.Request(
        "GET", "https://storage.googleapis.com/private-study.dicom?signature=secret"
    ).prepare()
    calls = []

    def flaky() -> None:
        calls.append(True)
        if len(calls) <= 2:
            raise requests.exceptions.ConnectTimeout(
                "private DICOM error", request=request
            )

    kaggle_source._with_retry(flaky, "DICOM download", log)
    assert len(calls) == 3 and waits == [2, 5]
    assert "storage.googleapis.com" in log.getvalue()
    assert "private" not in log.getvalue() and "secret" not in log.getvalue()


@pytest.mark.parametrize(
    ("code", "attempts", "waits"),
    [(403, 1, []), (429, 4, [20, 20, 20]), (503, 4, [2, 5, 10])],
)
def test_kaggle_http_failure_policy(
    monkeypatch, code: int, attempts: int, waits
) -> None:
    requests = pytest.importorskip("requests")
    sleep = []
    monkeypatch.setattr(kaggle_source.time, "sleep", sleep.append)
    response = requests.Response()
    response.status_code = code
    response.url = "https://api.kaggle.com/v1/secret"
    if code == 429:
        response.headers["Retry-After"] = "20"
    calls = []

    def fail() -> None:
        calls.append(True)
        raise requests.HTTPError("Hidden token", response=response)

    log = StringIO()
    with pytest.raises(
        ValueError, match=rf"authentication: HTTP {code}.*api.kaggle.com"
    ) as error:
        kaggle_source._with_retry(fail, "authentication", log)
    assert len(calls) == attempts and sleep == waits
    assert "secret" not in str(error.value) + log.getvalue()
    assert "Hidden token" not in str(error.value) + log.getvalue()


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
