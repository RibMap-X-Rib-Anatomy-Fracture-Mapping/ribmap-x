"""Exercise the pinned RibFrac startup with synthetic archives and no network."""

import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from ribmapx.drr import ribfrac_staging as source


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _archive(entries: dict[str, bytes]) -> bytes:
    raw = io.BytesIO()
    with ZipFile(raw, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return raw.getvalue()


def test_stage_only_locked_train_validation_sources(tmp_path, monkeypatch):
    ct, annotation, anatomy = b"CT", b"fracture", b"anatomy"
    ct_name = "RibFrac421-image.nii.gz"
    label_name = "RibFrac421-label.nii.gz"
    rib_name = "RibFrac421-rib-seg.nii.gz"
    eligible = {
        "ct_id": "RibFrac421",
        "view_id": "pa_00",
        "qa_status": "valid",
        "ct_sha256": _digest(ct),
        "seg_sha256": _digest(anatomy),
    }
    records = source.eligible_records(
        {"samples": [eligible, {**eligible, "ct_id": "RibFrac501"}]}
    )
    assert set(records) == {"RibFrac421"}
    tree = [
        {
            "type": "file",
            "path": f"images/{ct_name}",
            "size": len(ct),
            "lfs": {"oid": _digest(ct)},
        },
        {
            "type": "file",
            "path": "images/RibFrac501-image.nii.gz",
            "size": 1,
            "lfs": {"oid": "0" * 64},
        },
    ]
    labels = _archive(
        {
            f"labels/{label_name}": annotation,
            "labels/RibFrac501-label.nii.gz": b"held-out",
        }
    )
    csv = b"study metadata"
    monkeypatch.setattr(
        source,
        "LABEL_FILES",
        ((1, "labels.zip", _digest(labels)), (1, "info.csv", _digest(csv))),
    )
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    ribseg_archive = tmp_path / "local-ribseg.zip"
    ribseg_archive.write_bytes(_archive({f"ribseg/seg/{rib_name}": anatomy}))
    payloads = {
        "ct_index.json": json.dumps(tree).encode(),
        "labels.zip": labels,
        "info.csv": csv,
        ct_name: ct,
    }

    def fetch(url, target, limit, *, digest=None, size=None):
        payload = payloads[target.name]
        assert len(payload) <= limit
        if digest is not None:
            assert _digest(payload) == digest
        if size is not None:
            assert len(payload) == size
        target.write_bytes(payload)

    monkeypatch.setattr(source, "_fetch", fetch)
    with source.stage_sources(records, ribseg_archive) as raw:
        assert {p.name for p in raw.iterdir()} == {
            ct_name,
            label_name,
            rib_name,
            "info.csv",
        }
        assert raw.parent.parent == tmp_path
    assert not raw.parent.exists()


def test_ct_plan_rejects_wrong_source_hash():
    records = {"RibFrac1": {"ct_sha256": "a" * 64}}
    index = [
        {
            "type": "file",
            "path": "images/RibFrac1-image.nii.gz",
            "size": 2,
            "lfs": {"oid": "b" * 64},
        }
    ]
    with pytest.raises(ValueError, match="does not match locked S1 SHA-256"):
        source._ct_download_plan(index, records)


def test_extract_refuses_double_member_and_wrong_anatomy_hash(tmp_path):
    name = "RibFrac1-rib-seg.nii.gz"
    archive = tmp_path / "ribs.zip"
    dest = tmp_path / "raw"
    dest.mkdir()
    archive.write_bytes(_archive({f"a/{name}": b"x", f"b/{name}": b"x"}))
    with pytest.raises(ValueError, match="repeated"):
        source._extract(archive, dest, {name: _digest(b"x")})
    (dest / name).unlink()
    with pytest.raises(ValueError, match="does not match"):
        source._extract(archive, dest, {name: _digest(b"y")})
