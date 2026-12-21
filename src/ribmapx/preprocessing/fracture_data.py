"""Read-only inventory of staged RibFrac CTs, fracture labels and optional S1 data."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

_CASE = re.compile(r"RibFrac([1-9][0-9]{0,2})")
_VOLUME = re.compile(r"(RibFrac[1-9][0-9]{0,2})-(image|label|rib-seg)\.nii(?:\.gz)?")
_CSV_RANGES = {
    "ribfrac-train-info-1.csv": range(1, 301),
    "ribfrac-train-info-2.csv": range(301, 421),
    "ribfrac-val-info.csv": range(421, 501),
}
_PARTITIONS = ("train", "val", "test")
_LABEL_CODES = {-1, 0, 1, 2, 3, 4}
_AFFINE_ATOL_MM = 1e-3
_LPS_WORLD = np.diag([-1.0, -1.0, 1.0, 1.0])
_NIFTI_ERRORS = (
    OSError,
    EOFError,
    TypeError,
    ValueError,
    nib.filebasedimages.ImageFileError,
    nib.spatialimages.HeaderDataError,
    np.linalg.LinAlgError,
)


def _case_number(case_id: str) -> int:
    match = _CASE.fullmatch(case_id)
    if match is None or int(match[1]) > 660:
        raise ValueError(f"Invalid RibFrac case ID: {case_id!r}")
    return int(match[1])


def official_split(case_id: str) -> str:
    number = _case_number(case_id)
    if number <= 420:
        return "train"
    return "val" if number <= 500 else "test"


def _digest(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_manifest(path: Path) -> tuple[dict[str, Any], str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path.name}: expected a JSON object")
    declared = value.pop("sha256", None)
    if declared != _digest(value):
        raise ValueError(f"{path.name}: canonical SHA-256 mismatch")
    return value, declared


def _read_labels(
    root: Path, paths: list[Path]
) -> tuple[dict[str, dict[int, int]], dict[str, list[str]], dict[str, str]]:
    rows: dict[str, dict[int, int]] = defaultdict(dict)
    errors: dict[str, list[str]] = defaultdict(list)
    digests = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        digests[relative] = hashlib.sha256(raw).hexdigest()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != ["public_id", "label_id", "label_code"]:
            raise ValueError(f"{relative}: invalid RibFrac CSV header")
        for row in reader:
            case_id = row["public_id"]
            try:
                number = _case_number(case_id) if case_id is not None else 0
            except ValueError as exc:
                raise ValueError(f"{relative}:{reader.line_num}: {exc}") from exc
            if not number:
                raise ValueError(f"{relative}:{reader.line_num}: missing public_id")
            if number not in _CSV_RANGES[path.name]:
                errors[case_id].append("csv_case_outside_release_partition")
            try:
                label_id, code = int(row["label_id"]), int(row["label_code"])
            except (TypeError, ValueError):
                errors[case_id].append("invalid_csv_label")
                continue
            if (
                None in row
                or label_id < 0
                or code not in _LABEL_CODES
                or (label_id == 0) != (code == 0)
            ):
                errors[case_id].append("invalid_csv_label")
            elif label_id in rows[case_id]:
                errors[case_id].append("duplicate_csv_instance")
            else:
                rows[case_id][label_id] = code
    return rows, errors, digests


@dataclass(frozen=True)
class _Grid:
    shape_lps: tuple[int, ...]
    affine_lps: np.ndarray
    source_orientation: str

    def matches(self, other: _Grid) -> bool:
        return self.shape_lps == other.shape_lps and bool(
            np.allclose(self.affine_lps, other.affine_lps, rtol=0, atol=_AFFINE_ATOL_MM)
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "shape_lps": list(self.shape_lps),
            "affine_lps_mm": self.affine_lps.tolist(),
            "source_orientation": self.source_orientation,
            "spacing_lps_mm": np.linalg.norm(self.affine_lps[:3, :3], axis=0).tolist(),
        }


def _read_grid(path: Path) -> tuple[nib.Nifti1Image, _Grid]:
    image = nib.load(path, mmap="r", keep_file_open=True)
    return image, _grid_from_image(image)


def _grid_from_image(image: nib.Nifti1Image) -> _Grid:
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise TypeError("Expected a NIfTI image")
    if len(image.shape) != 3 or min(image.shape) < 1:
        raise ValueError("Expected a non-empty 3D NIfTI volume")
    qform, sform = image.get_qform(coded=True), image.get_sform(coded=True)
    if qform[0] is None and sform[0] is None:
        raise ValueError("Missing qform and sform")
    if (
        qform[0] is not None
        and sform[0] is not None
        and not np.allclose(qform[0], sform[0], rtol=0, atol=_AFFINE_ATOL_MM)
    ):
        raise ValueError("Conflicting qform and sform")
    affine = image.affine
    if affine is None or not np.isfinite(affine).all():
        raise ValueError("Missing or non-finite affine")
    if np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError("Singular affine")
    if image.header.get_xyzt_units()[0] not in {"mm", "unknown"}:
        raise ValueError("Expected millimeter NIfTI spatial units")

    source = nib.orientations.io_orientation(affine)
    target = nib.orientations.axcodes2ornt(("L", "P", "S"))
    transform = nib.orientations.ornt_transform(source, target)
    inverse = nib.orientations.inv_ornt_aff(transform, image.shape)
    shape_lps = tuple(int(image.shape[i]) for i in np.argsort(transform[:, 0]))
    return _Grid(
        shape_lps,
        _LPS_WORLD @ affine @ inverse,
        "".join(nib.orientations.ornt2axcodes(source)),
    )


def _label_ids(image: nib.Nifti1Image) -> set[int]:
    mask = np.asanyarray(image.dataobj)
    if mask.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric mask labels")
    ids = set()
    # Load the gzip member once and sort only foreground values in bounded blocks.
    for start in range(0, mask.shape[2], 16):
        block = mask[:, :, start : start + 16]
        for value in np.unique(block[block != 0]):
            if not np.isfinite(value) or value < 0 or value != int(value):
                raise ValueError("Non-finite, negative or fractional mask label")
            ids.add(int(value))
    return ids


def _s1_manifest_data(
    split_path: Path,
    drr_path: Path,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], dict[str, str]]:
    hashes = {}
    s1 = {}
    views: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if split_path.is_file():
        split, split_sha = _read_manifest(split_path)
        from ribmapx.drr.dataset import _LOCKED_V1_EQUIVALENT_SPLIT_SHAS

        if split_sha not in _LOCKED_V1_EQUIVALENT_SPLIT_SHAS:
            raise ValueError("Unrecognized frozen S1 partition digest")
        s1 = dict(split["case_to_split"])
        for case_id, partition in s1.items():
            _case_number(case_id)
            if partition not in {"train", "val"}:
                raise ValueError("Invalid frozen S1 partition")
        for case_id in split["excluded"]:
            _case_number(case_id)
            if case_id in s1:
                raise ValueError(f"Duplicate frozen S1 assignment for {case_id}")
            s1[case_id] = "excluded"
        for partition in ("train", "val"):
            expected = sorted(case for case, value in s1.items() if value == partition)
            if sorted(split["partitions"][partition]) != expected:
                raise ValueError("Inconsistent frozen S1 partitions")
        hashes["s1_split_sha256"] = split_sha
    if not drr_path.is_file():
        return s1, views, hashes

    drr, drr_sha = _read_manifest(drr_path)
    if not s1 or drr.get("ct_split_sha256") not in _LOCKED_V1_EQUIVALENT_SPLIT_SHAS:
        raise ValueError("DRR manifest requires its matching frozen S1 split")
    seen = set()
    for sample in drr["samples"]:
        case_id, view_id = sample["ct_id"], sample["view_id"]
        internal_id = f"RIBSEG-{_case_number(case_id):04d}"
        sample_id = sample["sample_id"]
        if (
            not isinstance(view_id, str)
            or re.fullmatch(r"[a-z][a-z0-9_]*", view_id) is None
            or sample_id != f"{internal_id}_{view_id}"
            or sample["internal_id"] != internal_id
            or sample_id in seen
            or sample["qa_status"] not in {"valid", "excluded"}
            or sample["split"] not in {"train", "val"}
            or s1.get(case_id) != sample["split"]
        ):
            raise ValueError(f"Inconsistent or duplicate DRR record for {case_id}")
        seen.add(sample_id)
        views[case_id].append(
            {
                "sample_id": sample_id,
                "view_id": view_id,
                "qa_status": sample["qa_status"],
            }
        )
    hashes["drr_manifest_sha256"] = drr_sha
    return s1, views, hashes


_IMAGE_ERRORS = frozenset({"missing_image", "invalid_image_nifti", "duplicate_image"})


def _audit_case(
    case_id: str,
    files: dict[str, list[str]],
    labels: dict[int, int],
    csv_errors: list[str],
    root: Path,
    *,
    s1_split: str | None = None,
) -> dict[str, Any]:
    split = official_split(case_id)
    errors = list(csv_errors)
    anatomy_errors = []
    if s1_split == "excluded":
        anatomy_errors.append("s1_ribseg_excluded")
    geometry = {}
    paths = {}
    grids = {}
    instances = []
    mask_only_ids = []
    csv_only_ids = []
    for role in ("image", "label", "rib-seg"):
        candidates = files.get(role, [])
        role_errors = anatomy_errors if role == "rib-seg" else errors
        if role == "label" and split == "test":
            if candidates or labels or csv_errors:
                errors.append("unexpected_test_annotation")
            continue
        if len(candidates) > 1:
            role_errors.append(f"duplicate_{role}")
        elif not candidates:
            if role != "rib-seg":
                role_errors.append(f"missing_{role}")
        else:
            paths[role] = candidates[0]
            try:
                image, grid = _read_grid(root / candidates[0])
                grids[role] = grid
                geometry[role] = grid.metadata()
                if role == "label":
                    mask_ids = _label_ids(image)
                    label_ids = labels.keys() - {0}
                    if mask_ids != label_ids:
                        errors.append("mask_csv_instance_mismatch")
                        mask_only_ids = sorted(mask_ids - label_ids)
                        csv_only_ids = sorted(label_ids - mask_ids)
                    instances = [
                        {"label_id": label_id, "label_code": labels[label_id]}
                        for label_id in sorted(mask_ids & label_ids)
                    ]
            except _NIFTI_ERRORS:
                role_errors.append(f"invalid_{role}_nifti")

    if split != "test" and labels.get(0) != 0:
        errors.append("missing_csv_background")
    for role, role_errors in (("label", errors), ("rib-seg", anatomy_errors)):
        if (
            "image" in grids
            and role in grids
            and not grids["image"].matches(grids[role])
        ):
            role_errors.append(f"{role}_grid_mismatch")

    label_rib_grid_match = None
    if "label" in grids and "rib-seg" in grids:
        label_rib_grid_match = grids["label"].matches(grids["rib-seg"])
        if not label_rib_grid_match and "rib-seg_grid_mismatch" not in anatomy_errors:
            anatomy_errors.append("label_rib_grid_mismatch")
    annotation_errors = [err for err in errors if err not in _IMAGE_ERRORS]
    annotation_status = "unlabeled"
    if not annotation_errors and split != "test":
        annotation_status = "positive" if instances else "negative"
    elif labels or csv_errors or files.get("label"):
        annotation_status = "invalid"
    anatomy_status = "unavailable"
    if anatomy_errors:
        anatomy_status = "excluded"
    elif "image" in grids and "rib-seg" in grids:
        anatomy_status = "valid"
    return {
        "case_id": case_id,
        "official_split": split,
        "paths": paths,
        "geometry": geometry,
        "label_rib_grid_match": label_rib_grid_match,
        "annotation_status": annotation_status,
        "instances": instances,
        "mask_only_label_ids": mask_only_ids,
        "csv_only_label_ids": csv_only_ids,
        "qa_status": "excluded" if errors else "valid",
        "qa_reasons": sorted(set(errors)),
        "ribseg_qa_status": anatomy_status,
        "ribseg_qa_reasons": sorted(set(anatomy_errors)),
    }


def audit_ct(
    root: Path,
    *,
    s1_split_path: Path | None = None,
    drr_manifest_path: Path | None = None,
    train_val_only: bool = False,
) -> dict[str, Any]:
    """Audit extracted official CTs and labels recursively below a local directory.

    Inputs use RibFrac{n}-image/label.nii[.gz] and the three official release CSV
    filenames. Extracted RibSeg masks use RibFrac{n}-rib-seg.nii[.gz]. Optional
    S1 manifests default to paths directly below root. A DRR manifest requires
    its matching ribseg_ct_v1.json. Train/validation-only mode skips test volumes.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    volumes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    csv_paths = []
    for path in sorted(root.rglob("*")):
        match = _VOLUME.fullmatch(path.name)
        if match and path.is_file():
            case_id, role = match.groups()
            _case_number(case_id)
            volumes[case_id][role].append(path.relative_to(root).as_posix())
        elif path.name in _CSV_RANGES and path.is_file():
            csv_paths.append(path)

    labels, csv_errors, csv_hashes = _read_labels(root, csv_paths)
    s1, views, hashes = _s1_manifest_data(
        s1_split_path or root / "ribseg_ct_v1.json",
        drr_manifest_path or root / "drr_manifest.json",
    )
    partitions: dict[str, list[str]] = {partition: [] for partition in _PARTITIONS}
    cases = []
    exclusions = []
    case_ids = volumes.keys() | labels.keys() | csv_errors.keys() | views.keys()
    for case_id in sorted(case_ids, key=_case_number):
        if train_val_only and official_split(case_id) == "test":
            continue
        case = _audit_case(
            case_id,
            volumes[case_id],
            labels[case_id],
            csv_errors[case_id],
            root,
            s1_split=s1.get(case_id),
        )
        case["s1_split"] = s1.get(case_id)
        case["drr_views"] = sorted(views[case_id], key=lambda view: view["view_id"])
        cases.append(case)
        if case["qa_status"] == "valid":
            partitions[case["official_split"]].append(case_id)
        if case["qa_reasons"] or case["ribseg_qa_reasons"]:
            exclusions.append(
                {
                    "case_id": case_id,
                    "reasons": case["qa_reasons"],
                    "ribseg_reasons": case["ribseg_qa_reasons"],
                }
            )

    split = {
        "policy": "ribfrac_official",
        "qa_scope": "CT and anatomy headers only, fracture mask voxels checked",
        "grouping": "public_id",
        "partitions": partitions,
    }
    split["sha256"] = _digest(split)
    return {
        "version": 1,
        "cases": cases,
        "split": split,
        "qa_exclusions": exclusions,
        "source_sha256": {"label_csv": csv_hashes, **hashes},
    }
