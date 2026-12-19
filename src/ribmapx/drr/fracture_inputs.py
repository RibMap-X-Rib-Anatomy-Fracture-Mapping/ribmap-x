"""Load FRAC-01-approved instance and anatomy volumes on the original S1 CT grid."""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import nibabel as nib
import numpy as np
from PIL import Image

from ribmapx.drr.dataset import safe_relpath
from ribmapx.drr.ribseg_data import (
    MAX_COMPRESSED_NIFTI_BYTES,
    RAS_TO_LPS_MATRIX,
    TARGET_ORIENTATION,
    QAConfig,
    compute_affine_obliquity_deg,
)
from ribmapx.preprocessing.fracture_data import official_split

if TYPE_CHECKING:
    from ribmapx.drr.renderer import DRRCameraConfig


_S1_QA = QAConfig()
_LOG = logging.getLogger(__name__)


@contextmanager
def open_volume(path: Path, member: str | None = None) -> Iterator[BinaryIO]:
    """Open exactly one NIfTI byte stream (including any inner gzip wrapper).

    Unlike a case-ID index, an exact member path distinguishes CT, RibSeg and
    fracture volumes even when they share an archive and the same case ID.
    Nothing is extracted to disk or loaded into a whole-member bytes object.
    """
    if member is None:
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > MAX_COMPRESSED_NIFTI_BYTES:
                raise ValueError(f"NIfTI exceeds S1 source byte limit: {path}")
            yield stream
        return
    if not isinstance(member, str) or not member or safe_relpath(member) != member:
        raise ValueError(f"Expected an exact, safe ZIP member path: {member!r}")
    with zipfile.ZipFile(path) as archive:
        # Resolve the same canonical name as intake, but open the actual ZipInfo:
        # an archive may spell the member with a leading ./ or Windows separators.
        matches = [
            info
            for info in archive.infolist()
            if not info.is_dir() and safe_relpath(info.filename) == member
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous ZIP member: {path}!{member}")
        if matches[0].file_size > MAX_COMPRESSED_NIFTI_BYTES:
            raise ValueError(f"NIfTI exceeds S1 source byte limit: {path}!{member}")
        with archive.open(matches[0]) as stream:
            yield stream


def validate_annotations(row: Mapping[str, Any]) -> set[int]:
    """Validate the complete FRAC-01 foreground-ID/type map and signed case status."""
    approved = row.get("instance_ids")
    if not isinstance(approved, list) or any(
        type(v) is not int or not 0 < v <= np.iinfo(np.uint64).max for v in approved
    ):
        raise ValueError("instance_ids must be a list of positive integer labels")
    ids = set(approved)
    if len(ids) != len(approved):
        raise ValueError("Duplicate approved fracture instance IDs")
    codes = row.get("instance_label_codes")
    if (
        not isinstance(codes, dict)
        or codes.keys() != {str(i) for i in ids}
        or any(type(v) is not int or v not in {-1, 1, 2, 3, 4} for v in codes.values())
    ):
        raise ValueError("instance_label_codes must specify a FRAC-01 code per ID")
    if row.get("annotation_status") != ("positive" if ids else "negative"):
        raise ValueError("annotation_status contradicts approved fracture instance IDs")
    return ids


def _verify_bytes(stream: BinaryIO, expected: str, path: Path) -> None:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    stream.seek(0)


@contextmanager
def _verified_nifti(
    path: Path, sha256: str, member: str | None
) -> Iterator[nib.Nifti1Image]:
    # Hash the actual source bytes (including gzip wrappers), then read through
    # the same descriptor. CT intensities are not needed to check registration.
    with open_volume(path, member) as raw:
        _verify_bytes(raw, sha256, path)
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) if compressed else nullcontext(raw) as stream:
            holder = nib.FileHolder(fileobj=stream)
            image = nib.Nifti1Image.from_file_map({"image": holder}, mmap=False)
            if len(image.shape) != 3 or min(image.shape) <= 0:
                raise ValueError(f"Expected a non-empty 3D NIfTI: {path}")
            qform, _ = image.get_qform(coded=True)
            sform, _ = image.get_sform(coded=True)
            if sform is None and qform is None:
                raise ValueError(f"Missing NIfTI orientation metadata: {path}")
            if (
                qform is not None
                and sform is not None
                and not np.allclose(qform, sform, rtol=0, atol=_S1_QA.affine_atol)
            ):
                raise ValueError(f"Conflicting qform and sform: {path}")
            # S1 interprets affine lengths as mm, even when units are unspecified.
            if image.header.get_xyzt_units()[0] not in {"mm", "unknown"}:
                raise ValueError(
                    f"Non-mm spatial units are incompatible with S1: {path}"
                )
            yield image


def _lps_grid(image: nib.Nifti1Image) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    """S1's lossless reorient_to_lps transform, derived from the header alone."""
    affine = image.affine
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError("Non-finite or singular NIfTI affine")
    transform = nib.orientations.ornt_transform(
        nib.io_orientation(affine), nib.orientations.axcodes2ornt(TARGET_ORIENTATION)
    )
    shape = tuple(image.shape[i] for i in np.argsort(transform[:, 0]))
    lps = (
        RAS_TO_LPS_MATRIX
        @ affine
        @ nib.orientations.inv_ornt_aff(transform, image.shape)
    )
    linear = lps[:3, :3]
    directions = linear / np.linalg.norm(linear, axis=0)
    # A rigid tilt (within S1 QA) is not shear. Dot products isolate
    # non-orthogonality while tolerating float32 scanner header roundoff.
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("Sheared NIfTI grid is unsupported by S1's spacing-only rays")
    obliquity = compute_affine_obliquity_deg(affine)
    if obliquity > _S1_QA.max_obliquity_deg:
        raise ValueError(f"NIfTI obliquity {obliquity:g}° exceeds S1 QA tolerance")
    if obliquity > 1e-4:
        _LOG.warning(
            "Preserving %.5f° obliquity with S1's spacing-only rays", obliquity
        )
    return shape, lps, transform


def _load_labels(
    path: Path,
    sha256: str,
    ct_shape: tuple[int, ...],
    ct_affine: np.ndarray,
    instance_ids: set[int] | None,
    member: str | None,
) -> np.ndarray:
    with _verified_nifti(path, sha256, member) as image:
        shape, affine, transform = _lps_grid(image)
        # For affine maps the displacement norm is convex, so the worst
        # physical mismatch over the entire lattice occurs at a corner.
        corners = list(product(*((0, n - 1) for n in shape)))
        delta = affine - ct_affine
        displacement_mm = np.linalg.norm(
            nib.affines.apply_affine(delta, corners), axis=1
        )
        if (
            shape != ct_shape
            or np.max(np.abs(delta)) > _S1_QA.affine_atol
            or np.max(displacement_mm) > _S1_QA.affine_atol
        ):
            raise ValueError(f"Shape or affine differs from the S1 CT grid: {path}")
        values = np.asarray(image.dataobj)  # respect NIfTI slope/intercept
        if values.dtype.kind not in "iuf":
            raise ValueError(f"Invalid label dtype {values.dtype}: {path}")
        maximum = 24 if instance_ids is None else max(instance_ids, default=0)
        flat = np.ravel(values, order="K")
        present: set[int] = set()
        # Bound temporary arrays on clinical-size volumes; no per-instance masks.
        chunk_size = 1 << 20
        for start in range(0, flat.size, chunk_size):
            chunk = flat[start : start + chunk_size]
            if chunk.dtype.kind == "f" and (
                not np.isfinite(chunk).all()
                or not np.array_equal(chunk, np.rint(chunk))
            ):
                raise ValueError(f"Labels must be finite integers: {path}")
            if int(chunk.min()) < 0 or int(chunk.max()) > maximum:
                raise ValueError(f"Label outside approved range [0, {maximum}]: {path}")
            if instance_ids is not None:
                present.update(int(v) for v in np.unique(chunk))
        if instance_ids is not None and present - {0} != instance_ids:
            raise ValueError(
                f"Fracture instance IDs differ from the approved instance_ids: {path}"
            )
        # apply_orientation is a view (permutations/flips only); materialize just
        # the final array in the compact integer dtype, without rounding labels.
        lps = nib.orientations.apply_orientation(values, transform)
        return np.ascontiguousarray(lps, dtype=np.min_scalar_type(maximum))


def _verified_image(
    record: Mapping[str, Any], camera: DRRCameraConfig, root: Path
) -> Path:
    root = root.resolve()
    path = (root / safe_relpath(record["image_relpath"])).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"S1 image escapes dataset root: {path}")
    with path.open("rb") as stream:
        if (
            "image_size_bytes" in record
            and record["image_size_bytes"] != os.fstat(stream.fileno()).st_size
        ):
            raise ValueError(f"S1 image byte count differs from manifest: {path}")
        _verify_bytes(stream, record["image_sha256"], path)
        # Check the on-disk PNG IHDR: Pillow's mode for grayscale uint16 PNGs
        # differs across versions. A grayscale-looking RGB or 8-bit PNG is not S1.
        header = stream.read(26)
        if (
            header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[12:16] != b"IHDR"
            or header[24:26] != b"\x10\x00"
        ):
            raise ValueError(f"S1 image must be a 16-bit grayscale PNG: {path}")
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as image:
            hw = (image.height, image.width)
            if list(hw) != record["shape_hw"] or hw != (
                camera.output_height,
                camera.output_width,
            ):
                raise ValueError(
                    f"S1 image dimensions disagree with record or camera: {path}"
                )
            if image.n_frames != 1:
                raise ValueError(f"Expected a single S1 image: {path}")
            image.verify()  # PNG chunk structure and CRCs
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as image:
            image.load()  # require decodable pixel data, not just a valid container
    return path


def load_case(
    row: Mapping[str, Any],
    record: Mapping[str, Any],
    camera: DRRCameraConfig,
    base: Path,
    drr_root: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], Path]:
    """Return (instances, raw RibSeg 0..24, CT spacing in LPS mm, existing S1 PNG).

    FRAC-01 paths are absolute or relative to ``base``. Optional ``*_member``
    fields name exact NIfTI members of local ZIPs. All three NIfTI byte hashes
    are mandatory; CT and RibSeg must also match the S1 sample. Only
    lossless flips/permutations are allowed. No resampling, intensity rendering,
    label remapping or connected-component relabeling takes place here.
    """
    if (
        row["status"] != "verified"
        or row["ct_id"] != record["ct_id"]
        or row["official_split"] not in {"train", "val"}
        or row["official_split"] != official_split(row["ct_id"])
        or row["split"] not in {"train", "val"}
        or row["split"] != record["split"]
        or record["qa_status"] != "valid"
        or record["view_id"] != "pa_00"
    ):
        raise ValueError("Expected a verified, released FRAC-01 row for this S1 PA")
    if (
        row["ct_sha256"] != record["ct_sha256"]
        or row["ribseg_sha256"] != record["seg_sha256"]
    ):
        raise ValueError("Approved CT/RibSeg SHA-256 does not match S1 source links")
    ids = validate_annotations(row)
    path = _verified_image(record, camera, drr_root)
    with _verified_nifti(
        base / row["ct_path"], row["ct_sha256"], row.get("ct_member")
    ) as ct:
        shape, affine, _ = _lps_grid(ct)
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    ribs = _load_labels(
        base / row["ribseg_path"],
        row["ribseg_sha256"],
        shape,
        affine,
        None,
        row.get("ribseg_member"),
    )
    instances = _load_labels(
        base / row["fracture_path"],
        row["fracture_sha256"],
        shape,
        affine,
        ids,
        row.get("fracture_member"),
    )
    return instances, ribs, spacing, path
