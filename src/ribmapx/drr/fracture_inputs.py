"""Load FRAC-01-approved instance and anatomy volumes on the original S1 CT grid."""

from __future__ import annotations

import gzip
import hashlib
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import nibabel as nib
import numpy as np
from PIL import Image

from ribmapx.drr.dataset import _safe_relpath
from ribmapx.drr.ribseg_data import RAS_TO_LPS_MATRIX, TARGET_ORIENTATION

if TYPE_CHECKING:
    from ribmapx.drr.renderer import DRRCameraConfig


def _verify_bytes(stream: BinaryIO, expected: str, path: Path) -> None:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    stream.seek(0)


@contextmanager
def _verified_nifti(path: Path, sha256: str) -> Iterator[nib.Nifti1Image]:
    # Hash the actual source bytes (including gzip wrappers), then read through
    # the same descriptor. CT intensities are not needed to check registration.
    with path.open("rb") as raw:
        _verify_bytes(raw, sha256, path)
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) if compressed else nullcontext(raw) as stream:
            holder = nib.FileHolder(fileobj=stream)
            image = nib.Nifti1Image.from_file_map({"image": holder}, mmap=False)
            if len(image.shape) != 3 or min(image.shape) <= 0:
                raise ValueError(f"Expected a non-empty 3D NIfTI: {path}")
            if not (image.header["sform_code"] or image.header["qform_code"]):
                raise ValueError(f"Missing NIfTI orientation metadata: {path}")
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
    if not np.allclose(directions, np.eye(3), rtol=0, atol=1e-6):
        raise ValueError(
            "Oblique or sheared NIfTI grid is unsupported by S1's spacing-only rays"
        )
    return shape, lps, transform


def _load_labels(
    path: Path,
    sha256: str,
    ct_shape: tuple[int, ...],
    ct_affine: np.ndarray,
    instance_ids: set[int] | None,
) -> np.ndarray:
    with _verified_nifti(path, sha256) as image:
        shape, affine, transform = _lps_grid(image)
        # Bound the displacement over the *whole grid*, including its origin;
        # a small per-voxel spacing error can accumulate at the far edge.
        delta = np.abs(affine - ct_affine)
        max_displacement = delta[:3, :3] @ (np.asarray(shape) - 1) + delta[:3, 3]
        if shape != ct_shape or np.any(delta > 1e-3) or np.any(max_displacement > 1e-3):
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
    path = (root / _safe_relpath(record["image_relpath"])).resolve()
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

    FRAC-01 paths are absolute or relative to ``base``. All three source byte
    hashes are mandatory; CT and RibSeg must also match the S1 sample. Only
    lossless flips/permutations are allowed. No resampling, intensity rendering,
    label remapping or connected-component relabeling takes place here.
    """
    if row["status"] != "verified" or row["ct_id"] != record["ct_id"]:
        raise ValueError("Expected a verified FRAC-01 row for this S1 CT")
    if (
        row["ct_sha256"] != record["ct_sha256"]
        or row["ribseg_sha256"] != record["seg_sha256"]
    ):
        raise ValueError("Approved CT/RibSeg SHA-256 does not match S1 source links")
    approved = row["instance_ids"]
    if not isinstance(approved, list) or any(
        type(v) is not int or not 0 < v <= np.iinfo(np.uint64).max for v in approved
    ):
        raise ValueError(
            "Approved instance_ids must be a list of positive integer labels"
        )
    ids = set(approved)
    if len(ids) != len(approved):
        raise ValueError("Duplicate approved fracture instance IDs")
    path = _verified_image(record, camera, drr_root)
    with _verified_nifti(base / row["ct_path"], row["ct_sha256"]) as ct:
        shape, affine, _ = _lps_grid(ct)
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    ribs = _load_labels(
        base / row["ribseg_path"], row["ribseg_sha256"], shape, affine, None
    )
    instances = _load_labels(
        base / row["fracture_path"], row["fracture_sha256"], shape, affine, ids
    )
    return instances, ribs, spacing, path
