"""RibSeg v2 + RibFrac CT loader, LPS standardizer, 24->20 label mapper, and split manager.

Conforms to RibMap-X Experiment Protocol v1.1 (docs/RibMap-X_experiment_protocol.md):
- Standardizes every 3D CT and rib mask volume to canonical LPS (Left, Posterior, Superior)
  using the NIfTI affine before handing volumes to Task 2 (PA-like DRR renderer).
- Uses the empirically verified RibSeg v2 author label encoding (HINTLab/RibSeg ribsegv2,
  IEEE TMI 2023, verified directly against NIfTI RAS+ affines and heart/liver CT landmarks):
    * 0      -> background
    * 1..12  -> Patient LEFT  ribs L1..L12 (superior -> inferior)
    * 13..24 -> Patient RIGHT ribs R1..R12 (superior -> inferior)
  Mapped to RibMap-X's locked 20-channel order LABELS = (R1..R10, L1..L10):
    * Channel  0..9  (R1..R10) <- raw IDs 13..22  (1-based label_map_lps values 1..10)
    * Channel 10..19 (L1..L10) <- raw IDs  1..10  (1-based label_map_lps values 11..20)
    * Floating ribs 11 (L11), 12 (L12), 23 (R11), 24 (R12) are excluded/ignored,
      never treated as negative ground truth for R1..R10 / L1..L10.
- Supports local directories, local ZIP archives (without extracting ~78 GB), and
  on-demand HTTP Range / Hugging Face streaming sources.
- Splits 80% train / 20% validation at the CT/case (or patient group) level with locked
  seed 42 BEFORE rendering, preventing multi-view DRR leakage across partitions.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import http.client
import io
import itertools
import json
import logging
import math
import os
import random
import re
import socket
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

from ribmapx.preprocessing.vindr import LABELS

# Canonical RibMap-X 20-channel label order: ('R1', ..., 'R10', 'L1', ..., 'L10')
LABEL_TO_CHANNEL: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}

# Empirically verified RibSeg v2 integer label encoding (HINTLab/RibSeg ribsegv2):
#   1..12  -> Patient LEFT  (L1..L12, superior to inferior, RAS_x < 0 / LPS_x > 0)
#   13..24 -> Patient RIGHT (R1..R12, superior to inferior, RAS_x > 0 / LPS_x < 0)
RIBSEG_V2_RAW_LABELS: dict[int, str] = {
    **{i: f"L{i}" for i in range(1, 13)},
    **{i + 12: f"R{i}" for i in range(1, 13)},
}

# Raw RibSeg v2 integer ID -> 0-based RibMap-X target channel (0..9 = R1..R10, 10..19 = L1..L10)
RIBSEG_V2_TO_TARGET_CHANNEL: dict[int, int] = {
    **{12 + i: i - 1 for i in range(1, 11)},  # 13..22 -> 0..9  (R1..R10)
    **{i: 10 + (i - 1) for i in range(1, 11)},  # 1..10  -> 10..19 (L1..L10)
}

# Raw RibSeg v2 integer ID -> 1-based compact label_map_lps value (0 = bg/ignored, 1..20 = target)
RIBSEG_V2_TO_TARGET_INDEX: dict[int, int] = {
    raw_id: ch + 1 for raw_id, ch in RIBSEG_V2_TO_TARGET_CHANNEL.items()
}

RIBSEG_V2_EXCLUDED_FLOATING_IDS: dict[int, str] = {
    11: "L11",
    12: "L12",
    23: "R11",
    24: "R12",
}

RIBSEG_V2_VALID_RAW_IDS: frozenset[int] = frozenset(range(25))

TARGET_ORIENTATION: tuple[str, str, str] = ("L", "P", "S")
RAS_TO_LPS_MATRIX: np.ndarray = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float64)

MAX_COMPRESSED_NIFTI_BYTES: int = 512 * 1024 * 1024  # 512 MiB safety cap per NIfTI
GZIP_MAGIC: bytes = b"\x1f\x8b"
DEFAULT_HTTP_USER_AGENT: str = "ribmapx-ribseg-loader/1.0"

# Official RibSeg v2 & RibFrac primary endpoints (CC BY-NC 4.0)
RIBSEG_V2_GDRIVE_FILE_ID: str = "1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm"
RIBSEG_V2_GDRIVE_URL: str = (
    "https://drive.usercontent.google.com/download"
    f"?id={RIBSEG_V2_GDRIVE_FILE_ID}&export=download&confirm=t"
)
RIBSEG_V2_SHEET_CSV_URL: str = (
    "https://docs.google.com/spreadsheets/d/"
    "1lz9liWPy8yHybKCdO3BCA9K76QH8a54XduiZS_9fK70/export?format=csv"
)
RIBFRAC_HF_REPO: str = "MedOtter/RibFrac2020"

RIBFRAC_ZENODO_RECORDS: tuple[dict[str, Any], ...] = (
    {
        "record_id": 3893508,
        "subset": "train_part1",
        "filename": "ribfrac-train-images-1.zip",
        "url": "https://zenodo.org/api/records/3893508/files/ribfrac-train-images-1.zip/content",
        "md5": "d800cc5eb5c32294470b49a76b5116c0",
        "expected_cases": 300,
        "case_range": (1, 300),
        "license": "CC-BY-NC-4.0",
    },
    {
        "record_id": 3893498,
        "subset": "train_part2",
        "filename": "ribfrac-train-images-2.zip",
        "url": "https://zenodo.org/api/records/3893498/files/ribfrac-train-images-2.zip/content",
        "md5": "6bbec02c12712f4e3c457fc450a0b02f",
        "expected_cases": 120,
        "case_range": (301, 420),
        "license": "CC-BY-NC-4.0",
    },
    {
        "record_id": 3893496,
        "subset": "val",
        "filename": "ribfrac-val-images.zip",
        "url": "https://zenodo.org/api/records/3893496/files/ribfrac-val-images.zip/content",
        "md5": "63b82f0ef44e3cdcd4c4d24cba56f0d7",
        "expected_cases": 80,
        "case_range": (421, 500),
        "license": "CC-BY-NC-4.0",
    },
    {
        "record_id": 3993380,
        "subset": "test",
        "filename": "ribfrac-test-images.zip",
        "url": "https://zenodo.org/api/records/3993380/files/ribfrac-test-images.zip/content",
        "md5": "40e3c8e3090e71410f3f4e0112a099a8",
        "expected_cases": 160,
        "case_range": (501, 660),
        "license": "CC-BY-NC-4.0",
    },
)

# Official RibSeg v2 description sheet errata (HINTLab/RibSeg, sheet 1lz9liWPy8yHybKCdO3BCA9K76QH8a54XduiZS_9fK70)
AUTHOR_MISSING_LABELING_IDS: frozenset[str] = frozenset(
    {"RibFrac452", "RibFrac485", "RibFrac490"}
)
AUTHOR_WRONG_LABEL_IDS: frozenset[str] = frozenset(
    {"RibFrac462", "RibFrac471", "RibFrac487"}
)
AUTHOR_MAJORITY_MISSING_IDS: frozenset[str] = frozenset(
    {
        "RibFrac446",
        "RibFrac448",
        "RibFrac461",
        "RibFrac474",
        "RibFrac540",
        "RibFrac652",
    }
)


def _build_default_author_unqualified() -> dict[str, list[str]]:
    reasons: dict[str, list[str]] = {}
    for cid in sorted(AUTHOR_MISSING_LABELING_IDS):
        reasons.setdefault(cid, []).append("author_missing_labeling")
    for cid in sorted(AUTHOR_WRONG_LABEL_IDS):
        reasons.setdefault(cid, []).append("author_label_wrong")
    for cid in sorted(AUTHOR_MAJORITY_MISSING_IDS):
        reasons.setdefault(cid, []).append("author_missing_majority_ribs")
    return reasons


AUTHOR_UNQUALIFIED_REASONS: dict[str, list[str]] = _build_default_author_unqualified()

_RIBFRAC_ID_RE = re.compile(r"(?i)ribfrac[_-]?0*(\d+)")
_KNOWN_SUFFIXES = (
    "-rib-seg.nii.gz",
    "_rib_seg.nii.gz",
    "-rib-seg.nii",
    "-image.nii.gz",
    "_image.nii.gz",
    "-image.nii",
    "-label.nii.gz",
    "_label.nii.gz",
    "-label.nii",
    "-seg.nii.gz",
    "_seg.nii.gz",
    "-seg.nii",
    ".nii.gz",
    ".nii",
    ".npz",
)


def _safe_member_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or ":" in normalized:
        raise ValueError(f"Unsafe archive/dataset path: {name!r}")
    return path.as_posix()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_case_id(name: str) -> str:
    """Extract canonical case ID from a NIfTI or NPZ filename/path.

    Normalizes RibFrac identifiers (e.g. ``RibFrac001-image.nii.gz``,
    ``RibFrac_1-rib-seg.nii.gz``) to ``RibFrac1``. Non-RibFrac filenames retain
    their stripped stem for synthetic tests and custom CT cohorts.
    """
    basename = PurePosixPath(name.replace("\\", "/")).name
    match = _RIBFRAC_ID_RE.search(basename)
    if match:
        return f"RibFrac{int(match.group(1))}"
    lower = basename.lower()
    for suffix in _KNOWN_SUFFIXES:
        if lower.endswith(suffix):
            stem = basename[: -len(suffix)]
            if stem:
                return stem
    stem = PurePosixPath(basename).stem
    if not stem:
        raise ValueError(f"Unable to extract case ID from {name!r}")
    return stem


def internal_ct_id(case_id: str) -> str:
    """Generate zero-padded internal CT ID for stable sorting and manifest indexing."""
    match = _RIBFRAC_ID_RE.fullmatch(case_id)
    if match:
        return f"RIBSEG-{int(match.group(1)):04d}"
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", case_id).strip("_")
    return f"CT-{sanitized}"


_AUTHOR_MISSING_START_RE = re.compile(
    r"missing\s+(?:majority|floating)\s+ribs\s*-\s*(\d+)"
)


def parse_author_errata_csv(csv_text: str) -> dict[str, dict[str, Any]]:
    """Parse the official RibSeg v2 author description spreadsheet CSV."""
    if not csv_text.strip():
        return {}
    reader = csv.reader(io.StringIO(csv_text))
    rows = list(reader)
    if not rows:
        return {}
    header_first = rows[0][0].lstrip("\ufeff").strip().lower() if rows[0] else ""
    if header_first != "data_id":
        raise ValueError(
            "Invalid RibSeg v2 author errata CSV: expected 'data_id' header column "
            "(file may be an HTML error page or malformed export)"
        )
    errata: dict[str, dict[str, Any]] = {}
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        case_id = extract_case_id(row[0].strip())
        incomplete = len(row) > 1 and row[1].strip() == "1"
        missing_cl = len(row) > 2 and row[2].strip() == "1"
        missing_labeling = len(row) > 3 and row[3].strip() == "1"
        description = row[4].strip() if len(row) > 4 else ""
        note = row[5].strip() if len(row) > 5 else ""
        desc_lower = description.lower()
        note_lower = note.lower()
        reasons: list[str] = []
        if missing_labeling:
            reasons.append("author_missing_labeling")
        if "label wrong" in note_lower or "label wrong" in desc_lower:
            reasons.append("author_label_wrong")
        if "missing majority ribs" in desc_lower:
            reasons.append("author_missing_majority_ribs")
        elif "partly scanned for lung diagnosis" in desc_lower:
            start_match = _AUTHOR_MISSING_START_RE.search(desc_lower)
            if start_match and int(start_match.group(1)) <= 8:
                reasons.append("author_missing_majority_ribs")
        existing = errata.get(case_id)
        if existing is not None:
            # Merge duplicate rows (e.g. RibFrac282 appears twice in upstream sheet)
            existing["incomplete_label"] = existing["incomplete_label"] or incomplete
            existing["missing_cl"] = existing["missing_cl"] or missing_cl
            existing["missing_labeling"] = (
                existing["missing_labeling"] or missing_labeling
            )
            for r in reasons:
                if r not in existing["unqualified_reasons"]:
                    existing["unqualified_reasons"].append(r)
        else:
            errata[case_id] = {
                "case_id": case_id,
                "incomplete_label": incomplete,
                "missing_cl": missing_cl,
                "missing_labeling": missing_labeling,
                "description": description,
                "note": note,
                "unqualified_reasons": reasons,
            }
    return errata


# ---------------------------------------------------------------------------
# Volume Sources (Local directory, Local ZIP(s), Remote HTTP Range ZIP, HF)
# ---------------------------------------------------------------------------


class VolumeSource(ABC):
    """Abstract read-only source of NIfTI volumes keyed by canonical case_id."""

    @abstractmethod
    def list_case_ids(self) -> list[str]:
        """Return deterministically sorted canonical case IDs."""

    @abstractmethod
    def has_case(self, case_id: str) -> bool:
        """Return True if case_id exists in this source."""

    @abstractmethod
    def read_bytes(self, case_id: str) -> bytes:
        """Read raw (.nii or .nii.gz) bytes for case_id."""

    @abstractmethod
    def describe(self, case_id: str) -> dict[str, Any]:
        """Return provenance metadata (location, filename, size, crc32 if known)."""


def _is_nifti_name(name: str) -> bool:
    lower = name.lower()
    base = PurePosixPath(name.replace("\\", "/")).name
    if base.startswith(".") or "/__MACOSX/" in f"/{name}":
        return False
    return lower.endswith((".nii.gz", ".nii"))


class LocalNiftiSource(VolumeSource):
    """Read NIfTI files from a local directory or a local `.zip` archive."""

    def __init__(
        self,
        path: str | Path,
        *,
        suffix_filter: str | None = None,
        max_bytes: int = MAX_COMPRESSED_NIFTI_BYTES,
    ):
        self.path = Path(path).resolve()
        self.max_bytes = max_bytes
        self.zipped = self.path.is_file() and self.path.suffix.lower() == ".zip"
        self._index: dict[str, dict[str, Any]] = {}

        if self.zipped:
            with zipfile.ZipFile(self.path) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    member = _safe_member_name(info.filename)
                    if not _is_nifti_name(member):
                        continue
                    if suffix_filter and not member.lower().endswith(
                        suffix_filter.lower()
                    ):
                        continue
                    cid = extract_case_id(member)
                    if cid in self._index:
                        raise ValueError(
                            f"Duplicate case_id {cid!r} in ZIP archive {self.path}"
                        )
                    self._index[cid] = {
                        "storage": "local_zip",
                        "archive": str(self.path),
                        "member": member,
                        "filename": PurePosixPath(member).name,
                        "size_bytes": int(info.file_size),
                        "crc32": f"{info.CRC:08x}",
                    }
        elif self.path.is_dir():
            for file_path in sorted(self.path.rglob("*")):
                if not file_path.is_file():
                    continue
                rel = file_path.relative_to(self.path).as_posix()
                if not _is_nifti_name(rel):
                    continue
                if suffix_filter and not rel.lower().endswith(suffix_filter.lower()):
                    continue
                resolved = file_path.resolve()
                if not resolved.is_relative_to(self.path):
                    raise ValueError(f"Path escapes dataset root: {file_path}")
                cid = extract_case_id(rel)
                if cid in self._index:
                    raise ValueError(
                        f"Duplicate case_id {cid!r} in directory {self.path}"
                    )
                self._index[cid] = {
                    "storage": "local_dir",
                    "root": str(self.path),
                    "relative_path": rel,
                    "local_path": str(resolved),
                    "filename": file_path.name,
                    "size_bytes": int(resolved.stat().st_size),
                    "crc32": None,
                }
        else:
            raise FileNotFoundError(f"NIfTI source not found: {self.path}")

    def list_case_ids(self) -> list[str]:
        return sorted(self._index, key=internal_ct_id)

    def has_case(self, case_id: str) -> bool:
        return case_id in self._index

    def describe(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._index:
            raise KeyError(f"Case {case_id!r} not found in {self.path}")
        return dict(self._index[case_id])

    def read_nifti_header(self, case_id: str) -> dict[str, Any]:
        """Read only the 348-byte NIfTI-1 header from a local file or ZIP member without decoding voxels."""
        meta = self.describe(case_id)
        if meta["size_bytes"] > self.max_bytes:
            raise ValueError(
                f"NIfTI file for {case_id!r} exceeds size limit ({meta['size_bytes']} > {self.max_bytes})"
            )
        is_gz = meta["filename"].lower().endswith(".gz")
        if self.zipped:
            with (
                zipfile.ZipFile(self.path) as archive,
                archive.open(meta["member"], "r") as member_fp,
            ):
                if is_gz:
                    with gzip.GzipFile(fileobj=member_fp) as gz_fp:
                        hdr_bytes = gz_fp.read(348)
                else:
                    hdr_bytes = member_fp.read(348)
        else:
            target = Path(meta["local_path"])
            if not target.resolve().is_relative_to(self.path):
                raise ValueError(f"Path escapes dataset root: {target}")
            if is_gz:
                with gzip.open(target, "rb") as gz_fp:
                    hdr_bytes = gz_fp.read(348)
            else:
                with target.open("rb") as fp:
                    hdr_bytes = fp.read(348)
        if len(hdr_bytes) < 348:
            raise ValueError(
                f"Could not decode 348-byte NIfTI header for {case_id!r} (got {len(hdr_bytes)} bytes)"
            )
        return _parse_nifti1_header_dict(hdr_bytes[:348])

    def read_bytes(self, case_id: str) -> bytes:
        meta = self.describe(case_id)
        if meta["size_bytes"] > self.max_bytes:
            raise ValueError(
                f"NIfTI file for {case_id!r} exceeds size limit ({meta['size_bytes']} > {self.max_bytes})"
            )
        if self.zipped:
            with zipfile.ZipFile(self.path) as archive:
                return archive.read(meta["member"])
        target = Path(meta["local_path"])
        if not target.resolve().is_relative_to(self.path):
            raise ValueError(f"Path escapes dataset root: {target}")
        return target.read_bytes()


class CompositeNiftiSource(VolumeSource):
    """Combine multiple VolumeSources (e.g., 4 RibFrac archives) with duplicate detection."""

    def __init__(self, sources: Sequence[VolumeSource]):
        self.sources = list(sources)
        self._case_to_source: dict[str, VolumeSource] = {}
        for src in self.sources:
            for cid in src.list_case_ids():
                if cid in self._case_to_source:
                    raise ValueError(f"Duplicate case_id {cid!r} across volume sources")
                self._case_to_source[cid] = src

    def list_case_ids(self) -> list[str]:
        return sorted(self._case_to_source, key=internal_ct_id)

    def has_case(self, case_id: str) -> bool:
        return case_id in self._case_to_source

    def describe(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._case_to_source:
            raise KeyError(f"Case {case_id!r} not found in composite source")
        return self._case_to_source[case_id].describe(case_id)

    def read_nifti_header(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._case_to_source:
            raise KeyError(f"Case {case_id!r} not found in composite source")
        src = self._case_to_source[case_id]
        reader = getattr(src, "read_nifti_header", None)
        if reader is None:
            raise AttributeError(
                f"Underlying source {type(src).__name__} does not implement read_nifti_header"
            )
        return reader(case_id)

    def read_bytes(self, case_id: str) -> bytes:
        if case_id not in self._case_to_source:
            raise KeyError(f"Case {case_id!r} not found in composite source")
        return self._case_to_source[case_id].read_bytes(case_id)


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Only http/https URLs are supported, got: {url!r}")
    return url


_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_preferred_getaddrinfo(
    host: Any,
    port: Any,
    family: int = 0,
    type: int = 0,
    proto: int = 0,
    flags: int = 0,
) -> list[Any]:
    """Prefer IPv4 (AF_INET) over IPv6 (AF_INET6) to avoid broken HPC compute-node IPv6 routes."""
    res = _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    ipv4 = [r for r in res if r[0] == socket.AF_INET]
    if ipv4 and os.environ.get("RIBMAPX_FORCE_IPV4", "0") == "1":
        return ipv4
    return sorted(res, key=lambda r: 0 if r[0] == socket.AF_INET else 1)


if getattr(socket.getaddrinfo, "__name__", "") != "_ipv4_preferred_getaddrinfo":
    socket.getaddrinfo = _ipv4_preferred_getaddrinfo  # type: ignore[assignment]


def _http_fetch(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    retries: int = 5,
) -> tuple[bytes, Any, str]:
    _validate_http_url(url)
    req_headers = {"User-Agent": DEFAULT_HTTP_USER_AGENT}
    if headers:
        req_headers.update(headers)
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), resp.headers, resp.geturl()
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as e:
            last_exc = e
            if isinstance(e, urllib.error.HTTPError) and e.code in {400, 401, 403, 404}:
                raise
            if attempt + 1 < retries:
                delay = min(1.5 * (2**attempt), 20.0)
                if isinstance(e, urllib.error.HTTPError) and e.code in {429, 503}:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    if retry_after is not None:
                        try:
                            delay = max(delay, min(float(retry_after), 60.0))
                        except ValueError:
                            delay = max(delay, min(5.0 * (attempt + 1), 60.0))
                    else:
                        delay = max(delay, min(5.0 * (attempt + 1), 60.0))
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _parse_nifti1_header_dict(hdr_bytes: bytes) -> dict[str, Any]:
    """Parse a 348-byte NIfTI-1 header into geometry/orientation metadata."""
    hdr = nib.Nifti1Header.from_fileobj(io.BytesIO(hdr_bytes[:348]))
    shape = [int(d) for d in hdr.get_data_shape()[:3]]
    affine = np.asarray(hdr.get_best_affine(), dtype=np.float64)
    zooms = [round(float(z), 6) for z in hdr.get_zooms()[:3]]
    orient = "".join(str(c) for c in nib.aff2axcodes(affine))
    obliq = compute_affine_obliquity_deg(affine)
    sform_code = int(hdr["sform_code"])
    qform_code = int(hdr["qform_code"])
    return {
        "shape": shape,
        "spacing_mm": zooms,
        "orientation": orient,
        "obliquity_deg": round(obliq, 4),
        "affine_ras": [[round(float(v), 6) for v in row] for row in affine],
        "dtype": str(hdr.get_data_dtype()),
        "sform_code": sform_code,
        "qform_code": qform_code,
    }


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class _RemoteHttpRangeFile:
    """Seekable read-only file over HTTP Range requests with tail-cache for ZIP TOC."""

    def __init__(
        self,
        url: str,
        *,
        user_agent: str = DEFAULT_HTTP_USER_AGENT,
        timeout: float = 60.0,
        tail_cache_bytes: int = 256 * 1024,
    ):
        _validate_http_url(url)
        self.orig_url = url
        self.user_agent = user_agent
        self.timeout = timeout
        _, hdrs, final_url = _http_fetch(
            url,
            headers={"User-Agent": user_agent, "Range": "bytes=0-0"},
            timeout=timeout,
        )
        self.url = final_url
        content_range = hdrs.get("Content-Range", "")
        if "/" not in content_range:
            raise ValueError(
                f"Remote server does not support HTTP Range requests for {url!r}"
            )
        self.size = int(content_range.split("/")[-1])
        self.pos = 0
        # Prefetch tail chunk so ZipFile central directory reads in a single HTTP request.
        tail_len = min(self.size, tail_cache_bytes)
        self._tail_start = self.size - tail_len
        self._tail_buf, _, _ = _http_fetch(
            self.url,
            headers={
                "User-Agent": user_agent,
                "Range": f"bytes={self._tail_start}-{self.size - 1}",
            },
            timeout=timeout,
        )

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def refresh_url(self) -> str:
        """Re-resolve redirected/signed presigned URL from ``orig_url``."""
        _, _, final_url = _http_fetch(
            self.orig_url,
            headers={"User-Agent": self.user_agent, "Range": "bytes=0-0"},
            timeout=self.timeout,
        )
        self.url = final_url
        return final_url

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if size < 0 else min(self.size - 1, self.pos + size - 1)
        if self.pos >= self._tail_start:
            rel_start = self.pos - self._tail_start
            rel_end = end - self._tail_start + 1
            data = self._tail_buf[rel_start:rel_end]
            self.pos += len(data)
            return data
        try:
            data, _, _ = _http_fetch(
                self.url,
                headers={
                    "User-Agent": self.user_agent,
                    "Range": f"bytes={self.pos}-{end}",
                },
                timeout=self.timeout,
            )
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403, 410} and self.url != self.orig_url:
                self.refresh_url()
                data, _, _ = _http_fetch(
                    self.url,
                    headers={
                        "User-Agent": self.user_agent,
                        "Range": f"bytes={self.pos}-{end}",
                    },
                    timeout=self.timeout,
                )
            else:
                raise
        self.pos += len(data)
        return data


class RemoteZipNiftiSource(VolumeSource):
    """Stream individual NIfTI files from a remote HTTP `.zip` archive via Range requests.

    Avoids downloading full 8-37 GB archives locally. Optionally caches only the
    specific cases read into ``cache_dir``.
    """

    def __init__(
        self,
        url: str,
        *,
        source_label: str = "remote_zip",
        suffix_filter: str | None = None,
        cache_dir: str | Path | None = None,
        max_bytes: int = MAX_COMPRESSED_NIFTI_BYTES,
        timeout: float = 120.0,
    ):
        self.url = _validate_http_url(url)
        self.source_label = source_label
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self._lock = threading.Lock()
        self._remote_file = _RemoteHttpRangeFile(self.url, timeout=timeout)
        self._index: dict[str, dict[str, Any]] = {}
        self._zipinfos: dict[str, zipfile.ZipInfo] = {}
        with zipfile.ZipFile(self._remote_file) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                member = _safe_member_name(info.filename)
                if not _is_nifti_name(member):
                    continue
                if suffix_filter and not member.lower().endswith(suffix_filter.lower()):
                    continue
                cid = extract_case_id(member)
                if cid in self._index:
                    raise ValueError(f"Duplicate case_id {cid!r} in remote ZIP {url}")
                self._zipinfos[cid] = info
                self._index[cid] = {
                    "storage": "remote_zip",
                    "source_label": source_label,
                    "url": self.url,
                    "member": member,
                    "filename": PurePosixPath(member).name,
                    "size_bytes": int(info.file_size),
                    "crc32": f"{info.CRC:08x}",
                }

    def list_case_ids(self) -> list[str]:
        return sorted(self._index, key=internal_ct_id)

    def has_case(self, case_id: str) -> bool:
        return case_id in self._index

    def describe(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._index:
            raise KeyError(f"Case {case_id!r} not found in remote ZIP {self.url}")
        return dict(self._index[case_id])

    def read_nifti_header(self, case_id: str) -> dict[str, Any]:
        """Fetch only the 348-byte NIfTI-1 header (~2 KB HTTP Range) without downloading voxels."""
        if case_id not in self._zipinfos:
            raise KeyError(f"Case {case_id!r} not found in remote ZIP {self.url}")
        info = self._zipinfos[case_id]
        raw_name_len = len(info.filename.encode("utf-8"))
        hdr_bytes: bytes = b""
        for payload_probe in (2048, 16384):
            start = info.header_offset
            end = min(
                self._remote_file.size - 1,
                start + 30 + raw_name_len + 512 + payload_probe,
            )
            buf, _, _ = _http_fetch(
                self._remote_file.url,
                headers={
                    "User-Agent": self._remote_file.user_agent,
                    "Range": f"bytes={start}-{end}",
                },
                timeout=self.timeout,
            )
            if len(buf) < 30:
                raise ValueError(f"Truncated ZIP local header for {case_id!r}")
            sig, _, _, comp_method, _, _, _, _, _, fname_len, extra_len = (
                struct.unpack_from("<IHHHHHIIIHH", buf, 0)
            )
            if sig != 0x04034B50:
                raise ValueError(
                    f"Invalid ZIP local header signature {sig:#x} for {case_id!r}"
                )
            comp_chunk = buf[30 + fname_len + extra_len :]
            if comp_method == zipfile.ZIP_DEFLATED:
                gz_chunk = zlib.decompressobj(-zlib.MAX_WBITS).decompress(
                    comp_chunk, 8192
                )
            elif comp_method == zipfile.ZIP_STORED:
                gz_chunk = comp_chunk
            else:
                raise ValueError(f"Unsupported ZIP compression method: {comp_method}")
            if gz_chunk[:2] == GZIP_MAGIC:
                hdr_bytes = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(
                    gz_chunk, 348
                )
            else:
                hdr_bytes = gz_chunk[:348]
            if len(hdr_bytes) >= 348:
                break
        if len(hdr_bytes) < 348:
            raise ValueError(
                f"Could not decode 348-byte NIfTI header for {case_id!r} (got {len(hdr_bytes)} bytes)"
            )
        return _parse_nifti1_header_dict(hdr_bytes[:348])

    def read_bytes(self, case_id: str) -> bytes:
        meta = self.describe(case_id)
        if meta["size_bytes"] > self.max_bytes:
            raise ValueError(
                f"Remote member {case_id!r} exceeds size limit ({meta['size_bytes']} > {self.max_bytes})"
            )
        if self.cache_dir is not None:
            cached = self.cache_dir / meta["filename"]
            if cached.is_file():
                cached_bytes = cached.read_bytes()
                expected_crc = meta.get("crc32")
                if (
                    expected_crc is None
                    or f"{zlib.crc32(cached_bytes) & 0xFFFFFFFF:08x}" == expected_crc
                ):
                    return cached_bytes
        raw: bytes = b""
        for attempt in range(3):
            try:
                with self._lock, zipfile.ZipFile(self._remote_file) as archive:
                    raw = archive.read(meta["member"])
                break
            except (
                zipfile.BadZipFile,
                zlib.error,
                EOFError,
                OSError,
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
            ):
                if attempt + 1 >= 3:
                    raise
                refresh = getattr(self._remote_file, "refresh_url", None)
                if callable(refresh):
                    try:
                        refresh()
                    except (
                        OSError,
                        urllib.error.URLError,
                        http.client.HTTPException,
                        TimeoutError,
                        ValueError,
                    ) as refresh_exc:
                        logging.getLogger(__name__).warning(
                            "URL refresh failed for %s: %s", case_id, refresh_exc
                        )
                time.sleep(2.0 * (attempt + 1))
        if self.cache_dir is not None:
            _atomic_write_bytes(self.cache_dir / meta["filename"], raw)
        return raw


class RemoteHuggingFaceCTSource(VolumeSource):
    """Stream individual RibFrac CT scans (RibFrac1..500) from Hugging Face MedOtter/RibFrac2020."""

    def __init__(
        self,
        repo_id: str = RIBFRAC_HF_REPO,
        *,
        cache_dir: str | Path | None = None,
        max_bytes: int = MAX_COMPRESSED_NIFTI_BYTES,
        timeout: float = 120.0,
    ):
        self.repo_id = repo_id
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self._index: dict[str, dict[str, Any]] = {}
        for split_name in ("train.jsonl", "val.jsonl"):
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{split_name}"
            raw, _, _ = _http_fetch(url, timeout=timeout)
            for line in raw.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = extract_case_id(row["case_id"])
                rel_img = _safe_member_name(row["image"])
                self._index[cid] = {
                    "storage": "remote_hf",
                    "repo_id": repo_id,
                    "member": rel_img,
                    "filename": PurePosixPath(rel_img).name,
                    "url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_img}",
                    "hf_metadata": {
                        "shape_zyx": row.get("shape_zyx"),
                        "spacing_xyz": row.get("spacing_xyz"),
                        "origin_xyz": row.get("origin_xyz"),
                        "orientation": row.get("orientation"),
                        "image_dtype": row.get("image_dtype"),
                    },
                    "size_bytes": None,
                    "crc32": None,
                }

    def list_case_ids(self) -> list[str]:
        return sorted(self._index, key=internal_ct_id)

    def has_case(self, case_id: str) -> bool:
        return case_id in self._index

    def describe(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._index:
            raise KeyError(f"Case {case_id!r} not found in HF repo {self.repo_id}")
        return dict(self._index[case_id])

    def read_bytes(self, case_id: str) -> bytes:
        meta = self.describe(case_id)
        is_gz = meta["filename"].lower().endswith(".gz")
        if self.cache_dir is not None:
            cached = self.cache_dir / meta["filename"]
            if cached.is_file():
                cached_bytes = cached.read_bytes()
                if cached_bytes and (not is_gz or cached_bytes[:2] == GZIP_MAGIC):
                    return cached_bytes
        raw, _, _ = _http_fetch(meta["url"], timeout=self.timeout)
        if not raw or (is_gz and raw[:2] != GZIP_MAGIC):
            raise ValueError(
                f"Downloaded CT {case_id!r} from {self.repo_id} is empty or invalid gzip"
            )
        if len(raw) > self.max_bytes:
            raise ValueError(
                f"Downloaded CT {case_id!r} exceeds size limit ({len(raw)} > {self.max_bytes})"
            )
        if self.cache_dir is not None:
            _atomic_write_bytes(self.cache_dir / meta["filename"], raw)
        return raw


def open_local_sources(
    paths: str | Path | Sequence[str | Path],
    *,
    suffix_filter: str | None = None,
) -> VolumeSource:
    """Open one or more local directories / ZIP archives as a unified VolumeSource."""
    if isinstance(paths, (str, Path)):
        return LocalNiftiSource(paths, suffix_filter=suffix_filter)
    path_list = list(paths)
    if not path_list:
        raise ValueError("At least one local path must be provided")
    if len(path_list) == 1:
        return LocalNiftiSource(path_list[0], suffix_filter=suffix_filter)
    return CompositeNiftiSource(
        [LocalNiftiSource(p, suffix_filter=suffix_filter) for p in path_list]
    )


# ---------------------------------------------------------------------------
# NIfTI Loading, Geometry Verification & Canonical LPS Reorientation
# ---------------------------------------------------------------------------


def load_nifti_from_bytes(
    raw_bytes: bytes, *, filename: str = "volume.nii.gz"
) -> nib.Nifti1Image:
    """Load a 3D NIfTI-1 image strictly from in-memory bytes (.nii or .nii.gz)."""
    if not raw_bytes:
        raise ValueError(f"Empty NIfTI payload for {filename!r}")
    is_gzipped = raw_bytes[:2] == GZIP_MAGIC or filename.lower().endswith(".gz")
    if is_gzipped:
        if raw_bytes[:2] != GZIP_MAGIC:
            raise ValueError(f"Expected gzip magic header for {filename!r}")
        fileobj: Any = gzip.GzipFile(fileobj=io.BytesIO(raw_bytes))
    else:
        fileobj = io.BytesIO(raw_bytes)
    try:
        fh = nib.FileHolder(fileobj=fileobj)
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        # Force header validation
        shape = img.shape
        if len(shape) != 3 or any(int(d) <= 0 for d in shape):
            raise ValueError(f"Expected non-empty 3D NIfTI volume, got shape={shape}")
        if img.affine is None or img.affine.shape != (4, 4):
            raise ValueError("Missing or malformed 4x4 NIfTI affine")
        if not np.isfinite(img.affine).all():
            raise ValueError("Non-finite values in NIfTI affine")
        return img
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        zlib.error,
        gzip.BadGzipFile,
        nib.filebasedimages.ImageFileError,
    ) as exc:
        raise ValueError(f"Corrupted or unreadable NIfTI {filename!r}: {exc}") from exc


def compute_affine_obliquity_deg(affine: np.ndarray) -> float:
    """Compute maximum angular deviation (degrees) of volume axes from cardinal axes."""
    mat = np.asarray(affine[:3, :3], dtype=np.float64)
    norms = np.linalg.norm(mat, axis=0)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("Singular or non-finite affine rotation/scale block")
    unit_cols = mat / norms[None, :]
    # Each column's cosine with its closest cardinal axis is max(|col|)
    cos_vals = np.clip(np.max(np.abs(unit_cols), axis=0), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_vals))
    return float(np.max(angles_deg))


def reorient_to_lps(
    data: np.ndarray, affine_ras: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, str, str]]:
    """Standardize a 3D volume and its affine to canonical LPS (Left, Posterior, Superior).

    Parameters
    ----------
    data:
        3D NumPy array indexed ``(i, j, k)``.
    affine_ras:
        4x4 NIfTI RAS+ affine mapping voxel indices ``(i, j, k)`` to physical RAS+ mm.

    Returns
    -------
    reoriented_data:
        C-contiguous 3D array with axis 0 = Left (+), axis 1 = Posterior (+),
        axis 2 = Superior (+).
    lps_affine_ras:
        Updated 4x4 NIfTI RAS+ affine satisfying ``nib.aff2axcodes(lps_affine_ras) == ('L','P','S')``
        and preserving exact voxel-to-world RAS coordinates.
    lps_affine_lps:
        Updated 4x4 LPS+ affine mapping canonical voxel indices directly to LPS+ mm.
    original_orientation:
        3-tuple of original axis codes (e.g. ``('L', 'P', 'S')`` or ``('R', 'A', 'S')``).
    """
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape={data.shape}")
    affine_f64 = np.asarray(affine_ras, dtype=np.float64)
    if affine_f64.shape != (4, 4) or not np.isfinite(affine_f64).all():
        raise ValueError("Expected finite 4x4 affine matrix")
    det = float(np.linalg.det(affine_f64[:3, :3]))
    if abs(det) < 1e-12:
        raise ValueError("Singular 3x3 affine matrix")

    orig_axcodes = tuple(str(c) for c in nib.aff2axcodes(affine_f64))
    src_ornt = nib.io_orientation(affine_f64)
    dst_ornt = nib.orientations.axcodes2ornt(TARGET_ORIENTATION)
    transform = nib.orientations.ornt_transform(src_ornt, dst_ornt)

    reoriented = nib.orientations.apply_orientation(data, transform)
    # Ensure positive strides for downstream PyTorch / OpenCV / ray-casting ops.
    reoriented = np.ascontiguousarray(reoriented)

    inv_delta = nib.orientations.inv_ornt_aff(transform, data.shape)
    lps_affine_ras = affine_f64 @ inv_delta
    actual_codes = tuple(str(c) for c in nib.aff2axcodes(lps_affine_ras))
    if actual_codes != TARGET_ORIENTATION:
        raise ValueError(
            f"Orientation standardization failed: expected {TARGET_ORIENTATION}, got {actual_codes}"
        )
    lps_affine_lps = RAS_TO_LPS_MATRIX @ lps_affine_ras
    return (
        reoriented,
        lps_affine_ras,
        lps_affine_lps,
        (orig_axcodes[0], orig_axcodes[1], orig_axcodes[2]),
    )


# ---------------------------------------------------------------------------
# RibSeg v2 (24 Ribs) -> RibMap-X (20 Target Channels: R1..R10, L1..L10)
# ---------------------------------------------------------------------------


def _build_ribseg_lut() -> np.ndarray:
    lut = np.zeros(25, dtype=np.uint8)
    for raw_id, target_idx in RIBSEG_V2_TO_TARGET_INDEX.items():
        lut[raw_id] = target_idx
    return lut


_RIBSEG_V2_LUT: np.ndarray = _build_ribseg_lut()


def map_ribseg_v2_labels(
    raw_seg: np.ndarray, *, strict: bool = True
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Map raw RibSeg v2 3D labels (0..24) to RibMap-X 20 target channels (R1..R10, L1..L10).

    Encoding verified against RibSeg v2 NIfTI affines and CT anatomy:
    - Raw ``13..22`` -> ``R1..R10`` -> target channels ``0..9``  (compact IDs ``1..10``)
    - Raw ``1..10``  -> ``L1..L10`` -> target channels ``10..19`` (compact IDs ``11..20``)
    - Raw ``11, 12, 23, 24`` (floating ribs ``L11, L12, R11, R12``) -> mapped to ``0``
      (excluded from 20 target channels and reported in summary).

    Returns
    -------
    label_map:
        ``uint8`` array of same 3D shape with values in ``0..20`` (``c + 1`` for channel ``c``).
    valid_channels:
        ``bool`` array of shape ``(20,)``; True iff channel has at least one positive voxel.
    summary:
        Detailed label statistics dictionary.
    """
    if raw_seg.ndim != 3:
        raise ValueError(f"Expected 3D label array, got shape={raw_seg.shape}")
    if np.issubdtype(raw_seg.dtype, np.floating):
        if not np.isfinite(raw_seg).all():
            raise ValueError("Non-finite values in label volume")
        rounded = np.rint(raw_seg)
        if not np.array_equal(raw_seg, rounded):
            raise ValueError("Non-integer values in label volume")
        seg_arr: np.ndarray = rounded
    elif np.issubdtype(raw_seg.dtype, np.integer) or raw_seg.dtype == np.bool_:
        seg_arr = raw_seg
    else:
        raise ValueError(f"Unsupported label dtype: {raw_seg.dtype}")

    if seg_arr.size == 0:
        raw_counts: dict[int, int] = {}
        unexpected: list[int] = []
        label_map = np.zeros(seg_arr.shape, dtype=np.uint8)
    else:
        min_val = int(seg_arr.min())
        max_val = int(seg_arr.max())
        if 0 <= min_val and max_val <= 24:
            # Fast O(N) low-RAM path: avoids 8-byte int64 upcast & sort (~25x less RAM).
            seg_u8 = seg_arr.astype(np.uint8, copy=False)
            counts = np.bincount(seg_u8.ravel(), minlength=25)
            raw_counts = {int(v): int(c) for v, c in enumerate(counts) if c > 0}
            unexpected = []
            label_map = _RIBSEG_V2_LUT[seg_u8]
        else:
            uniq_vals, uniq_counts = np.unique(seg_arr, return_counts=True)
            raw_counts = {
                int(v): int(c) for v, c in zip(uniq_vals, uniq_counts, strict=True)
            }
            unexpected = sorted(
                v for v in raw_counts if v not in RIBSEG_V2_VALID_RAW_IDS
            )
            if unexpected and strict:
                raise ValueError(
                    f"Unexpected RibSeg v2 label IDs outside 0..24: {unexpected}"
                )
            valid_mask = (seg_arr >= 0) & (seg_arr <= 24)
            seg_u8 = np.zeros(seg_arr.shape, dtype=np.uint8)
            seg_u8[valid_mask] = seg_arr[valid_mask].astype(np.uint8, copy=False)
            label_map = _RIBSEG_V2_LUT[seg_u8]

    rib_voxel_counts: dict[str, int] = {}
    valid_channels = np.zeros(len(LABELS), dtype=bool)
    for raw_id, ch in RIBSEG_V2_TO_TARGET_CHANNEL.items():
        name = LABELS[ch]
        count = raw_counts.get(raw_id, 0)
        rib_voxel_counts[name] = count
        if count > 0:
            valid_channels[ch] = True

    floating_present = {
        name: raw_counts[raw_id]
        for raw_id, name in RIBSEG_V2_EXCLUDED_FLOATING_IDS.items()
        if raw_counts.get(raw_id, 0) > 0
    }
    floating_missing = [
        name
        for raw_id, name in RIBSEG_V2_EXCLUDED_FLOATING_IDS.items()
        if raw_counts.get(raw_id, 0) == 0
    ]

    summary = {
        "mapping_scheme": "ribseg_v2_author_verified_l1_12_r13_24_to_r1_10_l1_10",
        "raw_unique_ids": sorted(raw_counts),
        "unexpected_raw_ids": unexpected,
        "valid_target_rib_count": int(valid_channels.sum()),
        "present_target_labels": [
            LABELS[c] for c in range(len(LABELS)) if valid_channels[c]
        ],
        "missing_target_labels": [
            LABELS[c] for c in range(len(LABELS)) if not valid_channels[c]
        ],
        "floating_ribs_ignored_present": floating_present,
        "floating_ribs_missing": floating_missing,
        "rib_voxel_counts": rib_voxel_counts,
    }
    return label_map, valid_channels, summary


def expand_label_map_to_20ch(
    label_map: np.ndarray, *, dtype: Any = np.uint8
) -> np.ndarray:
    """Expand a compact 3D label map (values 0..20) to a stacked (20, Nx, Ny, Nz) binary volume."""
    if label_map.ndim != 3:
        raise ValueError(f"Expected 3D label_map, got shape={label_map.shape}")
    out = np.zeros((len(LABELS), *label_map.shape), dtype=dtype)
    for c in range(len(LABELS)):
        out[c] = label_map == (c + 1)
    return out


# ---------------------------------------------------------------------------
# QA Validation & Anatomical Sanity Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QAConfig:
    """Configurable quality-assurance thresholds for RibSeg v2 CT preparation."""

    affine_atol: float = 1e-3
    max_obliquity_deg: float = 5.0
    min_spacing_mm: float = 0.2
    max_xy_spacing_mm: float = 2.5
    max_z_spacing_mm: float = 5.0
    min_thorax_z_mm: float = 180.0
    min_target_ribs: int = 16
    min_hu_dynamic_range: float = 500.0
    min_hu_p99_p1_range: float = 200.0
    min_hu_max: float = 150.0
    max_hu_min: float = -200.0
    min_rib_median_hu: float = 50.0
    min_lr_separation_mm: float = 20.0
    max_si_order_inversions: int = 1
    exclude_author_unqualified: bool = True


VALID_CT_QA_STATUSES: frozenset[str] = frozenset(
    {"valid", "excluded", "pending_full_volume_qc"}
)
VALID_CT_AUDIT_LEVELS: frozenset[str] = frozenset({"full_volume", "remote_metadata"})


@dataclass
class CaseAuditRecord:
    """Serializable per-CT metadata, geometry, label audit, checksums, and QA verdict."""

    ct_id: str
    internal_id: str
    audit_level: str  # "full_volume" | "remote_metadata"
    qa_status: str  # "valid" | "excluded" | "pending_full_volume_qc"
    qa_reasons: list[str] = field(default_factory=list)
    qa_warnings: list[str] = field(default_factory=list)
    split: str | None = None
    source_ct: dict[str, Any] = field(default_factory=dict)
    source_seg: dict[str, Any] = field(default_factory=dict)
    shape_original: list[int] | None = None
    shape_lps: list[int] | None = None
    spacing_original_mm: list[float] | None = None
    spacing_lps_mm: list[float] | None = None
    z_extent_mm: float | None = None
    orientation_original: str | None = None
    orientation_standardized: str = "LPS"
    affine_ras_original: list[list[float]] | None = None
    affine_ras_lps: list[list[float]] | None = None
    affine_lps: list[list[float]] | None = None
    affine_max_diff: float | None = None
    obliquity_deg: float | None = None
    ct_dtype: str | None = None
    seg_dtype: str | None = None
    hu_stats: dict[str, Any] = field(default_factory=dict)
    label_summary: dict[str, Any] = field(default_factory=dict)
    anatomical_checks: dict[str, Any] = field(default_factory=dict)
    checksums: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RibSegVolume:
    """Unified Task-2 volume contract: canonical LPS CT (HU) + 20 target rib masks."""

    ct_id: str
    internal_id: str
    ct_lps: np.ndarray  # float32 (Nx, Ny, Nz) in Hounsfield Units, canonical LPS
    label_map_lps: (
        np.ndarray
    )  # uint8 (Nx, Ny, Nz): 0=bg/ignored, 1..10=R1..R10, 11..20=L1..L10
    valid_channels: np.ndarray  # bool (20,)
    spacing_lps: tuple[float, float, float]  # (dx_L, dy_P, dz_S) in mm
    affine_ras: (
        np.ndarray
    )  # (4, 4) float64 NIfTI RAS+ affine (axcodes == ('L','P','S'))
    affine_lps: np.ndarray  # (4, 4) float64 LPS+ affine
    audit: CaseAuditRecord
    split: str | None = None
    label_names: tuple[str, ...] = LABELS
    orientation: tuple[str, str, str] = TARGET_ORIENTATION

    def rib_mask(self, channel: int | str) -> np.ndarray:
        """Return a 3D boolean mask (Nx, Ny, Nz) in canonical LPS for one rib channel."""
        if isinstance(channel, str):
            if channel not in LABEL_TO_CHANNEL:
                raise KeyError(f"Unknown rib label: {channel!r}")
            idx = LABEL_TO_CHANNEL[channel]
        else:
            if not 0 <= channel < len(self.label_names):
                raise IndexError(f"Channel index out of range 0..19: {channel}")
            idx = int(channel)
        return self.label_map_lps == (idx + 1)

    def iter_rib_masks(self) -> Iterator[tuple[int, str, np.ndarray]]:
        """Yield ``(channel_index, label_name, mask_3d_bool)`` for all 20 target ribs."""
        for idx, name in enumerate(self.label_names):
            yield idx, name, (self.label_map_lps == (idx + 1))

    def rib_masks_20ch(self, *, dtype: Any = np.uint8) -> np.ndarray:
        """Materialize all 20 independent binary 3D rib masks as ``(20, Nx, Ny, Nz)``."""
        return expand_label_map_to_20ch(self.label_map_lps, dtype=dtype)

    def pa_projection_contract(self) -> dict[str, Any]:
        """Explicit axis and radiological orientation semantics for Task 2 PA DRR renderer."""
        return {
            "orientation": "LPS",
            "shape_lps": list(self.ct_lps.shape),
            "spacing_lps_mm": list(self.spacing_lps),
            "axis_0": "Patient Right (0) -> Patient Left (Nx-1); maps to viewer Left -> Right on PA CXR",
            "axis_1": "Anterior (0, detector side) -> Posterior (Ny-1, X-ray source side); PA rays travel -axis_1",
            "axis_2": "Inferior (0) -> Superior (Nz-1); PA CXR rows run Superior -> Inferior (flip axis_2)",
            "label_order": list(self.label_names),
            "channel_mapping": {
                "R1..R10": "channels 0..9 (viewer Left on PA CXR, Patient Right, LPS_x < 0)",
                "L1..L10": "channels 10..19 (viewer Right on PA CXR, Patient Left, LPS_x > 0)",
            },
        }


def _check_anatomical_geometry_lps(
    label_map_lps: np.ndarray,
    affine_lps: np.ndarray,
    valid_channels: np.ndarray,
    qa_config: QAConfig,
) -> tuple[dict[str, Any], list[str]]:
    """Verify Left/Right side consistency and Superior->Inferior ordering in canonical LPS."""
    reasons: list[str] = []
    centroids_lps: dict[str, list[float]] = {}

    # Single-pass vectorized foreground centroid extraction (~30x faster than 20x argwhere).
    fg_i, fg_j, fg_k = np.nonzero(label_map_lps)
    if len(fg_i) > 0:
        n_bins = len(LABELS) + 1
        fg_vals = label_map_lps[fg_i, fg_j, fg_k]
        counts = np.bincount(fg_vals, minlength=n_bins)
        sum_i = np.bincount(fg_vals, weights=fg_i, minlength=n_bins)
        sum_j = np.bincount(fg_vals, weights=fg_j, minlength=n_bins)
        sum_k = np.bincount(fg_vals, weights=fg_k, minlength=n_bins)
        for c, name in enumerate(LABELS):
            cnt = int(counts[c + 1])
            if not valid_channels[c] or cnt == 0:
                continue
            mean_ijk = np.array(
                [sum_i[c + 1] / cnt, sum_j[c + 1] / cnt, sum_k[c + 1] / cnt],
                dtype=np.float64,
            )
            xyz_lps = nib.affines.apply_affine(affine_lps, mean_ijk)
            centroids_lps[name] = [round(float(v), 2) for v in xyz_lps]

    r_xs = [centroids_lps[f"R{i}"][0] for i in range(1, 11) if f"R{i}" in centroids_lps]
    l_xs = [centroids_lps[f"L{i}"][0] for i in range(1, 11) if f"L{i}" in centroids_lps]
    lr_sep_mm: float | None = None
    side_swapped_ribs: list[str] = []
    if r_xs and l_xs:
        # In LPS+, Patient Left has larger X than Patient Right.
        lr_sep_mm = float(np.mean(l_xs) - np.mean(r_xs))
        if lr_sep_mm < qa_config.min_lr_separation_mm:
            reasons.append("left_right_flip_or_collapsed_sides")
        mid_x = 0.5 * (float(np.mean(l_xs)) + float(np.mean(r_xs)))
        for i in range(1, 11):
            r_name, l_name = f"R{i}", f"L{i}"
            has_r = r_name in centroids_lps
            has_l = l_name in centroids_lps
            if has_r and has_l:
                # Pairwise separation is scoliosis-invariant and catches single-rib swaps.
                if (
                    centroids_lps[l_name][0] - centroids_lps[r_name][0]
                ) < qa_config.min_lr_separation_mm:
                    side_swapped_ribs.extend([r_name, l_name])
            elif has_r and centroids_lps[r_name][0] >= mid_x:
                side_swapped_ribs.append(r_name)
            elif has_l and centroids_lps[l_name][0] <= mid_x:
                side_swapped_ribs.append(l_name)
        if side_swapped_ribs and "left_right_flip_or_collapsed_sides" not in reasons:
            reasons.append("per_rib_side_mismatch")

    # Superior-to-inferior monotonicity along LPS Z (S+): rib k should sit above rib k+1
    # Check non-adjacent and adjacent inversions (tolerate 5 mm noise for adjacent fractured ribs).
    si_inversions: dict[str, int] = {"R": 0, "L": 0}
    side_top_above_bottom: dict[str, bool | None] = {"R": None, "L": None}
    for side in ("R", "L"):
        present = [
            (i, centroids_lps[f"{side}{i}"][2])
            for i in range(1, 11)
            if f"{side}{i}" in centroids_lps
        ]
        if len(present) >= 2:
            side_top_above_bottom[side] = present[0][1] > present[-1][1]
            if not side_top_above_bottom[side]:
                reasons.append(f"superior_inferior_inverted_{side}")
            for (_, z_upper), (_, z_lower) in itertools.pairwise(present):
                if z_upper < z_lower - 5.0:
                    si_inversions[side] += 1
            if si_inversions[side] > qa_config.max_si_order_inversions:
                reasons.append(f"superior_inferior_order_violation_{side}")

    checks = {
        "mean_lps_x_left_mm": round(float(np.mean(l_xs)), 2) if l_xs else None,
        "mean_lps_x_right_mm": round(float(np.mean(r_xs)), 2) if r_xs else None,
        "lr_separation_mm": round(lr_sep_mm, 2) if lr_sep_mm is not None else None,
        "side_swapped_ribs": side_swapped_ribs,
        "si_order_inversions": si_inversions,
        "top_above_bottom": side_top_above_bottom,
        "rib_centroids_lps_mm": centroids_lps,
    }
    return checks, reasons


def _extract_label_int_array(seg_img: nib.Nifti1Image) -> np.ndarray:
    """Read integer label array respecting non-trivial NIfTI slope/intercept if present."""
    slope = getattr(seg_img.dataobj, "slope", None)
    inter = getattr(seg_img.dataobj, "inter", None)
    trivial_scaling = (slope is None or slope == 1.0 or np.isnan(slope)) and (
        inter is None or inter == 0.0 or np.isnan(inter)
    )
    if trivial_scaling:
        return np.asarray(seg_img.dataobj)
    return np.asarray(seg_img.get_fdata(dtype=np.float64))


def audit_ct_and_label_bytes(
    ct_id: str,
    ct_bytes: bytes,
    seg_bytes: bytes,
    *,
    ct_filename: str = "ct.nii.gz",
    seg_filename: str = "seg.nii.gz",
    source_ct: Mapping[str, Any] | None = None,
    source_seg: Mapping[str, Any] | None = None,
    qa_config: QAConfig | None = None,
    author_errata: Mapping[str, Mapping[str, Any]] | None = None,
    split: str | None = None,
) -> tuple[CaseAuditRecord, RibSegVolume | None]:
    """Perform full-volume geometric, HU, label, and anatomical QA on one CT + RibSeg v2 pair.

    Never crashes on corrupted volumes; returns ``(audit_record, volume_or_none)``.
    When ``audit_record.qa_status == 'valid'`` (or geometry/data are loadable even if flagged
    for coverage/errata), ``volume`` is constructed cleanly in canonical LPS; if NIfTI parsing
    or shape/affine alignment fails catastrophically, ``volume`` is ``None``.
    """
    cfg = qa_config or QAConfig()
    ct_sha = hashlib.sha256(ct_bytes).hexdigest()
    seg_sha = hashlib.sha256(seg_bytes).hexdigest()
    record = CaseAuditRecord(
        ct_id=ct_id,
        internal_id=internal_ct_id(ct_id),
        audit_level="full_volume",
        qa_status="valid",
        split=split,
        source_ct=dict(source_ct) if source_ct else {"filename": ct_filename},
        source_seg=dict(source_seg) if source_seg else {"filename": seg_filename},
        checksums={
            "ct_sha256": ct_sha,
            "seg_sha256": seg_sha,
            "ct_size_bytes": len(ct_bytes),
            "seg_size_bytes": len(seg_bytes),
            "ct_crc32": (source_ct or {}).get("crc32"),
            "seg_crc32": (source_seg or {}).get("crc32"),
        },
    )

    # Check author errata registry upfront (union built-in verified errata + live CSV errata)
    if cfg.exclude_author_unqualified:
        if ct_id in AUTHOR_UNQUALIFIED_REASONS:
            for reason in AUTHOR_UNQUALIFIED_REASONS[ct_id]:
                if reason not in record.qa_reasons:
                    record.qa_reasons.append(reason)
        if author_errata is not None and ct_id in author_errata:
            for reason in author_errata[ct_id].get("unqualified_reasons", []):
                if reason not in record.qa_reasons:
                    record.qa_reasons.append(reason)

    try:
        ct_img = load_nifti_from_bytes(ct_bytes, filename=ct_filename)
    except ValueError as exc:
        record.qa_reasons.append("corrupted_ct_nifti")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None

    try:
        seg_img = load_nifti_from_bytes(seg_bytes, filename=seg_filename)
    except ValueError as exc:
        record.qa_reasons.append("corrupted_seg_nifti")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None

    ct_sform = int(ct_img.header["sform_code"])
    ct_qform = int(ct_img.header["qform_code"])
    seg_sform = int(seg_img.header["sform_code"])
    seg_qform = int(seg_img.header["qform_code"])
    if (ct_sform == 0 and ct_qform == 0) or (seg_sform == 0 and seg_qform == 0):
        record.qa_reasons.append("missing_nifti_orientation_metadata")
        record.qa_warnings.append(
            f"sform/qform missing: ct=({ct_sform},{ct_qform}), seg=({seg_sform},{seg_qform})"
        )
        record.qa_status = "excluded"
        return record, None

    ct_shape = tuple(int(d) for d in ct_img.shape)
    seg_shape = tuple(int(d) for d in seg_img.shape)
    ct_affine = np.asarray(ct_img.affine, dtype=np.float64)
    seg_affine = np.asarray(seg_img.affine, dtype=np.float64)
    ct_zooms = tuple(float(z) for z in ct_img.header.get_zooms()[:3])
    orig_orient = "".join(str(c) for c in nib.aff2axcodes(ct_affine))

    record.shape_original = list(ct_shape)
    record.spacing_original_mm = [round(z, 6) for z in ct_zooms]
    record.orientation_original = orig_orient
    record.affine_ras_original = [
        [round(float(v), 6) for v in row] for row in ct_affine
    ]
    record.ct_dtype = str(ct_img.get_data_dtype())
    record.seg_dtype = str(seg_img.get_data_dtype())

    # 1. Shape & Affine alignment between CT and label
    affine_diff = float(np.max(np.abs(ct_affine - seg_affine)))
    record.affine_max_diff = round(affine_diff, 6)
    if ct_shape != seg_shape:
        record.qa_reasons.append("ct_seg_shape_mismatch")
        record.qa_warnings.append(f"ct_shape={ct_shape} != seg_shape={seg_shape}")
        record.qa_status = "excluded"
        return record, None
    if affine_diff > cfg.affine_atol:
        record.qa_reasons.append("ct_seg_affine_mismatch")
        record.qa_warnings.append(f"max_affine_diff={affine_diff:.6f}")
        record.qa_status = "excluded"
        return record, None

    # 2. Obliquity & Voxel Spacing
    try:
        obliquity_deg = compute_affine_obliquity_deg(ct_affine)
    except ValueError as exc:
        record.qa_reasons.append("singular_affine")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None
    record.obliquity_deg = round(obliquity_deg, 4)
    if obliquity_deg > cfg.max_obliquity_deg:
        record.qa_reasons.append("oblique_affine_exceeds_tolerance")

    # 3. Decode voxel arrays & standardize to canonical LPS
    try:
        ct_raw = np.asarray(ct_img.get_fdata(dtype=np.float32), dtype=np.float32)
        seg_raw = _extract_label_int_array(seg_img)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        zlib.error,
        gzip.BadGzipFile,
        nib.filebasedimages.ImageFileError,
    ) as exc:
        record.qa_reasons.append("voxel_decode_error")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None

    try:
        ct_lps, lps_affine_ras, lps_affine_lps, orig_codes = reorient_to_lps(
            ct_raw, ct_affine
        )
        seg_lps_raw, _, _, seg_orig_codes = reorient_to_lps(seg_raw, seg_affine)
        if seg_orig_codes != orig_codes or seg_lps_raw.shape != ct_lps.shape:
            raise ValueError(
                f"Post-reorientation mismatch: ct={orig_codes}/{ct_lps.shape} vs "
                f"seg={seg_orig_codes}/{seg_lps_raw.shape}"
            )
    except ValueError as exc:
        record.qa_reasons.append("reorientation_failed")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None

    if orig_codes != TARGET_ORIENTATION:
        record.qa_warnings.append(f"non_lps_reoriented:{''.join(orig_codes)}->LPS")

    spacing_lps = tuple(
        float(np.linalg.norm(lps_affine_ras[:3, axis])) for axis in range(3)
    )
    z_extent_mm = float(ct_lps.shape[2] * spacing_lps[2])
    record.shape_lps = list(ct_lps.shape)
    record.spacing_lps_mm = [round(s, 6) for s in spacing_lps]
    record.z_extent_mm = round(z_extent_mm, 2)
    record.affine_ras_lps = [
        [round(float(v), 6) for v in row] for row in lps_affine_ras
    ]
    record.affine_lps = [[round(float(v), 6) for v in row] for row in lps_affine_lps]

    dx, dy, dz = spacing_lps
    if (
        not np.isfinite(spacing_lps).all()
        or min(spacing_lps) < cfg.min_spacing_mm
        or dx > cfg.max_xy_spacing_mm
        or dy > cfg.max_xy_spacing_mm
        or dz > cfg.max_z_spacing_mm
    ):
        record.qa_reasons.append("invalid_voxel_spacing")

    if z_extent_mm < cfg.min_thorax_z_mm:
        record.qa_reasons.append("incomplete_thorax_z_extent")

    # 4. CT intensity / Hounsfield Unit integrity
    if not np.isfinite(ct_lps).all():
        record.qa_reasons.append("non_finite_ct_voxels")
        record.qa_status = "excluded"
        return record, None

    ct_min = float(ct_lps.min())
    ct_max = float(ct_lps.max())
    p1, p50, p99 = (float(v) for v in np.percentile(ct_lps, [1, 50, 99]))
    record.hu_stats = {
        "min": round(ct_min, 2),
        "max": round(ct_max, 2),
        "p1": round(p1, 2),
        "p50": round(p50, 2),
        "p99": round(p99, 2),
    }
    if ct_max <= ct_min:
        record.qa_reasons.append("constant_ct_volume")
    elif (
        (ct_max - ct_min) < cfg.min_hu_dynamic_range
        or (p99 - p1) < cfg.min_hu_p99_p1_range
        or ct_max < cfg.min_hu_max
        or ct_min > cfg.max_hu_min
    ):
        record.qa_reasons.append("invalid_hu_intensity_range")

    # 5. Map 24 RibSeg v2 labels -> 20 RibMap-X target channels
    try:
        label_map_lps, valid_channels, label_summary = map_ribseg_v2_labels(
            seg_lps_raw, strict=False
        )
    except ValueError as exc:
        record.qa_reasons.append("invalid_label_values")
        record.qa_warnings.append(str(exc))
        record.qa_status = "excluded"
        return record, None

    record.label_summary = label_summary
    if label_summary["unexpected_raw_ids"]:
        record.qa_reasons.append("unexpected_raw_label_ids")
    if label_summary["floating_ribs_missing"]:
        record.qa_warnings.append(
            "missing_floating_ribs:" + ",".join(label_summary["floating_ribs_missing"])
        )

    n_valid = int(valid_channels.sum())
    if n_valid == 0:
        record.qa_reasons.append("empty_rib_mask")
    elif n_valid < cfg.min_target_ribs:
        record.qa_reasons.append("insufficient_target_ribs")
    elif n_valid < len(LABELS):
        record.qa_warnings.append(
            "missing_target_ribs:" + ",".join(label_summary["missing_target_labels"])
        )

    # 6. CT-mask registration check via HU inside mapped rib voxels
    rib_fg = label_map_lps > 0
    if rib_fg.any():
        rib_hus = ct_lps[rib_fg]
        rib_med_hu = float(np.median(rib_hus))
        rib_mean_hu = float(np.mean(rib_hus))
        record.hu_stats["rib_mask_median_hu"] = round(rib_med_hu, 2)
        record.hu_stats["rib_mask_mean_hu"] = round(rib_mean_hu, 2)
        if rib_med_hu < cfg.min_rib_median_hu:
            record.qa_reasons.append("mask_ct_hu_misalignment")

    # 7. Anatomical Left/Right & Superior->Inferior geometry check in LPS
    anat_checks, anat_reasons = _check_anatomical_geometry_lps(
        label_map_lps, lps_affine_lps, valid_channels, cfg
    )
    record.anatomical_checks = anat_checks
    for r in anat_reasons:
        if r not in record.qa_reasons:
            record.qa_reasons.append(r)

    record.qa_status = "excluded" if record.qa_reasons else "valid"

    volume = RibSegVolume(
        ct_id=ct_id,
        internal_id=record.internal_id,
        ct_lps=ct_lps,
        label_map_lps=label_map_lps,
        valid_channels=valid_channels,
        spacing_lps=spacing_lps,
        affine_ras=lps_affine_ras,
        affine_lps=lps_affine_lps,
        audit=record,
        split=split,
    )
    return record, volume


def audit_case(
    ct_source: VolumeSource,
    seg_source: VolumeSource,
    ct_id: str,
    *,
    qa_config: QAConfig | None = None,
    author_errata: Mapping[str, Mapping[str, Any]] | None = None,
    split: str | None = None,
) -> tuple[CaseAuditRecord, RibSegVolume | None]:
    """Audit one case_id from paired CT and RibSeg v2 label VolumeSources."""
    if not ct_source.has_case(ct_id):
        raise KeyError(f"CT volume missing for {ct_id!r}")
    if not seg_source.has_case(ct_id):
        raise KeyError(f"RibSeg v2 label missing for {ct_id!r}")
    ct_desc = ct_source.describe(ct_id)
    seg_desc = seg_source.describe(ct_id)
    ct_bytes = ct_source.read_bytes(ct_id)
    seg_bytes = seg_source.read_bytes(ct_id)
    return audit_ct_and_label_bytes(
        ct_id,
        ct_bytes,
        seg_bytes,
        ct_filename=ct_desc.get("filename", f"{ct_id}-image.nii.gz"),
        seg_filename=seg_desc.get("filename", f"{ct_id}-rib-seg.nii.gz"),
        source_ct=ct_desc,
        source_seg=seg_desc,
        qa_config=qa_config,
        author_errata=author_errata,
        split=split,
    )


def build_remote_metadata_record(
    ct_id: str,
    ct_desc: Mapping[str, Any],
    seg_desc: Mapping[str, Any],
    *,
    hf_meta: Mapping[str, Any] | None = None,
    header_meta: Mapping[str, Any] | None = None,
    qa_config: QAConfig | None = None,
    author_errata: Mapping[str, Mapping[str, Any]] | None = None,
) -> CaseAuditRecord:
    """Create an honest metadata-only audit record without downloading full 3D CT voxels."""
    cfg = qa_config or QAConfig()
    record = CaseAuditRecord(
        ct_id=ct_id,
        internal_id=internal_ct_id(ct_id),
        audit_level="remote_metadata",
        qa_status="pending_full_volume_qc",
        source_ct=dict(ct_desc),
        source_seg=dict(seg_desc),
        checksums={
            "ct_sha256": None,
            "seg_sha256": None,
            "ct_size_bytes": ct_desc.get("size_bytes"),
            "seg_size_bytes": seg_desc.get("size_bytes"),
            "ct_crc32": ct_desc.get("crc32"),
            "seg_crc32": seg_desc.get("crc32"),
        },
        label_summary={
            "mapping_scheme": "ribseg_v2_author_verified_l1_12_r13_24_to_r1_10_l1_10",
            "note": "Pending full-volume NIfTI voxel audit on HPC/local storage.",
        },
    )
    if cfg.exclude_author_unqualified:
        if ct_id in AUTHOR_UNQUALIFIED_REASONS:
            for r in AUTHOR_UNQUALIFIED_REASONS[ct_id]:
                if r not in record.qa_reasons:
                    record.qa_reasons.append(r)
        if author_errata is not None and ct_id in author_errata:
            for r in author_errata[ct_id].get("unqualified_reasons", []):
                if r not in record.qa_reasons:
                    record.qa_reasons.append(r)
            desc = author_errata[ct_id].get("description")
            if desc and not record.qa_reasons:
                record.qa_warnings.append(f"author_note:{desc}")

    if hf_meta:
        shape_zyx = hf_meta.get("shape_zyx")
        spacing_xyz = hf_meta.get("spacing_xyz")
        orient = hf_meta.get("orientation")
        if shape_zyx and len(shape_zyx) == 3:
            # Convert (Z, Y, X) from HF metadata -> NIfTI (X, Y, Z)
            record.shape_original = [
                int(shape_zyx[2]),
                int(shape_zyx[1]),
                int(shape_zyx[0]),
            ]
        if spacing_xyz and len(spacing_xyz) == 3:
            record.spacing_original_mm = [round(float(s), 6) for s in spacing_xyz]
        if orient:
            record.orientation_original = str(orient)
        if hf_meta.get("image_dtype"):
            record.ct_dtype = str(hf_meta["image_dtype"])

    if header_meta:
        if header_meta.get("shape") and len(header_meta["shape"]) == 3:
            record.shape_original = [int(d) for d in header_meta["shape"]]
        if header_meta.get("spacing_mm") and len(header_meta["spacing_mm"]) == 3:
            record.spacing_original_mm = [
                round(float(s), 6) for s in header_meta["spacing_mm"]
            ]
        if header_meta.get("orientation"):
            record.orientation_original = str(header_meta["orientation"])
        if header_meta.get("affine_ras") is not None:
            record.affine_ras_original = header_meta["affine_ras"]
        if header_meta.get("dtype"):
            record.seg_dtype = str(header_meta["dtype"])
        sform_code = header_meta.get("sform_code")
        qform_code = header_meta.get("qform_code")
        if (
            sform_code == 0
            and qform_code == 0
            and "missing_nifti_orientation_metadata" not in record.qa_reasons
        ):
            record.qa_reasons.append("missing_nifti_orientation_metadata")
        obliq = header_meta.get("obliquity_deg")
        if obliq is not None:
            record.obliquity_deg = round(float(obliq), 4)
            if (
                float(obliq) > cfg.max_obliquity_deg
                and "oblique_affine_exceeds_tolerance" not in record.qa_reasons
            ):
                record.qa_reasons.append("oblique_affine_exceeds_tolerance")

    if record.spacing_original_mm and len(record.spacing_original_mm) == 3:
        dx, dy, dz = (float(s) for s in record.spacing_original_mm)
        if (
            not np.isfinite([dx, dy, dz]).all()
            or min(dx, dy, dz) < cfg.min_spacing_mm
            or dx > cfg.max_xy_spacing_mm
            or dy > cfg.max_xy_spacing_mm
            or dz > cfg.max_z_spacing_mm
        ) and "invalid_voxel_spacing" not in record.qa_reasons:
            record.qa_reasons.append("invalid_voxel_spacing")

    if record.shape_original and record.spacing_original_mm:
        z_ext = float(record.shape_original[2] * record.spacing_original_mm[2])
        record.z_extent_mm = round(z_ext, 2)
        if (
            z_ext < cfg.min_thorax_z_mm
            and "incomplete_thorax_z_extent" not in record.qa_reasons
        ):
            record.qa_reasons.append("incomplete_thorax_z_extent")

    if record.orientation_original and record.orientation_original != "LPS":
        warn = f"non_lps_source_requires_reorientation:{record.orientation_original}"
        if warn not in record.qa_warnings:
            record.qa_warnings.append(warn)

    if record.qa_reasons:
        record.qa_status = "excluded"
    return record


# ---------------------------------------------------------------------------
# Visual QA Overlay Generation (Coronal PA MIP + Axial Bone Alignment)
# ---------------------------------------------------------------------------


def _rib_color_rgb(channel_idx: int) -> tuple[int, int, int]:
    """Distinct perceptually separated colors: cool blues/cyans for R1..R10, warm reds/oranges for L1..L10."""
    if channel_idx < 10:
        # R1..R10: Hue 85..130 (green-cyan-blue in OpenCV HSV 0..179)
        hue = 80 + channel_idx * 5
    else:
        # L1..L10: Hue 0..45 (red-orange-yellow)
        hue = (channel_idx - 10) * 4
    hsv = np.uint8([[[hue % 180, 220, 255]]])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def _window_to_u8(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    clean = np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo)
    norm = np.clip((clean - lo) / (hi - lo), 0.0, 1.0)
    return np.uint8(np.round(norm * 255.0))


def save_ct_qa_overlay(
    volume: RibSegVolume,
    output_path: str | Path,
    *,
    panel_height: int = 512,
) -> Path:
    """Save a 3-panel diagnostic QA PNG verifying PA orientation, R/L sides, and bone alignment.

    Panel 1: Coronal PA-like mean intensity projection (Viewer Left = Patient Right,
             Viewer Right = Patient Left, Top = Superior, Bottom = Inferior).
    Panel 2: Same PA projection with color-coded 20-channel rib outlines & names.
    Panel 3: Mid-thorax axial slice (Radiological view: Anterior=Top, Patient Right=Left)
             with exact rib mask contours showing cortical bone registration.
    """
    ct = volume.ct_lps  # (Nx=L, Ny=P, Nz=S)
    lmap = volume.label_map_lps
    dx, dy, dz = volume.spacing_lps
    nx, ny, nz = ct.shape

    # --- Panel 1 & 2: Coronal PA-view projection ---
    # Mean attenuated HU along Anterior-Posterior axis (axis=1) gives a crisp diagnostic scout.
    hu_clipped = np.clip(ct, -1000.0, 1500.0)
    # Transform shape (Nx, Nz) -> image (H=Nz flipped S->I, W=Nx R->L)
    coronal_raw = hu_clipped.mean(axis=1).T[::-1, :]
    p2, p98 = np.percentile(coronal_raw, [2, 98])
    coronal_u8 = _window_to_u8(coronal_raw, float(p2), float(p98))

    # Resize to true physical aspect ratio (height = Nz * dz, width = Nx * dx)
    phys_h = max(1.0, nz * dz)
    phys_w = max(1.0, nx * dx)
    cor_w = max(64, round(panel_height * (phys_w / phys_h)))
    cor_gray = cv2.resize(
        coronal_u8, (cor_w, panel_height), interpolation=cv2.INTER_LINEAR
    )
    panel_plain = cv2.cvtColor(cor_gray, cv2.COLOR_GRAY2RGB)
    panel_overlay = panel_plain.copy()

    # Project each of the 20 channels independently (no argmax!) onto coronal plane
    label_centroids_2d: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for c, name in enumerate(LABELS):
        if not volume.valid_channels[c]:
            continue
        proj = (lmap == (c + 1)).any(axis=1).T[::-1, :].astype(np.uint8)
        proj_rs = cv2.resize(
            proj, (cor_w, panel_height), interpolation=cv2.INTER_NEAREST
        )
        color = _rib_color_rgb(c)
        contours, _ = cv2.findContours(
            proj_rs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(panel_overlay, contours, -1, color, 1)
        yy, xx = np.where(proj_rs > 0)
        if len(xx) > 0:
            label_centroids_2d.append(
                (int(np.median(xx)), int(np.median(yy)), name, color)
            )

    # --- Panel 3: Mid-thorax axial slice (Radiological view: row=P (Ant->Post), col=L (R->L)) ---
    mid_zs = []
    for key in ("R5", "L5"):
        if key in volume.audit.anatomical_checks.get("rib_centroids_lps_mm", {}):
            c = LABEL_TO_CHANNEL[key]
            zs = np.where((lmap == (c + 1)).any(axis=(0, 1)))[0]
            if len(zs):
                mid_zs.append(int(np.median(zs)))
    if mid_zs:
        z_slice = round(float(np.mean(mid_zs)))
    elif (lmap > 0).any():
        zs = np.where((lmap > 0).any(axis=(0, 1)))[0]
        z_slice = int(np.median(zs))
    else:
        z_slice = nz // 2

    # In LPS: axis 0 is R->L (cols), axis 1 is A->P (rows). Transpose -> (Ny, Nx) = (Ant->Post, R->L).
    axial_ct = ct[:, :, z_slice].T
    axial_lmap = lmap[:, :, z_slice].T
    axial_u8 = _window_to_u8(axial_ct, -300.0, 700.0)
    ax_w = max(64, round(panel_height * ((nx * dx) / max(1.0, ny * dy))))
    ax_gray = cv2.resize(axial_u8, (ax_w, panel_height), interpolation=cv2.INTER_LINEAR)
    panel_axial = cv2.cvtColor(ax_gray, cv2.COLOR_GRAY2RGB)

    axial_labels: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for c, name in enumerate(LABELS):
        m = (axial_lmap == (c + 1)).astype(np.uint8)
        if not m.any():
            continue
        m_rs = cv2.resize(m, (ax_w, panel_height), interpolation=cv2.INTER_NEAREST)
        color = _rib_color_rgb(c)
        contours, _ = cv2.findContours(m_rs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_axial, contours, -1, color, 2)
        yy, xx = np.where(m_rs > 0)
        if len(xx) > 0:
            axial_labels.append((int(np.median(xx)), int(np.median(yy)), name, color))

    # --- Assemble 3-panel canvas with header banner ---
    header_h = 44
    gap = 6
    total_w = cor_w + gap + cor_w + gap + ax_w
    canvas_arr = np.full((header_h + panel_height, total_w, 3), 18, dtype=np.uint8)
    canvas_arr[header_h:, 0:cor_w] = panel_plain
    canvas_arr[header_h:, cor_w + gap : 2 * cor_w + gap] = panel_overlay
    canvas_arr[header_h:, 2 * cor_w + 2 * gap :] = panel_axial

    canvas = Image.fromarray(canvas_arr)
    draw = ImageDraw.Draw(canvas)

    # Banner summary
    orig_o = volume.audit.orientation_original or "?"
    z_ext = volume.audit.z_extent_mm or 0.0
    n_valid = int(volume.valid_channels.sum())
    banner = (
        f"{volume.ct_id} ({volume.internal_id}) | Orig:{orig_o}->LPS | "
        f"Shape:{ct.shape} | Spacing:({dx:.2f},{dy:.2f},{dz:.2f})mm | "
        f"Z:{z_ext:.0f}mm | TargetRibs:{n_valid}/20 | QA:{volume.audit.qa_status.upper()}"
    )
    draw.text((10, 6), banner, fill=(240, 240, 240))
    sub = (
        f"Panel 1: PA Coronal CT (Left=Patient R, Right=Patient L)   |   "
        f"Panel 2: 20-Ch Rib Outlines (R1-R10 cool, L1-L10 warm)   |   "
        f"Panel 3: Axial z={z_slice} (Bone Window [-300,700] HU)"
    )
    draw.text((10, 24), sub, fill=(180, 210, 255))

    # Side orientation markers on Panel 1 & Panel 3
    draw.text(
        (8, header_h + 8), "R", fill=(80, 230, 255), stroke_width=1, stroke_fill="black"
    )
    draw.text(
        (cor_w - 20, header_h + 8),
        "L",
        fill=(255, 160, 80),
        stroke_width=1,
        stroke_fill="black",
    )
    ax_x0 = 2 * cor_w + 2 * gap
    draw.text(
        (ax_x0 + 8, header_h + 8),
        "R (Ant)",
        fill=(80, 230, 255),
        stroke_width=1,
        stroke_fill="black",
    )
    draw.text(
        (ax_x0 + ax_w - 48, header_h + 8),
        "L (Ant)",
        fill=(255, 160, 80),
        stroke_width=1,
        stroke_fill="black",
    )

    # Draw rib text labels on Panel 2
    p2_x0 = cor_w + gap
    for cx, cy, name, color in label_centroids_2d:
        draw.text(
            (p2_x0 + cx, header_h + cy),
            name,
            fill=color,
            stroke_width=1,
            stroke_fill="black",
        )
    for cx, cy, name, color in axial_labels:
        draw.text(
            (ax_x0 + cx, header_h + cy),
            name,
            fill=color,
            stroke_width=1,
            stroke_fill="black",
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Leakage-Free 80/20 CT Train/Val Split & Manifest Serialization
# ---------------------------------------------------------------------------


def _load_vindr_ids(vindr_split_path: str | Path) -> set[str]:
    data = json.loads(Path(vindr_split_path).read_text(encoding="utf-8"))
    ids: set[str] = set()
    for part_ids in data.get("partitions", {}).values():
        ids.update(str(x) for x in part_ids)
    ids.update(str(x) for x in data.get("records", {}))
    return ids


def make_ct_split_manifest(
    records: Sequence[CaseAuditRecord | Mapping[str, Any]],
    *,
    seed: int = 42,
    val_fraction: float = 0.20,
    groups: Mapping[str, str] | None = None,
    vindr_split_path: str | Path | None = None,
    include_pending: bool = False,
) -> dict[str, Any]:
    """Create a deterministic, leakage-free 80/20 CT train/val split manifest.

    Follows RibMap-X Protocol v1.1:
    - Split is computed strictly at the CT/case (or verified patient group) level BEFORE
      rendering DRRs, so all DRRs rendered from one CT belong to one partition.
    - Locked default seed = 42, val_fraction = 0.20.
    - Matches VinDr split rule: sorted group IDs -> ``random.Random(seed).shuffle(units)``
      -> ``ceil(val_fraction * len(units))`` groups assigned to ``val``.
    - Excludes cases with ``qa_status == 'excluded'`` from train/val and records them
      explicitly in ``excluded``.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    rec_dicts = [
        r.to_dict() if isinstance(r, CaseAuditRecord) else dict(r) for r in records
    ]
    if not rec_dicts:
        raise ValueError("Cannot create CT split from empty record list")

    seen_ids: set[str] = set()
    eligible_ids: list[str] = []
    excluded_map: dict[str, list[str]] = {}

    for rec in rec_dicts:
        cid = str(rec["ct_id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate ct_id in records: {cid!r}")
        seen_ids.add(cid)
        status = rec.get("qa_status", "excluded")
        if status == "valid":
            eligible_ids.append(cid)
        elif status == "pending_full_volume_qc":
            if include_pending:
                eligible_ids.append(cid)
            else:
                excluded_map[cid] = ["pending_full_volume_qc"]
        else:
            excluded_map[cid] = list(rec.get("qa_reasons") or ["excluded"])

    if not eligible_ids:
        raise ValueError("No eligible CT cases remain after QA filtering")

    # Cross-dataset ID overlap audit against VinDr-RibCXR
    vindr_audit: dict[str, Any] = {
        "checked": False,
        "vindr_manifest_path": None,
        "overlapping_ids": [],
    }
    if vindr_split_path is not None and Path(vindr_split_path).is_file():
        vindr_ids = _load_vindr_ids(vindr_split_path)
        overlap = sorted(seen_ids & vindr_ids)
        vindr_audit = {
            "checked": True,
            "vindr_manifest_path": str(vindr_split_path),
            "vindr_id_count": len(vindr_ids),
            "overlapping_ids": overlap,
        }
        if overlap:
            raise ValueError(
                f"Cross-dataset ID leakage detected between RibSeg and VinDr-RibCXR: {overlap}"
            )

    if groups is not None:
        missing_groups = [cid for cid in eligible_ids if cid not in groups]
        if missing_groups:
            raise ValueError(
                f"Verified group map missing eligible CT IDs: {missing_groups[:5]}"
            )
        if any(
            not isinstance(groups[cid], str) or not groups[cid] for cid in eligible_ids
        ):
            raise ValueError("All group IDs must be non-empty strings")
        group_map = {
            cid: str(groups[cid]) for cid in sorted(eligible_ids, key=internal_ct_id)
        }
        grouping_mode = "verified_patient_or_case_group"
    else:
        group_map = {cid: cid for cid in sorted(eligible_ids, key=internal_ct_id)}
        grouping_mode = "ct_case_id_one_case_per_patient_ribfrac"

    units = sorted({group_map[cid] for cid in eligible_ids})
    if len(units) < 2:
        raise ValueError("Need at least 2 independent CT/patient groups to split 80/20")

    random.Random(seed).shuffle(units)
    n_val_groups = math.ceil(len(units) * val_fraction)
    if not 0 < n_val_groups < len(units):
        raise ValueError(
            f"Invalid validation group count {n_val_groups} for {len(units)} groups"
        )
    val_groups = set(units[:n_val_groups])

    train_ids = sorted(
        (cid for cid in eligible_ids if group_map[cid] not in val_groups),
        key=internal_ct_id,
    )
    val_ids = sorted(
        (cid for cid in eligible_ids if group_map[cid] in val_groups),
        key=internal_ct_id,
    )
    case_to_split = {
        **{cid: "train" for cid in train_ids},
        **{cid: "val" for cid in val_ids},
    }

    body: dict[str, Any] = {
        "version": 1,
        "dataset": "RibSeg_v2_RibFrac",
        "protocol_version": "1.1",
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "grouping": grouping_mode,
        "group_map": group_map,
        "group_map_sha256": _canonical_digest(group_map),
        "selection_rule": (
            "sorted unique group IDs, Python random.Random(seed).shuffle, "
            "ceil(val_fraction * group_count) assigned to val; "
            "all DRR views from one CT inherit its exact partition"
        ),
        "label_order": list(LABELS),
        "label_mapping_spec": {
            "scheme": "ribseg_v2_author_verified_l1_12_r13_24_to_r1_10_l1_10",
            "raw_to_target_channel": {
                str(k): v for k, v in sorted(RIBSEG_V2_TO_TARGET_CHANNEL.items())
            },
            "excluded_floating_ribs": {
                str(k): v for k, v in sorted(RIBSEG_V2_EXCLUDED_FLOATING_IDS.items())
            },
        },
        "vindr_cross_audit": vindr_audit,
        "counts": {
            "total_catalog": len(seen_ids),
            "eligible": len(eligible_ids),
            "train": len(train_ids),
            "val": len(val_ids),
            "excluded": len(excluded_map),
            "unique_groups": len(units),
        },
        "partitions": {
            "train": train_ids,
            "val": val_ids,
        },
        "excluded": {
            cid: excluded_map[cid] for cid in sorted(excluded_map, key=internal_ct_id)
        },
        "case_to_split": case_to_split,
    }
    return {**body, "sha256": _canonical_digest(body)}


def validate_ct_split_manifest(
    split_manifest: Mapping[str, Any],
    records: Sequence[CaseAuditRecord | Mapping[str, Any]] | None = None,
    *,
    groups: Mapping[str, str] | None = None,
) -> None:
    """Verify split manifest integrity hash, counts, disjointness, and zero CT/group leakage."""
    if "sha256" not in split_manifest:
        raise ValueError("Split manifest missing sha256 field")
    body = {k: v for k, v in split_manifest.items() if k != "sha256"}
    expected_sha = _canonical_digest(body)
    if split_manifest["sha256"] != expected_sha:
        raise ValueError("Split manifest sha256 mismatch (manifest may be tampered)")

    label_order = split_manifest.get("label_order")
    if not isinstance(label_order, list) or tuple(label_order) != LABELS:
        raise ValueError(
            "Split manifest label_order does not match locked R1..R10, L1..L10"
        )

    raw_val_fraction = split_manifest.get("val_fraction", -1.0)
    if isinstance(raw_val_fraction, bool) or not isinstance(
        raw_val_fraction, (int, float)
    ):
        raise TypeError(f"Invalid split val_fraction type: {raw_val_fraction!r}")
    val_fraction = float(raw_val_fraction)
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"Invalid split val_fraction: {val_fraction}")

    partitions = split_manifest.get("partitions", {})
    if not isinstance(partitions, Mapping) or set(partitions) != {"train", "val"}:
        got = (
            set(partitions)
            if isinstance(partitions, Mapping)
            else type(partitions).__name__
        )
        raise ValueError(f"Expected partitions {{'train', 'val'}}, got {got}")

    if not isinstance(partitions["train"], list) or not isinstance(
        partitions["val"], list
    ):
        raise TypeError("Split manifest partitions 'train' and 'val' must be lists")

    train_list = list(partitions["train"])
    val_list = list(partitions["val"])
    if not train_list or not val_list:
        raise ValueError(
            "Split manifest partitions 'train' and 'val' must both be non-empty"
        )
    if not all(
        isinstance(cid, str) and bool(cid.strip()) for cid in (*train_list, *val_list)
    ):
        raise ValueError(
            "Split manifest partition CT IDs must all be non-empty strings"
        )
    if len(set(train_list)) != len(train_list) or len(set(val_list)) != len(val_list):
        raise ValueError("Duplicate CT IDs within a split partition")

    train_set, val_set = set(train_list), set(val_list)
    if train_set & val_set:
        raise ValueError(
            f"CT leakage between train and val: {sorted(train_set & val_set)}"
        )

    excluded_raw = split_manifest.get("excluded", {})
    if not isinstance(excluded_raw, Mapping):
        raise TypeError("Split manifest 'excluded' field must be a mapping")
    if not all(isinstance(cid, str) and bool(cid.strip()) for cid in excluded_raw):
        raise ValueError("Split manifest excluded CT IDs must be non-empty strings")
    excluded_set = set(excluded_raw.keys())
    if (train_set | val_set) & excluded_set:
        raise ValueError("Excluded CT case also appears in train/val partition")

    stored_group_map = split_manifest.get("group_map")
    if not isinstance(stored_group_map, Mapping):
        raise TypeError("Split manifest 'group_map' field must be a mapping")
    if "group_map_sha256" in split_manifest and (
        split_manifest["group_map_sha256"] != _canonical_digest(stored_group_map)
    ):
        raise ValueError("group_map_sha256 does not match group_map")

    group_map = groups if groups is not None else stored_group_map
    if not isinstance(group_map, Mapping):
        raise TypeError("group_map must be a mapping")
    missing_in_group_map = (train_set | val_set) - set(group_map)
    if missing_in_group_map:
        raise ValueError(
            f"group_map missing split CT IDs: {sorted(missing_in_group_map)[:5]}"
        )
    if groups is None:
        extra_in_group_map = set(stored_group_map) - (train_set | val_set)
        if extra_in_group_map:
            raise ValueError(
                f"group_map contains CT IDs outside split partitions: "
                f"{sorted(extra_in_group_map)[:5]}"
            )
    if any(
        not isinstance(group_map[cid], str) or not group_map[cid].strip()
        for cid in (train_set | val_set)
    ):
        raise ValueError("All group_map values must be non-empty strings")
    train_groups = {group_map[cid] for cid in train_set}
    val_groups = {group_map[cid] for cid in val_set}
    if train_groups & val_groups:
        raise ValueError(
            f"Patient/group leakage across train and val: {sorted(train_groups & val_groups)}"
        )
    unique_group_count = len(train_groups | val_groups)

    expected_counts = {
        "total_catalog": len(train_set) + len(val_set) + len(excluded_set),
        "eligible": len(train_set) + len(val_set),
        "train": len(train_set),
        "val": len(val_set),
        "excluded": len(excluded_set),
        "unique_groups": unique_group_count,
    }
    raw_counts = split_manifest.get("counts")
    if (
        not isinstance(raw_counts, Mapping)
        or not all(type(v) is int for v in raw_counts.values())
        or raw_counts != expected_counts
    ):
        raise ValueError(
            f"Split manifest counts inconsistent: got {raw_counts}, "
            f"expected {expected_counts}"
        )

    case_to_split = split_manifest.get("case_to_split", {})
    expected_map = {
        **{cid: "train" for cid in train_list},
        **{cid: "val" for cid in val_list},
    }
    if case_to_split != expected_map:
        raise ValueError("case_to_split lookup is inconsistent with partitions")

    if records is not None:
        effective_groups = groups
        if (
            effective_groups is None
            and split_manifest.get("grouping") == "verified_patient_or_case_group"
        ):
            effective_groups = stored_group_map
        rec_dicts = [
            r.to_dict() if isinstance(r, CaseAuditRecord) else dict(r) for r in records
        ]
        pending_in_split = any(
            r.get("qa_status") == "pending_full_volume_qc"
            and str(r["ct_id"]) in (train_set | val_set)
            for r in rec_dicts
        )
        recomputed = make_ct_split_manifest(
            rec_dicts,
            seed=int(split_manifest["seed"]),
            val_fraction=val_fraction,
            groups=effective_groups,
            vindr_split_path=split_manifest.get("vindr_cross_audit", {}).get(
                "vindr_manifest_path"
            ),
            include_pending=pending_in_split,
        )
        if dict(split_manifest) != recomputed:
            raise ValueError("Split manifest differs from recomputed records/config")


def freeze_ct_split_manifest(
    path: str | Path, expected: Mapping[str, Any]
) -> dict[str, Any]:
    """Write an immutable frozen split manifest; refuse overwrite if an existing split differs."""
    validate_ct_split_manifest(expected)
    target = Path(path)
    if target.exists():
        actual = json.loads(target.read_text(encoding="utf-8"))
        if actual != dict(expected):
            raise ValueError(
                f"Frozen CT split at {target} differs from expected split; refusing overwrite"
            )
        return actual
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(dict(expected), handle, indent=2)
    return dict(expected)


def assign_drr_views_to_split(ct_id: str, split_manifest: Mapping[str, Any]) -> str:
    """Return the immutable partition ('train' or 'val') for all DRR views derived from ct_id."""
    validate_ct_split_manifest(split_manifest)
    case_to_split = split_manifest["case_to_split"]
    if ct_id not in case_to_split:
        raise KeyError(f"CT {ct_id!r} is excluded or absent from frozen split manifest")
    return str(case_to_split[ct_id])


def verify_no_ct_split_leakage(
    drr_records: Sequence[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
) -> None:
    """Verify Task 2 DRR view records have zero CT or patient-group leakage across splits."""
    validate_ct_split_manifest(split_manifest)
    group_map = split_manifest.get("group_map", {})
    ct_splits: dict[str, set[str]] = {}
    group_splits: dict[str, set[str]] = {}

    for rec in drr_records:
        cid = str(rec["ct_id"])
        split = str(rec["split"])
        expected_split = split_manifest["case_to_split"].get(cid)
        if expected_split is None:
            raise ValueError(f"DRR record references excluded/unknown CT: {cid!r}")
        if split != expected_split:
            raise ValueError(
                f"DRR view for {cid!r} assigned to {split!r}, expected {expected_split!r}"
            )
        ct_splits.setdefault(cid, set()).add(split)
        gid = str(group_map.get(cid, cid))
        group_splits.setdefault(gid, set()).add(split)

    leaked_cts = [cid for cid, sp in ct_splits.items() if len(sp) > 1]
    if leaked_cts:
        raise ValueError(f"CT split leakage detected across DRR views: {leaked_cts}")
    leaked_groups = [gid for gid, sp in group_splits.items() if len(sp) > 1]
    if leaked_groups:
        raise ValueError(
            f"Group split leakage detected across DRR views: {leaked_groups}"
        )


def write_ct_manifest(
    path: str | Path,
    records: Sequence[CaseAuditRecord | Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    *,
    dataset_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``data/processed/ribseg_ct_manifest.json`` with per-CT metadata, QA, and checksums."""
    validate_ct_split_manifest(split_manifest)
    if not records:
        raise ValueError("Cannot write CT manifest from empty record list")
    case_to_split = split_manifest["case_to_split"]
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    status_counts: dict[str, int] = {}
    audit_level_counts: dict[str, int] = {}

    for rec in records:
        if isinstance(rec, CaseAuditRecord):
            d = rec.to_dict()
        elif isinstance(rec, Mapping):
            d = dict(rec)
        else:
            raise TypeError(
                "Each CT manifest record must be a CaseAuditRecord or mapping"
            )
        cid = d.get("ct_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"CT manifest record missing valid string ct_id: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate ct_id in CT manifest records: {cid!r}")
        seen_ids.add(cid)
        st = d.get("qa_status")
        if not isinstance(st, str) or st not in VALID_CT_QA_STATUSES:
            raise ValueError(
                f"Invalid qa_status {st!r} for CT {cid!r}; "
                f"expected one of {sorted(VALID_CT_QA_STATUSES)}"
            )
        al = d.get("audit_level")
        if not isinstance(al, str) or al not in VALID_CT_AUDIT_LEVELS:
            raise ValueError(
                f"Invalid audit_level {al!r} for CT {cid!r}; "
                f"expected one of {sorted(VALID_CT_AUDIT_LEVELS)}"
            )
        frozen_partition = case_to_split.get(cid)
        if st == "excluded":
            d["split"] = None
            if frozen_partition is not None:
                warnings = list(d.get("qa_warnings") or [])
                warn = f"excluded_after_split_freeze:{frozen_partition}"
                if warn not in warnings:
                    warnings.append(warn)
                d["qa_warnings"] = warnings
        else:
            d["split"] = frozen_partition
        entries.append(d)
        status_counts[st] = status_counts.get(st, 0) + 1
        audit_level_counts[al] = audit_level_counts.get(al, 0) + 1

    entries.sort(key=lambda item: internal_ct_id(str(item["ct_id"])))
    body: dict[str, Any] = {
        "version": 1,
        "dataset": "RibSeg_v2_RibFrac",
        "protocol_version": "1.1",
        "license": "CC-BY-NC-4.0 (non-commercial research only)",
        "target_orientation": "LPS",
        "label_order": list(LABELS),
        "label_mapping": {
            "scheme": "ribseg_v2_author_verified_l1_12_r13_24_to_r1_10_l1_10",
            "raw_labels_1_to_12": "L1..L12 (Patient Left, LPS_x > 0, RAS_x < 0)",
            "raw_labels_13_to_24": "R1..R12 (Patient Right, LPS_x < 0, RAS_x > 0)",
            "target_channels_0_to_9": "R1..R10 <- raw 13..22",
            "target_channels_10_to_19": "L1..L10 <- raw 1..10",
            "excluded_floating_ribs": ["L11 (11)", "L12 (12)", "R11 (23)", "R12 (24)"],
        },
        "split_sha256": split_manifest["sha256"],
        "split_counts": dict(split_manifest["counts"]),
        "qa_status_counts": status_counts,
        "audit_level_counts": audit_level_counts,
        "dataset_info": dict(dataset_info) if dataset_info else {},
        "cases": entries,
    }
    manifest = {**body, "sha256": _canonical_digest(body)}
    validate_ct_manifest(manifest, split_manifest=split_manifest)
    _atomic_write_bytes(Path(path), json.dumps(manifest, indent=2).encode("utf-8"))
    return manifest


def validate_ct_manifest(
    ct_manifest: Mapping[str, Any],
    *,
    split_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Verify ``ribseg_ct_manifest.json`` SHA-256 integrity, counts, and split linkage."""
    if "sha256" not in ct_manifest:
        raise ValueError("CT manifest missing sha256 field")
    body = {k: v for k, v in ct_manifest.items() if k != "sha256"}
    if ct_manifest["sha256"] != _canonical_digest(body):
        raise ValueError("CT manifest sha256 mismatch (manifest may be tampered)")
    label_order = ct_manifest.get("label_order")
    if not isinstance(label_order, list) or tuple(label_order) != LABELS:
        raise ValueError(
            "CT manifest label_order does not match locked R1..R10, L1..L10"
        )
    cases = ct_manifest.get("cases")
    if not isinstance(cases, list):
        raise TypeError("CT manifest missing cases list")
    if not cases:
        raise ValueError("CT manifest cases list must not be empty")
    seen: set[str] = set()
    status_counts: dict[str, int] = {}
    audit_counts: dict[str, int] = {}
    valid_splits = {None, "train", "val"}
    for case in cases:
        if not isinstance(case, Mapping):
            raise TypeError("Each entry in CT manifest cases must be a mapping")
        cid = case.get("ct_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"CT manifest case missing valid string ct_id: {cid!r}")
        if cid in seen:
            raise ValueError(f"Duplicate ct_id in CT manifest: {cid!r}")
        seen.add(cid)
        st = case.get("qa_status")
        if not isinstance(st, str) or st not in VALID_CT_QA_STATUSES:
            raise ValueError(
                f"CT manifest case {cid!r} has invalid qa_status {st!r}; "
                f"expected one of {sorted(VALID_CT_QA_STATUSES)}"
            )
        al = case.get("audit_level")
        if not isinstance(al, str) or al not in VALID_CT_AUDIT_LEVELS:
            raise ValueError(
                f"CT manifest case {cid!r} has invalid audit_level {al!r}; "
                f"expected one of {sorted(VALID_CT_AUDIT_LEVELS)}"
            )
        case_split = case.get("split")
        if case_split not in valid_splits:
            raise ValueError(
                f"CT manifest case {cid!r} has invalid split {case_split!r}; "
                "expected 'train', 'val', or None"
            )
        if st == "excluded" and case_split is not None:
            raise ValueError(
                f"Excluded CT {cid!r} in CT manifest must have split=None, "
                f"got {case_split!r}"
            )
        status_counts[st] = status_counts.get(st, 0) + 1
        audit_counts[al] = audit_counts.get(al, 0) + 1
    raw_status_counts = ct_manifest.get("qa_status_counts")
    if (
        not isinstance(raw_status_counts, Mapping)
        or not all(type(v) is int for v in raw_status_counts.values())
        or raw_status_counts != status_counts
    ):
        raise ValueError("CT manifest qa_status_counts inconsistent with cases")
    raw_audit_counts = ct_manifest.get("audit_level_counts")
    if (
        not isinstance(raw_audit_counts, Mapping)
        or not all(type(v) is int for v in raw_audit_counts.values())
        or raw_audit_counts != audit_counts
    ):
        raise ValueError("CT manifest audit_level_counts inconsistent with cases")
    if split_manifest is not None:
        validate_ct_split_manifest(split_manifest)
        if ct_manifest.get("split_sha256") != split_manifest["sha256"]:
            raise ValueError("ct_manifest split_sha256 does not match split_manifest")
        raw_split_counts = ct_manifest.get("split_counts")
        if (
            not isinstance(raw_split_counts, Mapping)
            or not all(type(v) is int for v in raw_split_counts.values())
            or raw_split_counts != split_manifest["counts"]
        ):
            raise ValueError(
                "ct_manifest split_counts does not match split_manifest counts"
            )
        case_to_split = split_manifest["case_to_split"]
        split_catalog = set(case_to_split) | set(split_manifest.get("excluded", {}))
        missing_in_manifest = sorted(split_catalog - seen)
        if missing_in_manifest:
            raise ValueError(
                f"CT manifest missing {len(missing_in_manifest)} case(s) from "
                f"split_manifest: {missing_in_manifest[:5]}"
            )
        extra_in_manifest = sorted(seen - split_catalog)
        if extra_in_manifest:
            raise ValueError(
                f"CT manifest contains {len(extra_in_manifest)} unknown case(s) "
                f"not present in split_manifest: {extra_in_manifest[:5]}"
            )
        for case in cases:
            cid = str(case["ct_id"])
            st = str(case["qa_status"])
            if st != "excluded":
                expected_split = case_to_split.get(cid)
                if case.get("split") != expected_split:
                    raise ValueError(
                        f"CT manifest case {cid!r} has split={case.get('split')!r}, "
                        f"expected {expected_split!r} from split_manifest"
                    )


# ---------------------------------------------------------------------------
# Unified Task-2 Loading API
# ---------------------------------------------------------------------------


def load_ct_and_rib_masks(
    ct_source: VolumeSource,
    seg_source: VolumeSource,
    ct_id: str,
    *,
    qa_config: QAConfig | None = None,
    author_errata: Mapping[str, Mapping[str, Any]] | None = None,
    require_valid_qa: bool = True,
    split: str | None = None,
) -> RibSegVolume:
    """Load one CT volume and its 20 mapped rib masks in canonical LPS for Task 2.

    Raises ``ValueError`` if volume geometry/parsing fails or if ``require_valid_qa=True``
    and the volume fails QA checks.
    """
    record, volume = audit_case(
        ct_source,
        seg_source,
        ct_id,
        qa_config=qa_config,
        author_errata=author_errata,
        split=split,
    )
    if volume is None:
        raise ValueError(
            f"Failed to load CT/label pair for {ct_id!r}: {record.qa_reasons}"
        )
    if require_valid_qa and record.qa_status != "valid":
        raise ValueError(
            f"CT {ct_id!r} failed QA ({record.qa_status}): {record.qa_reasons}"
        )
    return volume


class RibSegCTDataset:
    """Split-aware, leakage-guarded CT volume loader for Task 2 DRR generation."""

    def __init__(
        self,
        ct_source: VolumeSource,
        seg_source: VolumeSource,
        split_manifest: Mapping[str, Any],
        split: str,
        *,
        ct_manifest: Mapping[str, Any] | None = None,
        qa_config: QAConfig | None = None,
        author_errata: Mapping[str, Mapping[str, Any]] | None = None,
        require_valid_qa: bool = True,
    ):
        validate_ct_split_manifest(split_manifest)
        if split not in {"train", "val"}:
            raise ValueError(f"Unknown CT split {split!r}; expected 'train' or 'val'")

        excluded_in_manifest: set[str] = set()
        if ct_manifest is not None:
            validate_ct_manifest(ct_manifest, split_manifest=split_manifest)
            for case in ct_manifest.get("cases", []):
                if case.get("qa_status") == "excluded":
                    excluded_in_manifest.add(str(case["ct_id"]))

        self.ct_source = ct_source
        self.seg_source = seg_source
        self.split_manifest = dict(split_manifest)
        self.split = split
        self.qa_config = qa_config or QAConfig()
        self.author_errata = author_errata
        self.require_valid_qa = require_valid_qa
        self.split_sha256: str = str(split_manifest["sha256"])

        partition_ids = [
            cid
            for cid in split_manifest["partitions"][split]
            if cid not in excluded_in_manifest
        ]
        if not partition_ids:
            raise ValueError(
                f"No eligible CT cases remain in split {split!r} after QA filtering"
            )
        # Verify every selected CT is actually available in both sources
        missing_ct = [cid for cid in partition_ids if not ct_source.has_case(cid)]
        missing_seg = [cid for cid in partition_ids if not seg_source.has_case(cid)]
        if missing_ct or missing_seg:
            raise FileNotFoundError(
                f"Sources missing cases for split {split!r}: "
                f"missing_ct={missing_ct[:5]}, missing_seg={missing_seg[:5]}"
            )
        self.case_ids: list[str] = partition_ids

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int) -> RibSegVolume:
        cid = self.case_ids[index]
        return self.load_by_id(cid)

    def load_by_id(self, ct_id: str) -> RibSegVolume:
        if ct_id not in self.case_ids:
            raise KeyError(
                f"CT {ct_id!r} does not belong to split {self.split!r} of this dataset"
            )
        return load_ct_and_rib_masks(
            self.ct_source,
            self.seg_source,
            ct_id,
            qa_config=self.qa_config,
            author_errata=self.author_errata,
            require_valid_qa=self.require_valid_qa,
            split=self.split,
        )
