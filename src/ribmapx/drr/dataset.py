"""DRR dataset export, SHA-256 checksummed manifest, anti-leakage checks, and S1 Dataset.

Conforms strictly to RibMap-X Experiment Protocol v1.1 (§2, §3, §4):
- Exports rendered PA DRRs as lossless 16-bit grayscale PNGs (``uint16``, MONOCHROME2)
  and 20 independent binary rib channels as compressed ``.npz`` archives (zero argmax).
- Enforces CT-level and patient-group anti-leakage against Task 1's frozen split manifest
  (``data/splits/ribseg_ct_v1.json``) before writing or loading any DRR dataset.
- Provides ``DRRSegmentationDataset`` implementing the exact ``VinDrDataset`` / ``Trainer``
  tensor contract and sharing ``ribmapx.preprocessing.vindr.preprocess`` verbatim for
  100% S0/S1 preprocessing parity.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ribmapx.drr.renderer import (
    RENDERER_VERSION,
    DRRCameraConfig,
    DRRRenderResult,
    _canonical_digest,
    validate_view_id,
)
from ribmapx.drr.ribseg_data import (
    LABELS,
    assign_drr_views_to_split,
    internal_ct_id,
    validate_ct_split_manifest,
    verify_no_ct_split_leakage,
)
from ribmapx.preprocessing.vindr import collate_vindr, preprocess

collate_drr = collate_vindr
_VALID_QA_STATUSES: frozenset[str] = frozenset({"valid", "excluded"})
_SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
# Local (--qa-samples 8) and HPC (--qa-samples 0, vindr_cross_audit.checked=True) locked v1 split
# hashes share identical 517 train / 130 val / 13 excluded partitions (core_sha256 = a92c5232...).
_LOCKED_V1_EQUIVALENT_SPLIT_SHAS: frozenset[str] = frozenset(
    {
        "96c4b038c9ae30717e1ccab9ee302525f81316813a678edb0972fcdcf0c8a9de",
        "c6d48e849383e277b4e3da1ac0932c4f9bfe871c7c7e0710cd00c6863584e1d4",
    }
)


def _safe_relpath(relpath: str) -> str:
    norm = relpath.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or ".." in p.parts or ":" in norm:
        raise ValueError(f"Unsafe relative DRR path: {relpath!r}")
    return p.as_posix()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _encode_uint16_png_bytes(img_u16: np.ndarray) -> bytes:
    if img_u16.ndim != 2 or img_u16.dtype != np.uint16:
        raise ValueError(
            f"Expected 2D uint16 DRR image, got shape={img_u16.shape}, dtype={img_u16.dtype}"
        )
    buf = io.BytesIO()
    # PIL handles 2D uint16 natively as lossless 16-bit grayscale PNG ("I;16").
    Image.fromarray(img_u16).save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _encode_masks_npz_bytes(masks: np.ndarray, valid_channels: np.ndarray) -> bytes:
    if masks.ndim != 3 or masks.shape[0] != len(LABELS):
        raise ValueError(f"Expected masks shape (20, H, W), got {masks.shape}")
    masks_u8 = np.asarray(masks, dtype=np.uint8)
    if not np.isin(masks_u8, (0, 1)).all():
        raise ValueError("DRR masks must be strictly binary {0, 1}")
    valid_b = np.asarray(valid_channels, dtype=bool)
    if valid_b.shape != (len(LABELS),):
        raise ValueError(f"Expected valid_channels shape (20,), got {valid_b.shape}")
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        masks=masks_u8,
        valid_channels=valid_b,
        label_order=np.asarray(LABELS),
    )
    return buf.getvalue()


def export_drr_sample(
    result: DRRRenderResult,
    output_root: str | Path,
    *,
    split_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write 16-bit PA DRR PNG and 20-channel compressed NPZ masks with SHA-256."""
    root = Path(output_root).resolve()
    if split_manifest is not None:
        assigned_split = assign_drr_views_to_split(result.ct_id, split_manifest)
        if result.split is not None and result.split != assigned_split:
            raise ValueError(
                f"Split mismatch for {result.ct_id!r}: result.split={result.split!r} "
                f"!= frozen split={assigned_split!r}"
            )
        split = assigned_split
    else:
        if result.split not in {"train", "val"}:
            raise ValueError(
                f"DRR export requires split in {{'train', 'val'}}, got {result.split!r}"
            )
        split = result.split

    validate_view_id(result.view_id)
    if not isinstance(result.internal_id, str) or not _SAFE_ID_TOKEN_RE.fullmatch(
        result.internal_id
    ):
        raise ValueError(
            f"internal_id must be a safe filename token, got {result.internal_id!r}"
        )

    sample_id = result.sample_id
    img_rel = _safe_relpath(f"images/{split}/{sample_id}.png")
    mask_rel = _safe_relpath(f"masks/{split}/{sample_id}_masks.npz")

    img_bytes = _encode_uint16_png_bytes(result.drr_uint16)
    mask_bytes = _encode_masks_npz_bytes(result.masks, result.valid_channels)

    img_path = (root / img_rel).resolve()
    mask_path = (root / mask_rel).resolve()
    if not img_path.is_relative_to(root) or not mask_path.is_relative_to(root):
        raise ValueError("Resolved export path escapes output_root")

    _atomic_write_bytes(img_path, img_bytes)
    _atomic_write_bytes(mask_path, mask_bytes)

    img_sha = hashlib.sha256(img_bytes).hexdigest()
    mask_sha = hashlib.sha256(mask_bytes).hexdigest()
    valid_list = [bool(v) for v in result.valid_channels]
    present_labels = [LABELS[c] for c, v in enumerate(valid_list) if v]

    return {
        "sample_id": sample_id,
        "ct_id": result.ct_id,
        "internal_id": result.internal_id,
        "view_id": result.view_id,
        "split": split,
        "qa_status": result.qa_status,
        "qa_reasons": list(result.qa_reasons),
        "qa_warnings": list(result.qa_warnings),
        "image_relpath": img_rel,
        "mask_relpath": mask_rel,
        "image_sha256": img_sha,
        "mask_sha256": mask_sha,
        "image_size_bytes": len(img_bytes),
        "mask_size_bytes": len(mask_bytes),
        "ct_sha256": result.ct_sha256,
        "seg_sha256": result.seg_sha256,
        "uint16_scale_max": round(float(result.uint16_scale_max), 6),
        "shape_hw": [int(result.drr_uint16.shape[0]), int(result.drr_uint16.shape[1])],
        "valid_channels": valid_list,
        "valid_rib_count": len(present_labels),
        "present_labels": present_labels,
        "camera_angles_deg": {
            "yaw": result.camera_config.yaw_deg,
            "pitch": result.camera_config.pitch_deg,
            "roll": result.camera_config.roll_deg,
        },
        "effective_geometry": result.effective_geometry,
        "overlap_stats": result.overlap_stats,
        "qa_checks": result.qa_checks,
        "rendered_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }


def can_resume_existing_record(
    record: Mapping[str, Any],
    output_root: str | Path,
) -> bool:
    """Return True if an exported DRR record's PNG and NPZ exist and match recorded SHA-256."""
    root = Path(output_root).resolve()
    try:
        img_rel = _safe_relpath(str(record["image_relpath"]))
        mask_rel = _safe_relpath(str(record["mask_relpath"]))
        img_path = (root / img_rel).resolve()
        mask_path = (root / mask_rel).resolve()
        if not img_path.is_relative_to(root) or not mask_path.is_relative_to(root):
            return False
        if not img_path.is_file() or not mask_path.is_file():
            return False
        if _sha256_file(img_path) != str(record["image_sha256"]):
            return False
        return _sha256_file(mask_path) == str(record["mask_sha256"])
    except (KeyError, ValueError, OSError):
        return False


def load_resumable_drr_records(
    manifest_path: str | Path,
    output_root: str | Path,
    camera_config: DRRCameraConfig,
    split_manifest: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load verified resumable sample records from a previous DRR manifest.

    Only reuses records if the previous manifest has matching ``camera_config_sha256``,
    matching ``ct_split_sha256``, and every referenced PNG & NPZ matches its SHA-256 on disk.
    """
    mpath = Path(manifest_path)
    if not mpath.is_file():
        return {}
    try:
        existing = json.loads(mpath.read_text(encoding="utf-8"))
        validate_drr_manifest(existing, split_manifest=split_manifest)
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, OSError):
        return {}
    if existing.get("camera_config_sha256") != camera_config.sha256():
        return {}
    if existing.get("renderer_version") != RENDERER_VERSION:
        return {}
    reusable: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in existing.get("samples", []):
        if can_resume_existing_record(rec, output_root):
            reusable[(str(rec["ct_id"]), str(rec["view_id"]))] = dict(rec)
    return reusable


def build_drr_manifest(
    records: Sequence[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    camera_config: DRRCameraConfig,
    *,
    ct_manifest_sha256: str | None = None,
    experiment_stage: str = "SEG-S1-DRR-PRETRAIN",
    renderer_version: str = RENDERER_VERSION,
    dataset_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical SHA-256-sealed DRR manifest with strict CT-level anti-leakage checks."""
    validate_ct_split_manifest(split_manifest)
    if not isinstance(renderer_version, str) or not renderer_version:
        raise ValueError("renderer_version must be a non-empty string")
    sample_list = [dict(r) for r in records]
    seen_sample_ids: set[str] = set()
    for rec in sample_list:
        sid = str(rec["sample_id"])
        if sid in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id in DRR records: {sid!r}")
        seen_sample_ids.add(sid)

    # Enforce strict CT-level & patient-group anti-leakage against frozen CT split
    verify_no_ct_split_leakage(sample_list, split_manifest)

    sample_list.sort(key=lambda r: (internal_ct_id(str(r["ct_id"])), str(r["view_id"])))

    train_valid: list[str] = []
    val_valid: list[str] = []
    excluded_samples: dict[str, list[str]] = {}
    qa_counts: dict[str, int] = {}
    unique_cts_valid: set[str] = set()
    overlap_pixels: list[int] = []
    overlap_fracs: list[float] = []

    for rec in sample_list:
        sid = str(rec["sample_id"])
        st = str(rec.get("qa_status", "excluded"))
        if st not in _VALID_QA_STATUSES:
            raise ValueError(
                f"Invalid qa_status {st!r} for DRR sample {sid!r}; "
                f"expected one of {sorted(_VALID_QA_STATUSES)}"
            )
        qa_counts[st] = qa_counts.get(st, 0) + 1
        if st == "valid":
            unique_cts_valid.add(str(rec["ct_id"]))
            if rec["split"] == "train":
                train_valid.append(sid)
            elif rec["split"] == "val":
                val_valid.append(sid)
            else:
                raise ValueError(f"Unexpected DRR split {rec['split']!r} for {sid!r}")
            ov = rec.get("overlap_stats", {})
            if "overlap_pixel_count" in ov:
                overlap_pixels.append(int(ov["overlap_pixel_count"]))
            if "overlap_fraction_of_union" in ov:
                overlap_fracs.append(float(ov["overlap_fraction_of_union"]))
        else:
            excluded_samples[sid] = list(rec.get("qa_reasons") or ["excluded"])

    body: dict[str, Any] = {
        "version": 1,
        "dataset": "RibSeg_v2_PA_DRR",
        "protocol_version": "1.1",
        "experiment_stage": experiment_stage,
        "renderer_version": renderer_version,
        "license": "CC-BY-NC-4.0 (derived from RibSeg v2 & RibFrac; non-commercial research only)",
        "label_order": list(LABELS),
        "mask_format": "20_independent_binary_channels_uint8_npz_no_argmax",
        "image_format": "16bit_grayscale_png_monochrome2_beer_lambert_log_attenuation",
        "ct_split_sha256": str(split_manifest["sha256"]),
        "ct_manifest_sha256": ct_manifest_sha256,
        "camera_config": camera_config.to_dict(),
        "camera_config_sha256": camera_config.sha256(),
        "counts": {
            "total_rendered": len(sample_list),
            "valid": len(train_valid) + len(val_valid),
            "excluded": len(excluded_samples),
            "train_valid": len(train_valid),
            "val_valid": len(val_valid),
            "unique_valid_cts": len(unique_cts_valid),
        },
        "qa_status_counts": qa_counts,
        "overlap_summary": {
            "mean_overlap_pixels": round(float(np.mean(overlap_pixels)), 1)
            if overlap_pixels
            else 0.0,
            "min_overlap_pixels": int(min(overlap_pixels)) if overlap_pixels else 0,
            "mean_overlap_fraction": round(float(np.mean(overlap_fracs)), 4)
            if overlap_fracs
            else 0.0,
        },
        "partitions": {
            "train": train_valid,
            "val": val_valid,
        },
        "excluded_samples": excluded_samples,
        "dataset_info": dict(dataset_info) if dataset_info else {},
        "samples": sample_list,
    }
    return {**body, "sha256": _canonical_digest(body)}


def write_drr_manifest(
    path: str | Path,
    records: Sequence[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    camera_config: DRRCameraConfig,
    *,
    ct_manifest_sha256: str | None = None,
    experiment_stage: str = "SEG-S1-DRR-PRETRAIN",
    dataset_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and atomically write ``drr_manifest.json``."""
    manifest = build_drr_manifest(
        records,
        split_manifest,
        camera_config,
        ct_manifest_sha256=ct_manifest_sha256,
        experiment_stage=experiment_stage,
        dataset_info=dataset_info,
    )
    target = Path(path)
    _atomic_write_bytes(target, json.dumps(manifest, indent=2).encode("utf-8"))
    return manifest


def merge_drr_manifests(
    shard_manifests: Sequence[Mapping[str, Any] | str | Path],
    split_manifest: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    verify_file_checksums: bool = False,
) -> dict[str, Any]:
    """Merge validated HPC shard DRR manifests into one unified SHA-256-sealed manifest."""
    if not shard_manifests:
        raise ValueError("At least one shard manifest is required to merge")
    validate_ct_split_manifest(split_manifest)

    loaded: list[dict[str, Any]] = []
    for item in shard_manifests:
        if isinstance(item, (str, Path)):
            loaded.append(json.loads(Path(item).read_text(encoding="utf-8")))
        else:
            loaded.append(dict(item))

    first = loaded[0]
    validate_drr_manifest(first, split_manifest=split_manifest)
    camera_cfg = DRRCameraConfig.from_mapping(first["camera_config"])
    expected_cam_sha = camera_cfg.sha256()
    expected_stage = str(first.get("experiment_stage", "SEG-S1-DRR-PRETRAIN"))
    expected_renderer = str(first["renderer_version"])
    ct_manifest_sha = first.get("ct_manifest_sha256")

    all_records: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    shard_summaries: list[dict[str, Any]] = []
    for idx, sm in enumerate(loaded):
        validate_drr_manifest(sm, split_manifest=split_manifest)
        if sm["camera_config_sha256"] != expected_cam_sha:
            raise ValueError(
                f"Shard {idx} camera_config_sha256 mismatch: "
                f"{sm['camera_config_sha256']} != {expected_cam_sha}"
            )
        if sm["renderer_version"] != expected_renderer:
            raise ValueError(
                f"Shard {idx} renderer_version mismatch: "
                f"{sm['renderer_version']!r} != {expected_renderer!r}"
            )
        if sm.get("experiment_stage", "SEG-S1-DRR-PRETRAIN") != expected_stage:
            raise ValueError(f"Shard {idx} experiment_stage mismatch")
        if sm.get("ct_manifest_sha256") != ct_manifest_sha:
            raise ValueError(
                f"Shard {idx} ct_manifest_sha256 mismatch: "
                f"{sm.get('ct_manifest_sha256')!r} != {ct_manifest_sha!r}"
            )
        for rec in sm["samples"]:
            sid = str(rec["sample_id"])
            if sid in seen_sids:
                raise ValueError(f"Duplicate sample_id across shards: {sid!r}")
            seen_sids.add(sid)
            all_records.append(dict(rec))
        shard_summaries.append(
            {
                "shard_sha256": sm["sha256"],
                "counts": sm["counts"],
                "dataset_info": sm.get("dataset_info", {}),
            }
        )

    merged_info = {
        "source_mode": "merged_shards",
        "merged_shard_count": len(loaded),
        "shards": shard_summaries,
    }
    merged = build_drr_manifest(
        all_records,
        split_manifest,
        camera_cfg,
        ct_manifest_sha256=ct_manifest_sha,
        experiment_stage=expected_stage,
        renderer_version=expected_renderer,
        dataset_info=merged_info,
    )
    # Validate merged manifest (and disk file checksums if requested) BEFORE writing to disk
    validate_drr_manifest(
        merged,
        split_manifest=split_manifest,
        dataset_root=dataset_root,
        verify_file_checksums=verify_file_checksums,
    )
    if output_path is not None:
        _atomic_write_bytes(
            Path(output_path), json.dumps(merged, indent=2).encode("utf-8")
        )
    return merged


def validate_drr_manifest(
    manifest: Mapping[str, Any],
    *,
    split_manifest: Mapping[str, Any] | None = None,
    dataset_root: str | Path | None = None,
    verify_file_checksums: bool = False,
) -> None:
    """Exhaustively validate DRR manifest integrity, anti-leakage, and optional file SHA-256."""
    if "sha256" not in manifest:
        raise ValueError("DRR manifest missing top-level sha256 field")
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    if manifest["sha256"] != _canonical_digest(body):
        raise ValueError("DRR manifest sha256 mismatch (manifest may be tampered)")

    if manifest.get("version") != 1:
        raise ValueError(
            f"Unsupported DRR manifest version: {manifest.get('version')!r}"
        )
    if not isinstance(manifest.get("renderer_version"), str) or not manifest.get(
        "renderer_version"
    ):
        raise ValueError("DRR manifest missing renderer_version")

    if tuple(manifest.get("label_order", [])) != LABELS:
        raise ValueError(
            "DRR manifest label_order does not match locked R1..R10, L1..L10"
        )

    cam_cfg_dict = manifest.get("camera_config")
    if not isinstance(cam_cfg_dict, Mapping):
        raise TypeError("DRR manifest missing camera_config mapping")
    cam_cfg = DRRCameraConfig.from_mapping(cam_cfg_dict)
    if manifest.get("camera_config_sha256") != cam_cfg.sha256():
        raise ValueError("DRR manifest camera_config_sha256 mismatch")

    ct_split_sha = manifest.get("ct_split_sha256")
    if not isinstance(ct_split_sha, str) or not _SHA256_HEX_RE.fullmatch(ct_split_sha):
        raise ValueError("DRR manifest missing valid 64-hex ct_split_sha256")

    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise TypeError("DRR manifest missing samples list")

    partitions = manifest.get("partitions")
    if not isinstance(partitions, Mapping) or set(partitions) != {"train", "val"}:
        raise ValueError(
            f"DRR manifest partitions must be a mapping with keys {{'train', 'val'}}, "
            f"got {type(partitions).__name__}"
        )
    if not isinstance(partitions["train"], list) or not isinstance(
        partitions["val"], list
    ):
        raise TypeError("DRR manifest partitions['train'] and ['val'] must be lists")

    seen_sids: set[str] = set()
    ct_to_splits: dict[str, set[str]] = {}
    expected_train: list[str] = []
    expected_val: list[str] = []
    excluded_ids: set[str] = set()
    valid_cts: set[str] = set()
    qa_counts: dict[str, int] = {}

    for rec in samples:
        if not isinstance(rec, Mapping):
            raise TypeError("DRR manifest sample record must be a mapping")
        sid = str(rec["sample_id"])
        cid = str(rec["ct_id"])
        sp = str(rec["split"])
        st = str(rec["qa_status"])
        if sid in seen_sids:
            raise ValueError(f"Duplicate sample_id in DRR manifest: {sid!r}")
        seen_sids.add(sid)
        if sp not in {"train", "val"}:
            raise ValueError(f"Invalid split {sp!r} for DRR sample {sid!r}")
        if st not in _VALID_QA_STATUSES:
            raise ValueError(
                f"Invalid qa_status {st!r} for DRR sample {sid!r}; "
                f"expected one of {sorted(_VALID_QA_STATUSES)}"
            )
        for sha_field in ("image_sha256", "mask_sha256"):
            sha_val = rec.get(sha_field)
            if not isinstance(sha_val, str) or not _SHA256_HEX_RE.fullmatch(sha_val):
                raise ValueError(
                    f"Missing or malformed {sha_field} for DRR sample {sid!r}"
                )
        if "valid_channels" in rec:
            vc = rec["valid_channels"]
            if (
                not isinstance(vc, list)
                or len(vc) != len(LABELS)
                or not all(isinstance(v, bool) for v in vc)
            ):
                raise ValueError(f"Malformed valid_channels for DRR sample {sid!r}")
            if "valid_rib_count" in rec and rec["valid_rib_count"] != sum(vc):
                raise ValueError(f"Inconsistent valid_rib_count for DRR sample {sid!r}")
        ct_to_splits.setdefault(cid, set()).add(sp)
        qa_counts[st] = qa_counts.get(st, 0) + 1
        _safe_relpath(str(rec["image_relpath"]))
        _safe_relpath(str(rec["mask_relpath"]))
        if st == "valid":
            valid_cts.add(cid)
            if sp == "train":
                expected_train.append(sid)
            else:
                expected_val.append(sid)
        else:
            excluded_ids.add(sid)

    leaked_cts = [cid for cid, sps in ct_to_splits.items() if len(sps) > 1]
    if leaked_cts:
        raise ValueError(f"CT leakage across DRR train/val partitions: {leaked_cts}")

    if (
        list(partitions["train"]) != expected_train
        or list(partitions["val"]) != expected_val
    ):
        raise ValueError("DRR manifest partitions do not match valid sample records")
    if set(partitions["train"]) & set(partitions["val"]):
        raise ValueError("Sample ID appears in both train and val partitions")
    if (set(partitions["train"]) | set(partitions["val"])) & excluded_ids:
        raise ValueError("Excluded DRR sample appears in active train/val partition")
    excluded_map = manifest.get("excluded_samples", {})
    if not isinstance(excluded_map, Mapping) or set(excluded_map) != excluded_ids:
        raise ValueError(
            "DRR manifest excluded_samples inconsistent with sample records"
        )

    expected_counts = {
        "total_rendered": len(samples),
        "valid": len(expected_train) + len(expected_val),
        "excluded": len(excluded_ids),
        "train_valid": len(expected_train),
        "val_valid": len(expected_val),
        "unique_valid_cts": len(valid_cts),
    }
    if manifest.get("counts") != expected_counts:
        raise ValueError(
            f"DRR manifest counts mismatch: got {manifest.get('counts')}, "
            f"expected {expected_counts}"
        )
    if manifest.get("qa_status_counts") != qa_counts:
        raise ValueError("DRR manifest qa_status_counts inconsistent with samples")

    if split_manifest is not None:
        validate_ct_split_manifest(split_manifest)
        m_split_sha = manifest.get("ct_split_sha256")
        s_sha = split_manifest["sha256"]
        if m_split_sha != s_sha and not (
            m_split_sha in _LOCKED_V1_EQUIVALENT_SPLIT_SHAS
            and s_sha in _LOCKED_V1_EQUIVALENT_SPLIT_SHAS
        ):
            raise ValueError(
                "DRR manifest ct_split_sha256 does not match frozen CT split manifest"
            )
        verify_no_ct_split_leakage(samples, split_manifest)

    if verify_file_checksums:
        if dataset_root is None:
            raise ValueError("dataset_root is required when verify_file_checksums=True")
        root = Path(dataset_root).resolve()
        for rec in samples:
            sid = str(rec["sample_id"])
            img_path = (root / _safe_relpath(str(rec["image_relpath"]))).resolve()
            mask_path = (root / _safe_relpath(str(rec["mask_relpath"]))).resolve()
            if not img_path.is_relative_to(root) or not mask_path.is_relative_to(root):
                raise ValueError(f"File path escapes dataset_root for {sid!r}")
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing DRR image for {sid!r}: {img_path}")
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing DRR mask for {sid!r}: {mask_path}")
            actual_img_sha = _sha256_file(img_path)
            if actual_img_sha != str(rec["image_sha256"]):
                raise ValueError(
                    f"Image SHA-256 mismatch for {sid!r}: "
                    f"expected {rec['image_sha256']}, got {actual_img_sha}"
                )
            actual_mask_sha = _sha256_file(mask_path)
            if actual_mask_sha != str(rec["mask_sha256"]):
                raise ValueError(
                    f"Mask SHA-256 mismatch for {sid!r}: "
                    f"expected {rec['mask_sha256']}, got {actual_mask_sha}"
                )


# ---------------------------------------------------------------------------
# S1-Ready PyTorch Dataset (100% Parity with VinDrDataset & Trainer)
# ---------------------------------------------------------------------------


class DRRSegmentationDataset(Dataset):
    """S1 pretraining PyTorch Dataset over exported PA DRR images and 20-channel rib masks.

    Shares ``ribmapx.preprocessing.vindr.preprocess`` verbatim so normalization (P1/P99
    per-image clipping, [0, 1] scaling, 512x512 aspect-preserving resize/pad, 3-channel
    repeat, ImageNet mean/std) and train-only augmentations (rotation +/-5 deg, translation
    +/-3%, scale 0.95-1.05, brightness/contrast +/-10%, NO flips) are 100% identical to S0.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        manifest: Mapping[str, Any] | str | Path,
        config: Mapping[str, Any],
        split: str,
        *,
        split_manifest: Mapping[str, Any] | None = None,
        augment: bool | None = None,
        verify_checksums: bool = False,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(
                f"DRRSegmentationDataset only supports 'train' or 'val' splits, got {split!r}"
            )
        self.augment = split == "train" if augment is None else bool(augment)
        if self.augment and split != "train":
            raise ValueError(
                "Augmentations are strictly prohibited on validation split"
            )

        aug_cfg = config.get("training", {}).get("augmentations", {})
        if aug_cfg.get("horizontal_flip") or aug_cfg.get("vertical_flip"):
            raise ValueError(
                "Protocol v1.1 disallows horizontal/vertical flips on rib datasets"
            )
        if tuple(config.get("data", {}).get("label_order", ())) != LABELS:
            raise ValueError("Config label_order must match locked R1..R10, L1..L10")

        self.root = Path(dataset_root).resolve()
        if isinstance(manifest, (str, Path)):
            manifest_dict: dict[str, Any] = json.loads(
                Path(manifest).read_text(encoding="utf-8")
            )
        else:
            manifest_dict = dict(manifest)

        validate_drr_manifest(
            manifest_dict,
            split_manifest=split_manifest,
            dataset_root=self.root,
            verify_file_checksums=verify_checksums,
        )

        self.config = dict(config)
        self.split = split
        self.manifest = manifest_dict
        self.manifest_sha256: str = str(manifest_dict["sha256"])
        self.ct_split_sha256: str = str(manifest_dict["ct_split_sha256"])

        by_id = {str(rec["sample_id"]): rec for rec in manifest_dict["samples"]}
        self.sample_ids: list[str] = list(manifest_dict["partitions"][split])
        self.records: list[dict[str, Any]] = [by_id[sid] for sid in self.sample_ids]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        img_path = (self.root / _safe_relpath(str(rec["image_relpath"]))).resolve()
        mask_path = (self.root / _safe_relpath(str(rec["mask_relpath"]))).resolve()
        if not img_path.is_relative_to(self.root) or not mask_path.is_relative_to(
            self.root
        ):
            raise ValueError("Resolved sample path escapes dataset_root")

        with Image.open(img_path) as im:
            image = np.asarray(
                im
                if im.mode in {"I", "I;16", "I;16L", "I;16B", "I;16N", "F", "L"}
                else im.convert("L"),
                dtype=np.float32,
            )
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError(f"Expected finite 2D DRR grayscale image at {img_path}")

        with np.load(mask_path) as npz:
            if "label_order" not in npz:
                raise ValueError(
                    f"DRR mask archive missing required 'label_order' in {mask_path}"
                )
            saved_order = tuple(str(x) for x in npz["label_order"].tolist())
            if saved_order != LABELS:
                raise ValueError(
                    f"DRR mask label_order mismatch in {mask_path}: "
                    f"expected locked R1..R10, L1..L10, got {saved_order[:4]}..."
                )
            masks = np.asarray(npz["masks"], dtype=np.uint8)
            valid = np.asarray(npz["valid_channels"], dtype=bool)

        if masks.shape != (len(LABELS), *image.shape):
            raise ValueError(
                f"DRR mask shape {masks.shape} does not match image shape {image.shape}"
            )
        if valid.shape != (len(LABELS),):
            raise ValueError(f"Expected 20-element valid_channels, got {valid.shape}")

        image_tensor, mask_tensor, meta = preprocess(
            image, masks, self.config, augment=self.augment
        )
        # Re-verify that valid channels with positive masks survive geometric augmentation
        valid_after = np.logical_and(
            valid, mask_tensor.numpy().reshape(len(LABELS), -1).any(axis=1)
        )
        statuses = ["positive" if v else "unverified" for v in valid_after]
        meta.update(
            {
                "image_id": rec["sample_id"],
                "sample_id": rec["sample_id"],
                "ct_id": rec["ct_id"],
                "internal_id": rec["internal_id"],
                "view_id": rec["view_id"],
                "split": self.split,
                "label_status": statuses,
                "issues": [],
                "split_sha256": self.ct_split_sha256,
                "drr_manifest_sha256": self.manifest_sha256,
                "image_sha256": rec["image_sha256"],
                "mask_sha256": rec["mask_sha256"],
            }
        )
        return {
            "image": image_tensor,
            "masks": mask_tensor,
            "valid_channels": torch.from_numpy(valid_after),
            "split": self.split,
            "metadata": meta,
        }
