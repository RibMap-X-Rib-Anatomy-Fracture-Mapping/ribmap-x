"""Inventory, validate, visually QA, and freeze 80/20 splits for RibSeg v2 + RibFrac CTs.

Supports three workflows without requiring 78 GB on a local laptop:
1. Local directories or local `.zip` archives (e.g., HPC `/datastore/`):
   python scripts/inspect_ribseg.py \\
       --ct-source /datastore/$USER/vixray/data/ribfrac/ribfrac-train-images-1.zip ... \\
       --seg-source /datastore/$USER/vixray/data/ribseg_v2.zip
2. Zero-local-bloat remote streaming audit (`--remote`):
   Reads remote ZIP central directories (Zenodo + Google Drive) and author errata CSV,
   streams only selected representative CTs in memory for full 3D voxel QA + visual overlays,
   and freezes the immutable CT train/val split manifest.
3. Read-only verification of an existing frozen split (`--verify-split`):
   python scripts/inspect_ribseg.py --verify-split data/splits/ribseg_ct_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Ensure src/ is discoverable when invoked directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.drr.ribseg_data import (
    DEFAULT_HTTP_USER_AGENT,
    RIBFRAC_HF_REPO,
    RIBFRAC_ZENODO_RECORDS,
    RIBSEG_V2_GDRIVE_URL,
    RIBSEG_V2_SHEET_CSV_URL,
    CaseAuditRecord,
    CompositeNiftiSource,
    QAConfig,
    RemoteHuggingFaceCTSource,
    RemoteZipNiftiSource,
    VolumeSource,
    _atomic_write_bytes,
    audit_case,
    build_remote_metadata_record,
    freeze_ct_split_manifest,
    internal_ct_id,
    make_ct_split_manifest,
    open_local_sources,
    parse_author_errata_csv,
    save_ct_qa_overlay,
    validate_ct_manifest,
    validate_ct_split_manifest,
    write_ct_manifest,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ct-source",
        nargs="+",
        default=None,
        help="One or more local CT directories or RibFrac .zip archives.",
    )
    parser.add_argument(
        "--seg-source",
        nargs="+",
        default=None,
        help="One or more local RibSeg v2 label directories or ribseg_v2.zip archive.",
    )
    parser.add_argument(
        "--ct-suffix",
        default=None,
        help="Optional filename suffix filter for CT files (e.g. '-image.nii.gz').",
    )
    parser.add_argument(
        "--seg-suffix",
        default=None,
        help="Optional filename suffix filter for seg files (e.g. '-rib-seg.nii.gz').",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Audit RibSeg v2 + RibFrac via remote HTTP Range / HF API without saving 78 GB locally.",
    )
    parser.add_argument(
        "--remote-cache-dir",
        default=None,
        help="Optional cache directory for individual streamed NIfTI files in --remote mode.",
    )
    parser.add_argument(
        "--verify-split",
        default=None,
        help="Verify an existing frozen CT split manifest JSON and exit.",
    )
    parser.add_argument(
        "--verify-manifest",
        default=None,
        help="Optional CT manifest JSON to verify alongside --verify-split.",
    )
    parser.add_argument(
        "--reuse-existing-split",
        action="store_true",
        help=(
            "Validate and keep the already-frozen split at --split-out unchanged while "
            "updating --manifest-out (recommended when upgrading remote QA to full-volume HPC QA)."
        ),
    )
    parser.add_argument(
        "--author-errata-csv",
        default=None,
        help="Optional local CSV export of RibSeg v2 author description sheet.",
    )
    parser.add_argument(
        "--groups",
        default=None,
        help="Optional JSON file mapping ct_id -> verified patient/case group ID.",
    )
    parser.add_argument(
        "--vindr-split",
        default="data/splits/vindr_ribcxr_real_v1.json",
        help="Optional VinDr-RibCXR split manifest for cross-dataset ID overlap audit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Split seed (Protocol v1.1 locks seed=42).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.20,
        help="Validation fraction at CT/group level (Protocol v1.1 locks 0.20).",
    )
    parser.add_argument(
        "--min-thorax-z-mm",
        type=float,
        default=180.0,
        help="Minimum physical Z-extent in mm to accept a thoracic CT.",
    )
    parser.add_argument(
        "--min-target-ribs",
        type=int,
        default=16,
        help="Minimum target ribs present (out of 20: R1-R10, L1-L10) for QA=valid.",
    )
    parser.add_argument(
        "--qa-samples",
        type=int,
        default=8,
        help="Number of representative CT cases to render visual QA overlays (0..20).",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Explicit CT IDs to stream/verify in detail and render visual QA overlays.",
    )
    parser.add_argument(
        "--split-out",
        default="data/splits/ribseg_ct_v1.json",
        help="Output path for immutable frozen CT train/val split manifest.",
    )
    parser.add_argument(
        "--manifest-out",
        default="data/processed/ribseg_ct_manifest.json",
        help="Output path for full CT metadata and QA manifest.",
    )
    parser.add_argument(
        "--qa-overlays-dir",
        default="outputs/ribseg_qa",
        help="Output directory for visual QA overlay PNGs and summary JSON.",
    )
    return parser.parse_args(argv)


def _fetch_author_errata(
    csv_path: str | None, *, allow_remote: bool
) -> dict[str, dict[str, Any]]:
    if csv_path is not None:
        text = Path(csv_path).read_text(encoding="utf-8")
        return parse_author_errata_csv(text)
    if allow_remote:
        req = urllib.request.Request(
            RIBSEG_V2_SHEET_CSV_URL,
            headers={"User-Agent": DEFAULT_HTTP_USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return parse_author_errata_csv(text)
    return {}


def _select_representative_ids(
    paired_ids: list[str],
    explicit_ids: list[str] | None,
    qa_samples: int,
) -> list[str]:
    if explicit_ids:
        missing = [cid for cid in explicit_ids if cid not in paired_ids]
        if missing:
            raise ValueError(
                f"Requested --sample-ids not found in paired dataset: {missing}"
            )
        return list(dict.fromkeys(explicit_ids))
    if qa_samples <= 0 or not paired_ids:
        return []
    count = min(qa_samples, len(paired_ids))
    if count == 1:
        return [paired_ids[0]]
    indices = [round(i * (len(paired_ids) - 1) / (count - 1)) for i in range(count)]
    return list(dict.fromkeys(paired_ids[i] for i in indices))


def _run_remote_audit(
    args: argparse.Namespace,
    qa_config: QAConfig,
) -> tuple[list[CaseAuditRecord], dict[str, Any], list[str]]:
    """Inventory all 660 cases via remote TOC + full-volume verify representative cases."""
    cache_dir = Path(args.remote_cache_dir) if args.remote_cache_dir else None
    errata = _fetch_author_errata(args.author_errata_csv, allow_remote=True)

    if args.seg_source:
        print(
            "[1/6] Reading RibSeg v2 label archive index from local/temp --seg-source...",
            file=sys.stderr,
        )
        seg_source: VolumeSource = open_local_sources(
            args.seg_source, suffix_filter=args.seg_suffix
        )
    else:
        print(
            "[1/6] Reading remote RibSeg v2 label archive index (Google Drive Range)...",
            file=sys.stderr,
        )
        seg_source = RemoteZipNiftiSource(
            RIBSEG_V2_GDRIVE_URL,
            source_label="ribseg_v2_gdrive",
            suffix_filter=".nii.gz",
            cache_dir=cache_dir / "seg" if cache_dir else None,
        )

    print(
        "[2/6] Reading remote RibFrac CT archive indices (Zenodo Range, 4 records)...",
        file=sys.stderr,
    )
    zenodo_sources: list[VolumeSource] = []
    for rec in RIBFRAC_ZENODO_RECORDS:
        zenodo_sources.append(
            RemoteZipNiftiSource(
                rec["url"],
                source_label=f"zenodo_{rec['record_id']}_{rec['subset']}",
                suffix_filter=".nii.gz",
                cache_dir=cache_dir / "ct" if cache_dir else None,
            )
        )
    ct_zenodo_source = CompositeNiftiSource(zenodo_sources)

    print(
        "[3/6] Fetching Hugging Face MedOtter/RibFrac2020 metadata index (500 CTs)...",
        file=sys.stderr,
    )
    hf_source = RemoteHuggingFaceCTSource(
        RIBFRAC_HF_REPO,
        cache_dir=cache_dir / "ct" if cache_dir else None,
    )

    ct_ids = set(ct_zenodo_source.list_case_ids())
    seg_ids = set(seg_source.list_case_ids())
    paired_ids = sorted(ct_ids & seg_ids, key=internal_ct_id)
    unpaired_ct = sorted(ct_ids - seg_ids, key=internal_ct_id)
    unpaired_seg = sorted(seg_ids - ct_ids, key=internal_ct_id)

    default_remote_samples = [
        "RibFrac1",  # Standard LPS train scan (24 ribs, HF stream)
        "RibFrac10",  # Standard LPS train scan (24 ribs, HF stream)
        "RibFrac300",  # Missing floating 12th ribs only (still 20/20 target ribs valid!)
        "RibFrac421",  # Standard LPS val scan (24 ribs, HF stream)
        "RibFrac491",  # Native RAS scan -> tests RAS->LPS reorientation!
        "RibFrac471",  # Author-flagged wrong/partial scan -> tests QA exclusion!
        "RibFrac501",  # Zenodo test-set CT via RemoteZipNiftiSource HTTP Range (20/20 valid!)
        "RibFrac570",  # Zenodo test-set short-Z scan (179.1mm < 180mm, missing R9-10/L9-10 -> excluded!)
    ]
    if args.sample_ids:
        verify_ids = _select_representative_ids(
            paired_ids, args.sample_ids, args.qa_samples
        )
    else:
        available_defaults = [
            cid for cid in default_remote_samples if cid in paired_ids
        ]
        verify_ids = available_defaults[: max(0, args.qa_samples)]

    # Probe lightweight NIfTI-1 headers (~2 KB each) for all cases without HF metadata (RibFrac501..660)
    header_probe_ids = [
        cid
        for cid in paired_ids
        if not hf_source.has_case(cid) and cid not in verify_ids
    ]
    seg_headers: dict[str, dict[str, Any]] = {}
    if header_probe_ids:
        print(
            f"[4/6] Probing lightweight NIfTI-1 headers for {len(header_probe_ids)} "
            f"test-set cases (RibFrac501..660, ~2 KB/case)...",
            file=sys.stderr,
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            probed = list(pool.map(seg_source.read_nifti_header, header_probe_ids))
        seg_headers = dict(zip(header_probe_ids, probed, strict=True))

    print(
        f"[5/6] Paired cases={len(paired_ids)} (unpaired_ct={len(unpaired_ct)}, "
        f"unpaired_seg={len(unpaired_seg)}). Streaming {len(verify_ids)} representative cases for full 3D QA...",
        file=sys.stderr,
    )

    overlays_dir = Path(args.qa_overlays_dir)
    saved_overlays: list[str] = []
    records: list[CaseAuditRecord] = []

    for cid in paired_ids:
        ct_desc = ct_zenodo_source.describe(cid)
        seg_desc = seg_source.describe(cid)
        hf_meta = (
            hf_source.describe(cid).get("hf_metadata")
            if hf_source.has_case(cid)
            else None
        )

        if cid in verify_ids:
            # Prefer fast direct individual file fetch from HF when available (1..500),
            # fall back to Zenodo Range ZIP for test cases (501..660).
            stream_ct_src: VolumeSource = (
                hf_source if hf_source.has_case(cid) else ct_zenodo_source
            )
            print(f"      -> Full-volume streaming audit: {cid}...", file=sys.stderr)
            rec, vol = audit_case(
                stream_ct_src,
                seg_source,
                cid,
                qa_config=qa_config,
                author_errata=errata,
            )
            # Retain Zenodo archive provenance & CRC alongside full SHA-256
            rec.source_ct["zenodo_provenance"] = ct_desc
            rec.checksums["ct_crc32"] = ct_desc.get("crc32")
            rec.checksums["seg_crc32"] = seg_desc.get("crc32")
            if vol is not None:
                out_png = overlays_dir / f"{cid}_qa_overlay.png"
                save_ct_qa_overlay(vol, out_png)
                saved_overlays.append(out_png.as_posix())
            records.append(rec)
        else:
            rec = build_remote_metadata_record(
                cid,
                ct_desc,
                seg_desc,
                hf_meta=hf_meta,
                header_meta=seg_headers.get(cid),
                qa_config=qa_config,
                author_errata=errata,
            )
            records.append(rec)

    dataset_info = {
        "mode": (
            "hybrid_remote_ct_local_seg"
            if args.seg_source
            else "remote_streaming_audit"
        ),
        "ribseg_v2_source": (
            [str(Path(p).resolve()) for p in args.seg_source]
            if args.seg_source
            else RIBSEG_V2_GDRIVE_URL
        ),
        "ribseg_v2_errata_sheet": RIBSEG_V2_SHEET_CSV_URL,
        "ribfrac_zenodo_records": [
            {k: v for k, v in rec.items() if k != "case_range"}
            for rec in RIBFRAC_ZENODO_RECORDS
        ],
        "ribfrac_hf_mirror": RIBFRAC_HF_REPO,
        "paired_cases": len(paired_ids),
        "unpaired_ct_ids": unpaired_ct,
        "unpaired_seg_ids": unpaired_seg,
        "full_volume_verified_ids": verify_ids,
        "nifti_header_probed_count": len(seg_headers),
        "scope_note": (
            "All 660 paired RibFrac CT + RibSeg v2 label files were inventoried from "
            "upstream archive central directories (CRC-32, size), HF metadata (1..500), "
            "live NIfTI-1 header Range probes (501..660), and author errata; "
            "only full_volume_verified_ids had complete 3D voxels decoded locally. "
            "Run inspect_ribseg.py against local/HPC storage with --reuse-existing-split "
            "to promote pending_full_volume_qc cases to full_volume verified before bulk DRR generation."
        ),
    }
    return records, dataset_info, saved_overlays


def _run_local_audit(
    args: argparse.Namespace,
    qa_config: QAConfig,
) -> tuple[list[CaseAuditRecord], dict[str, Any], list[str]]:
    """Run exhaustive full-volume 3D QA on local directories or local ZIP archives."""
    ct_suffix = args.ct_suffix
    seg_suffix = args.seg_suffix
    # Auto-disambiguate when CT and seg point to the same local folder
    if ct_suffix is None and seg_suffix is None and args.ct_source == args.seg_source:
        ct_suffix = "-image.nii.gz"
        seg_suffix = "-rib-seg.nii.gz"

    ct_source = open_local_sources(args.ct_source, suffix_filter=ct_suffix)
    seg_source = open_local_sources(args.seg_source, suffix_filter=seg_suffix)
    errata = _fetch_author_errata(args.author_errata_csv, allow_remote=False)

    ct_ids = set(ct_source.list_case_ids())
    seg_ids = set(seg_source.list_case_ids())
    paired_ids = sorted(ct_ids & seg_ids, key=internal_ct_id)
    unpaired_ct = sorted(ct_ids - seg_ids, key=internal_ct_id)
    unpaired_seg = sorted(seg_ids - ct_ids, key=internal_ct_id)
    if not paired_ids:
        raise ValueError(
            f"No paired CT/label case IDs found (ct={len(ct_ids)}, seg={len(seg_ids)})"
        )

    overlay_ids = set(
        _select_representative_ids(paired_ids, args.sample_ids, args.qa_samples)
    )
    overlays_dir = Path(args.qa_overlays_dir)
    saved_overlays: list[str] = []
    records: list[CaseAuditRecord] = []

    for cid in paired_ids:
        rec, vol = audit_case(
            ct_source,
            seg_source,
            cid,
            qa_config=qa_config,
            author_errata=errata or None,
        )
        if cid in overlay_ids and vol is not None:
            out_png = overlays_dir / f"{cid}_qa_overlay.png"
            save_ct_qa_overlay(vol, out_png)
            saved_overlays.append(out_png.as_posix())
        records.append(rec)

    dataset_info = {
        "mode": "local_full_volume_audit",
        "ct_sources": [Path(p).resolve().as_posix() for p in args.ct_source],
        "seg_sources": [Path(p).resolve().as_posix() for p in args.seg_source],
        "paired_cases": len(paired_ids),
        "unpaired_ct_ids": unpaired_ct,
        "unpaired_seg_ids": unpaired_seg,
        "full_volume_verified_ids_count": len(paired_ids),
    }
    return records, dataset_info, saved_overlays


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.verify_split or args.verify_manifest:
        summary: dict[str, Any] = {"status": "valid"}
        split_data: dict[str, Any] | None = None
        if args.verify_split:
            split_path = Path(args.verify_split)
            split_data = json.loads(split_path.read_text(encoding="utf-8"))
            validate_ct_split_manifest(split_data)
            summary.update(
                {
                    "split_path": split_path.as_posix(),
                    "sha256": split_data["sha256"],
                    "seed": split_data["seed"],
                    "val_fraction": split_data["val_fraction"],
                    "counts": split_data["counts"],
                    "vindr_cross_audit": split_data.get("vindr_cross_audit"),
                }
            )
        if args.verify_manifest:
            manifest_path = Path(args.verify_manifest)
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_ct_manifest(manifest_data, split_manifest=split_data)
            summary["manifest_path"] = manifest_path.as_posix()
            summary["manifest_sha256"] = manifest_data["sha256"]
            summary["qa_status_counts"] = manifest_data["qa_status_counts"]
            summary["audit_level_counts"] = manifest_data["audit_level_counts"]
            if split_data is None:
                summary["split_sha256"] = manifest_data.get("split_sha256")
                summary["split_counts"] = manifest_data.get("split_counts")
                summary["split_manifest_verified"] = False
        print(json.dumps(summary, indent=2))
        return 0

    if not 0 <= args.qa_samples <= 20:
        raise SystemExit("--qa-samples must be between 0 and 20")

    if not args.remote and (not args.ct_source or not args.seg_source):
        raise SystemExit(
            "Provide both --ct-source and --seg-source for local audit, "
            "or pass --remote for zero-download remote streaming audit, "
            "or pass --verify-split / --verify-manifest to validate existing manifests."
        )

    qa_config = QAConfig(
        min_thorax_z_mm=args.min_thorax_z_mm,
        min_target_ribs=args.min_target_ribs,
    )

    if args.remote:
        records, dataset_info, saved_overlays = _run_remote_audit(args, qa_config)
        include_pending = True
    else:
        records, dataset_info, saved_overlays = _run_local_audit(args, qa_config)
        include_pending = False

    groups = (
        json.loads(Path(args.groups).read_text(encoding="utf-8"))
        if args.groups
        else None
    )
    vindr_path = (
        Path(args.vindr_split)
        if args.vindr_split and Path(args.vindr_split).is_file()
        else None
    )

    print(
        "[6/6] Freezing/validating 80/20 CT split and writing CT QA manifest...",
        file=sys.stderr,
    )
    split_path = Path(args.split_out)
    manifest_path = Path(args.manifest_out)
    if args.reuse_existing_split:
        if not split_path.is_file():
            raise SystemExit(
                f"--reuse-existing-split specified, but {split_path} does not exist."
            )
        frozen_split = json.loads(split_path.read_text(encoding="utf-8"))
        validate_ct_split_manifest(frozen_split, groups=groups)
    else:
        split_manifest = make_ct_split_manifest(
            records,
            seed=args.seed,
            val_fraction=args.val_fraction,
            groups=groups,
            vindr_split_path=vindr_path,
            include_pending=include_pending,
        )
        frozen_split = freeze_ct_split_manifest(split_path, split_manifest)
    ct_manifest = write_ct_manifest(
        manifest_path,
        records,
        frozen_split,
        dataset_info=dataset_info,
    )

    summary_out = {
        "mode": dataset_info["mode"],
        "split_path": split_path.as_posix(),
        "split_sha256": frozen_split["sha256"],
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": ct_manifest["sha256"],
        "split_counts": frozen_split["counts"],
        "qa_status_counts": ct_manifest["qa_status_counts"],
        "audit_level_counts": ct_manifest["audit_level_counts"],
        "vindr_cross_audit": frozen_split.get("vindr_cross_audit"),
        "saved_qa_overlays": saved_overlays,
        "full_volume_samples": [
            {
                "ct_id": c["ct_id"],
                "split": c["split"],
                "qa_status": c["qa_status"],
                "qa_reasons": c["qa_reasons"],
                "qa_warnings": c["qa_warnings"],
                "orientation": (
                    f"{c['orientation_original']}->{c['orientation_standardized']}"
                ),
                "shape_lps": c["shape_lps"],
                "spacing_lps_mm": c["spacing_lps_mm"],
                "z_extent_mm": c["z_extent_mm"],
                "valid_target_ribs": c["label_summary"].get("valid_target_rib_count"),
                "lr_separation_mm": c["anatomical_checks"].get("lr_separation_mm"),
                "rib_mask_median_hu": c["hu_stats"].get("rib_mask_median_hu"),
            }
            for c in ct_manifest["cases"]
            if c["audit_level"] == "full_volume"
        ],
    }

    overlays_dir = Path(args.qa_overlays_dir)
    _atomic_write_bytes(
        overlays_dir / "audit_summary.json",
        json.dumps(summary_out, indent=2).encode("utf-8"),
    )
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
