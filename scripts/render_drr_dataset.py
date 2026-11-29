"""Calibrate, render, QA-verify, and export PA-like Beer-Lambert DRRs + 20-channel rib masks.

Supports zero-local-storage remote streaming (for 10+ CT pilot calibration & QC on a laptop)
AND high-throughput local/HPC batch rendering directly from compressed RibFrac `.zip` +
`ribseg_v2.zip` archives without unpacking ~78 GB.

Workflows:
1. Empirical Camera Calibration Sweep (zero 78 GB local download):
   python scripts/render_drr_dataset.py --remote --calibrate \\
       --sample-ids RibFrac1 RibFrac138 RibFrac147 RibFrac164 RibFrac491 RibFrac639 \\
       --qa-overlays-dir outputs/drr_calibration

2. Pilot 10+ Diverse CT Rendering, QA & Export (Protocol v1.1 §3.4 gate before bulk):
   python scripts/render_drr_dataset.py --remote \\
       --camera-config configs/drr/pa_calibrated_v1.yaml \\
       --split-manifest data/splits/ribseg_ct_v1.json \\
       --ct-manifest data/processed/ribseg_ct_manifest.json \\
       --sample-ids RibFrac1 RibFrac10 RibFrac138 RibFrac147 RibFrac164 RibFrac300 \\
                    RibFrac310 RibFrac329 RibFrac421 RibFrac491 RibFrac501 RibFrac639 \\
       --output-dir data/processed/drr_pa_pilot_v1 \\
       --qa-overlays-dir outputs/drr_qa

3. Full Bulk HPC/Cloud Rendering directly from ZIPs (with --resume and --shard-* support):
   python scripts/render_drr_dataset.py \\
       --ct-source /datastore/$USER/vixray/data/ribseg_v2/ribfrac-train-images-1.zip \\
                   /datastore/$USER/vixray/data/ribseg_v2/ribfrac-train-images-2.zip \\
                   /datastore/$USER/vixray/data/ribseg_v2/ribfrac-val-images.zip \\
                   /datastore/$USER/vixray/data/ribseg_v2/ribfrac-test-images.zip \\
       --seg-source /datastore/$USER/vixray/data/ribseg_v2/ribseg_v2.zip \\
       --camera-config configs/drr/pa_calibrated_v1.yaml \\
       --split-manifest data/splits/ribseg_ct_v1.json \\
       --ct-manifest data/processed/ribseg_ct_manifest.json \\
       --output-dir /datastore/$USER/vixray/data/drr_pa_v1 \\
       --device auto --resume

4. Read-only Manifest, Anti-Leakage & File SHA-256 Verification:
   python scripts/render_drr_dataset.py \\
       --verify-manifest data/processed/drr_pa_pilot_v1/drr_manifest.json \\
       --split-manifest data/splits/ribseg_ct_v1.json \\
       --verify-checksums
"""

from __future__ import annotations

import argparse
import gc
import http.client
import json
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure src/ is discoverable when invoked directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribmapx.drr.dataset import (
    _atomic_write_bytes,
    build_drr_manifest,
    export_drr_sample,
    load_resumable_drr_records,
    merge_drr_manifests,
    validate_drr_manifest,
    write_drr_manifest,
)
from ribmapx.drr.renderer import (
    RENDERER_VERSION,
    DRRCameraConfig,
    DRRQAConfig,
    compute_ribcage_bbox_mm,
    load_drr_camera_config,
    load_drr_qa_config,
    render_pa_drr,
    save_drr_qa_overlay,
    validate_view_id,
)
from ribmapx.drr.ribseg_data import (
    DEFAULT_HTTP_USER_AGENT,
    RIBFRAC_HF_REPO,
    RIBFRAC_ZENODO_RECORDS,
    RIBSEG_V2_GDRIVE_URL,
    RIBSEG_V2_SHEET_CSV_URL,
    QAConfig,
    RemoteHuggingFaceCTSource,
    RemoteZipNiftiSource,
    VolumeSource,
    assign_drr_views_to_split,
    audit_case,
    extract_case_id,
    internal_ct_id,
    open_local_sources,
    parse_author_errata_csv,
    validate_ct_manifest,
    validate_ct_split_manifest,
)

DEFAULT_SPLIT_MANIFEST: str = "data/splits/ribseg_ct_v1.json"
TRACKED_SPLIT_MANIFEST: str = "configs/splits/ribseg_ct_v1.json"


def _resolve_split_path(split_arg: str | None) -> Path:
    if split_arg is not None:
        return Path(split_arg)
    default_p = Path(DEFAULT_SPLIT_MANIFEST)
    if default_p.is_file():
        return default_p
    tracked_p = Path(TRACKED_SPLIT_MANIFEST)
    if tracked_p.is_file():
        return tracked_p
    return default_p


# Default maximally diverse 12-CT calibration & pilot QC cohort spanning all 4 RibFrac subsets,
# train+val partitions, smallest/largest FOV (285..500 mm), shortest/tallest Z (226..586 mm),
# thickest/fine slices (1.0..1.5 mm), missing floating ribs, and the unique RAS scan RibFrac491.
DEFAULT_PILOT_IDS: tuple[str, ...] = (
    "RibFrac1",
    "RibFrac10",
    "RibFrac138",
    "RibFrac147",
    "RibFrac164",
    "RibFrac300",
    "RibFrac310",
    "RibFrac329",
    "RibFrac421",
    "RibFrac491",
    "RibFrac501",
    "RibFrac639",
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
        help="Optional filename suffix filter for CT files.",
    )
    parser.add_argument(
        "--seg-suffix",
        default=None,
        help="Optional filename suffix filter for label files.",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Stream individual CTs on demand via Hugging Face / Zenodo HTTP Range + GDrive without saving 78 GB locally.",
    )
    parser.add_argument(
        "--remote-cache-dir",
        default=None,
        help="Optional cache directory for streamed NIfTI files in --remote mode (default: RAM-only, 0 GB disk).",
    )
    parser.add_argument(
        "--author-errata-csv",
        default=None,
        help="Optional local RibSeg v2 description sheet CSV.",
    )
    parser.add_argument(
        "--camera-config",
        default="configs/drr/pa_calibrated_v1.yaml",
        help="Path to calibrated PA camera YAML configuration.",
    )
    parser.add_argument(
        "--split-manifest",
        default=None,
        help=f"Path to frozen Task 1 CT split manifest JSON (default: {DEFAULT_SPLIT_MANIFEST}).",
    )
    parser.add_argument(
        "--ct-manifest",
        default="data/processed/ribseg_ct_manifest.json",
        help="Optional Task 1 CT manifest JSON (used to pre-skip excluded CTs and record provenance).",
    )
    parser.add_argument(
        "--split",
        choices=["all", "train", "val"],
        default="all",
        help="Which partition(s) to render when --sample-ids is omitted.",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Explicit subset of CT IDs to calibrate or render (e.g., 12-CT pilot cohort).",
    )
    parser.add_argument(
        "--pilot-default",
        action="store_true",
        help="Use the default 12-case maximally diverse calibration/pilot cohort.",
    )
    parser.add_argument(
        "--view-id",
        default="pa_00",
        help="View identifier (locked to 'pa_00' for primary SEG-S1 canonical PA DRRs).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/drr_pa_v1",
        help="Destination directory for exported DRR PNGs, 20-ch mask NPZs, and drr_manifest.json.",
    )
    parser.add_argument(
        "--qa-overlays-dir",
        default="outputs/drr_qa",
        help="Output directory for 4-panel visual QA overlay PNGs and summary JSON.",
    )
    parser.add_argument(
        "--qa-overlays-limit",
        type=int,
        default=20,
        help="Maximum number of 4-panel visual QA overlays to save during rendering (0 to disable).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device for ray casting ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse previously exported samples whose files and SHA-256 checksums already verify.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Atomically checkpoint drr_manifest.json every N newly rendered samples so --resume survives mid-run interruption (0 to disable).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index for parallel HPC array rendering.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for parallel HPC array rendering.",
    )
    parser.add_argument(
        "--merge-shards",
        nargs="+",
        default=None,
        help="Merge shard DRR manifest JSON files into <output-dir>/drr_manifest.json and verify.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run empirical PA camera geometry & ray-step calibration sweep before locking config.",
    )
    parser.add_argument(
        "--verify-manifest",
        default=None,
        help="Read-only verification of an existing drr_manifest.json and exit.",
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="With --verify-manifest or --merge-shards, also verify SHA-256 of every image PNG and mask NPZ on disk.",
    )
    return parser.parse_args(argv)


def _fetch_errata(
    csv_path: str | None, *, allow_remote: bool
) -> dict[str, dict[str, Any]]:
    if csv_path is not None and Path(csv_path).is_file():
        return parse_author_errata_csv(Path(csv_path).read_text(encoding="utf-8"))
    if allow_remote:
        try:
            req = urllib.request.Request(
                RIBSEG_V2_SHEET_CSV_URL,
                headers={"User-Agent": DEFAULT_HTTP_USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return parse_author_errata_csv(
                    resp.read().decode("utf-8", errors="replace")
                )
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(
                f"[warn] Could not fetch live errata sheet ({exc}); using built-in errata.",
                file=sys.stderr,
            )
    return {}


def _case_num(case_id: str) -> int | None:
    if case_id.startswith("RibFrac") and case_id[7:].isdigit():
        return int(case_id[7:])
    return None


class _HybridRemoteCTSource(VolumeSource):
    """Prefer fast single-file Hugging Face stream for RibFrac1..500; lazy Zenodo HTTP Range fallback & 501..660."""

    def __init__(
        self,
        *,
        needed_ids: set[str] | None = None,
        cache_dir: Path | None = None,
    ):
        self.cache_dir = cache_dir
        self._hf: RemoteHuggingFaceCTSource | None = None
        self._zenodo_by_record: dict[int, RemoteZipNiftiSource] = {}
        self._hf_failed_cases: set[str] = set()

        need_1_500 = needed_ids is None or any(
            int(cid.replace("RibFrac", "")) <= 500
            for cid in needed_ids
            if cid.startswith("RibFrac") and cid[7:].isdigit()
        )

        if need_1_500:
            try:
                print(
                    f"  Opening Hugging Face single-file CT stream ({RIBFRAC_HF_REPO}, RibFrac1..500)...",
                    file=sys.stderr,
                )
                self._hf = RemoteHuggingFaceCTSource(
                    RIBFRAC_HF_REPO,
                    cache_dir=cache_dir / "ct_hf" if cache_dir else None,
                )
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                print(
                    f"[warn] Could not open Hugging Face CT index ({exc}); "
                    "falling back to lazy Zenodo HTTP Range.",
                    file=sys.stderr,
                )
                self._hf = None

    def _get_zenodo_source_for_case(self, case_id: str) -> RemoteZipNiftiSource | None:
        num = _case_num(case_id)
        for rec in RIBFRAC_ZENODO_RECORDS:
            lo, hi = rec["case_range"]
            if num is not None and not (lo <= num <= hi):
                continue
            rec_id = int(rec["record_id"])
            src = self._zenodo_by_record.get(rec_id)
            if src is None:
                print(
                    f"  Opening lazy Zenodo HTTP Range CT stream ({rec['filename']}, record {rec_id})...",
                    file=sys.stderr,
                )
                src = RemoteZipNiftiSource(
                    rec["url"],
                    source_label=f"zenodo_{rec_id}_{rec['subset']}",
                    suffix_filter=".nii.gz",
                    cache_dir=self.cache_dir / "ct_zenodo" if self.cache_dir else None,
                )
                self._zenodo_by_record[rec_id] = src
            if src.has_case(case_id):
                return src
        return None

    def list_case_ids(self) -> list[str]:
        ids: set[str] = set()
        if self._hf is not None:
            ids.update(self._hf.list_case_ids())
        for zsrc in self._zenodo_by_record.values():
            ids.update(zsrc.list_case_ids())
        return sorted(ids, key=internal_ct_id)

    def has_case(self, case_id: str) -> bool:
        if self._hf is not None and self._hf.has_case(case_id):
            return True
        return self._get_zenodo_source_for_case(case_id) is not None

    def describe(self, case_id: str) -> dict[str, Any]:
        if (
            self._hf is not None
            and case_id not in self._hf_failed_cases
            and self._hf.has_case(case_id)
        ):
            return self._hf.describe(case_id)
        zsrc = self._get_zenodo_source_for_case(case_id)
        if zsrc is not None:
            return zsrc.describe(case_id)
        raise KeyError(f"CT case {case_id!r} not found in remote sources")

    def read_bytes(self, case_id: str) -> bytes:
        if (
            self._hf is not None
            and case_id not in self._hf_failed_cases
            and self._hf.has_case(case_id)
        ):
            try:
                return self._hf.read_bytes(case_id)
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                ValueError,
            ) as exc:
                self._hf_failed_cases.add(case_id)
                print(
                    f"[warn] Hugging Face stream failed for {case_id} ({exc}); "
                    "falling back to Zenodo HTTP Range.",
                    file=sys.stderr,
                )
        zsrc = self._get_zenodo_source_for_case(case_id)
        if zsrc is not None:
            return zsrc.read_bytes(case_id)
        raise KeyError(f"CT case {case_id!r} not found in remote sources")


def _open_sources(
    args: argparse.Namespace,
    *,
    needed_ids: set[str] | None = None,
) -> tuple[VolumeSource, VolumeSource, dict[str, dict[str, Any]]]:
    if args.remote:
        cache_dir = Path(args.remote_cache_dir) if args.remote_cache_dir else None
        if args.seg_source and not args.ct_source:
            print(
                "[sources] Connecting hybrid mode: remote CT stream + local/temp RibSeg v2 labels...",
                file=sys.stderr,
            )
        else:
            print(
                "[sources] Connecting to zero-download remote streams (RAM-only)...",
                file=sys.stderr,
            )
        errata = _fetch_errata(args.author_errata_csv, allow_remote=False)
        if args.seg_source:
            seg_source = open_local_sources(
                args.seg_source, suffix_filter=args.seg_suffix
            )
        else:
            seg_source = RemoteZipNiftiSource(
                RIBSEG_V2_GDRIVE_URL,
                source_label="ribseg_v2_gdrive",
                suffix_filter=".nii.gz",
                cache_dir=cache_dir / "seg" if cache_dir else None,
            )
        if args.ct_source:
            ct_source: VolumeSource = open_local_sources(
                args.ct_source, suffix_filter=args.ct_suffix
            )
        else:
            ct_source = _HybridRemoteCTSource(
                needed_ids=needed_ids,
                cache_dir=cache_dir,
            )
        return ct_source, seg_source, errata

    if not args.ct_source or not args.seg_source:
        raise ValueError(
            "Provide --ct-source and --seg-source for local/HPC mode, or pass --remote for zero-download streaming."
        )
    ct_source = open_local_sources(args.ct_source, suffix_filter=args.ct_suffix)
    seg_source = open_local_sources(args.seg_source, suffix_filter=args.seg_suffix)
    errata = _fetch_errata(args.author_errata_csv, allow_remote=False)
    return ct_source, seg_source, errata


def _run_calibration_sweep(
    ct_source: VolumeSource,
    seg_source: VolumeSource,
    errata: dict[str, dict[str, Any]],
    split_manifest: dict[str, Any],
    case_ids: list[str],
    args: argparse.Namespace,
) -> int:
    """Empirically calibrate PA camera geometry, centering, detector FOV, and ray step size."""
    out_dir = Path(args.qa_overlays_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_cfg = QAConfig()
    drr_qa_cfg = DRRQAConfig()

    candidates: list[tuple[str, DRRCameraConfig]] = [
        (
            "vol_center_sdd1800_sod1550_det450",
            DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1550.0,
                detector_width_mm=450.0,
                detector_height_mm=450.0,
                ray_step_mm=1.0,
                centering_mode="volume_center",
            ),
        ),
        (
            "rib_center_sdd1800_sod1550_det430",
            DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1550.0,
                detector_width_mm=430.0,
                detector_height_mm=430.0,
                ray_step_mm=1.0,
                centering_mode="ribcage_center",
            ),
        ),
        (
            "rib_center_sdd1800_sod1550_det460",
            DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1550.0,
                detector_width_mm=460.0,
                detector_height_mm=460.0,
                ray_step_mm=1.0,
                centering_mode="ribcage_center",
            ),
        ),
        (
            "rib_center_sdd1800_sod1600_det440",
            DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1600.0,
                detector_width_mm=440.0,
                detector_height_mm=440.0,
                ray_step_mm=1.0,
                centering_mode="ribcage_center",
            ),
        ),
        (
            "rib_center_sdd1800_sod1600_det460",
            DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1600.0,
                detector_width_mm=460.0,
                detector_height_mm=460.0,
                ray_step_mm=1.0,
                centering_mode="ribcage_center",
            ),
        ),
    ]

    report: dict[str, Any] = {
        "mode": "empirical_pa_camera_calibration",
        "renderer_version": RENDERER_VERSION,
        "cases_evaluated": case_ids,
        "ribcage_measurements": [],
        "candidate_configs": {name: cfg.to_dict() for name, cfg in candidates},
        "candidate_results": {name: [] for name, _ in candidates},
        "ray_step_convergence": None,
    }

    for idx, cid in enumerate(case_ids, start=1):
        split = split_manifest["case_to_split"].get(cid)
        print(
            f"[calibrate {idx}/{len(case_ids)}] Streaming & auditing {cid} (split={split})...",
            file=sys.stderr,
        )
        rec, vol = audit_case(
            ct_source,
            seg_source,
            cid,
            qa_config=qa_cfg,
            author_errata=errata,
            split=split,
        )
        if vol is None or rec.qa_status != "valid":
            print(f"  [skip] {cid} failed CT QA: {rec.qa_reasons}", file=sys.stderr)
            continue

        bbox = compute_ribcage_bbox_mm(vol.label_map_lps, vol.spacing_lps)
        nx, ny, nz = vol.ct_lps.shape
        dx, dy, dz = vol.spacing_lps
        meas = {
            "ct_id": cid,
            "split": split,
            "orig_orientation": rec.orientation_original,
            "ct_extent_mm": [round(nx * dx, 1), round(ny * dy, 1), round(nz * dz, 1)],
            "ribcage_bbox_lps_mm": bbox,
        }
        report["ribcage_measurements"].append(meas)
        if bbox:
            print(
                f"  CT extent={meas['ct_extent_mm']} mm | "
                f"Ribcage span=({bbox['span_x_mm']}, {bbox['span_y_mm']}, {bbox['span_z_mm']}) mm | "
                f"Ribcage center=({bbox['center_x_mm']}, {bbox['center_y_mm']}, {bbox['center_z_mm']}) mm "
                f"(vol center=({nx * dx / 2:.1f}, {ny * dy / 2:.1f}, {nz * dz / 2:.1f}))",
                file=sys.stderr,
            )

        # Ray-step convergence test on the first valid CT
        if report["ray_step_convergence"] is None:
            print(
                f"  Running ray-step convergence test on {cid} (dt = 0.5, 0.75, 1.0, 1.5, 2.0 mm)...",
                file=sys.stderr,
            )
            ref_cfg = DRRCameraConfig(
                sdd_mm=1800.0,
                sod_mm=1600.0,
                detector_width_mm=460.0,
                detector_height_mm=460.0,
                ray_step_mm=0.5,
                centering_mode="ribcage_center",
            )
            ref_res = render_pa_drr(vol, ref_cfg, device=args.device)
            conv_rows: list[dict[str, Any]] = []
            for dt in (0.5, 0.75, 1.0, 1.5, 2.0):
                test_cfg = DRRCameraConfig(
                    sdd_mm=1800.0,
                    sod_mm=1600.0,
                    detector_width_mm=460.0,
                    detector_height_mm=460.0,
                    ray_step_mm=dt,
                    centering_mode="ribcage_center",
                )
                res = (
                    ref_res
                    if dt == 0.5
                    else render_pa_drr(vol, test_cfg, device=args.device)
                )
                rel_l2 = float(
                    np.linalg.norm(res.drr_attenuation - ref_res.drr_attenuation)
                    / max(float(np.linalg.norm(ref_res.drr_attenuation)), 1e-8)
                )
                # Macro 20-ch mask Dice vs dt=0.5 reference
                dices = []
                for c in range(20):
                    g = ref_res.masks[c] > 0
                    p = res.masks[c] > 0
                    if g.any():
                        tp = int(np.logical_and(g, p).sum())
                        dices.append(2.0 * tp / (int(g.sum()) + int(p.sum())))
                conv_rows.append(
                    {
                        "ray_step_mm": dt,
                        "num_steps": res.effective_geometry["num_ray_steps"],
                        "render_time_sec": res.effective_geometry["render_time_sec"],
                        "rel_l2_vs_0.5mm": round(rel_l2, 6),
                        "mask_macro_dice_vs_0.5mm": round(float(np.mean(dices)), 5),
                    }
                )
            report["ray_step_convergence"] = {"ct_id": cid, "steps": conv_rows}

            # Mask hit-threshold & HU-clip sensitivity on the same reference CT
            ref_pl = render_pa_drr(
                vol,
                DRRCameraConfig(
                    sdd_mm=1800.0,
                    sod_mm=1600.0,
                    detector_width_mm=460.0,
                    detector_height_mm=460.0,
                    ray_step_mm=1.0,
                    centering_mode="ribcage_center",
                ),
                device=args.device,
                return_path_lengths=True,
            )
            assert ref_pl.mask_path_length_mm is not None
            thresh_rows = []
            for thr_mm in (0.5, 1.0, 1.5, 2.0):
                m_thr = (
                    (ref_pl.mask_path_length_mm > 0.0)
                    & (ref_pl.mask_path_length_mm >= thr_mm - 1e-5)
                ).astype(np.uint8)
                dices_vs_ref = []
                for c in range(20):
                    g = ref_res.masks[c] > 0
                    p = m_thr[c] > 0
                    if g.any():
                        tp = int(np.logical_and(g, p).sum())
                        dices_vs_ref.append(2.0 * tp / (int(g.sum()) + int(p.sum())))
                thresh_rows.append(
                    {
                        "mask_hit_threshold_mm": thr_mm,
                        "valid_ribs": int(
                            sum(
                                1
                                for c in range(20)
                                if int(m_thr[c].sum()) >= drr_qa_cfg.min_rib_area_px
                            )
                        ),
                        "union_px": int((m_thr > 0).any(axis=0).sum()),
                        "overlap_px": int(((m_thr > 0).sum(axis=0) >= 2).sum()),
                        "macro_dice_vs_dt0.5_thr0.5": round(
                            float(np.mean(dices_vs_ref)), 5
                        ),
                    }
                )
            report["mask_threshold_sensitivity"] = {
                "ct_id": cid,
                "thresholds": thresh_rows,
            }

        for name, cfg in candidates:
            res = render_pa_drr(
                vol, cfg, view_id=name, qa_config=drr_qa_cfg, device=args.device
            )
            comp = res.qa_checks["projection_completeness"]
            reg = res.qa_checks["registration_contrast"]
            ori = res.qa_checks["orientation_integrity"]
            row = {
                "ct_id": cid,
                "qa_status": res.qa_status,
                "qa_reasons": res.qa_reasons,
                "qa_warnings": res.qa_warnings,
                "valid_2d_ribs": comp["valid_2d_ribs"],
                "dropped_3d_ribs": comp["dropped_3d_ribs"],
                "border_clipped_ribs": comp["border_clipped_ribs"],
                "rib_bbox_coverage": comp["rib_bbox_coverage"],
                "overlap_px": res.overlap_stats["overlap_pixel_count"],
                "overlap_frac": res.overlap_stats["overlap_fraction_of_union"],
                "lr_sep_px": ori["lr_separation_px"],
                "local_highpass_bone_contrast": reg["local_highpass_bone_contrast"],
                "bone_delta": reg["bone_minus_intercostal_delta"],
                "ant_rib_to_det_mm": res.effective_geometry[
                    "detector_clearance_from_ant_rib_mm"
                ],
                "mag_ant_post": [
                    res.effective_geometry["magnification_anterior_rib"],
                    res.effective_geometry["magnification_posterior_rib"],
                ],
                "render_sec": res.effective_geometry["render_time_sec"],
            }
            report["candidate_results"][name].append(row)
            save_drr_qa_overlay(res, out_dir / f"{cid}_{name}.png")

        # Free 3D volume RAM immediately
        del vol
        gc.collect()

    summary_path = out_dir / "calibration_sweep.json"
    _atomic_write_bytes(summary_path, json.dumps(report, indent=2).encode("utf-8"))
    print(json.dumps(report, indent=2))
    return 0


def _verify_only(args: argparse.Namespace) -> int:
    mpath = Path(args.verify_manifest)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    split_manifest = None
    if args.split_manifest is not None:
        split_path = Path(args.split_manifest)
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Explicitly requested --split-manifest not found: {split_path}"
            )
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        default_split = _resolve_split_path(None)
        if default_split.is_file():
            split_manifest = json.loads(default_split.read_text(encoding="utf-8"))
    validate_drr_manifest(
        manifest,
        split_manifest=split_manifest,
        dataset_root=mpath.parent,
        verify_file_checksums=args.verify_checksums,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "drr_manifest": mpath.as_posix(),
                "drr_manifest_sha256": manifest["sha256"],
                "ct_split_sha256": manifest["ct_split_sha256"],
                "camera_config_sha256": manifest["camera_config_sha256"],
                "counts": manifest["counts"],
                "qa_status_counts": manifest["qa_status_counts"],
                "split_manifest_verified": split_manifest is not None,
                "file_checksums_verified": bool(args.verify_checksums),
            },
            indent=2,
        )
    )
    return 0


def _merge_shards_only(args: argparse.Namespace) -> int:
    split_path = _resolve_split_path(args.split_manifest)
    if not split_path.is_file():
        raise FileNotFoundError(f"Frozen CT split manifest not found: {split_path}")
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = out_dir / "drr_manifest.json"
    merged = merge_drr_manifests(
        args.merge_shards,
        split_manifest,
        output_path=out_manifest,
        dataset_root=out_dir,
        verify_file_checksums=bool(args.verify_checksums),
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "drr_manifest": out_manifest.as_posix(),
                "drr_manifest_sha256": merged["sha256"],
                "ct_split_sha256": merged["ct_split_sha256"],
                "camera_config_sha256": merged["camera_config_sha256"],
                "merged_shards": len(args.merge_shards),
                "counts": merged["counts"],
                "qa_status_counts": merged["qa_status_counts"],
                "file_checksums_verified": bool(args.verify_checksums),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_manifest:
        return _verify_only(args)
    if args.merge_shards:
        return _merge_shards_only(args)

    validate_view_id(args.view_id)
    if args.checkpoint_every < 0:
        raise ValueError(
            f"--checkpoint-every must be non-negative, got {args.checkpoint_every}"
        )
    if args.qa_overlays_limit < 0:
        raise ValueError(
            f"--qa-overlays-limit must be non-negative, got {args.qa_overlays_limit}"
        )
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(
            f"Invalid shard arguments: shard_index={args.shard_index}, num_shards={args.num_shards}"
        )

    split_path = _resolve_split_path(args.split_manifest)
    if not split_path.is_file():
        raise FileNotFoundError(f"Frozen CT split manifest not found: {split_path}")
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_ct_split_manifest(split_manifest)

    ct_manifest_sha256: str | None = None
    manifest_excluded: set[str] = set()
    if args.ct_manifest and Path(args.ct_manifest).is_file():
        ct_manifest = json.loads(Path(args.ct_manifest).read_text(encoding="utf-8"))
        validate_ct_manifest(ct_manifest, split_manifest=split_manifest)
        ct_manifest_sha256 = str(ct_manifest["sha256"])
        for c in ct_manifest.get("cases", []):
            if c.get("qa_status") == "excluded":
                manifest_excluded.add(str(c["ct_id"]))

    # Determine target CT IDs strictly from frozen split partitions
    if args.pilot_default:
        target_ids = list(DEFAULT_PILOT_IDS)
    elif args.sample_ids:
        case_to_split = split_manifest["case_to_split"]
        normalized_ids = [
            cid if cid in case_to_split else extract_case_id(cid)
            for cid in args.sample_ids
        ]
        target_ids = list(dict.fromkeys(normalized_ids))
    else:
        if args.split == "all":
            target_ids = list(split_manifest["partitions"]["train"]) + list(
                split_manifest["partitions"]["val"]
            )
        else:
            target_ids = list(split_manifest["partitions"][args.split])
        target_ids = sorted(
            (cid for cid in target_ids if cid not in manifest_excluded),
            key=internal_ct_id,
        )

    # Validate every requested CT is eligible in frozen split (never render excluded/unknown CTs!)
    for cid in target_ids:
        assign_drr_views_to_split(cid, split_manifest)
        if cid in manifest_excluded:
            raise ValueError(
                f"Requested CT {cid!r} is marked QA=excluded in ct_manifest"
            )

    # Apply sharding if requested
    sharded_ids = [
        cid
        for i, cid in enumerate(target_ids)
        if (i % args.num_shards) == args.shard_index
    ]

    if args.calibrate:
        ct_source, seg_source, errata = _open_sources(
            args,
            needed_ids=set(sharded_ids),
        )
        return _run_calibration_sweep(
            ct_source, seg_source, errata, split_manifest, sharded_ids, args
        )

    camera_config = load_drr_camera_config(args.camera_config)
    ct_qa_cfg = QAConfig()
    drr_qa_cfg = load_drr_qa_config(args.camera_config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = Path(args.qa_overlays_dir) if args.qa_overlays_limit > 0 else None

    manifest_path = (
        out_dir
        / f"drr_manifest_shard{args.shard_index:03d}of{args.num_shards:03d}.json"
        if args.num_shards > 1
        else out_dir / "drr_manifest.json"
    )

    reusable: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and manifest_path.is_file():
        reusable = load_resumable_drr_records(
            manifest_path, out_dir, camera_config, split_manifest
        )
        print(
            f"[resume] Verified {len(reusable)} existing DRR records in {manifest_path}",
            file=sys.stderr,
        )

    pending_ids = [cid for cid in sharded_ids if (cid, args.view_id) not in reusable]
    ct_source: VolumeSource | None = None
    seg_source: VolumeSource | None = None
    errata: dict[str, dict[str, Any]] = {}
    if pending_ids:
        ct_source, seg_source, errata = _open_sources(
            args,
            needed_ids=set(pending_ids),
        )

    records: list[dict[str, Any]] = []
    saved_overlays: list[str] = []
    saved_excluded_overlays: list[str] = []
    skipped_ct_qa: list[dict[str, Any]] = []
    newly_rendered = 0
    t_all = time.perf_counter()

    source_mode = (
        "hybrid_remote_ct_local_seg"
        if (args.remote and args.seg_source and not args.ct_source)
        else ("remote_streaming" if args.remote else "local_archives")
    )

    try:
        for idx, cid in enumerate(sharded_ids, start=1):
            key = (cid, args.view_id)
            if key in reusable:
                records.append(reusable[key])
                print(
                    f"[{idx}/{len(sharded_ids)}] {cid} ({args.view_id}): reused verified export",
                    file=sys.stderr,
                )
                continue

            split = assign_drr_views_to_split(cid, split_manifest)
            print(
                f"[{idx}/{len(sharded_ids)}] Loading & auditing {cid} (split={split})...",
                file=sys.stderr,
            )
            assert ct_source is not None and seg_source is not None
            audit_rec, vol = audit_case(
                ct_source,
                seg_source,
                cid,
                qa_config=ct_qa_cfg,
                author_errata=errata,
                split=split,
            )
            if vol is None or audit_rec.qa_status != "valid":
                skipped_ct_qa.append(
                    {
                        "ct_id": cid,
                        "split": split,
                        "ct_qa_status": audit_rec.qa_status,
                        "ct_qa_reasons": audit_rec.qa_reasons,
                    }
                )
                print(
                    f"  [CT QA excluded] {cid}: {audit_rec.qa_reasons}",
                    file=sys.stderr,
                )
                continue

            result = render_pa_drr(
                vol,
                camera_config,
                view_id=args.view_id,
                qa_config=drr_qa_cfg,
                device=args.device,
            )
            drr_rec = export_drr_sample(result, out_dir, split_manifest=split_manifest)
            records.append(drr_rec)
            newly_rendered += 1

            if overlays_dir is not None:
                if result.qa_status != "valid" and len(saved_excluded_overlays) < 50:
                    ov_path = (
                        overlays_dir
                        / f"{result.ct_id}_{result.view_id}_EXCLUDED_drr_qa.png"
                    )
                    save_drr_qa_overlay(result, ov_path)
                    saved_excluded_overlays.append(ov_path.as_posix())
                elif len(saved_overlays) < args.qa_overlays_limit:
                    ov_path = (
                        overlays_dir / f"{result.ct_id}_{result.view_id}_drr_qa.png"
                    )
                    save_drr_qa_overlay(result, ov_path)
                    saved_overlays.append(ov_path.as_posix())

            print(
                f"  -> {result.ct_id} [{split}] QA={result.qa_status.upper()} | "
                f"ribs={int(result.valid_channels.sum())}/20 | "
                f"overlap={result.overlap_stats['overlap_pixel_count']}px "
                f"({result.overlap_stats['overlap_fraction_of_union'] * 100:.1f}%) | "
                f"render={result.effective_geometry['render_time_sec']:.2f}s | "
                f"png={drr_rec['image_size_bytes'] // 1024}KB npz={drr_rec['mask_size_bytes'] // 1024}KB",
                file=sys.stderr,
            )

            # Explicitly release ~300 MB 3D CT volume from RAM after each case
            del vol, result
            gc.collect()
            if newly_rendered % 25 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Periodic atomic manifest checkpoint so --resume recovers after crash/preemption
            if args.checkpoint_every > 0 and (
                newly_rendered % args.checkpoint_every == 0
            ):
                write_drr_manifest(
                    manifest_path,
                    records,
                    split_manifest,
                    camera_config,
                    ct_manifest_sha256=ct_manifest_sha256,
                    dataset_info={
                        "source_mode": source_mode,
                        "camera_config_path": Path(args.camera_config).as_posix(),
                        "split_manifest_path": split_path.as_posix(),
                        "shard_index": args.shard_index,
                        "num_shards": args.num_shards,
                        "status": "in_progress_checkpoint",
                        "completed_so_far": len(records),
                        "requested_ct_count": len(sharded_ids),
                    },
                )
    except BaseException:
        if newly_rendered > 0 and records:
            try:
                write_drr_manifest(
                    manifest_path,
                    records,
                    split_manifest,
                    camera_config,
                    ct_manifest_sha256=ct_manifest_sha256,
                    dataset_info={
                        "source_mode": source_mode,
                        "camera_config_path": Path(args.camera_config).as_posix(),
                        "split_manifest_path": split_path.as_posix(),
                        "shard_index": args.shard_index,
                        "num_shards": args.num_shards,
                        "status": "interrupted_checkpoint",
                        "completed_so_far": len(records),
                        "requested_ct_count": len(sharded_ids),
                    },
                )
                print(
                    f"[checkpoint] Saved emergency checkpoint with {len(records)} records to {manifest_path}",
                    file=sys.stderr,
                )
            except (OSError, ValueError, TypeError) as cp_exc:
                print(
                    f"[warn] Failed to flush emergency checkpoint manifest: {cp_exc}",
                    file=sys.stderr,
                )
        raise

    dataset_info = {
        "source_mode": source_mode,
        "camera_config_path": Path(args.camera_config).as_posix(),
        "split_manifest_path": split_path.as_posix(),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "requested_ct_count": len(sharded_ids),
        "skipped_ct_qa_count": len(skipped_ct_qa),
        "skipped_ct_qa_cases": skipped_ct_qa,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }

    # Build and verify manifest + all disk SHA-256 checksums BEFORE atomically writing final manifest
    manifest = build_drr_manifest(
        records,
        split_manifest,
        camera_config,
        ct_manifest_sha256=ct_manifest_sha256,
        dataset_info=dataset_info,
    )
    validate_drr_manifest(
        manifest,
        split_manifest=split_manifest,
        dataset_root=out_dir,
        verify_file_checksums=True,
    )
    _atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))

    summary = {
        "drr_manifest_path": manifest_path.as_posix(),
        "drr_manifest_sha256": manifest["sha256"],
        "ct_split_sha256": manifest["ct_split_sha256"],
        "camera_config_sha256": manifest["camera_config_sha256"],
        "counts": manifest["counts"],
        "qa_status_counts": manifest["qa_status_counts"],
        "skipped_ct_qa": skipped_ct_qa,
        "saved_qa_overlays": saved_overlays,
        "saved_excluded_qa_overlays": saved_excluded_overlays,
        "total_exported_mb": round(
            sum(r["image_size_bytes"] + r["mask_size_bytes"] for r in records)
            / (1024 * 1024),
            2,
        ),
        "elapsed_seconds": dataset_info["elapsed_seconds"],
    }
    if overlays_dir is not None:
        overlays_dir.mkdir(parents=True, exist_ok=True)
        summary_name = (
            f"drr_qa_summary_shard{args.shard_index:03d}of{args.num_shards:03d}.json"
            if args.num_shards > 1
            else "drr_qa_summary.json"
        )
        _atomic_write_bytes(
            overlays_dir / summary_name, json.dumps(summary, indent=2).encode("utf-8")
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException as exc:
        if not isinstance(exc, (SystemExit, KeyboardInterrupt)):
            tb = traceback.format_exc()
            print(
                f"[FATAL] render_drr_dataset.py unhandled exception:\n{tb}",
                flush=True,
            )
            print(
                f"[FATAL] render_drr_dataset.py unhandled exception:\n{tb}",
                file=sys.stderr,
                flush=True,
            )
        raise
