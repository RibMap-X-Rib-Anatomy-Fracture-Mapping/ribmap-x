"""Packaged CLI launcher for the local RibMap-X workstation server."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import uvicorn

from ribmapx.app.bundle import deployment_manifest
from ribmapx.app.imaging import sample_bytes
from ribmapx.app.inference import Pipeline
from ribmapx.app.pacs import Archive
from ribmapx.app.server import create_app, default_sample_path
from ribmapx.pipeline.registry import runtime_home


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1; use 0.0.0.0 only inside a container)",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--fetch-sample",
        action="store_true",
        help="Stage the checksum-pinned CC0 film once",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Primary inference device: auto, cpu, cuda, or cuda:N",
    )
    parser.add_argument(
        "--det-device",
        default=None,
        help="Optional separate device for the fracture detector",
    )
    parser.add_argument(
        "--seg-model",
        choices=("SEG-S1", "SEG-S0", "none"),
        default=None,
        help="Pinned segmentation model (default: SEG-S1)",
    )
    parser.add_argument(
        "--det-model",
        choices=("F1-PROJECTED", "F0", "none"),
        default=None,
        help="Pinned fracture detector (default: F1-PROJECTED)",
    )
    parser.add_argument(
        "--score-mode",
        choices=("default", "val_fp_0.5"),
        default="default",
        help="Locked operating threshold mode from xraydar_val_locked_v1.json",
    )
    seg_group = parser.add_mutually_exclusive_group()
    seg_group.add_argument(
        "--release",
        type=Path,
        help=(
            "Local S0/S1 release directory (preserves legacy viewer-only check behavior "
            "without a detector unless --det-model or --detector is also supplied)"
        ),
    )
    seg_group.add_argument(
        "--seg-checkpoint",
        type=Path,
        help="Local verified segmentation checkpoint file (.safetensors/.pt); requires --seg-model",
    )
    seg_group.add_argument(
        "--no-seg", action="store_true", help="Disable rib segmentation branch"
    )
    det_group = parser.add_mutually_exclusive_group()
    det_group.add_argument(
        "--detector",
        "--det-checkpoint",
        dest="detector",
        type=Path,
        help=(
            "Local FRAC-03 F0/F1 release directory or verified checkpoint (.safetensors/.pt; "
            "standalone checkpoint files require --det-model)"
        ),
    )
    det_group.add_argument(
        "--no-det", action="store_true", help="Disable fracture detection branch"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional Hugging Face cache directory",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use locally cached/staged artifacts only (disable HF network fetches)",
    )
    return parser


@dataclass(frozen=True)
class ModelChoice:
    model: str | None
    path: Path | None
    registry_required: bool = True


def startup_models(
    *,
    seg_model: str | None,
    det_model: str | None,
    seg_path: Path | None,
    det_path: Path | None,
    no_seg: bool,
    no_det: bool,
    default_release: Path | None = None,
) -> tuple[ModelChoice, ModelChoice]:
    """Apply the same precedence to preflight and viewer. No network access here."""
    home = runtime_home()
    manifest = deployment_manifest(home)
    bundled = manifest["bundled_models"] if manifest else {}
    legacy = bool(
        seg_path
        and seg_path.is_dir()
        and det_model is None
        and det_path is None
        and not no_seg
        and seg_model != "none"
    )

    def choose(
        task: str,
        requested: str | None,
        path: Path | None,
        disabled: bool,
        default: str,
    ) -> ModelChoice:
        if disabled or requested == "none":
            return ModelChoice(None, None)
        if path is not None:
            # Preserve the explicit local research directory contract.
            return ModelChoice(requested, path, not path.is_dir())
        entry = bundled.get(task)
        if entry and requested in (None, entry["model_id"]):
            return ModelChoice(entry["model_id"], home / entry["bundle_path"])
        if task == "segmentation" and not manifest and requested is None:
            folder = default_release or home / "outputs/hf_release/rib-seg-drr-ft"
            if folder.is_dir():
                return ModelChoice(None, folder, default_release is None)
        return ModelChoice(requested or default, None)

    return (
        choose("segmentation", seg_model, seg_path, no_seg, "SEG-S1"),
        choose("detection", det_model, det_path, no_det or legacy, "F1-PROJECTED"),
    )


def resolve_startup_pipeline(
    args: argparse.Namespace, *, default_release: Path | None = None
) -> Pipeline:
    """Resolve CLI flags into a single startup-verified Pipeline."""
    seg, det = startup_models(
        seg_model=args.seg_model,
        det_model=args.det_model,
        seg_path=args.release or args.seg_checkpoint,
        det_path=args.detector,
        no_seg=args.no_seg,
        no_det=args.no_det,
        default_release=default_release,
    )
    seg_id, seg_path = seg.model, seg.path
    det_id, det_path = det.model, det.path
    if seg_id is None and seg_path is None and det_id is None and det_path is None:
        return Pipeline.local(device=args.device, det_device=args.det_device)

    return Pipeline.from_registry(
        seg_model=seg_id,
        det_model=det_id,
        seg_path=seg_path,
        det_path=det_path,
        score_mode=args.score_mode,
        device=args.device,
        det_device=args.det_device,
        cache_dir=args.cache_dir,
        local_files_only=args.offline,
        verify_seg_registry_sha=seg.registry_required,
        verify_det_registry_sha=det.registry_required,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    pipeline = resolve_startup_pipeline(args)
    if args.fetch_sample and not args.offline:
        sample_bytes(default_sample_path(), fetch=True)
    print("Segmentation:", pipeline.segmentation or "not configured", flush=True)
    print("Detector:", pipeline.detector_info or "not configured", flush=True)
    print(
        "Device:",
        pipeline.device,
        f"(detector: {pipeline.detector_device})" if pipeline.detector_device else "",
        flush=True,
    )
    uvicorn.run(
        create_app(pipeline, archive=Archive.configured()),
        host=args.host,
        port=args.port,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
