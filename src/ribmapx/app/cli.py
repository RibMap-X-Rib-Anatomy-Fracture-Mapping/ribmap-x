"""Packaged CLI launcher for the local RibMap-X workstation server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import uvicorn

from ribmapx.app.imaging import sample_bytes
from ribmapx.app.inference import DEFAULT_RELEASE, Pipeline
from ribmapx.app.pacs import Archive
from ribmapx.app.server import SAMPLE_PATH, create_app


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


def resolve_startup_pipeline(
    args: argparse.Namespace, *, default_release: Path | None = None
) -> Pipeline:
    """Resolve CLI flags into a single startup-verified ``Pipeline``."""
    fallback_release = DEFAULT_RELEASE if default_release is None else default_release
    seg_disabled = args.no_seg or args.seg_model == "none"
    det_disabled = args.no_det or args.det_model == "none"

    seg_path: Path | None = (
        None if seg_disabled else (args.release or args.seg_checkpoint)
    )
    det_path: Path | None = None if det_disabled else args.detector

    # Preserve legacy `--release <dir>` check_viewer.py behavior ONLY for explicit
    # release directories when no detector flag was passed.
    if (
        args.release is not None
        and args.release.is_dir()
        and args.det_model is None
        and args.detector is None
        and not args.no_det
    ):
        det_disabled = True

    if seg_disabled:
        seg_id: str | None = None
    elif seg_path is not None or args.seg_model is not None:
        seg_id = args.seg_model
    elif fallback_release.is_dir():
        seg_path = fallback_release
        seg_id = None
    else:
        seg_id = "SEG-S1"

    if det_disabled:
        det_id: str | None = None
    elif det_path is not None:
        det_id = args.det_model
    else:
        det_id = args.det_model or "F1-PROJECTED"

    if seg_id is None and seg_path is None and det_id is None and det_path is None:
        return Pipeline.local(device=args.device, det_device=args.det_device)

    # Per-branch SHA verification: NEVER disable registry SHA on HF fetches or
    # standalone checkpoint files; only relax registry SHA for a branch that
    # explicitly points at a locally repackaged release directory (whose own
    # config.json + experiment.json + model.safetensors digest is still verified).
    verify_seg_registry_sha = not (seg_path is not None and seg_path.is_dir())
    verify_det_registry_sha = not (det_path is not None and det_path.is_dir())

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
        verify_seg_registry_sha=verify_seg_registry_sha,
        verify_det_registry_sha=verify_det_registry_sha,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.fetch_sample:
        sample_bytes(SAMPLE_PATH, fetch=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    pipeline = resolve_startup_pipeline(args)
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
