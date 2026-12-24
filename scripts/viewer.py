"""Run the local RibMap-X viewer from a repository checkout."""

import argparse
import os
import sys
from pathlib import Path

import torch
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.app.imaging import sample_bytes
from ribmapx.app.inference import DEFAULT_RELEASE, Pipeline
from ribmapx.app.pacs import Archive
from ribmapx.app.server import SAMPLE_PATH, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--fetch-sample",
        action="store_true",
        help="Stage the checksum-pinned CC0 film once",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--release", type=Path, help="Local S0/S1 release directory")
    group.add_argument(
        "--no-seg", action="store_true", help="Viewer only, skip default SEG-S1"
    )
    parser.add_argument(
        "--detector", type=Path, help="Local post-NMS fracture ONNX graph"
    )
    args = parser.parse_args()
    release = args.release
    if not release and not args.no_seg and DEFAULT_RELEASE.is_dir():
        release = DEFAULT_RELEASE
    if args.fetch_sample:
        sample_bytes(SAMPLE_PATH, fetch=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    pipeline = Pipeline.local(release, args.detector, args.device)
    print("Segmentation:", pipeline.segmentation or "not configured", flush=True)
    print("Detector:", pipeline.detector_sha or "not configured", flush=True)
    uvicorn.run(
        create_app(pipeline, archive=Archive.configured()),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
