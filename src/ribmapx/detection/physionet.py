"""Stage explicitly released VinDr-CXR DICOMs on a Slurm compute node."""

from __future__ import annotations

import os
import re
import signal
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from ribmapx.detection.release import (
    approval,
    file_sha,
    release_path,
    require,
    reviewed_real_rows,
)
from ribmapx.preprocessing.vindr import MAX_BYTES


def _download(root: Path, files: dict[str, str]) -> None:
    try:
        from physionet import download
    except ImportError:
        raise ValueError(
            "Install physionet==0.11.0 in the FRAC-03 environment"
        ) from None
    try:
        # The SDK may report file names when transfers fail. Keep logs aggregate.
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            download(
                "vindr-cxr",
                version="1.0.0",
                output_dir=str(root),
                files=files,
                source="physionet",
                base_url="https://physionet.org",
                jobs=4,
                show_progress=False,
                verbose=False,
            )
    except Exception as exc:  # noqa: BLE001 - SDK error strings can contain image paths.
        raise ValueError(
            f"PhysioNet download failed ({type(exc).__name__}). Check access, node network and scratch."
        ) from None


@contextmanager
def stage_physionet(condition: str, bundle: Path, release: Path) -> Iterator[Path]:
    """Download the approved development cohort and remove it on job exit."""
    gate = approval(condition)
    parts, _ = reviewed_real_rows(
        bundle, release, gate["real"]["reviewed_release_sha256"]
    )
    require(
        bool(os.environ.get("SLURM_JOB_ID")), "PhysioNet staging requires a Slurm job"
    )
    scratch = Path(
        os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or "/tmp"
    ).resolve()
    require(
        scratch.is_dir() and not scratch.is_relative_to("/datastore"),
        "Set node-local SLURM_TMPDIR or TMPDIR outside /datastore",
    )

    def interrupted(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with tempfile.TemporaryDirectory(prefix="ribmapx-frac03-", dir=scratch) as temp:
            root = Path(temp)
            files = {}
            expected = {}
            for part in parts.values():
                for key, row in part:
                    target = release_path(root, row["image_relpath"])
                    digest = row["image_sha256"]
                    require(
                        bool(re.fullmatch(r"[0-9a-f]{32}", key))
                        and isinstance(digest, str)
                        and bool(re.fullmatch(r"[0-9a-f]{64}", digest))
                        and target.stem == key
                        and target.suffix.lower() in {".dcm", ".dicom"},
                        "Invalid original DICOM identity, path or checksum",
                    )
                    require(target not in expected, "Duplicate staging paths")
                    files[f"train/{key}.dicom"] = target.relative_to(root).as_posix()
                    expected[target] = digest
            require(bool(files), "No eligible DICOMs in release")
            print(
                f"Staging {len(files)} released DICOMs from PhysioNet", file=sys.stderr
            )
            _download(root, files)
            for target, digest in expected.items():
                require(
                    target.is_file()
                    and 0 < target.stat().st_size <= MAX_BYTES
                    and file_sha(target) == digest,
                    "Downloaded DICOM differs from the reviewed SHA-256 or exceeds the size limit",
                )
            print(f"Staged and verified {len(files)} DICOMs", file=sys.stderr)
            yield root
    finally:
        signal.signal(signal.SIGTERM, previous)
