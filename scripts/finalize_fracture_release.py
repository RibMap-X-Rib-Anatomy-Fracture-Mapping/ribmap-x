"""Verify reviewed VinDr-CXR decisions against DICOMs and publish an off-Git release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from pydicom.errors import InvalidDicomError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ribmapx.detection.real_staging import stage_review_data
from ribmapx.detection.release import (
    file_sha,
    load_real,
    read_json,
    release_path,
    require,
    reviewed_real_rows,
)
from ribmapx.preprocessing.vindr import Source, read_image


class _HashedSource(Source):
    def read(self, name: str) -> bytes:
        raw = super().read(name)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        return raw


def finalize(bundle: Path, review: Path, root: Path, output: Path) -> dict:
    """Preserve reader decisions. Verify pixels before writing the release."""
    require(not output.exists(), "Output already exists")
    digest = file_sha(review)
    doc = read_json(review, digest)
    partitions, _ = reviewed_real_rows(bundle, review, digest)
    images = {
        key: {
            name: review_row[name] for name in ("label_group", "split", "image_status")
        }
        for key, review_row in doc["images"].items()
    }
    for part in partitions.values():
        for key, row in part:
            path = release_path(root, row["image_relpath"])
            require(
                path.is_file() and path.suffix.lower() in {".dcm", ".dicom"},
                "Expected original DICOM for each retained review row",
            )
            source = _HashedSource(path.parent)
            try:
                image = read_image(source, path.name)
            except (InvalidDicomError, ValueError, OSError, RuntimeError):
                raise ValueError("A retained DICOM could not be decoded") from None
            require(
                row["shape_hw"] == list(image.shape),
                "Reviewed dimensions differ from DICOM",
            )
            require(
                row.get("image_sha256") in (None, source.sha256),
                "DICOM bytes changed after review",
            )
            images[key].update(
                image_relpath=row["image_relpath"],
                image_sha256=source.sha256,
                shape_hw=list(image.shape),
                boxes=row["boxes"],
                ignore_boxes=row["ignore_boxes"],
            )
    release = {
        field: doc[field]
        for field in (
            "schema_version",
            "source",
            "class_names",
            "bbox_format",
            "partitions_sha256",
            "review_ref",
        )
    }
    release["images"] = images
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "release.json"
        candidate.write_text(
            json.dumps(release, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        candidate.chmod(0o600)
        sha256 = file_sha(candidate)
        cohort = load_real(bundle, candidate, root, sha256)
        os.link(candidate, output)
    return {"sha256": sha256, "counts": cohort.provenance["counts"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dicom-root", type=Path)
    source.add_argument("--download-source", choices=("kaggle", "physionet"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not args.output.exists(), "Output already exists")
        ctx = (
            stage_review_data(args.bundle, args.review, args.download_source)
            if args.download_source
            else nullcontext(args.dicom_root)
        )
        with ctx as root:
            result = finalize(args.bundle, args.review, root, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
