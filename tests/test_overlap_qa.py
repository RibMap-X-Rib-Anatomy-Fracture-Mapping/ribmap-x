"""Offline end-to-end smoke for ZIP, directory, square resize, and polarity."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/frac01/overlap_qa.py"


def make_png(image):
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_zip_and_pilot():
    x, y = np.meshgrid(np.linspace(0, 1, 180), np.linspace(0, 1, 240))
    first = ((np.sin(14 * x + 10 * y) + np.cos(41 * y) + 2) * 63).astype("uint8")
    second = ((np.sin(9 * x - 8 * y) + np.cos(32 * x) + 2) * 63).astype("uint8")
    with tempfile.TemporaryDirectory(dir=SCRIPT.parent) as temp:
        root = Path(temp)
        s0 = root / "s0.zip"
        with ZipFile(s0, "w") as archive:
            archive.writestr("Data/train/img/one.png", make_png(first))
            archive.writestr("Data/val/img/two.png", make_png(second))
        manifest = {
            "partitions": {"train": ["s0-one"], "val": [], "test": ["s0-two"]},
            "records": {
                "s0-one": {"path": "source/one.png"},
                "s0-two": {"path": "source/two.png"},
            },
        }
        sha = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        )
        split_manifest = root / "s0.json"
        split_manifest.write_text(json.dumps({**manifest, "sha256": sha.hexdigest()}))
        resized = root / "resized"
        resized.mkdir()
        for part, image_id, cl in (
            ("train", "candidate-one", "Rib fracture"),
            ("test", "candidate-two", "No finding"),
        ):
            suffix = f"image_id,class_name\n{image_id},{cl}\n"
            (root / f"annotations_{part}.csv").write_text(suffix)
            (resized / f"{part}_384.csv").write_text(suffix)
        sources = root / "pilot"
        sources.mkdir()
        inverted = 255 - cv2.resize(first, (384, 384))
        (sources / "candidate-one.png").write_bytes(make_png(inverted))
        kaggle = root / "test.zip"
        with ZipFile(kaggle, "w") as archive:
            archive.writestr("train/candidate-one.png", make_png(inverted))
            archive.writestr(
                "test/candidate-two.png", make_png(cv2.resize(second, (384, 384)))
            )
        output = root / "result.json"
        for source, full in ((sources, False), (kaggle, True)):
            command = [
                sys.executable,
                "-B",
                str(SCRIPT),
                "--source",
                str(source),
                "--s0-zip",
                str(s0),
                "--s0-split",
                str(split_manifest),
                "--annotations",
                str(root),
                "--csv-384-dir",
                str(resized),
                "--output",
                str(output),
                "--workers",
                "1",
            ]
            subprocess.run(command, check=True)
            report = json.loads(output.read_text(encoding="utf-8"))
            assert report["coverage"]["full_csv_coverage"] is full
            one, two = report["s0_ranked_candidates"]
            assert one["ranked_matches"][0]["kaggle_image_id"] == "candidate-one"
            assert one["ranked_matches"][0]["polarity"] == "inverted"
            assert one["ranked_matches"][0]["score"] > 0.98
            if full:
                assert two["ranked_matches"][0]["kaggle_image_id"] == "candidate-two"
                assert two["ranked_matches"][0]["polarity"] == "same"
            else:
                assert (
                    report["coverage"]["missing_or_failed_by_kaggle_split"]["test"] == 1
                )


if __name__ == "__main__":
    test_zip_and_pilot()
    print("ZIP and directory smoke passed")
