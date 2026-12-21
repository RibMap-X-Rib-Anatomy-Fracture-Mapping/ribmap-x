"""Stage the exact CT and mask sources paired with the locked S1 PA cohort."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile

from ribmapx.drr.ribseg_data import (
    MAX_COMPRESSED_NIFTI_BYTES,
    RIBFRAC_HF_REPO,
    RIBSEG_V2_GDRIVE_URL,
    internal_ct_id,
)
from ribmapx.preprocessing.fracture_data import official_split

CT_REVISION = "263b089c229474f3d89246c9d2cfb062e0fd328a"
HUB = f"https://huggingface.co/datasets/{RIBFRAC_HF_REPO}/resolve/{CT_REVISION}"
CT_INDEX = f"https://huggingface.co/api/datasets/{RIBFRAC_HF_REPO}/tree/{CT_REVISION}/images?limit=1000"
RIBSEG_ARCHIVE_SHA256 = (
    "6bf8a327f4a7f540a318caf66885e09d76fd8832a853806de4ad3d3ff4369714"
)
# Official train/validation labels, locked in the FRAC-01 handoff.
LABEL_FILES = (
    (
        3893508,
        "ribfrac-train-info-1.csv",
        "64dffc0a666b31750cc61ce4ee4f66c5b39e58487b69125076037452fd656f55",
    ),
    (
        3893498,
        "ribfrac-train-info-2.csv",
        "5dc4031bf8c5ae074b6b78fcdfe39421106fcafda2268e5a60c02b39caf895a7",
    ),
    (
        3893496,
        "ribfrac-val-info.csv",
        "3c0bce408aa491b7a42c23cc1dec1c73b67a86fdd5b3aabaaade8d1064f2e1de",
    ),
    (
        3893508,
        "ribfrac-train-labels-1.zip",
        "0350a55f51a908ec71ade64d2fdb7aba490903acbc0907e10697f0b61412ebb1",
    ),
    (
        3893498,
        "ribfrac-train-labels-2.zip",
        "c9b1715eb3095964e42f2bdeeb155055fac54757ad35a3cd4b8beb02367e90db",
    ),
    (
        3893496,
        "ribfrac-val-labels.zip",
        "f620d5bad3e6e4337dcca0c314e8ca980e8a889dde5b582dd16cad6f07950bf4",
    ),
)
GIB = 1024**3


def _fetch(
    url: str,
    target: Path,
    limit: int,
    *,
    digest: str | None = None,
    size: int | None = None,
) -> None:
    import requests

    partial = target.with_name(f"{target.name}.part")
    try:
        for attempt, delay in enumerate((2, 5, 15, None), 1):
            try:
                count = 0
                sha = hashlib.sha256()
                with (
                    requests.get(url, stream=True, timeout=(20, 120)) as response,
                    partial.open("wb") as stream,
                ):
                    response.raise_for_status()
                    for chunk in response.iter_content(1024**2):
                        count += len(chunk)
                        if count > limit:
                            raise ValueError(
                                "RibFrac download exceeds the source size limit"
                            )
                        sha.update(chunk)
                        stream.write(chunk)
                if not count or (size is not None and count != size):
                    raise requests.exceptions.ChunkedEncodingError(
                        "Incomplete file size"
                    )
                if digest is not None and sha.hexdigest() != digest:
                    raise ValueError(f"RibFrac SHA-256 mismatch for {target.name}")
                partial.replace(target)
                return
            except requests.RequestException as exc:
                code = exc.response.status_code if exc.response is not None else None
                transient = (
                    isinstance(
                        exc,
                        (
                            requests.ConnectionError,
                            requests.Timeout,
                            requests.exceptions.ChunkedEncodingError,
                        ),
                    )
                    and not isinstance(exc, requests.exceptions.SSLError)
                ) or code in {408, 429, 500, 502, 503, 504}
                detail = f"HTTP {code}" if code is not None else type(exc).__name__
                if not transient or delay is None:
                    raise ValueError(
                        f"RibFrac download failed for {target.name} ({detail})"
                    ) from None
                print(
                    f"RibFrac download retry {attempt}/4 ({detail})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
    finally:
        partial.unlink(missing_ok=True)


def eligible_records(manifest: dict) -> dict[str, dict]:
    return {
        row["ct_id"]: row
        for row in manifest["samples"]
        if row["view_id"] == "pa_00"
        and row["qa_status"] == "valid"
        and official_split(row["ct_id"]) in {"train", "val"}
    }


def _ct_download_plan(
    index: list[dict], records: dict[str, dict]
) -> list[tuple[str, int, str]]:
    files = {row["path"]: row for row in index if row["type"] == "file"}
    jobs = []
    for case in sorted(records, key=internal_ct_id):
        name = f"{case}-image.nii.gz"
        row = files.get(f"images/{name}", {})
        digest = records[case]["ct_sha256"]
        size = row.get("size")
        if (
            row.get("lfs", {}).get("oid") != digest
            or type(size) is not int
            or not 0 < size <= MAX_COMPRESSED_NIFTI_BYTES
        ):
            raise ValueError(f"CT mirror does not match locked S1 SHA-256 for {case}")
        jobs.append((name, size, digest))
    return jobs


def _extract(
    archive_path: Path, dest: Path, expected: dict[str, str | None]
) -> set[str]:
    found: set[str] = set()
    with ZipFile(archive_path) as archive:
        for item in archive.infolist():
            name = PurePosixPath(item.filename).name
            if name not in expected or item.is_dir():
                continue
            if name in found or not 0 < item.file_size <= MAX_COMPRESSED_NIFTI_BYTES:
                raise ValueError(f"Invalid or repeated RibFrac ZIP member {name}")
            target = dest / name
            with archive.open(item) as stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out, length=1024**2)
            if expected[name] is not None:
                with target.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != expected[name]
                    ):
                        raise ValueError(
                            f"RibSeg member does not match locked S1 SHA-256 for {name}"
                        )
            found.add(name)
    return found


@contextmanager
def stage_sources(
    records: dict[str, dict], ribseg_archive: Path | None = None
) -> Iterator[Path]:
    """Stream verified train/val CTs and public label archives into node scratch."""
    if not records or any(official_split(case) == "test" for case in records):
        raise ValueError("RibFrac staging requires train/validation cases only")
    scratch = Path(
        os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or gettempdir()
    ).resolve()
    if scratch.is_relative_to(Path("/datastore")):
        raise ValueError("RibFrac staging requires node scratch outside /datastore")
    with TemporaryDirectory(prefix="ribmapx-ribfrac-", dir=scratch) as directory:
        work = Path(directory)
        raw = work / "raw"
        raw.mkdir()
        index_path = work / "ct_index.json"
        _fetch(CT_INDEX, index_path, 4 * 1024**2)
        jobs = _ct_download_plan(json.loads(index_path.read_bytes()), records)
        required = sum(size for _, size, _ in jobs) + 2 * GIB
        if shutil.disk_usage(work).free < required:
            raise ValueError(
                f"RibFrac staging requires {required / GIB:.1f} GiB free on node scratch"
            )

        expected_labels = {f"{case}-label.nii.gz": None for case in records}
        labels: set[str] = set()
        for record, name, digest in LABEL_FILES:
            target = (work if name.endswith(".zip") else raw) / name
            _fetch(
                f"https://zenodo.org/records/{record}/files/{name}",
                target,
                32 * 1024**2,
                digest=digest,
            )
            if target.suffix == ".zip":
                labels.update(_extract(target, raw, expected_labels))
        if labels != set(expected_labels):
            raise ValueError(
                f"Missing {len(set(expected_labels) - labels)} official RibFrac instance masks"
            )

        if ribseg_archive is None:
            ribseg_archive = work / "ribseg_v2.zip"
            _fetch(
                RIBSEG_V2_GDRIVE_URL, ribseg_archive, GIB, digest=RIBSEG_ARCHIVE_SHA256
            )
        expected_ribs = {
            f"{case}-rib-seg.nii.gz": row["seg_sha256"] for case, row in records.items()
        }
        if _extract(ribseg_archive, raw, expected_ribs) != set(expected_ribs):
            raise ValueError(
                "RibSeg archive is missing anatomy masks for the locked S1 cohort"
            )

        def fetch_ct(job: tuple[str, int, str]) -> None:
            name, size, digest = job
            _fetch(f"{HUB}/images/{name}", raw / name, size, digest=digest, size=size)

        print(
            f"Staging {len(jobs)} exact S1-matched RibFrac CTs on node scratch",
            file=sys.stderr,
            flush=True,
        )
        workers = 6
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(jobs), workers):
                for _ in pool.map(fetch_ct, jobs[start : start + workers]):
                    done += 1
                    if done == 1 or done % 25 == 0 or done == len(jobs):
                        print(
                            f"RibFrac staged {done}/{len(jobs)} CTs",
                            file=sys.stderr,
                            flush=True,
                        )
        yield raw
