"""Download individual VinBigData competition DICOMs via the official SDK."""

from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol
from zipfile import ZipFile, is_zipfile

from ribmapx.detection.release import release_path, require
from ribmapx.preprocessing.vindr import MAX_BYTES

COMPETITION = "vinbigdata-chest-xray-abnormalities-detection"
DOWNLOAD_WORKERS = 4


class _KaggleApi(Protocol):
    def competition_download_file(
        self,
        competition: str,
        file_name: str,
        path: str,
        *,
        quiet: bool,
        unzip: bool,
    ) -> None: ...


def _fetch(api: _KaggleApi, root: Path, remote: str, destination: str) -> None:
    target = release_path(root, destination)
    expected_name = Path(remote).name
    with TemporaryDirectory(prefix="kaggle-", dir=root) as directory:
        api.competition_download_file(
            COMPETITION, remote, directory, quiet=True, unzip=False
        )
        paths = [p for p in Path(directory).rglob("*") if p.is_file()]
        require(len(paths) == 1, "Kaggle did not return a single requested file")
        file = paths[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        if is_zipfile(file):
            with ZipFile(file) as archive:
                entries = [entry for entry in archive.infolist() if not entry.is_dir()]
                require(
                    len(entries) == 1
                    and entries[0].filename in {expected_name, remote}
                    and 0 < entries[0].file_size <= MAX_BYTES,
                    "Kaggle archive does not contain the single expected DICOM",
                )
                with archive.open(entries[0]) as stream, target.open("xb") as out:
                    shutil.copyfileobj(stream, out, length=1024**2)
        else:
            require(
                file.name == expected_name and 0 < file.stat().st_size <= MAX_BYTES,
                "Kaggle returned an unexpected DICOM file",
            )
            file.replace(target)


def download_kaggle(root: Path, files: dict[str, str]) -> None:
    """Use the user's own Kaggle access. SDK output may contain image identifiers."""
    status = sys.stderr
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            jobs = list(files.items())
            with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
                for start in range(0, len(jobs), DOWNLOAD_WORKERS):
                    batch = jobs[start : start + DOWNLOAD_WORKERS]
                    futures = [
                        pool.submit(_fetch, api, root, remote, destination)
                        for remote, destination in batch
                    ]
                    for future in futures:
                        future.result()
                    done = start + len(batch)
                    if done % 100 == 0 or done == len(jobs):
                        print(f"Kaggle download {done}/{len(jobs)}", file=status)
    except ImportError:
        raise ValueError(
            "Install kaggle==2.2.5 and six==1.17.0 in the FRAC-03 environment"
        ) from None
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code in (130, 143):
            raise
        raise ValueError(
            f"Kaggle transfer failed ({type(exc).__name__}). Check SDK, Kaggle login, accepted competition rules, node network and scratch."
        ) from None
