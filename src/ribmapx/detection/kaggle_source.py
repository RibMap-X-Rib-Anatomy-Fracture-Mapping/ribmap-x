"""Download individual VinBigData competition DICOMs via the official SDK."""

from __future__ import annotations

import errno
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, TextIO
from urllib.parse import urlsplit
from zipfile import ZipFile, is_zipfile

from ribmapx.detection.release import release_path, require
from ribmapx.preprocessing.vindr import MAX_BYTES

COMPETITION = "vinbigdata-chest-xray-abnormalities-detection"
DOWNLOAD_WORKERS = 2
RETRY_DELAYS = (2, 5, 10)
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


class _KaggleTransferError(ValueError):
    """A sanitized download error fit for Slurm logs."""


def _host(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    request = getattr(exc, "request", None)
    url = getattr(response, "url", None) or getattr(request, "url", None)
    if not isinstance(url, str):
        return "unknown"
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return "unknown"
    return host if re.fullmatch(r"[a-z0-9.-]{1,253}", host) else "unknown"


def _with_retry(action: Callable[[], None], phase: str, log: TextIO) -> None:
    from requests import exceptions as errors

    attempts = len(RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        try:
            action()
            return
        except errors.RequestException as exc:
            response = getattr(exc, "response", None)
            code = getattr(response, "status_code", None)
            network_error = isinstance(
                exc,
                (errors.Timeout, errors.ConnectionError, errors.ChunkedEncodingError),
            ) and not isinstance(exc, errors.SSLError)
            retryable = network_error or (
                isinstance(exc, errors.HTTPError) and code in RETRYABLE_HTTP
            )
            kind = f"HTTP {code}" if isinstance(code, int) else type(exc).__name__
            detail = f"Kaggle {phase}: {kind}, host={_host(exc)}"
            if retryable and attempt < attempts:
                delay = RETRY_DELAYS[attempt - 1]
                retry_after = getattr(response, "headers", {}).get("Retry-After", "")
                if isinstance(retry_after, str) and re.fullmatch(
                    r"[0-9]{1,4}", retry_after
                ):
                    delay = max(delay, min(60, int(retry_after)))
                print(
                    f"{detail}. Attempt {attempt}/{attempts}; retry in {delay}s.",
                    file=log,
                    flush=True,
                )
                time.sleep(delay)
                continue
            if code in (401, 403):
                hint = "Check this account and the accepted competition rules."
            elif isinstance(exc, errors.SSLError):
                hint = "Check the HTTPS certificate chain or the UIT-approved proxy."
            elif network_error:
                hint = "Check outbound HTTPS to this host from the compute node."
            else:
                hint = "Check Kaggle availability and the requested competition file."
            raise _KaggleTransferError(
                f"{detail} after {attempt} attempt(s). {hint}"
            ) from None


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
            print("Kaggle authentication", file=status, flush=True)
            _with_retry(api.authenticate, "authentication", status)
            jobs = list(files.items())
            require(bool(jobs), "No Kaggle DICOMs to download")
            free = shutil.disk_usage(root).free / 2**30
            print(
                f"Kaggle first DICOM; scratch free {free:.1f} GiB",
                file=status,
                flush=True,
            )

            def fetch(remote: str, destination: str) -> None:
                _with_retry(
                    lambda: _fetch(api, root, remote, destination),
                    "DICOM download",
                    status,
                )

            fetch(*jobs[0])
            print(f"Kaggle download 1/{len(jobs)}", file=status, flush=True)
            with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
                for start in range(1, len(jobs), DOWNLOAD_WORKERS):
                    batch = jobs[start : start + DOWNLOAD_WORKERS]
                    futures = [
                        pool.submit(fetch, remote, destination)
                        for remote, destination in batch
                    ]
                    for future in futures:
                        future.result()
                    done = start + len(batch)
                    if done // 100 != start // 100 or done == len(jobs):
                        print(
                            f"Kaggle download {done}/{len(jobs)}",
                            file=status,
                            flush=True,
                        )
    except _KaggleTransferError:
        raise
    except ImportError:
        raise ValueError(
            "Install the complete requirements_frac03.txt in the FRAC-03 environment"
        ) from None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise ValueError("Kaggle download ran out of node scratch space") from None
        raise ValueError(f"Kaggle local file error ({type(exc).__name__})") from None
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code in (130, 143):
            raise
        raise ValueError(
            f"Kaggle transfer failed ({type(exc).__name__}). Check SDK, Kaggle login, accepted competition rules, node network and scratch."
        ) from None
