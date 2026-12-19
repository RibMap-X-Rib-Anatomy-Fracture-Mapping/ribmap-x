"""Fetch 352-byte NIfTI-1 headers for the 500 released RibFrac CTs via HTTP Range.

Reads only the ZIP central directory tail and each member's leading compressed
bytes from the official Zenodo RibFrac archives (without downloading ~60 GB of
full CT volumes), decompressing just the 352-byte NIfTI-1 header for geometry
verification in ``scripts/frac01/verify_ct_headers.py``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ribmapx.drr.ribseg_data import DEFAULT_HTTP_USER_AGENT, RIBFRAC_ZENODO_RECORDS

NIFTI1_HEADER_SIZE = 352
NIFTI1_MAGIC = b"n+1\x00"
DEFAULT_TAIL_BYTES = 65_536
PREFIX_FETCH_SIZES = (4_096, 65_536)
RELEASED_SUBSETS = frozenset({"train_part1", "train_part2", "val"})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$", re.IGNORECASE)

RangeFetcher = Callable[[str, str], tuple[bytes, int]]


class _OffsetBytesIO(io.BytesIO):
    """BytesIO view positioned at a non-zero byte offset inside a remote file."""

    def __init__(self, data: bytes, base_offset: int) -> None:
        super().__init__(data)
        self._base_offset = base_offset

    def tell(self) -> int:
        return super().tell() + self._base_offset

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset - self._base_offset
            if target < 0:
                raise ValueError("Seek before buffered tail window")
            return super().seek(target, io.SEEK_SET) + self._base_offset
        return super().seek(offset, whence) + self._base_offset


def parse_content_range(header_value: str) -> tuple[int, int, int]:
    """Parse an HTTP Content-Range header into (start, end, total_size)."""
    match = _CONTENT_RANGE_RE.fullmatch(header_value.strip())
    if match is None:
        raise ValueError(f"Invalid Content-Range header: {header_value!r}")
    start, end, total = (int(group) for group in match.groups())
    if start > end or end >= total:
        raise ValueError(f"Out-of-bounds Content-Range: {header_value!r}")
    return start, end, total


def fetch_http_range(
    url: str,
    byte_range: str,
    *,
    timeout: float = 25.0,
    max_retries: int = 6,
) -> tuple[bytes, int]:
    """Fetch a single HTTP byte range (e.g. ``'0-4095'`` or ``'-65536'``)."""
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={byte_range}",
                "User-Agent": DEFAULT_HTTP_USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                content_range = resp.headers.get("Content-Range", "")
                if status != 206 or not content_range:
                    raise RuntimeError(
                        f"Expected HTTP 206 with Content-Range for {url}, got {status}"
                    )
                start, end, _ = parse_content_range(content_range)
                expected_len = end - start + 1
                if not byte_range.startswith("-"):
                    req_start = int(byte_range.split("-", 1)[0])
                    if start != req_start:
                        raise RuntimeError(
                            f"Range start mismatch: requested {req_start}, got {start}"
                        )
                payload = resp.read(expected_len + 1)
                if len(payload) != expected_len:
                    raise RuntimeError(
                        f"Range length mismatch: expected {expected_len}, got {len(payload)}"
                    )
                return payload, start
        except urllib.error.HTTPError as exc:
            wait = 65.0 if exc.code == 429 else 3.0 + attempt * 3.0
            if attempt + 1 == max_retries:
                raise RuntimeError(
                    f"HTTP {exc.code} fetching range {byte_range} from {url}"
                ) from exc
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            if attempt + 1 == max_retries:
                raise RuntimeError(
                    f"Failed fetching range {byte_range} from {url}: {exc}"
                ) from exc
            time.sleep(3.0 + attempt * 3.0)
    raise RuntimeError(f"Exhausted retries fetching range {byte_range} from {url}")


def list_remote_image_members(
    url: str,
    *,
    fetcher: RangeFetcher = fetch_http_range,
    tail_bytes: int = DEFAULT_TAIL_BYTES,
) -> list[zipfile.ZipInfo]:
    """Read only the ZIP central directory tail and list ``*-image.nii.gz`` entries."""
    tail_data, base_offset = fetcher(url, f"-{tail_bytes}")
    with zipfile.ZipFile(_OffsetBytesIO(tail_data, base_offset)) as archive:
        return [
            info
            for info in archive.infolist()
            if info.filename.endswith("-image.nii.gz")
        ]


def extract_nifti_header_from_zip_member_prefix(
    prefix: bytes,
    info: zipfile.ZipInfo,
) -> bytes | None:
    """Extract the 352-byte NIfTI-1 header from a ZIP local-header byte prefix.

    Returns ``None`` if ``prefix`` is too short to decompress all 352 header bytes.
    """
    if len(prefix) < 30 or prefix[:4] != b"PK\x03\x04":
        raise ValueError(f"{info.filename}: invalid ZIP local file header signature")
    name_len, extra_len = struct.unpack_from("<HH", prefix, 26)
    data_offset = 30 + name_len + extra_len
    if len(prefix) < data_offset:
        return None
    local_name = prefix[30 : 30 + name_len].decode("utf-8")
    if local_name != info.filename:
        raise ValueError(
            f"ZIP local filename mismatch: expected {info.filename!r}, got {local_name!r}"
        )
    member_bytes = prefix[data_offset:]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        gzip_stream = zlib.decompressobj(-15).decompress(member_bytes, 70_000)
    elif info.compress_type == zipfile.ZIP_STORED:
        gzip_stream = member_bytes
    else:
        raise ValueError(
            f"{info.filename}: unsupported ZIP compression type {info.compress_type}"
        )
    header = zlib.decompressobj(31).decompress(gzip_stream, NIFTI1_HEADER_SIZE)
    if len(header) < NIFTI1_HEADER_SIZE:
        return None
    if header[344:348] != NIFTI1_MAGIC:
        raise ValueError(f"{info.filename}: expected NIfTI-1 single-file magic n+1")
    return header


def fetch_member_header(
    url: str,
    info: zipfile.ZipInfo,
    output_dir: Path,
    *,
    fetcher: RangeFetcher = fetch_http_range,
) -> Path:
    """Download and cache the 352-byte NIfTI header for one ZIP member."""
    out_path = output_dir / f"{Path(info.filename).name}.header"
    if out_path.is_file() and out_path.stat().st_size == NIFTI1_HEADER_SIZE:
        return out_path
    offset = info.header_offset
    for span in PREFIX_FETCH_SIZES:
        prefix, _ = fetcher(url, f"{offset}-{offset + span - 1}")
        header = extract_nifti_header_from_zip_member_prefix(prefix, info)
        if header is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(header)
            return out_path
    raise RuntimeError(f"{info.filename}: unable to decompress 352-byte NIfTI header")


def fetch_released_headers(
    output_dir: Path,
    *,
    workers: int = 3,
    fetcher: RangeFetcher = fetch_http_range,
) -> list[Path]:
    """Fetch all 500 released RibFrac CT headers from official Zenodo archives."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, zipfile.ZipInfo]] = []
    for record in RIBFRAC_ZENODO_RECORDS:
        if record["subset"] not in RELEASED_SUBSETS:
            continue
        url = str(record["url"])
        members = list_remote_image_members(url, fetcher=fetcher)
        if len(members) != int(record["expected_cases"]):
            raise ValueError(
                f"{record['filename']}: expected {record['expected_cases']} image members, "
                f"found {len(members)}"
            )
        jobs.extend((url, info) for info in members)
    if len(jobs) != 500:
        raise ValueError(f"Expected 500 released RibFrac CT headers, found {len(jobs)}")
    paths: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(fetch_member_header, url, info, output_dir, fetcher=fetcher)
            for url, info in jobs
        ]
        for fut in concurrent.futures.as_completed(futures):
            paths.append(fut.result())
    return sorted(paths)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ct_headers"),
        help="Destination directory for 352-byte NIfTI headers (default: outputs/ct_headers).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Concurrent HTTP Range workers (default: 3).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    paths = fetch_released_headers(args.output_dir, workers=args.workers)
    print(f"Fetched/verified {len(paths)} NIfTI headers in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
