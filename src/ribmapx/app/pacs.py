"""Read-only DICOMweb client. Server-owned endpoint, short-lived result handles."""

import base64
import io
import json
import os
import re
import secrets
import time
from email import policy
from email.parser import BytesParser
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlencode, urlsplit

import pydicom
from pydicom.uid import ExplicitVRLittleEndian

from .imaging import MAX_UPLOAD, InvalidFilm

_UID = re.compile(r"[0-9]+(?:\.[0-9]+)+")
_ACCESSION = re.compile(r"[a-zA-Z0-9_.-]{1,16}")
_TIMEOUT = 300


def _tag(entry: dict, key: str) -> str:
    values = entry.get(key, {}).get("Value") or []
    return str(values[0]).strip() if values else ""


def _uid(entry: dict, key: str) -> str:
    uid = _tag(entry, key)
    if len(uid) > 64 or not _UID.fullmatch(uid):
        raise ValueError("Invalid UID")
    return uid


def _extract(body: bytes, mime: str) -> bytes:
    if mime.split(";")[0].strip().lower() == "application/dicom":
        data = body
    else:
        if not mime.lower().startswith("multipart/related;"):
            raise ValueError("Expected a DICOM instance")
        msg = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + mime.encode("ascii") + b"\r\n\r\n" + body
        )
        parts = list(msg.iter_parts())
        if len(parts) != 1 or parts[0].get_content_type() != "application/dicom":
            raise ValueError("Expected exactly one DICOM instance")
        data = parts[0].get_payload(decode=True)
    if not data or len(data) > MAX_UPLOAD or data[128:132] != b"DICM":
        raise ValueError("Invalid DICOM response")
    return data


class Archive:
    def __init__(self, endpoint: str, authorization: str | None = None) -> None:
        url = urlsplit(endpoint)
        local = url.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or not (url.scheme == "https" or (local and url.scheme == "http"))
        ):
            raise ValueError(
                "Set a fixed HTTPS DICOMweb URL or use loopback HTTP for testing."
            )
        self.url = url
        self.headers = {"Authorization": authorization} if authorization else {}
        self.results: dict[str, tuple[str, str, str]] = {}
        self.expires = 0.0

    @classmethod
    def configured(cls) -> "Archive | None":
        endpoint = os.getenv("RIBMAPX_DICOMWEB_URL")
        if not endpoint:
            return None
        token = os.getenv("RIBMAPX_DICOMWEB_TOKEN")
        user, password = (
            os.getenv("RIBMAPX_DICOMWEB_USER"),
            os.getenv("RIBMAPX_DICOMWEB_PASSWORD"),
        )
        authorization = "Bearer " + token if token else None
        if user or password:
            if token or not user or not password or ":" in user:
                raise ValueError("Choose one DICOMweb authentication method")
            auth = base64.b64encode(f"{user}:{password}".encode()).decode()
            authorization = "Basic " + auth
        return cls(endpoint, authorization)

    def _get(self, path: str, accept: str, limit: int) -> tuple[bytes, str]:
        # No redirects, cookies, environment proxies or browser-supplied headers.
        connection = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        client = connection(self.url.hostname, self.url.port, timeout=12)
        try:
            client.request(
                "GET",
                self.url.path.rstrip("/") + path,
                headers={"Accept": accept, **self.headers},
            )
            response = client.getresponse()
            if response.status == 204:
                return b"[]", "application/dicom+json"
            if (
                response.status != 200
                or response.getheader("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError("DICOMweb request failed")
            body = response.read(limit + 1)
            if len(body) > limit:
                raise ValueError("DICOMweb payload too large")
            return body, response.getheader("Content-Type", "")
        finally:
            client.close()

    def _query(self, path: str, **filters: str) -> list[dict]:
        data, mime = self._get(
            path + "?" + urlencode(filters), "application/dicom+json", 2**20
        )
        if mime.split(";")[0].lower().strip() not in {
            "application/dicom+json",
            "application/json",
        }:
            raise ValueError("Expected DICOM JSON")
        results = json.loads(data)
        if not isinstance(results, list):
            raise TypeError("Invalid search response")
        return results

    def search(self, query: str) -> list[dict]:
        self.results.clear()
        if query.startswith("uid:") and len(query) <= 68 and _UID.fullmatch(query[4:]):
            query = query[4:]
            key, tag = "StudyInstanceUID", "0020000D"
        elif _ACCESSION.fullmatch(query):
            key, tag = "AccessionNumber", "00080050"
        elif len(query) <= 64 and _UID.fullmatch(query):
            key, tag = "StudyInstanceUID", "0020000D"
        else:
            raise InvalidFilm("Nhập Accession Number hoặc Study Instance UID đầy đủ.")
        matches = self._query("/studies", **{key: query}, limit="2")
        if not matches:
            return []
        if len(matches) != 1 or _tag(matches[0], tag) != query:
            raise InvalidFilm(
                "Không xác định được một ca duy nhất. Tìm bằng Study Instance UID."
            )
        study = _uid(matches[0], "0020000D")
        series_path = f"/studies/{study}/series"
        series = self._query(series_path, limit="33")
        if len(series) > 32:
            raise InvalidFilm("Ca có quá nhiều series. Chọn một phim từ máy.")
        rows = []
        for item in series:
            modality = _tag(item, "00080060")
            if modality not in {"DX", "CR"}:
                continue
            uid = _uid(item, "0020000E")
            instances = self._query(
                f"{series_path}/{uid}/instances", includefield="00185101", limit="101"
            )
            if len(rows) + len(instances) > 100:
                raise InvalidFilm("Ca có quá nhiều ảnh. Chọn một phim từ máy.")
            for image in instances:
                view = _tag(image, "00185101")
                if view not in {"", "PA", "AP"}:
                    continue
                sop = _uid(image, "00080018")
                handle = secrets.token_urlsafe(24)
                self.results[handle] = (study, uid, sop)
                ordinal = _tag(image, "00200013")
                series_number = _tag(item, "00200011")
                rows.append(
                    {
                        "handle": handle,
                        "view": view,
                        "modality": modality,
                        "series": series_number
                        if re.fullmatch(r"[0-9]{1,6}", series_number)
                        else "",
                        "number": ordinal
                        if re.fullmatch(r"[0-9]{1,6}", ordinal)
                        else "",
                    }
                )
        self.expires = time.monotonic() + _TIMEOUT
        return rows

    def retrieve(self, handle: str) -> bytes:
        if time.monotonic() >= self.expires or handle not in self.results:
            raise InvalidFilm("Lựa chọn PACS đã hết hạn. Hãy tìm lại ca.")
        study, series, sop = self.results[handle]
        path = f"/studies/{study}/series/{series}/instances/{sop}"
        accept = f'multipart/related; type="application/dicom"; transfer-syntax={ExplicitVRLittleEndian}'
        raw = _extract(*self._get(path, accept, MAX_UPLOAD + 65536))
        if str(pydicom.uid.DeflatedExplicitVRLittleEndian).encode() in raw:
            raise InvalidFilm("Cần bản DICOM không nén từ PACS.")
        keys = ["StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"]
        ds = pydicom.dcmread(
            io.BytesIO(raw), stop_before_pixels=True, specific_tags=keys
        )
        if tuple(str(ds.get(k, "")) for k in keys) != (study, series, sop):
            raise InvalidFilm("PACS trả về phim khác lựa chọn. Đã dừng mở phim.")
        return raw
