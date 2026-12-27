"""In-memory, single-exposure input. Never forward file names or DICOM tags."""

import base64
import hashlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pydicom
from PIL import Image
from pydicom.uid import DeflatedExplicitVRLittleEndian

from ribmapx.preprocessing.vindr import dicom_pixels

from .display import dicom_display

MAX_UPLOAD = 32 * 1024**2
MAX_AREA = 16 * 1024**2
MAX_SIDE = 8192

# Stillwaterising, CC0. Only this byte-identical film can be used for the tour.
SAMPLE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
)
SAMPLE_SHA = "a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1"


def sample_bytes(path: Path, *, fetch: bool = False) -> bytes | None:
    """Fetch only by explicit CLI request, never in response to a browser upload."""
    if path.is_file():
        if path.stat().st_size > MAX_UPLOAD:
            raise ValueError("Unexpected sample size")
        data = path.read_bytes()
    elif fetch:
        request = Request(
            SAMPLE_URL,
            headers={
                "User-Agent": "RibMap-X/0.1 (UIT SE374 educational desktop viewer)"
            },
        )
        with urlopen(request, timeout=25) as response:
            data = response.read(MAX_UPLOAD + 1)
    else:
        return None
    if hashlib.sha256(data).hexdigest() != SAMPLE_SHA:
        raise ValueError("Unexpected sample SHA-256")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return data


class InvalidFilm(ValueError):
    """A fixed, patient-free message suitable for display."""


@dataclass(frozen=True)
class Film:
    pixels: np.ndarray
    format: str
    view: str | None = None
    display: dict | None = None


def _check_size(w: int, h: int) -> None:
    if min(w, h) < 32 or max(w, h) > MAX_SIDE or w * h > MAX_AREA:
        raise InvalidFilm(
            "Chọn ảnh từ 32 px mỗi cạnh, tối đa 8192 px mỗi cạnh và 16 MP."
        )


def _dicom(raw: bytes) -> Film:
    # Block dataset inflation before dcmread. Permit only native pixel data.
    if str(DeflatedExplicitVRLittleEndian).encode() in raw:
        raise InvalidFilm("Hãy xuất DICOM không nén trước khi mở.")
    ds = pydicom.dcmread(
        io.BytesIO(raw),
        specific_tags=[
            "Modality",
            "ViewPosition",
            "Rows",
            "Columns",
            "SamplesPerPixel",
            "BitsAllocated",
            "BitsStored",
            "HighBit",
            "PixelRepresentation",
            "PhotometricInterpretation",
            "NumberOfFrames",
            "PixelData",
            "RescaleSlope",
            "RescaleIntercept",
            "ModalityLUTSequence",
            "WindowCenter",
            "WindowWidth",
            "VOILUTFunction",
            "VOILUTSequence",
            "PresentationLUTShape",
            "PresentationLUTSequence",
            "PixelSpacing",
            "ImagerPixelSpacing",
            "NominalScannedPixelSpacing",
            "PixelSpacingCalibrationType",
            "SharedFunctionalGroupsSequence",
            "PerFrameFunctionalGroupsSequence",
            "RealWorldValueMappingSequence",
        ],
    )
    _check_size(int(ds.Columns), int(ds.Rows))
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        raise InvalidFilm("Hãy xuất DICOM không nén trước khi mở.")
    view = str(ds.get("ViewPosition", "")).strip().upper()
    if ds.get("Modality", "") not in {"", "DX", "CR"} or view not in {"", "PA", "AP"}:
        raise InvalidFilm("Chỉ hỗ trợ X-quang ngực thẳng PA hoặc AP (DX, CR).")
    if (
        int(ds.SamplesPerPixel) != 1
        or int(ds.BitsAllocated) not in (8, 16)
        or int(ds.get("NumberOfFrames", 1)) != 1
        or "RealWorldValueMappingSequence" in ds
        or ("RescaleSlope" in ds) != ("RescaleIntercept" in ds)
    ):
        raise InvalidFilm("Cần DICOM đơn sắc, một khung hình, 8 hoặc 16 bit.")
    pixels = dicom_pixels(ds)
    if pixels.shape != (ds.Rows, ds.Columns):
        raise InvalidFilm("Kích thước ảnh không khớp với DICOM.")
    try:
        display = dicom_display(ds)
    except (ValueError, IndexError, TypeError, NotImplementedError):
        raise InvalidFilm(
            "Không hỗ trợ cách hiển thị VOI hoặc Presentation LUT của phim này."
        ) from None
    return Film(pixels, "DICOM", view or None, display)


def decode(raw: bytes) -> Film:
    """Check resource bounds before decoding. Do not return parser errors to clients."""
    if not 0 < len(raw) <= MAX_UPLOAD:
        raise InvalidFilm("Chọn một tệp có dung lượng tối đa 32 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            if raw[128:132] == b"DICM":
                film = _dicom(raw)
            else:
                with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as im:
                    _check_size(*im.size)
                    if getattr(im, "n_frames", 1) != 1 or im.getexif().get(274, 1) != 1:
                        raise InvalidFilm(
                            "Hãy xuất một ảnh thẳng, không xoay bằng EXIF."
                        )
                    if "transparency" in im.info or (
                        "A" in im.getbands()
                        and im.getchannel("A").getextrema() != (255, 255)
                    ):
                        raise InvalidFilm("Hãy xuất ảnh không có vùng trong suốt.")
                    mono = im if im.mode in ("L", "I", "I;16") else im.convert("L")
                    film = Film(np.asarray(mono, dtype=np.float32), str(im.format))
        if not np.isfinite(film.pixels).all() or np.ptp(film.pixels) == 0:
            raise InvalidFilm("Ảnh không có dải mức xám hợp lệ. Hãy kiểm tra lại tệp.")
        return film
    except (InvalidFilm, MemoryError):
        raise
    except Exception:  # noqa: BLE001 - never surface parser errors or tag values
        raise InvalidFilm(
            "Không đọc được phim. Chọn DICOM đơn sắc không nén, PNG hoặc JPEG."
        ) from None


def png(array: np.ndarray) -> str:
    """Encode a single grayscale channel without any source metadata."""
    ok, data = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(data).decode("ascii")


def preview(pixels: np.ndarray) -> str:
    """8-bit display only. Model input always comes from original decoded values."""
    lo, hi = float(pixels.min()), float(pixels.max())
    if lo >= 0 and hi <= 255:
        return png(pixels.astype(np.uint8))
    return png(cv2.normalize(pixels, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))


def presentation(film: Film) -> dict:
    h, w = film.pixels.shape
    return {
        "width": w,
        "height": h,
        "format": film.format,
        "view": film.view,
        "image": preview(film.pixels),
        "display": film.display,
    }
