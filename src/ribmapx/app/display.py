"""Presentation metadata for a local client, isolated from the model pipeline."""

import base64
import math

import numpy as np
from pydicom.dataset import Dataset
from pydicom.pixels import apply_modality_lut


def _pair(ds: Dataset, name: str) -> list[float] | None:
    try:
        row, col = map(float, ds.get(name, []))
    except (ValueError, TypeError):
        return None
    if all(math.isfinite(v) and v > 0 for v in (row, col)):
        return [row, col]
    return None


def spacing(ds: Dataset) -> dict:
    """PS3.3 §10.7. Detector pitch alone does not establish object size."""
    patient = _pair(ds, "PixelSpacing")
    detector = _pair(ds, "ImagerPixelSpacing") or _pair(
        ds, "NominalScannedPixelSpacing"
    )
    kind = str(ds.get("PixelSpacingCalibrationType") or "").strip().upper()
    source = None
    if patient:
        if kind in {"FIDUCIAL", "GEOMETRY"}:
            source = kind
        elif not kind and detector and not np.allclose(patient, detector, atol=0):
            source = "CORRECTED"
    return {"pitch": patient or detector, "source": source}


def _numbers(ds: Dataset, name: str) -> list[float]:
    if name not in ds or ds[name].is_empty:
        return []
    elem = ds[name]
    return list(map(float, elem.value if elem.VM > 1 else [elem.value]))


def _encoded(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(a.astype(dtype, copy=False).tobytes()).decode("ascii")


def dicom_display(ds: Dataset) -> dict:
    """Use 16-bit indices into a modality table, including signed stored values."""
    raw = ds.pixel_array
    lo, hi = int(raw.min()), int(raw.max())
    axis = np.asarray(
        apply_modality_lut(np.arange(lo, hi + 1, dtype=np.int32), ds), dtype=np.float64
    )
    if not np.isfinite(axis).all() or axis.min() == axis.max():
        raise ValueError("Invalid modality values")
    inverse = ds.PhotometricInterpretation == "MONOCHROME1"
    expected = "INVERSE" if inverse else "IDENTITY"
    if (
        "PresentationLUTSequence" in ds
        or ds.get("PresentationLUTShape", expected) != expected
    ):
        raise ValueError("Unsupported presentation")
    presets = []
    function = str(ds.get("VOILUTFunction", "LINEAR")).strip().upper()
    centers, widths = _numbers(ds, "WindowCenter"), _numbers(ds, "WindowWidth")
    if len(centers) != len(widths) or len(centers) > 32:
        raise ValueError("Invalid window pairs")
    for c, w in zip(centers, widths, strict=True):
        if (
            function not in {"LINEAR", "LINEAR_EXACT", "SIGMOID"}
            or not math.isfinite(w)
            or not math.isfinite(c)
            or w <= 0
            or (function == "LINEAR" and w < 1)
        ):
            raise ValueError("Unsupported VOI window")
        presets.append({"kind": function, "center": c, "width": w})
    luts = ds.get("VOILUTSequence", [])
    if len(luts) > 16 or (luts and not np.array_equal(axis, np.rint(axis))):
        raise ValueError("Unsupported VOI LUT")
    for lut in luts:
        entries, first, bits = map(int, lut.LUTDescriptor)
        entries = entries or 65536
        if bits not in {8, *range(10, 17)} or not hasattr(lut, "LUTData"):
            raise ValueError("Invalid VOI LUT")
        # Index precision is independent of the number of bits per output entry.
        raw_lut = lut.LUTData
        if isinstance(raw_lut, bytes):
            dtype = "<u2" if ds.file_meta.TransferSyntaxUID.is_little_endian else ">u2"
            if bits == 8 and len(raw_lut) == entries + entries % 2 and entries > 1:
                table = np.frombuffer(raw_lut, dtype="u1", count=entries)
            else:
                table = np.frombuffer(raw_lut, dtype=dtype)
        else:
            table = np.atleast_1d(raw_lut)
        if table.size != entries or int(table.max()) >= 1 << bits or table.min() < 0:
            raise ValueError("Invalid VOI LUT values")
        out = table[np.clip(axis - first, 0, entries - 1).astype(np.intp)]
        levels = np.rint(out.astype(float) * (255 / ((1 << bits) - 1)))
        presets.append({"kind": "LUT", "levels": _encoded(levels, "u1")})
    return {
        "indices": _encoded(raw.astype(np.int32) - lo, "<u2"),
        "values": _encoded(axis, "<f8"),
        "inverse": inverse,
        "presets": presets,
        "spacing": spacing(ds),
    }
