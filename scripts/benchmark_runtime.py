"""Benchmark RibMap-X runtime startup, inference latency, HTTP API, RAM, and VRAM.

Supports ``--isolated`` mode (one fresh OS subprocess per profile) to guarantee
zero cross-profile RSS high-water contamination, explicit cold-vs-warm timing,
full host/software metadata, and pixel-wise 20-channel CPU-vs-GPU Dice parity.

Zero extra dependencies (no psutil required): uses Win32 64-bit
``K32GetProcessMemoryInfo`` or POSIX ``resource.getrusage`` for RSS, and
``torch.cuda`` for VRAM telemetry.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ribmapx import __version__
from ribmapx.app.imaging import SAMPLE_SHA
from ribmapx.app.inference import Pipeline
from ribmapx.app.server import SAMPLE_PATH, create_app
from ribmapx.pipeline.inference import RibMapXPipeline, read_radiograph
from ribmapx.preprocessing.vindr import LABELS

PROFILES: dict[str, tuple[str | None, str | None, str]] = {
    "s1_f1_default": ("SEG-S1", "F1-PROJECTED", "default"),
    "s1_f1_val_fp05": ("SEG-S1", "F1-PROJECTED", "val_fp_0.5"),
    "s1_only": ("SEG-S1", None, "default"),
    "s0_f0_val_fp05": ("SEG-S0", "F0", "val_fp_0.5"),
}

CASE_SETS: dict[str, tuple[tuple[str, tuple[int, int] | None], ...]] = {
    "compact": (
        ("synth_512x512", (512, 512)),
        ("cc0_chest_pa", None),
    ),
    "all": (
        ("synth_512x512", (512, 512)),
        ("synth_1024x1024", (1024, 1024)),
        ("synth_3000x2500", (3000, 2500)),
        ("cc0_chest_pa", None),
    ),
}

_DIST_NAMES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "segmentation-models-pytorch",
    "timm",
    "safetensors",
    "huggingface-hub",
    "numpy",
    "opencv-python-headless",
    "pillow",
    "pydicom",
    "PyYAML",
    "starlette",
    "uvicorn",
)


def _win32_memory_info() -> tuple[float, float]:
    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if get_mem is None:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_mem = psapi.GetProcessMemoryInfo
    get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    get_mem.restype = wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    if get_mem(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return (
            round(pmc.WorkingSetSize / (1024**2), 2),
            round(pmc.PeakWorkingSetSize / (1024**2), 2),
        )
    return 0.0, 0.0


def _rss_pair_mib() -> tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib)."""
    if sys.platform == "win32":
        return _win32_memory_info()
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**2 if sys.platform == "darwin" else 1024.0
    val = round(usage / divisor, 2)
    return val, val


def _host_metadata() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for dist in _DIST_NAMES:
        try:
            packages[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            packages[dist] = None

    gpu_driver: str | None = None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            gpu_driver = out.splitlines()[0].strip() if out else None
        except (OSError, subprocess.SubprocessError):
            gpu_driver = None

    return {
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "nvidia_driver_version": gpu_driver,
        "packages": packages,
    }


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    idx_95 = min(len(s) - 1, max(0, int(np.ceil(0.95 * len(s))) - 1))
    std_val = statistics.stdev(s) if len(s) >= 2 else 0.0
    return {
        "n": len(s),
        "mean_ms": round(statistics.mean(s), 2),
        "std_ms": round(std_val, 2),
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[idx_95], 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
    }


def _make_synth_png(h: int, w: int) -> tuple[np.ndarray, bytes]:
    rng = np.random.default_rng(42)
    base = np.linspace(40, 210, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    noise = rng.normal(0.0, 12.0, size=(h, w)).astype(np.float32)
    img_u8 = np.clip(base + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG")
    return img_u8.astype(np.float32), buf.getvalue()


def _check_branches(
    engine: RibMapXPipeline, payload: dict[str, Any], context: str, *, api: bool = False
) -> None:
    """Abort a profile at the first failed or missing required branch."""
    for branch, model, timing in (
        ("segmentation", engine.seg_model, "seg_inference_ms"),
        ("detection", engine.det_model, "det_inference_ms"),
    ):
        expected = "ok" if model is not None else "unavailable"
        status = payload.get(branch if api else branch + "_status")
        if status != expected:
            raise RuntimeError(f"{context}: {branch}={status}, expected {expected}")
        if model is not None and not api:
            elapsed = payload.get(timing)
            if elapsed is None or not np.isfinite(elapsed) or elapsed < 0:
                raise RuntimeError(f"{context}: missing or invalid {timing}")
    if (
        api
        and engine.seg_model is not None
        and len(payload.get("masks", [])) != len(LABELS)
    ):
        raise RuntimeError(f"{context}: missing segmentation masks")


def _bench_case(
    engine: RibMapXPipeline,
    app_client: TestClient,
    label: str,
    image_hw: np.ndarray,
    png_bytes: bytes,
    *,
    runs: int,
    device_is_cuda: bool,
) -> dict[str, Any]:
    # Explicit cold warmup for both direct inference and HTTP endpoint.
    cw0 = perf_counter()
    warm = engine.run_inference(image_hw, image_id=label)
    cold_direct_ms = round((perf_counter() - cw0) * 1000.0, 2)

    _check_branches(engine, warm, f"{label} warmup")
    hw0 = perf_counter()
    warm_resp = app_client.post(
        "/api/analyze",
        headers={"Content-Type": "application/octet-stream"},
        content=png_bytes,
    )
    cold_http_ms = round((perf_counter() - hw0) * 1000.0, 2)
    if warm_resp.status_code != 200:
        raise RuntimeError(
            f"HTTP warmup /api/analyze failed for {label}: {warm_resp.status_code}"
        )

    _check_branches(engine, warm_resp.json(), f"{label} HTTP warmup", api=True)
    if device_is_cuda:
        torch.cuda.reset_peak_memory_stats()

    direct_totals: list[float] = []
    seg_times: list[float] = []
    det_times: list[float] = []
    assoc_times: list[float] = []
    http_times: list[float] = []
    last_n_assoc = 0

    for attempt in range(1, runs + 1):
        t0 = perf_counter()
        out = engine.run_inference(image_hw, image_id=label)
        t1 = perf_counter()
        _check_branches(engine, out, f"{label} direct attempt {attempt}")
        direct_totals.append((t1 - t0) * 1000.0)
        if out["seg_inference_ms"] is not None:
            seg_times.append(float(out["seg_inference_ms"]))
        if out["det_inference_ms"] is not None:
            det_times.append(float(out["det_inference_ms"]))
        model_sum = (out["seg_inference_ms"] or 0.0) + (out["det_inference_ms"] or 0.0)
        assoc_times.append(max(0.0, (t1 - t0) * 1000.0 - model_sum))
        last_n_assoc = len(out["associations"])

        h0 = perf_counter()
        resp = app_client.post(
            "/api/analyze",
            headers={"Content-Type": "application/octet-stream"},
            content=png_bytes,
        )
        h1 = perf_counter()
        if resp.status_code != 200:
            raise RuntimeError(
                f"HTTP /api/analyze failed for {label}: {resp.status_code}"
            )
        _check_branches(
            engine, resp.json(), f"{label} HTTP attempt {attempt}", api=True
        )
        http_times.append((h1 - h0) * 1000.0)

    direct_stats = _stats(direct_totals)
    http_stats = _stats(http_times)
    rss_after, peak_rss = _rss_pair_mib()
    vram_alloc = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if device_is_cuda
        else None
    )
    vram_res = (
        round(torch.cuda.max_memory_reserved() / (1024**2), 2)
        if device_is_cuda
        else None
    )
    return {
        "label": label,
        "shape_hw": [int(image_hw.shape[0]), int(image_hw.shape[1])],
        "runs": runs,
        "n_associations": last_n_assoc,
        "successful_pairs": len(http_times),
        "cold_first_direct_ms": cold_direct_ms,
        "cold_first_http_ms": cold_http_ms,
        "direct_total": direct_stats,
        "seg_branch": _stats(seg_times) if seg_times else None,
        "det_branch": _stats(det_times) if det_times else None,
        "assoc_and_overhead": _stats(assoc_times),
        "http_api_roundtrip": http_stats,
        "http_overhead_median_ms": round(
            http_stats["median_ms"] - direct_stats["median_ms"], 2
        ),
        "rss_after_mib": rss_after,
        "peak_rss_mib": peak_rss,
        "peak_vram_allocated_mib": vram_alloc,
        "peak_vram_reserved_mib": vram_res,
    }


def _bench_profile(
    *,
    name: str,
    seg_model: str | None,
    det_model: str | None,
    score_mode: str,
    device: str,
    cases_key: str,
    runs: int,
    sample_path: Path,
    offline: bool,
    save_masks_dir: Path | None,
) -> dict[str, Any]:
    device_is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device_is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    rss_before, _ = _rss_pair_mib()
    t0 = perf_counter()
    engine = RibMapXPipeline.from_registry(
        seg_model=seg_model,
        det_model=det_model,
        score_mode=score_mode,
        device=device,
        local_files_only=offline,
    )
    startup_ms = round((perf_counter() - t0) * 1000.0, 2)
    rss_after_load, peak_rss_after_load = _rss_pair_mib()
    vram_after_load = (
        round(torch.cuda.memory_allocated() / (1024**2), 2) if device_is_cuda else None
    )

    app = create_app(Pipeline.from_engine(engine), sample_path)
    cases: list[dict[str, Any]] = []
    parity_snapshot: dict[str, Any] | None = None

    with TestClient(app, base_url="http://127.0.0.1") as client:
        for label, hw in CASE_SETS[cases_key]:
            if hw is None:
                if not sample_path.is_file():
                    raise FileNotFoundError(
                        f"Required CC0 sample missing: {sample_path}"
                    )
                img_hw = read_radiograph(sample_path, expected_sha256=SAMPLE_SHA)
                png_bytes = sample_path.read_bytes()
            else:
                img_hw, png_bytes = _make_synth_png(*hw)
            cases.append(
                _bench_case(
                    engine,
                    client,
                    label,
                    img_hw,
                    png_bytes,
                    runs=runs,
                    device_is_cuda=device_is_cuda,
                )
            )
            if hw is None:
                res = engine.run_inference(
                    img_hw,
                    image_id="cc0_chest_pa",
                    return_unpadded_probs=True,
                )
                _check_branches(engine, res, f"{label} snapshot")
                bin_masks = (
                    (res["unpadded_rib_probs"] >= 0.5).astype(np.uint8)
                    if "unpadded_rib_probs" in res
                    else None
                )
                mask_file: str | None = None
                if save_masks_dir is not None and bin_masks is not None:
                    save_masks_dir.mkdir(parents=True, exist_ok=True)
                    target_npz = save_masks_dir / f"{name}.npz"
                    np.savez_compressed(target_npz, masks=bin_masks)
                    mask_file = str(target_npz)
                parity_snapshot = {
                    "associations": res["associations"],
                    "active_ribs": (
                        int(sum(bool(bin_masks[c].any()) for c in range(20)))
                        if bin_masks is not None
                        else None
                    ),
                    "mask_grid_hw": (
                        [int(bin_masks.shape[1]), int(bin_masks.shape[2])]
                        if bin_masks is not None
                        else None
                    ),
                    "mask_sum_per_channel": (
                        [int(bin_masks[c].sum()) for c in range(20)]
                        if bin_masks is not None
                        else None
                    ),
                    "mask_npz_path": mask_file,
                }

    rss_final, peak_rss_final = _rss_pair_mib()
    del app, engine
    if device_is_cuda:
        torch.cuda.empty_cache()

    return {
        "profile": name,
        "isolated_process": True,
        "seg_model": seg_model,
        "det_model": det_model,
        "score_mode": score_mode,
        "startup_ms": startup_ms,
        "rss_before_load_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_after_infer_mib": rss_final,
        "peak_rss_after_load_mib": peak_rss_after_load,
        "peak_rss_mib": peak_rss_final,
        "vram_after_load_mib": vram_after_load,
        "cases": cases,
        "parity_snapshot": parity_snapshot,
    }


def _compute_comparison(
    profiles: list[dict[str, Any]],
    ref_json_path: Path,
    ref_masks_dir: Path | None,
    cur_masks_dir: Path | None,
) -> dict[str, Any]:
    ref = json.loads(ref_json_path.read_text(encoding="utf-8"))
    ref_map = {p["profile"]: p for p in ref.get("profiles", [])}
    per_profile: dict[str, Any] = {}

    for p in profiles:
        name = p["profile"]
        rp = ref_map.get(name)
        if not rp or any(
            p[k] != rp.get(k) for k in ("seg_model", "det_model", "score_mode")
        ):
            raise ValueError(f"Missing or incompatible reference profile: {name}")
        ref_cc0 = next((c for c in rp["cases"] if c["label"] == "cc0_chest_pa"), None)
        cur_cc0 = next((c for c in p["cases"] if c["label"] == "cc0_chest_pa"), None)
        direct_speedup = None
        http_speedup = None
        if ref_cc0 and cur_cc0:
            if cur_cc0["direct_total"]["median_ms"] > 0:
                direct_speedup = round(
                    ref_cc0["direct_total"]["median_ms"]
                    / cur_cc0["direct_total"]["median_ms"],
                    2,
                )
            if cur_cc0["http_api_roundtrip"]["median_ms"] > 0:
                http_speedup = round(
                    ref_cc0["http_api_roundtrip"]["median_ms"]
                    / cur_cc0["http_api_roundtrip"]["median_ms"],
                    2,
                )

        ref_snap = rp.get("parity_snapshot") or {}
        cur_snap = p.get("parity_snapshot") or {}
        ref_sums = ref_snap.get("mask_sum_per_channel")
        cur_sums = cur_snap.get("mask_sum_per_channel")
        max_area_diff = (
            max(abs(a - b) for a, b in zip(ref_sums, cur_sums, strict=True))
            if ref_sums and cur_sums
            else None
        )

        per_rib_dice: dict[str, float | None] = {}
        active_dice_values: list[float] = []
        if ref_masks_dir is not None and cur_masks_dir is not None:
            r_npz = ref_masks_dir / f"{name}.npz"
            c_npz = cur_masks_dir / f"{name}.npz"
            if not r_npz.is_file() or not c_npz.is_file():
                raise FileNotFoundError(f"Missing comparison masks for {name}")
            with np.load(r_npz) as ref_data, np.load(c_npz) as current_data:
                rm = ref_data["masks"].astype(bool)
                cm = current_data["masks"].astype(bool)
                if (
                    rm.shape != cm.shape
                    or rm.ndim != 3
                    or rm.shape[0] != len(LABELS)
                    or rm.sum(axis=(1, 2)).tolist() != ref_sums
                    or cm.sum(axis=(1, 2)).tolist() != cur_sums
                ):
                    raise ValueError(f"Inconsistent comparison masks for {name}")
                for idx, rib in enumerate(LABELS):
                    ra = int(rm[idx].sum())
                    ca = int(cm[idx].sum())
                    if ra == 0 and ca == 0:
                        per_rib_dice[rib] = None
                    else:
                        inter = int(np.count_nonzero(rm[idx] & cm[idx]))
                        dice = (2.0 * inter) / (ra + ca)
                        per_rib_dice[rib] = round(dice, 6)
                        active_dice_values.append(dice)

        det_deltas: list[dict[str, Any]] = []
        ref_assocs = ref_snap.get("associations", [])
        cur_assocs = cur_snap.get("associations", [])
        if len(ref_assocs) == len(cur_assocs):
            for ra_obj, ca_obj in zip(ref_assocs, cur_assocs, strict=True):
                max_box_delta = max(
                    abs(float(a) - float(b))
                    for a, b in zip(
                        ra_obj["bbox_xyxy"], ca_obj["bbox_xyxy"], strict=True
                    )
                )
                det_deltas.append(
                    {
                        "ref_rib_id": ra_obj["rib_id"],
                        "cur_rib_id": ca_obj["rib_id"],
                        "rib_id_match": ra_obj["rib_id"] == ca_obj["rib_id"],
                        "ref_status": ra_obj["status"],
                        "cur_status": ca_obj["status"],
                        "ref_det_score": round(float(ra_obj["det_score"]), 6),
                        "cur_det_score": round(float(ca_obj["det_score"]), 6),
                        "abs_score_delta": round(
                            abs(
                                float(ra_obj["det_score"]) - float(ca_obj["det_score"])
                            ),
                            6,
                        ),
                        "max_bbox_delta_px": round(max_box_delta, 4),
                    }
                )

        per_profile[name] = {
            "cc0_direct_speedup_vs_ref": direct_speedup,
            "cc0_http_speedup_vs_ref": http_speedup,
            "ref_active_ribs": ref_snap.get("active_ribs"),
            "cur_active_ribs": cur_snap.get("active_ribs"),
            "max_abs_channel_area_diff_px": max_area_diff,
            "mean_active_rib_dice": (
                round(statistics.mean(active_dice_values), 6)
                if active_dice_values
                else None
            ),
            "min_active_rib_dice": (
                round(min(active_dice_values), 6) if active_dice_values else None
            ),
            "per_rib_dice": per_rib_dice or None,
            "ref_n_assoc": len(ref_assocs),
            "cur_n_assoc": len(cur_assocs),
            "detection_deltas": det_deltas,
        }

    return {
        "reference_device": ref.get("device"),
        "reference_torch": ref.get("torch_version"),
        "reference_path": str(ref_json_path),
        "per_profile": per_profile,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--profile",
        default="all",
        choices=("all", *tuple(PROFILES.keys())),
    )
    parser.add_argument(
        "--cases",
        default="all",
        choices=tuple(CASE_SETS.keys()),
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Run each profile in a fresh OS subprocess for uncontaminated peak RSS",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--sample-path", type=Path, default=SAMPLE_PATH)
    parser.add_argument("--save-masks-npz", type=Path, default=None)
    parser.add_argument("--compare-json", type=Path, default=None)
    parser.add_argument("--compare-masks-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.compare_json and not args.compare_json.is_file():
        parser.error("--compare-json not found")
    if args.compare_masks_dir and (not args.compare_json or not args.save_masks_npz):
        parser.error("Mask comparison needs --compare-json and --save-masks-npz")

    dev = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if dev == "auto":
        dev = "cpu"
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    gpu_info: dict[str, Any] | None = None
    if dev == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "vram_total_mib": round(props.total_memory / (1024**2), 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "cuda_version": torch.version.cuda,
        }

    selected = list(PROFILES.keys()) if args.profile == "all" else [args.profile]
    profiles: list[dict[str, Any]] = []

    if args.isolated and len(selected) > 1:
        with TemporaryDirectory() as tmp:
            for name in selected:
                sub_out = Path(tmp) / f"{name}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--device",
                    dev,
                    "--profile",
                    name,
                    "--cases",
                    args.cases,
                    "--runs",
                    str(args.runs),
                    "--sample-path",
                    str(args.sample_path),
                    "--output",
                    str(sub_out),
                ]
                if args.offline:
                    cmd.append("--offline")
                if args.save_masks_npz is not None:
                    cmd.extend(["--save-masks-npz", str(args.save_masks_npz)])
                print(
                    f"[BENCH ISOLATED] Launching subprocess for {name} on {dev}...",
                    flush=True,
                )
                subprocess.run(cmd, check=True)
                sub_data = json.loads(sub_out.read_text(encoding="utf-8"))
                profiles.extend(sub_data["profiles"])
    else:
        for name in selected:
            seg, det, mode = PROFILES[name]
            print(
                f"[BENCH] Running profile {name} on {dev} "
                f"(cases={args.cases}, runs={args.runs})...",
                flush=True,
            )
            profiles.append(
                _bench_profile(
                    name=name,
                    seg_model=seg,
                    det_model=det,
                    score_mode=mode,
                    device=dev,
                    cases_key=args.cases,
                    runs=args.runs,
                    sample_path=args.sample_path,
                    offline=args.offline,
                    save_masks_dir=args.save_masks_npz,
                )
            )

    for result in profiles:
        result["isolated_process"] = bool(args.isolated or len(selected) == 1)
    comparison: dict[str, Any] | None = None
    if args.compare_json is not None and args.compare_json.is_file():
        comparison = _compute_comparison(
            profiles,
            args.compare_json,
            args.compare_masks_dir,
            args.save_masks_npz,
        )

    report = {
        "app_version": __version__,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "device": dev,
        "isolated_processes": bool(args.isolated or len(selected) == 1),
        "cases_set": args.cases,
        "runs_per_case": args.runs,
        "torch_version": torch.__version__,
        "host": _host_metadata(),
        "gpu_info": gpu_info,
        "profiles": profiles,
        "comparison": comparison,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[BENCH] Saved report to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
