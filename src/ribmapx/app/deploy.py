"""Automated environment diagnostics, model staging/verification, and app launch."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement

from ribmapx import __version__
from ribmapx.app.cli import build_parser as build_viewer_parser
from ribmapx.app.cli import main as viewer_main
from ribmapx.app.cli import startup_models
from ribmapx.app.imaging import SAMPLE_SHA, sample_bytes
from ribmapx.app.server import default_sample_path
from ribmapx.pipeline.registry import (
    DEFAULT_LOCKED_VAL_CONFIG,
    LOCKED_VAL_CONFIG_SHA256,
    ModelArtifact,
    load_locked_val_config,
    resolve_device,
    resolve_model_artifact,
    resolve_operating_threshold,
    runtime_home,
)

RUNTIME_PACKAGES: tuple[tuple[str, str], ...] = (
    ("packaging", "packaging"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface-hub"),
    ("numpy", "numpy"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "pillow"),
    ("pydicom", "pydicom"),
    ("yaml", "PyYAML"),
    ("starlette", "starlette"),
    ("uvicorn", "uvicorn"),
)


def _probe_nvidia_smi() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return {"name": first, "vram_mib": None, "driver_version": None}
    try:
        vram = int(float(parts[1]))
    except ValueError:
        vram = None
    return {"name": parts[0], "vram_mib": vram, "driver_version": parts[2]}


def inspect_environment(expected_backend: str | None = None) -> dict[str, Any]:
    """Inspect Python runtime, required libraries, and CPU/CUDA capabilities."""
    py_ok = sys.version_info >= (3, 11)
    versions: dict[str, str | None] = {}
    missing: list[str] = []
    for import_name, dist_name in RUNTIME_PACKAGES:
        try:
            importlib.import_module(import_name)
            try:
                versions[dist_name] = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                versions[dist_name] = "installed"
        except ImportError:
            versions[dist_name] = None
            missing.append(dist_name)

    torch_cuda = False
    cuda_count = 0
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_vram_mib: int | None = None
    if "torch" not in missing:
        import torch

        torch_cuda = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if torch_cuda:
            cuda_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_mib = int(props.total_memory // (1024**2))

    problems = []
    root = runtime_home()
    requirements = root / "requirements_runtime.txt"
    specs = (
        requirements.read_text(encoding="utf-8").splitlines()
        if requirements.is_file()
        else ["numpy>=1.26,<2", "opencv-python-headless>=4.9,<4.12"]
    )
    for line in specs:
        if line.strip() and not line.startswith("#"):
            req = Requirement(line)
            version = versions.get(req.name)
            if version and version not in req.specifier:
                problems.append(f"{req.name} {version} outside {req.specifier}")
    if expected_backend:
        pins = json.loads((root / "runtime_versions.json").read_text(encoding="utf-8"))[
            expected_backend
        ]
        for pkg, pin in zip(("torch", "torchvision"), pins, strict=True):
            installed = (versions.get(pkg) or "").split("+")[0]
            if installed != pin:
                problems.append(f"Expected {pkg} {pin}, found {installed}")
        built = "cu" + cuda_version.replace(".", "") if cuda_version else "cpu"
        if built != expected_backend or (expected_backend != "cpu" and not torch_cuda):
            problems.append(
                f"Expected usable {expected_backend} wheels, got {built} (CUDA available: {torch_cuda})"
            )
        if not problems and not missing:
            try:
                from torchvision.ops import nms

                device = "cpu" if expected_backend == "cpu" else "cuda"
                boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0]], device=device)
                if nms(boxes, torch.ones(1, device=device), 0.5).tolist() != [0]:
                    raise RuntimeError("invalid NMS result")
            except (RuntimeError, OSError, ImportError) as exc:
                problems.append(f"TorchVision NMS failed: {exc}")
    smi = _probe_nvidia_smi()
    cuda_mismatch_warning: str | None = None
    if smi is not None and not torch_cuda:
        cuda_mismatch_warning = (
            f"Detected NVIDIA GPU ({smi['name']}) via nvidia-smi, but installed PyTorch "
            "does not have CUDA enabled. Install CUDA wheels (e.g. cu128 for RTX 50-series) "
            "for GPU acceleration."
        )

    return {
        "app_version": __version__,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_executable": sys.executable,
        "python_ok": py_ok,
        "ribmapx_home": os.environ.get("RIBMAPX_HOME"),
        "packages": versions,
        "missing_packages": missing,
        "torch_cuda_available": torch_cuda,
        "torch_cuda_version": cuda_version,
        "cuda_device_count": cuda_count,
        "gpu_name": gpu_name,
        "gpu_vram_mib": gpu_vram_mib,
        "nvidia_smi": smi,
        "cuda_mismatch_warning": cuda_mismatch_warning,
        "hf_token_present": bool(os.environ.get("HF_TOKEN")),
        "compatibility_errors": problems,
        "ready": py_ok and not missing and not problems,
    }


def _artifact_summary(artifact: ModelArtifact) -> dict[str, Any]:
    return {
        "model_id": artifact.model_id,
        "task": artifact.task,
        "run_id": artifact.run_id,
        "source": artifact.source,
        "repo_id": artifact.repo_id,
        "revision": artifact.revision,
        "filename": artifact.filename,
        "sha256": artifact.sha256,
        "size_bytes": artifact.checkpoint_path.stat().st_size,
        "verified": True,
        "verification": artifact.to_metadata()["verification"],
    }


def prepare_artifacts(
    *,
    seg_model: str | None = None,
    det_model: str | None = None,
    seg_path: Path | None = None,
    det_path: Path | None = None,
    score_mode: str = "default",
    no_seg: bool = False,
    no_det: bool = False,
    device: str = "auto",
    det_device: str | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
    fetch_sample: bool = False,
    sample_path: Path | None = None,
    default_release: Path | None = None,
    locked_val_path: Path = DEFAULT_LOCKED_VAL_CONFIG,
) -> dict[str, Any]:
    """Download (if needed) and fail-closed verify configs, models, and optional CC0 sample."""
    resolved_seg_dev = resolve_device(device)
    resolved_det_dev = (
        resolve_device(det_device) if det_device is not None else resolved_seg_dev
    )

    locked_val = load_locked_val_config(locked_val_path)
    sample_path = sample_path or default_sample_path()
    seg, det = startup_models(
        seg_model=seg_model,
        det_model=det_model,
        seg_path=seg_path,
        det_path=det_path,
        no_seg=no_seg,
        no_det=no_det,
        default_release=default_release,
    )
    seg_id, actual_seg_path = seg.model, seg.path
    det_id, actual_det_path = det.model, det.path

    seg_info: dict[str, Any] | None = None
    if seg_id is not None or actual_seg_path is not None:
        seg_art = resolve_model_artifact(
            "segmentation",
            seg_id,
            local_path=actual_seg_path,
            cache_dir=cache_dir,
            local_files_only=offline,
            verify_registry_sha=seg.registry_required,
        )
        seg_info = _artifact_summary(seg_art)

    det_info: dict[str, Any] | None = None
    if det_id is not None or actual_det_path is not None:
        det_art = resolve_model_artifact(
            "detection",
            det_id,
            local_path=actual_det_path,
            cache_dir=cache_dir,
            local_files_only=offline,
            verify_registry_sha=det.registry_required,
        )
        thr = resolve_operating_threshold(
            det_art.model_id,
            score_mode=score_mode,
            locked_val_path=locked_val_path,
        )
        det_info = {
            **_artifact_summary(det_art),
            "score_mode": score_mode,
            "score_threshold": thr,
        }

    fetch_sample = fetch_sample and not offline
    sample_ready = False
    if fetch_sample or sample_path.is_file():
        data = sample_bytes(sample_path, fetch=fetch_sample)
        sample_ready = data is not None

    return {
        "app_version": __version__,
        "device": str(resolved_seg_dev),
        "det_device": str(resolved_det_dev),
        "locked_val_config_sha256": LOCKED_VAL_CONFIG_SHA256,
        "locked_val_selected_on": locked_val.get("selected_on"),
        "segmentation": seg_info,
        "detection": det_info,
        "sample": {
            "ready": sample_ready,
            "path": str(sample_path),
            "expected_sha256": SAMPLE_SHA,
        },
    }


def _open_browser_when_ready(port: int, timeout_s: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}"
    health = f"{url}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=2) as resp:
                if resp.status == 200:
                    webbrowser.open(f"{url}/")
                    return
        except OSError:
            time.sleep(0.5)


def build_parser() -> argparse.ArgumentParser:
    parser = build_viewer_parser()
    parser.add_argument(
        "--expected-backend", choices=("cpu", "cu128", "cu124", "cu121")
    )
    parser.description = (
        "RibMap-X automated environment check, artifact verification, and launcher."
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Inspect Python, runtime packages, and GPU/CUDA availability then exit",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download/verify model artifacts and optional CC0 sample then exit without starting server",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write structured environment/artifact check JSON",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the local viewer URL in the default browser once /api/health returns 200",
    )
    return parser


def _forward_viewer_argv(args: argparse.Namespace) -> list[str]:
    argv: list[str] = [
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--device",
        str(args.device),
        "--score-mode",
        str(args.score_mode),
    ]
    if args.det_device is not None:
        argv.extend(["--det-device", str(args.det_device)])
    if args.seg_model is not None:
        argv.extend(["--seg-model", str(args.seg_model)])
    if args.det_model is not None:
        argv.extend(["--det-model", str(args.det_model)])
    if args.release is not None:
        argv.extend(["--release", str(args.release)])
    if args.seg_checkpoint is not None:
        argv.extend(["--seg-checkpoint", str(args.seg_checkpoint)])
    if args.no_seg:
        argv.append("--no-seg")
    if args.detector is not None:
        argv.extend(["--detector", str(args.detector)])
    if args.no_det:
        argv.append("--no-det")
    if args.cache_dir is not None:
        argv.extend(["--cache-dir", str(args.cache_dir)])
    if args.offline:
        argv.append("--offline")
    if args.fetch_sample and not args.offline:
        argv.append("--fetch-sample")
    return argv


def _write_report(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = inspect_environment(args.expected_backend)
    report: dict[str, Any] = {"environment": env}

    if env["compatibility_errors"]:
        print("[ERROR] " + " / ".join(env["compatibility_errors"]), file=sys.stderr)
        _write_report(args.report_json, report)
        return 1
    if not env["python_ok"]:
        print(
            f"[ERROR] Python >= 3.11 is required (found {env['python_version']}).",
            file=sys.stderr,
        )
        _write_report(args.report_json, report)
        return 1
    if env["missing_packages"]:
        print(
            "[ERROR] Missing runtime packages: "
            + ", ".join(env["missing_packages"])
            + ". Install via `pip install -r requirements_runtime.txt`.",
            file=sys.stderr,
        )
        _write_report(args.report_json, report)
        return 1

    print(
        f"[OK] Environment ready — RibMap-X v{__version__}, Python {env['python_version']}, "
        f"PyTorch {env['packages']['torch']} "
        f"(CUDA: {env['torch_cuda_available']}"
        + (f", {env['gpu_name']} {env['gpu_vram_mib']} MiB" if env["gpu_name"] else "")
        + ")",
        flush=True,
    )
    if env["cuda_mismatch_warning"]:
        print(f"[WARN] {env['cuda_mismatch_warning']}", file=sys.stderr, flush=True)

    if args.check_env:
        _write_report(args.report_json, report)
        return 0

    try:
        artifacts = prepare_artifacts(
            seg_model=args.seg_model,
            det_model=args.det_model,
            seg_path=args.release or args.seg_checkpoint,
            det_path=args.detector,
            score_mode=args.score_mode,
            no_seg=args.no_seg,
            no_det=args.no_det,
            device=args.device,
            det_device=args.det_device,
            cache_dir=args.cache_dir,
            offline=args.offline,
            fetch_sample=args.fetch_sample,
        )
    except PermissionError as exc:
        print(f"[AUTH ERROR] {exc}", file=sys.stderr)
        report["error"] = str(exc)
        _write_report(args.report_json, report)
        return 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[ARTIFACT ERROR] {exc}", file=sys.stderr)
        report["error"] = str(exc)
        _write_report(args.report_json, report)
        return 3

    report["artifacts"] = artifacts
    _write_report(args.report_json, report)

    for branch in ("segmentation", "detection"):
        info = artifacts[branch]
        if info:
            print(
                f"[OK] {branch.capitalize()}: {info['model_id']} ({info['source']}) "
                f"SHA-256={info['sha256'][:12]}... verified ({info['verification']})",
                flush=True,
            )
        else:
            print(f"[INFO] {branch.capitalize()}: disabled", flush=True)
    if artifacts["sample"]["ready"]:
        print(
            f"[OK] CC0 sample verified at {artifacts['sample']['path']}",
            flush=True,
        )

    if args.prepare_only:
        return 0

    if args.open_browser:
        threading.Thread(
            target=_open_browser_when_ready, args=(args.port,), daemon=True
        ).start()

    print(
        f"[START] RibMap-X Viewer at http://127.0.0.1:{args.port}/ "
        f"(device={artifacts['device']}, det_device={artifacts['det_device']})",
        flush=True,
    )
    viewer_main(_forward_viewer_argv(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
