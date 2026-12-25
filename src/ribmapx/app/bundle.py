"""Minimal deployment bundle builder and cleanliness verifier for RibMap-X."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ribmapx import __version__

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Strict allowlist: ONLY runtime inference, backend, frontend, configs, and launchers.
ALLOWLIST_FILES: tuple[str, ...] = (
    "src/ribmapx/__init__.py",
    "src/ribmapx/app/__init__.py",
    "src/ribmapx/app/cli.py",
    "src/ribmapx/app/deploy.py",
    "src/ribmapx/app/display.py",
    "src/ribmapx/app/imaging.py",
    "src/ribmapx/app/inference.py",
    "src/ribmapx/app/pacs.py",
    "src/ribmapx/app/server.py",
    "src/ribmapx/association/__init__.py",
    "src/ribmapx/association/matcher.py",
    "src/ribmapx/detection/__init__.py",
    "src/ribmapx/detection/data.py",
    "src/ribmapx/detection/model.py",
    "src/ribmapx/pipeline/__init__.py",
    "src/ribmapx/pipeline/inference.py",
    "src/ribmapx/pipeline/registry.py",
    "src/ribmapx/preprocessing/__init__.py",
    "src/ribmapx/preprocessing/vindr.py",
    "src/ribmapx/segmentation/__init__.py",
    "src/ribmapx/segmentation/model.py",
    "src/ribmapx/uncertainty/__init__.py",
    "src/ribmapx/uncertainty/abstention.py",
    "configs/association/frac04.yaml",
    "configs/association/xraydar_val_locked_v1.json",
    "configs/detection/frac03.yaml",
    "configs/segmentation/s0.yaml",
    "configs/segmentation/s1_finetune.yaml",
    "scripts/viewer.py",
    "scripts/bootstrap_app.py",
    "scripts/run_app.ps1",
    "scripts/run_app.sh",
    "requirements_runtime.txt",
    "LICENSE",
)

ALLOWLIST_DOCS: tuple[str, ...] = (
    "docs/DEPLOYMENT_GUIDE.md",
    "docs/DEMO_RUNBOOK.md",
    "docs/RELEASE_NOTES.md",
)

EXCLUDED_RESEARCH_COMPONENTS: tuple[str, ...] = (
    "src/ribmapx/drr",
    "src/ribmapx/evaluation",
    "src/ribmapx/visualization",
    "src/ribmapx/segmentation/trainer.py",
    "src/ribmapx/segmentation/s1.py",
    "src/ribmapx/detection/trainer.py",
    "src/ribmapx/detection/pipeline.py",
    "src/ribmapx/detection/xraydar.py",
    "src/ribmapx/detection/release.py",
    "src/ribmapx/detection/audit.py",
    "src/ribmapx/detection/kaggle_source.py",
    "src/ribmapx/detection/real_staging.py",
    "src/ribmapx/preprocessing/fracture_data.py",
    "configs/drr",
    "configs/splits",
    "configs/detection/approval.json",
    "configs/segmentation/s1.yaml",
    "configs/segmentation/s1_pretrain.yaml",
    "scripts/train_*",
    "scripts/run_hpc_*",
    "scripts/render_drr_dataset.py",
    "scripts/evaluate_*",
    "notebooks",
    "experiments",
    "data (training datasets / CT volumes / DRRs)",
    "tests",
)

_FORBIDDEN_SUBPATHS: tuple[str, ...] = (
    "src/ribmapx/drr/",
    "src/ribmapx/evaluation/",
    "src/ribmapx/visualization/",
    "notebooks/",
    "experiments/",
    "tests/",
    ".git/",
)
_FORBIDDEN_NAMES: tuple[str, ...] = (
    "trainer.py",
    "s1.py",
    "xraydar.py",
    "release.py",
    "audit.py",
    "fracture_data.py",
    "kaggle_source.py",
    "real_staging.py",
    ".env",
)
_FORBIDDEN_PREFIXES: tuple[str, ...] = ("train_", "run_hpc_")
_FORBIDDEN_SUFFIXES: tuple[str, ...] = (
    ".dcm",
    ".dicom",
    ".nii",
    ".nii.gz",
    ".nrrd",
    ".npz",
    ".npy",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".pyc",
)

_RUNTIME_PYPROJECT_TEMPLATE = """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "ribmapx"
version = "{version}"
description = "RibMap-X minimal runtime deployment bundle"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26,<2",
    "pillow>=10.0",
    "torch>=2.2",
    "torchvision>=0.17",
    "PyYAML>=6,<7",
    "opencv-python-headless>=4.9,<4.12",
    "pydicom>=3.0.2,<4",
    "segmentation-models-pytorch>=0.3.3",
    "safetensors>=0.5,<1",
    "huggingface-hub>=0.23,<3",
    "starlette>=0.49,<2",
    "uvicorn>=0.35,<1",
]

[project.scripts]
ribmapx-viewer = "ribmapx.app.cli:main"
ribmapx-infer = "ribmapx.pipeline.inference:main"
ribmapx-setup = "ribmapx.app.deploy:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"ribmapx.app" = ["static/*"]
"""


def _git_commit_sha(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_release_dir(src: Path, dst: Path, kind: str) -> dict[str, Any]:
    from ribmapx.pipeline.registry import (
        verify_detection_release_dir,
        verify_segmentation_release_dir,
    )

    if kind == "segmentation":
        model_id, run_id, _, digest = verify_segmentation_release_dir(src)
    else:
        model_id, run_id, _, digest = verify_detection_release_dir(src)
    dst.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in sorted(src.iterdir()):
        if item.is_file():
            _copy_file(item, dst / item.name)
            copied.append(item.name)
    return {
        "model_id": model_id,
        "run_id": run_id,
        "sha256": digest,
        "files": copied,
        "bundle_path": str(dst.relative_to(dst.parents[2])).replace("\\", "/"),
    }


def _file_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        if rel == "DEPLOYMENT_MANIFEST.json":
            continue
        records.append(
            {
                "path": rel,
                "size_bytes": item.stat().st_size,
                "sha256": _sha256_file(item),
            }
        )
    return records


def build_release_bundle(
    output_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    include_seg_dir: Path | None = None,
    include_det_dir: Path | None = None,
    include_sample: Path | None = None,
    skip_docs_missing: bool = False,
    archive: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Assemble a minimal, verified runtime-only deployment bundle."""
    target = output_dir.resolve()
    if target.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {target}. Pass --overwrite to replace."
            )
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    for rel in ALLOWLIST_FILES:
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required runtime file: {src}")
        _copy_file(src, target / rel)

    static_src = repo_root / "src/ribmapx/app/static"
    for item in sorted(static_src.rglob("*")):
        if item.is_file() and "__pycache__" not in item.parts:
            rel = item.relative_to(repo_root).as_posix()
            _copy_file(item, target / rel)

    for rel in ALLOWLIST_DOCS:
        src = repo_root / rel
        if src.is_file():
            _copy_file(src, target / rel)
        elif not skip_docs_missing:
            raise FileNotFoundError(
                f"Missing runtime doc: {src} (use --skip-docs-missing to omit)"
            )

    (target / "pyproject.toml").write_text(
        _RUNTIME_PYPROJECT_TEMPLATE.format(version=__version__),
        encoding="utf-8",
        newline="\n",
    )

    bundled_models: dict[str, Any] = {}
    if include_seg_dir is not None:
        bundled_models["segmentation"] = _copy_release_dir(
            include_seg_dir,
            target / "outputs/hf_release/rib-seg-drr-ft",
            "segmentation",
        )
    if include_det_dir is not None:
        bundled_models["detection"] = _copy_release_dir(
            include_det_dir,
            target / "outputs/hf_release_frac/rib-frac-det-f1-projected",
            "detection",
        )

    sample_meta: dict[str, Any] | None = None
    if include_sample is not None:
        from ribmapx.app.imaging import SAMPLE_SHA

        digest = _sha256_file(include_sample)
        if digest != SAMPLE_SHA:
            raise ValueError(
                f"CC0 sample SHA-256 mismatch: got {digest}, expected {SAMPLE_SHA}"
            )
        dst = target / "data/viewer/chest-pa.png"
        _copy_file(include_sample, dst)
        sample_meta = {"path": "data/viewer/chest-pa.png", "sha256": digest}

    files = _file_records(target)
    total_bytes = sum(entry["size_bytes"] for entry in files)
    manifest: dict[str, Any] = {
        "name": "ribmapx-runtime",
        "version": __version__,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": _git_commit_sha(repo_root),
        "allow_models": bool(bundled_models),
        "allow_sample": sample_meta is not None,
        "bundled_models": bundled_models,
        "bundled_sample": sample_meta,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "excluded_research_components": list(EXCLUDED_RESEARCH_COMPONENTS),
        "files": files,
    }
    manifest_path = target / "DEPLOYMENT_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    verification = verify_bundle_cleanliness(
        target,
        allow_models=bool(bundled_models),
        allow_sample=sample_meta is not None,
    )
    if not verification["clean"]:
        raise RuntimeError(f"Bundle verification failed: {verification['violations']}")

    archive_info: dict[str, Any] | None = None
    if archive:
        if archive == "zip":
            arch_path = target.with_suffix(".zip")
            with zipfile.ZipFile(
                arch_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                for item in sorted(target.rglob("*")):
                    if item.is_file():
                        zf.write(
                            item,
                            arcname=f"{target.name}/{item.relative_to(target).as_posix()}",
                        )
        elif archive == "tar.gz":
            arch_path = target.parent / f"{target.name}.tar.gz"
            with tarfile.open(arch_path, "w:gz") as tf:
                tf.add(target, arcname=target.name)
        else:
            raise ValueError(f"Unsupported archive format: {archive}")
        archive_info = {
            "path": str(arch_path),
            "size_bytes": arch_path.stat().st_size,
            "sha256": _sha256_file(arch_path),
        }

    return {
        "bundle_dir": str(target),
        "manifest_path": str(manifest_path),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "verification": verification,
        "archive": archive_info,
    }


def verify_bundle_cleanliness(
    bundle_dir: Path,
    *,
    allow_models: bool = False,
    allow_sample: bool = False,
) -> dict[str, Any]:
    """Verify zero research/training/patient files and check manifest SHA-256."""
    root = bundle_dir.resolve()
    violations: list[str] = []

    manifest_path = root / "DEPLOYMENT_MANIFEST.json"
    if not manifest_path.is_file():
        return {"clean": False, "violations": ["Missing DEPLOYMENT_MANIFEST.json"]}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("files", []):
        p = root / entry["path"]
        if not p.is_file():
            violations.append(f"Missing manifest file: {entry['path']}")
        elif _sha256_file(p) != entry["sha256"]:
            violations.append(f"SHA-256 mismatch: {entry['path']}")

    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        rel_lower = rel.lower()
        name_lower = item.name.lower()
        if any(sub in rel_lower for sub in _FORBIDDEN_SUBPATHS):
            violations.append(f"Forbidden research path: {rel}")
        if name_lower in _FORBIDDEN_NAMES:
            violations.append(f"Forbidden file: {rel}")
        if name_lower.startswith(_FORBIDDEN_PREFIXES):
            violations.append(f"Forbidden training/HPC script: {rel}")
        if rel_lower.endswith(".safetensors") and not allow_models:
            violations.append(f"Unexpected bundled weights: {rel}")
        if rel_lower.endswith(".png") and not (
            allow_sample and rel == "data/viewer/chest-pa.png"
        ):
            violations.append(f"Unexpected image file: {rel}")
        if rel_lower.endswith(_FORBIDDEN_SUFFIXES):
            violations.append(f"Forbidden extension: {rel}")

    return {"clean": not violations, "violations": violations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Target directory for the minimal runtime bundle (keep outside Git)",
    )
    parser.add_argument("--include-seg-dir", type=Path, default=None)
    parser.add_argument("--include-det-dir", type=Path, default=None)
    parser.add_argument("--include-sample", type=Path, default=None)
    parser.add_argument("--skip-docs-missing", action="store_true")
    parser.add_argument("--archive", choices=("zip", "tar.gz"), default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    result = build_release_bundle(
        args.output,
        include_seg_dir=args.include_seg_dir,
        include_det_dir=args.include_det_dir,
        include_sample=args.include_sample,
        skip_docs_missing=args.skip_docs_missing,
        archive=args.archive,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
