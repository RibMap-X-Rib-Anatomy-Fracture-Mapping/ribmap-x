"""Minimal deployment bundle builder and cleanliness verifier for RibMap-X."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import tarfile
import tempfile
import uuid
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
    "src/ribmapx/app/bundle.py",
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
    "scripts/runtime_env.py",
    "runtime_versions.json",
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

_STATIC = "src/ribmapx/app/static"
_STATIC_FILES = {
    "annotations.js",
    "app.js",
    "atlas.js",
    "comparison.js",
    "desk.css",
    "film.js",
    "findings.js",
    "index.html",
    "layers.js",
    "library.js",
    "manrope-latin-ext.woff2",
    "manrope-latin.woff2",
    "manrope-license.txt",
    "manrope-vietnamese.woff2",
    "mark.svg",
    "measurement.js",
    "motion.js",
    "reports.js",
    "tone.js",
    "windowing.js",
    "workbench.css",
}
_MANIFEST = "DEPLOYMENT_MANIFEST.json"
_SAMPLE = "data/viewer/chest-pa.png"
_MODEL_FILES = ("config.json", "experiment.json", "model.safetensors")
_MODEL_PATHS = {
    "segmentation": {
        "SEG-S0": "outputs/hf_release/rib-seg-no-drr",
        "SEG-S1": "outputs/hf_release/rib-seg-drr-ft",
    },
    "detection": {
        "F0": "outputs/hf_release_frac/rib-frac-det-f0",
        "F1-PROJECTED": "outputs/hf_release_frac/rib-frac-det-f1-projected",
    },
}

_RUNTIME_PYPROJECT_TEMPLATE = """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "ribmapx"
version = "{version}"
description = "RibMap-X minimal runtime deployment bundle"
requires-python = ">=3.11"
dependencies = [
    "packaging>=23",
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


def _reject_links(path: Path) -> None:
    # Include Windows directory junctions and dangling symlinks.
    for part in (path.absolute(), *path.absolute().parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Links are not allowed in a release path: {part}")


def _copy_file(src: Path, dst: Path) -> None:
    _reject_links(src)
    if not src.is_file():
        raise FileNotFoundError(f"Missing runtime file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _model_spec(folder: Path, kind: str) -> dict[str, Any]:
    from ribmapx.pipeline.registry import resolve_model_artifact

    _reject_links(folder)
    for item in folder.iterdir():
        _reject_links(item)
    artifact = resolve_model_artifact(kind, local_path=folder, verify_registry_sha=True)
    if not artifact.registry_verified:
        raise ValueError("Only pinned weights can be included in a release")
    return {
        "model_id": artifact.model_id,
        "run_id": artifact.run_id,
        "sha256": artifact.sha256,
        "files": list(_MODEL_FILES),
        "bundle_path": _MODEL_PATHS[kind][artifact.model_id],
    }


def _inventory(root: Path) -> tuple[set[str], set[str]]:
    files: set[str] = set()
    dirs: set[str] = set()
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            _reject_links(path)
            rel = path.relative_to(root).as_posix()
            if path.is_dir():
                dirs.add(rel)
                pending.append(path)
            elif path.is_file():
                files.add(rel)
            else:
                raise ValueError(f"Unexpected entry: {rel}")
    return files, dirs


def _verify(root: Path, allow_models: bool, allow_sample: bool) -> dict[str, Any]:
    _reject_links(root)
    actual, dirs = _inventory(root)
    if _MANIFEST not in actual:
        raise ValueError(f"Missing {_MANIFEST}")
    actual.remove(_MANIFEST)
    manifest = json.loads((root / _MANIFEST).read_text(encoding="utf-8"))
    if manifest["name"] != "ribmapx-runtime" or manifest["version"] != __version__:
        raise ValueError("Not a matching RibMap-X deployment")
    models = manifest["bundled_models"]
    sample = manifest["bundled_sample"]
    if (
        not isinstance(models, dict)
        or manifest["allow_models"] is not bool(models)
        or manifest["allow_sample"] is not (sample is not None)
        or (models and not allow_models)
        or (sample is not None and not allow_sample)
    ):
        raise ValueError("Unexpected model or sample policy")
    required = (
        set(ALLOWLIST_FILES)
        | {f"{_STATIC}/{f}" for f in _STATIC_FILES}
        | {"pyproject.toml"}
    )
    for kind, spec in models.items():
        folder = _MODEL_PATHS[kind][spec["model_id"]]
        required.update(f"{folder}/{f}" for f in _MODEL_FILES)
    if sample is not None:
        required.add(_SAMPLE)
    entries = manifest["files"]
    paths = {item["path"] for item in entries}
    if not required <= paths or not paths <= required.union(ALLOWLIST_DOCS):
        raise ValueError(
            f"Unexpected or missing release files: {sorted((required - paths) | (paths - required - set(ALLOWLIST_DOCS)))}"
        )
    if (
        actual != paths
        or len(paths) != len(entries)
        or manifest["file_count"] != len(paths)
    ):
        raise ValueError(
            f"Manifest count, duplicate or file mismatch: {sorted(actual ^ paths)}"
        )
    expected_dirs = {
        parent.as_posix()
        for f in paths
        for parent in Path(f).parents
        if parent != Path(".")
    }
    if dirs != expected_dirs:
        raise ValueError(f"Unexpected directory: {sorted(dirs ^ expected_dirs)}")
    total = 0
    for item in entries:
        path = root / item["path"]
        if _sha256_file(path) != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {item['path']}")
        size = path.stat().st_size
        if size != item["size_bytes"]:
            raise ValueError(f"Size mismatch: {item['path']}")
        total += size
    if total != manifest["total_bytes"]:
        raise ValueError("Total size mismatch")
    if sample is not None:
        from ribmapx.app.imaging import SAMPLE_SHA

        if (
            sample != {"path": _SAMPLE, "sha256": SAMPLE_SHA}
            or _sha256_file(root / _SAMPLE) != SAMPLE_SHA
        ):
            raise ValueError("CC0 sample SHA-256 mismatch")
    for kind, spec in models.items():
        if spec != _model_spec(root / _MODEL_PATHS[kind][spec["model_id"]], kind):
            raise ValueError(f"Invalid bundled model metadata: {kind}")
    return manifest


def verify_bundle_cleanliness(
    bundle_dir: Path, *, allow_models: bool = False, allow_sample: bool = False
) -> dict[str, Any]:
    """Validate exact payload membership before reading any manifest-supplied path."""
    try:
        _verify(bundle_dir, allow_models, allow_sample)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"clean": False, "violations": [str(exc)]}
    return {"clean": True, "violations": []}


def deployment_manifest(home: Path) -> dict[str, Any] | None:
    path = home / _MANIFEST
    if not path.exists() and not path.is_symlink():
        project = home / "pyproject.toml"
        if project.is_file() and "RibMap-X minimal runtime deployment bundle" in (
            project.read_text(encoding="utf-8")
        ):
            raise ValueError(f"Missing {_MANIFEST} in runtime bundle")
        return None
    try:
        return _verify(home, True, True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid deployment manifest: {exc}") from exc


def _stage(
    root: Path,
    source: Path,
    seg: Path | None,
    det: Path | None,
    sample: Path | None,
    skip_docs: bool,
) -> dict[str, Any]:
    for rel in ALLOWLIST_FILES:
        _copy_file(source / rel, root / rel)
    static = source / _STATIC
    if {f.name for f in static.iterdir()} != _STATIC_FILES:
        raise ValueError("Unexpected or missing static file")
    for name in _STATIC_FILES:
        _copy_file(static / name, root / _STATIC / name)
    for rel in ALLOWLIST_DOCS:
        if not skip_docs or (source / rel).is_file():
            _copy_file(source / rel, root / rel)
    (root / "pyproject.toml").write_text(
        _RUNTIME_PYPROJECT_TEMPLATE.format(version=__version__),
        encoding="utf-8",
        newline="\n",
    )
    models = {}
    for kind, folder in (("segmentation", seg), ("detection", det)):
        if folder is not None:
            spec = _model_spec(folder, kind)
            for name in _MODEL_FILES:
                _copy_file(folder / name, root / spec["bundle_path"] / name)
            models[kind] = spec
    sample_meta = None
    if sample is not None:
        _copy_file(sample, root / _SAMPLE)
        sample_meta = {"path": _SAMPLE, "sha256": _sha256_file(root / _SAMPLE)}
    files = [
        {
            "path": rel,
            "size_bytes": (root / rel).stat().st_size,
            "sha256": _sha256_file(root / rel),
        }
        for rel in sorted(_inventory(root)[0])
    ]
    manifest = {
        "name": "ribmapx-runtime",
        "version": __version__,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": _git_commit_sha(source),
        "allow_models": bool(models),
        "allow_sample": sample is not None,
        "bundled_models": models,
        "bundled_sample": sample_meta,
        "file_count": len(files),
        "total_bytes": sum(entry["size_bytes"] for entry in files),
        "excluded_research_components": list(EXCLUDED_RESEARCH_COMPONENTS),
        "files": files,
    }
    (root / _MANIFEST).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return _verify(root, bool(models), sample is not None)


def _archive(root: Path, path: Path, kind: str) -> None:
    if kind == "zip":
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in sorted(_inventory(root)[0]):
                zf.write(root / rel, arcname=f"{root.name}/{rel}")
    else:
        with tarfile.open(path, "x:gz") as tf:
            tf.add(root, arcname=root.name)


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
    """Build in a sibling staging area. Never delete an arbitrary output path."""
    if archive not in (None, "zip", "tar.gz"):
        raise ValueError(f"Unsupported archive format: {archive}")
    _reject_links(output_dir)
    target = output_dir.resolve()
    sources = (repo_root, Path.cwd(), include_seg_dir, include_det_dir, include_sample)
    if any(p is not None and p.resolve().is_relative_to(target) for p in sources):
        raise ValueError("Release target contains input or working directory")
    archive_path = target.with_name(f"{target.name}.{archive}") if archive else None
    if archive_path and (archive_path.exists() or archive_path.is_symlink()):
        raise FileExistsError(f"Archive already exists: {archive_path}")
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {target}")
        if deployment_manifest(target) is None:
            raise ValueError("Refusing to replace an unrecognized directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".ribmap-stage-"
    ) as temp:
        staged = Path(temp) / target.name
        manifest = _stage(
            staged,
            repo_root,
            include_seg_dir,
            include_det_dir,
            include_sample,
            skip_docs_missing,
        )
        info = None
        if archive and archive_path:
            packed = Path(temp) / archive_path.name
            _archive(staged, packed, archive)
            info = {
                "path": str(archive_path),
                "size_bytes": packed.stat().st_size,
                "sha256": _sha256_file(packed),
            }
        # Back up beside the stage, outside its cleanup scope even if rollback fails.
        backup = None
        if target.exists():
            if not overwrite or deployment_manifest(target) is None:
                raise FileExistsError(f"Refusing to replace {target}")
            backup = target.with_name(f".ribmap-previous-{uuid.uuid4().hex}")
            target.rename(backup)
        try:
            staged.rename(target)
            if archive_path:
                try:
                    # Atomic create-if-absent on the same filesystem.
                    import os

                    os.link(packed, archive_path)
                except OSError:
                    target.rename(staged)
                    raise
        except BaseException:
            if backup is not None:
                backup.rename(target)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    return {
        "bundle_dir": str(target),
        "manifest_path": str(target / _MANIFEST),
        "file_count": manifest["file_count"],
        "total_bytes": manifest["total_bytes"],
        "verification": {"clean": True, "violations": []},
        "archive": info,
    }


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
