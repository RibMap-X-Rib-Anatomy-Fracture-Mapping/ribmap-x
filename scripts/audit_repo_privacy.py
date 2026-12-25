"""Repository privacy, medical-data, secrets, and LF line-ending auditor.

Zero third-party dependencies so it runs reliably in CI and pre-release checks.
Note: This script audits Git-tracked files only; it is NOT a clinical DICOM
de-identification scanner for pixel-burned patient text.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

BLOCKED_ROOTS: tuple[str, ...] = (
    "data/",
    "datasets/",
    "models/",
    "checkpoints/",
    "weights/",
    "outputs/",
    "output/",
    "artifacts/",
    "runs/",
    "experiments/runs/",
    "dist/",
    "build/",
    "wandb/",
    "mlruns/",
)

BLOCKED_ENDINGS: tuple[str, ...] = (
    ".dcm",
    ".dicom",
    ".nii",
    ".nii.gz",
    ".nrrd",
    ".mha",
    ".mhd",
    ".mnc",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".parquet",
    ".arrow",
    ".csv",
    ".tsv",
    ".jsonl",
    ".pkl",
    ".pickle",
    ".rle",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".mp4",
    ".mov",
    ".avi",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".pb",
    ".tflite",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".7z",
    ".rar",
    ".zst",
    ".pem",
    ".p12",
    ".pfx",
    ".key",
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
    (
        "hardcoded_dicomweb_secret",
        re.compile(
            r"""RIBMAPX_DICOMWEB_(?:PASSWORD|TOKEN)\s*=\s*['"](?!<|REPLACE_|synthetic|changeme|example)[^'"]{8,}['"]""",
            re.IGNORECASE,
        ),
    ),
)

LF_CHECK_ROOTS: tuple[str, ...] = ("src/", "scripts/", "tests/", "configs/", ".github/")
LF_CHECK_EXTS: tuple[str, ...] = (
    ".py",
    ".sh",
    ".ps1",
    ".yaml",
    ".yml",
    ".json",
    ".js",
    ".css",
    ".html",
    ".md",
)


def _tracked_files(repo_root: Path) -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root)
    return [p for p in raw.decode("utf-8").split("\0") if p]


def audit_repository(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    paths = _tracked_files(repo_root)
    violations: list[dict[str, str]] = []
    crlf_files: list[str] = []

    for rel in paths:
        file = repo_root / rel
        basename = PurePosixPath(rel).name.lower()
        normalized = rel.lower()

        if normalized.startswith(BLOCKED_ROOTS):
            violations.append({"file": rel, "reason": "Local-only directory tracked"})
            continue
        if basename.endswith(BLOCKED_ENDINGS):
            violations.append(
                {"file": rel, "reason": "Data / image / model / key file tracked"}
            )
            continue
        if basename == ".env" or (
            basename.startswith(".env.") and basename != ".env.example"
        ):
            violations.append(
                {"file": rel, "reason": "Environment secret file tracked"}
            )
            continue
        if basename.startswith(("id_rsa", "id_ed25519")):
            violations.append({"file": rel, "reason": "SSH private key may be tracked"})
            continue
        if not file.is_file():
            continue
        if file.stat().st_size > 10 * 1024 * 1024:
            violations.append({"file": rel, "reason": "File exceeds 10 MiB limit"})
            continue

        if file.suffix.lower() == ".ipynb":
            try:
                nb = json.loads(file.read_text(encoding="utf-8"))
                for cell in nb.get("cells", []):
                    if cell.get("outputs") or cell.get("attachments"):
                        violations.append(
                            {
                                "file": rel,
                                "reason": "Notebook contains embedded output or attachments",
                            }
                        )
                        break
            except (ValueError, OSError):
                violations.append(
                    {"file": rel, "reason": "Invalid or unreadable notebook"}
                )
            continue

        # Secret & LF checks on tracked UTF-8 text files.
        if file.suffix.lower() in LF_CHECK_EXTS or basename in {
            "dockerfile",
            ".dockerignore",
        }:
            try:
                raw_bytes = file.read_bytes()
            except OSError:
                continue
            if normalized.startswith(LF_CHECK_ROOTS) and b"\r" in raw_bytes:
                crlf_files.append(rel)
            # Do not flag this scanner's own regex definitions.
            if rel == "scripts/audit_repo_privacy.py":
                continue
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue
            for rule_name, pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    violations.append(
                        {
                            "file": rel,
                            "reason": f"Potential secret detected ({rule_name})",
                        }
                    )

    for rel in crlf_files:
        violations.append(
            {"file": rel, "reason": "CRLF line ending detected (expected LF)"}
        )

    return {
        "clean": not violations,
        "tracked_files_scanned": len(paths),
        "violation_count": len(violations),
        "violations": violations,
        "note": "Tracked-file audit only (NOT a pixel-level medical privacy scanner).",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    parser.add_argument("--github-annotations", action="store_true")
    args = parser.parse_args(argv)

    result = audit_repository(REPO_ROOT)
    if args.github_annotations:
        for item in result["violations"]:
            print(f"::error file={item['file']}::{item['reason']}")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        status = "PASSED" if result["clean"] else "FAILED"
        print(
            f"[PRIVACY AUDIT {status}] Scanned {result['tracked_files_scanned']} tracked files, "
            f"{result['violation_count']} violations. {result['note']}"
        )
        for item in result["violations"]:
            print(f"  - {item['file']}: {item['reason']}")
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
