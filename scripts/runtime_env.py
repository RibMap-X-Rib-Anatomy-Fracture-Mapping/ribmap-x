"""Provision and verify an isolated runtime before invoking the application."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "runtime_versions.json"
REQUIREMENTS = ROOT / "requirements_runtime.txt"


def select_backend(device: str, backend: str) -> str:
    if backend != "auto":
        if device == "cuda" and backend == "cpu":
            raise ValueError("CUDA requested with CPU wheels")
        return backend
    if device == "cpu":
        return "cpu"
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            probe = subprocess.run(
                [smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                check=False,
                timeout=10,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                return "cu128"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "cu128" if device == "cuda" else "cpu"


def provision(
    backend: str, location: Path | None, offline: bool, wheelhouse: Path | None
) -> Path:
    # The release tree must stay immutable, even for an editable development checkout.
    home = (location or ROOT.parent / f".{ROOT.name}-runtime-{backend}").absolute()
    if (ROOT / "DEPLOYMENT_MANIFEST.json").exists() and home.resolve().is_relative_to(
        ROOT
    ):
        raise ValueError("Place the venv outside the deployment bundle")
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = home / ".ribmapx_runtime_installed"
    versions = json.loads(VERSIONS.read_text(encoding="utf-8"))[backend]
    key = (
        backend
        + "|"
        + hashlib.sha256(
            REQUIREMENTS.read_bytes()
            + VERSIONS.read_bytes()
            + Path(__file__).read_bytes()
        ).hexdigest()
    )
    valid = (
        python.is_file()
        and stamp.is_file()
        and stamp.read_text(encoding="utf-8") == key
    )
    if not valid and offline and wheelhouse is None and not python.is_file():
        raise ValueError(
            "Offline launch needs a prepared venv or --wheelhouse. No downloads attempted."
        )
    if not python.is_file():
        if home.exists() and any(home.iterdir()):
            raise ValueError(f"Not an empty runtime directory: {home}")
        subprocess.run([sys.executable, "-m", "venv", str(home)], check=True)
    if not (home / "pyvenv.cfg").is_file():
        raise ValueError("Expected a dedicated Python virtual environment")
    if not valid and (not offline or wheelhouse is not None):
        uv = shutil.which("uv")
        install = (
            [uv, "pip", "install", "--python", str(python)]
            if uv
            else [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
        )
        if wheelhouse:
            if not wheelhouse.is_dir():
                raise ValueError("Wheelhouse directory missing")
            install += [
                "--no-index",
                "--find-links",
                str(wheelhouse),
                "--only-binary",
                ":all:",
            ]
            if uv:
                install.append("--offline")
        index = (
            []
            if wheelhouse or sys.platform == "darwin"
            else ["--index-url", f"https://download.pytorch.org/whl/{backend}"]
        )
        suffix = "" if sys.platform == "darwin" else f"+{backend}"
        pins = [
            f"{name}=={version}{suffix}"
            for name, version in zip(("torch", "torchvision"), versions, strict=True)
        ]
        subprocess.run([*install, *pins, *index], check=True)
        subprocess.run([*install, "-r", str(REQUIREMENTS)], check=True)
    # Check the installed binaries on every launch. A stamp is not proof of CUDA/NMS.
    subprocess.run(
        [
            str(python),
            "-B",
            str(ROOT / "scripts/bootstrap_app.py"),
            "--check-env",
            "--expected-backend",
            backend,
        ],
        check=True,
    )
    if not valid:
        stamp.write_text(key, encoding="utf-8")
    return python


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch-cuda",
        default="auto",
        choices=["auto", *json.loads(VERSIONS.read_text(encoding="utf-8"))],
    )
    parser.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--venv-dir", type=Path)
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-fetch-sample", action="store_true")
    args, forward = parser.parse_known_args()
    os.environ["RIBMAPX_HOME"] = str(ROOT)
    os.environ["PYTHONUTF8"] = "1"
    os.environ.pop("PYTHONPATH", None)
    if args.offline:
        os.environ.update(HF_HUB_OFFLINE="1", UV_OFFLINE="1", PIP_NO_INDEX="1")
        forward.append("--offline")
    elif not args.no_fetch_sample:
        forward.append("--fetch-sample")
    try:
        backend = select_backend(args.device, args.torch_cuda)
        python = provision(backend, args.venv_dir, args.offline, args.wheelhouse)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[SETUP ERROR] {exc}", file=sys.stderr)
        return 1
    return subprocess.call(
        [
            str(python),
            "-B",
            str(ROOT / "scripts/bootstrap_app.py"),
            "--device",
            args.device,
            *forward,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
