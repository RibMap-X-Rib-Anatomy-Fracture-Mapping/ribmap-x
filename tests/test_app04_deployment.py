"""APP-04 deployment, packaging, dependency parity, privacy, and model-card tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ribmapx.app.bundle import build_release_bundle, verify_bundle_cleanliness
from ribmapx.app.deploy import inspect_environment, prepare_artifacts
from ribmapx.pipeline.registry import resolve_repo_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_runtime_requirements_match_pyproject() -> None:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    expected = set(pyproject["project"]["dependencies"]) | set(
        pyproject["project"]["optional-dependencies"]["app"]
    )
    req_lines = {
        line.strip()
        for line in (REPO_ROOT / "requirements_runtime.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert req_lines == expected
    # Console entrypoints declared for packaged runtime
    scripts = pyproject["project"]["scripts"]
    assert set(scripts) >= {"ribmapx-viewer", "ribmapx-infer", "ribmapx-setup"}


def test_ribmapx_home_config_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "configs/custom/test.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("ok: true\n", encoding="utf-8")
    monkeypatch.setenv("RIBMAPX_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert resolve_repo_path("configs/custom/test.yaml").resolve() == cfg.resolve()


def test_release_bundle_isolation_and_manifest_integrity(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    info = build_release_bundle(
        bundle_dir, skip_docs_missing=True, archive="zip", overwrite=True
    )
    assert info["verification"]["clean"] is True
    assert Path(info["archive"]["path"]).is_file()

    # Tampering a bundled file must fail cleanliness check
    target = bundle_dir / "configs/association/frac04.yaml"
    original = target.read_text(encoding="utf-8")
    target.write_text(original + "\n# tamper\n", encoding="utf-8")
    bad = verify_bundle_cleanliness(bundle_dir)
    assert not bad["clean"] and any("SHA-256 mismatch" in v for v in bad["violations"])
    target.write_text(original, encoding="utf-8")

    # Isolated subprocess with ONLY bundle/src on PYTHONPATH must run app cleanly
    # and NOT expose training/DRR/evaluation modules.
    script = """
import io, json, sys
import numpy as np
from PIL import Image
from starlette.testclient import TestClient

for forbidden in ("ribmapx.drr", "ribmapx.evaluation", "ribmapx.segmentation.trainer"):
    try:
        __import__(forbidden)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"Forbidden module leaked into bundle: {forbidden}")

from ribmapx.app.inference import Pipeline
from ribmapx.app.server import create_app

app = create_app(Pipeline.local(device="cpu"))
buf = io.BytesIO()
Image.fromarray(np.linspace(0, 255, 64 * 80, dtype=np.uint8).reshape(64, 80)).save(buf, format="PNG")
with TestClient(app, base_url="http://127.0.0.1") as client:
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/status").json()["version"] == "1.0.0"
    r = client.post("/api/analyze", headers={"Content-Type": "application/octet-stream"}, content=buf.getvalue())
    assert r.status_code == 200
print("BUNDLE_ISOLATION_OK")
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(bundle_dir / "src"),
        "RIBMAPX_HOME": str(bundle_dir),
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BUNDLE_ISOLATION_OK" in proc.stdout


def test_deploy_diagnostics_and_fail_closed_verification(tmp_path: Path) -> None:
    env_report = inspect_environment()
    assert env_report["python_ok"] is True
    assert env_report["ready"] is True
    assert env_report["missing_packages"] == []
    assert env_report["app_version"] == "1.0.0"

    # Viewer-only preparation succeeds completely offline
    prep = prepare_artifacts(
        no_seg=True,
        no_det=True,
        device="cpu",
        offline=True,
        sample_path=tmp_path / "absent.png",
        default_release=tmp_path / "no_release",
    )
    assert prep["segmentation"] is None and prep["detection"] is None
    assert prep["locked_val_selected_on"] == "xraydar_val_only"

    # Tampered checkpoint fails closed
    bad_ckpt = tmp_path / "bad.pt"
    bad_ckpt.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_artifacts(
            seg_model="SEG-S1",
            seg_path=bad_ckpt,
            no_det=True,
            device="cpu",
            offline=True,
            sample_path=tmp_path / "absent.png",
            default_release=tmp_path / "no_release",
        )


def test_privacy_audit_and_model_cards_pass() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/audit_repo_privacy.py"), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    audit = json.loads(proc.stdout)
    assert audit["clean"] is True and audit["violation_count"] == 0

    mc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/sync_hf_model_cards.py"),
            "--validate-local",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    mc_json = json.loads(mc.stdout)
    assert mc_json["ok"] is True and len(mc_json["cards"]) == 4
