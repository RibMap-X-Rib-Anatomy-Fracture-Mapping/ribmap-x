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
    other = tmp_path / "unrelated"
    other.mkdir()
    monkeypatch.chdir(other)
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
    # Development test runners may use NumPy 2. Runtime compatibility is stricter.
    assert env_report["ready"] is (not env_report["compatibility_errors"])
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


def test_guard_overwrite_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ribmapx.app import bundle

    unmanaged = tmp_path / "user"
    unmanaged.mkdir()
    sentinel = unmanaged / "keep.txt"
    sentinel.write_text("keep")
    source = tmp_path / "parent" / "repo"
    source.mkdir(parents=True)
    for path in (unmanaged, source, source.parent):
        with pytest.raises(ValueError):
            build_release_bundle(path, repo_root=source, overwrite=True)
    assert sentinel.read_text() == "keep"
    path = tmp_path / "release.1"
    build_release_bundle(path)
    manifest = path / "DEPLOYMENT_MANIFEST.json"
    before = manifest.read_bytes()
    with pytest.raises(FileNotFoundError):
        build_release_bundle(path, repo_root=tmp_path / "absent", overwrite=True)
    assert manifest.read_bytes() == before
    old_zip = tmp_path / "release.1.zip"
    old_zip.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        build_release_bundle(path, archive="zip", overwrite=True)
    assert old_zip.read_bytes() == b"existing"
    old_zip.unlink()

    def refuse(*args: object) -> None:
        raise OSError("simulated archive publication error")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", refuse)
        with pytest.raises(OSError, match="publication"):
            build_release_bundle(path, archive="zip", overwrite=True)
    assert manifest.read_bytes() == before and not old_zip.exists()
    info = bundle.build_release_bundle(path, archive="zip", overwrite=True)
    assert Path(info["archive"]["path"]) == old_zip


@pytest.mark.parametrize(
    "extra",
    [
        "unlisted.txt",
        "src/ribmapx/app/static/placeholder.jpg",
        "notes.jpeg",
        "other.safetensors",
    ],
)
def test_extra_files_fail_verification_and_prevent_overwrite(
    tmp_path: Path, extra: str
) -> None:
    folder = tmp_path / "release"
    build_release_bundle(folder)
    marker = folder / extra
    marker.write_bytes(b"synthetic text")
    assert not verify_bundle_cleanliness(folder, allow_models=True)["clean"]
    with pytest.raises(ValueError):
        build_release_bundle(folder, overwrite=True)
    assert marker.read_bytes() == b"synthetic text"


def test_manifest_exact_membership_and_safe_paths(tmp_path: Path) -> None:
    release = tmp_path / "bundle"
    build_release_bundle(release)
    path = release / "DEPLOYMENT_MANIFEST.json"
    original = path.read_text(encoding="utf-8")
    for key, value in [
        ("file_count", 0),
        ("total_bytes", 0),
        ("files", []),
        ("files", [{"path": "../foreign.txt"}]),
    ]:
        path.write_text(
            json.dumps({**json.loads(original), key: value}), encoding="utf-8"
        )
        assert not verify_bundle_cleanliness(release)["clean"]
    for key, value in [("size_bytes", 12), ("path", "not-approved.jpg")]:
        doc = json.loads(original)
        doc["files"][0][key] = value
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert not verify_bundle_cleanliness(release)["clean"]
    path.write_text(original, encoding="utf-8")
    (release / "unmanaged").mkdir()
    assert not verify_bundle_cleanliness(release)["clean"]


def test_static_source_is_closed(tmp_path: Path) -> None:
    import shutil

    from ribmapx.app.bundle import ALLOWLIST_FILES

    source = tmp_path / "source"
    for name in ALLOWLIST_FILES:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, source / name)
    static = Path("src/ribmapx/app/static")
    shutil.copytree(REPO_ROOT / static, source / static)
    (source / static / "private.jpg").write_text("stub")
    dest = tmp_path / "release"
    with pytest.raises(ValueError, match="static"):
        build_release_bundle(dest, repo_root=source, skip_docs_missing=True)
    assert not dest.exists()


def test_bundle_rejects_link_targets(tmp_path: Path) -> None:
    original = tmp_path / "original"
    build_release_bundle(original)
    alias = tmp_path / "alias"

    def link(path: Path, target: Path) -> None:
        if os.name == "nt":
            # A directory junction exercises the reparse-point guard without
            # requiring administrator permissions or Developer Mode.
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    "New-Item -ItemType Junction -Path $env:LINK_PATH -Target $env:LINK_TARGET -ErrorAction Stop",
                ],
                env={**os.environ, "LINK_PATH": str(path), "LINK_TARGET": str(target)},
                check=True,
            )
        else:
            path.symlink_to(target, target_is_directory=True)

    link(alias, original)
    with pytest.raises(ValueError, match="Links"):
        build_release_bundle(alias, overwrite=True)
    assert verify_bundle_cleanliness(original)["clean"]
    other = tmp_path / "other"
    other.mkdir()
    link(original / "link", other)
    assert not verify_bundle_cleanliness(original)["clean"]


def test_offline_does_not_fetch_and_rejects_corrupt_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ribmapx.app import imaging
    from ribmapx.app.cli import startup_models
    from ribmapx.app.server import default_sample_path

    def no_network(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network request")

    monkeypatch.setattr(imaging, "urlopen", no_network)
    home = tmp_path / "bundle"
    build_release_bundle(home)
    monkeypatch.setenv("RIBMAPX_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    assert not prepare_artifacts(
        no_seg=True,
        no_det=True,
        device="cpu",
        offline=True,
        fetch_sample=True,
        sample_path=tmp_path / "absent.png",
    )["sample"]["ready"]
    seg, det = startup_models(
        seg_model=None,
        det_model=None,
        no_seg=False,
        no_det=False,
        seg_path=tmp_path,
        det_path=None,
    )
    assert seg.path == tmp_path and det.model is None
    assert not default_sample_path().is_relative_to(home)
    (home / "LICENSE").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_artifacts(no_seg=True, no_det=True, offline=True)
    (home / "DEPLOYMENT_MANIFEST.json").unlink()
    with pytest.raises(ValueError, match="Missing DEPLOYMENT_MANIFEST"):
        prepare_artifacts(no_seg=True, no_det=True, offline=True)


def test_reject_incompatible_packages_and_wrong_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib import metadata

    original = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "2.5.5" if name == "numpy" else original(name)
    )
    env = inspect_environment("cu128")
    assert not env["ready"] and any(
        "numpy" in err for err in env["compatibility_errors"]
    )
    if not env["torch_cuda_available"]:
        assert any("cu128" in err for err in env["compatibility_errors"])


def test_offline_setup_never_install_from_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.runtime_env import provision, select_backend

    def no_install(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected installer")

    monkeypatch.setattr(subprocess, "run", no_install)
    with pytest.raises(ValueError, match="Offline"):
        provision("cpu", tmp_path / "empty", True, None)
    with pytest.raises(ValueError, match="CUDA"):
        select_backend("cuda", "cpu")
    assert select_backend("cpu", "auto") == "cpu"


def test_backend_switch_reprobes_and_offline_wheelhouse_is_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import runtime_env

    venv = tmp_path / "env"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (venv / "pyvenv.cfg").touch()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    calls: list[list[str]] = []

    def record(args: list[str], *, check: bool) -> None:
        assert check
        calls.append(args)

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setattr(runtime_env.shutil, "which", lambda exe: "uv")
    for backend in ("cpu", "cu128", "cpu"):
        calls.clear()
        assert runtime_env.provision(backend, venv, True, wheels) == python
        assert len(calls) == 3
        for cmd in calls[:2]:
            assert {"--offline", "--no-index", "--find-links", str(wheels)} <= set(cmd)
            assert "--index-url" not in cmd
        assert len([pin for pin in calls[0] if pin.endswith("+" + backend)]) == 2
        assert calls[-1][-2:] == ["--expected-backend", backend]
        calls.clear()
        runtime_env.provision(backend, venv, True, None)
        assert len(calls) == 1 and "--check-env" in calls[0]

    def failed_probe(args: list[str], *, check: bool) -> None:
        if "--check-env" in args:
            raise subprocess.CalledProcessError(1, args)

    stamp = venv / ".ribmapx_runtime_installed"
    before = stamp.read_bytes()
    monkeypatch.setattr(subprocess, "run", failed_probe)
    with pytest.raises(subprocess.CalledProcessError):
        runtime_env.provision("cu128", venv, True, wheels)
    assert stamp.read_bytes() == before
