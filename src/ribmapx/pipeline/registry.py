"""Pinned model registry, Hugging Face artifact fetcher, and fail-closed verification.

This module is the single source of truth for resolving RibMap-X segmentation
(``SEG-S0``, ``SEG-S1``) and fracture detection (``F0``, ``F1-PROJECTED``)
artifacts from either local release folders/checkpoints or pinned Hugging Face
Hub revisions. All SHA-256 digests and locked operating thresholds are verified
fail-closed against repository-tracked configurations.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import yaml

from ribmapx.preprocessing.vindr import LABELS

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FRAC04_CONFIG = REPO_ROOT / "configs/association/frac04.yaml"
DEFAULT_LOCKED_VAL_CONFIG = REPO_ROOT / "configs/association/xraydar_val_locked_v1.json"
LOCKED_VAL_CONFIG_SHA256 = (
    "8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433"
)
REAL_SPLIT_SHA256 = "e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"

_SEG_ALIASES: dict[str, str] = {
    "SEG-S0": "SEG-S0",
    "S0": "SEG-S0",
    "SEG-S1": "SEG-S1",
    "S1": "SEG-S1",
}
_DET_ALIASES: dict[str, str] = {
    "F0": "F0",
    "DET-F0": "F0",
    "F1": "F1-PROJECTED",
    "F1-PROJECTED": "F1-PROJECTED",
    "DET-F1": "F1-PROJECTED",
    "DET-F1-PROJECTED": "F1-PROJECTED",
}

ModelTask = Literal["segmentation", "detection"]
ArtifactSource = Literal["local", "huggingface"]
ScoreMode = Literal["default", "val_fp_0.5"]


@dataclass(frozen=True)
class ModelArtifact:
    """Verified local checkpoint/config ready for strict model loading."""

    model_id: str
    task: ModelTask
    run_id: str | None
    repo_id: str | None
    revision: str | None
    filename: str
    checkpoint_path: Path
    config_path: Path
    sha256: str
    source: ArtifactSource

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.model_id,
            "run": self.run_id or self.model_id,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "filename": self.filename,
            "sha256": self.sha256,
            "source": self.source,
        }


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to CWD first, then relative to the repository root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = REPO_ROOT / candidate
    return repo_candidate if repo_candidate.exists() else candidate


def compute_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 of an existing file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing required file: {target}")
    with target.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str | None) -> str:
    """Compute SHA-256 of ``path`` and fail closed when ``expected_sha256`` mismatches."""
    digest = compute_sha256(path)
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch (checksum verification failed) for {path}: "
            f"got {digest}, expected {expected_sha256}"
        )
    return digest


def normalize_model_id(task: ModelTask, model_id: str) -> str:
    """Canonicalize model aliases (e.g. ``DET-F1-PROJECTED`` -> ``F1-PROJECTED``)."""
    key = model_id.strip().upper()
    table = _SEG_ALIASES if task == "segmentation" else _DET_ALIASES
    if key not in table:
        supported = sorted(set(table.values()))
        raise ValueError(
            f"Unsupported {task} model {model_id!r}. Supported: {supported}"
        )
    return table[key]


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` into a validated ``torch.device``."""
    if isinstance(device, torch.device):
        target = device
    else:
        raw = str(device).strip().lower()
        if raw == "auto":
            target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target = torch.device(raw)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested, but torch.cuda.is_available() is False."
        )
    return target


def load_locked_val_config(
    path: str | Path = DEFAULT_LOCKED_VAL_CONFIG,
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    """Load the immutable validation-locked FRAC-04 snapshot."""
    target = resolve_repo_path(path)
    if verify_digest:
        verify_sha256(target, LOCKED_VAL_CONFIG_SHA256)
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("selected_on") != "xraydar_val_only":
        raise ValueError(f"Invalid locked validation snapshot: {target}")
    return data


def resolve_operating_threshold(
    det_model: str,
    score_mode: str = "default",
    *,
    locked_val_path: str | Path = DEFAULT_LOCKED_VAL_CONFIG,
) -> float:
    """Return the locked detector operating threshold without inventing new cutoffs."""
    canonical = normalize_model_id("detection", det_model)
    mode = score_mode.strip().lower()
    if mode not in {"default", "val_fp_0.5"}:
        raise ValueError(
            f"Unsupported score_mode {score_mode!r}. Expected 'default' or 'val_fp_0.5'."
        )
    locked = load_locked_val_config(locked_val_path)
    det_entry = locked["detectors"][canonical]
    key = (
        "operating_score_default" if mode == "default" else "operating_score_val_fp_0.5"
    )
    value = float(det_entry[key])
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"Out-of-range locked operating threshold: {value}")
    return value


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    target = resolve_repo_path(path)
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {target}")
    return data


def verify_segmentation_release_dir(folder: Path) -> tuple[str, str, Path, str]:
    """Validate a local/HF segmentation release directory (safetensors + metadata)."""
    spec = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    experiment = meta.get("experiment_id")
    if (
        experiment not in {"SEG-S0", "SEG-S1"}
        or meta.get("seed") != 42
        or meta.get("real_split_sha256") != REAL_SPLIT_SHA256
    ):
        raise ValueError(
            "Expected SEG-S0 or fine-tuned SEG-S1 with seed 42 and the frozen real split"
        )
    cfg_path = REPO_ROOT / (
        "configs/segmentation/s0.yaml"
        if experiment == "SEG-S0"
        else "configs/segmentation/s1_finetune.yaml"
    )
    cfg = _load_yaml_config(cfg_path)
    contract = {
        "architecture": "unetplusplus",
        "encoder": "efficientnet-b0",
        "in_channels": 3,
        "num_classes": 20,
        "label_order": list(LABELS),
        "output": "logits",
        "activation_for_inference": "sigmoid",
        "threshold": 0.5,
        "input_size": [512, 512],
        "preprocessing": cfg["preprocessing"],
        "multi_label": True,
        "softmax_used": False,
        "weights_file": "model.safetensors",
    }
    for key, expected in contract.items():
        if spec.get(key) != expected:
            raise ValueError(f"Incompatible release config: {key}")
    weights_path = folder / "model.safetensors"
    expected_sha = meta["release_checkpoint"]["safetensors_sha256"]
    digest = verify_sha256(weights_path, expected_sha)
    run_id = str(meta.get("run_id") or experiment)
    return experiment, run_id, cfg_path, digest


def verify_detection_release_dir(folder: Path) -> tuple[str, str, Path, str]:
    """Validate a local/HF FRAC-03 detector release directory."""
    spec = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    if (
        spec.get("experiment") != "DET"
        or spec.get("seed") != 42
        or spec.get("class_names") != ["rib_fracture"]
    ):
        raise ValueError("Incompatible detector release config metadata")
    model_cfg = spec.get("model", {})
    if (
        model_cfg.get("architecture") != "fasterrcnn_resnet50_fpn_v2"
        or model_cfg.get("input_size") != 2048
    ):
        raise ValueError("Incompatible detector architecture or input_size")

    run_id = str(meta.get("training", {}).get("run_id") or "")
    repo_id = str(meta.get("repo_id") or "")
    if "f1" in run_id.lower() or "f1" in repo_id.lower():
        model_id = "F1-PROJECTED"
    elif "f0" in run_id.lower() or "f0" in repo_id.lower():
        model_id = "F0"
    else:
        raise ValueError(
            f"Cannot identify detector model_id from release metadata ({folder})"
        )

    weights_path = folder / "model.safetensors"
    expected_sha = meta.get("safetensors_sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise ValueError("Missing safetensors_sha256 in detector experiment.json")
    digest = verify_sha256(weights_path, expected_sha)

    sums_path = folder / "SHA256SUMS"
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if (
                len(parts) == 2
                and parts[1] == "model.safetensors"
                and parts[0].lower() != digest.lower()
            ):
                raise ValueError("SHA256SUMS mismatch for model.safetensors")

    cfg_path = REPO_ROOT / "configs/detection/frac03.yaml"
    return model_id, run_id or model_id, cfg_path, digest


def _expected_registry_sha256(entry: Mapping[str, Any], weight_path: Path) -> str:
    suffix = weight_path.suffix.lower()
    key = "safetensors_sha256" if suffix == ".safetensors" else "checkpoint_sha256"
    digest = entry.get(key)
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError(
            f"No pinned {key} for {suffix or 'checkpoint'} weight {weight_path!r}"
        )
    return digest.strip()


def _download_hf_file(
    *,
    repo_id: str,
    revision: str,
    filename: str,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required to download pinned models from Hugging Face."
        ) from exc

    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in {401, 403}:
            raise PermissionError(
                f"Authentication required for private Hugging Face repo '{repo_id}'. "
                "Set HF_TOKEN or run `hf auth login` with an authorized team token."
            ) from exc
        raise RuntimeError(
            f"Failed to fetch '{filename}' from '{repo_id}@{revision}': {exc}"
        ) from exc
    return Path(downloaded)


def resolve_model_artifact(
    task: ModelTask,
    model_id: str | None = None,
    *,
    local_path: str | Path | None = None,
    frac04_config: Mapping[str, Any] | None = None,
    frac04_config_path: str | Path = DEFAULT_FRAC04_CONFIG,
    cache_dir: str | Path | None = None,
    hf_token: str | None = None,
    local_files_only: bool = False,
    verify_registry_sha: bool = True,
) -> ModelArtifact:
    """Resolve and verify a segmentation or detection artifact (local or HF Hub)."""
    cfg = (
        dict(frac04_config)
        if frac04_config is not None
        else _load_yaml_config(frac04_config_path)
    )
    section = cfg["models"][task]

    if local_path is not None:
        path = Path(local_path)
        if path.suffix.lower() == ".onnx":
            raise ValueError(
                "Legacy ONNX detector format is no longer supported. "
                "Provide a verified FRAC-03 F0/F1-PROJECTED checkpoint or release directory."
            )
        if path.is_dir():
            if task == "segmentation":
                detected_id, run_id, cfg_path, digest = verify_segmentation_release_dir(
                    path
                )
            else:
                detected_id, run_id, cfg_path, digest = verify_detection_release_dir(
                    path
                )
            if model_id is not None:
                expected_id = normalize_model_id(task, model_id)
                if detected_id != expected_id:
                    raise ValueError(
                        f"Release directory at {path} is {detected_id}, expected {expected_id}"
                    )
            entry = section.get(detected_id, {})
            weights_path = path / "model.safetensors"
            if verify_registry_sha and entry.get("safetensors_sha256"):
                # Allow locally repackaged releases (e.g. SEG-S0 via prepare_hf_release.py)
                # only when verify_registry_sha=False or no registry safetensors_sha256 is pinned.
                verify_sha256(weights_path, entry["safetensors_sha256"])
            return ModelArtifact(
                model_id=detected_id,
                task=task,
                run_id=run_id,
                repo_id=entry.get("hf_repo"),
                revision=entry.get("hf_revision"),
                filename=weights_path.name,
                checkpoint_path=weights_path,
                config_path=cfg_path,
                sha256=digest,
                source="local",
            )

        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        canonical = normalize_model_id(
            task, model_id if model_id is not None else section["default"]
        )
        entry = section[canonical]
        expected_sha = (
            _expected_registry_sha256(entry, path) if verify_registry_sha else None
        )
        digest = verify_sha256(path, expected_sha)
        return ModelArtifact(
            model_id=canonical,
            task=task,
            run_id=str(entry.get("run_id") or canonical),
            repo_id=entry.get("hf_repo"),
            revision=entry.get("hf_revision"),
            filename=path.name,
            checkpoint_path=path,
            config_path=resolve_repo_path(entry["config_path"]),
            sha256=digest,
            source="local",
        )

    # Hugging Face pinned download path.
    canonical = normalize_model_id(
        task, model_id if model_id is not None else section["default"]
    )
    entry = section[canonical]
    repo_id = entry.get("hf_repo")
    revision = entry.get("hf_revision")
    filename = entry.get("hf_filename")
    if not (repo_id and revision and filename):
        raise ValueError(
            f"Model {canonical!r} does not have pinned Hugging Face repo/revision/filename"
        )
    weights_path = _download_hf_file(
        repo_id=repo_id,
        revision=revision,
        filename=filename,
        cache_dir=cache_dir,
        token=hf_token,
        local_files_only=local_files_only,
    )
    expected_sha = (
        _expected_registry_sha256(entry, weights_path) if verify_registry_sha else None
    )
    digest = verify_sha256(weights_path, expected_sha)

    # For packaged safetensors releases on HF, also fetch and verify metadata files
    # so config/label/preprocessing contracts are checked against the pinned revision.
    if filename == "model.safetensors":
        cfg_file = _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="config.json",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="experiment.json",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        snapshot_dir = cfg_file.parent
        if (
            (snapshot_dir / "model.safetensors").is_file()
            and (snapshot_dir / "config.json").is_file()
            and (snapshot_dir / "experiment.json").is_file()
        ):
            if task == "segmentation":
                verify_segmentation_release_dir(snapshot_dir)
            else:
                verify_detection_release_dir(snapshot_dir)

    return ModelArtifact(
        model_id=canonical,
        task=task,
        run_id=str(entry.get("run_id") or canonical),
        repo_id=repo_id,
        revision=revision,
        filename=filename,
        checkpoint_path=weights_path,
        config_path=resolve_repo_path(entry["config_path"]),
        sha256=digest,
        source="huggingface",
    )
