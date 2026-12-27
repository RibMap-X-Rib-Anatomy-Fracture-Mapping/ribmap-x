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
import os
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
_DET_MODEL_CONTRACT_KEYS: tuple[str, ...] = (
    "architecture",
    "weights",
    "weights_sha256",
    "input_size",
    "anchor_sizes",
    "aspect_ratios",
    "trainable_resnet_stages",
    "batch_norm",
    "rpn_pre_nms",
    "rpn_post_nms",
    "rpn_nms",
    "box_nms",
    "max_detections",
    "score_floor",
)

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
    registry_verified: bool = False

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.model_id,
            "run": self.run_id or self.model_id,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "filename": self.filename,
            "sha256": self.sha256,
            "source": self.source,
            "verification": "registry" if self.registry_verified else "local_metadata",
        }


def runtime_home() -> Path:
    """Resolve at call time, also when launching a wheel outside the source tree."""
    return Path(os.environ.get("RIBMAPX_HOME") or REPO_ROOT).absolute()


def resolve_repo_path(path: str | Path) -> Path:
    """Prefer the selected deployment over the caller's working directory."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    env_home = os.environ.get("RIBMAPX_HOME")
    if env_home:
        home_candidate = Path(env_home) / candidate
        if home_candidate.exists():
            return home_candidate
    if candidate.exists():
        return candidate
    repo_candidate = REPO_ROOT / candidate
    return repo_candidate if repo_candidate.exists() else candidate


def _resolve_default_config_path(
    path: str | Path, default_path: Path, rel_path: str
) -> Path:
    if Path(path) == default_path and os.environ.get("RIBMAPX_HOME"):
        return runtime_home() / rel_path
    target = resolve_repo_path(path)
    if not target.exists() and Path(path) == default_path:
        fallback = resolve_repo_path(rel_path)
        if fallback.exists():
            return fallback
    return target


def load_yaml_or_json(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping file resolved relative to CWD or repo root."""
    target = (
        _resolve_default_config_path(
            path, DEFAULT_FRAC04_CONFIG, "configs/association/frac04.yaml"
        )
        if Path(path) == DEFAULT_FRAC04_CONFIG
        else _resolve_default_config_path(
            path,
            DEFAULT_LOCKED_VAL_CONFIG,
            "configs/association/xraydar_val_locked_v1.json",
        )
    )
    text = target.read_text(encoding="utf-8")
    data = (
        json.loads(text) if target.suffix.lower() == ".json" else yaml.safe_load(text)
    )
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping config in {target}")
    return data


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


def expected_weight_sha256(
    entry: Mapping[str, Any], checkpoint_path: str | Path
) -> str:
    """Select the pinned SHA-256 matching the checkpoint format (fail closed)."""
    suffix = Path(checkpoint_path).suffix.lower()
    key = "safetensors_sha256" if suffix == ".safetensors" else "checkpoint_sha256"
    digest = entry.get(key)
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError(
            f"No pinned {key} for {suffix or 'checkpoint'} weight {checkpoint_path!r}"
        )
    return digest.strip()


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
    """Resolve ``auto``/``cpu``/``cuda[:N]`` into a validated ``torch.device``."""
    if isinstance(device, torch.device):
        target = device
    else:
        raw = str(device).strip().lower()
        if raw == "auto":
            target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target = torch.device(raw)
    if target.type not in {"cpu", "cuda"}:
        raise ValueError(
            f"Unsupported device type {target.type!r}. Supported: 'cpu', 'cuda'."
        )
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested, but torch.cuda.is_available() is False."
            )
        if target.index is not None:
            count = torch.cuda.device_count()
            if not (0 <= target.index < count):
                raise RuntimeError(
                    f"CUDA device index {target.index} out of range (available: {count})."
                )
    return target


def load_locked_val_config(
    path: str | Path = DEFAULT_LOCKED_VAL_CONFIG,
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    """Load the immutable validation-locked FRAC-04 snapshot."""
    target = _resolve_default_config_path(
        path,
        DEFAULT_LOCKED_VAL_CONFIG,
        "configs/association/xraydar_val_locked_v1.json",
    )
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


def verify_segmentation_release_files(
    weights_path: Path, config_path: Path, experiment_path: Path
) -> tuple[str, str, Path, str]:
    """Validate segmentation safetensors weights + config.json + experiment.json."""
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    meta = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment = meta.get("experiment_id")
    if (
        experiment not in {"SEG-S0", "SEG-S1"}
        or meta.get("seed") != 42
        or meta.get("real_split_sha256") != REAL_SPLIT_SHA256
    ):
        raise ValueError(
            "Expected SEG-S0 or fine-tuned SEG-S1 with seed 42 and the frozen real split"
        )
    cfg_path = resolve_repo_path(
        "configs/segmentation/s0.yaml"
        if experiment == "SEG-S0"
        else "configs/segmentation/s1_finetune.yaml"
    )
    cfg = load_yaml_or_json(cfg_path)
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
    expected_sha = meta["release_checkpoint"]["safetensors_sha256"]
    digest = verify_sha256(weights_path, expected_sha)
    run_id = str(meta.get("run_id") or experiment)
    return experiment, run_id, cfg_path, digest


def verify_segmentation_release_dir(folder: Path) -> tuple[str, str, Path, str]:
    """Validate a local/HF segmentation release directory (safetensors + metadata)."""
    return verify_segmentation_release_files(
        folder / "model.safetensors",
        folder / "config.json",
        folder / "experiment.json",
    )


def verify_seg_s0_metadata_files(
    resolved_config_path: Path, run_metadata_path: Path, weights_digest: str
) -> str:
    """Validate SEG-S0 HF metadata (resolved_config.yaml + run_metadata.json)."""
    resolved = load_yaml_or_json(resolved_config_path)
    meta = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(meta, dict)
        or meta.get("experiment_id") != "SEG-S0"
        or meta.get("seed") != 42
        or meta.get("split_sha256") != REAL_SPLIT_SHA256
    ):
        raise ValueError("Incompatible SEG-S0 run_metadata.json provenance")
    ckpts = meta.get("checkpoint_sha256")
    best_sha = ckpts.get("best.pt") if isinstance(ckpts, dict) else None
    if not isinstance(best_sha, str) or best_sha.lower() != weights_digest.lower():
        raise ValueError("SEG-S0 run_metadata.json best.pt SHA-256 mismatch")
    data_cfg = resolved.get("data")
    model_cfg = resolved.get("model")
    pre_cfg = resolved.get("preprocessing")
    if (
        not isinstance(data_cfg, dict)
        or not isinstance(model_cfg, dict)
        or not isinstance(pre_cfg, dict)
        or tuple(data_cfg.get("label_order", ())) != LABELS
        or model_cfg.get("threshold") != 0.5
        or pre_cfg.get("input_size") != [512, 512]
    ):
        raise ValueError("Incompatible SEG-S0 resolved_config.yaml contract")
    return str(meta.get("run_id") or "SEG-S0-42-001")


def _verify_sha256sums(
    sums_path: Path,
    files: Mapping[str, Path],
    *,
    required_entries: tuple[str, ...] = (
        "model.safetensors",
        "config.json",
        "experiment.json",
    ),
) -> None:
    parsed: dict[str, str] = {}
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS entry: {raw_line!r}")
        parsed[parts[1]] = parts[0].lower()
    for name in required_entries:
        if name not in parsed:
            raise ValueError(f"SHA256SUMS missing required entry: {name}")
    for name, path in files.items():
        if name in parsed:
            verify_sha256(path, parsed[name])


def verify_detection_release_files(
    weights_path: Path,
    config_path: Path,
    experiment_path: Path,
    *,
    sha256sums_path: Path | None = None,
    frac04_config: Mapping[str, Any] | None = None,
) -> tuple[str, str, Path, str]:
    """Validate FRAC-03 detector safetensors + full config contract + SHA256SUMS."""
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    meta = json.loads(experiment_path.read_text(encoding="utf-8"))
    cfg_path = resolve_repo_path("configs/detection/frac03.yaml")
    locked_det_cfg = load_yaml_or_json(cfg_path)

    if (
        spec.get("experiment") != locked_det_cfg["experiment"]
        or spec.get("seed") != locked_det_cfg["seed"]
        or spec.get("class_names") != locked_det_cfg["class_names"]
    ):
        raise ValueError("Incompatible detector release config metadata")

    model_cfg = spec.get("model", {})
    expected_model_cfg = locked_det_cfg["model"]
    for key in _DET_MODEL_CONTRACT_KEYS:
        if model_cfg.get(key) != expected_model_cfg[key]:
            raise ValueError(f"Incompatible detector release config: model.{key}")

    run_id = str(meta.get("training", {}).get("run_id") or "")
    repo_id = str(meta.get("repo_id") or "")
    if "f1" in run_id.lower() or "f1" in repo_id.lower():
        model_id = "F1-PROJECTED"
    elif "f0" in run_id.lower() or "f0" in repo_id.lower():
        model_id = "F0"
    else:
        raise ValueError(
            f"Cannot identify detector model_id from release metadata ({experiment_path})"
        )

    expected_sha = meta.get("safetensors_sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise ValueError("Missing safetensors_sha256 in detector experiment.json")
    digest = verify_sha256(weights_path, expected_sha)

    registry_cfg = (
        dict(frac04_config)
        if frac04_config is not None
        else load_yaml_or_json(DEFAULT_FRAC04_CONFIG)
    )
    det_entry = registry_cfg["models"]["detection"].get(model_id, {})
    pinned_source_sha = det_entry.get("checkpoint_sha256")
    source_sha = meta.get("source_checkpoint_sha256")
    if pinned_source_sha and (
        not isinstance(source_sha, str)
        or source_sha.lower() != str(pinned_source_sha).lower()
    ):
        raise ValueError(
            f"Detector source_checkpoint_sha256 mismatch for {model_id}: "
            f"got {source_sha!r}, expected {pinned_source_sha!r}"
        )

    if sha256sums_path is not None:
        _verify_sha256sums(
            sha256sums_path,
            {
                "model.safetensors": weights_path,
                "config.json": config_path,
                "experiment.json": experiment_path,
            },
        )

    return model_id, run_id or model_id, cfg_path, digest


def verify_detection_release_dir(
    folder: Path, *, frac04_config: Mapping[str, Any] | None = None
) -> tuple[str, str, Path, str]:
    """Validate a local/HF FRAC-03 detector release directory."""
    sums_path = folder / "SHA256SUMS"
    return verify_detection_release_files(
        folder / "model.safetensors",
        folder / "config.json",
        folder / "experiment.json",
        sha256sums_path=sums_path if sums_path.is_file() else None,
        frac04_config=frac04_config,
    )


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
    """Resolve and verify a segmentation or detection artifact (local or HF Hub).

    Fail-closed rules:
    - Hugging Face fetches ALWAYS enforce pinned registry SHA-256 and metadata
      verification regardless of ``verify_registry_sha``.
    - Standalone local checkpoint files (``.pt``/``.safetensors``) ALWAYS require
      an explicit ``model_id`` and ALWAYS enforce pinned registry SHA-256.
    - Local release directories always verify their internal ``config.json`` +
      ``experiment.json`` + ``model.safetensors`` digest; setting
      ``verify_registry_sha=False`` only allows locally repackaged directories
      (e.g. ``outputs/hf_release/rib-seg-no-drr``) and strips HF ``repo_id``/
      ``revision`` attribution whenever the digest differs from the pinned Hub
      artifact.
    """
    cfg = (
        dict(frac04_config)
        if frac04_config is not None
        else load_yaml_or_json(
            _resolve_default_config_path(
                frac04_config_path,
                DEFAULT_FRAC04_CONFIG,
                "configs/association/frac04.yaml",
            )
        )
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
                    path, frac04_config=cfg
                )
            if model_id is not None:
                expected_id = normalize_model_id(task, model_id)
                if detected_id != expected_id:
                    raise ValueError(
                        f"Release directory at {path} is {detected_id}, expected {expected_id}"
                    )
            entry = section.get(detected_id, {})
            weights_path = path / "model.safetensors"
            pinned_st_sha = entry.get("safetensors_sha256")
            if verify_registry_sha:
                verify_sha256(weights_path, expected_weight_sha256(entry, weights_path))
            matches_pinned = bool(
                pinned_st_sha and digest.lower() == str(pinned_st_sha).lower()
            )
            hub_file = matches_pinned and entry.get("hf_filename") == weights_path.name
            return ModelArtifact(
                model_id=detected_id,
                task=task,
                run_id=run_id,
                repo_id=entry.get("hf_repo") if hub_file else None,
                revision=entry.get("hf_revision") if hub_file else None,
                filename=weights_path.name,
                checkpoint_path=weights_path,
                config_path=cfg_path,
                sha256=digest,
                source="local",
                registry_verified=matches_pinned,
            )

        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        if model_id is None:
            raise ValueError(
                f"Specify {task} model_id explicitly when loading standalone checkpoint {path.name!r}."
            )
        canonical = normalize_model_id(task, model_id)
        entry = section[canonical]
        expected_sha = expected_weight_sha256(entry, path)
        digest = verify_sha256(path, expected_sha)
        hub_file = path.name == entry.get("hf_filename")
        return ModelArtifact(
            model_id=canonical,
            task=task,
            run_id=str(entry.get("run_id") or canonical),
            repo_id=entry.get("hf_repo") if hub_file else None,
            revision=entry.get("hf_revision") if hub_file else None,
            filename=path.name,
            checkpoint_path=path,
            config_path=resolve_repo_path(entry["config_path"]),
            sha256=digest,
            source="local",
            registry_verified=True,
        )

    # Hugging Face pinned download path (always fail-closed).
    default_key = section.get("app_default") or section["default"]
    canonical = normalize_model_id(
        task, model_id if model_id is not None else default_key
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
    expected_sha = expected_weight_sha256(entry, weights_path)
    digest = verify_sha256(weights_path, expected_sha)

    run_id = str(entry.get("run_id") or canonical)
    if filename == "model.safetensors":
        cfg_file = _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="config.json",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        exp_file = _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="experiment.json",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        if task == "segmentation":
            detected_id, run_id, _, _ = verify_segmentation_release_files(
                weights_path, cfg_file, exp_file
            )
        else:
            sums_file = _download_hf_file(
                repo_id=repo_id,
                revision=revision,
                filename="SHA256SUMS",
                cache_dir=cache_dir,
                token=hf_token,
                local_files_only=local_files_only,
            )
            detected_id, run_id, _, _ = verify_detection_release_files(
                weights_path,
                cfg_file,
                exp_file,
                sha256sums_path=sums_file,
                frac04_config=cfg,
            )
        if detected_id != canonical:
            raise ValueError(
                f"Hugging Face repo {repo_id}@{revision} metadata resolved to "
                f"{detected_id}, expected {canonical}"
            )
    elif task == "segmentation" and canonical == "SEG-S0":
        resolved_cfg_file = _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="resolved_config.yaml",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        run_meta_file = _download_hf_file(
            repo_id=repo_id,
            revision=revision,
            filename="run_metadata.json",
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
        )
        run_id = verify_seg_s0_metadata_files(resolved_cfg_file, run_meta_file, digest)

    return ModelArtifact(
        model_id=canonical,
        task=task,
        run_id=run_id,
        repo_id=repo_id,
        revision=revision,
        filename=filename,
        checkpoint_path=weights_path,
        config_path=resolve_repo_path(entry["config_path"]),
        sha256=digest,
        source="huggingface",
        registry_verified=True,
    )
