"""Audit Hugging Face repositories, validate local model cards, and open sync PRs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAC04_CONFIG = REPO_ROOT / "configs/association/frac04.yaml"
MODEL_CARDS_DIR = REPO_ROOT / "docs/model_cards"


@dataclass(frozen=True)
class ModelCardSpec:
    model_id: str
    task: str
    repo_id: str
    card_path: Path
    required_tokens: tuple[str, ...]
    forbidden_tokens: tuple[str, ...]


def _load_specs() -> list[ModelCardSpec]:
    cfg = yaml.safe_load(FRAC04_CONFIG.read_text(encoding="utf-8"))
    seg = cfg["models"]["segmentation"]
    det = cfg["models"]["detection"]
    return [
        ModelCardSpec(
            model_id="SEG-S1",
            task="segmentation",
            repo_id=seg["SEG-S1"]["hf_repo"],
            card_path=MODEL_CARDS_DIR / "rib-seg-drr-ft.md",
            required_tokens=(
                "0.6797",
                "0.5512",
                "0.6071",
                "+0.1926",
                "[+0.1650, +0.2186]",
                seg["SEG-S1"]["hf_revision"],
                seg["SEG-S1"]["safetensors_sha256"],
                "Private",
            ),
            forbidden_tokens=(
                "PROVISIONAL",
                "PR #16",
                "unmerged pull request",
                "REPLACE_WITH_",
            ),
        ),
        ModelCardSpec(
            model_id="SEG-S0",
            task="segmentation",
            repo_id=seg["SEG-S0"]["hf_repo"],
            card_path=MODEL_CARDS_DIR / "rib-seg-no-drr.md",
            required_tokens=(
                "0.4871",
                "0.4878",
                "0.1776",
                "5.995 GPU-h",
                seg["SEG-S0"]["hf_revision"],
                seg["SEG-S0"]["checkpoint_sha256"],
                "license: other",
                "NEVER initialize `SEG-S1`",
            ),
            forbidden_tokens=("license: apache-2.0", "REPLACE_WITH_"),
        ),
        ModelCardSpec(
            model_id="F0",
            task="detection",
            repo_id=det["F0"]["hf_repo"],
            card_path=MODEL_CARDS_DIR / "rib-frac-det-f0.md",
            required_tokens=(
                "0.08075",
                "0.02574",
                "0.00092",
                "0.00000",
                "0.40163",
                det["F0"]["hf_revision"],
                det["F0"]["safetensors_sha256"],
                "Job `482608`",
            ),
            forbidden_tokens=("yet to be evaluated", "REPLACE_WITH_"),
        ),
        ModelCardSpec(
            model_id="F1-PROJECTED",
            task="detection",
            repo_id=det["F1-PROJECTED"]["hf_repo"],
            card_path=MODEL_CARDS_DIR / "rib-frac-det-f1-projected.md",
            required_tokens=(
                "0.06211",
                "0.05387",
                "0.01477",
                "0.04969",
                "0.20162",
                "604802",
                det["F1-PROJECTED"]["hf_revision"],
                det["F1-PROJECTED"]["safetensors_sha256"],
                "Job `482608`",
            ),
            forbidden_tokens=("yet to be evaluated", "REPLACE_WITH_"),
        ),
    ]


def validate_local_cards() -> dict[str, Any]:
    errors: list[str] = []
    checked: list[dict[str, Any]] = []
    for spec in _load_specs():
        if not spec.card_path.is_file():
            errors.append(f"Missing model card: {spec.card_path}")
            continue
        text = spec.card_path.read_text(encoding="utf-8")
        missing = [t for t in spec.required_tokens if t not in text]
        present_forbidden = [t for t in spec.forbidden_tokens if t in text]
        if missing:
            errors.append(f"{spec.model_id}: missing required tokens {missing}")
        if present_forbidden:
            errors.append(
                f"{spec.model_id}: forbidden stale tokens {present_forbidden}"
            )
        checked.append(
            {
                "model_id": spec.model_id,
                "repo_id": spec.repo_id,
                "path": str(spec.card_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "ok": not missing and not present_forbidden,
                "missing": missing,
                "forbidden": present_forbidden,
            }
        )
    return {"ok": not errors, "cards": checked, "errors": errors}


def audit_remote_repos() -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    cfg = yaml.safe_load(FRAC04_CONFIG.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for spec in _load_specs():
        section = cfg["models"][spec.task][spec.model_id]
        pinned_rev = section["hf_revision"]
        info = api.model_info(spec.repo_id, revision="main")
        tags = [t.name for t in api.list_repo_refs(spec.repo_id).tags]
        open_prs = [
            {
                "num": d.num,
                "title": d.title,
                "url": f"https://huggingface.co/{spec.repo_id}/discussions/{d.num}",
            }
            for d in api.get_repo_discussions(
                spec.repo_id, discussion_type="pull_request", discussion_status="open"
            )
        ]
        results.append(
            {
                "model_id": spec.model_id,
                "repo_id": spec.repo_id,
                "private": bool(info.private),
                "main_sha": info.sha,
                "pinned_sha": pinned_rev,
                "pinned_matches_main": info.sha == pinned_rev,
                "files": sorted(s.rfilename for s in (info.siblings or [])),
                "tags": tags,
                "card_data": dict(info.card_data.to_dict()) if info.card_data else {},
                "open_prs": open_prs,
            }
        )
    return {"repos": results}


def sync_cards(*, create_pr: bool) -> dict[str, Any]:
    from huggingface_hub import HfApi

    validation = validate_local_cards()
    if not validation["ok"]:
        raise RuntimeError(
            f"Local model card validation failed: {validation['errors']}"
        )

    api = HfApi()
    actions: list[dict[str, Any]] = []
    for spec in _load_specs():
        title = f"docs(model-card): sync {spec.model_id} official v1.0.0 metrics and governance"
        if create_pr:
            existing = [
                d
                for d in api.get_repo_discussions(
                    spec.repo_id,
                    discussion_type="pull_request",
                    discussion_status="open",
                )
                if title in (d.title or "")
            ]
            if existing:
                actions.append(
                    {
                        "model_id": spec.model_id,
                        "repo_id": spec.repo_id,
                        "action": "existing_pr",
                        "pr_url": f"https://huggingface.co/{spec.repo_id}/discussions/{existing[0].num}",
                        "pr_num": existing[0].num,
                    }
                )
                continue

        commit_info = api.upload_file(
            path_or_fileobj=str(spec.card_path),
            path_in_repo="README.md",
            repo_id=spec.repo_id,
            repo_type="model",
            commit_message=title,
            commit_description=(
                "Sync Hugging Face Model Card with locked Protocol v1.1 / FRAC-04 Job 482608 "
                "results, pinned SHA-256 checksums, unified RibMap-X v1.0.0 usage, and data "
                "distribution governance notes. Does not modify model weights or visibility."
            ),
            create_pr=create_pr,
        )
        actions.append(
            {
                "model_id": spec.model_id,
                "repo_id": spec.repo_id,
                "action": "created_pr" if create_pr else "pushed_main",
                "commit_url": str(commit_info),
                "pr_url": getattr(commit_info, "pr_url", None),
                "pr_num": getattr(commit_info, "pr_num", None),
            }
        )
    return {"actions": actions}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate-local", action="store_true")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--create-pr", action="store_true")
    group.add_argument("--push", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.validate_local:
        payload = validate_local_cards()
        rc = 0 if payload["ok"] else 1
    elif args.audit:
        payload = audit_remote_repos()
        rc = 0
    elif args.create_pr:
        payload = sync_cards(create_pr=True)
        rc = 0
    else:
        payload = sync_cards(create_pr=False)
        rc = 0

    encoded = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
