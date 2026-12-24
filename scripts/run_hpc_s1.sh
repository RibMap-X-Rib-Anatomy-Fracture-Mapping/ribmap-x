#!/bin/bash
# ==============================================================================
# Slurm Job Script: RibMap-X SEG-S1 Two-Stage Training on UIT-HPC
# Protocol v1.1 (seed 42):
#   Stage A (pretrain): ImageNet EfficientNet-B0 -> U-Net++ on PA DRR
#                       (516 train / 130 val, max 60 epochs, lr=3e-4, patience=12)
#   Stage B (finetune): Load Stage A best.pt model weights ONLY (fresh AdamW)
#                       -> VinDr-RibCXR (156 train / 40 val, max 100 ep, lr=1e-4, patience=20)
#
# Usage on UIT-HPC:
#   1) Full 2-stage run in one job (default):
#        sbatch scripts/run_hpc_s1.sh
#   2) Resume same run directory after crash / OOM / walltime:
#        RESUME=1 sbatch scripts/run_hpc_s1.sh
#   3) Split into 2 separate jobs:
#        STAGE=pretrain sbatch scripts/run_hpc_s1.sh
#        STAGE=finetune RESUME=1 sbatch scripts/run_hpc_s1.sh
#   4) Use `small` partition instead of `normal`:
#        sbatch --partition=small --gres=gpu:1g.18gb:1 scripts/run_hpc_s1.sh
#
# Environment overrides:
#   RUN_ID, RUN_DIR, STAGE (all|pretrain|finetune), RESUME (0|1), END_EPOCH,
#   RUN_SMOKE (0|1), CONDA_ENV, DRR_ROOT, DRR_ARCHIVE, DRR_MANIFEST,
#   VINDR_IMAGES, VINDR_ANNOTATIONS, REAL_MANIFEST, VINDR_GROUPS
# ==============================================================================

#SBATCH --job-name=ribmapx_s1
#SBATCH --output=logs/s1_%j.out
#SBATCH --error=logs/s1_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -Eeuo pipefail

CURRENT_STEP="init"
on_err() {
    local rc="$1"
    local line="$2"
    local cmd="$3"
    local msg="[FATAL] Step=${CURRENT_STEP} line=${line} exit_code=${rc} cmd=${cmd}"
    echo "${msg}"
    echo "${msg}" >&2
}
trap 'on_err $? $LINENO "$BASH_COMMAND"' ERR

# ------------------------------------------------------------------------------
# 1. Slurm-Spool-Safe Project Root Resolution
# ------------------------------------------------------------------------------
PROJECT_DIR=""

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    if [ -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ]; then
        PROJECT_DIR="${SLURM_SUBMIT_DIR}"
    elif [ -f "${SLURM_SUBMIT_DIR}/ribmap-x/pyproject.toml" ]; then
        PROJECT_DIR="${SLURM_SUBMIT_DIR}/ribmap-x"
    elif [ -f "${SLURM_SUBMIT_DIR}/../pyproject.toml" ]; then
        PROJECT_DIR="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
    fi
fi

if [ -z "${PROJECT_DIR}" ]; then
    if [ -f "pyproject.toml" ]; then
        PROJECT_DIR="$(pwd)"
    elif [ -f "ribmap-x/pyproject.toml" ]; then
        PROJECT_DIR="$(pwd)/ribmap-x"
    fi
fi

if [ -z "${PROJECT_DIR}" ]; then
    SCRIPT_PATH="${BASH_SOURCE[0]}"
    if [[ "${SCRIPT_PATH}" != *"/spool/"* ]]; then
        CANDIDATE="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
        if [ -f "${CANDIDATE}/pyproject.toml" ]; then
            PROJECT_DIR="${CANDIDATE}"
        fi
    fi
fi

if [ -z "${PROJECT_DIR}" ]; then
    for candidate in \
        "/datastore/${USER}/vixray/ribmap-x" \
        "/datastore/${USER}/ribmap-x" \
        "/datastore"/*/vixray/ribmap-x \
        "${HOME}/vixray/ribmap-x"; do
        if [ -f "${candidate}/pyproject.toml" ]; then
            PROJECT_DIR="${candidate}"
            break
        fi
    done
fi

if [ -z "${PROJECT_DIR}" ] || [ ! -f "${PROJECT_DIR}/pyproject.toml" ]; then
    echo "ERROR: Unable to locate RibMap-X project root containing pyproject.toml." >&2
    exit 1
fi

PARENT_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/experiments/runs" "${PROJECT_DIR}/models/checkpoints"
sed -i 's/\r$//' "${PROJECT_DIR}"/scripts/*.sh 2>/dev/null || true

# Redirect caches off /home (10 GB hard quota on UIT-HPC)
export TORCH_HOME="${TORCH_HOME:-${PARENT_DIR}/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PARENT_DIR}/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${PARENT_DIR}/.cache/pip}"
mkdir -p "${TORCH_HOME}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export RIBMAPX_FORCE_IPV4="${RIBMAPX_FORCE_IPV4:-1}"

# ------------------------------------------------------------------------------
# 2. Run Configuration & Safety Guards
# ------------------------------------------------------------------------------
RUN_ID="${RUN_ID:-SEG-S1-42-001}"
RUN_DIR="${RUN_DIR:-${PROJECT_DIR}/experiments/runs/${RUN_ID}}"
STAGE="${STAGE:-all}"
RESUME="${RESUME:-0}"
END_EPOCH="${END_EPOCH:-}"
if [ "${RESUME}" = "1" ]; then
    RUN_SMOKE="${RUN_SMOKE:-0}"
else
    RUN_SMOKE="${RUN_SMOKE:-1}"
fi

case "${STAGE}" in
    all|pretrain|finetune) ;;
    *)
        echo "ERROR: STAGE must be 'all', 'pretrain', or 'finetune' (got '${STAGE}')." >&2
        exit 1
        ;;
esac

RESOLVED_RUN_DIR="$(realpath -m "${RUN_DIR}" 2>/dev/null || echo "${RUN_DIR}")"
if [[ "${RUN_DIR}" == /home/* || "${RESOLVED_RUN_DIR}" == /home/* ]]; then
    echo "ERROR: Refusing to store SEG-S1 runs under /home (${RUN_DIR}). Set RUN_DIR under /datastore/." >&2
    exit 1
fi

RUN_PARENT="$(dirname "${RUN_DIR}")"
mkdir -p "${RUN_PARENT}"
FREE_MB="$(df -Pm "${RUN_PARENT}" | awk 'NR==2 {print $4}' || true)"
if [[ "${FREE_MB}" =~ ^[0-9]+$ ]] && (( FREE_MB < 2048 )); then
    echo "ERROR: Insufficient free disk space at ${RUN_PARENT}: ${FREE_MB} MB (< 2048 MB required)." >&2
    exit 1
fi

# ------------------------------------------------------------------------------
# 3. Environment Activation & Dependency Verification
# ------------------------------------------------------------------------------
CURRENT_STEP="env_setup"
CONDA_ENV_NAME="${CONDA_ENV:-ribmapx}"
ENV_ACTIVATED=0

set +e
if python3 -c "import torch, segmentation_models_pytorch, cv2, pydicom, yaml, PIL, scipy" &> /dev/null; then
    ENV_ACTIVATED=1
fi

if [ "${ENV_ACTIVATED}" -eq 0 ] && command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook 2>/dev/null)" || true
    if conda info --envs 2>/dev/null | grep -E "(^|[ /])${CONDA_ENV_NAME}[ /]" &> /dev/null; then
        conda activate "${CONDA_ENV_NAME}"
        ENV_ACTIVATED=1
    elif [ -d "${PARENT_DIR}/envs/ribmapx" ]; then
        conda activate "${PARENT_DIR}/envs/ribmapx"
        ENV_ACTIVATED=1
    fi
fi

if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    for conda_sh in \
        "${HOME}/miniconda3/etc/profile.d/conda.sh" \
        "${HOME}/anaconda3/etc/profile.d/conda.sh" \
        "/opt/conda/etc/profile.d/conda.sh" \
        "/datastore/${USER}/miniconda3/etc/profile.d/conda.sh" \
        "/datastore/${USER}/vixray/miniconda3/etc/profile.d/conda.sh"; do
        if [ -f "${conda_sh}" ]; then
            # shellcheck disable=SC1090
            source "${conda_sh}"
            if conda info --envs 2>/dev/null | grep -E "(^|[ /])${CONDA_ENV_NAME}[ /]" &> /dev/null; then
                conda activate "${CONDA_ENV_NAME}"
                ENV_ACTIVATED=1
                break
            elif [ -d "${PARENT_DIR}/envs/ribmapx" ]; then
                conda activate "${PARENT_DIR}/envs/ribmapx"
                ENV_ACTIVATED=1
                break
            fi
        fi
    done
fi

if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    for env_path in \
        "${PARENT_DIR}/envs/ribmapx/bin/activate" \
        "${PROJECT_DIR}/.venv/bin/activate" \
        "${PARENT_DIR}/.venv/bin/activate"; do
        if [ -f "${env_path}" ]; then
            # shellcheck disable=SC1090
            source "${env_path}"
            ENV_ACTIVATED=1
            break
        fi
    done
fi
set -e

if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    echo "ERROR: Could not activate Python environment (tried conda '${CONDA_ENV_NAME}' and venvs)." >&2
    exit 1
fi

python3 -c "import torch, torchvision, segmentation_models_pytorch, cv2, pydicom, yaml, PIL, scipy, ribmapx.segmentation.s1"

# ------------------------------------------------------------------------------
# 4. Ephemeral Compute-Node Temp & Cleanup Trap
# ------------------------------------------------------------------------------
NODE_TMP_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${NODE_TMP_ROOT}/ribmapx_s1_${USER:-user}_${SLURM_JOB_ID:-$$}"
mkdir -p "${JOB_TMP}"

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    local resolved
    resolved="$(realpath -m "${JOB_TMP}" 2>/dev/null || echo "${JOB_TMP}")"
    if [[ -n "${resolved}" && "${resolved}" != "/" && "${resolved}" != "/tmp" && "${resolved}" == *"ribmapx_s1_"* && -e "${resolved}" ]]; then
        rm -rf -- "${resolved}"
    fi
    exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "======================================================================"
echo " RibMap-X SEG-S1 Two-Stage Training (Slurm Job ID: ${SLURM_JOB_ID:-local})"
echo " Hostname:    $(hostname)"
echo " Start at:    $(date)"
echo " Python:      $(which python3) ($(python3 -c 'import sys; print(sys.version.split()[0])'))"
echo " Project dir: ${PROJECT_DIR}"
echo " Run dir:     ${RUN_DIR}"
echo " Stage:       ${STAGE} | Resume: ${RESUME} | End epoch: ${END_EPOCH:-<none>}"
echo " TORCH_HOME:  ${TORCH_HOME}"
echo " Node temp:   ${JOB_TMP}"
echo "======================================================================"

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
fi

# ------------------------------------------------------------------------------
# 5. Auto-Detect & Cryptographically Verify Datasets
# ------------------------------------------------------------------------------
CURRENT_STEP="dataset_resolve"
EXPECTED_DRR_ARCHIVE_SHA256="15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685"
EXPECTED_REAL_SPLIT_SHA256="e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6"

DRR_ROOT_VAL="${DRR_ROOT:-}"
DRR_MANIFEST_VAL="${DRR_MANIFEST:-}"
VINDR_IMAGES_VAL="${VINDR_IMAGES:-}"
VINDR_ANNOTATIONS_VAL="${VINDR_ANNOTATIONS:-}"
REAL_MANIFEST_VAL="${REAL_MANIFEST:-}"

if [[ "${STAGE}" == "all" || "${STAGE}" == "pretrain" ]]; then
    if [ -z "${DRR_ROOT_VAL}" ]; then
        for cand in \
            "${PARENT_DIR}/data/drr_pa_v1" \
            "${PROJECT_DIR}/data/processed/drr_pa_v1" \
            "${PROJECT_DIR}/data/drr_pa_v1" \
            "${PARENT_DIR}/data/s1_task2_handoff/data/processed/drr_pa_v1" \
            "${PROJECT_DIR}/data/s1_task2_handoff/data/processed/drr_pa_v1"; do
            if [ -f "${cand}/drr_manifest.json" ]; then
                DRR_ROOT_VAL="${cand}"
                break
            fi
        done
    fi

    if [ -z "${DRR_ROOT_VAL}" ]; then
        ARCHIVE_FOUND="${DRR_ARCHIVE:-}"
        if [ -z "${ARCHIVE_FOUND}" ]; then
            for cand in \
                "${PARENT_DIR}/data/drr_pa_v1.tar.gz" \
                "${PROJECT_DIR}/data/drr_pa_v1.tar.gz" \
                "${PROJECT_DIR}/data/processed/drr_pa_v1.tar.gz" \
                "${PARENT_DIR}/data/s1_task2_handoff/drr_pa_v1.tar.gz" \
                "${PROJECT_DIR}/data/s1_task2_handoff/drr_pa_v1.tar.gz"; do
                if [ -f "${cand}" ]; then
                    ARCHIVE_FOUND="${cand}"
                    break
                fi
            done
        fi
        if [ -z "${ARCHIVE_FOUND}" ] || [ ! -f "${ARCHIVE_FOUND}" ]; then
            echo "ERROR: Neither extracted drr_pa_v1/ nor drr_pa_v1.tar.gz was found!" >&2
            echo "Set DRR_ROOT=/path/to/drr_pa_v1 or DRR_ARCHIVE=/path/to/drr_pa_v1.tar.gz." >&2
            exit 1
        fi
        echo "[data] Verifying SHA-256 of DRR archive: ${ARCHIVE_FOUND}"
        python3 - "${ARCHIVE_FOUND}" "${EXPECTED_DRR_ARCHIVE_SHA256}" <<'PY'
import hashlib, sys
from pathlib import Path
p, expected = Path(sys.argv[1]), sys.argv[2]
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
actual = h.hexdigest()
if actual != expected:
    raise SystemExit(f"DRR archive SHA-256 mismatch: {actual} != {expected}")
print(f"[OK] Verified drr_pa_v1.tar.gz SHA-256: {actual}")
PY
        STAGE_DRR_DIR="${JOB_TMP}/drr_pa_v1"
        mkdir -p "${STAGE_DRR_DIR}"
        echo "[data] Extracting DRR archive to ephemeral node temp: ${STAGE_DRR_DIR}"
        tar -xzf "${ARCHIVE_FOUND}" -C "${STAGE_DRR_DIR}"
        if [ -f "${STAGE_DRR_DIR}/drr_manifest.json" ]; then
            DRR_ROOT_VAL="${STAGE_DRR_DIR}"
        else
            FOUND_MANIFEST="$(find "${STAGE_DRR_DIR}" -maxdepth 2 -name "drr_manifest.json" | head -n 1 || true)"
            if [ -z "${FOUND_MANIFEST}" ]; then
                echo "ERROR: drr_manifest.json not found after extracting ${ARCHIVE_FOUND}" >&2
                exit 1
            fi
            DRR_ROOT_VAL="$(dirname "${FOUND_MANIFEST}")"
        fi
    fi

    if [ ! -f "${DRR_ROOT_VAL}/drr_manifest.json" ] && [ -z "${DRR_MANIFEST_VAL}" ]; then
        echo "ERROR: drr_manifest.json missing in DRR_ROOT=${DRR_ROOT_VAL}" >&2
        exit 1
    fi
    echo "  -> DRR root:          ${DRR_ROOT_VAL}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "finetune" ]]; then
    if [ -z "${VINDR_IMAGES_VAL}" ]; then
        for cand in \
            "${PROJECT_DIR}/data/Data.zip" \
            "${PROJECT_DIR}/data/vindr_ribcxr/Data.zip" \
            "${PROJECT_DIR}/data/raw/vindr_ribcxr/Data.zip" \
            "${PROJECT_DIR}/Data.zip" \
            "${PARENT_DIR}/Data.zip" \
            "${PARENT_DIR}/data/Data.zip" \
            "${PARENT_DIR}/data/vindr_ribcxr/Data.zip" \
            "${PARENT_DIR}/data/raw/vindr_ribcxr/Data.zip" \
            "${PARENT_DIR}/vindr_ribcxr/Data.zip"; do
            if [ -e "${cand}" ]; then
                VINDR_IMAGES_VAL="${cand}"
                break
            fi
        done
    fi
    if [ -z "${VINDR_ANNOTATIONS_VAL}" ]; then
        for cand in \
            "${PROJECT_DIR}/data/Annotations.zip" \
            "${PROJECT_DIR}/data/vindr_ribcxr/Annotations.zip" \
            "${PROJECT_DIR}/data/raw/vindr_ribcxr/Annotations.zip" \
            "${PROJECT_DIR}/Annotations.zip" \
            "${PARENT_DIR}/Annotations.zip" \
            "${PARENT_DIR}/data/Annotations.zip" \
            "${PARENT_DIR}/data/vindr_ribcxr/Annotations.zip" \
            "${PARENT_DIR}/data/raw/vindr_ribcxr/Annotations.zip" \
            "${PARENT_DIR}/vindr_ribcxr/Annotations.zip"; do
            if [ -e "${cand}" ]; then
                VINDR_ANNOTATIONS_VAL="${cand}"
                break
            fi
        done
    fi
    if [ -z "${VINDR_IMAGES_VAL}" ] || [ ! -e "${VINDR_IMAGES_VAL}" ] || \
       [ -z "${VINDR_ANNOTATIONS_VAL}" ] || [ ! -e "${VINDR_ANNOTATIONS_VAL}" ]; then
        echo "ERROR: VinDr Data.zip / Annotations.zip (or extracted dirs) not found!" >&2
        echo "Set VINDR_IMAGES and VINDR_ANNOTATIONS or place them in ${PROJECT_DIR}/data/ or ${PARENT_DIR}/data/." >&2
        exit 1
    fi

    if [ -z "${REAL_MANIFEST_VAL}" ]; then
        for cand in \
            "${PROJECT_DIR}/data/splits/vindr_ribcxr_real_v1.json" \
            "${PARENT_DIR}/data/splits/vindr_ribcxr_real_v1.json"; do
            if [ -f "${cand}" ]; then
                REAL_MANIFEST_VAL="${cand}"
                break
            fi
        done
    fi
    if [ -z "${REAL_MANIFEST_VAL}" ] || [ ! -f "${REAL_MANIFEST_VAL}" ]; then
        echo "ERROR: Frozen S0 split manifest vindr_ribcxr_real_v1.json not found!" >&2
        echo "Copy the canonical manifest from SEG-S0 to data/splits/vindr_ribcxr_real_v1.json or set REAL_MANIFEST." >&2
        exit 1
    fi
    python3 - "${REAL_MANIFEST_VAL}" "${EXPECTED_REAL_SPLIT_SHA256}" <<'PY'
import json, sys
from pathlib import Path
p, expected = Path(sys.argv[1]), sys.argv[2]
data = json.loads(p.read_text(encoding="utf-8"))
actual = data.get("sha256")
if actual != expected:
    raise SystemExit(f"Real split manifest SHA-256 mismatch: {actual} != {expected}")
print(f"[OK] Verified frozen S0 split manifest: {p} ({actual[:16]}...)")
PY
    echo "  -> VinDr images:      ${VINDR_IMAGES_VAL}"
    echo "  -> VinDr annotations: ${VINDR_ANNOTATIONS_VAL}"
    echo "  -> Real split:        ${REAL_MANIFEST_VAL}"
fi

# ------------------------------------------------------------------------------
# 6. Pre-Flight GPU Smoke Test & ImageNet Weight Cache Check
# ------------------------------------------------------------------------------
if [ "${RUN_SMOKE}" = "1" ]; then
    CURRENT_STEP="gpu_smoke_test"
    echo "----------------------------------------------------------------------"
    echo "Step 1: Running CUDA AMP + deterministic S1 pipeline smoke test..."
    echo "----------------------------------------------------------------------"
    python3 -u "${PROJECT_DIR}/scripts/train_s1.py" \
        --config "${PROJECT_DIR}/configs/segmentation/s1.yaml" \
        --smoke-test \
        --device cuda \
        --run-dir "${JOB_TMP}/smoke_s1" \
        2>&1 1>"${JOB_TMP}/smoke_summary.json"
    rm -rf "${JOB_TMP}/smoke_s1"
    echo "[OK] GPU smoke test passed!"
fi

if [[ ("${STAGE}" == "all" || "${STAGE}" == "pretrain") && ! -f "${RUN_DIR}/pretrain/last.pt" ]]; then
    CURRENT_STEP="imagenet_weights_check"
    echo "[weights] Verifying/caching ImageNet EfficientNet-B0 encoder weights in TORCH_HOME=${TORCH_HOME}..."
    python3 - "${PROJECT_DIR}/configs/segmentation/s1_pretrain.yaml" <<'PY'
import os, socket, sys
import yaml
from pathlib import Path
from ribmapx.segmentation.model import build_model

if os.environ.get("RIBMAPX_FORCE_IPV4", "1") == "1":
    orig_getaddrinfo = socket.getaddrinfo
    def ipv4_first(host, port, family=0, type=0, proto=0, flags=0):
        res = orig_getaddrinfo(host, port, family, type, proto, flags)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res
    socket.getaddrinfo = ipv4_first

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
m = build_model(cfg, pretrained=True)
del m
print("[OK] ImageNet EfficientNet-B0 encoder weights ready.")
PY
fi

# ------------------------------------------------------------------------------
# 7. Execute SEG-S1 Production Training
# ------------------------------------------------------------------------------
CURRENT_STEP="train_s1"
echo "----------------------------------------------------------------------"
echo "Step 2: Executing SEG-S1 (${STAGE}) -> ${RUN_DIR}"
echo "----------------------------------------------------------------------"

TRAIN_ARGS=(
    --config "${PROJECT_DIR}/configs/segmentation/s1.yaml"
    --run-dir "${RUN_DIR}"
    --stage "${STAGE}"
    --device cuda
)
if [ "${RESUME}" = "1" ]; then
    TRAIN_ARGS+=(--resume)
fi
if [ -n "${END_EPOCH}" ]; then
    TRAIN_ARGS+=(--end-epoch "${END_EPOCH}")
fi
if [ -n "${DRR_ROOT_VAL}" ]; then
    TRAIN_ARGS+=(--drr-root "${DRR_ROOT_VAL}")
fi
if [ -n "${DRR_MANIFEST_VAL}" ]; then
    TRAIN_ARGS+=(--drr-manifest "${DRR_MANIFEST_VAL}")
fi
if [ -n "${VINDR_IMAGES_VAL}" ]; then
    TRAIN_ARGS+=(--images "${VINDR_IMAGES_VAL}")
fi
if [ -n "${VINDR_ANNOTATIONS_VAL}" ]; then
    TRAIN_ARGS+=(--annotations "${VINDR_ANNOTATIONS_VAL}")
fi
if [ -n "${REAL_MANIFEST_VAL}" ]; then
    TRAIN_ARGS+=(--real-manifest "${REAL_MANIFEST_VAL}")
fi
if [ -n "${VINDR_GROUPS:-}" ]; then
    TRAIN_ARGS+=(--groups "${VINDR_GROUPS}")
fi

python3 -u "${PROJECT_DIR}/scripts/train_s1.py" "${TRAIN_ARGS[@]}" \
    2>&1 1>"${JOB_TMP}/cli_summary.json"

if [ -s "${JOB_TMP}/cli_summary.json" ]; then
    cp -f "${JOB_TMP}/cli_summary.json" "${RUN_DIR}/last_cli_summary.json"
fi

# ------------------------------------------------------------------------------
# 8. Post-Run Summary & Non-Overwriting Best Checkpoint Export
# ------------------------------------------------------------------------------
CURRENT_STEP="post_run_summary"
python3 - "${RUN_DIR}" "${RUN_ID}" "${PROJECT_DIR}/models/checkpoints" <<'PY'
import json
import shutil
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
run_id = sys.argv[2]
ckpt_dir = Path(sys.argv[3])
ckpt_dir.mkdir(parents=True, exist_ok=True)

pipeline = json.loads((run_dir / "pipeline_metadata.json").read_text(encoding="utf-8"))
lines = [
    f"# RibMap-X SEG-S1 Run Summary — `{run_id}`",
    "",
    f"- **Pipeline status:** `{pipeline.get('status')}`",
    f"- **Seed:** `{pipeline.get('seed')}` | **Protocol:** `{pipeline.get('protocol_version')}`",
    f"- **Run dir:** `{run_dir}`",
]

for stage_name, label in (("pretrain", "Stage A (DRR Pretrain)"), ("finetune", "Stage B (VinDr Fine-tune)")):
    meta_path = run_dir / stage_name / "run_metadata.json"
    if not meta_path.is_file():
        lines.append(f"- **{label}:** `not_started`")
        continue
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    prov = meta.get("dataset_provenance") or {}
    git = (meta.get("environment") or {}).get("git") or {}
    vram_gb = round(float(meta.get("peak_vram_bytes", 0)) / (1024**3), 3)
    elapsed_min = round(float(meta.get("elapsed_seconds", 0.0)) / 60.0, 2)
    hash_label = (
        f"drr_manifest_sha256=`{prov.get('drr_manifest_sha256')}`"
        if stage_name == "pretrain"
        else f"split_sha256=`{prov.get('split_sha256')}`"
    )
    lines.extend([
        f"## {label}",
        f"- **Status:** `{meta.get('status')}` | **Epochs:** `{meta.get('next_epoch')}` | **Best epoch:** `{meta.get('best_epoch')}` | **Best val_macro_dice:** `{meta.get('best_val_macro_dice')}`",
        f"- **Elapsed:** `{elapsed_min} min` (`{meta.get('gpu_hours', 0.0):.3f} GPU-h`) | **Peak VRAM:** `{vram_gb} GB`",
        f"- **Git SHA:** `{git.get('commit_sha')}` (dirty=`{git.get('dirty')}`)",
        f"- **Data Hash:** {hash_label}",
        f"- **Best checkpoint SHA-256:** `{meta.get('best_checkpoint_sha256')}`",
    ])
    best_src = run_dir / stage_name / "best.pt"
    best_dst = ckpt_dir / f"{run_id}_{stage_name}_best.pt"
    if meta.get("status") == "completed" and best_src.is_file() and not best_dst.exists():
        tmp_dst = ckpt_dir / f".{best_dst.name}.tmp"
        shutil.copy2(best_src, tmp_dst)
        tmp_dst.replace(best_dst)
        lines.append(f"- **Exported best checkpoint:** `{best_dst}`")
    elif best_dst.exists():
        lines.append(f"- **Existing exported checkpoint kept untouched:** `{best_dst}`")

summary_text = "\n".join(lines) + "\n"
(run_dir / "RUN_SUMMARY.md").write_text(summary_text, encoding="utf-8")
print("======================================================================")
print(summary_text, end="")
print("======================================================================")
PY

CURRENT_STEP="done"
echo "Finished SEG-S1 job at: $(date)"
