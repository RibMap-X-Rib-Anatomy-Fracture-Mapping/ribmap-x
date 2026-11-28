#!/bin/bash
# ==============================================================================
# Slurm / Cloud Batch Script: RibMap-X Task 2 Bulk PA DRR Rendering
# Default (Method 3 / Phuong an 3): DATA_MODE=stream_tmp
#   - Stages ONLY ~580 MiB ribseg_v2.zip + errata CSV into compute-node local temp
#     ($SLURM_TMPDIR or /tmp) for the active Slurm job.
#   - Streams each RibFrac CT on demand into RAM via Hugging Face / Zenodo HTTP Range
#     and frees it immediately after rendering (0 GB raw CTs on shared /datastore/).
#   - Writes ~215 MB PA DRRs (512x512 16-bit PNG + 20-ch .npz) to DRR_OUTPUT_DIR,
#     or packs a single ~215 MB .tar.gz if EPHEMERAL_OUTPUT=1 + DRR_ARCHIVE_OUT is set.
#   - Automatically wipes compute-node temp on EXIT/INT/TERM via trap.
#
# UIT-HPC Compliance:
#   - Max 3 concurrent jobs per account: use `--array=0-2` (3 shards) or 1 single job.
#   - Never stores 78 GB raw CTs in /home or /datastore/.
#
# Usage on UIT HPC:
#   # 1. Recommended default (Method 3: stream CTs + node temp labels -> ~215 MB DRRs):
#   sbatch scripts/run_hpc_drr.sh
#
#   # 2. Parallel 3-shard Slurm Array job (complies with UIT-HPC max 3 concurrent jobs):
#   sbatch --array=0-2 scripts/run_hpc_drr.sh
#   bash scripts/run_hpc_drr.sh --merge-only 3
#
#   # 3. Single-file archive output (0 persistent unpacked DRR dirs on /datastore/):
#   EPHEMERAL_OUTPUT=1 DRR_ARCHIVE_OUT=/datastore/$USER/vixray/data/drr_pa_v1.tar.gz \
#       sbatch scripts/run_hpc_drr.sh
#
#   # 4. Optional full-archive node-temp mode (requires >= 90 GB free on node /tmp):
#   DATA_MODE=stage_tmp sbatch scripts/run_hpc_drr.sh
# ==============================================================================

#SBATCH --job-name=ribmapx_drr
#SBATCH --output=logs/drr_%A_%a.out
#SBATCH --error=logs/drr_%A_%a.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1g.18gb:1

set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Robust Project Root Resolution (Slurm-spool-safe)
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
mkdir -p "${PROJECT_DIR}/logs"

# ------------------------------------------------------------------------------
# 2. Environment Activation (Active Python / Conda / venv)
# ------------------------------------------------------------------------------
CONDA_ENV_NAME="${CONDA_ENV:-ribmapx}"
ENV_ACTIVATED=0

set +e
if python3 -c "import torch, nibabel, cv2, yaml, PIL" &> /dev/null; then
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
    echo "ERROR: Could not activate Python environment with torch, nibabel, cv2, PyYAML." >&2
    exit 1
fi

# ------------------------------------------------------------------------------
# 3. Configurable Paths, Sharding & Ephemeral Node Temp
# ------------------------------------------------------------------------------
DATA_DIR="${RIBSEG_DATA_DIR:-${PARENT_DIR}/data/ribseg_v2}"
OUTPUT_DIR="${DRR_OUTPUT_DIR:-${PARENT_DIR}/data/drr_pa_v1}"
QA_DIR="${DRR_QA_DIR:-${PROJECT_DIR}/outputs/drr_qa_bulk}"
CAMERA_CONFIG="${DRR_CAMERA_CONFIG:-${PROJECT_DIR}/configs/drr/pa_calibrated_v1.yaml}"
SPLIT_MANIFEST="${CT_SPLIT_MANIFEST:-${PROJECT_DIR}/data/splits/ribseg_ct_v1.json}"
CT_MANIFEST="${CT_AUDIT_MANIFEST:-${PROJECT_DIR}/data/processed/ribseg_ct_manifest.json}"
DEVICE="${DRR_DEVICE:-auto}"
DRR_ARCHIVE_OUT="${DRR_ARCHIVE_OUT:-}"
EPHEMERAL_OUTPUT="${EPHEMERAL_OUTPUT:-0}"

# Legacy STREAM_REMOTE=1 compatibility -> DATA_MODE=stream_tmp
if [ -n "${DATA_MODE:-}" ]; then
    MODE_SELECTED="${DATA_MODE}"
elif [[ "${STREAM_REMOTE:-0}" == "1" || "${STREAM_REMOTE:-0}" == "true" || "${STREAM_REMOTE:-0}" == "TRUE" ]]; then
    MODE_SELECTED="stream_tmp"
else
    MODE_SELECTED="stream_tmp"
fi

# Guard against accidentally writing bulk DRRs (~215 MB) into /home on HPC
RESOLVED_OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR}" 2>/dev/null || echo "${OUTPUT_DIR}")"
if [[ "${OUTPUT_DIR}" == /home/* || "${RESOLVED_OUTPUT_DIR}" == /home/* ]]; then
    echo "ERROR: Refusing to write bulk DRR dataset into /home! Set DRR_OUTPUT_DIR under /datastore/." >&2
    exit 1
fi

# Optional --merge-only <num_shards> mode
if [[ "${1:-}" == "--merge-only" ]]; then
    MERGE_N="${2:?Provide total shard count, e.g.: bash scripts/run_hpc_drr.sh --merge-only 3}"
    if ! [[ "${MERGE_N}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: --merge-only expects a positive integer shard count, got '${MERGE_N}'." >&2
        exit 1
    fi
    SHARD_FILES=()
    for ((i = 0; i < MERGE_N; i++)); do
        SHARD_FILE="$(printf "%s/drr_manifest_shard%03dof%03d.json" "${OUTPUT_DIR}" "${i}" "${MERGE_N}")"
        if [ ! -f "${SHARD_FILE}" ]; then
            echo "ERROR: Missing shard manifest (${i}/${MERGE_N}): ${SHARD_FILE}" >&2
            echo "Hint: Retry that shard with: NUM_SHARDS=${MERGE_N} sbatch --array=${i} scripts/run_hpc_drr.sh" >&2
            exit 1
        fi
        SHARD_FILES+=("${SHARD_FILE}")
    done
    echo "Merging ${MERGE_N} shard manifests into ${OUTPUT_DIR}/drr_manifest.json..."
    python3 "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
        --merge-shards "${SHARD_FILES[@]}" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --output-dir "${OUTPUT_DIR}" \
        --verify-checksums
    if [ -n "${DRR_ARCHIVE_OUT}" ]; then
        mkdir -p "$(dirname "${DRR_ARCHIVE_OUT}")"
        tar -czf "${DRR_ARCHIVE_OUT}.tmp" -C "${OUTPUT_DIR}" .
        mv -f "${DRR_ARCHIVE_OUT}.tmp" "${DRR_ARCHIVE_OUT}"
        echo "[OK] Packed merged DRR dataset archive: ${DRR_ARCHIVE_OUT}"
    fi
    exit 0
fi

# Determine shard index & count:
# Explicit NUM_SHARDS overrides SLURM_ARRAY_TASK_COUNT so retrying a single failed
# shard via `NUM_SHARDS=3 sbatch --array=2 scripts/run_hpc_drr.sh` works cleanly.
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-${SHARD_INDEX:-0}}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
if ! [[ "${NUM_SHARDS}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${SHARD_INDEX}" =~ ^[0-9]+$ ]] || (( SHARD_INDEX >= NUM_SHARDS )); then
    echo "ERROR: Invalid shard configuration SHARD_INDEX=${SHARD_INDEX}, NUM_SHARDS=${NUM_SHARDS}." >&2
    echo "Hint: Use 0-based Slurm array indices (e.g. --array=0-2) or pass NUM_SHARDS=<N> when retrying a single shard." >&2
    exit 1
fi

if [[ "${EPHEMERAL_OUTPUT}" == "1" ]]; then
    if [ "${NUM_SHARDS}" -ne 1 ] || [ -z "${DRR_ARCHIVE_OUT}" ]; then
        echo "ERROR: EPHEMERAL_OUTPUT=1 requires single-shard mode (NUM_SHARDS=1) and DRR_ARCHIVE_OUT=<path.tar.gz>." >&2
        exit 1
    fi
fi

# Ephemeral compute-node temp directory + guaranteed cleanup trap
NODE_TMP_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${NODE_TMP_ROOT}/ribmapx_drr_${USER:-user}_${SLURM_JOB_ID:-$$}_${SHARD_INDEX}"

cleanup() {
    bash "${PROJECT_DIR}/scripts/stage_hpc_dataset_tmp.sh" --mode cleanup --dest "${JOB_TMP}" || true
}
trap cleanup EXIT INT TERM

if [[ "${EPHEMERAL_OUTPUT}" == "1" ]]; then
    ACTIVE_OUTPUT_DIR="${JOB_TMP}/drr_pa_v1"
else
    ACTIVE_OUTPUT_DIR="${OUTPUT_DIR}"
fi

echo "======================================================================"
echo " RibMap-X Task 2 PA DRR Bulk Rendering"
echo " Hostname:      $(hostname)"
echo " Start at:      $(date)"
echo " Python:        $(which python3)"
echo " Data mode:     ${MODE_SELECTED}"
echo " Node temp:     ${JOB_TMP}"
echo " Camera config: ${CAMERA_CONFIG}"
echo " Split file:    ${SPLIT_MANIFEST}"
echo " Output dir:    ${ACTIVE_OUTPUT_DIR}"
echo " Shard:         ${SHARD_INDEX} / ${NUM_SHARDS}"
echo " Device:        ${DEVICE}"
echo "======================================================================"

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

if [ ! -f "${CAMERA_CONFIG}" ]; then
    echo "ERROR: Calibrated PA camera config not found: ${CAMERA_CONFIG}" >&2
    exit 1
fi

mkdir -p "${ACTIVE_OUTPUT_DIR}" "${QA_DIR}" "${JOB_TMP}/raw"

# Helper: auto-generate frozen split & CT manifest if absent on HPC (0 GB CTs)
ensure_ct_split_manifest() {
    local seg_zip="$1"
    local errata_csv="$2"
    if [ -f "${SPLIT_MANIFEST}" ]; then
        return 0
    fi
    echo "Split manifest ${SPLIT_MANIFEST} missing; generating deterministically from remote CT metadata + ${seg_zip}..."
    mkdir -p "$(dirname "${SPLIT_MANIFEST}")" "$(dirname "${CT_MANIFEST}")"
    local inspect_args=(
        --remote
        --seg-source "${seg_zip}"
        --qa-samples 0
        --split-out "${SPLIT_MANIFEST}"
        --manifest-out "${CT_MANIFEST}"
    )
    if [ -f "${errata_csv}" ]; then
        inspect_args+=(--author-errata-csv "${errata_csv}")
    fi
    python3 "${PROJECT_DIR}/scripts/inspect_ribseg.py" "${inspect_args[@]}"
    python3 - "${SPLIT_MANIFEST}" <<'PY'
import json, sys
from pathlib import Path
expected_sha = "96c4b038c9ae30717e1ccab9ee302525f81316813a678edb0972fcdcf0c8a9de"
actual_sha = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["sha256"]
if actual_sha != expected_sha:
    raise SystemExit(f"ERROR: Generated split SHA-256 {actual_sha} != locked {expected_sha}")
print(f"[OK] Verified locked CT split SHA-256: {actual_sha}")
PY
}

# ------------------------------------------------------------------------------
# 4. Run Rendering (stream_tmp | stage_tmp | local_datastore)
# ------------------------------------------------------------------------------
COMMON_ARGS=(
    --camera-config "${CAMERA_CONFIG}"
    --split-manifest "${SPLIT_MANIFEST}"
    --output-dir "${ACTIVE_OUTPUT_DIR}"
    --qa-overlays-dir "${QA_DIR}"
    --qa-overlays-limit 15
    --device "${DEVICE}"
    --shard-index "${SHARD_INDEX}"
    --num-shards "${NUM_SHARDS}"
    --checkpoint-every 10
    --resume
)

case "${MODE_SELECTED}" in
    stream_tmp)
        echo "[Method 3] Staging ~580 MiB RibSeg v2 labels into node temp (${JOB_TMP}/raw) & streaming CTs via API..."
        bash "${PROJECT_DIR}/scripts/stage_hpc_dataset_tmp.sh" \
            --mode ribseg-labels \
            --dest "${JOB_TMP}/raw"
        SEG_ZIP="${JOB_TMP}/raw/ribseg_v2.zip"
        ERRATA_CSV="${JOB_TMP}/raw/ribseg_v2_description.csv"
        ensure_ct_split_manifest "${SEG_ZIP}" "${ERRATA_CSV}"

        if [ -f "${CT_MANIFEST}" ]; then
            COMMON_ARGS+=(--ct-manifest "${CT_MANIFEST}")
        fi
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        python3 "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
            --remote \
            --seg-source "${SEG_ZIP}" \
            "${EXTRA_ARGS[@]}" \
            "${COMMON_ARGS[@]}"
        ;;
    stage_tmp)
        echo "[stage_tmp] Staging full RibFrac + RibSeg v2 (~78 GB) into node temp (${JOB_TMP}/raw)..."
        bash "${PROJECT_DIR}/scripts/stage_hpc_dataset_tmp.sh" \
            --mode ribseg-full \
            --dest "${JOB_TMP}/raw"
        CT_ZIPS=(
            "${JOB_TMP}/raw/ribfrac-train-images-1.zip"
            "${JOB_TMP}/raw/ribfrac-train-images-2.zip"
            "${JOB_TMP}/raw/ribfrac-val-images.zip"
            "${JOB_TMP}/raw/ribfrac-test-images.zip"
        )
        SEG_ZIP="${JOB_TMP}/raw/ribseg_v2.zip"
        ERRATA_CSV="${JOB_TMP}/raw/ribseg_v2_description.csv"
        ensure_ct_split_manifest "${SEG_ZIP}" "${ERRATA_CSV}"

        if [ -f "${CT_MANIFEST}" ]; then
            COMMON_ARGS+=(--ct-manifest "${CT_MANIFEST}")
        fi
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        python3 "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
            --ct-source "${CT_ZIPS[@]}" \
            --seg-source "${SEG_ZIP}" \
            "${EXTRA_ARGS[@]}" \
            "${COMMON_ARGS[@]}"
        ;;
    local_datastore)
        if [ ! -f "${SPLIT_MANIFEST}" ]; then
            echo "ERROR: Frozen CT split manifest not found: ${SPLIT_MANIFEST}" >&2
            exit 1
        fi
        CT_ZIPS=(
            "${DATA_DIR}/ribfrac-train-images-1.zip"
            "${DATA_DIR}/ribfrac-train-images-2.zip"
            "${DATA_DIR}/ribfrac-val-images.zip"
            "${DATA_DIR}/ribfrac-test-images.zip"
        )
        SEG_ZIP="${DATA_DIR}/ribseg_v2.zip"
        ERRATA_CSV="${DATA_DIR}/ribseg_v2_description.csv"

        for f in "${CT_ZIPS[@]}" "${SEG_ZIP}"; do
            if [ ! -f "${f}" ]; then
                echo "ERROR: Required archive missing: ${f}" >&2
                echo "Use DATA_MODE=stream_tmp (default) or run scripts/fetch_ribseg_cloud.sh --target ${DATA_DIR}" >&2
                exit 1
            fi
        done

        if [ -f "${CT_MANIFEST}" ]; then
            COMMON_ARGS+=(--ct-manifest "${CT_MANIFEST}")
        fi
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        python3 "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
            --ct-source "${CT_ZIPS[@]}" \
            --seg-source "${SEG_ZIP}" \
            "${EXTRA_ARGS[@]}" \
            "${COMMON_ARGS[@]}"
        ;;
    *)
        echo "ERROR: Unknown DATA_MODE='${MODE_SELECTED}'. Expected: stream_tmp | stage_tmp | local_datastore" >&2
        exit 1
        ;;
esac

# ------------------------------------------------------------------------------
# 5. Final Read-Only Manifest, SHA-256 Verification & Optional Tarball Packing
# ------------------------------------------------------------------------------
if [ "${NUM_SHARDS}" -eq 1 ]; then
    echo "Verifying final DRR manifest, anti-leakage & SHA-256 file checksums..."
    python3 "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
        --verify-manifest "${ACTIVE_OUTPUT_DIR}/drr_manifest.json" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --verify-checksums

    if [ -n "${DRR_ARCHIVE_OUT}" ]; then
        mkdir -p "$(dirname "${DRR_ARCHIVE_OUT}")"
        tar -czf "${DRR_ARCHIVE_OUT}.tmp" -C "${ACTIVE_OUTPUT_DIR}" .
        mv -f "${DRR_ARCHIVE_OUT}.tmp" "${DRR_ARCHIVE_OUT}"
        echo "[OK] Packed single DRR archive: ${DRR_ARCHIVE_OUT}"
    fi
fi

echo "======================================================================"
echo " Finished RibMap-X Task 2 DRR Rendering at: $(date)"
echo "======================================================================"
