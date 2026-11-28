#!/bin/bash
# ==============================================================================
# Slurm / Cloud Batch Script: RibMap-X Task 2 Bulk PA DRR Rendering (1-Command)
# Default (Method 3 / Phuong an 3): DATA_MODE=stream_tmp
#   - Auto-activates Python/Conda/venv and installs missing DRR deps (nibabel, -e .).
#   - Stages ONLY ~580 MiB ribseg_v2.zip + errata CSV into compute-node local temp
#     ($SLURM_TMPDIR or /tmp) for the active Slurm job.
#   - Runs a ~1s synthetic CUDA-vs-CPU parity self-check on GPU before bulk work.
#   - Streams each RibFrac CT on demand into RAM via Hugging Face / Zenodo HTTP Range
#     and frees it immediately after rendering (0 GB raw CTs on shared /datastore/).
#   - Saves resumable DRRs (~215 MB) to DRR_OUTPUT_DIR, verifies SHA-256 checksums,
#     packs a single DRR archive (.tar.gz), emits RUN_SUMMARY.md + hpc_run_report.json
#     + review_for_ai.tar.gz, and wipes compute-node temp on EXIT/INT/TERM.
#
# UIT-HPC Compliance:
#   - Max 3 concurrent jobs per account: use 1 single job or `--array=0-2`.
#   - Never stores 78 GB raw CTs in /home or /datastore/.
#
# Usage on UIT HPC (single command):
#   sbatch scripts/run_hpc_drr.sh
#
# Optional overrides:
#   # Skip .tar.gz packing:
#   DRR_ARCHIVE_OUT=none sbatch scripts/run_hpc_drr.sh
#   # Ephemeral DRR dir (only keep single ~215 MB .tar.gz on /datastore/):
#   EPHEMERAL_OUTPUT=1 sbatch scripts/run_hpc_drr.sh
#   # Parallel 3-shard Slurm Array (requires existing data/splits/ribseg_ct_v1.json):
#   sbatch --array=0-2 scripts/run_hpc_drr.sh
#   bash scripts/run_hpc_drr.sh --merge-only 3
# ==============================================================================

#SBATCH --job-name=ribmapx_drr
#SBATCH --output=logs/drr_%A_%a.out
#SBATCH --error=logs/drr_%A_%a.err
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1g.18gb:1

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
sed -i 's/\r$//' "${PROJECT_DIR}"/scripts/*.sh 2>/dev/null || true

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export RIBMAPX_FORCE_IPV4="${RIBMAPX_FORCE_IPV4:-1}"

# ------------------------------------------------------------------------------
# 2. Environment Activation + Auto-Install Missing DRR Dependencies
# ------------------------------------------------------------------------------
CURRENT_STEP="env_setup"
CONDA_ENV_NAME="${CONDA_ENV:-ribmapx}"
ENV_ACTIVATED=0

set +e
if python3 -c "import torch" &> /dev/null; then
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

if [ "${ENV_ACTIVATED}" -eq 0 ] || ! python3 -c "import torch" &> /dev/null; then
    echo "ERROR: Could not activate Python environment containing torch." >&2
    exit 1
fi

if ! python3 -c "import nibabel, cv2, yaml, PIL, ribmapx.drr" &> /dev/null; then
    echo "[env] Installing missing DRR dependencies (nibabel, editable ribmapx)..."
    python3 -m pip install --no-cache-dir -q "nibabel>=5.2" "opencv-python-headless>=4.9" "PyYAML>=6,<7" "pillow>=10"
    python3 -m pip install --no-cache-dir -q --no-deps -e "${PROJECT_DIR}"
fi
python3 -c "import torch, nibabel, cv2, yaml, PIL, ribmapx.drr"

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
EPHEMERAL_OUTPUT="${EPHEMERAL_OUTPUT:-0}"

if [ -z "${DRR_ARCHIVE_OUT+x}" ]; then
    DRR_ARCHIVE_OUT="${PARENT_DIR}/data/drr_pa_v1.tar.gz"
elif [[ "${DRR_ARCHIVE_OUT}" == "none" || "${DRR_ARCHIVE_OUT}" == "NONE" ]]; then
    DRR_ARCHIVE_OUT=""
fi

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

write_status_file() {
    local status_path="$1"
    local rc="$2"
    local step_name="$3"
    python3 -u - "${status_path}" "${rc}" "${step_name}" <<'PY'
import datetime
import json
import os
import socket
import sys
from pathlib import Path

status_path, rc_str, step_name = sys.argv[1:4]
rc = int(rc_str)
status = "SUCCEEDED" if (rc == 0 and step_name == "done") else "FAILED"
payload = {
    "status": status,
    "exit_code": rc,
    "last_step": step_name,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "hostname": socket.gethostname(),
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
out = Path(status_path)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(tmp, out)
PY
}

# Helper: write structured JSON telemetry report for post-run review
write_hpc_run_report() {
    local report_path="$1"
    local manifest_file="$2"
    local split_file="$3"
    local parity_file="$4"
    local verify_json="$5"
    local archive_file="$6"
    local tmp_root="$7"
    local tmp_start_mb="$8"
    local tmp_end_mb="$9"
    local shard_idx="${10}"
    local n_shards="${11}"

    python3 -u - "${report_path}" "${manifest_file}" "${split_file}" "${parity_file}" \
        "${verify_json}" "${archive_file}" "${tmp_root}" "${tmp_start_mb}" "${tmp_end_mb}" \
        "${shard_idx}" "${n_shards}" "${MODE_SELECTED}" "${PROJECT_DIR}" <<'PY'
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

(
    report_path,
    manifest_file,
    split_file,
    parity_file,
    verify_json_str,
    archive_file,
    tmp_root,
    tmp_start_mb,
    tmp_end_mb,
    shard_idx,
    n_shards,
    data_mode,
    project_dir,
) = sys.argv[1:14]

try:
    git_sha = subprocess.check_output(
        ["git", "-C", project_dir, "rev-parse", "HEAD"],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
except Exception:
    git_sha = None

import nibabel
import torch

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
gpu_vram_gb = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    if torch.cuda.is_available()
    else None
)

parity = None
if parity_file and Path(parity_file).is_file():
    parity = json.loads(Path(parity_file).read_text(encoding="utf-8"))

split_audit = None
if split_file and Path(split_file).is_file():
    sp = json.loads(Path(split_file).read_text(encoding="utf-8"))
    core = {
        "seed": sp["seed"],
        "val_fraction": sp["val_fraction"],
        "partitions": sp["partitions"],
        "excluded_ids": sorted(sp["excluded"].keys()),
    }
    core_sha = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    split_audit = {
        "split_path": Path(split_file).as_posix(),
        "split_sha256": sp.get("sha256"),
        "core_partitions_sha256": core_sha,
        "counts": sp.get("counts"),
        "vindr_cross_audit": sp.get("vindr_cross_audit"),
    }

drr_summary = None
if manifest_file and Path(manifest_file).is_file():
    dm = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    samples = dm.get("samples", [])
    render_secs = [
        float(s["effective_geometry"]["render_time_sec"])
        for s in samples
        if isinstance(s.get("effective_geometry"), dict)
        and s["effective_geometry"].get("render_time_sec") is not None
    ]
    total_bytes = sum(
        int(s.get("image_size_bytes", 0)) + int(s.get("mask_size_bytes", 0))
        for s in samples
    )
    info = dm.get("dataset_info", {})
    drr_summary = {
        "drr_manifest_path": Path(manifest_file).as_posix(),
        "drr_manifest_sha256": dm.get("sha256"),
        "camera_config_sha256": dm.get("camera_config_sha256"),
        "counts": dm.get("counts"),
        "qa_status_counts": dm.get("qa_status_counts"),
        "overlap_summary": dm.get("overlap_summary"),
        "excluded_samples": dm.get("excluded_samples"),
        "skipped_ct_qa_count": info.get("skipped_ct_qa_count", 0),
        "skipped_ct_qa_cases": info.get("skipped_ct_qa_cases", []),
        "total_exported_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_seconds": info.get("elapsed_seconds"),
        "mean_render_sec_per_ct": round(sum(render_secs) / len(render_secs), 3) if render_secs else None,
    }
    if archive_file and Path(archive_file).is_file():
        ap = Path(archive_file)
        h = hashlib.sha256()
        with ap.open("rb") as fp:
            while chunk := fp.read(65536):
                h.update(chunk)
        drr_summary["archive"] = {
            "archive_path": ap.as_posix(),
            "archive_size_mb": round(ap.stat().st_size / (1024 * 1024), 2),
            "archive_sha256": h.hexdigest(),
        }

verification = None
if verify_json_str:
    try:
        verification = json.loads(verify_json_str)
    except ValueError:
        verification = {"raw_output": verify_json_str}

report = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "hostname": socket.gethostname(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "git_commit_sha": git_sha,
    "data_mode": data_mode,
    "shard_index": int(shard_idx),
    "num_shards": int(n_shards),
    "hardware": {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "nibabel_version": nibabel.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_cpu_parity": parity,
        "node_tmp_root": tmp_root,
        "node_tmp_free_mb_start": int(tmp_start_mb) if tmp_start_mb.isdigit() else None,
        "node_tmp_free_mb_end": int(tmp_end_mb) if tmp_end_mb.isdigit() else None,
    },
    "ct_split_audit": split_audit,
    "drr_manifest_summary": drr_summary,
    "verification": verification,
}

out = Path(report_path)
out.parent.mkdir(parents=True, exist_ok=True)
tmp_out = out.with_name(f".{out.name}.{os.getpid()}.tmp")
tmp_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
os.replace(tmp_out, out)
print(f"[OK] Wrote structured HPC run report: {out}")
PY
}

write_run_summary_and_review_bundle() {
    local report_path="$1"
    local qa_dir="$2"
    local status_file="$3"

    python3 -u - "${report_path}" "${qa_dir}" "${status_file}" <<'PY'
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

report_path = Path(sys.argv[1])
qa_dir = Path(sys.argv[2])
status_file = Path(sys.argv[3])

report = json.loads(report_path.read_text(encoding="utf-8"))
hw = report.get("hardware", {})
parity = hw.get("gpu_cpu_parity") or {}
split_audit = report.get("ct_split_audit") or {}
vindr = split_audit.get("vindr_cross_audit") or {}
drr = report.get("drr_manifest_summary") or {}
counts = drr.get("counts") or {}
overlap = drr.get("overlap_summary") or {}
arch = drr.get("archive") or {}
verify = report.get("verification") or {}

lines = [
    "# RibMap-X Task 2 PA DRR HPC Run Summary",
    "",
    f"- **Timestamp (UTC):** `{report.get('timestamp_utc')}`",
    f"- **Host / Slurm Job:** `{report.get('hostname')}` / job `{report.get('slurm_job_id')}` (shard `{report.get('shard_index')}/{report.get('num_shards')}`)",
    f"- **Git Commit:** `{report.get('git_commit_sha')}`",
    f"- **Data Mode:** `{report.get('data_mode')}`",
    f"- **GPU:** `{hw.get('gpu_name')}` ({hw.get('gpu_vram_gb')} GB VRAM, torch `{hw.get('torch_version')}`, nibabel `{hw.get('nibabel_version')}`)",
    f"- **CUDA vs CPU Parity:** `cuda_available={parity.get('cuda_available')}`, `max_abs_diff={parity.get('max_abs_diff_cuda_vs_cpu')}`, `det_diff={parity.get('max_abs_diff_cuda_det_vs_cpu')}`, `cuda_vs_det_diff={parity.get('max_abs_diff_cuda_vs_det')}`, `mask_dice={parity.get('mask_macro_dice_cuda_vs_cpu')}`, `det_dice={parity.get('mask_macro_dice_det_vs_cpu')}`, `masks_exact_cuda_vs_det={parity.get('masks_exact_cuda_vs_det')}`",
    f"- **Node Temp Free MB:** start `{hw.get('node_tmp_free_mb_start')}` -> end `{hw.get('node_tmp_free_mb_end')}` (`{hw.get('node_tmp_root')}`)",
    f"- **CT Split Core SHA-256:** `{split_audit.get('core_partitions_sha256')}` | **VinDr Cross-Audit:** `checked={vindr.get('checked')}`, `overlaps={len(vindr.get('overlapping_ids') or [])}`",
    f"- **DRR Counts:** rendered=`{counts.get('total_rendered')}`, valid=`{counts.get('valid')}` (train=`{counts.get('train_valid')}`, val=`{counts.get('val_valid')}`), excluded=`{counts.get('excluded')}`, skipped_ct_qa=`{drr.get('skipped_ct_qa_count')}`",
    f"- **Overlap Stats:** mean=`{overlap.get('mean_overlap_pixels')}` px (`{overlap.get('mean_overlap_fraction')}`), min=`{overlap.get('min_overlap_pixels')}` px",
    f"- **Throughput & Size:** total=`{drr.get('total_exported_mb')}` MB, elapsed=`{drr.get('elapsed_seconds')}` s, mean=`{drr.get('mean_render_sec_per_ct')}` s/CT",
    f"- **Verification:** `status={verify.get('status')}`, `split_manifest_verified={verify.get('split_manifest_verified')}`, `file_checksums_verified={verify.get('file_checksums_verified')}`",
]
if arch:
    lines.append(
        f"- **Packed Archive:** `{arch.get('archive_path')}` ({arch.get('archive_size_mb')} MB, sha256=`{arch.get('archive_sha256')}`)"
    )

summary_md = "\n".join(lines) + "\n"
summary_path = qa_dir / "RUN_SUMMARY.md"
tmp_md = summary_path.with_name(f".{summary_path.name}.{os.getpid()}.tmp")
tmp_md.write_text(summary_md, encoding="utf-8")
os.replace(tmp_md, summary_path)

print("======================================================================")
print(summary_md, end="")
print("======================================================================")

bundle_path = qa_dir / "review_for_ai.tar.gz"
bundle_tmp = qa_dir / f".review_for_ai.tar.gz.{os.getpid()}.tmp"
with tempfile.TemporaryDirectory(dir=qa_dir) as tmp_stage:
    stage = Path(tmp_stage)
    for pattern in (
        "hpc_run_report*.json",
        "hpc_run_status*.json",
        "drr_qa_summary*.json",
        "RUN_SUMMARY.md",
        "*_EXCLUDED_drr_qa.png",
    ):
        for f in sorted(qa_dir.glob(pattern)):
            if f.is_file():
                shutil.copy2(f, stage / f.name)
    if status_file.is_file():
        shutil.copy2(status_file, stage / status_file.name)
    valid_pngs = [
        p
        for p in sorted(qa_dir.glob("*_drr_qa.png"))
        if "_EXCLUDED_" not in p.name and p.is_file()
    ]
    for p in valid_pngs[:5]:
        shutil.copy2(p, stage / p.name)
    with tarfile.open(bundle_tmp, "w:gz") as tf:
        for item in sorted(stage.iterdir()):
            tf.add(item, arcname=item.name)
os.replace(bundle_tmp, bundle_path)
print(
    f"[OK] Packed lightweight review bundle: {bundle_path} "
    f"({round(bundle_path.stat().st_size / (1024 * 1024), 2)} MB)"
)
PY
}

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
    VERIFY_JSON="$(python3 -u "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
        --merge-shards "${SHARD_FILES[@]}" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --output-dir "${OUTPUT_DIR}" \
        --verify-checksums)"
    echo "${VERIFY_JSON}"
    if [ -n "${DRR_ARCHIVE_OUT}" ]; then
        mkdir -p "$(dirname "${DRR_ARCHIVE_OUT}")"
        tar -czf "${DRR_ARCHIVE_OUT}.tmp" -C "${OUTPUT_DIR}" .
        mv -f "${DRR_ARCHIVE_OUT}.tmp" "${DRR_ARCHIVE_OUT}"
        echo "[OK] Packed merged DRR dataset archive: ${DRR_ARCHIVE_OUT}"
    fi
    write_status_file "${QA_DIR}/hpc_run_status_merged.json" 0 "done"
    write_hpc_run_report \
        "${QA_DIR}/hpc_run_report_merged.json" \
        "${OUTPUT_DIR}/drr_manifest.json" \
        "${SPLIT_MANIFEST}" \
        "" \
        "${VERIFY_JSON}" \
        "${DRR_ARCHIVE_OUT}" \
        "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}" \
        "" \
        "" \
        0 \
        "${MERGE_N}"
    write_run_summary_and_review_bundle \
        "${QA_DIR}/hpc_run_report_merged.json" \
        "${QA_DIR}" \
        "${QA_DIR}/hpc_run_status_merged.json"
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

# Ephemeral compute-node temp directory + guaranteed status & cleanup trap
NODE_TMP_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${NODE_TMP_ROOT}/ribmapx_drr_${USER:-user}_${SLURM_JOB_ID:-$$}_${SHARD_INDEX}"
if [ "${NUM_SHARDS}" -eq 1 ]; then
    STATUS_FILE="${QA_DIR}/hpc_run_status.json"
else
    STATUS_FILE="$(printf "%s/hpc_run_status_shard%03dof%03d.json" "${QA_DIR}" "${SHARD_INDEX}" "${NUM_SHARDS}")"
fi

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if [ "${rc}" -ne 0 ] || [ "${CURRENT_STEP}" != "done" ]; then
        write_status_file "${STATUS_FILE}" "${rc}" "${CURRENT_STEP}" || true
    fi
    bash "${PROJECT_DIR}/scripts/stage_hpc_dataset_tmp.sh" --mode cleanup --dest "${JOB_TMP}" || true
    exit "${rc}"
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
echo " Archive out:   ${DRR_ARCHIVE_OUT:-<disabled>}"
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
TMP_FREE_MB_START="$(df -Pm "${NODE_TMP_ROOT}" | awk 'NR==2 {print $4}' || true)"
OUT_FREE_MB_START="$(df -Pm "${ACTIVE_OUTPUT_DIR}" | awk 'NR==2 {print $4}' || true)"
HOME_FREE_MB_START="$(df -Pm "${HOME}" | awk 'NR==2 {print $4}' || true)"
echo "[disk] Free MB at start -> output(${ACTIVE_OUTPUT_DIR})=${OUT_FREE_MB_START:-?} MB | home(${HOME})=${HOME_FREE_MB_START:-?} MB | tmp(${NODE_TMP_ROOT})=${TMP_FREE_MB_START:-?} MB"

# Clean up any 0-byte corrupted files left by a prior interrupted/quota-hit run
find "${QA_DIR}" "${ACTIVE_OUTPUT_DIR}" -type f -empty -delete 2>/dev/null || true

if [[ "${OUT_FREE_MB_START}" =~ ^[0-9]+$ ]] && (( OUT_FREE_MB_START < 250 )); then
    msg="ERROR: Insufficient free space on output filesystem (${ACTIVE_OUTPUT_DIR}): ${OUT_FREE_MB_START} MB free (< 250 MB required). Free space on /datastore (e.g. conda clean --all -y) or run with EPHEMERAL_OUTPUT=1."
    echo "${msg}"
    echo "${msg}" >&2
    exit 1
fi

# Fast (~1s) synthetic CUDA-vs-CPU parity verification when running on GPU
CURRENT_STEP="gpu_parity"
PARITY_JSON="${JOB_TMP}/gpu_parity.json"
python3 -u - "${PARITY_JSON}" <<'PY'
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from ribmapx.drr import (
    RAS_TO_LPS_MATRIX,
    CaseAuditRecord,
    DRRCameraConfig,
    RibSegVolume,
    render_pa_drr,
)

def _macro_mask_dice(ref_masks: np.ndarray, test_masks: np.ndarray, valid_ch: np.ndarray) -> float:
    dices: list[float] = []
    for c in range(ref_masks.shape[0]):
        if not valid_ch[c]:
            continue
        g = ref_masks[c] > 0
        p = test_masks[c] > 0
        denom = int(g.sum()) + int(p.sum())
        if denom > 0:
            tp = int(np.logical_and(g, p).sum())
            dices.append(2.0 * tp / denom)
    return float(np.mean(dices)) if dices else 1.0

out_path = Path(sys.argv[1])
try:
    if not torch.cuda.is_available():
        out_path.write_text(
            json.dumps({"cuda_available": False, "skipped_reason": "cpu_only_host"}, indent=2),
            encoding="utf-8",
        )
        print("[parity] CPU-only host: skipped CUDA parity self-check.")
        sys.exit(0)

    nx, ny, nz = 32, 24, 40
    dx, dy, dz = 2.0, 2.0, 2.5
    affine_ras = np.diag([-dx, -dy, dz, 1.0]).astype(np.float64)
    affine_lps = RAS_TO_LPS_MATRIX @ affine_ras
    ct = np.full((nx, ny, nz), -750.0, dtype=np.float32)
    lmap = np.zeros((nx, ny, nz), dtype=np.uint8)
    lmap[6:10, 10:14, 30:34] = 1
    lmap[22:26, 10:14, 30:34] = 11
    ct[lmap > 0] = 400.0
    valid = np.zeros(20, dtype=bool)
    valid[0] = True
    valid[10] = True

    vol = RibSegVolume(
        ct_id="SYNTH-PARITY",
        internal_id="CT-PARITY",
        ct_lps=ct,
        label_map_lps=lmap,
        valid_channels=valid,
        spacing_lps=(dx, dy, dz),
        affine_ras=affine_ras,
        affine_lps=affine_lps,
        audit=CaseAuditRecord(
            ct_id="SYNTH-PARITY",
            internal_id="CT-PARITY",
            audit_level="full_volume",
            qa_status="valid",
        ),
    )
    cfg = DRRCameraConfig(
        output_height=64,
        output_width=64,
        ray_step_mm=2.0,
        detector_width_mm=200.0,
        detector_height_mm=200.0,
        centering_mode="ribcage_center",
    )

    res_cpu = render_pa_drr(vol, cfg, device="cpu")
    res_cuda = render_pa_drr(vol, cfg, device="cuda")

    was_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        res_cuda_det = render_pa_drr(vol, cfg, device="cuda")
    finally:
        torch.use_deterministic_algorithms(was_det)

    max_diff_cuda = float(np.max(np.abs(res_cpu.drr_attenuation - res_cuda.drr_attenuation)))
    max_diff_det = float(np.max(np.abs(res_cpu.drr_attenuation - res_cuda_det.drr_attenuation)))
    max_diff_cuda_vs_det = float(np.max(np.abs(res_cuda.drr_attenuation - res_cuda_det.drr_attenuation)))
    mask_dice_cuda = _macro_mask_dice(res_cpu.masks, res_cuda.masks, valid)
    mask_dice_det = _macro_mask_dice(res_cpu.masks, res_cuda_det.masks, valid)
    masks_exact_cuda_vs_det = bool(np.array_equal(res_cuda.masks, res_cuda_det.masks))

    assert max_diff_cuda < 1e-3, f"CUDA parity failed: max_diff={max_diff_cuda}"
    assert max_diff_det < 1e-3, f"Deterministic CUDA parity failed: max_diff={max_diff_det}"
    assert max_diff_cuda_vs_det < 1e-6, f"CUDA vs det CUDA diff={max_diff_cuda_vs_det}"
    assert mask_dice_cuda >= 0.995, f"CUDA mask Dice={mask_dice_cuda}"
    assert mask_dice_det >= 0.995, f"Deterministic CUDA mask Dice={mask_dice_det}"
    assert masks_exact_cuda_vs_det, "CUDA default vs deterministic 20-channel mask mismatch"

    payload = {
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "max_abs_diff_cuda_vs_cpu": round(max_diff_cuda, 8),
        "max_abs_diff_cuda_det_vs_cpu": round(max_diff_det, 8),
        "max_abs_diff_cuda_vs_det": round(max_diff_cuda_vs_det, 8),
        "mask_macro_dice_cuda_vs_cpu": round(mask_dice_cuda, 6),
        "mask_macro_dice_det_vs_cpu": round(mask_dice_det, 6),
        "masks_exact_cuda_vs_det": masks_exact_cuda_vs_det,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[parity] CUDA vs CPU parity passed: max_diff={max_diff_cuda:.2e}, "
        f"det={max_diff_det:.2e}, cuda_vs_det={max_diff_cuda_vs_det:.2e}, "
        f"dice={mask_dice_cuda:.4f}, cuda_det_masks=exact"
    )
except Exception:
    tb = traceback.format_exc()
    print(f"[parity] ERROR:\n{tb}", flush=True)
    print(f"[parity] ERROR:\n{tb}", file=sys.stderr, flush=True)
    raise
PY

# Helper: auto-generate frozen split & CT manifest if absent on HPC (0 GB CTs),
# and unconditionally verify canonical split integrity.
ensure_ct_split_manifest() {
    local seg_zip="$1"
    local errata_csv="$2"
    if [ ! -f "${SPLIT_MANIFEST}" ]; then
        if [ "${NUM_SHARDS}" -gt 1 ]; then
            echo "ERROR: Multi-shard mode (NUM_SHARDS=${NUM_SHARDS}) requires an existing ${SPLIT_MANIFEST}." >&2
            echo "Parallel shards cannot safely initialize ${SPLIT_MANIFEST} concurrently." >&2
            echo "Fix: copy data/splits/ribseg_ct_v1.json or generate it once first:" >&2
            echo "  python3 scripts/inspect_ribseg.py --remote --seg-source ${seg_zip} --qa-samples 0 --split-out ${SPLIT_MANIFEST} --manifest-out ${CT_MANIFEST}" >&2
            exit 1
        fi
        CURRENT_STEP="ensure_split"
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
        python3 -u "${PROJECT_DIR}/scripts/inspect_ribseg.py" "${inspect_args[@]}"
    fi

    CURRENT_STEP="verify_split"
    python3 -u - "${SPLIT_MANIFEST}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from ribmapx.drr.ribseg_data import validate_ct_split_manifest

expected_core_sha = "a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b"
sp = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
validate_ct_split_manifest(sp)
core = {
    "seed": sp["seed"],
    "val_fraction": sp["val_fraction"],
    "partitions": sp["partitions"],
    "excluded_ids": sorted(sp["excluded"].keys()),
}
actual_core_sha = hashlib.sha256(
    json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
).hexdigest()
if actual_core_sha != expected_core_sha:
    raise SystemExit(
        f"ERROR: Split core partitions SHA-256 {actual_core_sha} != locked {expected_core_sha}"
    )
overlap = sp.get("vindr_cross_audit", {}).get("overlapping_ids", [])
if overlap:
    raise SystemExit(f"ERROR: VinDr cross-dataset ID overlap detected: {overlap}")
print(f"[OK] Verified locked CT core partitions SHA-256: {actual_core_sha} (split_sha256={sp['sha256']})")
PY
}

maybe_append_ct_manifest() {
    if [ ! -f "${CT_MANIFEST}" ]; then
        return 0
    fi
    if python3 -u - "${CT_MANIFEST}" "${SPLIT_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

ct_m = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sp = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.exit(0 if ct_m.get("split_sha256") == sp.get("sha256") else 1)
PY
    then
        COMMON_ARGS+=(--ct-manifest "${CT_MANIFEST}")
    else
        echo "[warn] Ignoring stale CT manifest ${CT_MANIFEST} (split_sha256 != ${SPLIT_MANIFEST}); rendering directly from frozen split." >&2
    fi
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
        CURRENT_STEP="stage_labels_tmp"
        echo "[Method 3] Staging ~580 MiB RibSeg v2 labels into node temp (${JOB_TMP}/raw) & streaming CTs via API..."
        if [ -f "${DATA_DIR}/ribseg_v2.zip" ] && [ ! -f "${JOB_TMP}/raw/ribseg_v2.zip" ]; then
            cp -f "${DATA_DIR}/ribseg_v2.zip" "${JOB_TMP}/raw/ribseg_v2.zip" || true
        fi
        bash "${PROJECT_DIR}/scripts/stage_hpc_dataset_tmp.sh" \
            --mode ribseg-labels \
            --dest "${JOB_TMP}/raw"
        SEG_ZIP="${JOB_TMP}/raw/ribseg_v2.zip"
        ERRATA_CSV="${JOB_TMP}/raw/ribseg_v2_description.csv"
        ensure_ct_split_manifest "${SEG_ZIP}" "${ERRATA_CSV}"

        maybe_append_ct_manifest
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        CURRENT_STEP="render_drr"
        python3 -u "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
            --remote \
            --seg-source "${SEG_ZIP}" \
            "${EXTRA_ARGS[@]}" \
            "${COMMON_ARGS[@]}"
        ;;
    stage_tmp)
        CURRENT_STEP="stage_labels_tmp"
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

        maybe_append_ct_manifest
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        CURRENT_STEP="render_drr"
        python3 -u "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
            --ct-source "${CT_ZIPS[@]}" \
            --seg-source "${SEG_ZIP}" \
            "${EXTRA_ARGS[@]}" \
            "${COMMON_ARGS[@]}"
        ;;
    local_datastore)
        CURRENT_STEP="ensure_split"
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

        maybe_append_ct_manifest
        EXTRA_ARGS=()
        if [ -f "${ERRATA_CSV}" ]; then
            EXTRA_ARGS+=(--author-errata-csv "${ERRATA_CSV}")
        fi
        CURRENT_STEP="render_drr"
        python3 -u "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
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
# 5. Final Verification, Tarball Packing, Structured Report & Review Bundle
# ------------------------------------------------------------------------------
TMP_FREE_MB_END="$(df -Pm "${NODE_TMP_ROOT}" | awk 'NR==2 {print $4}' || true)"

if [ "${NUM_SHARDS}" -eq 1 ]; then
    CURRENT_STEP="verify_checksums"
    MANIFEST_TO_REPORT="${ACTIVE_OUTPUT_DIR}/drr_manifest.json"
    echo "Verifying final DRR manifest, anti-leakage & SHA-256 file checksums..."
    VERIFY_JSON="$(python3 -u "${PROJECT_DIR}/scripts/render_drr_dataset.py" \
        --verify-manifest "${MANIFEST_TO_REPORT}" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --verify-checksums)"
    echo "${VERIFY_JSON}"

    if [ -n "${DRR_ARCHIVE_OUT}" ]; then
        CURRENT_STEP="pack_archive"
        ARCHIVE_DIR="$(dirname "${DRR_ARCHIVE_OUT}")"
        mkdir -p "${ARCHIVE_DIR}"
        ARCH_FREE_MB="$(df -Pm "${ARCHIVE_DIR}" | awk 'NR==2 {print $4}' || true)"
        if [[ "${EPHEMERAL_OUTPUT}" != "1" && "${ARCH_FREE_MB}" =~ ^[0-9]+$ ]] && (( ARCH_FREE_MB < 300 )); then
            echo "[warn] Low free space on ${ARCHIVE_DIR} (${ARCH_FREE_MB} MB < 300 MB); skipping duplicate .tar.gz archive and keeping verified DRR directory ${ACTIVE_OUTPUT_DIR}."
            DRR_ARCHIVE_OUT=""
        elif tar -czf "${DRR_ARCHIVE_OUT}.tmp" -C "${ACTIVE_OUTPUT_DIR}" . && mv -f "${DRR_ARCHIVE_OUT}.tmp" "${DRR_ARCHIVE_OUT}"; then
            echo "[OK] Packed single DRR archive: ${DRR_ARCHIVE_OUT}"
        elif [[ "${EPHEMERAL_OUTPUT}" != "1" ]]; then
            rm -f "${DRR_ARCHIVE_OUT}.tmp"
            echo "[warn] Packing ${DRR_ARCHIVE_OUT} failed (likely disk quota); keeping verified DRR directory ${ACTIVE_OUTPUT_DIR}."
            DRR_ARCHIVE_OUT=""
        else
            rm -f "${DRR_ARCHIVE_OUT}.tmp"
            exit 1
        fi
    fi

    if [[ "${EPHEMERAL_OUTPUT}" == "1" ]]; then
        cp -f "${MANIFEST_TO_REPORT}" "${QA_DIR}/drr_manifest_copy.json"
        MANIFEST_TO_REPORT="${QA_DIR}/drr_manifest_copy.json"
    fi

    CURRENT_STEP="write_report"
    write_status_file "${STATUS_FILE}" 0 "done"
    write_hpc_run_report \
        "${QA_DIR}/hpc_run_report.json" \
        "${MANIFEST_TO_REPORT}" \
        "${SPLIT_MANIFEST}" \
        "${PARITY_JSON}" \
        "${VERIFY_JSON}" \
        "${DRR_ARCHIVE_OUT}" \
        "${NODE_TMP_ROOT}" \
        "${TMP_FREE_MB_START}" \
        "${TMP_FREE_MB_END}" \
        "${SHARD_INDEX}" \
        "${NUM_SHARDS}"
    write_run_summary_and_review_bundle \
        "${QA_DIR}/hpc_run_report.json" \
        "${QA_DIR}" \
        "${STATUS_FILE}"
else
    CURRENT_STEP="write_report"
    SHARD_MANIFEST="$(printf "%s/drr_manifest_shard%03dof%03d.json" "${ACTIVE_OUTPUT_DIR}" "${SHARD_INDEX}" "${NUM_SHARDS}")"
    SHARD_REPORT="$(printf "%s/hpc_run_report_shard%03dof%03d.json" "${QA_DIR}" "${SHARD_INDEX}" "${NUM_SHARDS}")"
    write_status_file "${STATUS_FILE}" 0 "done"
    write_hpc_run_report \
        "${SHARD_REPORT}" \
        "${SHARD_MANIFEST}" \
        "${SPLIT_MANIFEST}" \
        "${PARITY_JSON}" \
        "" \
        "" \
        "${NODE_TMP_ROOT}" \
        "${TMP_FREE_MB_START}" \
        "${TMP_FREE_MB_END}" \
        "${SHARD_INDEX}" \
        "${NUM_SHARDS}"
fi

CURRENT_STEP="done"
echo "======================================================================"
echo " Finished RibMap-X Task 2 DRR Rendering at: $(date)"
echo "======================================================================"
