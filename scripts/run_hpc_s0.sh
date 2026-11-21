#!/bin/bash
# ==============================================================================
# Slurm Job Script: RibMap-X SEG-S0 Baseline Training on UIT HPC Cluster
# Strictly complies with UIT HPC Guidelines (Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx)
# Tailored for shared / borrowed account workspaces (e.g. inside vixray folder)
#
# Partitions supported:
#   - normal (Recommended default for AI/ML):
#       #SBATCH --partition=normal
#       #SBATCH --gres=gpu:2g.35gb:1
#   - small (For debug / fast testing):
#       #SBATCH --partition=small
#       #SBATCH --gres=gpu:1g.18gb:1
# ==============================================================================

#SBATCH --job-name=ribmapx_s0
#SBATCH --output=logs/s0_%j.out
#SBATCH --error=logs/s0_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail

# 1. Dynamic & Robust Path Resolution
# NOTE: Slurm copies batch scripts to /var/spool/slurmd/job<ID>/slurm_script on execution.
# Using BASH_SOURCE[0] directly inside Slurm resolves to /var/spool/slurmd which causes
# "Permission denied" when creating directories. We prioritize SLURM_SUBMIT_DIR,
# current working directory, and standard datastore paths.
PROJECT_DIR=""

# Priority 1: Check SLURM_SUBMIT_DIR (directory where sbatch was invoked)
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    if [ -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ]; then
        PROJECT_DIR="${SLURM_SUBMIT_DIR}"
    elif [ -f "${SLURM_SUBMIT_DIR}/ribmap-x/pyproject.toml" ]; then
        PROJECT_DIR="${SLURM_SUBMIT_DIR}/ribmap-x"
    elif [ -f "${SLURM_SUBMIT_DIR}/../pyproject.toml" ]; then
        PROJECT_DIR="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
    fi
fi

# Priority 2: Check current working directory
if [ -z "${PROJECT_DIR}" ]; then
    if [ -f "pyproject.toml" ]; then
        PROJECT_DIR="$(pwd)"
    elif [ -f "ribmap-x/pyproject.toml" ]; then
        PROJECT_DIR="$(pwd)/ribmap-x"
    fi
fi

# Priority 3: Check BASH_SOURCE only if NOT spooled by Slurm (/var/spool/slurmd)
if [ -z "${PROJECT_DIR}" ]; then
    SCRIPT_PATH="${BASH_SOURCE[0]}"
    if [[ "${SCRIPT_PATH}" != *"/spool/"* ]]; then
        CANDIDATE="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
        if [ -f "${CANDIDATE}/pyproject.toml" ]; then
            PROJECT_DIR="${CANDIDATE}"
        fi
    fi
fi

# Priority 4: Search datastore workspace directories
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
    echo "ERROR: Unable to locate RibMap-X project root containing pyproject.toml."
    echo "  - SLURM_SUBMIT_DIR: ${SLURM_SUBMIT_DIR:-<unset>}"
    echo "  - Current PWD:      $(pwd)"
    echo "  - BASH_SOURCE[0]:   ${BASH_SOURCE[0]}"
    exit 1
fi

PARENT_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

echo "======================================================================"
echo " Starting RibMap-X SEG-S0 Slurm Job ID: ${SLURM_JOB_ID:-local}"
echo " Hostname:    $(hostname)"
echo " Start at:    $(date)"
echo " Project dir: ${PROJECT_DIR}"
echo " Parent dir:  ${PARENT_DIR}"
echo "======================================================================"

mkdir -p "${PROJECT_DIR}/logs"
mkdir -p "${PROJECT_DIR}/experiments/runs"
mkdir -p "${PROJECT_DIR}/models/checkpoints"

# 2. Environment Activation (Supports active Python, Conda, or venv)
CONDA_ENV_NAME="${CONDA_ENV:-ribmapx}"
ENV_ACTIVATED=0

set +e # Temporarily allow probing without tripping set -e

# Pre-check A: Is the current active Python already equipped?
# (When submitting via sbatch with an already activated conda/venv, Slurm exports PATH)
if python3 -c "import torch, segmentation_models_pytorch" &> /dev/null; then
    echo "Current active Python environment already contains required dependencies: $(which python3)"
    ENV_ACTIVATED=1
fi

# Option B: Try activating Conda environment
if [ "${ENV_ACTIVATED}" -eq 0 ] && command -v conda &> /dev/null; then
    echo "Found conda binary: $(which conda)"
    eval "$(conda shell.bash hook 2>/dev/null)" || true

    # Check named env
    if conda info --envs 2>/dev/null | grep -E "(^|[ /])${CONDA_ENV_NAME}[ /]" &> /dev/null; then
        echo "Activating Conda environment by name: ${CONDA_ENV_NAME}"
        conda activate "${CONDA_ENV_NAME}"
        ENV_ACTIVATED=1
    elif [ -d "${PARENT_DIR}/envs/ribmapx" ]; then
        echo "Activating Conda environment by prefix: ${PARENT_DIR}/envs/ribmapx"
        conda activate "${PARENT_DIR}/envs/ribmapx"
        ENV_ACTIVATED=1
    fi
fi

# Option C: Try standard Conda profile.d paths if conda wasn't in PATH
if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    for conda_sh in \
        "${HOME}/miniconda3/etc/profile.d/conda.sh" \
        "${HOME}/anaconda3/etc/profile.d/conda.sh" \
        "/opt/conda/etc/profile.d/conda.sh" \
        "/datastore/${USER}/miniconda3/etc/profile.d/conda.sh" \
        "/datastore/${USER}/vixray/miniconda3/etc/profile.d/conda.sh"; do
        if [ -f "${conda_sh}" ]; then
            echo "Sourcing conda from: ${conda_sh}"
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

# Option D: Try virtualenv activate scripts
if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    CANDIDATE_ENVS=(
        "${PARENT_DIR}/envs/ribmapx/bin/activate"
        "${PROJECT_DIR}/.venv/bin/activate"
        "${PARENT_DIR}/.venv/bin/activate"
    )
    for env_path in "${CANDIDATE_ENVS[@]}"; do
        if [ -f "${env_path}" ]; then
            echo "Activating virtualenv: ${env_path}"
            # shellcheck disable=SC1090
            source "${env_path}"
            ENV_ACTIVATED=1
            break
        fi
    done
fi

set -e # Re-enable strict exit-on-error

if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    echo "ERROR: Could not activate Python environment containing required packages."
    echo "Please either:"
    echo "  1) Activate your conda env before submitting: conda activate <your_env> && sbatch scripts/run_hpc_s0.sh"
    echo "  2) Set environment variable: export CONDA_ENV=<your_env_name>"
    echo "  3) Or run 'bash scripts/setup_hpc_env.sh' to initialize the environment."
    exit 1
fi

echo "Active Python: $(which python3)"
python3 -c "import sys; print(f'Python Version: {sys.version.split()[0]}')"

# 3. GPU Sanity Check
echo "----------------------------------------------------------------------"
echo "NVIDIA GPU Status:"
nvidia-smi
echo "----------------------------------------------------------------------"

# 4. Pipeline Smoke Test (Self-Verification on Allocated GPU Node)
echo "Step 1: Running fast pipeline smoke test on GPU..."
python3 "${PROJECT_DIR}/scripts/train_s0.py" \
    --config "${PROJECT_DIR}/configs/segmentation/s0.yaml" \
    --seed 42 \
    --smoke-test \
    --device cuda \
    --output-dir "${PROJECT_DIR}/experiments/runs"

echo "[OK] Smoke test completed successfully!"

# 5. Search and Auto-Detect Dataset (Data.zip and Annotations.zip)
echo "Step 2: Detecting dataset in vixray or repository..."
DATA_ZIP=""
ANN_ZIP=""

DATA_CANDIDATES=(
    "${PROJECT_DIR}/data/Data.zip"
    "${PROJECT_DIR}/data/vindr_ribcxr/Data.zip"
    "${PROJECT_DIR}/data/raw/vindr_ribcxr/Data.zip"
    "${PROJECT_DIR}/Data.zip"
    "${PARENT_DIR}/Data.zip"
    "${PARENT_DIR}/data/Data.zip"
    "${PARENT_DIR}/data/vindr_ribcxr/Data.zip"
    "${PARENT_DIR}/vindr_ribcxr/Data.zip"
)

ANN_CANDIDATES=(
    "${PROJECT_DIR}/data/Annotations.zip"
    "${PROJECT_DIR}/data/vindr_ribcxr/Annotations.zip"
    "${PROJECT_DIR}/data/raw/vindr_ribcxr/Annotations.zip"
    "${PROJECT_DIR}/Annotations.zip"
    "${PARENT_DIR}/Annotations.zip"
    "${PARENT_DIR}/data/Annotations.zip"
    "${PARENT_DIR}/data/vindr_ribcxr/Annotations.zip"
    "${PARENT_DIR}/vindr_ribcxr/Annotations.zip"
)

for p in "${DATA_CANDIDATES[@]}"; do
    if [ -f "$p" ]; then
        DATA_ZIP="$p"
        break
    fi
done

for p in "${ANN_CANDIDATES[@]}"; do
    if [ -f "$p" ]; then
        ANN_ZIP="$p"
        break
    fi
done

if [ -z "${DATA_ZIP}" ] || [ -z "${ANN_ZIP}" ]; then
    echo "ERROR: Data.zip or Annotations.zip not found!"
    echo "Checked inside repo (${PROJECT_DIR}) and inside vixray (${PARENT_DIR})."
    echo "Candidate image paths checked:"
    printf ' - %s\n' "${DATA_CANDIDATES[@]}"
    echo "Please place Data.zip and Annotations.zip in '${PROJECT_DIR}/data/' or '${PARENT_DIR}/data/'."
    exit 1
fi

echo "  -> Found Images:      ${DATA_ZIP}"
echo "  -> Found Annotations: ${ANN_ZIP}"

# 6. Execute Full SEG-S0 Training (Seed 42)
echo "----------------------------------------------------------------------"
echo "Step 3: Executing SEG-S0 Baseline Training on Real VinDr-RibCXR..."
echo "----------------------------------------------------------------------"

SEED=42
python3 "${PROJECT_DIR}/scripts/train_s0.py" \
    --config "${PROJECT_DIR}/configs/segmentation/s0.yaml" \
    --seed "${SEED}" \
    --images "${DATA_ZIP}" \
    --annotations "${ANN_ZIP}" \
    --device cuda \
    --output-dir "${PROJECT_DIR}/experiments/runs"

echo "======================================================================"
echo " Finished RibMap-X SEG-S0 Training Job at: $(date)"
echo " Artifacts saved in: experiments/runs/"
echo "======================================================================"
