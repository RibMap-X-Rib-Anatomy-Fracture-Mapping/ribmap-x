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

# 1. Dynamic Path Resolution
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

cd "${PROJECT_DIR}"

echo "======================================================================"
echo " Starting RibMap-X SEG-S0 Slurm Job ID: ${SLURM_JOB_ID:-local}"
echo " Hostname:    $(hostname)"
echo " Start at:    $(date)"
echo " Project dir: ${PROJECT_DIR}"
echo " Parent dir:  ${PARENT_DIR}"
echo "======================================================================"

mkdir -p logs
mkdir -p experiments/runs
mkdir -p models/checkpoints

# 2. Environment Activation (Supports Conda environment, Conda prefix, or venv)
CONDA_ENV_NAME="${CONDA_ENV:-ribmapx}"
ENV_ACTIVATED=0

# A. Try activating Conda environment by name or prefix
if command -v conda &> /dev/null; then
    echo "Found conda binary: $(which conda)"
    # Initialize shell hook for non-interactive Slurm session
    eval "$(conda shell.bash hook)"

    # Check if named environment exists
    if conda info --envs | grep -E "(^|[ /])${CONDA_ENV_NAME}[ /]" &> /dev/null; then
        echo "Activating Conda environment by name: ${CONDA_ENV_NAME}"
        conda activate "${CONDA_ENV_NAME}"
        ENV_ACTIVATED=1
    # Check if conda prefix exists in vixray
    elif [ -d "${PARENT_DIR}/envs/ribmapx" ]; then
        echo "Activating Conda environment by prefix: ${PARENT_DIR}/envs/ribmapx"
        conda activate "${PARENT_DIR}/envs/ribmapx"
        ENV_ACTIVATED=1
    fi
fi

# B. Try standard Conda source paths if conda command was not in standard PATH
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
            if conda info --envs | grep -E "(^|[ /])${CONDA_ENV_NAME}[ /]" &> /dev/null; then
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

# C. Fallback: Try virtualenv activate scripts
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

if [ "${ENV_ACTIVATED}" -eq 0 ]; then
    echo "ERROR: Could not activate Conda environment ('${CONDA_ENV_NAME}') or virtualenv."
    echo "Please either:"
    echo "  1) Create conda env: conda create -n ribmapx python=3.12"
    echo "  2) Pass your custom conda env name: export CONDA_ENV=<your_env_name>"
    echo "  3) Or run 'bash scripts/setup_hpc_env.sh' to create a local venv."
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
python3 scripts/train_s0.py \
    --config configs/segmentation/s0.yaml \
    --seed 42 \
    --smoke-test \
    --device cuda \
    --output-dir experiments/runs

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
python3 scripts/train_s0.py \
    --config configs/segmentation/s0.yaml \
    --seed "${SEED}" \
    --images "${DATA_ZIP}" \
    --annotations "${ANN_ZIP}" \
    --device cuda \
    --output-dir experiments/runs

echo "======================================================================"
echo " Finished RibMap-X SEG-S0 Training Job at: $(date)"
echo " Artifacts saved in: experiments/runs/"
echo "======================================================================"
