#!/bin/bash
# ==============================================================================
# RibMap-X: UIT HPC Environment Setup & Data Preparation Script
# Tailored for shared / borrowed account workspaces (e.g. inside vixray folder)
# Follows UIT HPC Guidelines (Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx)
#
# IMPORTANT:
# - Run this on login node (hpc.uit.edu.vn) or interactive node.
# - ALL environments, code, datasets and checkpoints are kept inside /datastore/
#   (vixray workspace) to strictly avoid exceeding the 10GB limit of /home/.
# ==============================================================================

set -euo pipefail

echo "======================================================================"
echo "         RibMap-X — UIT HPC Environment Setup (vixray)"
echo "======================================================================"

# 1. Resolve workspace paths dynamically from current script location
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Identify vixray workspace root
if [[ "$(basename "${PROJECT_DIR}")" == "vixray" ]]; then
    VIXRAY_DIR="${PROJECT_DIR}"
elif [[ "$(basename "${PARENT_DIR}")" == "vixray" ]]; then
    VIXRAY_DIR="${PARENT_DIR}"
else
    # Default to parent folder
    VIXRAY_DIR="${PARENT_DIR}"
fi

echo "[1/5] Resolving workspace directories..."
echo "  - Cloned Repo:       ${PROJECT_DIR}"
echo "  - Workspace (vixray): ${VIXRAY_DIR}"

# Virtualenv and dataset target directories inside vixray
ENV_DIR="${VIXRAY_DIR}/envs/ribmapx"
DATA_DIR_VIXRAY="${VIXRAY_DIR}/data/vindr_ribcxr"
DATA_DIR_REPO="${PROJECT_DIR}/data/vindr_ribcxr"

mkdir -p "${VIXRAY_DIR}/envs"
mkdir -p "${DATA_DIR_VIXRAY}"
mkdir -p "${DATA_DIR_REPO}"
mkdir -p "${PROJECT_DIR}/logs"
mkdir -p "${PROJECT_DIR}/experiments/runs"
mkdir -p "${PROJECT_DIR}/models/checkpoints"

echo "  - Virtualenv target: ${ENV_DIR}"
echo "  - vixray data dir:   ${DATA_DIR_VIXRAY}"
echo "  - repo data dir:     ${DATA_DIR_REPO}"

# 2. Setup Python virtual environment
echo "[2/5] Setting up Python virtual environment..."
if [ ! -f "${ENV_DIR}/bin/activate" ]; then
    echo "Creating new virtual environment at ${ENV_DIR}..."
    python3 -m venv "${ENV_DIR}"
else
    echo "Virtual environment already exists at ${ENV_DIR}."
fi

# Activate virtualenv
# shellcheck disable=SC1090
source "${ENV_DIR}/bin/activate"

# 3. Upgrade pip and install core PyTorch with CUDA
echo "[3/5] Installing PyTorch with CUDA support and dependencies..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 (standard for modern NVIDIA MIG GPUs on HPC)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install RibMap-X dependencies and tools
pip install \
    "segmentation-models-pytorch>=0.3.3" \
    "pydicom>=3.0.2" \
    "opencv-python-headless>=4.9.0" \
    "scipy>=1.11.0" \
    "pillow>=10.0.0" \
    "PyYAML>=6.0.1" \
    gdown \
    pytest \
    ruff

# Install local package in editable mode
cd "${PROJECT_DIR}"
pip install -e .

# 4. Verification of GPU & PyTorch
echo "[4/5] Verifying PyTorch installation and CUDA availability..."
python3 -c "
import torch
print(f'PyTorch Version: {torch.__version__}')
print(f'CUDA Available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device Name:     {torch.cuda.get_device_name(0)}')
"

# 5. Instructions for VinDr-RibCXR data transfer from Google Drive
echo "[5/5] Checking VinDr-RibCXR dataset..."
FOUND_DATA=0
for check_path in \
    "${DATA_DIR_VIXRAY}/Data.zip" \
    "${DATA_DIR_REPO}/Data.zip" \
    "${PROJECT_DIR}/data/Data.zip" \
    "${VIXRAY_DIR}/Data.zip"; do
    if [ -f "${check_path}" ]; then
        echo "  [OK] Found Data.zip at: ${check_path}"
        FOUND_DATA=1
        break
    fi
done

if [ "${FOUND_DATA}" -eq 1 ]; then
    echo "  [OK] Dataset is ready."
else
    echo "  [NOTICE] Data.zip or Annotations.zip not found yet."
    echo ""
    echo "----------------------------------------------------------------------"
    echo "  LỰA CHỌN ĐẶT FILE DATASET (Data.zip & Annotations.zip):"
    echo "  Bạn có thể đặt 2 file zip vào 1 trong các vị trí sau:"
    echo "    1) Trong repo:        ${PROJECT_DIR}/data/"
    echo "    2) Trong vixray data:  ${DATA_DIR_VIXRAY}/"
    echo "    3) Ngay trong vixray:  ${VIXRAY_DIR}/"
    echo "----------------------------------------------------------------------"
    echo "  CÁCH TẢI TỪ GOOGLE DRIVE VÀO THƯ MỤC NÀY:"
    echo "  Cách 1 (Dùng gdown - nhanh nhất nếu có link chia sẻ):"
    echo "    source ${ENV_DIR}/bin/activate"
    echo "    gdown https://drive.google.com/uc?id=<FILE_ID_DATA_ZIP> -O ${DATA_DIR_VIXRAY}/Data.zip"
    echo "    gdown https://drive.google.com/uc?id=<FILE_ID_ANN_ZIP>  -O ${DATA_DIR_VIXRAY}/Annotations.zip"
    echo ""
    echo "  Cách 2 (Kéo thả qua MobaXterm SFTP vào thư mục vixray/data/):"
    echo "    Upload Data.zip và Annotations.zip vào: ${DATA_DIR_VIXRAY}/"
    echo "----------------------------------------------------------------------"
fi

echo ""
echo "======================================================================"
echo "Environment setup completed successfully!"
echo "To submit training to Slurm queue, run:"
echo "  sbatch scripts/run_hpc_s0.sh"
echo "======================================================================"
