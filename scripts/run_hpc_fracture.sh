#!/usr/bin/env bash
#SBATCH --job-name=ribmapx_frac03
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=72:00:00
#SBATCH --output=logs/frac03-%j.out
#SBATCH --error=logs/frac03-%j.err

# Run with bash on the login node to set up and submit, or submit directly with sbatch.
set -Eeuo pipefail
umask 077
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    cd "${SLURM_SUBMIT_DIR:-$PWD}"
else
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    command -v sbatch >/dev/null || { echo "Run this on the Slurm cluster." >&2; exit 2; }
fi
[[ -f scripts/train_fracture.py && "$(pwd -P)" != /home/* ]] ||
    { echo "Submit from the repository under /datastore." >&2; exit 2; }
repo="$(pwd -P)"
project="$(cd .. && pwd -P)"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="${TORCH_HOME:-$project/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$project/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$project/.cache/pip}"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export MODE="${MODE:-smoke}" CONDITION="${CONDITION:-F1}"
condition="$CONDITION"
export FRAC_DATA="${FRAC_DATA:-$project/data/fracture}"
export REAL_RELEASE="${XRAYDAR_RELEASE:-$FRAC_DATA/releases/xraydar_v1.json}"
export REAL_ROOT="${XRAYDAR_ROOT:-}"
real_flags=()
if [[ -n "$REAL_ROOT" && ( "$MODE" == prepare || "$MODE" == train ) ]]; then
    [[ -d "$REAL_ROOT/images" ]] || { echo "Missing X-Raydar images directory: $REAL_ROOT/images" >&2; exit 2; }
    real_flags+=(--real-root "$REAL_ROOT")
fi
export DRR_ROOT="${DRR_ROOT:-$project/data/drr_pa_v1}"
export RIBFRAC_ROOT="${RIBFRAC_ROOT:-$FRAC_DATA/frac02_raw}"
export PROJECTED_RELEASE_DIR="${PROJECTED_RELEASE_DIR:-$FRAC_DATA/releases/drr_projected}"
export PROJECTED_DRR="${PROJECTED_DRR:-0}"
drr_flags=()
case "$PROJECTED_DRR" in
    0) export DRR_RELEASE="${DRR_RELEASE:-$FRAC_DATA/releases/detector.json}" ;;
    1)
        [[ "$MODE" == train && "$condition" == F1 ]] ||
            { echo "PROJECTED_DRR=1 requires MODE=train and CONDITION=F1." >&2; exit 2; }
        export DRR_RELEASE="${DRR_RELEASE:-$PROJECTED_RELEASE_DIR/detector_projected.json}"
        drr_flags+=(--projected-drr)
        ;;
    *) echo "PROJECTED_DRR must be 0 or 1." >&2; exit 2 ;;
esac

check_files() {
    for path in "$@"; do
        [[ -r "$path" ]] || { echo "Missing or unreadable input: $path" >&2; exit 2; }
    done
}

case "$MODE" in
    smoke) ;;
    prepare)
        [[ ! -e "$REAL_RELEASE" ]] ||
            { echo "Release already exists: $REAL_RELEASE" >&2; exit 2; }
        ;;
    prepare-drr)
        check_files "$DRR_ROOT/drr_manifest.json"
        [[ -d "$RIBFRAC_ROOT" ]] || { echo "Missing extracted RibFrac root: $RIBFRAC_ROOT" >&2; exit 2; }
        [[ ! -e "$PROJECTED_RELEASE_DIR" ]] ||
            { echo "Projected release directory already exists: $PROJECTED_RELEASE_DIR" >&2; exit 2; }
        ;;
    train)
        if [[ "$condition" == F1 ]]; then
            check_files "$DRR_RELEASE" "$DRR_ROOT/drr_manifest.json"
        fi
        ;;
    *) echo "MODE must be smoke, prepare, prepare-drr or train" >&2; exit 2 ;;
esac
[[ "$condition" == F0 || "$condition" == F1 ]] ||
    { echo "CONDITION must be F0 or F1." >&2; exit 2; }

python_ready() {
    [[ -n "$1" && -x "$1" ]] || return 1
    "$1" - "$repo/requirements_frac03.txt" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    line = line.partition("#")[0].strip()
    if line:
        name, expected = line.split("==", 1)
        if version(name).split("+", 1)[0] != expected:
            raise SystemExit(1)

import cv2, nibabel, requests, torch, torchvision, yaml
from PIL import Image

if torch.version.cuda is None or not torchvision.extension._has_ops():
    raise SystemExit(1)
PY
}

# Keep installs isolated from the system Python and the existing S1 environment.
managed_env="$project/envs/frac03"
managed_python="$managed_env/bin/python"
python_bin=""
for candidate in "${PYTHON_BIN:-}" "$repo/.venv/bin/python" "$managed_python"; do
    if python_ready "$candidate" >/dev/null 2>&1; then
        python_bin="$candidate"
        break
    fi
done
if [[ -z "$python_bin" ]]; then
    mkdir -p "$project/envs" "$PIP_CACHE_DIR"
    (
        flock -x 9
        if ! python_ready "$managed_python" >/dev/null 2>&1; then
            echo "Installing FRAC-03 dependencies in $managed_env" >&2
            if [[ ! -x "$managed_python" ]]; then
                bootstrap="${FRAC03_BOOTSTRAP_PYTHON:-$(command -v python3.12 || command -v python || true)}"
                [[ -n "$bootstrap" ]] ||
                    { echo "Load Python 3.12 or set FRAC03_BOOTSTRAP_PYTHON." >&2; exit 2; }
                "$bootstrap" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "FRAC-03 setup requires Python 3.12")'
                "$bootstrap" -m venv "$managed_env"
            fi
            if ! "$managed_python" -m pip --version >/dev/null 2>&1; then
                "$managed_python" -m ensurepip --upgrade
            fi
            "$managed_python" -m pip --require-virtualenv install \
                torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
                --index-url https://download.pytorch.org/whl/cu121
            "$managed_python" -m pip --require-virtualenv install -r requirements_frac03.txt
            python_ready "$managed_python"
        fi
    ) 9>"$project/envs/frac03.install.lock"
    python_bin="$managed_python"
fi
export PYTHON_BIN="$python_bin"
echo "FRAC-03 Python: $PYTHON_BIN" >&2

if [[ "$MODE" == train ]]; then
    "$python_bin" scripts/train_fracture.py --condition "$condition" --check-gate "${drr_flags[@]}"
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p logs
    if [[ "$MODE" == train || "$MODE" == smoke ]]; then
        "$python_bin" scripts/train_fracture.py --cache-weights
    fi
    exec sbatch "$@" scripts/run_hpc_fracture.sh
fi

args=(--device cuda --condition "$condition" --sequence "${SEQ:-1}" --workers "${WORKERS:-2}")
case "${MODE:-smoke}" in
    smoke) args+=(--full-smoke) ;;
    prepare)
        exec "$python_bin" scripts/finalize_fracture_release.py \
            --output "${REAL_RELEASE:?Output release path required}" "${real_flags[@]}"
        ;;
    prepare-drr)
        exec "$python_bin" scripts/generate_fracture_drr.py \
            --raw-root "$RIBFRAC_ROOT" --s1-manifest "$DRR_ROOT/drr_manifest.json" \
            --projected-labels --threshold-mm 0 --output "$PROJECTED_RELEASE_DIR"
        ;;
    train)
        args+=(--real-release "${REAL_RELEASE:?X-Raydar release required}")
        if [[ -n "$REAL_ROOT" ]]; then
            args+=("${real_flags[@]}")
        else
            args+=(--stage-xraydar)
        fi
        if [[ "$condition" == F1 ]]; then
            args+=(--drr-root "${DRR_ROOT:?S1 directory required}"
                   --drr-release "${DRR_RELEASE:?DRR label release required}"
                   "${drr_flags[@]}")
        fi
        ;;
    *) echo "MODE must be smoke, prepare, prepare-drr or train" >&2; exit 2 ;;
esac
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
if [[ -n "${END_EPOCH:-}" ]]; then args+=(--end-epoch "$END_EPOCH"); fi
exec "$python_bin" scripts/train_fracture.py "${args[@]}"
