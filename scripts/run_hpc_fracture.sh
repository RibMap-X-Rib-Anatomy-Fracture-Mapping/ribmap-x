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
if [[ "$MODE" == full-f1 ]]; then
    export CONDITION=F1 PROJECTED_DRR=1
fi
condition="$CONDITION"
export FRAC_DATA="${FRAC_DATA:-$project/data/fracture}"
export REAL_RELEASE="${XRAYDAR_RELEASE:-$FRAC_DATA/releases/xraydar_v1.json}"
export REAL_ROOT="${XRAYDAR_ROOT:-}"
real_flags=()
if [[ -n "$REAL_ROOT" && ( "$MODE" == prepare || "$MODE" == train || "$MODE" == full-f1 ) ]]; then
    [[ -d "$REAL_ROOT/images" ]] || { echo "Missing X-Raydar images directory: $REAL_ROOT/images" >&2; exit 2; }
    real_flags+=(--real-root "$REAL_ROOT")
fi
export DRR_ROOT="${DRR_ROOT:-$project/data/drr_pa_v1}"
ribfrac_root="${RIBFRAC_ROOT:-$FRAC_DATA/frac02_raw}"
projection_source=(--raw-root "$ribfrac_root")
if [[ "$MODE" == full-f1 && -z "${RIBFRAC_ROOT:-}" ]]; then
    projection_source=(--fetch-ribfrac)
    if [[ -n "${RIBSEG_ARCHIVE:-}" ]]; then
        projection_source+=(--ribseg-archive "$RIBSEG_ARCHIVE")
    else
        for archive in "$project/data/ribseg_v2.zip" "$project/data/ribseg_v2/ribseg_v2.zip"; do
            if [[ -r "$archive" ]]; then
                projection_source+=(--ribseg-archive "$archive")
                break
            fi
        done
    fi
fi
export PROJECTED_RELEASE_DIR="${PROJECTED_RELEASE_DIR:-$FRAC_DATA/releases/drr_projected}"
export PROJECTED_DRR="${PROJECTED_DRR:-0}"
drr_flags=()
case "$PROJECTED_DRR" in
    0) export DRR_RELEASE="${DRR_RELEASE:-$FRAC_DATA/releases/detector.json}" ;;
    1)
        [[ ( "$MODE" == train || "$MODE" == full-f1 ) && "$condition" == F1 ]] ||
            { echo "Projected DRR labels require an F1 training job." >&2; exit 2; }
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

check_drr_files() {
    check_files "$DRR_ROOT/drr_manifest.json"
    [[ -d "$DRR_ROOT/images" && -d "$DRR_ROOT/masks" ]] ||
        { echo "Extract the S1 DRR archive so images/ and masks/ exist in $DRR_ROOT." >&2; exit 2; }
}

check_projection_inputs() {
    check_drr_files
    if [[ -r "$PROJECTED_RELEASE_DIR/detector_projected.json" ]]; then return; fi
    if [[ "${projection_source[0]}" == --raw-root ]]; then
        [[ -d "$ribfrac_root" ]] || { echo "Missing extracted RibFrac root: $ribfrac_root" >&2; exit 2; }
        [[ -n "$(find -H "$ribfrac_root" -type f \( -name 'RibFrac*-image.nii.gz' -o -name 'RibFrac*-image.nii' \) -print -quit)" ]] ||
            { echo "Missing full RibFrac CT volumes (RibFracN-image.nii.gz) in $ribfrac_root." >&2; exit 2; }
    elif [[ -n "${RIBSEG_ARCHIVE:-}" ]]; then
        check_files "$RIBSEG_ARCHIVE"
    fi
    [[ ! -e "$PROJECTED_RELEASE_DIR" || -r "$PROJECTED_RELEASE_DIR/detector_projected.json" ]] ||
        { echo "Projected release directory exists without its manifest: $PROJECTED_RELEASE_DIR" >&2; exit 2; }
}

case "$MODE" in
    smoke) ;;
    prepare)
        [[ ! -e "$REAL_RELEASE" ]] ||
            { echo "Release already exists: $REAL_RELEASE" >&2; exit 2; }
        ;;
    prepare-drr)
        check_projection_inputs
        ;;
    train)
        if [[ "$condition" == F1 ]]; then
            check_drr_files
            check_files "$DRR_RELEASE"
        fi
        ;;
    full-f1)
        check_drr_files
        if [[ ! -e "$DRR_RELEASE" && "$DRR_RELEASE" == "$PROJECTED_RELEASE_DIR/detector_projected.json" ]]; then
            check_projection_inputs
        else
            check_files "$DRR_RELEASE"
        fi
        ;;
    *) echo "MODE must be smoke, prepare, prepare-drr, train or full-f1" >&2; exit 2 ;;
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

if [[ "$MODE" == train || "$MODE" == full-f1 ]]; then
    "$python_bin" scripts/train_fracture.py --condition "$condition" --check-gate "${drr_flags[@]}"
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p logs
    if [[ "$MODE" == train || "$MODE" == full-f1 || "$MODE" == smoke ]]; then
        "$python_bin" scripts/train_fracture.py --cache-weights
    fi
    exec sbatch "$@" scripts/run_hpc_fracture.sh
fi

prepare_projected_release() {
    local output="$PROJECTED_RELEASE_DIR/detector_projected.json"
    mkdir -p -- "$(dirname -- "$PROJECTED_RELEASE_DIR")"
    (
        flock -x 9
        if [[ ! -e "$output" ]]; then
            check_projection_inputs
            echo "FRAC-03: preparing projected DRR labels" >&2
            "$python_bin" scripts/generate_fracture_drr.py \
                "${projection_source[@]}" --s1-manifest "$DRR_ROOT/drr_manifest.json" \
                --projected-labels --threshold-mm 0 --output "$PROJECTED_RELEASE_DIR"
        fi
        check_files "$output"
    ) 9>"$PROJECTED_RELEASE_DIR.lock"
}

args=(--device cuda --condition "$condition" --sequence "${SEQ:-1}" --workers "${WORKERS:-2}")
case "${MODE:-smoke}" in
    smoke) args+=(--full-smoke) ;;
    prepare)
        exec "$python_bin" scripts/finalize_fracture_release.py \
            --output "${REAL_RELEASE:?Output release path required}" "${real_flags[@]}"
        ;;
    prepare-drr)
        prepare_projected_release
        exit
        ;;
    train|full-f1)
        if [[ "$MODE" == full-f1 ]]; then
            if [[ ! -e "$DRR_RELEASE" ]]; then
                prepare_projected_release
            fi
            check_files "$DRR_RELEASE"
            echo "FRAC-03: pretraining on DRR, then fine-tuning on X-Raydar" >&2
        fi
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
    *) echo "MODE must be smoke, prepare, prepare-drr, train or full-f1" >&2; exit 2 ;;
esac
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
if [[ -n "${END_EPOCH:-}" ]]; then args+=(--end-epoch "$END_EPOCH"); fi
exec "$python_bin" scripts/train_fracture.py "${args[@]}"
