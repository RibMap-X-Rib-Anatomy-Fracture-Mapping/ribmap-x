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

# Submit from the repository root under /datastore. Default: full-size synthetic F1.
set -Eeuo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f scripts/train_fracture.py && "$(pwd -P)" != /home/* ]] ||
    { echo "Submit from the repository under /datastore." >&2; exit 2; }
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="${TORCH_HOME:-$PWD/../.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PWD/../.cache}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-$PWD/../envs/ribmapx/bin/python}"
[[ -x "$python_bin" ]] || { echo "Set PYTHON_BIN to the HPC environment Python." >&2; exit 2; }
condition="${CONDITION:-F1}"
args=(--device cuda --condition "$condition" --sequence "${SEQ:-1}" --workers "${WORKERS:-2}")
case "${MODE:-smoke}" in
    smoke) args+=(--full-smoke) ;;
    prepare)
        exec "$python_bin" scripts/finalize_fracture_release.py \
            --bundle "${BUNDLE:?FRAC-01 bundle required}" \
            --review "${REVIEW_DECISIONS:?Completed reader decisions required}" \
            --download-source "${REAL_SOURCE:-kaggle}" \
            --output "${REAL_RELEASE:?Output release path required}"
        ;;
    train)
        "$python_bin" scripts/train_fracture.py --condition "$condition" --check-gate
        args+=(--bundle "${BUNDLE:?FRAC-01 bundle required}"
               --real-release "${REAL_RELEASE:?Reviewed real JSON required}")
        case "${REAL_SOURCE:-disk}" in
            disk) args+=(--real-root "${REAL_ROOT:?Original DICOM directory required}") ;;
            physionet) args+=(--stage-physionet) ;;
            kaggle) args+=(--stage-kaggle) ;;
            *) echo "REAL_SOURCE must be disk, physionet or kaggle" >&2; exit 2 ;;
        esac
        if [[ "$condition" == F1 ]]; then
            args+=(--drr-root "${DRR_ROOT:?S1 directory required}"
                   --drr-release "${DRR_RELEASE:?Reviewed detector.json required}")
        fi
        ;;
    *) echo "MODE must be smoke, prepare or train" >&2; exit 2 ;;
esac
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
if [[ -n "${END_EPOCH:-}" ]]; then args+=(--end-epoch "$END_EPOCH"); fi
exec "$python_bin" scripts/train_fracture.py "${args[@]}"
