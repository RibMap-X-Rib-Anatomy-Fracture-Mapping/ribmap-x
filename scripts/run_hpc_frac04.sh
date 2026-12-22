#!/usr/bin/env bash
#SBATCH --job-name=ribmapx_frac04
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/datastore/khanhnd/vixray/logs/frac04-%j.out
#SBATCH --error=/datastore/khanhnd/vixray/logs/frac04-%j.err

# Strictly follows Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx & HPC_CHECKLIST.md:
# - Never execute Python or dataset downloads on the login node.
# - Use minimal partition (small, 1g.18gb) sufficient for inference & evaluation.
# - Absolute paths under /datastore (sbatch copies scripts into /var/spool/slurmd).
# - All caches & ephemeral X-Raydar PNG staging stay outside /home (10 GB quota).
# - Respect >= 1 hour cooldown between sbatch submissions and <= 3 concurrent jobs.

set -Eeuo pipefail
umask 077

PROJECT_ROOT="${PROJECT_ROOT:-/datastore/khanhnd/vixray}"
REPO_DIR="${REPO_DIR:-$PROJECT_ROOT/ribmap-x-frac}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/frac04_${SLURM_JOB_ID:-local}}"
MODE="${MODE:-dev}"  # dev (DRR + X-Raydar val) | test (one-shot test) | final (DRR pretrain diagnostic + one-shot test)

# Guards against running inside /home or missing repository files.
[[ "$PROJECT_ROOT" != /home/* && -f "$REPO_DIR/scripts/evaluate_frac04.py" ]] || {
    echo "ERROR: Invalid PROJECT_ROOT=$PROJECT_ROOT or REPO_DIR=$REPO_DIR" >&2
    exit 2
}

cd "$REPO_DIR"
mkdir -p "$PROJECT_ROOT/logs" "$OUTPUT_DIR" "$PROJECT_ROOT/.cache"

export PYTHONUTF8=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="${TORCH_HOME:-$PROJECT_ROOT/.cache/torch}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/hf}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_ROOT/.cache/pip}"
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

# Activate verified conda/venv environment under /datastore (matches run_hpc_fracture.sh).
python_ready() {
    "$1" -c "import cv2, pydicom, requests, segmentation_models_pytorch, torch, torchvision, yaml; from PIL import Image; assert torch.cuda.is_available()" >/dev/null 2>&1
}
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    for cand in \
        "$PROJECT_ROOT/envs/frac03/bin/python" \
        "$PROJECT_ROOT/.venvs/frac03/bin/python" \
        "$PROJECT_ROOT/venv/bin/python" \
        "$(command -v python3 || true)"; do
        if [[ -n "$cand" && -x "$cand" ]] && python_ready "$cand"; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] && python_ready "$PYTHON_BIN" || {
    echo "ERROR: No ready CUDA Python env found (need cv2, PIL, pydicom, requests, smp, torch+cuda, torchvision, yaml)." >&2
    exit 2
}

# Locked checkpoints and manifests under /datastore.
SEG_MODEL="${SEG_MODEL:-SEG-S1}"
SEG_CKPT="${SEG_CKPT:-$PROJECT_ROOT/ribmap-x-s1/models/checkpoints/SEG-S1-42-001_finetune_best.pt}"
SEG_PRETRAIN_CKPT="${SEG_PRETRAIN_CKPT:-$PROJECT_ROOT/ribmap-x-s1/models/checkpoints/SEG-S1-42-001_pretrain_best.pt}"
DET_F0_CKPT="${DET_F0_CKPT:-$PROJECT_ROOT/ribmap-x-frac/experiments/runs/XRAYDAR-DET-F0-42-001/finetune/best.pt}"
DET_F1_CKPT="${DET_F1_CKPT:-$PROJECT_ROOT/ribmap-x-frac/experiments/runs/XRAYDAR-DET-F1-PROJECTED-42-001/finetune/best.pt}"
DRR_ROOT="${DRR_ROOT:-$PROJECT_ROOT/data/drr_pa_v1}"
DRR_PROJECTED_MANIFEST="${DRR_PROJECTED_MANIFEST:-$PROJECT_ROOT/data/fracture/releases/drr_projected/detector_projected.json}"
XRAYDAR_MANIFEST="${XRAYDAR_MANIFEST:-$PROJECT_ROOT/data/fracture/releases/xraydar_v1.json}"

for req in "$SEG_CKPT" "$DET_F0_CKPT" "$DET_F1_CKPT" "$XRAYDAR_MANIFEST"; do
    [[ -r "$req" ]] || { echo "ERROR: Missing required file: $req" >&2; exit 2; }
done

SCRATCH_BASE="${SLURM_TMPDIR:-/tmp}/${USER:-user}/ribmapx_frac04_${SLURM_JOB_ID:-$$}"
mkdir -p "$SCRATCH_BASE"
cleanup() {
    rm -rf "$SCRATCH_BASE"
}
trap cleanup EXIT

nvidia-smi || true
echo "FRAC-04 job=${SLURM_JOB_ID:-local} mode=$MODE python=$PYTHON_BIN output=$OUTPUT_DIR"

if [[ "$MODE" == "dev" ]]; then
    for req in "$DRR_ROOT/drr_manifest.json" "$DRR_PROJECTED_MANIFEST"; do
        [[ -r "$req" ]] || { echo "ERROR: Missing DRR input: $req" >&2; exit 2; }
    done

    echo "=== [1/2] DRR Association Evaluation (GT+GT, GT+Pred, Pred+Pred) ==="
    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode drr \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/drr_f0" \
        --device cuda \
        --seg-model "$SEG_MODEL" \
        --seg-checkpoint "$SEG_CKPT" \
        --det-model F0 \
        --det-checkpoint "$DET_F0_CKPT" \
        --drr-root "$DRR_ROOT" \
        --drr-projected-manifest "$DRR_PROJECTED_MANIFEST" \
        --partition val

    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode drr \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/drr_f1_projected" \
        --device cuda \
        --seg-model "$SEG_MODEL" \
        --seg-checkpoint "$SEG_CKPT" \
        --det-model F1-PROJECTED \
        --det-checkpoint "$DET_F1_CKPT" \
        --drr-root "$DRR_ROOT" \
        --drr-projected-manifest "$DRR_PROJECTED_MANIFEST" \
        --partition val

    echo "=== [2/2] X-Raydar Validation (149 images, staging to scratch) ==="
    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode xraydar-val \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/xraydar_val" \
        --device cuda \
        --seg-model "$SEG_MODEL" \
        --seg-checkpoint "$SEG_CKPT" \
        --det-checkpoint-spec "F0=$DET_F0_CKPT" \
        --det-checkpoint-spec "F1-PROJECTED=$DET_F1_CKPT" \
        --xraydar-manifest "$XRAYDAR_MANIFEST" \
        --real-root "$SCRATCH_BASE/xraydar_val" \
        --stage-xraydar \
        --workers 4
elif [[ "$MODE" == "final" ]]; then
    LOCKED_CONFIG="${LOCKED_CONFIG:-$REPO_DIR/configs/association/xraydar_val_locked_v1.json}"
    for req in "$LOCKED_CONFIG" "$SEG_PRETRAIN_CKPT" "$DRR_ROOT/drr_manifest.json" "$DRR_PROJECTED_MANIFEST"; do
        [[ -r "$req" ]] || { echo "ERROR: Missing input for MODE=final: $req" >&2; exit 2; }
    done
    TEST_ANN_FLAGS=(--stage-test-annotations)
    if [[ -n "${TEST_ANNOTATIONS:-}" ]]; then
        [[ -r "$TEST_ANNOTATIONS" ]] || { echo "ERROR: Unreadable TEST_ANNOTATIONS" >&2; exit 2; }
        TEST_ANN_FLAGS=(--test-annotations "$TEST_ANNOTATIONS")
    fi

    echo "=== [1/2] DRR Domain-Shift Diagnostic (SEG-S1-PRETRAIN, pre-VinDr fine-tune) ==="
    F0_LOCKED_THR="$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["detectors"]["F0"]["operating_score_val_fp_0.5"])' "$LOCKED_CONFIG")"
    F1_LOCKED_THR="$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["detectors"]["F1-PROJECTED"]["operating_score_val_fp_0.5"])' "$LOCKED_CONFIG")"
    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode drr \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/drr_pretrain_diag_f0" \
        --device cuda \
        --seg-model SEG-S1-PRETRAIN \
        --seg-checkpoint "$SEG_PRETRAIN_CKPT" \
        --det-model F0 \
        --det-checkpoint "$DET_F0_CKPT" \
        --det-score-threshold "$F0_LOCKED_THR" \
        --drr-root "$DRR_ROOT" \
        --drr-projected-manifest "$DRR_PROJECTED_MANIFEST" \
        --partition val

    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode drr \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/drr_pretrain_diag_f1_projected" \
        --device cuda \
        --seg-model SEG-S1-PRETRAIN \
        --seg-checkpoint "$SEG_PRETRAIN_CKPT" \
        --det-model F1-PROJECTED \
        --det-checkpoint "$DET_F1_CKPT" \
        --det-score-threshold "$F1_LOCKED_THR" \
        --drr-root "$DRR_ROOT" \
        --drr-projected-manifest "$DRR_PROJECTED_MANIFEST" \
        --partition val

    echo "=== [2/2] ONE-SHOT Reserved X-Raydar Test (188 images, locked val config) ==="
    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode xraydar-test \
        --unlock-test \
        --locked-config "$LOCKED_CONFIG" \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/xraydar_test" \
        --device cuda \
        --seg-model "$SEG_MODEL" \
        --seg-checkpoint "$SEG_CKPT" \
        --det-checkpoint-spec "F0=$DET_F0_CKPT" \
        --det-checkpoint-spec "F1-PROJECTED=$DET_F1_CKPT" \
        --xraydar-manifest "$XRAYDAR_MANIFEST" \
        --real-root "$SCRATCH_BASE/xraydar_test" \
        --stage-xraydar \
        --workers 4 \
        "${TEST_ANN_FLAGS[@]}"
elif [[ "$MODE" == "test" ]]; then
    LOCKED_CONFIG="${LOCKED_CONFIG:?ERROR: Set LOCKED_CONFIG to frozen validation JSON}"
    [[ -r "$LOCKED_CONFIG" ]] || { echo "ERROR: Unreadable LOCKED_CONFIG: $LOCKED_CONFIG" >&2; exit 2; }
    TEST_ANN_FLAGS=(--stage-test-annotations)
    if [[ -n "${TEST_ANNOTATIONS:-}" ]]; then
        [[ -r "$TEST_ANNOTATIONS" ]] || { echo "ERROR: Unreadable TEST_ANNOTATIONS" >&2; exit 2; }
        TEST_ANN_FLAGS=(--test-annotations "$TEST_ANNOTATIONS")
    fi
    echo "=== ONE-SHOT Reserved X-Raydar Test (188 images) ==="
    "$PYTHON_BIN" "$REPO_DIR/scripts/evaluate_frac04.py" \
        --mode xraydar-test \
        --unlock-test \
        --locked-config "$LOCKED_CONFIG" \
        --config "$REPO_DIR/configs/association/frac04.yaml" \
        --output-dir "$OUTPUT_DIR/xraydar_test" \
        --device cuda \
        --seg-model "$SEG_MODEL" \
        --seg-checkpoint "$SEG_CKPT" \
        --det-checkpoint-spec "F0=$DET_F0_CKPT" \
        --det-checkpoint-spec "F1-PROJECTED=$DET_F1_CKPT" \
        --xraydar-manifest "$XRAYDAR_MANIFEST" \
        --real-root "$SCRATCH_BASE/xraydar_test" \
        --stage-xraydar \
        --workers 4 \
        "${TEST_ANN_FLAGS[@]}"
else
    echo "ERROR: MODE must be 'dev', 'test', or 'final', got '$MODE'" >&2
    exit 2
fi

echo "FRAC-04 finished cleanly. Backup $OUTPUT_DIR to local storage."
