#!/usr/bin/env bash
set -euo pipefail

# One-command clean-environment setup, HF verification, and launch for RibMap-X (Linux/macOS).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEVICE="auto"
TORCH_CUDA="auto"
PORT="8765"
HOST_ADDR="127.0.0.1"
SEG_MODEL="SEG-S1"
DET_MODEL="F1-PROJECTED"
SCORE_MODE="default"
VENV_DIR="${REPO_ROOT}/.venv-runtime"
CACHE_DIR=""
PREPARE_ONLY=0
OFFLINE=0
FETCH_SAMPLE=1
OPEN_BROWSER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --torch-cuda) TORCH_CUDA="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST_ADDR="$2"; shift 2 ;;
    --seg-model) SEG_MODEL="$2"; shift 2 ;;
    --det-model) DET_MODEL="$2"; shift 2 ;;
    --score-mode) SCORE_MODE="$2"; shift 2 ;;
    --venv-dir) VENV_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --offline) OFFLINE=1; shift ;;
    --no-fetch-sample) FETCH_SAMPLE=0; shift ;;
    --open-browser) OPEN_BROWSER=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: scripts/run_app.sh [OPTIONS]
  --device auto|cpu|cuda        Inference device (default: auto)
  --torch-cuda auto|cu128|cu124|cu121|cpu
  --port PORT                   Local port (default: 8765)
  --host HOST                   Bind host (default: 127.0.0.1)
  --seg-model SEG-S1|SEG-S0|none
  --det-model F1-PROJECTED|F0|none
  --score-mode default|val_fp_0.5
  --venv-dir DIR                Runtime venv location (default: .venv-runtime)
  --cache-dir DIR               Optional HF cache directory
  --prepare-only                Verify env/models and exit
  --offline                     Disable HF network downloads
  --no-fetch-sample             Skip downloading CC0 sample film
  --open-browser                Open browser once /api/health returns 200
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "${TORCH_CUDA}" == "auto" ]]; then
  if [[ "${DEVICE}" == "cpu" ]]; then
    TORCH_CUDA="cpu"
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    TORCH_CUDA="cu128"
  else
    TORCH_CUDA="cpu"
  fi
fi

if [[ "${TORCH_CUDA}" == "cpu" ]]; then
  TORCH_INDEX="https://download.pytorch.org/whl/cpu"
else
  TORCH_INDEX="https://download.pytorch.org/whl/${TORCH_CUDA}"
fi

VENV_PY="${VENV_DIR}/bin/python"
echo "[RibMap-X] Root: ${REPO_ROOT}"
echo "[RibMap-X] Runtime venv: ${VENV_DIR} (PyTorch wheels: ${TORCH_CUDA})"

if [[ ! -x "${VENV_PY}" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "${VENV_DIR}"
  elif command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv "${VENV_DIR}"
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi

REQ_FILE="${REPO_ROOT}/requirements_runtime.txt"
STAMP_FILE="${VENV_DIR}/.ribmapx_runtime_installed"
if command -v sha256sum >/dev/null 2>&1; then
  REQ_HASH="$(sha256sum "${REQ_FILE}" | awk '{print $1}')"
else
  REQ_HASH="$(shasum -a 256 "${REQ_FILE}" | awk '{print $1}')"
fi
WANT_STAMP="${TORCH_CUDA}|${REQ_HASH}"
CUR_STAMP="$(cat "${STAMP_FILE}" 2>/dev/null || true)"

if [[ "${CUR_STAMP}" != "${WANT_STAMP}" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_PY}" torch torchvision --index-url "${TORCH_INDEX}"
    uv pip install --python "${VENV_PY}" -r "${REQ_FILE}"
    uv pip install --python "${VENV_PY}" --no-deps -e "${REPO_ROOT}"
  else
    "${VENV_PY}" -m pip install --upgrade pip
    "${VENV_PY}" -m pip install torch torchvision --index-url "${TORCH_INDEX}"
    "${VENV_PY}" -m pip install -r "${REQ_FILE}"
    "${VENV_PY}" -m pip install --no-deps -e "${REPO_ROOT}"
  fi
  printf '%s' "${WANT_STAMP}" > "${STAMP_FILE}"
else
  echo "[RibMap-X] Runtime environment already matches requirements (${TORCH_CUDA})."
fi

ARGS=(
  "${REPO_ROOT}/scripts/bootstrap_app.py"
  --host "${HOST_ADDR}"
  --port "${PORT}"
  --device "${DEVICE}"
  --seg-model "${SEG_MODEL}"
  --det-model "${DET_MODEL}"
  --score-mode "${SCORE_MODE}"
)
[[ -n "${CACHE_DIR}" ]] && ARGS+=(--cache-dir "${CACHE_DIR}")
[[ "${FETCH_SAMPLE}" -eq 1 ]] && ARGS+=(--fetch-sample)
[[ "${OFFLINE}" -eq 1 ]] && ARGS+=(--offline)
[[ "${PREPARE_ONLY}" -eq 1 ]] && ARGS+=(--prepare-only)
[[ "${OPEN_BROWSER}" -eq 1 ]] && ARGS+=(--open-browser)

export RIBMAPX_HOME="${REPO_ROOT}"
export PYTHONUTF8=1
exec "${VENV_PY}" "${ARGS[@]}"
