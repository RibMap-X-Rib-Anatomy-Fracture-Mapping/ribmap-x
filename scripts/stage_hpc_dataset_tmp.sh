#!/bin/bash
# ==============================================================================
# RibMap-X: Ephemeral Compute-Node Local Temp Staging Utility (UIT-HPC)
# Stages datasets into $SLURM_TMPDIR / /tmp for a single Slurm job so shared
# /datastore/ stays clean (0 GB raw CTs, 0 GB orphaned node temp).
#
# Modes:
#   check-net     Verify outbound HTTPS connectivity to HuggingFace & Zenodo
#   ribseg-labels Stage ~580 MiB ribseg_v2.zip + errata CSV into node temp
#   ribseg-full   Stage all ~78 GB RibFrac ZIPs + ribseg_v2.zip into node temp
#   drr-archive   Stage & extract ~215 MB PA DRR archive + optional SHA-256 verify
#   vindr         Stage & ZIP-verify VinDr Data.zip + Annotations.zip into node temp
#   cleanup       Safely remove an ephemeral node-temp staging directory
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE=""
DEST=""
MIN_FREE_MB=""
ALLOW_PERSISTENT=0
SOURCE=""
IMAGES_SOURCE=""
ANNOTATIONS_SOURCE=""
SPLIT_MANIFEST=""
VERIFY_CHECKSUMS=0

usage() {
    cat <<'EOF'
Usage: bash scripts/stage_hpc_dataset_tmp.sh --mode <mode> [options]

Modes:
  check-net      Check outbound HTTPS access (huggingface.co, zenodo.org)
  ribseg-labels  Stage ribseg_v2.zip (~580 MiB) + errata CSV into node temp
  ribseg-full    Stage full RibFrac + RibSeg v2 (~78 GB) into node temp
  drr-archive    Stage & extract PA DRR archive (.tar.gz/.tgz/.tar/.zip)
  vindr          Stage & verify VinDr-RibCXR Data.zip + Annotations.zip
  cleanup        Safely delete ephemeral node-temp directory

Options:
  --dest <path>               Target directory (default: $SLURM_TMPDIR/ribmapx_...)
  --min-free-mb <N>           Minimum required free MB on destination filesystem
  --allow-persistent          Allow /home/* or /datastore/* as --dest (not recommended)
  --source <uri|path>         Source for drr-archive (local, http(s)://, gdrive:<id>, rclone:<remote:path>)
  --images-source <uri|path>  Source for VinDr Data.zip
  --annotations-source <uri>  Source for VinDr Annotations.zip
  --split-manifest <path>     Frozen split JSON for drr-archive --verify-checksums
  --verify-checksums          Run render_drr_dataset.py --verify-manifest --verify-checksums
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:?Missing value for --mode}"
            shift 2
            ;;
        --dest)
            DEST="${2:?Missing value for --dest}"
            shift 2
            ;;
        --min-free-mb)
            MIN_FREE_MB="${2:?Missing value for --min-free-mb}"
            shift 2
            ;;
        --allow-persistent)
            ALLOW_PERSISTENT=1
            shift
            ;;
        --source)
            SOURCE="${2:?Missing value for --source}"
            shift 2
            ;;
        --images-source)
            IMAGES_SOURCE="${2:?Missing value for --images-source}"
            shift 2
            ;;
        --annotations-source)
            ANNOTATIONS_SOURCE="${2:?Missing value for --annotations-source}"
            shift 2
            ;;
        --split-manifest)
            SPLIT_MANIFEST="${2:?Missing value for --split-manifest}"
            shift 2
            ;;
        --verify-checksums)
            VERIFY_CHECKSUMS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "${MODE}" ]]; then
    echo "ERROR: --mode is required." >&2
    usage >&2
    exit 1
fi

resolve_python() {
    local candidate
    for candidate in \
        "$(command -v python3 2>/dev/null || true)" \
        "$(command -v python 2>/dev/null || true)" \
        "${PROJECT_DIR}/.venv/Scripts/python.exe" \
        "${PROJECT_DIR}/.venv/bin/python"; do
        if [[ -n "${candidate}" ]] && "${candidate}" -c "import numpy, nibabel, yaml" &> /dev/null; then
            echo "${candidate}"
            return 0
        fi
    done
    for candidate in \
        "$(command -v python3 2>/dev/null || true)" \
        "$(command -v python 2>/dev/null || true)" \
        "${PROJECT_DIR}/.venv/Scripts/python.exe" \
        "${PROJECT_DIR}/.venv/bin/python"; do
        if [[ -n "${candidate}" ]] && "${candidate}" -c "import sys" &> /dev/null; then
            echo "${candidate}"
            return 0
        fi
    done
    echo "ERROR: Could not locate a working python3/python executable." >&2
    return 1
}

default_dest() {
    local tmp_root="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
    echo "${tmp_root}/ribmapx_${USER:-user}_${SLURM_JOB_ID:-$$}"
}

guard_ephemeral_dest() {
    local target="$1"
    local resolved
    resolved="$(realpath -m "${target}" 2>/dev/null || echo "${target}")"
    if [[ "${ALLOW_PERSISTENT}" -eq 0 ]]; then
        if [[ "${target}" == /home/* || "${resolved}" == /home/* || "${target}" == /datastore/* || "${resolved}" == /datastore/* ]]; then
            echo "ERROR: Refusing to stage ephemeral dataset into persistent path '${target}'." >&2
            echo "Use compute-node temp (\$SLURM_TMPDIR or /tmp) or pass --allow-persistent explicitly." >&2
            exit 1
        fi
    fi
}

check_free_space_mb() {
    local target="$1"
    local req_mb="$2"
    mkdir -p "${target}"
    local avail_mb
    avail_mb="$(df -Pm "${target}" | awk 'NR==2 {print $4}')"
    if ! [[ "${avail_mb}" =~ ^[0-9]+$ ]]; then
        echo "WARNING: Could not parse free disk space for ${target}; continuing cautiously." >&2
        return 0
    fi
    if (( avail_mb < req_mb )); then
        echo "ERROR: Insufficient free space on '${target}': available=${avail_mb} MB < required=${req_mb} MB." >&2
        exit 1
    fi
    echo "[preflight] Free space at ${target}: ${avail_mb} MB (required >= ${req_mb} MB)"
}

check_outbound_net() {
    local host_ok=1
    for url in "https://huggingface.co" "https://zenodo.org"; do
        if curl -4 -fsIL --connect-timeout 10 --max-time 20 -A "ribmapx-stage/1.0" "${url}" > /dev/null; then
            echo "[net] OK: ${url} reachable"
        else
            echo "[net] FAILED: ${url} unreachable from $(hostname)" >&2
            host_ok=0
        fi
    done
    if [[ "${host_ok}" -eq 0 ]]; then
        echo "ERROR: Compute node $(hostname) lacks outbound HTTPS access to Hugging Face / Zenodo." >&2
        echo "Actionable fallback for air-gapped compute nodes:" >&2
        echo "  1) Stage datasets on login/DTN or Google Colab -> /datastore/\$USER/vixray/data/ (or DRR archive only ~215 MB)" >&2
        echo "  2) Re-run with DATA_MODE=local_datastore (for raw ZIPs) or stage DRR archive via --mode drr-archive." >&2
        exit 1
    fi
}

fetch_asset() {
    local src="$1"
    local dst_file="$2"
    mkdir -p "$(dirname "${dst_file}")"
    if [[ "${src}" == http://* || "${src}" == https://* ]]; then
        echo "[fetch] Downloading ${src} -> ${dst_file}"
        curl -4 -fL --connect-timeout 15 --retry 3 --retry-delay 2 -C - -A "ribmapx-stage/1.0" "${src}" -o "${dst_file}"
    elif [[ "${src}" == gdrive:* ]]; then
        local file_id="${src#gdrive:}"
        if [[ -z "${file_id}" ]]; then
            echo "ERROR: Empty Google Drive file ID in '${src}'." >&2
            exit 1
        fi
        local gdrive_ok=0
        if curl -4 -fL --connect-timeout 15 --retry 3 --retry-delay 2 -A "ribmapx-stage/1.0" \
            "https://drive.usercontent.google.com/download?id=${file_id}&export=download&confirm=t" \
            -o "${dst_file}"; then
            if [[ -s "${dst_file}" ]] && ! head -c 512 "${dst_file}" 2>/dev/null | grep -qiE '<html|<!doctype'; then
                gdrive_ok=1
            else
                echo "[fetch] curl received Google Drive HTML interstitial; falling back to gdown..." >&2
                rm -f -- "${dst_file}"
            fi
        fi
        if [[ "${gdrive_ok}" -eq 0 ]]; then
            if command -v gdown &> /dev/null; then
                gdown "${file_id}" -O "${dst_file}"
            elif "${PY_BIN:-python3}" -c "import gdown" &> /dev/null; then
                "${PY_BIN:-python3}" -m gdown "${file_id}" -O "${dst_file}"
            else
                echo "ERROR: Google Drive download failed and gdown is not installed (run: pip install gdown)." >&2
                exit 1
            fi
        fi
    elif [[ "${src}" == rclone:* ]]; then
        local remote_src="${src#rclone:}"
        if ! command -v rclone &> /dev/null; then
            echo "ERROR: rclone is not installed for '${src}'." >&2
            exit 1
        fi
        rclone copyto "${remote_src}" "${dst_file}" --progress
    elif [[ -f "${src}" ]]; then
        cp -f "${src}" "${dst_file}"
    else
        echo "ERROR: Source not found or unsupported URI scheme: ${src}" >&2
        exit 1
    fi
}

verify_zip_file() {
    local zpath="$1"
    local py_bin="$2"
    "${py_bin}" - "${zpath}" <<'PY'
import sys, zipfile
path = sys.argv[1]
with zipfile.ZipFile(path) as zf:
    bad = zf.testzip()
    if bad is not None:
        raise SystemExit(f"Corrupted ZIP member {bad!r} in {path}")
    if not zf.namelist():
        raise SystemExit(f"Empty ZIP archive: {path}")
print(f"[OK] Verified ZIP integrity: {path} ({len(zf.namelist())} entries)")
PY
}

safe_cleanup() {
    local target="$1"
    if [[ -z "${target}" ]]; then
        echo "ERROR: Refusing cleanup on empty path." >&2
        exit 1
    fi
    local resolved
    resolved="$(realpath -m "${target}" 2>/dev/null || echo "${target}")"
    local tmp_prefix="${SLURM_TMPDIR:-/tmp}"
    if [[ "${resolved}" == "/" || "${resolved}" == "/tmp" || "${resolved}" == "${HOME:-/nonexistent}" || "${resolved}" == "${tmp_prefix}" ]]; then
        echo "ERROR: Refusing cleanup on protected root/temp directory '${resolved}'." >&2
        exit 1
    fi
    if [[ "${resolved}" != "${tmp_prefix}/"* && "${resolved}" != "/tmp/"* && "${resolved}" != *"ribmapx_"* ]]; then
        echo "ERROR: Refusing cleanup outside node temp / ribmapx_* directory: '${resolved}'." >&2
        exit 1
    fi
    if [[ -e "${resolved}" ]]; then
        rm -rf -- "${resolved}"
        echo "[cleanup] Removed ephemeral staging dir: ${resolved}"
    fi
}

case "${MODE}" in
    check-net)
        check_outbound_net
        ;;
    ribseg-labels)
        DEST="${DEST:-$(default_dest)}"
        guard_ephemeral_dest "${DEST}"
        check_free_space_mb "${DEST}" "${MIN_FREE_MB:-2048}"
        check_outbound_net
        bash "${SCRIPT_DIR}/fetch_ribseg_cloud.sh" --target "${DEST}" --labels-only
        ;;
    ribseg-full)
        DEST="${DEST:-$(default_dest)}"
        guard_ephemeral_dest "${DEST}"
        check_free_space_mb "${DEST}" "${MIN_FREE_MB:-92160}"
        check_outbound_net
        bash "${SCRIPT_DIR}/fetch_ribseg_cloud.sh" --target "${DEST}"
        ;;
    drr-archive)
        if [[ -z "${SOURCE}" ]]; then
            echo "ERROR: --source is required for --mode drr-archive." >&2
            exit 1
        fi
        DEST="${DEST:-$(default_dest)}"
        guard_ephemeral_dest "${DEST}"
        check_free_space_mb "${DEST}" "${MIN_FREE_MB:-2048}"
        PY_BIN="$(resolve_python)"

        STAGE_ROOT="${DEST}/drr_pa_v1"
        mkdir -p "${STAGE_ROOT}"

        if [[ -d "${SOURCE}" ]]; then
            cp -a "${SOURCE}/." "${STAGE_ROOT}/"
        else
            ARCHIVE_NAME="$(basename "${SOURCE%%\?*}")"
            case "${ARCHIVE_NAME}" in
                *.tar.gz|*.tgz|*.tar|*.zip) ;;
                *) ARCHIVE_NAME="drr_archive.tar.gz" ;;
            esac
            ARCHIVE_LOCAL="${DEST}/${ARCHIVE_NAME}"
            fetch_asset "${SOURCE}" "${ARCHIVE_LOCAL}"
            case "${ARCHIVE_LOCAL}" in
                *.tar.gz|*.tgz)
                    tar -xzf "${ARCHIVE_LOCAL}" -C "${STAGE_ROOT}"
                    ;;
                *.tar)
                    tar -xf "${ARCHIVE_LOCAL}" -C "${STAGE_ROOT}"
                    ;;
                *.zip)
                    "${PY_BIN}" - "${ARCHIVE_LOCAL}" "${STAGE_ROOT}" <<'PY'
import sys, zipfile
from pathlib import Path
zpath, out_dir = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
with zipfile.ZipFile(zpath) as zf:
    for info in zf.infolist():
        target = (out_dir / info.filename).resolve()
        if not target.is_relative_to(out_dir):
            raise ValueError(f"Unsafe ZIP member escapes staging dir: {info.filename!r}")
    zf.extractall(out_dir)
PY
                    ;;
                *)
                    echo "ERROR: Unsupported DRR archive format: ${ARCHIVE_LOCAL}" >&2
                    exit 1
                    ;;
            esac
            rm -f -- "${ARCHIVE_LOCAL}"
        fi

        MANIFEST_PATH=""
        if [[ -f "${STAGE_ROOT}/drr_manifest.json" ]]; then
            MANIFEST_PATH="${STAGE_ROOT}/drr_manifest.json"
        else
            MANIFEST_PATH="$(find "${STAGE_ROOT}" -maxdepth 2 -name "drr_manifest.json" | head -n 1 || true)"
        fi
        if [[ -z "${MANIFEST_PATH}" || ! -f "${MANIFEST_PATH}" ]]; then
            echo "ERROR: drr_manifest.json not found inside staged DRR directory ${STAGE_ROOT}." >&2
            exit 1
        fi
        echo "[OK] Staged DRR manifest: ${MANIFEST_PATH}"

        if [[ "${VERIFY_CHECKSUMS}" -eq 1 ]]; then
            VERIFY_ARGS=(--verify-manifest "${MANIFEST_PATH}" --verify-checksums)
            if [[ -n "${SPLIT_MANIFEST}" ]]; then
                VERIFY_ARGS+=(--split-manifest "${SPLIT_MANIFEST}")
            fi
            "${PY_BIN}" "${PROJECT_DIR}/scripts/render_drr_dataset.py" "${VERIFY_ARGS[@]}"
        fi
        ;;
    vindr)
        if [[ -z "${IMAGES_SOURCE}" || -z "${ANNOTATIONS_SOURCE}" ]]; then
            echo "ERROR: --images-source and --annotations-source are required for --mode vindr." >&2
            exit 1
        fi
        DEST="${DEST:-$(default_dest)}"
        guard_ephemeral_dest "${DEST}"
        check_free_space_mb "${DEST}" "${MIN_FREE_MB:-5120}"
        PY_BIN="$(resolve_python)"

        VINDR_DIR="${DEST}/vindr"
        mkdir -p "${VINDR_DIR}"
        fetch_asset "${IMAGES_SOURCE}" "${VINDR_DIR}/Data.zip"
        fetch_asset "${ANNOTATIONS_SOURCE}" "${VINDR_DIR}/Annotations.zip"
        verify_zip_file "${VINDR_DIR}/Data.zip" "${PY_BIN}"
        verify_zip_file "${VINDR_DIR}/Annotations.zip" "${PY_BIN}"
        echo "[OK] Staged VinDr-RibCXR ZIPs at ${VINDR_DIR}"
        ;;
    cleanup)
        if [[ -z "${DEST}" ]]; then
            echo "ERROR: --dest is required for --mode cleanup." >&2
            exit 1
        fi
        safe_cleanup "${DEST}"
        ;;
    *)
        echo "ERROR: Unknown --mode '${MODE}'." >&2
        usage >&2
        exit 1
        ;;
esac
