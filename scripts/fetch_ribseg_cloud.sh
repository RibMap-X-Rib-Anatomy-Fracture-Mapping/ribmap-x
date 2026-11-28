#!/bin/bash
# ==============================================================================
# RibMap-X: Direct Cloud / UIT-HPC Fetcher for RibSeg v2 + RibFrac CT Dataset
# Downloads directly onto HPC /datastore/ (or Colab/Drive) with resume & MD5 check.
# NEVER unpacks 78 GB of ZIPs: ribseg_data.py reads .nii.gz directly from .zip!
#
# License: RibFrac & RibSeg v2 are CC BY-NC 4.0 (Non-Commercial Research Only).
# Usage:
#   bash scripts/fetch_ribseg_cloud.sh --target /datastore/$USER/vixray/data/ribseg_v2
#   bash scripts/fetch_ribseg_cloud.sh --target /content/drive/MyDrive/ribmapx_data --labels-only
#   bash scripts/fetch_ribseg_cloud.sh --target /datastore/$USER/vixray/data/ribseg_v2 --subset val
# ==============================================================================

set -euo pipefail

TARGET_DIR=""
LABELS_ONLY=0
SUBSET="all"  # all | val | train1 | train2 | test

DATASTORE_ROOT="${RIBMAPX_DATASTORE_ROOT:-/datastore}"
while [[ "${DATASTORE_ROOT}" == */ && "${DATASTORE_ROOT}" != "/" ]]; do
    DATASTORE_ROOT="${DATASTORE_ROOT%/}"
done
if [[ -d "${DATASTORE_ROOT}" ]]; then
    DATASTORE_ROOT="$(cd "${DATASTORE_ROOT}" && pwd -P)"
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "ERROR: --target requires a non-empty path argument." >&2
                exit 1
            fi
            TARGET_DIR="$2"
            shift 2
            ;;
        --labels-only)
            LABELS_ONLY=1
            shift
            ;;
        --subset)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "ERROR: --subset requires a value (all | train1 | train2 | val | test)." >&2
                exit 1
            fi
            SUBSET="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${SUBSET}" in
    all|train1|train2|val|test) ;;
    *)
        echo "ERROR: Unknown --subset '${SUBSET}'. Use: all | train1 | train2 | val | test" >&2
        exit 1
        ;;
esac

is_writable_vixray() {
    local vdir="$1"
    [[ -d "${vdir}" ]] && {
        [[ -w "${vdir}" ]] \
            || [[ -d "${vdir}/data" && -w "${vdir}/data" ]] \
            || [[ -d "${vdir}/data/ribseg_v2" && -w "${vdir}/data/ribseg_v2" ]]
    }
}

resolve_vixray_from_project() {
    local pdir="$1"
    [[ -n "${pdir}" && -d "${pdir}" ]] || return 1
    local norm_pdir parent_dir ds_prefix
    norm_pdir="$(cd "${pdir}" && pwd -P)"
    parent_dir="$(cd "${norm_pdir}/.." && pwd -P)"
    ds_prefix="${DATASTORE_ROOT%/}"
    if [[ "$(basename "${norm_pdir}")" == "vixray" && "${norm_pdir}" == "${ds_prefix}"/* ]] && is_writable_vixray "${norm_pdir}"; then
        echo "${norm_pdir}"
        return 0
    elif [[ "$(basename "${parent_dir}")" == "vixray" && "${parent_dir}" == "${ds_prefix}"/* ]] && is_writable_vixray "${parent_dir}"; then
        echo "${parent_dir}"
        return 0
    fi
    return 1
}

resolve_vixray_from_context() {
    local base_dir="$1"
    [[ -n "${base_dir}" && -d "${base_dir}" ]] || return 1
    local cand=""
    if [[ -f "${base_dir}/pyproject.toml" ]]; then
        cand="${base_dir}"
    elif [[ -f "${base_dir}/ribmap-x/pyproject.toml" ]]; then
        cand="${base_dir}/ribmap-x"
    elif [[ -f "${base_dir}/../pyproject.toml" ]]; then
        cand="$(cd "${base_dir}/.." && pwd)"
    elif [[ "$(basename "${base_dir}")" == "vixray" ]]; then
        cand="${base_dir}"
    fi
    if [[ -n "${cand}" ]]; then
        resolve_vixray_from_project "${cand}" && return 0
    fi
    return 1
}

detect_hpc_vixray_dir() {
    local current_user="${USER:-}"
    local candidate=""
    local parent_dir=""

    # 1. Check current HPC repo/submit context first (matches scripts/setup_hpc_env.sh),
    #    restricted to ${DATASTORE_ROOT}/*/vixray so local laptops still require --target
    #    and a /home SLURM_SUBMIT_DIR never masks a /datastore/*/vixray pwd/script path.
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        resolve_vixray_from_context "${SLURM_SUBMIT_DIR}" && return 0
    fi

    resolve_vixray_from_context "$(pwd)" && return 0

    local script_path="${BASH_SOURCE[0]}"
    if [[ "${script_path}" != *"/spool/"* ]]; then
        candidate="$(cd "$(dirname "${script_path}")/.." && pwd)"
        if [[ -f "${candidate}/pyproject.toml" ]]; then
            resolve_vixray_from_project "${candidate}" && return 0
        fi
    fi

    # 2. Check personal /datastore/$USER/vixray workspace
    if [[ -n "${current_user}" ]] && is_writable_vixray "${DATASTORE_ROOT}/${current_user}/vixray"; then
        echo "${DATASTORE_ROOT}/${current_user}/vixray"
        return 0
    fi

    # 3. Check shared / borrowed UIT-HPC /datastore/*/vixray workspaces
    #    (prefer one containing ribmap-x/pyproject.toml, matching scripts/setup_hpc_env.sh)
    for candidate in "${DATASTORE_ROOT}"/*/vixray/ribmap-x; do
        if [[ -f "${candidate}/pyproject.toml" ]]; then
            parent_dir="$(cd "${candidate}/.." && pwd)"
            if is_writable_vixray "${parent_dir}"; then
                echo "${parent_dir}"
                return 0
            fi
        fi
    done

    for candidate in "${DATASTORE_ROOT}"/*/vixray; do
        if is_writable_vixray "${candidate}"; then
            echo "${candidate}"
            return 0
        fi
    done

    return 1
}

collapse_leading_slashes() {
    local p="$1"
    while [[ "${p}" == //* ]]; do
        p="${p#/}"
    done
    echo "${p}"
}

resolve_path() {
    local p="$1"
    local resolved=""
    if command -v realpath &> /dev/null && resolved="$(realpath -m "${p}" 2>/dev/null)"; then
        :
    elif command -v python3 &> /dev/null && resolved="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${p}" 2>/dev/null)"; then
        :
    else
        resolved="${p}"
    fi
    collapse_leading_slashes "${resolved}"
}

if [[ -z "${TARGET_DIR}" ]]; then
    if VIXRAY_DIR="$(detect_hpc_vixray_dir)"; then
        TARGET_DIR="${VIXRAY_DIR}/data/ribseg_v2"
    else
        echo "ERROR: Please specify --target <path> (avoid /home on UIT HPC due to 10 GB quota)." >&2
        exit 1
    fi
fi

# Guard against accidentally writing 78 GB into /home on HPC
NORMALIZED_RAW_TARGET="$(collapse_leading_slashes "${TARGET_DIR}")"
RESOLVED_TARGET_DIR="$(resolve_path "${TARGET_DIR}")"
if [[ "${NORMALIZED_RAW_TARGET}" == /home || "${NORMALIZED_RAW_TARGET}" == /home/* || "${RESOLVED_TARGET_DIR}" == /home || "${RESOLVED_TARGET_DIR}" == /home/* ]] && [[ "${LABELS_ONLY}" -eq 0 ]]; then
    echo "ERROR: Refusing to download ~78 GB RibFrac CTs into /home! Use /datastore/\$USER/vixray/data/." >&2
    exit 1
fi

mkdir -p "${TARGET_DIR}"
echo "Target directory: ${TARGET_DIR}"

has_zip_magic() {
    local fpath="$1"
    [[ -s "${fpath}" ]] || return 1
    local magic
    magic="$(LC_ALL=C od -An -tx1 -N4 "${fpath}" 2>/dev/null | LC_ALL=C tr -d ' \t\r\n' || true)"
    [[ "${magic}" == "504b0304" ]]
}

is_html_file() {
    local fpath="$1"
    [[ -f "${fpath}" ]] || return 1
    if has_zip_magic "${fpath}"; then
        return 1
    fi
    local snippet
    snippet="$(LC_ALL=C head -c 4096 "${fpath}" 2>/dev/null | LC_ALL=C tr '\0' ' ' || true)"
    if LC_ALL=C grep -aqiE '(<!doctype[[:space:]]+html|<html([[:space:]>]|$)|<head([[:space:]>]|$)|<body([[:space:]>]|$))' <<< "${snippet}"; then
        return 0
    fi
    return 1
}

# 1. RibSeg v2 Labels (660 seg .nii.gz + 660 centerlines .npz, ~580 MiB)
RIBSEG_ZIP="${TARGET_DIR}/ribseg_v2.zip"
RIBSEG_URL="https://drive.usercontent.google.com/download?id=1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm&export=download&confirm=t"

verify_ribseg_zip() {
    local zpath="$1"
    [[ -f "${zpath}" ]] || return 1
    python3 - "${zpath}" <<'PY'
import sys, zipfile
path = sys.argv[1]
try:
    with zipfile.ZipFile(path) as zf:
        nii_count = sum(1 for n in zf.namelist() if n.lower().endswith(".nii.gz"))
    sys.exit(0 if nii_count == 660 else 1)
except (zipfile.BadZipFile, OSError):
    sys.exit(1)
PY
}

echo "[1/2] Fetching RibSeg v2 annotations (ribseg_v2.zip, ~580 MiB)..."
if verify_ribseg_zip "${RIBSEG_ZIP}"; then
    echo "  [OK] Existing ribseg_v2.zip verified (660 .nii.gz members); skipping download."
else
    # Remove any HTML error page or corrupt non-ZIP artifact from a prior failed attempt
    if [[ -f "${RIBSEG_ZIP}" ]] && { is_html_file "${RIBSEG_ZIP}" || ! has_zip_magic "${RIBSEG_ZIP}"; }; then
        echo "  [WARN] Existing ${RIBSEG_ZIP} is HTML or not a valid ZIP archive; removing..." >&2
        rm -f "${RIBSEG_ZIP}"
    fi
    # If a genuine partial ZIP remains, try resuming once before falling back to a clean download
    if [[ -f "${RIBSEG_ZIP}" ]]; then
        if ! curl -4 -fL --connect-timeout 15 --retry 3 --retry-delay 2 -C - -A "ribmapx-fetch/1.0" "${RIBSEG_URL}" -o "${RIBSEG_ZIP}" || ! verify_ribseg_zip "${RIBSEG_ZIP}"; then
            echo "  [WARN] Resumed download failed or produced an invalid ${RIBSEG_ZIP}; removing and retrying cleanly..." >&2
            rm -f "${RIBSEG_ZIP}"
        fi
    fi
    if [[ ! -f "${RIBSEG_ZIP}" ]]; then
        if ! curl -4 -fL --connect-timeout 15 --retry 3 --retry-delay 2 -A "ribmapx-fetch/1.0" "${RIBSEG_URL}" -o "${RIBSEG_ZIP}" || ! verify_ribseg_zip "${RIBSEG_ZIP}"; then
            rm -f "${RIBSEG_ZIP}"
            if command -v gdown &> /dev/null; then
                echo "  [WARN] Direct curl did not produce a valid ribseg_v2.zip; falling back to gdown..." >&2
                gdown "1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm" -O "${RIBSEG_ZIP}" || rm -f "${RIBSEG_ZIP}"
            fi
        fi
    fi
    if ! verify_ribseg_zip "${RIBSEG_ZIP}"; then
        if is_html_file "${RIBSEG_ZIP}" || ! has_zip_magic "${RIBSEG_ZIP}"; then
            rm -f "${RIBSEG_ZIP}"
        fi
        echo "ERROR: ${RIBSEG_ZIP} is not a valid 660-case RibSeg v2 ZIP (Google Drive may have returned an HTML rate-limit page)." >&2
        exit 1
    fi
    echo "  [OK] Verified ribseg_v2.zip (660 .nii.gz members)."
fi

# Best-effort download of official author errata sheet CSV (~4 KB).
# Built-in AUTHOR_UNQUALIFIED_REASONS in ribseg_data.py already covers all author errata,
# so a Google Sheets CDN block/timeout on HPC compute nodes must never abort the job.
ERRATA_CSV="${TARGET_DIR}/ribseg_v2_description.csv"
ERRATA_TMP="${ERRATA_CSV}.tmp.$$"
if curl -4 -fsSL --connect-timeout 10 --max-time 20 -A "ribmapx-fetch/1.0" \
    "https://docs.google.com/spreadsheets/d/1lz9liWPy8yHybKCdO3BCA9K76QH8a54XduiZS_9fK70/export?format=csv" \
    -o "${ERRATA_TMP}" 2>/dev/null; then
    ERRATA_HEADER="$(LC_ALL=C head -n 1 "${ERRATA_TMP}" 2>/dev/null | LC_ALL=C tr -d '\r' | LC_ALL=C tr '[:upper:]' '[:lower:]' || true)"
    ERRATA_HEADER="${ERRATA_HEADER#$'\xef\xbb\xbf'}"
    if [[ -s "${ERRATA_TMP}" ]] \
        && ! is_html_file "${ERRATA_TMP}" \
        && [[ "${ERRATA_HEADER}" == data_id,* ]] \
        && LC_ALL=C grep -qi "ribfrac" "${ERRATA_TMP}"; then
        mv -f "${ERRATA_TMP}" "${ERRATA_CSV}"
        echo "  -> Saved ${RIBSEG_ZIP} and ribseg_v2_description.csv"
    else
        rm -f "${ERRATA_TMP}"
        echo "  [WARN] Google Sheets returned non-CSV payload for ribseg_v2_description.csv; using built-in AUTHOR_UNQUALIFIED_REASONS." >&2
        echo "  -> Saved ${RIBSEG_ZIP}"
    fi
else
    rm -f "${ERRATA_TMP}"
    echo "  [WARN] Google Sheets CDN unreachable for optional ribseg_v2_description.csv; using built-in AUTHOR_UNQUALIFIED_REASONS." >&2
    echo "  -> Saved ${RIBSEG_ZIP}"
fi

if [[ "${LABELS_ONLY}" -eq 1 ]]; then
    echo "Done (--labels-only). You can stream individual CTs via HuggingFace/Zenodo API without downloading 78 GB."
    exit 0
fi

file_md5() {
    local fpath="$1"
    if command -v md5sum &> /dev/null; then
        md5sum "${fpath}" | awk '{print $1}'
    elif command -v md5 &> /dev/null; then
        md5 -q "${fpath}"
    elif command -v python3 &> /dev/null; then
        python3 - "${fpath}" <<'PY'
import hashlib, pathlib, sys
h = hashlib.md5()
with pathlib.Path(sys.argv[1]).open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(h.hexdigest())
PY
    else
        return 1
    fi
}

# 2. RibFrac CT Archives from Zenodo (Open Access, CC BY-NC 4.0)
download_zenodo() {
    local rec_id="$1"
    local fname="$2"
    local expected_md5="$3"
    local out_path="${TARGET_DIR}/${fname}"
    local url="https://zenodo.org/api/records/${rec_id}/files/${fname}/content"
    local resumed=0

    # Skip cleanly if already completely downloaded (avoids HTTP 416 on curl -C -)
    if [[ -f "${out_path}" ]]; then
        local existing_md5=""
        if existing_md5="$(file_md5 "${out_path}")" && [[ "${existing_md5}" == "${expected_md5}" ]]; then
            echo "  [OK] Existing ${fname} MD5 verified (${existing_md5}); skipping download."
            return 0
        fi
    fi

    echo "  -> Downloading ${fname} (Zenodo record ${rec_id})..."
    if [[ -f "${out_path}" ]]; then
        if is_html_file "${out_path}" || ! has_zip_magic "${out_path}"; then
            echo "  [WARN] Existing ${fname} is HTML or not a valid ZIP archive; removing before download..." >&2
            rm -f "${out_path}"
            curl -fL -A "ribmapx-fetch/1.0" "${url}" -o "${out_path}"
        elif curl -fL -C - -A "ribmapx-fetch/1.0" "${url}" -o "${out_path}"; then
            resumed=1
        else
            echo "  [WARN] Resumed download failed for existing ${fname} (possibly corrupt or HTTP 416); removing and retrying cleanly once..." >&2
            rm -f "${out_path}"
            curl -fL -A "ribmapx-fetch/1.0" "${url}" -o "${out_path}"
        fi
    else
        curl -fL -A "ribmapx-fetch/1.0" "${url}" -o "${out_path}"
    fi

    local actual_md5=""
    if actual_md5="$(file_md5 "${out_path}")"; then
        if [[ "${actual_md5}" != "${expected_md5}" && "${resumed}" -eq 1 ]]; then
            echo "  [WARN] Resumed ${fname} failed MD5 (${actual_md5}); removing corrupt file and retrying cleanly once..." >&2
            rm -f "${out_path}"
            curl -fL -A "ribmapx-fetch/1.0" "${url}" -o "${out_path}"
            actual_md5="$(file_md5 "${out_path}")"
        fi
        if [[ "${actual_md5}" != "${expected_md5}" ]]; then
            echo "ERROR: MD5 mismatch for ${fname}! expected=${expected_md5} actual=${actual_md5}" >&2
            rm -f "${out_path}"
            exit 1
        fi
        echo "  [OK] MD5 verified: ${actual_md5}"
    fi
}

echo "[2/2] Fetching RibFrac CT archives (subset=${SUBSET})..."
case "${SUBSET}" in
    all)
        download_zenodo 3893508 "ribfrac-train-images-1.zip" "d800cc5eb5c32294470b49a76b5116c0"
        download_zenodo 3893498 "ribfrac-train-images-2.zip" "6bbec02c12712f4e3c457fc450a0b02f"
        download_zenodo 3893496 "ribfrac-val-images.zip"     "63b82f0ef44e3cdcd4c4d24cba56f0d7"
        download_zenodo 3993380 "ribfrac-test-images.zip"    "40e3c8e3090e71410f3f4e0112a099a8"
        ;;
    train1)
        download_zenodo 3893508 "ribfrac-train-images-1.zip" "d800cc5eb5c32294470b49a76b5116c0"
        ;;
    train2)
        download_zenodo 3893498 "ribfrac-train-images-2.zip" "6bbec02c12712f4e3c457fc450a0b02f"
        ;;
    val)
        download_zenodo 3893496 "ribfrac-val-images.zip"     "63b82f0ef44e3cdcd4c4d24cba56f0d7"
        ;;
    test)
        download_zenodo 3993380 "ribfrac-test-images.zip"    "40e3c8e3090e71410f3f4e0112a099a8"
        ;;
esac

echo "======================================================================"
echo "RibSeg v2 + RibFrac fetch complete in: ${TARGET_DIR}"
echo "Next step (run full local audit & freeze/preserve split WITHOUT unzipping):"
echo "  python3 scripts/inspect_ribseg.py \\"
echo "    --ct-source ${TARGET_DIR}/ribfrac-train-images-1.zip \\"
echo "                ${TARGET_DIR}/ribfrac-train-images-2.zip \\"
echo "                ${TARGET_DIR}/ribfrac-val-images.zip \\"
echo "                ${TARGET_DIR}/ribfrac-test-images.zip \\"
echo "    --seg-source ${TARGET_DIR}/ribseg_v2.zip \\"
echo "    --author-errata-csv ${TARGET_DIR}/ribseg_v2_description.csv \\"
echo "    --split-out data/splits/ribseg_ct_v1.json \\"
echo "    --manifest-out data/processed/ribseg_ct_manifest.json \\"
echo "    --reuse-existing-split   # Omit on a fresh split; pass to keep an existing frozen v1 split"
echo "======================================================================"
