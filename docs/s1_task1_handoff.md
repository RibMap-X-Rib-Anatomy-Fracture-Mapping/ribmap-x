# SEG-S1 Task 1 — RibSeg v2 CT Data Preparation & Validation (AI Handoff Specification)

Ngày bàn giao: 2026-11-29 | Protocol: **RibMap-X Experiment Protocol v1.1** (`docs/RibMap-X_experiment_protocol.md`) | Nhánh chính: `main` & `feat/drr-simulation`.

> **Hướng dẫn sử dụng tài liệu này cho Người 2 / AI Agent:**
> Bạn có thể đưa nguyên văn file `docs/s1_task1_handoff.md` này vào prompt cho AI Agent (Cursor, Antigravity, Claude Code, Codex) để AI nắm toàn bộ ngữ cảnh, quy ước hệ tọa độ `LPS`, bảng ánh xạ nhãn `24 -> 20`, mã băm split chống rò rỉ dữ liệu (`seed=42`), và API Python nạp volume CT 3D + 20 kênh mask mà **không phải đoán bất kỳ quy ước nào**.

---

## 1. Bối cảnh Dự án & Các Bất biến Bắt buộc (Non-Negotiable Invariants)

RibMap-X đánh giá liệu **tiền huấn luyện trên ảnh X-quang giả lập từ CT (PA-like DRR — `SEG-S1`)** có cải thiện phân đoạn và đánh số 20 xương sườn (`R1–R10, L1–L10`) trên ảnh X-quang ngực thật (`VinDr-RibCXR`) so với huấn luyện trực tiếp từ ImageNet (`SEG-S0`) hay không.

Mọi AI Agent làm việc trên Task 2 (DRR Simulation) và Task 3 (`SEG-S1` Pretraining & Fine-tuning) **bắt buộc** tuân thủ 5 bất biến trong `AGENTS.md`:
1. **Kiến trúc & Đầu ra:** `U-Net++` với encoder `EfficientNet-B0` (`imagenet`). Đầu ra là **20 kênh Sigmoid độc lập** theo đúng thứ tự cố định:
   ```python
   LABELS = (
       "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10",
       "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10",
   )
   ```
   **TUYỆT ĐỐI KHÔNG dùng `softmax` hoặc `argmax`** khi chiếu 3D sang 2D hay khi huấn luyện (các cung xương sườn chồng lấp tự nhiên trên hình chiếu 2D khoảng `25–30%` diện tích).
2. **Hàm mất mát (Loss):** `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss` (chỉ tính trên các kênh hợp lệ `valid_channels`).
3. **Cách ly Tuyệt đối Tập Holdout VinDr-RibCXR:** **49 ảnh holdout chính thức** của VinDr-RibCXR chỉ được dùng 1 lần duy nhất cho đánh giá cuối cùng. **Tuyệt đối không** dùng 49 ảnh này để tinh chỉnh góc chiếu DRR, chọn tham số camera hay chọn checkpoint.
4. **Khóa Seed & Tính Độc lập `S0` / `S1`:** Khóa duy nhất **`seed = 42`**. Luồng `SEG-S1` bắt buộc đi theo: `ImageNet init -> Pretrain trên RibSeg v2 PA DRR (seed 42) -> Fine-tune trên VinDr-RibCXR (seed 42)`. **Tuyệt đối không** khởi tạo `SEG-S1` từ checkpoint của `SEG-S0` (`init_from_s0_checkpoint: false`).
5. **Sạch Git:** Không bao giờ commit ảnh y tế (`.nii.gz`, `.dcm`, `.png`, `.npz`, `.zip`, `.tar.gz`) hoặc trọng số (`.pt`, `.pth`, `.ckpt`) lên GitHub.

---

## 2. Danh mục File & Artifact Bàn giao của Task 1

| File / Artifact | Vị trí (Git / Local Bundle) | Chức năng đã hoàn thành & kiểm chứng |
|---|---|---|
| `src/ribmapx/drr/ribseg_data.py` | Đã push lên `main` | Đọc CT & nhãn NIfTI từ thư mục, file `.zip` (không cần giải nén 78 GB) hoặc stream trực tiếp qua HTTP Range / Hugging Face API; chuẩn hóa affine sang **`LPS`**; ánh xạ `24 -> 20` kênh; hậu kiểm QA 3D; quản lý split chống leakage; cung cấp `RibSegVolume`, `RibSegCTDataset`, `load_ct_and_rib_masks`. |
| `scripts/inspect_ribseg.py` | Đã push lên `main` | CLI kiểm kê đủ 660 ca CT + nhãn, đọc NIfTI header, kiểm tra chéo với VinDr-RibCXR, xuất ảnh QA 3-panel, đóng băng/xác minh split manifest và CT manifest. |
| `scripts/fetch_ribseg_cloud.sh` | Đã push lên `main` | Script tải trực tiếp `ribseg_v2.zip` (~580 MiB) và 4 gói CT RibFrac (~77.8 GB) từ Google Drive / Zenodo kèm kiểm tra MD5 và số lượng thành viên ZIP. |
| `tests/test_ribseg_data.py` | Đã push lên `main` | **26 bài kiểm thử tự động offline** (mapping 24→20, bất biến qua 6 hệ tọa độ NIfTI gốc sang LPS, bắt lỗi đảo nhãn đơn lẻ, bắt lỗi thiếu `sform/qform`, kiểm tra split 80/20 và chống rò rỉ đa góc chiếu, retry HTTP Range). Toàn repo đạt **120/120 test passed**. |
| `data/splits/ribseg_ct_v1.json` | Trong gói ZIP local bàn giao | Danh sách chia tập bất biến 80% `train` (`517` CT) / 20% `val` (`130` CT) và `13` CT `excluded` theo `seed = 42`. |
| `data/processed/ribseg_ct_manifest.json` | Trong gói ZIP local bàn giao | Metadata chi tiết (shape, spacing, orientation gốc -> `LPS`, obliquity, `z_extent_mm`, CRC-32/SHA-256, `qa_status`, `qa_reasons`) của toàn bộ **660/660 ca CT**. |
| `outputs/ribseg_qa/` | Trong gói ZIP local bàn giao | 8 ảnh đối chiếu trực quan 3-panel (`RibFrac1`, `RibFrac10`, `RibFrac300`, `RibFrac421`, `RibFrac471`, `RibFrac491`, `RibFrac501`, `RibFrac570`) + `audit_summary.json`. |

---

## 3. Đặc tả Kỹ thuật Đã Xác minh Thực nghiệm (Task 2 Không Cần Đoán)

### 3.1. Nguồn dữ liệu & Bản quyền
- **Nhãn 3D RibSeg v2 (`ribseg_v2.zip`, ~580 MiB):** 660 file `ribseg_v2/seg/RibFrac{1..660}-rib-seg.nii.gz` từ [HINTLab/RibSeg](https://github.com/HINTLab/RibSeg/tree/ribsegv2) (IEEE TMI 2023, giấy phép **CC BY-NC 4.0**).
- **CT 3D gốc RibFrac (660 ca, ~77.8 GB, CC BY-NC 4.0):**
  - 4 Zenodo records chính thức (hỗ trợ HTTP Range `206 Partial Content`):
    - Record `3893508`: `ribfrac-train-images-1.zip` (`RibFrac1..300`, MD5 `d800cc5eb5c32294470b49a76b5116c0`)
    - Record `3893498`: `ribfrac-train-images-2.zip` (`RibFrac301..420`, MD5 `6bbec02c12712f4e3c457fc450a0b02f`)
    - Record `3893496`: `ribfrac-val-images.zip` (`RibFrac421..500`, MD5 `63b82f0ef44e3cdcd4c4d24cba56f0d7`)
    - Record `3993380`: `ribfrac-test-images.zip` (`RibFrac501..660`, MD5 `40e3c8e3090e71410f3f4e0112a099a8`)
  - Mirror từng file lẻ cho 500 ca đầu (`RibFrac1..500`): Hugging Face dataset `MedOtter/RibFrac2020`.

### 3.2. Quy ước Nhãn Tác giả RibSeg v2 & Ánh xạ `24 -> 20` Kênh
Đã kiểm chứng trực tiếp bằng ma trận NIfTI RAS+ affine và mốc giải phẫu tim (bên trái) / gan (bên phải):
- Giá trị raw `0`: Background.
- Giá trị raw **`1..12`**: Xương sườn **bên TRÁI bệnh nhân (`L1..L12`)**, thứ tự từ đỉnh phổi xuống đáy phổi (`Superior -> Inferior`, `RAS_x < 0`, `LPS_x > 0`).
- Giá trị raw **`13..24`**: Xương sườn **bên PHẢI bệnh nhân (`R1..R12`)**, thứ tự từ đỉnh phổi xuống đáy phổi (`Superior -> Inferior`, `RAS_x > 0`, `LPS_x < 0`).
- **Quy tắc ánh xạ trong `map_ribseg_v2_labels()` (`src/ribmapx/drr/ribseg_data.py`):**
  - Raw `13..22` (`R1..R10`) $\rightarrow$ **Target channel `0..9`** (giá trị `1..10` trong mảng compact `vol.label_map_lps`).
  - Raw `1..10` (`L1..L10`) $\rightarrow$ **Target channel `10..19`** (giá trị `11..20` trong mảng compact `vol.label_map_lps`).
  - Raw `11` (`L11`), `12` (`L12`), `23` (`R11`), `24` (`R12`) (4 xương sườn cụt) $\rightarrow$ ánh xạ về `0` trong `label_map_lps` (được ghi nhận riêng trong `label_summary["floating_ribs_ignored_present"]`, không bao giờ tính làm nhãn âm tính của `R1..R10, L1..L10`).

### 3.3. Hệ tọa độ Chuẩn hóa `LPS` (`TARGET_ORIENTATION = ('L', 'P', 'S')`)
- Kiểm kê thực tế 660 ca RibFrac cho thấy: **659 ca có hướng gốc `LPS`**, nhưng **`RibFrac491` có hướng gốc `RAS`** (xoay ngược 180° cả trục Trái–Phải và Trước–Sau nếu đọc mảng thô mà bỏ qua affine).
- Hàm `reorient_to_lps(data, affine_ras)` tự động biến đổi mọi mảng 3D CT và nhãn về hệ tọa độ **`LPS` chuẩn (`nib.aff2axcodes(vol.affine_ras) == ('L', 'P', 'S')`)** với mảng C-contiguous dương:
  - **Trục 0 (`i = 0 .. Nx-1`, hướng `+L`, spacing `dx`)**: Đi từ **Phải bệnh nhân (`0`) $\rightarrow$ Trái bệnh nhân (`Nx-1`)**. Trên phim X-quang ngực chuẩn PA, chiều này khớp trực tiếp từ **Cột trái ảnh (`col = 0`, chứa `R1..R10`) $\rightarrow$ Cột phải ảnh (`col = W-1`, chứa `L1..L10` và bóng tim)**.
  - **Trục 1 (`j = 0 .. Ny-1`, hướng `+P`, spacing `dy`)**: Đi từ **Trước ngực (`0`, Anterior — mặt phẳng đặt tấm thu/detector) $\rightarrow$ Sau lưng (`Ny-1`, Posterior — phía đặt bóng phát tia X)**. Trong hình chiếu PA, tia X đi từ `Posterior` (`Ny-1`) về `Anterior` (`0`), tức theo vector hướng `-axis_1`.
  - **Trục 2 (`k = 0 .. Nz-1`, hướng `+S`, spacing `dz`)**: Đi từ **Dưới bụng (`0`, Inferior) $\rightarrow$ Trên cổ (`Nz-1`, Superior)**. Trên ảnh 2D (hàng `row = 0` ở đỉnh ảnh, `row = H-1` ở đáy ảnh), trục dọc ảnh đi từ `Superior -> Inferior` (ngược chiều trục 2).

### 3.4. Các Cổng Kiểm định QA 3D (`QAConfig`) & 13 Ca Bị Loại trừ
Mỗi ca CT đi qua `audit_ct_and_label_bytes()` được kiểm tra:
1. **Toàn vẹn file & hướng NIfTI:** File `.nii`/`.nii.gz` giải nén hợp lệ, `sform_code > 0` hoặc `qform_code > 0` (nếu cả hai bằng `0` $\rightarrow$ loại với lý do `missing_nifti_orientation_metadata`).
2. **Khớp hình học CT – Mask:** `ct.shape == seg.shape` và `max(|ct_affine - seg_affine|) <= 1e-3`; ma trận affine không suy biến; góc nghiêng trục `obliquity_deg <= 5.0°`; spacing `0.2 <= dx, dy <= 2.5 mm`, `0.2 <= dz <= 5.0 mm`.
3. **Độ phủ lồng ngực trục Z:** `z_extent_mm = Nz * dz >= 180.0 mm`.
4. **Danh sách lỗi do tác giả công bố (`AUTHOR_UNQUALIFIED_REASONS` + Google Sheet errata):**
   - Mất nhãn hoàn toàn (`author_missing_labeling`, 3 ca): `RibFrac452`, `RibFrac485`, `RibFrac490`.
   - Sai nhãn (`author_label_wrong`, 3 ca): `RibFrac462`, `RibFrac471`, `RibFrac487`.
   - Quét thiếu phần lớn lồng ngực (`author_missing_majority_ribs` / `incomplete_thorax_z_extent`, 7 ca): `RibFrac446`, `RibFrac448`, `RibFrac461`, `RibFrac474`, `RibFrac540`, `RibFrac570` (`Z = 179.1 mm < 180 mm`, mất `R9, R10, L9, L10`), `RibFrac652`.
5. **Số lượng xương mục tiêu & khớp HU:** Có ít nhất `min_target_ribs = 16` trên 20 kênh `R1..R10, L1..L10` (các ca chỉ thiếu xương sườn cụt 11–12 như `RibFrac300` vẫn có đủ 20/20 kênh mục tiêu nên đạt `valid`). Trung vị cường độ tia X trong mask xương `rib_mask_median_hu >= 50.0 HU`; dải động `max - min >= 500 HU`, `P99 - P1 >= 200 HU`.
6. **Kiểm tra giải phẫu Trái/Phải & Trên/Dưới trong LPS (`_check_anatomical_geometry_lps`):**
   - Khoảng cách tâm trung bình `mean(L_x) - mean(R_x) >= 20.0 mm` VÀ khoảng cách từng cặp đối xứng `L_k.x - R_k.x >= 20.0 mm` (bắt được cả lỗi đảo 1 cặp xương đơn lẻ).
   - Thứ tự trục `Z (+S)` từ xương số 1 xuống xương số 10 giảm dần ở cả hai bên Phải và Trái (`max_si_order_inversions = 1` với dung sai 5 mm cho xương gãy di lệch).

### 3.5. Split 80/20 Bất biến & Chống Rò rỉ (`data/splits/ribseg_ct_v1.json`)
- **Tổng catalog:** `660` CT $\rightarrow$ **Hợp lệ (`eligible`):** `647` CT (`517 train`, `130 val`) + **Loại trừ (`excluded`):** `13` CT.
- **Quy tắc chia (`make_ct_split_manifest`):** Chia ở cấp độ `ct_id` (1 ca = 1 bệnh nhân độc lập trong RibFrac) với `seed = 42`, `val_fraction = 0.20` (`random.Random(42).shuffle(sorted_group_ids)`, lấy `ceil(0.20 * 647) = 130` ca đầu làm `val`, `517` ca còn lại làm `train`).
- **Mã băm khóa bất biến:**
  - `core_partitions_sha256` (băm trên `{seed, val_fraction, partitions, excluded_ids}`):
    `a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b`
  - `split_sha256` (file `data/splits/ribseg_ct_v1.json` local):
    `96c4b038c9ae30717e1ccab9ee302525f81316813a678edb0972fcdcf0c8a9de`
    *(Khi chạy kèm đối chiếu `data/splits/vindr_ribcxr_real_v1.json` trên HPC với `vindr_cross_audit.checked = true, overlapping_ids = []`, `split_sha256` là `c6d48e849383e277b4e3da1ac0932c4f9bfe871c7c7e0710cd00c6863584e1d4` và giữ nguyên 100% `core_partitions_sha256 = a92c5232...`).*
- **Chống leakage khi sinh nhiều DRR từ 1 CT:** Mọi góc chiếu DRR sinh từ `ct_id` bắt buộc gọi `assign_drr_views_to_split(ct_id, split_manifest)` để kế thừa đúng partition (`train` hoặc `val`) của CT gốc, và toàn bộ manifest DRR được kiểm tra bằng `verify_no_ct_split_leakage(drr_records, split_manifest)`.

---

## 4. API Python Chuẩn Bàn giao cho Task 2

### 4.1. Nạp CT & 20 Kênh Mask từ File ZIP Local hoặc Thư mục (Không cần giải nén)

```python
import json
from pathlib import Path
from ribmapx.drr import (
    RibSegCTDataset,
    open_local_sources,
    assign_drr_views_to_split,
    verify_no_ct_split_leakage,
)

# Đọc trực tiếp từ các file .zip hoặc thư mục đã giải nén
ct_source = open_local_sources([
    "data/raw/ribfrac/ribfrac-train-images-1.zip",
    "data/raw/ribfrac/ribfrac-train-images-2.zip",
    "data/raw/ribfrac/ribfrac-val-images.zip",
    "data/raw/ribfrac/ribfrac-test-images.zip",
])
seg_source = open_local_sources("data/raw/ribseg_v2.zip")

split_manifest = json.loads(Path("data/splits/ribseg_ct_v1.json").read_text(encoding="utf-8"))
ct_manifest = json.loads(Path("data/processed/ribseg_ct_manifest.json").read_text(encoding="utf-8"))

train_ct_ds = RibSegCTDataset(ct_source, seg_source, split_manifest, "train", ct_manifest=ct_manifest)
val_ct_ds = RibSegCTDataset(ct_source, seg_source, split_manifest, "val", ct_manifest=ct_manifest)

vol = train_ct_ds[0]  # hoặc train_ct_ds.load_by_id("RibFrac491")
```

### 4.2. Nạp CT & 20 Kênh Mask qua Remote Stream (0 GB ổ cứng — Không cần tải 78 GB về máy)

```python
from ribmapx.drr import (
    RIBFRAC_ZENODO_RECORDS,
    RIBSEG_V2_GDRIVE_URL,
    CompositeNiftiSource,
    RemoteHuggingFaceCTSource,
    RemoteZipNiftiSource,
    load_ct_and_rib_masks,
)

# Nhãn RibSeg v2 (có thể trỏ tới file ribseg_v2.zip local ~580 MB bằng open_local_sources hoặc stream từ GDrive)
seg_source = RemoteZipNiftiSource(RIBSEG_V2_GDRIVE_URL, suffix_filter=".nii.gz")

# CT RibFrac1..500 stream từng file lẻ từ Hugging Face (hoặc đủ 660 ca qua Zenodo HTTP Range)
ct_hf_source = RemoteHuggingFaceCTSource()
ct_zenodo_source = CompositeNiftiSource([
    RemoteZipNiftiSource(rec["url"], suffix_filter=".nii.gz")
    for rec in RIBFRAC_ZENODO_RECORDS
])

# Load ca RAS duy nhất (RibFrac491) -> tự động trả về RibSegVolume đã chuẩn hóa về LPS!
vol = load_ct_and_rib_masks(ct_hf_source, seg_source, "RibFrac491", split="train")
```

### 4.3. Cấu trúc Đối tượng `RibSegVolume` Bàn giao cho Renderer Task 2

| Thuộc tính / Phương thức | Kiểu dữ liệu & Ý nghĩa |
|---|---|
| `vol.ct_id` / `vol.internal_id` | `str`, ví dụ `"RibFrac491"` / `"RIBSEG-0491"` |
| `vol.split` | `"train"` hoặc `"val"` (đã khóa theo `ribseg_ct_v1.json`) |
| `vol.orientation` | Luôn là `('L', 'P', 'S')` |
| `vol.ct_lps` | `np.ndarray` `float32`, shape `(Nx, Ny, Nz)`, đơn vị Hounsfield Units (HU), C-contiguous trong hệ tọa độ `LPS` |
| `vol.label_map_lps` | `np.ndarray` `uint8`, shape `(Nx, Ny, Nz)` khớp 100% với `ct_lps`: `0` = nền/xương cụt bị loại, `1..10` = `R1..R10` (kênh `0..9`), `11..20` = `L1..L10` (kênh `10..19`) |
| `vol.valid_channels` | `np.ndarray` `bool`, shape `(20,)`: `True` tại kênh `c` nếu xương sườn đó có mặt trong nhãn 3D |
| `vol.spacing_lps` | `tuple[float, float, float]`: `(dx_L, dy_P, dz_S)` tính bằng `mm` |
| `vol.affine_ras` / `vol.affine_lps` | `np.ndarray` `float64` shape `(4, 4)`: ma trận affine từ chỉ số voxel `(i, j, k)` sang tọa độ thế giới `RAS+` và `LPS+` (`mm`) |
| `vol.rib_mask(channel)` | Nhận `int` (`0..19`) hoặc `str` (`"R1".."L10"`), trả về mask 3D boolean `(Nx, Ny, Nz)` |
| `vol.iter_rib_masks()` | Generator trả về từng bộ `(channel_idx, label_name, mask_3d_bool)` tốn $O(1)$ RAM |
| `vol.rib_masks_20ch(dtype=np.uint8)` | Trả về mảng 4D `(20, Nx, Ny, Nz)` chứa 20 volume nhị phân độc lập |
| `vol.pa_projection_contract()` | Trả về dictionary mô tả tường minh ngữ nghĩa 3 trục `LPS` cho camera PA |

---

## 5. Lệnh CLI Kiểm chứng Nhanh dành cho Người 2

Sau khi giải nén gói ZIP bàn giao vào thư mục gốc repo `ribmap-x`:

```bash
# 1. Xác minh toàn vẹn chữ ký SHA-256 của Frozen Split & CT Manifest (0 giây, offline):
python scripts/inspect_ribseg.py \
    --verify-split data/splits/ribseg_ct_v1.json \
    --verify-manifest data/processed/ribseg_ct_manifest.json

# 2. Xác minh bộ 12 ca Pilot PA DRR có sẵn trong gói bàn giao local:
python scripts/render_drr_dataset.py \
    --verify-manifest data/processed/drr_pa_pilot_v1/drr_manifest.json \
    --split-manifest data/splits/ribseg_ct_v1.json \
    --verify-checksums

# 3. Chạy toàn bộ bài kiểm thử tự động của Task 1 & Task 2 (100% offline):
pytest -q tests/test_ribseg_data.py tests/test_drr_renderer.py
```

---

## 6. Trạng thái Tích hợp với Task 2 (Đã Có Sẵn trong Repo trên `main`)

Ngoài toàn bộ yêu cầu của Task 1, trên nhánh `main` hiện tại cũng đã triển khai và kiểm thử xong toàn bộ module của Task 2 để Người 2 có thể dùng hoặc mở rộng ngay:
- **Renderer PA Cone-Beam Beer-Lambert & 20-Channel Mask Projection:** `src/ribmapx/drr/renderer.py` (`render_pa_drr`, `evaluate_drr_qa`, `save_drr_qa_overlay`).
- **Cấu hình Camera PA đã hiệu chuẩn & khóa:** `configs/drr/pa_calibrated_v1.yaml` (`SDD=1800mm`, `SOD=1600mm`, `detector=460x460mm`, `512x512`, `ray_step=1.0mm`, `centering_mode=ribcage_center`, `mask_hit_threshold=0.5mm`, `camera_config_sha256 = b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6`).
- **Exporter & PyTorch Dataset cho `SEG-S1`:** `src/ribmapx/drr/dataset.py` (`export_drr_sample`, `write_drr_manifest`, `validate_drr_manifest`, `DRRSegmentationDataset`, `collate_drr`) + config `configs/segmentation/s1_pretrain.yaml`.
- **Kết quả chạy 12 ca Pilot Local (`data/processed/drr_pa_pilot_v1/`) & 647 ca Full Run (`outputs/drr_qa_bulk/`):** Đạt `12/12 VALID` trên tập Pilot và `646/647 VALID` (`516 train`, `130 val`, `1 excluded = RibFrac439`) trên toàn bộ 647 CT.

---

## 7. Cách Mọi Thành viên trong Nhóm Lấy Đủ 100% File & Context

Vì GitHub Actions CI (`.github/workflows/ci.yml`) chặn commit các thư mục `data/`, `outputs/` và các đuôi file ảnh/nén (`.png`, `.npz`, `.zip`, `.tar.gz`), nhóm quản lý tài nguyên theo đúng kiến trúc 2 tầng sau để **bất kỳ thành viên nào (Thành viên 1, 2, 3, 4) hay AI Agent nào** cũng có đủ 100% context ngay lập tức:

### Tầng 1 — Có sẵn 100% trên GitHub nhánh `main` (Chỉ cần `git pull origin main`)
Không cần copy thủ công file split hay báo cáo nữa vì các file JSON/Markdown chuẩn đã được đưa vào các đường dẫn hợp lệ trên `main`:
1. **`configs/splits/ribseg_ct_v1.json`**: Bản sao chính thức được Git theo dõi của Frozen CT Split 80/20 (`517 train`, `130 val`, `13 excluded`, `seed=42`, `core_partitions_sha256 = a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b`). Script `scripts/render_drr_dataset.py` tự động fallback sang `configs/splits/ribseg_ct_v1.json` nếu máy thành viên chưa có `data/splits/ribseg_ct_v1.json`.
2. **`docs/s1_drr_hpc_run_report.json`**: Toàn bộ thông số telemetry, checksum SHA-256 và thống kê QA từ lần chạy full 647 CT trên NVIDIA H200 (`job 198225`).
3. **`docs/s1_task1_handoff.md`**, **`docs/ribseg_v2_data_guide.md`**, **`docs/filepath.md`**: Toàn bộ đặc tả kỹ thuật, hợp đồng API và sơ đồ file cho cả 4 thành viên.
4. **Lệnh tự tái tạo `data/splits/ribseg_ct_v1.json` & `data/processed/ribseg_ct_manifest.json` trên máy bất kỳ (0 GB tải CT):**
   ```bash
   mkdir -p data/splits
   cp configs/splits/ribseg_ct_v1.json data/splits/ribseg_ct_v1.json
   # Hoặc chạy kiểm kê lại metadata 660 CT từ xa trong ~25 giây:
   python scripts/inspect_ribseg.py --remote --qa-samples 0 --reuse-existing-split
   ```

### Tầng 2 — Chia sẻ Gói Ảnh DRR / QA Binary (`~30 MB` Pilot hoặc `~224 MB` Full 647 DRR) cho Cả Nhóm
Đối với các file ảnh nhị phân (`.png`, `.npz`, `.tar.gz`, `.zip`) bị cấm trên GitHub:
1. **Kho Hugging Face Private của nhóm (`ribmap-x-team`, xem `docs/huggingface.md`, có sẵn 100 GB Private Storage):**
   Upload gói `drr_pa_v1.tar.gz` (`224.38 MB`, `sha256 = 15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685`) và `ribseg_task1_handoff_bundle.zip` (`29.96 MB`) lên 1 Private Dataset Repo của nhóm (ví dụ `ribmap-x-team/ribseg-drr-pa-v1`) hoặc thư mục **Google Drive chung của nhóm**.
2. **Tải và giải nén bằng 1 lệnh duy nhất (hỗ trợ cả đường dẫn local, `https://`, `gdrive:<FILE_ID>`, `rclone:`):**
   ```bash
   # Dùng script có sẵn trong repo để tải, giải nén và tự động kiểm tra SHA-256 toàn bộ 647 mẫu DRR:
   bash scripts/stage_hpc_dataset_tmp.sh \
       --mode drr-archive \
       --source gdrive:<GDRIVE_FILE_ID_CUA_DRR_PA_V1_TAR_GZ> \
       --split-manifest configs/splits/ribseg_ct_v1.json \
       --verify-checksums \
       --allow-persistent \
       --dest data/processed
   ```

